"""Atomize papers through the Gemini Batch API at half the live price.

Prompts, PDF truncation, JSON parsing and output files are those of `atomize`;
only the transport differs. Every stage (blog -> ideas -> refined_ideas) is
submitted as batch jobs over the papers missing that output, and stages
pipeline: papers whose blog arrives are queued for idea extraction on the next
poll. Jobs are recorded in {output_dir}/_batch/state.json, so rerunning the
command resumes waiting jobs instead of paying for them again.

Diagnostics: every event is logged to {output_dir}/_batch/run.log. Each paper
failure is recorded with a category (download, API error, empty or truncated
response, invalid JSON or schema, ...) and retried up to --max-attempts; the
final report counts failures by stage and category, download success by PDF
source, and cost, and writes failures.json and report.json beside the state.
Problems that indicate a bug or a misconfiguration stop the run immediately.
"""
import argparse
import asyncio
import base64
import json
import os
import re
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import aiohttp
from google import genai
from google.genai import errors as genai_errors

from atomization.prompts import (
    BLOG_GENERATION_PROMPT,
    IDEA_EXTRACTION_PROMPT,
    IDEA_RATING_AND_REFINEMENT_PROMPT,
)
from atomization.storage.backend import StorageBackend
from atomization.utils.core import load_existing_output, load_papers_from_file
from atomization.utils.errors import extract_json_from_llm_response
from atomization.utils.http import fetch_with_retry
from atomization.utils.pdf import truncate_pdf_bytes

TERMINAL_STATES = {"JOB_STATE_SUCCEEDED", "JOB_STATE_PARTIALLY_SUCCEEDED", "JOB_STATE_FAILED",
                   "JOB_STATE_CANCELLED", "JOB_STATE_EXPIRED"}
# The repo's stage files name gemini-3-flash-preview, which is retired. This corpus was
# built with gemini-3.8-flash at thinking level "low" on all three stages.
DEFAULT_MODEL = "gemini-3.8-flash"
DEFAULT_THINKING = "low"
FILENAMES = {"blog": "blog.md", "ideas": "ideas.json", "refined_ideas": "refined_ideas.json"}
OPENALEX_CONTENT = "https://content.openalex.org/"
QUALITIES = {"strong", "medium", "weak"}
MIN_BLOG_WORDS = 150

# Batch prices in USD per 1M tokens (input, output incl. thinking), from
# aistudio.google.com/docs/pricing in December 2026. Only used for the estimate.
BATCH_PRICES = {
    "gemini-2.5-flash-lite": (0.05, 0.20),
    "gemini-3.1-flash-lite": (0.125, 0.75),
    "gemini-3.5-flash-lite": (0.15, 1.25),
    "gemini-3.6-flash": (0.375, 1.875),  # promotional until 2026-12-31, then doubles
    "gemini-3.8-flash": (0.375, 1.875),  # promotional until 2026-12-31, then doubles
    "gemini-3.1-pro-preview": (1.00, 6.00),
}


@dataclass(frozen=True)
class Stage:
    name: str
    prerequisite: str | None
    model: str


class PaperFailure(Exception):
    """A per-paper problem that is recorded and retried, not a bug."""

    def __init__(self, category: str, detail: str, retryable: bool = True):
        super().__init__(f"{category}: {detail}")
        self.category = category
        self.detail = detail
        self.retryable = retryable


def bare_model(model: str) -> str:
    return model.removeprefix("gemini/")


def pdf_source(url: str) -> str:
    if url.startswith(OPENALEX_CONTENT):
        return "openalex"
    return "arxiv" if "arxiv.org" in url else "publisher"


def generation_config(model: str, thinking_level: str | None) -> dict:
    """Thinking level for Gemini 3+ models; 2.5 models keep their defaults."""
    if thinking_level and not model.startswith("gemini-2"):
        return {"thinkingConfig": {"thinkingLevel": thinking_level.upper()}}
    return {}


def text_request(prompt: str, config: dict) -> dict:
    return {"contents": [{"role": "user", "parts": [{"text": prompt}]}], "generationConfig": config}


def pdf_request(pdf_bytes: bytes, config: dict) -> dict:
    pdf_part = {"inlineData": {"mimeType": "application/pdf",
                               "data": base64.b64encode(pdf_bytes).decode("ascii")}}
    return {"contents": [{"role": "user", "parts": [{"text": BLOG_GENERATION_PROMPT}, pdf_part]}],
            "generationConfig": config}


def download_failure(error: str | None, url: str) -> PaperFailure:
    """Classify a failed or non-PDF download."""
    if error is None:
        return PaperFailure("download_not_pdf", f"{pdf_source(url)} returned something other than a PDF")
    status = re.search(r"status (\d+)", error)
    if status and pdf_source(url) == "openalex" and status.group(1) in {"402", "429"}:
        return PaperFailure("download_openalex_budget", f"OpenAlex refused (HTTP {status.group(1)}); "
                            "check the prepaid balance at api.openalex.org/rate-limit")
    if status:
        return PaperFailure(f"download_http_{status.group(1)}", f"{pdf_source(url)}: {error}")
    return PaperFailure("download_network", f"{pdf_source(url)}: {error.split(' to host ')[0]}")


def response_text(response: dict) -> str:
    """Answer text of a GenerateContentResponse, without thought parts."""
    candidates = response.get("candidates") or []
    if not candidates:
        block = (response.get("promptFeedback") or {}).get("blockReason")
        raise PaperFailure("empty_response", f"no candidates (blockReason={block})")
    candidate = candidates[0]
    finish = candidate.get("finishReason")
    parts = (candidate.get("content") or {}).get("parts") or []
    text = "".join(part.get("text", "") for part in parts if not part.get("thought"))
    if not text:
        raise PaperFailure("empty_response", f"no answer text (finishReason={finish})")
    if finish == "MAX_TOKENS":
        raise PaperFailure("truncated_response", f"hit the output limit after {len(text)} chars")
    return text


def validated_content(stage: str, text: str) -> str:
    """File content exactly as the live stages save it, after checking its shape.

    The checks mirror what later code relies on: extract_ideas reads
    ideas["ideas"], and clustering reads ratings with "idea" and "quality".
    """
    if stage == "blog":
        words = len(text.split())
        if words < MIN_BLOG_WORDS:
            raise PaperFailure("blog_too_short", f"{words} words: {text[:150]!r}")
        return text
    try:
        data = extract_json_from_llm_response(text)
    except json.JSONDecodeError as error:
        raise PaperFailure("invalid_json", f"{error}; starts {text[:120]!r}") from None
    if stage == "ideas":
        ideas = data.get("ideas") if isinstance(data, dict) else None
        if not isinstance(ideas, list) or not ideas or not all(isinstance(i, str) and i.strip() for i in ideas):
            raise PaperFailure("invalid_schema", f"expected {{'ideas': [non-empty str, ...]}}, got {str(data)[:150]}")
    else:
        ratings = data.get("ratings") if isinstance(data, dict) else None
        if not isinstance(ratings, list) or not ratings:
            raise PaperFailure("invalid_schema", f"expected {{'ratings': [...]}}, got {str(data)[:150]}")
        for rating in ratings:
            if not (isinstance(rating, dict) and isinstance(rating.get("idea"), str)
                    and rating.get("quality") in QUALITIES):
                raise PaperFailure("invalid_schema", f"bad rating entry {str(rating)[:150]}")
    return json.dumps(data, indent=2)


class BatchAtomizer:
    def __init__(self, args, papers: list[tuple[str, str]]):
        self.args = args
        self.papers = dict(papers)
        assert len(self.papers) == len(papers), "duplicate paper IDs in the papers file"
        self.storage = StorageBackend(base_dir=args.output_dir)
        self.client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
        self.batch_dir = Path(args.output_dir) / "_batch"
        self.batch_dir.mkdir(parents=True, exist_ok=True)
        self.log_path = self.batch_dir / "run.log"
        self.state_path = self.batch_dir / "state.json"
        self.state = (json.loads(self.state_path.read_text()) if self.state_path.exists()
                      else dict(jobs=[], attempts={}, usage={}))
        for key in ("failures", "downloads"):
            self.state.setdefault(key, {})
        all_stages = [
            Stage("blog", None, bare_model(args.blog_model)),
            Stage("ideas", "blog", bare_model(args.ideas_model)),
            Stage("refined_ideas", "ideas", bare_model(args.refine_model)),
        ]
        self.stages = [s for s in all_stages if s.name in args.stages]
        # Request files built but refused (no credit or quota), reused on the next attempt.
        self.prepared: dict[str, tuple[Path, list[str]]] = {}

    def log(self, message: str) -> None:
        line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} {message}"
        print(line, flush=True)
        with open(self.log_path, "a") as f:
            f.write(line + "\n")

    def save_state(self) -> None:
        tmp = self.state_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.state, indent=2))
        tmp.replace(self.state_path)

    def has_output(self, paper_id: str, stage: str) -> bool:
        return (Path(self.args.output_dir) / paper_id / FILENAMES[stage]).exists()

    def record_failure(self, stage: str, paper_id: str, failure: PaperFailure) -> None:
        attempts = self.state["attempts"].setdefault(stage, {})
        attempts[paper_id] = attempts.get(paper_id, 0) + 1
        if not failure.retryable:
            attempts[paper_id] = max(attempts[paper_id], self.args.max_attempts)
        self.state["failures"].setdefault(stage, {}).setdefault(paper_id, []).append(
            dict(category=failure.category, detail=failure.detail[:500]))
        final = (" -> giving up" + ("" if failure.retryable else " (retrying cannot help)")
                 if attempts[paper_id] >= self.args.max_attempts else "")
        self.log(f"  FAIL [{stage}] {paper_id} attempt {attempts[paper_id]}/{self.args.max_attempts} "
                 f"{failure.category}: {failure.detail[:200]}{final}")

    def count_download(self, url: str, ok: bool) -> None:
        counts = self.state["downloads"].setdefault(pdf_source(url), dict(ok=0, failed=0))
        counts["ok" if ok else "failed"] += 1

    def open_jobs(self, stage: str) -> list[dict]:
        return [j for j in self.state["jobs"] if j["stage"] == stage and not j.get("collected")]

    def pending(self, stage: Stage) -> list[str]:
        in_flight = {key for job in self.open_jobs(stage.name) for key in job["keys"]}
        attempts = self.state["attempts"].get(stage.name, {})
        return [p for p in self.papers
                if not self.has_output(p, stage.name)
                and (stage.prerequisite is None or self.has_output(p, stage.prerequisite))
                and p not in in_flight and attempts.get(p, 0) < self.args.max_attempts]

    def reset_failed(self, categories: list[str]) -> None:
        """Let papers that gave up be tried again, keeping their failure history.

        Only papers whose most recent failure is in `categories` ("all" for any)
        and that still lack the stage's output are reset.
        """
        reset = Counter()
        for stage, attempts in self.state["attempts"].items():
            history = self.state["failures"].get(stage, {})
            for paper_id in list(attempts):
                last = (history.get(paper_id) or [{}])[-1].get("category")
                if paper_id not in self.papers or self.has_output(paper_id, stage):
                    continue
                if attempts[paper_id] >= self.args.max_attempts and ("all" in categories or last in categories):
                    del attempts[paper_id]
                    reset[f"{stage}/{last}"] += 1
        self.save_state()
        self.log(f"Reset for retry: {dict(reset) or 'nothing matched'}")

    def preflight(self) -> None:
        """Stop before spending anything if the setup cannot work."""
        for stage in self.stages:
            try:
                model = self.client.models.get(model=stage.model)
            except genai_errors.APIError as error:
                raise SystemExit(f"Model {stage.model} for stage {stage.name} is unavailable: {error}")
            actions = model.supported_actions or []
            if "batchGenerateContent" not in actions:
                raise SystemExit(f"Model {stage.model} does not support batch jobs (supports {actions})")
        needs_openalex = any(pdf_source(u) == "openalex" for u in self.papers.values())
        if needs_openalex and not os.environ.get("OPENALEX_API_KEY"):
            raise SystemExit("The papers file uses OpenAlex PDF copies; set OPENALEX_API_KEY")
        sources = Counter(pdf_source(u) for u in self.papers.values())
        self.log(f"Preflight OK: {len(self.papers)} papers ({dict(sources)}); "
                 + ", ".join(f"{s.name}={s.model}" for s in self.stages)
                 + f"; thinking={self.args.thinking_level or 'model default'}")

    # Building requests -----------------------------------------------------

    async def download_pdfs(self, paper_ids: list[str]) -> dict[str, bytes]:
        """Download and truncate PDFs like the live blog stage does."""
        semaphore = asyncio.Semaphore(self.args.max_downloads)
        timeout = aiohttp.ClientTimeout(total=60, connect=10)

        async def one(session, openalex_session, paper_id):
            url = self.papers[paper_id]
            content, error = await fetch_with_retry(
                openalex_session if pdf_source(url) == "openalex" else session, url,
                return_type="bytes", max_retries=3, timeout=timeout, semaphore=semaphore,
                on_404="error", context="PDF download")
            if error or not content or b"%PDF" not in content[:1024]:
                self.count_download(url, ok=False)
                self.record_failure("blog", paper_id, download_failure(error, url))
                return paper_id, None
            self.count_download(url, ok=True)
            if self.args.max_pages:
                try:
                    content, _ = await asyncio.to_thread(truncate_pdf_bytes, content, self.args.max_pages)
                except Exception as error:
                    # As in the live blog stage, a PDF pypdf cannot cut fails only this paper.
                    self.record_failure("blog", paper_id, PaperFailure(
                        "pdf_truncation_error", f"{type(error).__name__}: {error}", retryable=False))
                    return paper_id, None
            return paper_id, content

        # OpenAlex's stored copies need the key; a separate session keeps it out of
        # URLs and logs, and away from every other host.
        openalex_headers = {"Authorization": f"Bearer {os.environ.get('OPENALEX_API_KEY', '')}"}
        async with aiohttp.ClientSession() as session, \
                aiohttp.ClientSession(headers=openalex_headers) as openalex_session:
            results = await asyncio.gather(*(one(session, openalex_session, p) for p in paper_ids))
        return {paper_id: pdf for paper_id, pdf in results if pdf is not None}

    def write_requests(self, stage: Stage, paper_ids: list[str], path: Path) -> list[str]:
        """Write one JSONL request per paper; returns the keys written."""
        config = generation_config(stage.model, self.args.thinking_level)
        builders: dict[str, Callable[[str], dict]] = {
            "ideas": lambda p: text_request(IDEA_EXTRACTION_PROMPT.format(
                blog_content=load_existing_output(p, "blog", self.args.output_dir)), config),
            "refined_ideas": lambda p: text_request(IDEA_RATING_AND_REFINEMENT_PROMPT.format(
                ideas_json=json.dumps(load_existing_output(p, "ideas", self.args.output_dir),
                                      indent=2)), config),
        }
        if stage.name == "blog":
            self.log(f"  [blog] downloading {len(paper_ids)} PDFs")
            pdfs = asyncio.run(self.download_pdfs(paper_ids))
            builders["blog"] = lambda p: pdf_request(pdfs[p], config)
            self.log(f"  [blog] {len(pdfs)}/{len(paper_ids)} PDFs downloaded")
            paper_ids = [p for p in paper_ids if p in pdfs]
        with open(path, "w") as f:
            for paper_id in paper_ids:
                f.write(json.dumps({"key": paper_id, "request": builders[stage.name](paper_id)}) + "\n")
        size_mb = path.stat().st_size / 1e6
        assert size_mb < 1900, f"{path.name} is {size_mb:.0f} MB; lower --papers-per-job below the 2 GB limit"
        return paper_ids

    def submit(self, stage: Stage, paper_ids: list[str]) -> bool:
        """Submit one job; False when the API refuses more work for now.

        A request file refused for lack of credit (402) or quota (429) is kept
        and resubmitted as is, so its PDFs are not downloaded and paid twice.
        """
        if stage.name in self.prepared:
            path, keys = self.prepared.pop(stage.name)
        else:
            path = self.batch_dir / f"{len(self.state['jobs']):04d}_{stage.name}.jsonl"
            keys = self.write_requests(stage, paper_ids, path)
        if not keys:
            path.unlink()
            self.save_state()
            return True
        size_mb = path.stat().st_size / 1e6
        uploaded = None
        try:
            uploaded = self.client.files.upload(
                file=str(path), config=dict(mime_type="jsonl", display_name=path.name))
            job = self.client.batches.create(model=stage.model, src=uploaded.name,
                                             config=dict(display_name=path.stem))
        except genai_errors.ClientError as error:
            if uploaded is not None:
                self.client.files.delete(name=uploaded.name)
            if error.code in (402, 429):
                self.prepared[stage.name] = (path, keys)
                reason = ("Gemini prepaid credit depleted; waiting for a recharge" if error.code == 402
                          else "batch quota reached")
                self.log(f"  [{stage.name}] {reason}; keeping the {len(keys)}-paper request and "
                         f"retrying after the next poll")
                return False
            path.unlink()
            self.log(f"  [{stage.name}] job creation failed ({error.code}): {error.message}")
            raise
        path.unlink()
        self.state["jobs"].append(dict(name=job.name, stage=stage.name, model=stage.model,
                                       input_file=uploaded.name, keys=keys,
                                       submitted=time.strftime("%Y-%m-%d %H:%M:%S")))
        self.save_state()
        self.log(f"  [{stage.name}] submitted {job.name}: {len(keys)} papers on {stage.model} "
                 f"({size_mb:.0f} MB)")
        return True

    # Collecting results ----------------------------------------------------

    def record_usage(self, job: dict, response: dict) -> None:
        usage = response.get("usageMetadata") or {}
        totals = self.state["usage"].setdefault(f"{job['stage']}|{job['model']}",
                                                dict(requests=0, input=0, output=0, thinking=0))
        totals["requests"] += 1
        totals["input"] += usage.get("promptTokenCount", 0)
        totals["output"] += usage.get("candidatesTokenCount", 0)
        totals["thinking"] += usage.get("thoughtsTokenCount", 0)

    def collect(self, job: dict) -> bool:
        """Save a finished job's results; False while it is still running."""
        remote = self.client.batches.get(name=job["name"])
        state = remote.state.name
        if state not in TERMINAL_STATES:
            return False
        if state != "JOB_STATE_SUCCEEDED":
            self.log(f"  [{job['stage']}] job {job['name']} ended {state}: {remote.error}")
        stage, keys = job["stage"], set(job["keys"])
        seen, saved = set(), 0
        if remote.dest and remote.dest.file_name:
            lines = self.client.files.download(file=remote.dest.file_name).decode().splitlines()
            for line in filter(None, lines):
                result = json.loads(line)
                paper_id = result.get("key")
                assert paper_id in keys, f"job {job['name']} returned unknown key {paper_id!r}"
                assert paper_id not in seen, f"job {job['name']} returned {paper_id} twice"
                seen.add(paper_id)
                response = result.get("response")
                if not response:
                    error = result.get("error") or result.get("status") or result
                    self.record_failure(stage, paper_id, PaperFailure("api_error", json.dumps(error)))
                    continue
                self.record_usage(job, response)
                try:
                    content = validated_content(stage, response_text(response))
                except PaperFailure as failure:
                    self.record_failure(stage, paper_id, failure)
                    continue
                asyncio.run(self.storage.save(content, paper_id, stage))
                assert self.has_output(paper_id, stage), f"{paper_id} {stage} was not written"
                saved += 1
        for paper_id in keys - seen:
            self.record_failure(stage, paper_id, PaperFailure("no_result", f"job ended {state}"))
        try:
            self.client.files.delete(name=job["input_file"])
        except genai_errors.APIError:
            pass
        job.update(collected=True, final_state=state)
        self.save_state()
        self.log(f"  [{stage}] collected {job['name']} ({state}): {saved}/{len(keys)} saved, "
                 f"{len(keys) - saved} failed")
        return True

    # Main loop -------------------------------------------------------------

    def run(self) -> None:
        self.preflight()
        while True:
            progressed = False
            for stage in reversed(self.stages):
                for job in self.open_jobs(stage.name):
                    progressed |= self.collect(job)
                prepared = set(self.prepared.get(stage.name, (None, []))[1])
                queue = [p for p in self.pending(stage) if p not in prepared]
                while ((queue or stage.name in self.prepared)
                       and len(self.open_jobs(stage.name)) < self.args.max_jobs):
                    chunk, queue = queue[:self.args.papers_per_job], queue[self.args.papers_per_job:]
                    if not self.submit(stage, chunk):
                        break
                    progressed = True
            # Collected results can unlock the next stage, so check every stage afterwards.
            open_count = sum(len(self.open_jobs(s.name)) for s in self.stages)
            if not open_count and not any(self.pending(s) for s in self.stages):
                break
            if progressed and not open_count:
                continue
            progress = ", ".join(f"{s.name} {sum(self.has_output(p, s.name) for p in self.papers)}"
                                 for s in self.stages)
            self.log(f"waiting on {open_count} job(s) [{progress}/{len(self.papers)} done]; "
                     f"next check in {self.args.poll_seconds}s")
            time.sleep(self.args.poll_seconds)
        self.report()

    def report(self) -> None:
        report = dict(papers=len(self.papers), stages={}, failure_categories={},
                      downloads=self.state["downloads"], usage={})
        self.log("BATCH ATOMIZATION COMPLETE")
        gave_up = {}
        for stage in self.stages:
            done = sum(self.has_output(p, stage.name) for p in self.papers)
            lost = {p: self.state["failures"].get(stage.name, {}).get(p, [])
                    for p, n in self.state["attempts"].get(stage.name, {}).items()
                    if n >= self.args.max_attempts and not self.has_output(p, stage.name)}
            gave_up[stage.name] = lost
            categories = Counter(f["category"] for fs in self.state["failures"].get(stage.name, {}).values()
                                 for f in fs)
            final = Counter(fs[-1]["category"] for fs in lost.values() if fs)
            report["stages"][stage.name] = dict(done=done, gave_up=len(lost))
            report["failure_categories"][stage.name] = dict(all_attempts=dict(categories),
                                                            gave_up=dict(final))
            self.log(f"  {stage.name:14} {done}/{len(self.papers)} done ({done / len(self.papers):.1%}), "
                     f"{len(lost)} gave up")
            for category, count in categories.most_common():
                self.log(f"      {category:26} {count:5} failed attempts, {final.get(category, 0)} gave up")
        self.log("  PDF downloads by source:")
        for source, counts in sorted(self.state["downloads"].items()):
            total = counts["ok"] + counts["failed"]
            self.log(f"      {source:10} {counts['ok']}/{total} ok ({counts['ok'] / max(total, 1):.1%})")
        total_cost = 0.0
        self.log("  Usage and estimated batch cost (all runs into this output dir):")
        for key, tokens in self.state["usage"].items():
            stage, model = key.split("|")
            price = BATCH_PRICES.get(model)
            cost = ((tokens["input"] * price[0] + (tokens["output"] + tokens["thinking"]) * price[1]) / 1e6
                    if price else float("nan"))
            total_cost += cost if price else 0
            report["usage"][key] = dict(tokens, cost_usd=cost)
            self.log(f"      {stage:14} {model:24} {tokens['requests']:6} req {tokens['input']:>12,} in "
                     f"{tokens['output']:>10,} out {tokens['thinking']:>10,} thinking ~${cost:.2f}")
        # Usage accumulates over every run into this output dir, so divide by all papers finished there.
        finished = sum(1 for _ in Path(self.args.output_dir).glob(f"*/{FILENAMES[self.stages[-1].name]}"))
        per_paper = total_cost / max(finished, 1)
        report.update(total_cost_usd=total_cost, finished_papers=finished, cost_per_finished_paper=per_paper)
        self.log(f"  Total ~${total_cost:.2f}; {finished} papers finished; ~${per_paper:.4f} per finished paper")
        (self.batch_dir / "failures.json").write_text(json.dumps(gave_up, indent=2))
        (self.batch_dir / "report.json").write_text(json.dumps(report, indent=2))
        self.log(f"  Wrote {self.batch_dir / 'failures.json'} and {self.batch_dir / 'report.json'}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("papers_file", help="TSV file: paper_id<TAB>pdf_url")
    p.add_argument("--output-dir", default="papers")
    p.add_argument("--max-papers", type=int, default=None)
    p.add_argument("--stages", nargs="+", choices=list(FILENAMES), default=list(FILENAMES))
    p.add_argument("--blog-model", default=DEFAULT_MODEL)
    p.add_argument("--ideas-model", default=DEFAULT_MODEL)
    p.add_argument("--refine-model", default=DEFAULT_MODEL)
    p.add_argument("--thinking-level", choices=["minimal", "low", "medium", "high"], default=DEFAULT_THINKING,
                   help="Thinking level for Gemini 3+ models (default: low, as used for this corpus)")
    p.add_argument("--papers-per-job", type=int, default=300,
                   help="Papers per batch job; 300 truncated PDFs stay well under the 2 GB input limit")
    p.add_argument("--max-jobs", type=int, default=4, help="Open jobs per stage")
    p.add_argument("--max-attempts", type=int, default=3, help="Submissions per paper and stage")
    p.add_argument("--max-pages", type=int, default=30, help="PDF page limit (0 = unlimited)")
    p.add_argument("--max-downloads", type=int, default=4, help="Concurrent PDF downloads")
    p.add_argument("--poll-seconds", type=int, default=60)
    p.add_argument("--retry-failed", nargs="+", metavar="CATEGORY",
                   help="Retry papers that gave up, e.g. 'all' or 'download_http_520 download_network'")
    args = p.parse_args()

    if "GEMINI_API_KEY" not in os.environ:
        raise SystemExit("Set GEMINI_API_KEY (e.g. `set -a; source .env; set +a`)")
    papers = load_papers_from_file(args.papers_file)
    if args.max_papers:
        papers = papers[:args.max_papers]
    assert papers, f"no papers read from {args.papers_file}"
    atomizer = BatchAtomizer(args, papers)
    if args.retry_failed:
        atomizer.reset_failed(args.retry_failed)
    atomizer.run()


if __name__ == "__main__":
    main()
