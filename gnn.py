#!/usr/bin/env python3
"""GNN corpus CLI: build and atomize a corpus locally, validate and run the method on Kaggle.

    python gnn.py build [--dry-run]     corpus.yaml -> data/gnn-papers.db + papers_all.tsv (new or edited queries only)
    python gnn.py atomize               atomize papers not yet atomized (Gemini Batch API; resumable, never pays twice)
    python gnn.py upload [MESSAGE]      code + database + atoms -> private Kaggle dataset
    python gnn.py validate [--no-wait]  Kaggle GPU, the paper's temporal setup: frozen vocabulary from papers before
                                        holdout_from, fairness report, models, temporal test -> runs/validate/
    python gnn.py final [--no-wait]     Kaggle GPU, the paper's main setup: named vocabulary from all papers, models,
                                        sampling, core x math filter, proposals -> runs/final/
    python gnn.py check [WHAT]          inspect results, free: atoms | holdout | temporal | final (default: all)

Keys (in .env or the environment): OPENALEX_API_KEY, GEMINI_API_KEY, KAGGLE_API_TOKEN.
`final` names atoms and writes proposals locally afterwards with the GEMINI_API_KEY from .env.
Full guide: README.md.
"""
import json
import os
import random
import re
import shutil
import sqlite3
import statistics
import subprocess
import sys
import tarfile
import time
import uuid
from collections import Counter
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent
METHOD = ROOT / "method"             # the original repository's code, unchanged
# Every step below runs the original code, which imports its packages from method/.
os.environ["PYTHONPATH"] = os.pathsep.join(filter(None, [str(METHOD), os.environ.get("PYTHONPATH")]))
sys.path.insert(0, str(METHOD))
DB = "data/gnn-papers.db"
TSV = "papers_all.tsv"
DATASET = "alien-gnn-data"
BUNDLE_ID = "bundle_id.txt"          # identifies an upload; runs only resume on the same upload
KAGGLE_HOURS = 11.0                  # stop long steps before Kaggle's 12-hour limit so outputs are saved
MIN_HOLDOUT_MAPPED, MIN_TARGETS = 0.60, 100   # `validate` stops after the fairness report below these

# The paper's two setups (method/README.md and method/ADVANCED.md), each run by its own Kaggle notebook.
# `stages` run on Kaggle (GPU, no keys); `local` stages run here afterwards (Gemini calls, CPU only),
# because Kaggle does not give secrets to notebooks pushed from the command line.
SETUPS = {
    "validate": dict(
        kernel="alien-gnn-validate", frozen=True, names=False, grad_accumulation=1,
        cluster=["--min-cluster-size", 15, "--min-samples", 15, "--umap-neighbors", 30, "--umap-components", 10],
        stages=["vocab", "checks", "gate", "datasets", "coherence", "availability", "temporal"],
        fetch=r"vocab/fairness_report\.json$|results/temporal/(results|targets)\.json$|INCOMPLETE$"),
    "final": dict(
        kernel="alien-gnn-final", frozen=False, names=True, grad_accumulation=2,
        cluster=[],   # the repository's defaults, as for its main vocabulary
        stages=["vocab", "datasets", "coherence", "availability", "sample"], local=["names", "proposals"],
        fetch=r"vocab/clusters(_0\.80)?\.(json|npy)$|results/sample/k3/beta_[0-9.]+/(filtered_)?results\.json$"
              r"|bundle_id\.txt$|INCOMPLETE$"),
}
BETAS = ["0.4", "0.7"]


def load_env() -> None:
    """Read KEY=value lines from .env without overriding the real environment."""
    path = ROOT / ".env"
    if path.exists():
        for line in path.read_text().splitlines():
            key, sep, value = line.strip().partition("=")
            if sep and key and not key.startswith("#"):
                os.environ.setdefault(key.strip(), value.split("#")[0].strip().strip("'\""))


def run(*args, check=True, capture=False, timeout=None) -> subprocess.CompletedProcess:
    args = [str(a) for a in args]
    print("$", " ".join(args), flush=True)
    return subprocess.run(args, cwd=ROOT, check=check, text=True, capture_output=capture, timeout=timeout)


def alien(*args) -> None:
    run(sys.executable, "method/alien.py", *args)


def kaggle(*args, check=True) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, "-m", "kaggle.cli", *map(str, args)], cwd=ROOT, check=check,
                          text=True, capture_output=True)


def kaggle_user() -> str:
    match = re.search(r"username:\s*(\S+)", kaggle("config", "view").stdout)
    if not match or match.group(1) == "None":
        sys.exit("Kaggle is not authenticated: set KAGGLE_API_TOKEN (kaggle.com -> Settings -> API -> Create New Token)")
    return match.group(1)


def holdout_from() -> int:
    return int(yaml.safe_load((ROOT / "corpus.yaml").read_text())["years"]["holdout_from"])


# ------------------------------------------------------------------------------------------ local commands

def cmd_build(args: list[str]) -> None:
    run(sys.executable, "-m", "gnn_lib.build_corpus", *args)


def cmd_atomize(args: list[str]) -> None:
    if not (ROOT / TSV).exists():
        sys.exit(f"{TSV} not found: run `python gnn.py build` first")
    run(sys.executable, "-m", "gnn_lib.batch_atomize", TSV, "--output-dir", "papers", *args)


def cmd_upload(args: list[str]) -> None:
    """Bundle tracked code, our files, the database and the atoms; create or version the Kaggle dataset."""
    user, message = kaggle_user(), " ".join(args) or "update"
    (ROOT / BUNDLE_ID).write_text(f"{time.strftime('%Y-%m-%dT%H:%M:%S')}-{uuid.uuid4().hex[:8]}\n")
    code = run("git", "ls-files", capture=True).stdout.split() + \
        run("git", "ls-files", "--others", "--exclude-standard", capture=True).stdout.split()
    atoms = [str(p.relative_to(ROOT)) for p in (ROOT / "papers").glob("*/*")
             if p.name in ("blog.md", "ideas.json", "refined_ideas.json")]
    files = sorted({f for f in code if not f.startswith(("method/figures/", ".env"))} | {DB, BUNDLE_ID} | set(atoms))
    assert not any(f.endswith((".env", "access_token", "kaggle.json")) for f in files), "secret in bundle"
    out = ROOT / "build" / "kaggle-dataset"
    shutil.rmtree(out, ignore_errors=True)
    out.mkdir(parents=True)
    with tarfile.open(out / "alien_bundle.tar.gz", "w:gz") as tar:
        for f in files:
            tar.add(ROOT / f, arcname=f)
    (out / "dataset-metadata.json").write_text(json.dumps(
        {"title": DATASET, "id": f"{user}/{DATASET}", "licenses": [{"name": "other"}]}))
    print(f"bundle: {len(files)} files ({len(atoms)} atom files), "
          f"{(out / 'alien_bundle.tar.gz').stat().st_size / 1e6:.0f} MB")
    exists = kaggle("datasets", "status", f"{user}/{DATASET}", check=False).returncode == 0
    result = kaggle(*(["datasets", "version", "-p", out, "-m", message] if exists
                      else ["datasets", "create", "-p", out]), check=False)
    print((result.stdout or result.stderr).strip()[-400:])
    if result.returncode:
        sys.exit("upload failed")
    print(f"uploaded {(ROOT / BUNDLE_ID).read_text().strip()}: https://www.kaggle.com/datasets/{user}/{DATASET}")


NOTEBOOK = """\
# Generated by `python gnn.py {setup}`: runs `python gnn.py stage {setup} ...` on the uploaded dataset.
SETUP, STAGES = {setup!r}, {stages!r}

import glob, os, shutil, subprocess, sys, time
from pathlib import Path

os.environ["GNN_START"] = str(time.time())
W = Path("/kaggle/working/alien")
# Code and data come from the dataset; an attached previous output (under alien/) only provides results.
SRC = Path([p for p in glob.glob("/kaggle/input/**/gnn.py", recursive=True) if "/alien/" not in p][0]).parent
W.mkdir(parents=True, exist_ok=True)
for item in SRC.iterdir():                     # code is copied; atoms and database are linked, not duplicated
    if item.name in ("papers", "data"):
        continue
    if item.is_dir():
        shutil.copytree(item, W / item.name, dirs_exist_ok=True)
    else:
        shutil.copy2(item, W / item.name)
if not (W / "papers").exists():
    (W / "papers").symlink_to(SRC / "papers")
(W / "data").mkdir(exist_ok=True)
if not (W / "data/gnn-papers.db").exists():
    (W / "data/gnn-papers.db").symlink_to(SRC / "data/gnn-papers.db")

# Continue a previous run of this notebook only if it used the same upload.
bundle = (SRC / "bundle_id.txt").read_text().strip()
for previous in glob.glob(f"/kaggle/input/*/alien/runs/{{SETUP}}"):
    previous_bundle = Path(previous, "bundle_id.txt")
    if previous_bundle.exists() and previous_bundle.read_text().strip() == bundle:
        shutil.copytree(previous, W / "runs" / SETUP, dirs_exist_ok=True)
        (W / "runs" / SETUP / "INCOMPLETE").unlink(missing_ok=True)
        print("continuing from", previous)
    else:
        print("previous output is from another upload: starting fresh")

subprocess.run("grep -v '^torch' requirements.txt > /tmp/req.txt && pip install -q -r /tmp/req.txt",
               shell=True, cwd=W, check=True)
subprocess.run([sys.executable, "gnn.py", "stage", SETUP, *STAGES.split()], cwd=W, check=True)
"""


def push_kernel(setup: str) -> str:
    """Push a one-cell notebook running this setup's stages on a T4 GPU; returns the kernel ref."""
    user, spec = kaggle_user(), SETUPS[setup]
    ref = f"{user}/{spec['kernel']}"
    out = ROOT / "build" / f"kaggle-{setup}"
    out.mkdir(parents=True, exist_ok=True)
    source = NOTEBOOK.format(setup=setup, stages=" ".join(spec["stages"]))
    (out / "notebook.ipynb").write_text(json.dumps({
        "cells": [{"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
                   "source": source.splitlines(keepends=True)}],
        "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}},
        "nbformat": 4, "nbformat_minor": 5}))
    # A just-uploaded dataset takes a few minutes to process; a notebook pushed before then runs without it.
    for _ in range(60):
        if kaggle("datasets", "status", f"{user}/{DATASET}", check=False).stdout.strip() == "ready":
            break
        print("waiting for the Kaggle dataset to finish processing...")
        time.sleep(30)
    else:
        sys.exit(f"dataset {user}/{DATASET} is not ready after 30 min: check it on kaggle.com")
    previous = kaggle("kernels", "status", ref, check=False).returncode == 0
    (out / "kernel-metadata.json").write_text(json.dumps({
        "id": ref, "title": spec["kernel"], "code_file": "notebook.ipynb", "language": "python",
        "kernel_type": "notebook", "is_private": True, "enable_gpu": True, "enable_internet": True,
        "machine_shape": "NvidiaTeslaT4", "dataset_sources": [f"{user}/{DATASET}"],
        "kernel_sources": [ref] if previous else [], "competition_sources": [], "model_sources": []}))
    result = kaggle("kernels", "push", "-p", out, "--accelerator", "NvidiaTeslaT4", check=False)
    print((result.stdout or result.stderr).strip())
    if result.returncode or "not valid dataset sources" in result.stdout:
        sys.exit("push failed (has the dataset been uploaded? `python gnn.py upload`)")
    print(f"running on Kaggle: https://www.kaggle.com/code/{ref}")
    return ref


def wait_and_fetch(setup: str, ref: str) -> None:
    """Poll until the run ends, then copy its results (or its log, on failure) into runs/<setup>/."""
    while True:
        status = kaggle("kernels", "status", ref, check=False).stdout
        found = re.search(r'status "(?:KernelWorkerStatus\.)?([^"]+)"', status)
        state = found.group(1).upper() if found else "UNKNOWN"
        print(time.strftime("%H:%M"), state, flush=True)
        if state in ("COMPLETE", "ERROR", "CANCEL_ACKNOWLEDGED", "CANCELLED"):
            break
        time.sleep(60)
    download = ROOT / "build" / f"output-{setup}"
    shutil.rmtree(download, ignore_errors=True)
    pattern = SETUPS[setup]["fetch"] if state == "COMPLETE" else r"\.log$"
    kaggle("kernels", "output", ref, "-p", download, "-o", "-q", "--file-pattern", pattern, check=False)
    if state != "COMPLETE":
        for log in download.glob("*.log"):
            text = "".join(entry.get("data", "") for entry in json.loads(log.read_text()))
            print("--- end of the Kaggle log ---\n" + text[-4000:])
        sys.exit(f"Kaggle run ended with {state}: see the log above")
    results = download / "alien" / "runs" / setup
    local = ROOT / "runs" / setup
    if results.exists():
        if local.exists():
            shutil.rmtree(local)
        shutil.copytree(results, local)
    if (local / "INCOMPLETE").exists():
        print(f"Stopped before Kaggle's time limit with progress saved: run `python gnn.py {setup}` again to continue.")
    else:
        print(f"Done. Results in runs/{setup}/; inspect them with `python gnn.py check`.")


def cmd_kaggle(setup: str, args: list[str]) -> None:
    """Start the setup on Kaggle, or re-attach to a run that is still going (e.g. after the laptop was closed)."""
    ref = f"{kaggle_user()}/{SETUPS[setup]['kernel']}"
    status = kaggle("kernels", "status", ref, check=False).stdout
    local, out = SETUPS[setup].get("local"), ROOT / "runs" / setup
    kaggle_done = (local and not (out / "INCOMPLETE").exists()
                   and all((out / f"results/sample/k3/beta_{b}/filtered_results.json").exists() for b in BETAS)
                   and (out / BUNDLE_ID).exists() and (ROOT / BUNDLE_ID).exists()
                   and (out / BUNDLE_ID).read_text() == (ROOT / BUNDLE_ID).read_text())
    if kaggle_done:
        print(f"the Kaggle part of `{setup}` is done for this upload: running {', '.join(local)} here")
        run(sys.executable, "gnn.py", "stage", setup, *local)
        return
    if re.search(r'status "(?:KernelWorkerStatus\.)?(RUNNING|QUEUED|NEW)"', status, re.I):
        print(f"{ref} is still running: waiting for it instead of starting another run")
    else:
        ref = push_kernel(setup)
    if "--no-wait" not in args:
        wait_and_fetch(setup, ref)
        if local and not (out / "INCOMPLETE").exists():
            print(f"\nKaggle part done; running {', '.join(local)} here")
            run(sys.executable, "gnn.py", "stage", setup, *local)


# ------------------------------------------------------------------------------------------ check

def check_atoms() -> None:
    print("== atoms")
    if not (ROOT / DB).exists():
        print("no corpus yet: run `python gnn.py build`")
        return
    with sqlite3.connect(ROOT / DB) as conn:
        papers = dict(conn.execute("SELECT paper_id, conference FROM papers"))
        titles = dict(conn.execute("SELECT paper_id, title FROM papers"))
    group_of = {str(c): s["group"] for c, s in yaml.safe_load((ROOT / "corpus.yaml").read_text())["buckets"].items()}
    patterns = {"refers to 'this paper'/'the authors'": r"\b(this paper|the authors|this work|we propose)\b",
                "starts with a dangling This/These/It": r"^(This|These|It|They)\b"}
    per_paper, qualities, lengths, flagged, atoms = [], Counter(), [], Counter(), []
    done_by_bucket, total_by_bucket = Counter(), Counter(papers.values())
    for paper_id, bucket in papers.items():
        path = ROOT / "papers" / paper_id / "refined_ideas.json"
        if not path.exists():
            continue
        done_by_bucket[bucket] += 1
        ratings = json.loads(path.read_text())["ratings"]
        qualities.update(r["quality"] for r in ratings)
        kept = [r.get("revised_idea") or r["idea"] for r in ratings if r["quality"] != "weak"]
        per_paper.append(len(kept))
        for text in kept:
            lengths.append(len(text))
            atoms.append((paper_id, text))
            flagged.update(name for name, pattern in patterns.items() if re.search(pattern, text, re.I))
    if not atoms:
        print("no atoms yet: run `python gnn.py atomize`")
        return
    print(f"atomized {len(per_paper):,} of {len(papers):,} papers | {len(atoms):,} atoms, "
          f"{statistics.mean(per_paper):.1f} per paper (min {min(per_paper)}, max {max(per_paper)}) | "
          f"ratings {dict(qualities)}")
    print(f"atom length: median {statistics.median(lengths):.0f} chars | flagged: "
          + (", ".join(f"{k}: {v}" for k, v in flagged.items()) or "none"))
    print("atomized per bucket: " + ", ".join(f"{b} {done_by_bucket[b]}/{n}" for b, n in sorted(total_by_bucket.items())))
    print("random atoms (read them: faithful to the paper, specific, understandable on their own?):")
    for paper_id, text in random.sample(atoms, 6):
        bucket = papers[paper_id]
        print(f"  [{bucket} {group_of.get(bucket, '-')}] {titles[paper_id][:90]}\n    {text[:300]}")


def check_holdout() -> None:
    print("== holdout (from `validate`)")
    path = ROOT / "runs/validate/vocab/fairness_report.json"
    if not path.exists():
        print("no fairness report yet: run `python gnn.py validate`")
        return
    report = json.loads(path.read_text())
    print(f"vocabulary: {report['n_atoms']} atoms | holdout atoms mapped: {report['holdout_mapped']:.1%} "
          f"(paper: 73.6%; validate requires {MIN_HOLDOUT_MAPPED:.0%}) | threshold {report['tau']:.3f}")
    print(f"temporal targets: {report['targets']} ({report['recurring']} recurring, {report['exact_new']} exact-new, "
          f"{report['strictly_novel']} strictly novel; paper: 2,424 / 299 / 2,125 / 1,411)")
    print("mapped per bucket: " + ", ".join(f"{b} {share:.0%} of {n}" for b, (share, n)
                                            in sorted(report["holdout_mapped_by_bucket"].items(), key=str)))
    for spot in report["spot_checks"][:4]:
        print(f"  holdout: {spot['holdout'][:200]}\n  nearest training atom: {spot['training'][0][:200]}")


def check_temporal() -> None:
    print("== temporal test (from `validate`)")
    path = ROOT / "runs/validate/results/temporal/results.json"
    if not path.exists():
        print("no temporal results yet: run `python gnn.py validate`")
        return
    rows = json.loads(path.read_text())["results"]
    groups = list(dict.fromkeys(r["group"] for r in rows))
    for top_k in sorted({r["top_k"] for r in rows}):
        print(f"top {top_k:,}: hits (enrichment over random, p-value)")
        print(f"{'beta':>6}" + "".join(f"{g[:22]:>26}" for g in groups))
        for beta in sorted({r["beta"] for r in rows}):
            cells = {r["group"]: r for r in rows if r["top_k"] == top_k and r["beta"] == beta}
            print(f"{beta:>6.1f}" + "".join(
                f"{cells[g]['hits']:>8} ({cells[g]['enrichment']:4.1f}x, {cells[g]['p_value']:.0e})" for g in groups))
    print("Enrichment above 1 with small p-values: models trained only on earlier papers ranked combinations that "
          "later appeared above chance, the paper's evidence that the ranking means something.")


def check_final() -> None:
    print("== final (from `final`)")
    vocab = ROOT / "runs/final/vocab/clusters_0.80.json"
    if not vocab.exists():
        print("no final results yet: run `python gnn.py final`")
        return
    names = {int(c): info.get("name", "") for c, info in json.loads(vocab.read_text())["clusters"].items()}
    for beta in BETAS:
        path = ROOT / f"runs/final/results/sample/k3/beta_{beta}/filtered_results.json"
        if path.exists():
            sets = json.loads(path.read_text())["top_k_sequences"]
            print(f"beta {beta}: {len(sets)} core x math triplets; top 5:")
            for s in sets[:5]:
                print(f"  coherence {s['coherence']:.2f}, unavailability {s['unavailability']:.2f}")
                for atom in s["cluster_ids"]:
                    print(f"    - {names.get(atom, atom)[:160]}")
    proposals = sorted((ROOT / "runs/final/proposals").rglob("*.md"))
    print(f"{len(proposals)} proposals in runs/final/proposals/" + (f", e.g. {proposals[0]}" if proposals else ""))


def cmd_check(args: list[str]) -> None:
    checks = {"atoms": check_atoms, "holdout": check_holdout, "temporal": check_temporal, "final": check_final}
    for name in args or list(checks):
        if name not in checks:
            sys.exit(f"check what? one of {', '.join(checks)}")
        checks[name]()
        print()


# ------------------------------------------------------------------------------------------ stages (on Kaggle)

def stage(args: list[str]) -> None:
    """Run one setup's stages in order; each skips itself when its outputs exist."""
    setup, names = args[0], args[1:]
    spec = SETUPS[setup]
    out = Path("runs") / setup
    v, models = out / "vocab", out / "models"
    v.mkdir(parents=True, exist_ok=True)
    if Path(BUNDLE_ID).exists():   # which upload these results belong to
        shutil.copy(BUNDLE_ID, out / BUNDLE_ID)
    cutoff = holdout_from() - 1
    year = ["--max-venue-year", cutoff] if spec["frozen"] else []
    have = lambda *paths: all(Path(p).exists() for p in paths)
    started = float(os.environ.get("GNN_START", time.time()))
    if set(names) & {"names", "proposals"} and not os.environ.get("GEMINI_API_KEY"):
        sys.exit("naming atoms and writing proposals call Gemini: set GEMINI_API_KEY in .env")

    for name in names:
        print(f"\n== {setup}: {name} ({time.strftime('%H:%M')})", flush=True)
        if name == "vocab":
            if not have(v / "clusters.json"):
                alien("cluster", "--papers-dir", "papers", "--db", DB, *year, *spec["cluster"],
                      "--skip-naming", "--max-concurrent-naming", 5,
                      "--output", v / "clusters.json")
            if not have(v / "clusters_0.80.json"):
                alien("reassign-noise", "--clusters", v / "clusters.json", "--embeddings-path", v / "clusters.npy",
                      "--checkpoints", "0.80", "--output-dir", v)
            if spec["frozen"] and not have(v / "clusters_projected.json"):
                run(sys.executable, "-c", "import json; from atomization.stages.cluster_atoms import load_all_atoms; "
                    f"json.dump({{'atom_assignments': load_all_atoms('papers')}}, open('{v}/all_atoms.json', 'w'))")
                alien("project", "--clusters", v / "clusters_0.80.json", "--embeddings", v / "clusters.npy",
                      "--units", v / "all_atoms.json", "--db", DB, *year, "--output", v / "clusters_projected.json")
        elif name == "checks":
            run(sys.executable, "-m", "gnn_lib.fairness_checks", "--vocab", v / "clusters_0.80.json",
                "--embeddings", v / "clusters.npy", "--projected", v / "clusters_projected.json", "--db", DB,
                "--max-venue-year", cutoff, "--report", v / "fairness_report.json")
        elif name == "gate":
            report = json.loads((v / "fairness_report.json").read_text())
            if report["holdout_mapped"] < MIN_HOLDOUT_MAPPED or report["targets"] < MIN_TARGETS:
                sys.exit(f"fairness gate failed: {report['holdout_mapped']:.0%} of holdout atoms mapped "
                         f"(need {MIN_HOLDOUT_MAPPED:.0%}), {report['targets']} targets (need {MIN_TARGETS}). "
                         "Not training on an unrepresentative vocabulary.")
        elif name == "datasets":
            if not have("data/vocab.json"):   # make-datasets maps atoms to GPT-2 token ids
                run(sys.executable, "-c", "import shutil; from huggingface_hub import hf_hub_download; "
                    "shutil.copy(hf_hub_download('openai-community/gpt2', 'vocab.json'), 'data/vocab.json')")
            if not have(out / "coherence/coherence_train.jsonl"):
                alien("make-datasets", "--clusters", v / "clusters_0.80.json", "--vocab", "data/vocab.json",
                      "--split", "0.9", "--output-dir", out / "coherence")
            if not have(out / "availability/READY"):
                alien("make-availability", "--clusters", v / "clusters_0.80.json", "--db", DB,
                      "--token-mapping", out / "coherence/token_mapping.json", "--output-dir", out / "availability")
        elif name == "coherence":
            if not have(models / "coherence/model.pt"):
                alien("train-coherence", "--train", out / "coherence/coherence_train.jsonl",
                      "--val", out / "coherence/coherence_val.jsonl", "--token-mapping", out / "coherence/token_mapping.json",
                      "--output-dir", models / "coherence", "--epochs", 30, "--batch-size", 64,
                      "--gradient-accumulation-steps", spec["grad_accumulation"], "--learning-rate", 0.0001,
                      "--warmup-steps", 1000, "--max-seq-len", 32)
        elif name == "availability":
            target = models / "availability"
            if have(target / "author_embeddings.pt"):
                continue
            train = ["--dataset", out / "availability", "--output-dir", target, "--batch-size", 4096, "--epochs", 100]
            if have(target / "last.pt"):
                train.append("--resume")
            import torch
            gpus = torch.cuda.device_count()
            command = ([sys.executable, "-m", "torch.distributed.run", "--standalone", f"--nproc_per_node={gpus}",
                        "-m", "generation.train_availability", *train] if gpus > 1
                       else [sys.executable, "method/alien.py", "train-availability", *train])
            remaining = KAGGLE_HOURS * 3600 - (time.time() - started)
            try:
                run(*command, timeout=max(remaining, 60))
            except subprocess.TimeoutExpired:
                (out / "INCOMPLETE").write_text("availability training paused before the time limit\n")
                print("Pausing before Kaggle's time limit; progress is in last.pt. Run the command again to continue.")
                return
        elif name == "temporal":
            if not have(out / "results/temporal/results.json"):
                alien("temporal", "--clusters", v / "clusters_projected.json", "--coherence-model", models / "coherence",
                      "--availability-model", models / "availability", *year, "--device", "cuda",
                      "--output-dir", out / "results/temporal")
        elif name == "sample":
            if not have(out / "results/sample/k3"):
                alien("sample", "--coherence-model", models / "coherence", "--availability-model", models / "availability",
                      "--token-mapping", out / "coherence/token_mapping.json", "--ks", 3, "--exhaustive-ks", 3,
                      "--betas", *BETAS, "--top-k", 5000, "--device", "cuda", "--output-dir", out / "results/sample")
            for beta in BETAS:
                run(sys.executable, "-m", "gnn_lib.filter_by_bucket", "--results",
                    out / f"results/sample/k3/beta_{beta}/results.json", "--clusters", v / "clusters_0.80.json", "--db", DB)
        elif name == "names":
            # The original cluster command, rerun without --skip-naming on its saved clustering and embeddings,
            # names the clusters it left unnamed; reassign-noise then copies the names into the 80% vocabulary.
            vocab = v / "clusters_0.80.json"
            before = [a["cluster"] for a in json.loads(vocab.read_text())["atom_assignments"]]
            if any(c["name"].startswith("Cluster ") for c in json.loads(vocab.read_text())["clusters"].values()):
                alien("cluster", "--papers-dir", "papers", "--db", DB, *year, *spec["cluster"],
                      "--max-concurrent-naming", 5, "--output", v / "clusters.json")
                alien("reassign-noise", "--clusters", v / "clusters.json", "--embeddings-path", v / "clusters.npy",
                      "--checkpoints", "0.80", "--output-dir", v)
            after = json.loads(vocab.read_text())
            assert [a["cluster"] for a in after["atom_assignments"]] == before, \
                "naming changed the atom assignments the models were trained on"
            unnamed = sum(c["name"].startswith("Cluster ") for c in after["clusters"].values())
            print(f"{len(after['clusters']) - unnamed} of {len(after['clusters'])} atoms named"
                  + (f"; {unnamed} failed, rerun to retry" if unnamed else ""))
        elif name == "proposals":
            for beta in BETAS:
                alien("reconstruct", "--method", "inference", "--clusters", v / "clusters_0.80.json",
                      "--results", out / f"results/sample/k3/beta_{beta}/filtered_results.json", "--top-k", 20,
                      "--output-dir", out / "proposals", "--cache-dir", out / "proposals/cache")
        else:
            sys.exit(f"unknown stage {name}")


COMMANDS = {
    "build": cmd_build, "atomize": cmd_atomize, "upload": cmd_upload,
    "validate": lambda a: cmd_kaggle("validate", a), "final": lambda a: cmd_kaggle("final", a),
    "check": cmd_check, "stage": stage,
}


def main() -> None:
    os.chdir(ROOT)
    load_env()
    if len(sys.argv) < 2 or sys.argv[1] not in COMMANDS:
        sys.exit(__doc__)
    COMMANDS[sys.argv[1]](sys.argv[2:])


if __name__ == "__main__":
    main()
