#!/usr/bin/env python3
"""Build or extend the corpus defined in corpus.yaml from OpenAlex.

Writes paper and author metadata into the repository's SQLite schema
(data/gnn-papers.db, method/crawlers/db/schema.py) and exports papers_all.tsv, the
`paper_id<TAB>pdf_url` list that atomization reads. Incremental: a bucket is
fetched only when it is new or its definition changed, and papers already in
the corpus are always kept (`--prune` drops papers of buckets removed from
corpus.yaml). Each bucket is searched twice: training years
[start, holdout_from - 1] up to its target, and holdout years [holdout_from,
today] up to target x holdout_share.

Every kept paper has canonical OpenAlex author IDs and a PDF that downloads:
arXiv, a free link whose first bytes are `%PDF`, or, when free PDFs run out,
OpenAlex's stored copy ($0.01, paid by the OpenAlex key at atomization time).

    set -a; source .env; set +a
    python gnn.py build --dry-run    # show what would be added
    python gnn.py build
"""
import argparse
import asyncio
import datetime
import hashlib
import json
import math
import os
import re
import shutil
import sqlite3
import tempfile
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import aiohttp
import yaml

from crawlers.db.schema import init_database

OPENALEX_WORKS = "https://api.openalex.org/works"
BASE_FILTER = "is_oa:true,language:en,type:article|preprint|conference-paper"
SELECT = ("id,doi,display_name,publication_year,authorships,best_oa_location,"
          "locations,primary_location,abstract_inverted_index,keywords,has_content")
GROUPS = {"core", "bridge", "math"}
AUTHOR_EXPANSION = "PASS2"
ARXIV_ID = re.compile(r"arxiv\.org/(?:abs|pdf)/([^?#\s]+?)(?:v\d+)?(?:\.pdf)?/?$", re.I)
ARXIV_DOI = re.compile(r"10\.48550/arxiv\.(.+)$", re.I)
ALL = 10**9             # `target: all` takes every matching paper with a downloadable PDF
COST_PER_PAPER = 0.011  # measured Gemini batch cost per atomized paper (3.8 Flash, December 2026)

# Bookkeeping beside the original schema; the repository's code never reads these tables.
EXTRA_SCHEMA = """
CREATE TABLE IF NOT EXISTS corpus_buckets (
    code TEXT PRIMARY KEY, fingerprint TEXT NOT NULL, built_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS paper_buckets (
    paper_id TEXT NOT NULL, bucket TEXT NOT NULL, PRIMARY KEY (paper_id, bucket)
);
"""


@dataclass(frozen=True)
class Bucket:
    code: str
    group: str
    query: str
    target: int


@dataclass(frozen=True)
class Config:
    start: int
    holdout_from: int
    holdout_share: float
    buckets: list
    expansion: dict

    @property
    def training_years(self) -> str:
        return f"{self.start}-{self.holdout_from - 1}"

    @property
    def holdout_years(self) -> str:
        return f"{self.holdout_from}-{datetime.date.today().year}"


def load_config(path: Path) -> Config:
    raw = yaml.safe_load(path.read_text())
    years = raw["years"]
    start, holdout_from = int(years["start"]), int(years["holdout_from"])
    if not start < holdout_from <= datetime.date.today().year:
        sys.exit(f"{path}: need start < holdout_from <= this year")
    default_target = int(raw.get("default_target", 500))
    buckets = []
    for code, spec in (raw.get("buckets") or {}).items():
        code = str(code)
        if spec.get("group") not in GROUPS:
            sys.exit(f"{path}: bucket {code} needs group: one of {sorted(GROUPS)}")
        if not spec.get("query"):
            sys.exit(f"{path}: bucket {code} needs a query")
        if code == AUTHOR_EXPANSION:
            sys.exit(f"{path}: {AUTHOR_EXPANSION} is reserved for author expansion")
        target = spec.get("target", default_target)
        buckets.append(Bucket(code, spec["group"], spec["query"], ALL if str(target).lower() == "all" else int(target)))
    expansion = dict(from_groups=["core", "bridge"], authors=250, target=700) | (raw.get("author_expansion") or {})
    if set(expansion["from_groups"]) - GROUPS:
        sys.exit(f"{path}: author_expansion.from_groups must be among {sorted(GROUPS)}")
    share = float(raw.get("holdout_share", 0.15))
    if not 0 <= share <= 1:
        sys.exit(f"{path}: holdout_share must be between 0 and 1")
    return Config(start, holdout_from, share, buckets, expansion)


def fingerprint(*parts) -> str:
    return hashlib.sha256(json.dumps(parts, sort_keys=True).encode()).hexdigest()[:16]


def openalex_get(params: dict, args) -> dict:
    """GET one OpenAlex page, retrying rate limits and server errors."""
    params = dict(params)
    if args.mailto:
        params["mailto"] = args.mailto
    if args.api_key:
        params["api_key"] = args.api_key
    url = f"{OPENALEX_WORKS}?{urllib.parse.urlencode(params)}"
    for attempt in range(6):
        try:
            with urllib.request.urlopen(url, timeout=60) as response:
                return json.load(response)
        except urllib.error.HTTPError as error:
            if error.code not in (429, 500, 502, 503, 504):
                raise SystemExit(f"OpenAlex {error.code}: {error.read()[:500]!r}\n{url}")
        except (urllib.error.URLError, TimeoutError):
            pass
        time.sleep(2 ** attempt)
    raise SystemExit(f"OpenAlex kept failing: {url}")


def fetch_works(bucket_filter: str, sort: str, limit: int, args) -> list[dict]:
    """Cursor through a filtered work listing until `limit` works or the end."""
    works, cursor = [], "*"
    while cursor and len(works) < limit:
        page = openalex_get(dict(filter=bucket_filter, sort=sort, select=SELECT,
                                 cursor=cursor, **{"per-page": 200}), args)
        works.extend(page["results"])
        cursor = page["meta"].get("next_cursor") if page["results"] else None
        time.sleep(0.1)
    return works[:limit]


def cached_fetch(name: str, bucket_filter: str, sort: str, limit: int, args) -> list[dict]:
    """Fetch works once per bucket and reuse them on later runs."""
    path = args.cache_dir / f"{name}.json"
    if path.exists():
        cached = json.loads(path.read_text())
        if (cached["filter"] == bucket_filter and cached.get("select") == SELECT and not args.refresh
                and (len(cached["works"]) >= limit or cached["exhausted"])):
            return cached["works"][:limit]
    works = fetch_works(bucket_filter, sort, limit, args)
    path.write_text(json.dumps(dict(filter=bucket_filter, select=SELECT, works=works,
                                    exhausted=len(works) < limit)))
    return works


def short_id(openalex_url: str) -> str:
    return openalex_url.rsplit("/", 1)[-1]


def pdf_url_of(work: dict) -> tuple[str | None, bool]:
    """Pick a PDF URL, preferring arXiv. Returns (url, is_arxiv)."""
    doi_match = ARXIV_DOI.search(work.get("doi") or "")
    if doi_match:
        return f"https://arxiv.org/pdf/{doi_match.group(1)}", True
    for location in work.get("locations") or []:
        for url in (location.get("pdf_url"), location.get("landing_page_url")):
            arxiv_match = ARXIV_ID.search(url or "")
            if arxiv_match:
                return f"https://arxiv.org/pdf/{arxiv_match.group(1)}", True
    best = work.get("best_oa_location") or {}
    if best.get("pdf_url"):
        return best["pdf_url"], False
    for location in work.get("locations") or []:
        if location.get("is_oa") and location.get("pdf_url"):
            return location["pdf_url"], False
    return None, False


def author_ids_of(work: dict) -> list[tuple[str, str | None]]:
    """Canonical OpenAlex author IDs with display names, in byline order."""
    authors = []
    for authorship in work.get("authorships") or []:
        author = authorship.get("author") or {}
        if author.get("id"):
            authors.append((short_id(author["id"]), author.get("display_name")))
    return authors


async def pdf_flags(urls: list[str], workers: int, mailto: str) -> list[bool]:
    """Whether the first KiB served at each URL contains the `%PDF` header.

    Uses an aiohttp session configured like `atomize`'s, since some publishers
    answer it with a bot challenge while serving other clients the PDF.
    """
    semaphore = asyncio.Semaphore(workers)
    timeout = aiohttp.ClientTimeout(total=30, connect=10)

    async def one(session: aiohttp.ClientSession, url: str) -> bool:
        async with semaphore:
            try:
                async with session.get(url, timeout=timeout) as response:
                    return response.status == 200 and b"%PDF" in await response.content.read(1024)
            except Exception:
                return False

    async with aiohttp.ClientSession() as session:
        return await asyncio.gather(*(one(session, url) for url in urls))


class PdfChecker:
    """Memoized PDF checks; arXiv is trusted or checked one request per 3 s."""

    def __init__(self, args):
        self.args = args
        self.path = args.cache_dir / "pdf_checks.json"
        self.results = json.loads(self.path.read_text()) if self.path.exists() else {}

    def check(self, candidates: list[tuple[str, bool]]) -> list[bool]:
        unknown = [url for url, arxiv in candidates
                   if url not in self.results and (not arxiv or self.args.verify_arxiv)]
        publisher = [url for url in unknown if "arxiv.org" not in url]
        flags = asyncio.run(pdf_flags(publisher, self.args.workers, self.args.mailto))
        self.results.update(zip(publisher, flags))
        for url in unknown:
            if url not in self.results:
                self.results[url] = asyncio.run(pdf_flags([url], 1, self.args.mailto))[0]
                time.sleep(3)
        self.path.write_text(json.dumps(self.results))
        return [self.results.get(url, True) for url, _ in candidates]


def openalex_pdf_url(work: dict) -> str | None:
    """OpenAlex's stored copy of the PDF, when it has one (download needs the API key)."""
    if (work.get("has_content") or {}).get("pdf"):
        return f"https://content.openalex.org/works/{short_id(work['id'])}.pdf"
    return None


def select_papers(code: str, works: list[dict], target: int, seen: set, checker: PdfChecker,
                  rescue: bool, label: str = "") -> list[dict]:
    """Keep up to `target` unseen works with authors and a downloadable PDF.

    Works with a verified free PDF come first, in relevance order. With
    `rescue`, any remaining gap is filled with OpenAlex's paid stored copies of
    works whose free link is missing or fails, so copies are bought only when
    free PDFs run out.
    """
    usable, listed = [], set()
    for work in works:
        work_id = short_id(work["id"])
        url, arxiv = pdf_url_of(work)
        rescue_url = openalex_pdf_url(work) if rescue else None
        if (work_id in seen or work_id in listed or not (url or rescue_url)
                or not work.get("display_name") or not author_ids_of(work)):
            continue
        listed.add(work_id)
        usable.append((work, url, arxiv, rescue_url))

    free, fallback, checked = [], [], 0
    while len(free) < target and checked < len(usable):
        batch = usable[checked:checked + 100]
        checked += len(batch)
        flags = iter(checker.check([(url, arxiv) for _, url, arxiv, _ in batch if url]))
        for work, url, _, rescue_url in batch:
            if url and next(flags):
                free.append(dict(work=work, pdf_url=url, bucket=code))
            elif rescue_url:
                fallback.append(dict(work=work, pdf_url=rescue_url, bucket=code))
    if rescue:
        # Works never reached by the free pass can still be rescued.
        fallback += [dict(work=w, pdf_url=r, bucket=code) for w, _, _, r in usable[checked:] if r]
    kept = free[:target] + fallback[:max(0, target - len(free))]
    seen.update(short_id(paper["work"]["id"]) for paper in kept)
    rescued_note = f", {len(kept) - len(free[:target])} via OpenAlex copy" if rescue else ""
    print(f"  {label or code}: added {len(kept)}/{'all' if target >= 10**8 else target} "
          f"({len(works)} fetched, {len(usable)} with a PDF source and authors{rescued_note})")
    return kept


def interleave(papers: list[dict]) -> list[dict]:
    """Order papers so every prefix keeps each bucket's proportion."""
    by_bucket: dict[str, list[dict]] = {}
    for paper in papers:
        by_bucket.setdefault(paper["bucket"], []).append(paper)
    keyed = [((index + 0.5) / len(members), paper["bucket"], paper)
             for members in by_bucket.values() for index, paper in enumerate(members)]
    return [paper for _, _, paper in sorted(keyed, key=lambda item: item[:2])]


def abstract_of(work: dict) -> str | None:
    inverted = work.get("abstract_inverted_index")
    if not inverted:
        return None
    positions = {position: word for word, spots in inverted.items() for position in spots}
    return " ".join(positions[i] for i in sorted(positions))




class Corpus:
    """The SQLite corpus: the repository's schema plus bucket bookkeeping."""

    def __init__(self, path: Path):
        self.conn = init_database(str(path))
        self.conn.executescript(EXTRA_SCHEMA)
        if not self.conn.execute("SELECT 1 FROM paper_buckets LIMIT 1").fetchone():
            # A corpus built before bucket bookkeeping: each paper's bucket is its `conference`.
            self.conn.execute("INSERT OR IGNORE INTO paper_buckets SELECT paper_id, conference FROM papers")
        self.ids = {row[0] for row in self.conn.execute("SELECT paper_id FROM papers")}

    def built(self, code: str) -> str | None:
        row = self.conn.execute("SELECT fingerprint FROM corpus_buckets WHERE code = ?", (code,)).fetchone()
        return row[0] if row else None

    def mark_built(self, code: str, print_: str) -> None:
        self.conn.execute("INSERT OR REPLACE INTO corpus_buckets VALUES (?, ?, ?)",
                          (code, print_, datetime.date.today().isoformat()))

    def members(self, code: str, years: str) -> int:
        first, last = map(int, years.split("-"))
        return self.conn.execute(
            "SELECT COUNT(*) FROM paper_buckets pb JOIN papers p USING (paper_id) "
            "WHERE pb.bucket = ? AND p.venue_year BETWEEN ? AND ?", (code, first, last)).fetchone()[0]

    def record_matches(self, code: str, works: list[dict]) -> None:
        """Remember that papers already in the corpus also match this bucket."""
        self.conn.executemany("INSERT OR IGNORE INTO paper_buckets VALUES (?, ?)",
                              [(short_id(w["id"]), code) for w in works if short_id(w["id"]) in self.ids])

    def add(self, papers: list[dict]) -> None:
        for paper in papers:
            work = paper["work"]
            paper_id = short_id(work["id"])
            source = ((work.get("primary_location") or {}).get("source") or {}).get("display_name")
            keywords = ", ".join(k["display_name"] for k in work.get("keywords") or [])
            self.conn.execute(
                "INSERT INTO papers (paper_id, title, abstract, keywords, pdf_url, conference, "
                "venue_year, venue_track) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (paper_id, work["display_name"], abstract_of(work), keywords or None,
                 paper["pdf_url"], paper["bucket"], work["publication_year"], source))
            self.conn.execute("INSERT OR IGNORE INTO paper_buckets VALUES (?, ?)", (paper_id, paper["bucket"]))
            for position, (author_id, name) in enumerate(author_ids_of(work)):
                self.conn.execute("INSERT OR IGNORE INTO authors (author_id, display_name) VALUES (?, ?)",
                                  (author_id, name))
                self.conn.execute("INSERT OR IGNORE INTO paper_authors VALUES (?, ?, ?)",
                                  (paper_id, author_id, position))
            self.ids.add(paper_id)

    def top_authors(self, buckets: list[str], years: str, n: int) -> list[str]:
        first, last = map(int, years.split("-"))
        marks = ",".join("?" * len(buckets))
        rows = self.conn.execute(
            f"SELECT pa.author_id, COUNT(DISTINCT pa.paper_id) AS n FROM paper_authors pa "
            f"JOIN papers p USING (paper_id) WHERE p.venue_year BETWEEN ? AND ? AND pa.paper_id IN "
            f"(SELECT paper_id FROM paper_buckets WHERE bucket IN ({marks})) "
            f"GROUP BY pa.author_id ORDER BY n DESC, pa.author_id LIMIT ?", (first, last, *buckets, n))
        return [row[0] for row in rows]

    def prune(self, keep: set[str]) -> int:
        """Drop papers none of whose buckets is still defined; returns how many."""
        doomed = [row[0] for row in self.conn.execute(
            "SELECT paper_id FROM paper_buckets GROUP BY paper_id "
            f"HAVING SUM(bucket IN ({','.join('?' * len(keep))})) = 0", tuple(keep))]
        for table in ("paper_buckets", "paper_authors", "papers"):
            self.conn.executemany(f"DELETE FROM {table} WHERE paper_id = ?", [(p,) for p in doomed])
        self.conn.execute(f"DELETE FROM corpus_buckets WHERE code NOT IN ({','.join('?' * len(keep))})", tuple(keep))
        self.ids -= set(doomed)
        return len(doomed)

    def export_tsv(self, path: Path) -> int:
        """Write `paper_id<TAB>pdf_url`, interleaved so any prefix keeps bucket proportions."""
        rows = [dict(work={"id": pid}, pdf_url=url, bucket=bucket)
                for pid, url, bucket in self.conn.execute("SELECT paper_id, pdf_url, conference FROM papers ORDER BY rowid")]
        with open(path, "w") as tsv:
            for row in interleave(rows):
                tsv.write(f"{row['work']['id']}\t{row['pdf_url']}\n")
        return len(rows)


def fetch_period(code: str, query: str, years: str, need: int, corpus: Corpus, checker, args) -> list[dict]:
    """Search one bucket over one period; record matches; select up to `need` new papers."""
    if need <= 0:
        return []
    bucket_filter = f"title_and_abstract.search:{query},publication_year:{years},{BASE_FILTER}"
    limit = math.ceil(need * args.oversample)
    works = cached_fetch(f"{code}_{years}", bucket_filter, "relevance_score:desc", limit, args)
    corpus.record_matches(code, works)
    gap = need - corpus.members(code, years)
    if gap <= 0:
        print(f"  {code} {years}: {corpus.members(code, years)} papers, target {'all' if need == ALL else need} reached")
        return []
    return select_papers(code, works, gap, corpus.ids, checker, rescue=not args.no_rescue, label=f"{code} {years}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", type=Path, default=Path("corpus.yaml"))
    p.add_argument("--db", type=Path, default=Path("data/gnn-papers.db"))
    p.add_argument("--tsv", type=Path, default=Path("papers_all.tsv"))
    p.add_argument("--papers-dir", type=Path, default=Path("papers"), help="Atomization outputs, to count what is left")
    p.add_argument("--dry-run", action="store_true", help="Show what would be added without writing anything")
    p.add_argument("--refresh", action="store_true",
                   help="Re-search every bucket, bypassing the cache, to pick up newly published papers")
    p.add_argument("--prune", action="store_true", help="Drop papers whose buckets were removed from the config")
    p.add_argument("--oversample", type=float, default=3.0,
                   help="Works fetched per wanted paper, to absorb missing or broken PDFs")
    p.add_argument("--no-rescue", action="store_true", help="Never use OpenAlex's paid PDF copies")
    p.add_argument("--verify-arxiv", action="store_true", help="Also check arXiv PDFs (one request per 3 s)")
    p.add_argument("--workers", type=int, default=16, help="Concurrent non-arXiv PDF checks")
    p.add_argument("--mailto", help="Optional contact address for OpenAlex and PDF hosts")
    p.add_argument("--api-key", default=os.environ.get("OPENALEX_API_KEY"))
    p.add_argument("--cache-dir", type=Path, default=Path("data/openalex_cache"))
    args = p.parse_args()

    config = load_config(args.config)
    args.cache_dir.mkdir(parents=True, exist_ok=True)
    db = args.db
    if args.dry_run and args.db.exists():   # work on a copy so the real corpus is never locked or touched
        db = Path(tempfile.mkdtemp()) / args.db.name
        shutil.copy2(args.db, db)
    corpus, checker = Corpus(db), PdfChecker(args)
    before = len(corpus.ids)
    print(f"Corpus {args.db}: {before:,} papers | training {config.training_years}, holdout {config.holdout_years}")

    defined = {b.code for b in config.buckets} | {AUTHOR_EXPANSION}
    stored = {row[0] for row in corpus.conn.execute("SELECT DISTINCT bucket FROM paper_buckets")}
    for code in sorted(stored - defined):
        n = corpus.conn.execute("SELECT COUNT(*) FROM paper_buckets WHERE bucket = ?", (code,)).fetchone()[0]
        print(f"  {code}: not in {args.config}; its {n} papers are kept" + ("" if args.prune else " (--prune drops them)"))
    if args.prune:
        print(f"  pruned {corpus.prune(defined)} papers")
    corpus.conn.commit()

    added = Counter()
    for bucket in config.buckets:
        print_ = fingerprint(bucket.query, bucket.target, config.start, config.holdout_from, config.holdout_share, BASE_FILTER)
        if corpus.built(bucket.code) == print_ and not args.refresh:
            print(f"  {bucket.code}: unchanged")
            continue
        new = fetch_period(bucket.code, bucket.query, config.training_years, bucket.target, corpus, checker, args)
        holdout_target = ALL if bucket.target == ALL else round(bucket.target * config.holdout_share)
        new += fetch_period(bucket.code, bucket.query, config.holdout_years, holdout_target, corpus, checker, args)
        corpus.add(new)
        added[bucket.code] += len(new)
        corpus.mark_built(bucket.code, print_)
        corpus.conn.commit()   # one bucket at a time: readers are never blocked long, progress survives interruptions

    sources = sorted(b.code for b in config.buckets if b.group in config.expansion["from_groups"])
    expansion_print = fingerprint(config.expansion, config.training_years, [corpus.built(c) for c in sources])
    if corpus.built(AUTHOR_EXPANSION) == expansion_print and not args.refresh:
        print(f"  {AUTHOR_EXPANSION} (author expansion): unchanged")
    else:
        authors = corpus.top_authors(sources, config.training_years, int(config.expansion["authors"]))
        works = []
        for start in range(0, len(authors), 50):
            chunk = "|".join(authors[start:start + 50])
            expansion_filter = f"authorships.author.id:{chunk},publication_year:{config.training_years},{BASE_FILTER}"
            per_chunk = math.ceil(int(config.expansion["target"]) * args.oversample / math.ceil(len(authors) / 50))
            works += cached_fetch(f"{AUTHOR_EXPANSION}_{config.training_years}_{start // 50:02d}", expansion_filter,
                                  "cited_by_count:desc", per_chunk, args)
        corpus.record_matches(AUTHOR_EXPANSION, works)
        gap = int(config.expansion["target"]) - corpus.members(AUTHOR_EXPANSION, config.training_years)
        new = (select_papers(AUTHOR_EXPANSION, works, gap, corpus.ids, checker, rescue=False,
                             label=f"{AUTHOR_EXPANSION} {config.training_years}") if gap > 0 else [])
        if gap <= 0:
            print(f"  {AUTHOR_EXPANSION} (author expansion): target {config.expansion['target']} reached")
        corpus.add(new)
        added[AUTHOR_EXPANSION] += len(new)
        corpus.mark_built(AUTHOR_EXPANSION, expansion_print)
        corpus.conn.commit()

    total = len(corpus.ids)
    print(f"\nAdded {total - before:,} papers ({', '.join(f'{c} +{n}' for c, n in added.items() if n) or 'none'}); "
          f"corpus now {total:,}")
    if args.dry_run:
        print(f"Dry run on a copy ({db}): {args.db} and {args.tsv} unchanged.")
        return
    corpus.conn.commit()
    corpus.export_tsv(args.tsv)
    pending = [pid for pid in corpus.ids if not (args.papers_dir / pid / "refined_ideas.json").exists()]
    print(f"Wrote {args.db} and {args.tsv}. Papers not yet atomized: {len(pending):,} "
          f"(about ${len(pending) * COST_PER_PAPER:.0f} with `python gnn.py atomize`)")


if __name__ == "__main__":
    main()
