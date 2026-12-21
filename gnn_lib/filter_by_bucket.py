#!/usr/bin/env python3
"""Keep sampled atom sets that pair an anchor atom with an external atom.

An atom belongs to a group (core, bridge, math in corpus.yaml) when at least
--min-share of its member atoms come from papers that matched a bucket of that
group. A paper counts for every bucket it matched (table paper_buckets written
by build_corpus.py), not only the one it is filed under. The output keeps the
results.json schema, so `reconstruct` reads it directly.
"""
import argparse
import json
import sqlite3
from collections import Counter, defaultdict
from pathlib import Path

import yaml


def paper_groups(db: Path, config: Path) -> dict[str, set[str]]:
    group_of = {str(code): spec["group"] for code, spec in yaml.safe_load(config.read_text())["buckets"].items()}
    with sqlite3.connect(f"file:{db.resolve()}?mode=ro", uri=True) as conn:
        tables = {row[0] for row in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        query = ("SELECT paper_id, bucket FROM paper_buckets" if "paper_buckets" in tables
                 else "SELECT paper_id, conference FROM papers")
        groups = defaultdict(set)
        for paper_id, bucket in conn.execute(query):
            if bucket in group_of:
                groups[paper_id].add(group_of[bucket])
    return groups


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results", type=Path, required=True, help="results.json from `sample`")
    p.add_argument("--clusters", type=Path, required=True, help="Clustering whose atoms were sampled")
    p.add_argument("--db", type=Path, default=Path("data/gnn-papers.db"))
    p.add_argument("--config", type=Path, default=Path("corpus.yaml"))
    p.add_argument("--anchor", nargs="+", default=["core"], help="Groups counted as anchors")
    p.add_argument("--external", nargs="+", default=["math"], help="Groups counted as external")
    p.add_argument("--min-share", type=float, default=0.5)
    p.add_argument("--output", type=Path, help="Defaults to filtered_results.json beside --results")
    args = p.parse_args()

    clusters = json.loads(args.clusters.read_text())
    groups = paper_groups(args.db, args.config)
    counts, sizes = defaultdict(Counter), Counter()
    for row in clusters["atom_assignments"]:
        if row["cluster"] != -1:
            sizes[row["cluster"]] += 1
            counts[row["cluster"]].update(groups.get(row["paper_id"], ()))

    def in_group(atom: int, wanted: list[str]) -> bool:
        return sum(counts[atom][g] for g in wanted) >= args.min_share * sizes[atom]

    anchor = {a for a in sizes if in_group(a, args.anchor)}
    external = {a for a in sizes if in_group(a, args.external)}
    print(f"{len(sizes)} atoms: {len(anchor)} anchor ({'+'.join(args.anchor)}), "
          f"{len(external)} external ({'+'.join(args.external)})")

    results = json.loads(args.results.read_text())
    kept = [s for s in results["top_k_sequences"]
            if anchor & set(s["cluster_ids"]) and external & set(s["cluster_ids"])]
    results["top_k_sequences"] = kept
    results["bucket_filter"] = dict(anchor=args.anchor, external=args.external, min_share=args.min_share)
    output = args.output or args.results.with_name("filtered_results.json")
    output.write_text(json.dumps(results, indent=2))
    print(f"Kept {len(kept)} of the sampled sets; saved {output}")


if __name__ == "__main__":
    main()
