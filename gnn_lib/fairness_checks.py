#!/usr/bin/env python3
"""Check that the frozen vocabulary represents the 2025+ holdout fairly.

Run after `cluster --max-venue-year 2024`, `reassign-noise` and `project`.
Reports the vocabulary shape, how many holdout atoms map onto it (overall and
per corpus bucket), how close mapped holdout atoms sit to their atoms compared
with training atoms, the temporal test targets that result, and a sample of
holdout atoms beside the training atoms nearest to them for manual reading.
"""
import argparse
import json
import random
import sqlite3
from collections import Counter
from pathlib import Path

import numpy as np

from generation.temporal import find_targets, paper_atom_sets


def quantiles(values) -> str:
    values = np.asarray(values)
    if not len(values):
        return "n/a"
    p10, p50, p90 = np.percentile(values, [10, 50, 90])
    return f"p10 {p10:.3f}  median {p50:.3f}  p90 {p90:.3f}  (n={len(values):,})"


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--vocab", type=Path, default=Path("data/gnn/clusters_0.80.json"))
    p.add_argument("--embeddings", type=Path, default=Path("data/gnn/clusters.npy"))
    p.add_argument("--projected", type=Path, default=Path("data/gnn/clusters_2024.json"))
    p.add_argument("--db", type=Path, default=Path("data/gnn-papers.db"))
    p.add_argument("--max-venue-year", type=int, default=2024)
    p.add_argument("--k", type=int, default=3)
    p.add_argument("--spot-checks", type=int, default=20)
    p.add_argument("--report", type=Path, default=Path("data/gnn/fairness_report.json"))
    args = p.parse_args()

    vocab = json.loads(args.vocab.read_text())
    projected = json.loads(args.projected.read_text())
    embeddings = np.load(args.embeddings)
    with sqlite3.connect(f"file:{args.db.resolve()}?mode=ro", uri=True) as conn:
        bucket = dict(conn.execute("SELECT paper_id, conference FROM papers"))

    earlier = vocab["atom_assignments"]
    later = projected["atom_assignments"][len(earlier):]
    assert len(embeddings) == len(earlier), "embeddings do not belong to this vocabulary"
    tau = vocab["summary"]["noise_reassignment"]["min_similarity"]

    # Vocabulary shape
    sizes = Counter(a["cluster"] for a in earlier if a["cluster"] != -1)
    base = np.array([a["base_cluster"] for a in earlier])
    final = np.array([a["cluster"] for a in earlier])
    print("== Vocabulary (papers up to", args.max_venue_year, ")")
    print(f"  atoms in vocabulary: {len(sizes)}  | training atoms: {len(earlier):,}")
    print(f"  HDBSCAN noise: {np.mean(base == -1):.1%}  -> after reassignment: {np.mean(final == -1):.1%}"
          f"  | threshold tau = {tau:.4f}")
    print(f"  cluster sizes: min {min(sizes.values())}, median {int(np.median(list(sizes.values())))}, "
          f"max {max(sizes.values())}")

    # Similarities: training atoms to their own centroid vs mapped holdout atoms
    ids = np.array(sorted(set(base) - {-1}))
    centroids = np.stack([embeddings[base == c].mean(axis=0) for c in ids])
    centroids /= np.linalg.norm(centroids, axis=1, keepdims=True)
    row = {c: i for i, c in enumerate(ids)}
    member = base != -1
    member_sim = np.einsum("ij,ij->i", embeddings[member], centroids[[row[c] for c in base[member]]])
    reassigned = (base == -1) & (final != -1)
    reassigned_sim = np.einsum("ij,ij->i", embeddings[reassigned], centroids[[row[c] for c in final[reassigned]]])
    later_sim = np.array([a["similarity"] for a in later])
    mapped = np.array([a["cluster"] != -1 for a in later])
    print("\n== Similarity to the assigned atom's centroid")
    print("  training, original members:", quantiles(member_sim))
    print("  training, reassigned noise:", quantiles(reassigned_sim))
    print("  holdout, mapped           :", quantiles(later_sim[mapped]))
    print("  holdout, all (best match) :", quantiles(later_sim))

    # Coverage of the holdout
    print(f"\n== Holdout atoms mapped onto the frozen vocabulary: {mapped.mean():.1%} of {len(later):,} "
          "(the paper reports 73.6%)")
    per_bucket = {}
    for b in sorted({bucket.get(a["paper_id"]) for a in later}, key=str):
        flags = [m for a, m in zip(later, mapped) if bucket.get(a["paper_id"]) == b]
        per_bucket[b] = (float(np.mean(flags)), len(flags))
        print(f"    bucket {b}: {np.mean(flags):.1%} of {len(flags)} atoms")
    distinct = Counter(len({a["cluster"] for a in later if a["paper_id"] == pid and a["cluster"] != -1})
                       for pid in {a["paper_id"] for a in later})
    print("  holdout papers by number of distinct mapped atoms:", dict(sorted(distinct.items())))

    # Temporal test targets, exactly as `alien.py temporal` builds them
    earlier_sets, later_sets = paper_atom_sets(projected, args.max_venue_year)
    targets = find_targets(earlier_sets, later_sets, args.k)
    recurring = sum(t["recurring"] for t in targets)
    novel = sum(t["strictly_novel"] for t in targets)
    print(f"\n== Temporal test targets (holdout papers with exactly {args.k} distinct mapped atoms)")
    print(f"  {len(targets)} distinct target sets: {recurring} recurring, {len(targets) - recurring} exact-new, "
          f"{novel} strictly novel  (the paper: 2,424 / 299 / 2,125 / 1,411)")

    # Manual spot check: holdout atom beside the closest training atoms of its assigned atom
    texts = [a["text"] for a in earlier]
    random.seed(0)
    sample = random.sample([i for i, m in enumerate(mapped) if m], min(args.spot_checks, int(mapped.sum())))
    from sentence_transformers import SentenceTransformer  # only needed for the spot check
    model = SentenceTransformer(projected["summary"]["projection"]["embedding_model"])
    vectors = model.encode([later[i]["text"] for i in sample], normalize_embeddings=True)
    spot = []
    print(f"\n== Spot check: {len(sample)} random mapped holdout atoms and the nearest training atoms of their atom")
    for vec, i in zip(vectors, sample):
        cluster = later[i]["cluster"]
        members = np.where(final == cluster)[0]
        nearest = members[np.argsort(-(embeddings[members] @ vec))[:2]]
        spot.append(dict(holdout=later[i]["text"], cluster=cluster, similarity=later[i]["similarity"],
                         training=[texts[j] for j in nearest]))
        print(f"\n  [atom {cluster}, sim {later[i]['similarity']:.3f}] HOLDOUT: {later[i]['text'][:240]}")
        for j in nearest:
            print(f"      TRAIN: {texts[j][:240]}")

    report = dict(n_atoms=len(sizes), tau=tau, holdout_mapped=float(mapped.mean()),
                  holdout_mapped_by_bucket=per_bucket, targets=len(targets), recurring=recurring,
                  exact_new=len(targets) - recurring, strictly_novel=novel,
                  holdout_papers_by_mapped_atoms=dict(distinct), spot_checks=spot)
    args.report.write_text(json.dumps(report, indent=2))
    print(f"\nSaved {args.report}")


if __name__ == "__main__":
    main()
