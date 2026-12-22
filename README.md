# alien-space-gnn

Search for research directions that are **coherent but nobody is positioned to explore**, in graph
neural networks and the mathematics and physics of coarse-graining.

This project applies the method of
[*The Alien Space of Science: Sampling Coherent but Cognitively Unavailable Research Directions*](https://arxiv.org/abs/2603.01092)
([original code](https://github.com/alejandrohdez00/alien-space-of-science), MIT) to a new corpus.
The method is unchanged: papers become short "atoms" of knowledge, a coherence model learns which
atoms belong together, an author–atom model learns which combinations researchers are close to, and
combinations that are coherent yet unavailable become research proposals.

<p align="center"><img src="method/figures/figure1_page-0001.jpg" alt="The Alien Space method" width="85%"></p>

**The question here:** which plausible but unexplored combinations link GNN and protein ideas
(*core*: pooling, over-squashing, equivariance, protein models) with ideas from the mathematics of
coarse-graining (*math*: algebraic multigrid, Kron reduction, Laplacian renormalization, elastic
network models)? The corpus is defined in `corpus.yaml`; change the queries to point the method at
any other field.

Everything is driven by one CLI, `gnn.py`, written to be easy for people and coding agents alike.
Papers and atoms are built **locally**; models are trained and evaluated **on Kaggle** (free T4
GPUs).

```
gnn.py            the only command you run
corpus.yaml       your queries: which papers make up the corpus
.env.example      the three keys (copy to .env)
requirements.txt
gnn_lib/          our helpers that gnn.py calls: corpus builder, batch atomizer,
                  fairness checks, core x math filter
method/           the paper's code, unmodified, with the authors' own docs
                  (alien.py, atomization/, generation/, crawlers/); gnn.py runs it for you
```

Created locally and never committed: `.env`, `data/` (the paper database), `papers/` (atoms),
`papers_all.tsv`, `bundle_id.txt`, `runs/` (results from Kaggle), `build/` (scratch).

## Quickstart

```bash
git clone https://github.com/PDelos/alien-space-gnn && cd alien-space-gnn
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env               # fill in the three keys

python gnn.py build --dry-run      # what would be added
python gnn.py build                # fetch papers for new or edited queries
python gnn.py atomize              # turn new papers into atoms (Gemini)
python gnn.py check atoms          # sanity-check the atoms
python gnn.py upload "message"     # code + database + atoms -> private Kaggle dataset
python gnn.py validate             # Kaggle: is the method valid on this corpus? (temporal test)
python gnn.py check holdout temporal
python gnn.py final                # Kaggle: models on all papers -> research proposals
python gnn.py check final
```

## Keys

| Key | Used by | Where to get it |
|---|---|---|
| `OPENALEX_API_KEY` | `build` (search), `atomize` (paid PDF copies) | openalex.org account; free $1/day, prepaid credit for more |
| `GEMINI_API_KEY` | `atomize`; on Kaggle `final` | aistudio.google.com -> Get API key (prepaid billing) |
| `KAGGLE_API_TOKEN` | `upload`, `validate`, `final` | kaggle.com -> Settings -> API -> Create New Token |

Put them in `.env` (never committed; `gnn.py` reads it). Nothing needs to be set up on Kaggle: no
key ever leaves your machine except the Kaggle token used to talk to Kaggle. (Kaggle does not give
its secrets to notebooks pushed from the command line, so the Gemini calls of `final` run locally.)

## The two setups of the paper

The paper uses the same atoms in two independent pipelines. `gnn.py` runs each as its own command
and Kaggle notebook, with the repository's documented settings.

| | `validate`: temporal setup ([ADVANCED.md](method/ADVANCED.md)) | `final`: main setup ([README](method/README.md)) |
|---|---|---|
| Question | Does the ranking mean anything on this corpus? | Which combinations should we look at? |
| Papers | only before `years.holdout_from` | all papers |
| Vocabulary | `cluster --max-venue-year <cutoff> --skip-naming --min-cluster-size 15 --min-samples 15 --umap-neighbors 30 --umap-components 10` | `cluster` with the repository defaults (30 / 5 / 10 / 5) and Gemini names |
| Then | `reassign-noise` (80%), `project` the holdout, fairness report, **gate** | `reassign-noise` (80%) |
| Training | `make-datasets`, `make-availability`, `train-coherence` (grad. accumulation 1), `train-availability` | the same, `train-coherence` with grad. accumulation 2 |
| Evaluation | `temporal`: do top-ranked triplets appear in holdout papers above chance? | `sample` all triplets (beta 0.4 and 0.7), core x math filter, `reconstruct` proposals |
| Output | `runs/validate/` | `runs/final/` |

Run `validate` first: if the temporal test shows no enrichment, the proposals from `final` are not
backed by evidence on this corpus.

## Commands

### `python gnn.py build [--dry-run] [--refresh] [--prune]`
Reads `corpus.yaml`, writes `data/gnn-papers.db` and regenerates `papers_all.tsv`. Local, minutes,
cents of OpenAlex credit.

- **Which buckets are searched.** Each bucket's definition (query, target, years, filters) is
  hashed; the hash it was last built with is stored in table `corpus_buckets`. Unchanged buckets are
  skipped without any request. New or edited buckets are searched.
- **What a search does.** Two OpenAlex searches per bucket: training years `[start, holdout_from-1]`
  and holdout years `[holdout_from, today]`, sorted by relevance. Results are compared by OpenAlex ID
  with the database: papers already present are recorded as also matching this bucket (table
  `paper_buckets`), and new papers are added until the bucket holds `target` training papers and
  `target x holdout_share` holdout papers. Existing members count toward the target.
- **Which papers qualify.** Open access, English, article / preprint / conference paper, at least one
  OpenAlex author, and a PDF that downloads: arXiv first, then a free link whose first bytes are
  `%PDF` (checked with the same HTTP client atomization uses), and only when free PDFs run out,
  OpenAlex's stored copy (`content.openalex.org`, $0.01 each, charged when atomize downloads it).
- **A paper belongs to the first bucket that added it** (`papers.conference`), and to every bucket
  that matched it (`paper_buckets`; used by the core x math filter).
- `--dry-run` works on a temporary copy of the database. `--refresh` re-searches every bucket,
  bypassing the cache, to pick up newly published papers. Removing a bucket from `corpus.yaml` keeps
  its papers; `--prune` drops papers whose buckets are all gone. Papers are never re-fetched or
  re-atomized just because the build reruns.
- Ends with "Papers not yet atomized: N (about $X)".

### `python gnn.py atomize [--retry-failed CATEGORY ...]`
Runs the repository's three atomization prompts (blog from the PDF, ideas, rated and refined
ideas) through the Gemini Batch API on every paper of `papers_all.tsv` without
`papers/<id>/refined_ideas.json`. Local; hours for thousands of papers; about $0.011 per paper with
`gemini-3.8-flash` at thinking level `low` (batch prices, December 2026).

- Writes `papers/<id>/{blog.md, ideas.json, refined_ideas.json}` exactly as the original `method/alien.py atomize`.
- PDFs are cut at References/Appendix (max 30 pages), as in the repository.
- Resumable and never pays twice: state in `papers/_batch/state.json`; rerun after any interruption.
- Every failure is logged with a category in `papers/_batch/run.log` and retried up to 3 times; the
  final report is `papers/_batch/report.json`, the papers that gave up are in `failures.json`.
  Expect about 5% download failures (publishers blocking scripts: MDPI 403, IEEE 418, Cloudflare 520).
  `--retry-failed download_http_520 download_network` (or `all`) retries those later.
- Out of credit (Gemini 402): it waits and retries every minute, keeping the prepared request.
- Keep the machine awake (on Linux: `systemd-inhibit --what=handle-lid-switch:sleep:idle python gnn.py atomize`).
- **Without a batch API** (another provider, or live results): the original sequential atomizer is
  kept and produces the same files, one request per stage, through LiteLLM (any provider it supports):
  `python method/alien.py atomize papers_all.tsv --output-dir papers` (see
  [method/README.md](method/README.md)). Its model is `MODEL_NAME` at the top of
  `method/atomization/stages/{extract_blog,extract_ideas,rate_ideas}.py` (LiteLLM names, e.g. `gemini/gemini-3.8-flash`;
  the original `gemini-3-flash-preview` is retired).
  It costs about twice as much as batch with Gemini. Both write `papers/`, so the rest of the pipeline is unchanged.

### `python gnn.py upload [MESSAGE]`
Bundles the code (git-tracked + new files), `data/gnn-papers.db` and the atom files into the private
Kaggle dataset `<user>/alien-gnn-data` (a new version if it exists). Never includes `.env`, `runs/`,
PDFs or the OpenAlex cache. Writes `bundle_id.txt`: Kaggle runs resume only results
produced from the same upload, so stale results never mix with new data.

### `python gnn.py validate [--no-wait]` and `python gnn.py final [--no-wait]`
Push a one-cell notebook (`<user>/alien-gnn-validate`, `<user>/alien-gnn-final`) running
`python gnn.py stage <setup> ...` on a T4 GPU, wait (polling every minute), then copy the results into
`runs/validate/` or `runs/final/`. Without `--no-wait` this can take hours.

- **Stages** (each skips itself when its outputs exist):
  `validate`: vocab -> checks -> gate -> datasets -> coherence -> availability -> temporal.
  `final`: vocab -> datasets -> coherence -> availability -> sample on Kaggle, then **locally**
  names -> proposals (Gemini, CPU only, a few minutes): the original `cluster` command rerun on the
  downloaded clustering names the clusters Kaggle left unnamed (`--skip-naming`), `reassign-noise`
  copies the names into the 80% vocabulary (assignments are checked to be unchanged), and
  `reconstruct` writes the proposals. Rerunning `python gnn.py final` after a finished Kaggle run only
  redoes what is missing, e.g. clusters whose naming failed.
- **Gate** (`validate` only): stops before training if fewer than 60% of holdout atoms map onto the
  frozen vocabulary or there are fewer than 100 temporal targets.
- **Time limit.** Kaggle runs stop at 12 hours. Availability training pauses itself at 11 hours with
  progress in `last.pt` and leaves `runs/<setup>/INCOMPLETE`; run the same command again and it
  continues (finished stages are skipped). This only resumes results from the same upload.
- On failure the end of the Kaggle log is printed. If the run is still going (for example the laptop was
  closed while waiting), running the same command again re-attaches to it instead of starting another.
- `final`'s local part uses `GEMINI_API_KEY` from `.env` (names cost about $9 with the repository's
  `gemini-3.1-pro-preview`; 40 proposals about $2).

### `python gnn.py check [atoms|holdout|temporal|final]`
Free inspection of what exists; the default runs all four.

- `atoms`: papers atomized per bucket, atoms per paper, rating mix, length, phrases that signal
  context-dependent atoms, and six random atoms with their paper titles to read.
  Good: 4-5 atoms per paper, nothing flagged, random atoms faithful and understandable alone.
- `holdout`: the fairness report. Good: holdout mapped close to the paper's 73.6% and similar per
  bucket, holdout similarities like the training ones, hundreds of targets, spot checks matching.
- `temporal`: hits of holdout combinations in the top 1,000 / 10,000 triplets per beta, with
  enrichment over random and p-values, for all / recurring / exact-new / strictly novel targets.
  Good: enrichment clearly above 1 with small p-values, especially for strictly novel targets.
- `final`: the top core x math triplets per beta with atom names, and the proposals written.

## corpus.yaml

```yaml
years:
  start: 2010          # earliest publication year fetched
  holdout_from: 2025   # holdout = this year to today; vocabulary and validate models use earlier papers
holdout_share: 0.15    # holdout papers per bucket, as a share of its target
default_target: 500    # training papers per bucket unless it sets `target`
author_expansion:      # papers by the 250 most frequent core/bridge authors (training years)
  from_groups: [core, bridge]
  authors: 250
  target: 700          # 0 adds no more (papers already added stay)
buckets:
  1A:
    group: core        # core | bridge | math
    target: 400        # optional; `all` takes every matching paper (watch the cost)
    query: '("graph neural network" OR ...) AND ("graph pooling" OR ...)'
```

- Queries are OpenAlex `title_and_abstract.search` expressions: quoted phrases, `AND`, `OR`,
  parentheses; no commas. Test one with `python gnn.py build --dry-run`.
- `group` drives the core x math filter in `final`: an atom counts as core or math when at least half
  of its member atoms come from papers that matched a bucket of that group.
- Changing `years` or `holdout_share` changes every bucket's definition: all are searched again
  (existing papers are kept; only new ones are added).
- Every corpus change requires `upload`, `validate` and `final` again: new atoms change the vocabulary.

## Files

| Path | What it is |
|---|---|
| `gnn.py` | the CLI (and the stages run inside the Kaggle notebooks) |
| `corpus.yaml` | the corpus definition |
| `gnn_lib/build_corpus.py` | OpenAlex search, PDF checks, database and TSV |
| `gnn_lib/batch_atomize.py` | the repository's atomization through the Gemini Batch API |
| `gnn_lib/fairness_checks.py` | how the holdout maps onto the frozen vocabulary |
| `gnn_lib/filter_by_bucket.py` | keep sampled triplets with at least one core and one math atom |
| `data/gnn-papers.db` | papers, authors (OpenAlex IDs), `paper_authors`, `paper_buckets`, `corpus_buckets` |
| `papers_all.tsv` | `paper_id<TAB>pdf_url`, regenerated by `build` |
| `papers/<id>/` | atoms of each paper; `papers/_batch/` holds atomization state, logs and reports |
| `runs/validate/`, `runs/final/` | results downloaded from Kaggle |
| `method/` | the original repository, unmodified: `alien.py` (its CLI), `atomization/` (atom prompts, PDF truncation, clustering, projection), `generation/` (datasets, coherence and availability models, temporal test, sampling, proposals), `crawlers/db/` (database schema and queries), and its README, ADVANCED and DATA guides |

The database uses the repository's schema (`method/crawlers/db/schema.py`): `papers.venue_year` is the
publication year and drives the temporal split, `papers.conference` holds the bucket code,
`authors.author_id` is the OpenAlex author ID (the availability model needs stable author IDs, never
names). `paper_buckets` and `corpus_buckets` are bookkeeping the original code never reads.

## Differences from the original repository

| Here | Original | Why |
|---|---|---|
| Papers from OpenAlex topic queries | a crawl of conference proceedings | the question spans fields that no single venue covers |
| Authors are OpenAlex IDs | e-mail-based IDs | stable IDs from the same source as the papers |
| Atomization with `gemini-3.8-flash`, thinking `low`, Batch API | `gemini-3-flash-preview`, live calls | the original model is retired; batch is half price for identical requests |
| Atomization rejects blogs under 150 words and malformed JSON, and retries | saved as returned | broken files would crash later steps |
| Author expansion (700 papers by frequent authors) | none | fuller author repertoires for the availability model; these papers are off-topic, and the core x math filter keeps their atoms out of proposals; `target: 0` stops adding more |
| `make-datasets` uses GPT-2's `vocab.json` from Hugging Face | the release's `data/vocab.json` | only token positions are used, so the mapping is the same |
| Holdout = the same queries over later years | the corpus's own later papers | same design: training and holdout differ only in publication year |
| Sampling also at beta 0.4, top 5,000, then the core x math filter | beta 0.7, top 300 | the research question; beta 0.7 is still included |

## Troubleshooting

- **No GPU kernel image for the device** (e.g. Quadro P2000, GTX 10xx): current PyTorch needs a newer
  GPU; that is why training runs on Kaggle. Local CPU clustering works but takes hours.
- **Gemini 402 "prepayment credits are depleted"**: add credit in AI Studio; `atomize` waits and
  continues by itself. Auto-recharge can lag behind large batch charges.
- **OpenAlex 402/429 on PDF copies**: prepaid OpenAlex credit is exhausted; add credit and
  `python gnn.py atomize --retry-failed download_openalex_budget`.
- **Kaggle "push failed"**: upload the dataset first; check `KAGGLE_API_TOKEN`.
- **`final` stops asking for GEMINI_API_KEY**: set it in `.env`; rerun `python gnn.py final` (the
  finished Kaggle part is reused).

## Reference numbers (our December 2026 corpus)

12,742 papers (11,182 atomized before the broader holdout), 49,380 atoms (4.4 per paper).
Frozen vocabulary from papers up to 2024: 210 atoms; 73.0% of holdout atoms mapped (paper 73.6%);
471 temporal targets (355 strictly novel) in a first check whose holdout came from a single GNN query. Atomization cost about
$0.011 per paper; about $121 for 11,182 papers.
