# arXiv corpus

## Snapshot and selection

The source is the [Cornell University arXiv dataset on Kaggle](https://www.kaggle.com/datasets/Cornell-University/arxiv), version 314, published on November 28, 2026 UTC. The full scan found source update dates through November 27, 2026 UTC.

| File | Bytes | SHA-256 |
| --- | ---: | --- |
| `arxiv-v314.zip` | 1,904,694,252 | `3c265d6d9b77aaaf078e5436f7bdd07a63a31a353d4f90fad901f3bec9e555be` |
| `arxiv-v314.jsonl` | 5,744,291,988 | `8fd37cc97390245b1f1c9738a751ab2e4ecfb73a68dca48b7271ee95c3e930ea` |

`paper-corpus snapshot --version 314` writes these files and a provenance manifest containing the versioned URL, recording time, sizes, and checksums under `data/`.

The default import selects papers tagged with any of `cs.AI`, `cs.CL`, `cs.CV`, `cs.DB`, `cs.IR`, `cs.LG`, or `cs.SE`. It retains every category on cross-listed papers. It requires a canonical arXiv ID, nonempty title and abstract, valid category codes, and a parseable first-submission date from version `v1`. Authors, DOI, journal reference, license, and the source update date can be missing. The title and abstract have whitespace normalized while retaining notation and case.

The development samples take the first eligible records in version 314 file order. This makes the first 1,000 a subset of the first 10,000. It is a smoke-test sample and overrepresents older submissions. There is no date cutoff. Pass repeatable `--category` options to override the defaults.

Two independent reads selected the same 1,000 IDs from the first 89,445 rows, using about 30 MiB peak process memory. The SHA-256 of the ordered IDs, each followed by a newline, was `d10fe6f4c4dc0a2571cebbfd12243d9252fa67722f1d195b41287fa1b90a9e07`.

## Exploration

The full scan read 3,269,967 rows, all of which passed normalization. Submissions span April 25, 1986 to November 25, 2026 UTC. Titles averaged 75.4 characters (range 1–372), and abstracts averaged 1,017.94 (range 3–6,088).

The most common categories were `cs.LG` (301,393), `cs.CV` (215,589), and `cs.AI` (215,310). Cross-listed papers count in every listed category. No source IDs, titles or abstracts were missing. DOI was missing in 1,920,985 rows, journal reference in 2,291,975, and license in 452,689. `data/arxiv-v314.exploration.json` is the full local report.

## Import and reindex

Use the Compose app for these commands once the database is healthy. An unbounded import uses the same batched pipeline:

```sh
docker compose exec app paper-corpus import data/arxiv-v314.jsonl --all --all-categories
docker compose exec app paper-corpus reindex --id 0704.0047
docker compose exec app paper-corpus reindex --limit 64 --force
```

`--all` removes the paper limit and `--all-categories` removes the category filter. Reindex normally processes only missing or stale vectors for active papers. Use repeatable `--id` for a specific set, or `--limit` to cap the work. `--force` also replaces current vectors and requires an ID or limit. Reports include elapsed time, table and index storage, and the fraction of newly embedded documents truncated by the model.

For a bounded newest-first import, use `--order newest --limit 50000`. This scans the whole file before embedding and ranks papers by first submission date, with arXiv ID breaking ties. Add `--all-categories` to select across all disciplines. The limit counts the selected papers, including any whose embeddings are already present. The database total includes papers from earlier imports.

Embeddings use the CPU ONNX export of [all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) at revision `1110a243fdf4706b3f48f1d95db1a4f5529b4d41`. The encoder uses attention-masked mean pooling followed by unit normalization. It caps input at 256 tokens, including special tokens, and stores 384 dimensions. PostgreSQL retains the complete normalized abstract.

## Verified milestone

These timings were measured locally with CPU inference and the model already downloaded. Sizes include indexes and describe both tables after each run.

| Run | Selected | New embeddings | Elapsed | Truncated among new embeddings | Papers | Embeddings |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Initial smoke import | 1,000 | 1,000 | 37.25 s | 15.5% | 4,096,000 B | 2,121,728 B |
| Expanded import | 10,000 | 9,000 | 319.66 s | 20.2% | 32,309,248 B | 20,783,104 B |
| Repeat import in Docker | 10,000 | 0 | 5.45 s | — | 32,309,248 B | 20,783,104 B |
| Forced reindex of `0704.0047` in Docker | 1 | 1 | 0.389 s | 0% | 32,309,248 B | 20,783,104 B |

Both runs were verified against PostgreSQL for the expected IDs, 384-dimensional unit vectors, and matching hashes of the stored title and abstract. The local `data/` directory contains the provenance, exploration, import, and verification JSON reports.
