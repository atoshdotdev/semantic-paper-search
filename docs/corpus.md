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

`--all` removes the paper limit and `--all-categories` removes the category filter. Reindex normally processes only missing or stale vectors for active papers. Use repeatable `--id` for a specific set, or `--limit` to cap the work. `--force` also replaces current vectors and requires an ID or limit. Reports include elapsed time, PostgreSQL paper storage, current and missing embedding counts, and the fraction of newly embedded documents truncated by the model.

For a bounded newest-first import, use `--order newest --limit 50000`. This scans the whole file before embedding and ranks papers by first submission date, with arXiv ID breaking ties. Add `--all-categories` to select across all disciplines. The limit counts the selected papers, including any whose embeddings are already present. The database total includes papers from earlier imports.

Embeddings use the CPU ONNX export of [all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) at revision `1110a243fdf4706b3f48f1d95db1a4f5529b4d41`. The encoder uses attention-masked mean pooling followed by unit normalization. It caps input at 256 tokens, including special tokens, and stores 384 dimensions. PostgreSQL retains the complete normalized abstract.

## Synchronization and repair

Each batch commits canonical metadata first. A second transaction takes the corpus writer lock, re-reads canonical papers, and projects them with a batched Neo4j `MERGE` on the unique `Publication.arxiv_id`. The encoder uses normalized title, newline and normalized abstract. `Publication.embedding` holds the 384 floats. `publication_embedding` uses cosine similarity. OpenAlex text and relationships survive synchronization. Search checks canonical eligibility and hash freshness even if the graph is behind.

The databases have independent commits. A failed projection leaves the metadata available for keyword search and records a failed ingestion run. Rerun the same import or use `paper-corpus reindex` to repair projections, missing vectors, changed content or outdated revisions. Reindex scans active metadata in batches and reuses current vectors. A limit caps the number encoded. Removed or inactive SQL papers cannot enter semantic search. GraphRAG can still see any text-bearing Publication in its graph.

## Isolated evaluation

The contributor CSV has one column named `arxiv_id`. A headerless single column also works. IDs may use legacy or modern syntax. A trailing version suffix is stripped, so the snapshot determines the publication version. Empty lists, malformed IDs and canonical duplicates fail. Selection takes the first valid record per requested ID in snapshot order, bypassing category and size defaults. Do not combine `--ids-file` with category, limit, order or all options. The JSON report lists requested, matched, newly imported, previously present, missing and failed IDs. A missing or failed paper returns a nonzero status. If a paper postdates the snapshot, obtain a newer version with `paper-corpus snapshot --version NUMBER` and record its provenance before repeating the complete evaluation.

Use a separate Compose project with fresh volumes and host-side uv so ingestion and the API share the model cache. Run from the repository root with the example-based `.env` and contributor CSV in place. Keep these exports in the same shell for all evaluation commands.

```sh
export COMPOSE_PROJECT_NAME=sps-eval90 POSTGRES_PORT=25432 NEO4J_BOLT_PORT=27687
export NEO4J_HTTP_PORT=27474 APP_PORT=28000 NEO4J_URI=bolt://127.0.0.1:27687
mkdir -p data
docker compose up -d --wait db neo4j
uv run --locked alembic upgrade head
uv run --locked paper-corpus snapshot --version 314
uv run --locked paper-corpus import data/arxiv-v314.jsonl --ids-file arxiv_ids.csv
uv run --locked paper-corpus verify --ids-file arxiv_ids.csv --expected-count 90
uv run --locked python -m semantic_paper_search.search.benchmark 'neural networks' 'language models'
uv run --locked uvicorn semantic_paper_search.main:app --host 127.0.0.1 --port 28000
```

Try `curl 'http://127.0.0.1:28000/api/search?mode=semantic&query=neural%20networks'` from another terminal. For container-side imports, copy the CSV into `data/` and use `docker compose exec app paper-corpus import data/arxiv-v314.jsonl --ids-file data/arxiv_ids.csv` with the appropriate project selected. Containers have a separate model cache.

Verification compares the actual PostgreSQL, Publication, current-vector and Lucene match-all ID sets. It reports title and abstract differences and relationship counts. GraphRAG's seed links citations only between existing nodes. Its full-text index covers all Publications with indexed text, including any text-bearing citation stubs supplied externally. Expansion can follow any available relationships. The isolated check rejects extra Publication nodes even when they lack indexed text. Do not run the broad OpenAlex sample seed in this project. If an enriched graph is supplied, load an isolated copy with only the requested publications, then rerun import and verification. The CSV and snapshot alone supply no OpenAlex author, institution, topic or citation edges.

The December 15, 2026 run used snapshot 314 and CSV SHA-256 `c9c5c0dc8ccd44bafbde57d607f49fca513433ce8ed8846e12bf440359a86c8c`. All four sets matched the 90 requested identities with zero text differences. The initial run truncated 46 model inputs and retained all full abstracts. The isolated graph had no enrichment relationships. Five warm requests per query at K=10 with no filters yielded the following local results.

| Query | Exact median | Approximate median | Recall@10 |
| --- | ---: | ---: | ---: |
| neural networks | 21.298 ms | 8.748 ms | 0.8 |
| language models | 16.862 ms | 9.449 ms | 1.0 |
