# Project guidelines

## Scope and workflow

- Build a local literature search app over arXiv titles and abstracts. The MVP covers keyword, semantic, and hybrid search with category and date filters, recent papers, full abstracts, and similar papers. Link to the original arXiv pages and PDFs.
- Keep the modular Python application under `src/semantic_paper_search/`. Use FastAPI with server-rendered Jinja2 templates and HTMX. Keep retrieval and ingestion logic outside route handlers.
- Follow the repository's Python 3.13 pin and manage dependencies with uv. Commit `uv.lock` and keep setup instructions aligned with commands that exist in the repository.
- Validate a small, deterministic import before expanding the corpus. Work through ingestion and retrieval before building out the UI. Accounts, PDF ingestion, and cloud deployment are outside the MVP.

## Data and retrieval

- Bootstrap from the Cornell arXiv JSONL snapshot and harvest updates through arXiv OAI-PMH. Run both as CLI jobs that share normalization, corpus filters, and persistence. Stream and write in batches, deduplicate by canonical arXiv ID, and advance the sync cursor only after a successful harvest.
- Use PostgreSQL with pgvector, synchronous SQLAlchemy, and Alembic migrations. Serve searches from the local index. Use weighted PostgreSQL full-text search for keyword ranking, exact cosine distance for the initial semantic baseline, and reciprocal rank fusion for hybrid search. Apply the same filters across modes.
- Use `sentence-transformers/all-MiniLM-L6-v2` as the 384-dimensional baseline. Build document input from the normalized title, a newline, and the normalized abstract. Encode documents and queries with the same model revision and preprocessing. Regenerate missing or outdated vectors when the input hash, preprocessing version, or model revision changes, and write paper and vector updates atomically.
- Keep credentials, raw datasets, and model caches out of Git. Use `data/` for local datasets and `.cache/` for repo-local caches. Keep small test fixtures under `tests/`.

## Verification

- Use deterministic fixtures for parsing, normalization, and ranking. Verify migrations, filtered retrieval, and retry-safe persistence against PostgreSQL with pgvector.
- Compare retrieval modes on the same frozen corpus, queries, filters, and result cutoff. Record corpus provenance, model revision, ranking metrics, and latency so the comparison can be repeated.
