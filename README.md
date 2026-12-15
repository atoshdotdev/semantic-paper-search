# Semantic Paper Search

Semantic Paper Search is a local FastAPI app for arXiv titles and abstracts. PostgreSQL 19 stores canonical papers, ingestion history and the weighted text index. Neo4j 5.26 stores 384-dimensional MiniLM vectors on the existing `Publication` nodes. Both databases use the canonical `arxiv_id`. API responses retain the PostgreSQL integer IDs.

Semantic search uses exact cosine similarity. Hybrid search combines the keyword and semantic rankings with reciprocal rank fusion. GraphRAG independently uses Lucene, graph relationships and Ollama. See [evaluation setup](docs/corpus.md#isolated-evaluation) for importing and checking an exact CSV of papers.

## Development setup

For a new installation, copy the example once and set local passwords before starting Compose. For an existing installation, follow the [upgrade steps](#upgrading-an-existing-installation) first.

```sh
cp -n .env.example .env
mkdir -p data
docker compose up --build --watch
```

The Python 3.13 app applies Alembic migrations at startup. [Health](http://localhost:8000/health) checks PostgreSQL. Keyword search, recent papers and details work independently of Neo4j. Wait for Neo4j to become healthy before importing. Import and reindex create the constraints, `publication_text` and `publication_embedding` idempotently.

Set `POSTGRES_DB`, `POSTGRES_USER`, `POSTGRES_PASSWORD` and `NEO4J_PASSWORD` in the ignored `.env`. Use at least eight characters for Neo4j. Host port overrides are `POSTGRES_PORT`, `NEO4J_HTTP_PORT`, `NEO4J_BOLT_PORT` and `APP_PORT`. Host-side uv commands use `POSTGRES_HOST` and `NEO4J_URI` (default `bolt://127.0.0.1:7687`). Compose overrides service addresses internally. The graph user defaults to `neo4j`. Only GraphRAG uses Ollama and optional OpenAlex enrichment.

Compose Watch syncs source, tests, and migrations. Source changes restart the app, and dependency changes rebuild the image. To apply a new migration while the app is running, run `docker compose exec app alembic upgrade head`.

```sh
docker compose exec app pytest
docker compose exec app ruff check .
docker compose exec app ruff format --check .
```

Database tests require `INGESTION_TEST_DATABASE_URL` (a SQLAlchemy `postgresql+psycopg://` URL), `INGESTION_TEST_NEO4J_URI` and the test server's `NEO4J_PASSWORD`. Run `uv run --locked pytest` with these variables set. Use a dedicated empty graph. Tests refuse a populated graph and clear the test nodes after each case. PostgreSQL tests migrate a temporary schema. Without test services the integration cases skip.

## Upgrading an existing installation

Back up both databases and pause other writers. Keep the previous database image running during the migration. From this checkout, point the host environment at the old PostgreSQL 19 database and the intended Neo4j instance, then run the following commands one at a time.

```sh
docker compose up -d --wait neo4j
uv run --locked paper-corpus reindex
# Check that missing_or_stale is zero before retiring the derived cache.
uv run --locked alembic -x retire_cache=yes upgrade head
docker compose up -d --build --wait
docker compose exec app python -c 'from semantic_paper_search.embeddings import MiniLMEncoder; MiniLMEncoder().encode_query("warm model cache")'
```

The revised baseline requires no extension. Revision 0002 remains a compatibility marker. Revision 0003 refuses to remove an existing embedding table without the explicit flag. This drops only the regenerable table and its indexes. It preserves papers, sync history, graph data and volumes. Downgrading does not restore old vectors. An existing extension is left alone in case other relations use it. For an incompatible server version, restore canonical data to a separate compatible database first.

## Build the corpus

Download and explore the pinned snapshot on the host, then import into the running stack:

```sh
uv run --locked paper-corpus snapshot --version 314
uv run --locked paper-corpus explore data/arxiv-v314.jsonl
docker compose exec app paper-corpus import data/arxiv-v314.jsonl --limit 1000
docker compose exec app paper-corpus import data/arxiv-v314.jsonl --limit 10000
```

The default import streams JSONL in snapshot order and commits PostgreSQL metadata before each Neo4j batch. Reruns reuse current embeddings. To index the newest 50,000 submissions across all categories:

```sh
docker compose exec app paper-corpus import data/arxiv-v314.jsonl --all-categories --order newest --limit 50000
```

See [the corpus notes](docs/corpus.md) for selection rules, full import and reindex commands, and verification results.

## Search

Open [Semantic Paper Search](http://localhost:8000/) to browse recent papers, search and filter the index, read abstracts, and explore similar papers. [Index stats](http://localhost:8000/stats) shows corpus and sync status. Search state lives in the URL so searches can be shared or reopened.

The [API docs](http://localhost:8000/docs) and [retrieval notes](docs/search.md) describe the available modes and the exact versus HNSW comparison.
