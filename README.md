# Semantic Paper Search

Semantic Paper Search is an early-stage academic project for finding arXiv papers by searching their titles and abstracts in natural language. The planned MVP will compare keyword, semantic, and hybrid retrieval using a local PostgreSQL index with pgvector.

The planned web app will let users browse recent papers, filter results by category and date, read full abstracts, find similar papers, and open original PDFs on arXiv. The index will start from the Cornell arXiv metadata snapshot and receive incremental updates through arXiv OAI-PMH.

## Development setup

From the repository root, copy the local settings and start both containers with Compose Watch:

```sh
cp .env.example .env
mkdir -p data
docker compose up --build --watch
```

The Python 3.13 app waits for PostgreSQL 19, then applies Alembic migrations, including enabling pgvector. Check [http://localhost:8000/health](http://localhost:8000/health) for database readiness. Both services load `.env`. If either host port is busy, set `APP_PORT` or `POSTGRES_PORT` there. The app connects to PostgreSQL at `db:5432` inside Docker.

Compose Watch syncs source, tests, and migrations. Source changes restart the app, and dependency changes rebuild the image. To apply a new migration while the app is running, run `docker compose exec app alembic upgrade head`.

```sh
docker compose exec app pytest
docker compose exec app ruff check .
docker compose exec app ruff format --check .
```

## Build the corpus

Download and explore the pinned snapshot on the host, then import into the running stack:

```sh
uv run --locked paper-corpus snapshot --version 314
uv run --locked paper-corpus explore data/arxiv-v314.jsonl
docker compose exec app paper-corpus import data/arxiv-v314.jsonl --limit 1000
docker compose exec app paper-corpus import data/arxiv-v314.jsonl --limit 10000
```

The default import streams JSONL in snapshot order and writes one transaction per batch. Reruns reuse current embeddings. To index the newest 50,000 submissions across all categories:

```sh
docker compose exec app paper-corpus import data/arxiv-v314.jsonl --all-categories --order newest --limit 50000
```

See [the corpus notes](docs/corpus.md) for selection rules, full import and reindex commands, and verification results.

## Search

Open [Semantic Paper Search](http://localhost:8000/) to browse recent papers, search and filter the index, read abstracts, and explore similar papers. [Index stats](http://localhost:8000/stats) shows corpus and sync status. Search state lives in the URL so searches can be shared or reopened.

The [API docs](http://localhost:8000/docs) and [retrieval notes](docs/search.md) describe the available modes and the exact versus HNSW comparison.
