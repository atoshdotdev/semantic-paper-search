# Search and ranking

## API

```sh
curl --get http://localhost:8000/api/search \
  --data-urlencode 'query=Learning from compressed observations' \
  --data-urlencode 'mode=hybrid' \
  --data-urlencode 'categories=cs.LG' \
  --data-urlencode 'date_from=2007-01-01' \
  --data-urlencode 'page_size=10'

curl 'http://localhost:8000/api/papers/1/similar?page_size=10'
```

`query` accepts up to 500 characters. The default mode is `hybrid`. Repeat `categories` to match any of up to 20 arXiv categories. `date_from` and `date_to` are inclusive UTC submission dates in `YYYY-MM-DD` format. An absent or whitespace-only query returns recent active papers with the same filters.

Pages start at 1 and contain up to 50 results, with 20 by default. The response gives `has_more` within the result window. Keyword, semantic, recent, and similar retrieval serve at most the first 1,000 results. Hybrid search combines up to 100 candidates per mode, so it can return at most 200 unique papers. Empty matches return an empty result list. A missing or inactive source paper returns 404 for similarity. An active source paper without a current vector returns an empty list.

Keyword and recent retrieval can run with an empty model cache. Semantic and hybrid searches use the cached pinned MiniLM model. If the database was populated elsewhere and the app container cache is empty, warm it once:

```sh
docker compose exec app python -c 'from semantic_paper_search.embeddings import MiniLMEncoder; MiniLMEncoder().encode_query("warm model cache")'
```

## Ranking

| Mode | Ranking |
| --- | --- |
| Keyword | PostgreSQL `websearch_to_tsquery` and `ts_rank_cd` over the existing weighted title and abstract index. Quoted text is treated as a phrase. |
| Semantic | Exact pgvector cosine distance over active papers with up-to-date MiniLM vectors. The query is embedded once. Results report cosine similarity as `1 - distance`. |
| Hybrid | Reciprocal rank fusion of the keyword and semantic lists under the same filters. The score is the sum of `1 / (60 + rank)` across lists that contain the paper. |
| Similar | Exact cosine ranking using a paper's stored vector as the query, with the source paper excluded. |
| Recent | Newest submission first. |

Paper ID ascending breaks ties. Text queries default to relevance. An explicit `sort=newest` or `sort=oldest` reorders the bounded set of relevance candidates by submission time. Scores are specific to their ranking mode. They are not probabilities or comparable percentages.

## Exact and HNSW comparison

Alembic revision `0002_minilm_cosine_index` adds the `vector_cosine_ops` HNSW index. Revision `0001_initial_schema` already creates the full-text GIN index. API searches retain exact cosine ranking. The benchmark exercises HNSW separately, uses strict iterative scans for filters, and verifies the chosen execution plans. [pgvector indexing and filtering](https://github.com/pgvector/pgvector#filtering)

```sh
docker compose exec app python -m semantic_paper_search.search.benchmark \
  'Learning from compressed observations' \
  'identify where several sources of acoustic waves are active' 'LHC'
```

Add `--category cs.LG --date-from 2008-01-01` for the filtered run. The benchmark reports top-10 overlap against exact retrieval and the median of five warm database requests per query. Timings exclude query encoding and fetching paper metadata. This measures index recall against exact cosine ranking.

Results on the 10,000-paper development corpus are ranges of the three per-query medians:

| Filters | Exact | HNSW | HNSW recall@10 |
| --- | ---: | ---: | ---: |
| None | 19.8–435.5 ms | 2.0–2.6 ms | 80–100% |
| `cs.LG` since 2008-01-01 | 12.8–115.7 ms | 2.2–27.4 ms | 40–100% |

The filtered `LHC` query had the lowest overlap, returning four of the ten exact neighbors. The API uses exact retrieval. The per-query benchmark reports are `data/arxiv-v314.search-benchmark.json` and `data/arxiv-v314.search-benchmark-filtered.json`.
