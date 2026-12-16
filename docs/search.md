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
| Semantic | Exact Neo4j cosine similarity over active papers with up-to-date MiniLM vectors. The query is embedded once. Results report cosine similarity in [−1, 1] by converting the Neo4j score with `2 * score - 1`. |
| Hybrid | Reciprocal rank fusion of the keyword and semantic lists under the same filters. The score is the sum of `1 / (60 + rank)` across lists that contain the paper. |
| Similar | Exact cosine ranking using a paper's stored vector as the query, with the source paper excluded. |
| Recent | Newest submission first. |

Paper ID ascending breaks ties. Text queries default to relevance. An explicit `sort=newest` or `sort=oldest` reorders the bounded set of relevance candidates by submission time. Scores are specific to their ranking mode. They are not probabilities or comparable percentages.

## Exact and HNSW comparison

PostgreSQL filters active papers, categories, UTC dates and source exclusions before ranking. Exact search streams eligible IDs and hashes in batches of 2,000. Neo4j checks the canonical hash against both stored hashes, the active flag, dimensions and both revisions before applying `vector.similarity.cosine`. Each batch returns at most K hits and the service merges them with the same deterministic tie break. This scans all eligible identities and scales linearly. Vectors stay in Neo4j except for the query or similar-paper source.

Only the benchmark calls `db.index.vector.queryNodes` on `publication_embedding` after index readiness. Neo4j 5 applies metadata filters after the approximate top K, so stale, excluded or out-of-category hits can leave fewer than K matches. Recall includes those shortfalls. Freeze both databases while measuring.

```sh
docker compose exec app python -m semantic_paper_search.search.benchmark \
  'Learning from compressed observations' \
  'identify where several sources of acoustic waves are active' 'LHC'
```

Add `--category cs.LG --date-from 2008-01-01` for the filtered run. The benchmark reports top-10 overlap against exact retrieval and the median of five warm database requests per query. Timings exclude query encoding and fetching paper metadata. This measures index recall against exact cosine ranking.

The timed requests include canonical identity resolution and Neo4j retrieval. Record the snapshot checksum, CSV checksum, model and preprocessing revisions, filters, queries and cutoff with each report. Compare GraphRAG and search only after checking the isolated corpus. Index recall measures agreement with exact ranking, not relevance to human judgments.
