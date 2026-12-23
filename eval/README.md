# Evaluation artifacts (Phase 0)

Evaluation-only retrieval harness. Nothing here is used by the production app.

## Baseline index

Built from the four bundled PDFs with chunk size 1000 / overlap 200:

```bash
python scripts/ingest_corpus.py --corpus research-papers \
  --db-path .eval/indexes/baseline --chunk-size 1000 --chunk-overlap 200
```

The index stays local under ignored `.eval/`. `baseline_manifest.json` records
source PDFs/pages, chunk count, chunking params, and artifact/source hashes.
Pages are 0-based PyMuPDF page indices, matching `chunks.jsonl` metadata.

## Retrieval evaluation

```bash
python eval/retrieval.py --index .eval/indexes/baseline --questions eval/questions.jsonl --split dev
python eval/retrieval.py --index .eval/indexes/baseline --questions eval/questions.jsonl --split test
python eval/retrieval.py --self-check
```

The script sets `config.DB_PATH` from `--index` before `brain.ensure_loaded`,
builds BM25 once, uses `chat_id="eval"`, warms up all models, and evaluates:

- dense `k=20`
- sparse BM25 `k=20`
- hybrid RRF `top_n=20`
- reranked `top_k=8` (direct `rerank()` call, no exception fallback)

It writes `per_question.jsonl` (query, gold pages, rankings, metrics, latency)
and `summary.json` (overall, by type, followups) under `eval/runs/<run-id>/`.
`unanswerable` and `smalltalk` are excluded from the main table; `followup`
questions are reported separately. Reranked Recall@20 is `null` because that
method intentionally returns only top 8.

## Question schema

One JSON object per line in `eval/questions.jsonl`:

```json
{"id":"q001","split":"dev","type":"fact","question":"...","chat_history":"","reference":"...","gold":[["RAG_Lewis_2020.pdf",1]],"retrieval_query":""}
```

`gold` is a list of `[source_file, page]` page references (also accepts
`{"source_file","page"}` objects or chunk ids). `retrieval_query` is optional
and overrides `question` when evaluating. `split` can be filtered with
`--split`; `type` drives the per-type table and group exclusions.
