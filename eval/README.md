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
`--split`; `type` drives the per-type table and group exclusions. Gold parsing
is strict: malformed or unsupported gold specs raise instead of becoming
silently unscored. Recall@k uses raw top-k chunks (duplicate pages do not add
matches) and MRR uses the first relevant chunk's actual 1-based rank.

## Answer evaluation capture

The answer harness is opt-in and does not run automatically:

```bash
python eval/answers.py --mode naive,advanced,advanced-top3,agentic,no-retrieval \
  --split dev --run-id answers-dev
python eval/answers.py --mode naive --split dev --run-id answers-dev   # resumes, skips completed rows
python eval/answers.py --mode advanced --split dev --dry-run           # list pending rows only
```

`--mode` is repeatable/comma-separated. Supported modes: `naive`, `advanced`,
`advanced-top3` (advanced with the opt-in `rerank_k=3` hook), `agentic`, and
`no-retrieval` (LLM answer with no context). Direct pipeline calls always use
`chat_id="eval"`, `prompt_suffix=""`, `allow_web_fallback=False`, temperature 0,
and `capture_context=True`. Production requests never set `capture_context`, so
full context text is not part of public API responses.

Each JSONL row under `eval/runs/answers/<run-id>/answers.jsonl` stores the raw
answer, pipeline citations, trace, full captured context, usage, per-attempt
wall latency, total wall latency, errors, and `system_error_flags`
(`error`, `timeout`, `sparse_error`, `rerank_error`). Inline `[C#]` markers are
parsed from the answer text against the captured context rather than trusting
pipeline fallback citations. Rows are appended as they complete; reusing
`--run-id` skips rows marked completed only after a run manifest matches the
current question-file hash, selected IDs, split, index fingerprint, provider,
model, modes, capture settings, and attempts, and existing rows validate
against the manifest.

## Judge helper

`eval/judge_config.json` records the judge provider/model, temperature,
prompt version and prompt template (`$question`, `$reference`, `$answer`,
`$context`). `eval/judge.py` builds judge requests, parses strict verdict JSON,
attaches judge model/prompt metadata, rejects mixed or mismatched judge
metadata before aggregation, and computes correctness, faithfulness, refusal,
citation resolution and gold-page citation metrics. Refusal accuracy covers
answerable and unanswerable questions (expected refusal is unanswerable only);
smalltalk is reported separately as routing accuracy. It makes no LLM calls;
LLM judging is not run by these scripts.
