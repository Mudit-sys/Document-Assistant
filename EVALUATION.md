# Evaluation Report (Interim)

**Date:** 2026-12-24  
**Branch:** `evaluation` (base `085e578`)  
**Production runtime change:** `cc3748a` on `main` — weighted hybrid RRF with dense weight 1.0 and sparse weight 2.0, dense20 + sparse20 → RRF top20 → rerank top8.  
**Equivalent code on `evaluation`:** `573744a`.

## Scope and index

- **Question set:** `eval/questions.jsonl`, 80 questions total: **48 DEV / 32 TEST**. TEST contains 20 main answerable questions (fact 8, exact 6, multi 6), 4 followups, 6 unanswerable, and 2 smalltalk questions.
- **Corpus/index:** four bundled PDFs, **95 pages / 625 chunks** at chunk size **1000** / overlap **200** (PyMuPDF 0-based pages). Frozen baseline index: `.eval/indexes/baseline` (1000/200, 625 chunks). Manifest: `eval/baseline_manifest.json`.
- **Metric definition:** corrected definitions in `eval/retrieval.py`. Retrieval metrics use the raw returned chunk order before top-k cutoffs, with **no dedupe-before-cutoff**. Recall@k is the fraction of gold pages covered by the first k raw chunks; duplicate pages do not add matches. MRR uses the actual 1-based rank of the first relevant chunk among raw results. Rerank top-8 configurations do not report R@12/R@20.

### Evaluation harness commits on `evaluation`

- `ee571b0` — test: restore suite and add retrieval evaluation harness
- `5fb6e1b` — eval: fix retrieval metrics and add answer-eval harness
- `60a39de` — eval: harden resume, refusal metrics, and fallback capture
- `377994f` — eval: avoid refusal false positives on substantive negations
- `847b021` — eval: narrow refusal subject and prefer judge refusal verdict
- `a9b41dd` — eval: ignore transient attempts after successful answer
- `3ad0f88` — eval: add resumable gpt-oss judge runner
- `25dadb4` — eval: add DEV retrieval experiments
- `4bf7cb8` — eval: add DEV chunking retrieval comparison
- `78709b7` — eval: add final TEST retrieval comparison
- `573744a` — feat: weight sparse channel in hybrid retrieval RRF (runtime change, with tests)
- `cc3748a` — feat: use weighted hybrid RRF retrieval (dense 1, sparse 2) — same runtime files published to `origin/main`

## DEV retrieval results

Source: `eval/runs/retrieval-experiments/summary.json`. DEV main answerable questions, **n=30**.

| Config | R@3 | R@5 | R@8 | R@20 | MRR | Median ms | P95 ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| `dense_top20` | 0.5611 | 0.5944 | 0.6278 | 0.7833 | 0.5626 | 13.18 | 17.65 |
| `sparse_top20` | 0.6944 | 0.8389 | 0.9222 | 0.9333 | 0.7056 | 1.99 | 2.59 |
| `hybrid_top20` | 0.6611 | 0.7444 | 0.8222 | 0.9333 | 0.7608 | 14.04 | 20.12 |
| `weighted_rrf_d1_s2_top20` | 0.7278 | 0.7722 | 0.8667 | 0.9333 | 0.7299 | 14.85 | 19.19 |
| `rerank_dense_k8` | 0.7444 | 0.7444 | 0.7444 | — | 0.6944 | 1954.60 | 2484.44 |
| `rerank_sparse_k8` | 0.8056 | 0.9167 | 0.9333 | — | 0.7911 | 1788.93 | 2417.15 |
| **`rerank_hybrid_pool20_k8`** (production at baseline) | 0.7889 | 0.9167 | 0.9333 | — | 0.7761 | 1879.25 | 2319.61 |
| **`rerank_weighted_d1_s2_k8`** (chosen) | 0.8056 | 0.9167 | 0.9333 | — | 0.7911 | 1795.44 | 2422.32 |

On DEV, the chosen weighted rerank matched production R@8 (0.9333) and improved R@3 (0.7889 → 0.8056) and MRR (0.7761 → 0.7911). This was a modest DEV result and the final decision was confirmed on TEST once (below).

## DEV chunking experiment

Source: `eval/runs/retrieval-experiments/chunking_summary.json`. DEV main answerable questions, **n=30**; reranked configurations.

- **Baseline 1000/200 (625 chunks):** production hybrid rerank R@8 0.9333 / MRR 0.7761; sparse and weighted rerank R@8 0.9333 / MRR 0.7911.
- **500/100 (1191 chunks):** sparse and weighted rerank improved to R@8 0.9444 / MRR 0.7972, but hybrid rerank fell to R@8 0.9167, and multi-question results were mixed (for example, hybrid multi R@3 0.5185 → 0.3148 while sparse multi R@8 0.7778 → 0.8148). Conclusion: mixed/small; not enough to change production chunking.
- **1500/300 (427 chunks):** worse overall (hybrid rerank R@8 0.8722 / MRR 0.7331; sparse and weighted R@8 0.8500 / MRR 0.7361) and higher latency (median ~3.09 s).

**Decision:** production chunking remains **1000/200** on the frozen baseline index.

## Final TEST retrieval comparison

Source: `eval/runs/retrieval-experiments/final_test.json` and `final_test.jsonl`. This was the **single final TEST comparison** on the frozen baseline index; no further TEST experiments or tuning followed.

TEST evaluated: **24** questions — 20 main answerable (fact 8, exact 6, multi 6) and 4 followups.

Configurations compared:

- **Production:** dense20 + sparse20 RRF top20 → rerank top8.
- **Candidate:** dense20 + sparse20 weighted RRF (dense 1.0, sparse 2.0) top20 → rerank top8.

### Main answerable questions (n=20)

| Scope | Config | R@3 | R@5 | R@8 | MRR | Median ms | P95 ms |
|---|---|---:|---:|---:|---:|---:|---:|
| Overall | production | 0.7875 | 0.8125 | 0.8625 | 0.7071 | 2019.29 | 3435.70 |
| Overall | **candidate** | 0.7875 | 0.8500 | **0.9000** | **0.7333** | 1851.01 | 2567.55 |
| fact | production | 0.7500 | 0.7500 | 0.8750 | 0.5595 | 2002.31 | 2417.18 |
| fact | candidate | 0.7500 | 0.7500 | 0.8750 | **0.6250** | 1781.04 | 2435.35 |
| exact | production | 1.0000 | 1.0000 | 1.0000 | 0.8056 | 2041.37 | 3440.26 |
| exact | candidate | 1.0000 | 1.0000 | 1.0000 | 0.8056 | 2009.53 | 2461.64 |
| multi | production | 0.6250 | 0.7083 | 0.7083 | 0.8056 | 1949.42 | 3435.70 |
| multi | candidate | 0.6250 | **0.8333** | **0.8333** | 0.8056 | 1873.63 | 2594.06 |

### Followups (n=4)

| Scope | Config | R@3 | R@5 | R@8 | MRR | Median ms | P95 ms |
|---|---|---:|---:|---:|---:|---:|---:|
| Overall | production | 1.0000 | 1.0000 | 1.0000 | **1.0000** | 2051.08 | 3442.39 |
| Overall | candidate | 0.7500 | 0.7500 | 1.0000 | 0.7812 | 1875.73 | 2146.84 |
| followup | production | 1.0000 | 1.0000 | 1.0000 | **1.0000** | 2051.08 | 3442.39 |
| followup | candidate | 0.7500 | 0.7500 | 1.0000 | 0.7812 | 1875.73 | 2146.84 |

### Per-question wins/losses/ties (candidate vs production)

| Scope | Metric | W-L-T | Details |
|---|---|---:|---|
| Main (20) | Recall@8 | 2-0-18 | Wins: `q048`, `q050`; no losses |
| Main (20) | MRR | 2-0-18 | Wins: `q017`, `q018`; no losses |
| Followups (4) | Recall@8 | 0-0-4 | All ties |
| Followups (4) | MRR | 0-1-3 | Loss: `q072`; ties `q073`–`q075` |
| All evaluated (24) | Recall@8 | 2-0-22 | Wins: `q048`, `q050` |
| All evaluated (24) | MRR | 2-1-21 | Wins: `q017`, `q018`; loss: `q072` |

On TEST main questions, the candidate improved R@8 from 0.8625 to 0.9000 and MRR from 0.7071 to 0.7333, with no per-question losses. On followups, R@8 stayed 1.0000 but MRR dropped from 1.0000 to 0.7812, driven entirely by `q072`. The small TEST sample does not support a statistical significance claim.

## Runtime change and tests

- `app/retrieval/hybrid.py`: `reciprocal_rank_fusion(..., dense_weight=1.0, sparse_weight=1.0)` weights each channel's reciprocal-rank contribution; default behavior, dedupe, and tie behavior are preserved.
- `app/config.py`: added `DENSE_WEIGHT = 1.0`, `SPARSE_WEIGHT = 2.0`.
- `app/retrieval/pipeline.py`: passes the configured weights into fusion; trace format unchanged.
- **Full test suite:** `pytest -q` → **253 passed**, 1 warning.

## Answer-evaluation status

Source: `eval/runs/answers/answers-dev-gptoss/`.

- **Capture:** 240/240 DEV rows captured with `groq/openai/gpt-oss-120b` (48 questions × 5 modes, 3 attempts). All rows are marked `completed: true`, but **92 rows are rate-limit system errors**: **44 agentic** (43 RPD, 1 TPM) and **48 no-retrieval** (all RPD). No answer-evaluation TEST run was performed.
- **Partial judge run:** 93/240 rows judged with `groq/openai/gpt-oss-20b` (`max_tokens=3072`, `prompt_version=answer-judge-v1-gpt-oss-20b`): naive 48, advanced 45 (missing `q076`–`q078`). No `judge_summary.json` was written. No human calibration was performed.

| Mode | Judged / total | Correctness | Faithfulness |
|---|---:|---:|---:|
| naive | 48 / 48 | 0.5833 (28/48) | 0.6667 (32/48) |
| advanced | 45 / 48 | 0.7333 (33/45) | 0.8444 (38/45) |

These partial numbers are **incomplete and not usable for cross-mode conclusions**: `advanced-top3`, `agentic`, and `no-retrieval` are unjudged, 92 captured rows are system errors, and the judge run covers only a non-complete subset. The answer evaluation remains paused because Groq free-tier quota is exhausted.

## Five concrete examples

1. **`q039` (DEV multi-entity retrieval miss):** "How do ToG-2 and MedGraphRAG combine different knowledge sources, and what goals do their designs serve?" Gold pages are `GraphRAG_2025.pdf` pages 8 and 9. Sparse, hybrid, weighted, and reranked results returned other pages (mostly GraphRAG pages 11, 21, 6, 4, etc.); R@3/R@5/R@8/R@20 and MRR were 0 for the queried DEV configurations, including both reranked pipelines.
2. **`q048` (TEST main, candidate R@8 win):** Gold pages `RAG_Survey_2025.pdf` 3, 4, 6, 7. Production R@8 = 0.25 (page 3 only); candidate R@8 = 0.50 (pages 3 and 4), MRR tied at 1.0. Candidate R@5 improved 0.25 → 0.50.
3. **`q050` (TEST main, candidate R@8 win):** Gold pages `RAG_Survey_2025.pdf` 8 and 9. Production returned page 9 at rank 3 but missed page 8 (R@8 = 0.50, MRR = 0.3333). Candidate returned page 9 at rank 3 and page 8 at rank 5 (R@8 = 1.00, MRR still 0.3333).
4. **`q072` (TEST followup, MRR regression):** Followup to a question about FILCO; gold page `RAG_Survey_2025.pdf` 8. Production ranked page 8 first (MRR 1.0000, R@8 1.0000). Weighted candidate placed page 8 at rank 8 (MRR 0.1250, R@8 still 1.0000; R@3/R@5 fell to 0).
5. **`q001` no-retrieval (answer-eval system failure):** The row has an empty answer, three failed attempts, and `RateLimitError 429` ("requests per day (RPD): Limit 100, Used 100") recorded, yet is marked `completed: true` with `system_error: true`. This is why a plain resume skips broken rows and why an explicit retry policy is required.

## Limitations

- Small evaluation sets (DEV 30 main; TEST 20 main + 4 followups). One TEST question moves a recall percentage by 0.05 and MRR can swing sharply (see `q072`).
- Single frozen baseline index and fixed retrieval configuration; no confidence intervals or statistical significance tests are claimed.
- Groq free tier (100 RPD) prevented complete agentic/no-retrieval answer capture and complete judging.
- Retrieval improvements do not prove answer-quality improvements; the followup MRR regression shows a real tradeoff. No answer-eval TEST run or human calibration exists, so answer-quality conclusions are not available.
- The partial judge table is descriptive only and must not be used to compare modes.

## Safe resume commands (when Groq quota is available)

Set the environment first in PowerShell:

```powershell
$env:PYTHONPATH = "C:\Users\mudit\OneDrive\Desktop\Projects\document-assistant-eval"
$py = "C:\Users\mudit\AppData\Local\Temp\opencode\da-eval-venv311\Scripts\python.exe"
```

### Resume judging

The judge runner validates existing judge metadata, skips the 93 already-recorded rows, and appends missing verdicts. It requires `GROQ_API_KEY`; model is fixed to `openai/gpt-oss-20b`.

```powershell
& $py -X utf8 eval\judge_runner.py `
  --run-dir eval\runs\answers\answers-dev-gptoss
```

**Do not run this until the 92 system-error answer rows are addressed under an explicit retry policy**; otherwise it will also judge empty/fallback error rows and write `judge_summary.json` over an incomplete dataset.

### Resume answer evaluation

The existing manifest requires `openai/gpt-oss-120b`; safe validation first (no LLM calls):

```powershell
$env:LLM_PROVIDER = "groq"
$env:GROQ_MODEL = "openai/gpt-oss-120b"
& $py -X utf8 eval\answers.py `
  --mode naive,advanced,advanced-top3,agentic,no-retrieval `
  --split dev --run-id answers-dev-gptoss --attempts 3 --dry-run
```

The dry run currently reports `pending=0, completed=240` because error rows are marked completed. Removing `--dry-run` as-is would therefore skip every row, including the 92 errors. There is currently no built-in "retry system errors" flag; choose an explicit retry policy first (for example, quarantine the current run and capture a clean replacement under a new run ID) before invoking without `--dry-run`. If a clean replacement run is chosen, use a new run ID such as `answers-dev-gptoss-retry` and judge that directory instead:

```powershell
& $py -X utf8 eval\answers.py `
  --mode naive,advanced,advanced-top3,agentic,no-retrieval `
  --split dev --run-id answers-dev-gptoss-retry --attempts 3
```

That replacement captures all 240 rows again; retrying only the 92 failed rows requires implementing/deciding an explicit retry or merge policy, not just resuming the current run.
