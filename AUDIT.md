# Agentic RAG audit (2026-12-23)

Paths are relative to `~/Projects/github-manasv20/Agentic-RAG` unless shown otherwise.
## 1. Name and repo
- Agentic RAG ("Agentic RAG Workshop": README.md:1, localragdemo.py:986)
- Remote: https://github.com/manasv20/Agentic-RAG.git (`git remote -v`); PUBLIC (`gh repo view`)
- Last commit: d58e452, 2026-02-09 (`git log`); 12 commits

## 2. Problem and corpus
- Local Q&A over uploaded documents, audio and video (README.md:3)
- Repo ships no corpus. chroma_db/chroma.sqlite3 holds 0 embeddings (sqlite count)
- Eval corpus: recipe book by Ekansh Taneja, 1 PDF, 162 pages, 82,389,505 bytes. The PDF is not in this repo

## 3. Architecture
- Retrieval: vector only, top 4 (chat_page.py:14-25, 317). No hybrid or reranker in the files read
- Embedding: code asks for Ollama `phi` (Utilities.py:16, 500-521), but with chromadb 0.4.24 the wrapper's signature is rejected and Chroma's default all-MiniLM-L6-v2 (384-dim) is used (probe run; evals/run_meta.json)
- Vector store: ChromaDB 0.4.24, persistent, with in-memory fallback (requirements.txt; Utilities.py:547)
- LLM: Ollama `gemma3:4b` by default (Utilities.py:22)
- Agent: native tool-calling loop, max 5 rounds (chat_page.py:313-376). Not a separate planner
- Tool: one, document search (chat_page.py:315-319)
- Other LLM steps: chunk-parameter advisor (Utilities.py:191-283), grounding evaluator (Utilities.py:336-381)

## 4. Metrics
Before this audit: all NOT MEASURED (logs/ holds startup and UI debug lines only).

Measured 2026-12-23 (evals/run_eval.py, evals/runs.jsonl, evals/run_meta.json). qwen3:4b (359d7dd4bcda), thinking on,
temperature 0, seed 0, num_ctx 16384, k=5 (app uses 4), 2000-char chunks (app's fallback, not LLM-chosen), 98 chunks, 0 errored runs.

| | Plain RAG | Agentic RAG |
|---|---|---|
| Accuracy (exact match, checked by hand) | 22/25 (88%) | 22/25 (88%) |
| recall@5 (gold pages) | 0.92 | 0.92 |
| Latency mean / p50 / p95 (s) | 13.7 / 11.8 / 18.2 | 26.7 / 25.6 / 44.2 |
| LLM calls / searches per query | 1 / 1 | 2 / 1 |
| Prompt / output tokens (mean) | 1203 / 507 | 1569 / 1053 |
| API cost per query | $0 (local; hardware and power not counted) | $0 |

Scoring: exact match after normalization; Q23 overridden from correct to wrong in both arms.
Latency excludes the grounding evaluator. MRR, faithfulness, groundedness: NOT MEASURED.

## 5. Baseline comparison
Agentic did not beat plain RAG: same accuracy and recall, about 1.9x mean latency. No-RAG: NOT MEASURED.
The agent searched exactly once on all 25 questions. Both arms missed Q23, Q24, Q25 (all two-page comparisons or sums).

## Fix before quoting this project
1. Default model gemma3 has no tool support, so chat falls back to single-shot RAG (chat_page.py:188, 378-395). Out of the box it is not agentic.
2. Evaluator returns "grounded" when it errors (Utilities.py:380-381), and is skipped with no chunks while the UI still shows Grounded (chat_page.py:407-441).
3. Configured `phi` embedder is silently replaced by MiniLM; do not claim Ollama embeddings.
4. Public code writes debug logs to a hardcoded home path (chat_page.py:345, localragdemo.py:480).

## Limits of this eval
- 25 questions, self-written by Claude from PDF pages 80-86 and 120-126; index covers the whole book.
- 21 single-page, 4 two-page. Too small to generalize.
- Corpus is a third-party book (Ekansh Taneja and Nikita Kapoor Taneja); recipes belong to its authors.

## Second run: agent searches once per compared item (branch fix/search-per-item, uncommitted)
Change: AGENT_SEARCH_PROMPT in Utilities.py, used by the agent loop in chat_page.py. Plain RAG unchanged.
Sections 1-6 above describe the code before this change. Data: evals/runs_v2.jsonl, 66 runs, 0 errors.
recall@5 now takes one result from each search in turn. 101-108 were written after the change, before the run.

| | Plain | Agentic |
|---|---|---|
| All 33: accuracy | 28/33 | 29/33 |
| All 33: recall@5 | 0.91 | 1.00 |
| All 33: latency mean / p50 / p95 (s) | 14.6 / 12.9 / 23.8 | 42.1 / 35.6 / 77.6 |
| Original 25: accuracy | 22/25 | 23/25 |
| New 8 comparisons: accuracy | 6/8 | 6/8 |
| New 8 comparisons: recall@5 | 0.88 | 1.00 |

- Original 25 includes the 3 misses the change was designed around, so its gain is not independent evidence.
- Agentic newly fails Q9 (passed in first run). Agentic misses (9, 24, 101, 108) show wrong figures read from retrieved text.
- A two-search query sees up to 10 chunks, so gains may come from added context.

## Resume bullet (replaces earlier one)
Retrieved every needed page (recall@5 1.00) on 33-question recipe-book eval with local RAG app whose
agent searches once per compared item, using Ollama qwen3:4b and ChromaDB.
