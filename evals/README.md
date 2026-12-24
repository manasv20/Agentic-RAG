# Eval: plain vs agentic RAG

Results and limits: [../AUDIT.md](../AUDIT.md).

Needs Ollama with `qwen3:4b` and `phi`, `chromadb==0.4.24`, `tokenizers<0.21`, `numpy<2`, `ollama`, `PyPDF2`,
and the recipe book at `~/Desktop/RecipeBookVol2.pdf` (not included).

    python evals/run_eval.py /tmp/eval_chroma

Files: `gold.jsonl` (25 questions), `gold_holdout.jsonl` (8), `runs.jsonl` (first run, before the
search-per-item change), `runs_v2.jsonl` (after it). `manual_note` marks hand-corrected scores.
Running the script again writes `runs_v2.jsonl` and `run_meta_v2.json` over the committed copies.
