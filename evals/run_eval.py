"""Plain vs agentic RAG on the recipe book. Mirrors the app: chat_page.py:313-396."""
import json, os, re, sys, time
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
PDF = Path.home() / "Desktop/RecipeBookVol2.pdf"
os.environ.update(CHROMA_PATH=sys.argv[1], EMBEDDING_MODEL="phi", LLM_MODEL="qwen3:4b")
sys.path.insert(0, str(REPO))
sys.dont_write_bytecode = True

import ollama
from PyPDF2 import PdfReader
from Utilities import AGENT_SEARCH_PROMPT, RAG_SYSTEM_PROMPT, initialize_chroma_db, recursive_chunking

MODEL, K, ROUNDS = "qwen3:4b", 5, 5
OPTS = {"temperature": 0, "seed": 0, "num_ctx": 16384}
client = ollama.Client(timeout=600)
# Extra accepted spellings, on top of the gold answer.
ALIASES = {
    10: ["carrot.*broccoli|broccoli.*carrot"], 17: ["one hour", "60 minutes"],
    22: ["chicken gravy"], 23: ["biryani"],
}


def build_index():
    chunks, metas = [], []
    for page_no, page in enumerate(PdfReader(str(PDF)).pages, 1):
        # App's fallback chunk params (Utilities.py:201): 2000 chars, paragraph.
        for c in recursive_chunking(page.extract_text() or "", 2000, ["\n\n", ". ", "? ", "! ", ", "]):
            if c.strip():
                chunks.append(c)
                metas.append({"page": page_no})
    col = initialize_chroma_db(chunks, metadatas_per_chunk=metas, collection_name="eval")
    return col, len(chunks), col.count()


def search(col, query, trace):
    r = col.query(query_texts=[query], n_results=K)
    docs = r["documents"][0]
    trace["searches"].append({"query": query, "ids": r["ids"][0], "pages": [m["page"] for m in r["metadatas"][0]]})
    return "\n---\n".join(docs)


def chat(messages, trace, **kw):
    r = client.chat(model=MODEL, messages=messages, options=OPTS, **kw)
    trace["llm_calls"] += 1
    trace["prompt_tokens"] += r.prompt_eval_count or 0
    trace["output_tokens"] += r.eval_count or 0
    return r.message


def plain(col, q, trace):
    context = search(col, q, trace)
    augmented = (f"Use ONLY the following context to answer. Do not make up information.\n\n"
                 f"Context:\n{context[:6000]}\n\nQuestion: {q}\n\nAnswer:")
    return chat([{"role": "system", "content": RAG_SYSTEM_PROMPT}, {"role": "user", "content": augmented}], trace).content


def agentic(col, q, trace):
    def search_fn_for_agent(query: str) -> dict:
        """Search the document knowledge base. Returns context and chunk count."""
        return {}

    messages = [{"role": "system", "content": AGENT_SEARCH_PROMPT}, {"role": "user", "content": q}]
    for _ in range(ROUNDS):
        msg = chat(messages, trace, tools=[search_fn_for_agent])
        if not msg.tool_calls:
            return msg.content
        messages.append({"role": "assistant", "content": msg.content or "", "tool_calls": msg.tool_calls})
        for tc in msg.tool_calls:
            context = search(col, tc.function.arguments.get("query", ""), trace)
            messages.append({"role": "tool", "content": context[:8000] or "(no results)", "name": tc.function.name})
    trace["hit_round_limit"] = True
    return ""  # app shows no answer when all rounds are tool calls


def norm(s):
    s = re.sub(r"<think>.*?</think>", "", s, flags=re.S).lower().replace("*", "")
    s = re.sub(r"[–—]| to (?=\d)", "-", s)
    s = re.sub(r"(\d)\s*(grams?|g|milliliters?|ml|kcal|calories|°\s*c)\b", r"\1", s)
    return re.sub(r"\s+", " ", s)


def correct(item, answer):
    a = norm(answer)
    gold = norm(item["answer"])
    pats = [rf"(?<![\d.\-]){re.escape(gold)}(?![\d\-]|\.\d)"] + ALIASES.get(item["id"], [])
    return any(re.search(p, a) for p in pats)


def recall(gold_pages, trace):
    seen = {}
    # One result from each search in turn, so later searches count toward the top K.
    for rank in zip(*(list(zip(s["ids"], s["pages"])) for s in trace["searches"])):
        for i, p in rank:
            seen.setdefault(i, p)
    pages = list(seen.values())
    frac = lambda ps: len(set(gold_pages) & set(ps)) / len(gold_pages)
    return frac(pages[:K]), frac(pages)


def main():
    t = time.time()
    col, n_chunks, n_stored = build_index()
    assert n_chunks == n_stored, (n_chunks, n_stored)
    digests = {m.model: m.digest for m in client.list().models}
    meta = {"started": datetime.now().isoformat(), "model": MODEL, "digests": digests, "options": OPTS,
            "k": K, "max_rounds": ROUNDS, "embedder": type(col._embedding_function).__name__, "chunks": n_chunks, "index_seconds": round(time.time() - t, 1)}
    print(meta, flush=True)
    (HERE / "run_meta_v2.json").write_text(json.dumps(meta, indent=2))
    client.chat(model=MODEL, messages=[{"role": "user", "content": "hi"}], options=OPTS)  # warm-up, not timed
    gold = [json.loads(l) for l in [l for f in ("gold.jsonl", "gold_holdout.jsonl") for l in (HERE / f).read_text().splitlines()]]
    with open(HERE / "runs_v2.jsonl", "w") as log:
        for item in gold:
            arms = [("plain", plain), ("agentic", agentic)]
            for name, fn in arms if item["id"] % 2 else arms[::-1]:  # alternate order
                trace = {"searches": [], "llm_calls": 0, "prompt_tokens": 0, "output_tokens": 0}
                rec = {"id": item["id"], "arm": name, "gold": item["answer"], "error": None}
                t = time.time()
                try:
                    rec["answer"] = fn(col, item["question"], trace)
                    rec["latency_s"] = round(time.time() - t, 2)
                    rec["correct"] = correct(item, rec["answer"])
                    rec["recall_at_5"], rec["recall_all"] = recall(item["pages"], trace)
                except Exception as e:
                    rec["error"] = repr(e)
                log.write(json.dumps({**rec, **trace}, ensure_ascii=False) + "\n")
                log.flush()
                print(item["id"], name, rec.get("correct"), rec.get("recall_at_5"), rec.get("latency_s"),
                      len(trace["searches"]), rec["error"] or "", flush=True)


if __name__ == "__main__":
    main()
