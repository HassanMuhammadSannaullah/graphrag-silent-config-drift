"""Pooled context sizes (main experiment, four matched GraphRAG cells vs baseline) and long baseline answers.

Usage: python analyze_reviewer3_pooled.py <repo_dir> <thesis_root> <out_json>
Token counts use tiktoken cl100k_base via the repository's scripts/estimate_query_cost_tokens.py.
"""
import importlib.util
import json
import statistics as st
import sys
from pathlib import Path

REPO, ROOT, OUT = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
spec = importlib.util.spec_from_file_location("eqc", REPO / "scripts" / "estimate_query_cost_tokens.py")
eqc = importlib.util.module_from_spec(spec)
spec.loader.exec_module(eqc)
MAIN = ROOT / "results" / "experiments" / "hybridqa_openrouter_200q_4models_gptoss_nemotron"
MODELS = ["gpt_oss_20b", "gpt_oss_120b", "nemotron_3_nano", "nemotron_3_super"]


def load(p):
    return [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]


def pct(v, p):
    v = sorted(v)
    return v[min(len(v) - 1, int(round(p * (len(v) - 1))))]


out = {}
g_chars, g_tok, ctx_items = [], [], []
for m in MODELS:
    for r in load(MAIN / m / "standard_graphrag" / "predictions.jsonl"):
        cs = r.get("retrieved_contexts") or []
        ctx_items.append(len(cs))
        t = cs[0]["text"] if cs else ""
        g_chars.append(len(t))
        g_tok.append(eqc.n_tokens(t))
b = load(MAIN / "gpt_oss_20b" / "standard_hybrid_rag" / "predictions.jsonl")
b_chars = [len(eqc.format_baseline_context(r["retrieved_contexts"])) for r in b]
b_tok = [eqc.n_tokens(eqc.format_baseline_context(r["retrieved_contexts"])) for r in b]
for name, c, t in (("graphrag_matched_pooled", g_chars, g_tok), ("baseline", b_chars, b_tok)):
    out[name] = {"chars_median": st.median(c), "tokens_p10": pct(t, .1), "tokens_median": st.median(t),
                 "tokens_p90": pct(t, .9), "tokens_max": max(t), "n": len(t)}
out["graphrag_context_items_per_record"] = sorted(set(ctx_items))
out["graphrag_contexts_over_9500_tokens"] = sum(1 for x in g_tok if x > 9500)

long = {}
for m in MODELS:
    rows = load(MAIN / m / "standard_hybrid_rag" / "predictions.jsonl")
    toks = [eqc.n_tokens(r.get("predicted_answer") or "") for r in rows]
    long[m] = {"answers_over_64_tokens": sum(1 for x in toks if x > 64),
               "answers_over_100_tokens": sum(1 for x in toks if x > 100),
               "longest": max(toks),
               "longest_answer_tail": sorted(rows, key=lambda r: len(r.get("predicted_answer") or ""))[-1]["predicted_answer"][-160:]}
out["baseline_long_answers"] = long
Path(OUT).write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
print(json.dumps(out, indent=1, ensure_ascii=False))
