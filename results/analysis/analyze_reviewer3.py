"""Reviewer 3 evidence, computed offline from logged predictions (no model or API calls).

Usage: python analyze_reviewer3.py <repo_dir> <thesis_root> <out_json>

1. Baseline retrieval settings actually used (from each run's benchmark_config.json)
   and evidence that the cross-encoder re-ranker ran (rerank scores on retrieved items).
2. Final context and full-prompt size distributions for both systems, in characters and in
   cl100k_base tokens, rebuilt with the repository's own prompt templates
   (scripts/estimate_query_cost_tokens.py), the same approximation GraphRAG uses internally.
3. Answer-length distributions and empty answers per system and model.
4. Rendered-message comparison: for each fixed index and question, whether the full
   rendered input (prompt template, response instruction, context, question) is identical
   across the four generation models; and the same check for the baseline.
"""
import hashlib
import importlib.util
import json
import statistics as st
import sys
from collections import Counter, defaultdict
from pathlib import Path

REPO, ROOT, OUT = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])

spec = importlib.util.spec_from_file_location("eqc", REPO / "scripts" / "estimate_query_cost_tokens.py")
eqc = importlib.util.module_from_spec(spec)
spec.loader.exec_module(eqc)

EXP = ROOT / "results" / "experiments"
MAIN = EXP / "hybridqa_openrouter_200q_4models_gptoss_nemotron"
ABL = EXP / "hybridqa_openrouter_200q_ablation"
WS = {"gpt_oss_20b": "gpt-oss-20b", "gpt_oss_120b": "gpt-oss-120b",
      "nemotron_3_nano": "nemotron-nano", "nemotron_3_super": "nemotron-super"}
GEN = {"openai/gpt-oss-20b": "gpt-oss-20b", "openai/gpt-oss-120b": "gpt-oss-120b",
       "nvidia/nemotron-3-nano-30b-a3b": "nemotron-nano", "nvidia/nemotron-3-super-120b-a12b": "nemotron-super"}


def load(p):
    return [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]


def idx_of(rec):
    ws = (rec.get("raw_system_metadata") or {}).get("workspace_dir", "")
    for k, v in WS.items():
        if f"\\{k}\\" in ws or f"/{k}/" in ws:
            return v
    raise ValueError(ws)


def q(values):
    v = sorted(values)
    n = len(v)

    def pct(p):
        return v[min(n - 1, int(round(p * (n - 1))))]
    return {"n": n, "min": v[0], "p10": pct(0.10), "p25": pct(0.25), "median": st.median(v),
            "p75": pct(0.75), "p90": pct(0.90), "max": v[-1], "mean": round(st.mean(v), 1)}


out = {}

# 1. Baseline retrieval settings and re-ranker evidence
settings = {}
rerank = {}
meta_keys = defaultdict(Counter)
for m in WS:
    cfg = json.load(open(MAIN / m / "benchmark_config.json", encoding="utf-8"))
    flat = json.dumps(cfg)
    keep = {}
    for key in ["top_k", "dense_top_k", "lexical_top_k", "fusion_k", "use_reranker", "reranker_model",
                "max_context_chars", "embedding_model"]:
        def find(o):
            if isinstance(o, dict):
                if key in o:
                    return o[key]
                for vv in o.values():
                    r = find(vv)
                    if r is not None:
                        return r
            elif isinstance(o, list):
                for vv in o:
                    r = find(vv)
                    if r is not None:
                        return r
            return None
        keep[key] = find(cfg)
    settings[WS[m]] = keep
    recs = load(MAIN / m / "standard_hybrid_rag" / "predictions.jsonl")
    n_items = n_scored = 0
    per_q = []
    for r in recs:
        items = r.get("retrieved_contexts") or []
        per_q.append(len(items))
        for c in items:
            n_items += 1
            md = c.get("metadata") or {}
            if md.get("rerank_score") is not None or c.get("rerank_score") is not None:
                n_scored += 1
        for k in (r.get("raw_system_metadata") or {}):
            meta_keys["baseline"][k] += 1
    rerank[WS[m]] = {"items": n_items, "items_with_rerank_score": n_scored,
                     "passages_per_question": dict(Counter(per_q))}
    for r in load(MAIN / m / "standard_graphrag" / "predictions.jsonl"):
        for k in (r.get("raw_system_metadata") or {}):
            meta_keys["graphrag"][k] += 1
out["baseline_settings"] = settings
out["rerank_evidence"] = rerank
out["raw_metadata_keys"] = {k: dict(v) for k, v in meta_keys.items()}

# 2 and 3. Context, prompt and answer size distributions (main experiment)
sizes = {}
for m in WS:
    sizes[WS[m]] = {}
    for system, builder in [("standard_hybrid_rag", eqc.build_baseline_prompt),
                            ("standard_graphrag", eqc.build_graphrag_prompt)]:
        recs = load(MAIN / m / system / "predictions.jsonl")
        ctx_chars, ctx_tok, prm_tok, ans_tok, ans_words = [], [], [], [], []
        empty = 0
        capped = 0
        for r in recs:
            cs = r.get("retrieved_contexts") or []
            if system == "standard_hybrid_rag":
                ctx = eqc.format_baseline_context(cs)
                total = sum(len(f"[{c['rank']}] id={c['id']} type={c['source_type']}\n{c['text']}".strip()) for c in cs)
                if total > eqc.MAX_CONTEXT_CHARS:
                    capped += 1
            else:
                ctx = cs[0]["text"] if cs else ""
            ctx_chars.append(len(ctx))
            ctx_tok.append(eqc.n_tokens(ctx))
            prm_tok.append(eqc.n_tokens(builder(r["question"], cs)))
            a = r.get("predicted_answer") or ""
            if not a.strip():
                empty += 1
            ans_tok.append(eqc.n_tokens(a))
            ans_words.append(len(a.split()))
        sizes[WS[m]][system] = {"context_chars": q(ctx_chars), "context_tokens": q(ctx_tok),
                                "prompt_tokens": q(prm_tok), "answer_tokens": q(ans_tok),
                                "answer_words": q(ans_words), "empty_answers": empty,
                                "baseline_contexts_over_char_cap": capped if system == "standard_hybrid_rag" else None}
out["sizes_main"] = sizes

# Pooled distributions across the four models per system (baseline contexts are generator-independent)
pooled = {}
for system in ["standard_hybrid_rag", "standard_graphrag"]:
    pooled[system] = {}
out["sizes_note"] = "tokens are tiktoken cl100k_base counts, as in scripts/estimate_query_cost_tokens.py"

# 4. Rendered-message comparison
def h(s):
    return hashlib.md5(s.encode("utf-8")).hexdigest()

# GraphRAG: all 16 cells (4 matched from main, 12 mismatched from ablation)
cells = []
for m in WS:
    cells.append(MAIN / m / "standard_graphrag" / "predictions.jsonl")
for d in sorted(ABL.iterdir()):
    p = d / "standard_graphrag" / "predictions.jsonl"
    if p.exists():
        cells.append(p)
rendered = defaultdict(dict)  # (index, qid) -> gen -> hash
ctx_only = defaultdict(dict)
gctx_tok = defaultdict(list)
for p in cells:
    for r in load(p):
        ix = idx_of(r)
        g = GEN[r["generation_model"]]
        rendered[(ix, r["question_id"])][g] = h(eqc.build_graphrag_prompt(r["question"], r.get("retrieved_contexts") or []))
        ctx_only[(ix, r["question_id"])][g] = h((r.get("retrieved_contexts") or [{}])[0].get("text", ""))
n_groups = len(rendered)
complete = [k for k, v in rendered.items() if len(v) == 4]
ident = [k for k in complete if len(set(rendered[k].values())) == 1]
diff = [k for k in complete if len(set(rendered[k].values())) > 1]
# among differing groups: how many distinct inputs and does the matched generator differ from the majority
diff_detail = Counter()
for k in diff:
    ix = k[0]
    hs = rendered[k]
    c = Counter(hs.values())
    maj, _ = c.most_common(1)[0]
    odd = [g for g, v in hs.items() if v != maj]
    for g in odd:
        diff_detail["matched" if g == ix else "mismatched"] += 1
out["graphrag_rendered_inputs"] = {
    "index_question_groups": n_groups, "groups_with_all_4_generators": len(complete),
    "identical_full_rendered_input": len(ident), "differing": len(diff),
    "generators_deviating_from_majority_input": dict(diff_detail),
    "context_only_identical": sum(1 for k in complete if len(set(ctx_only[k].values())) == 1),
}

# Baseline: retrieved passage ids per question across the four generators
bl = defaultdict(dict)
for m in WS:
    for r in load(MAIN / m / "standard_hybrid_rag" / "predictions.jsonl"):
        bl[r["question_id"]][WS[m]] = h(eqc.build_baseline_prompt(r["question"], r.get("retrieved_contexts") or []))
out["baseline_rendered_inputs"] = {"questions": len(bl),
                                   "identical_across_4_generators": sum(1 for v in bl.values() if len(set(v.values())) == 1)}

# Response instruction recorded in every GraphRAG cell config
resp = Counter()
for p in cells:
    cfgp = p.parent.parent / "benchmark_config.json"
    if cfgp.exists():
        s = json.dumps(json.load(open(cfgp, encoding="utf-8")))
        import re
        for mm in re.findall(r'"response_type": "([^"]*)"', s):
            resp[mm] += 1
out["response_type_in_configs"] = dict(resp)

Path(OUT).write_text(json.dumps(out, indent=1), encoding="utf-8")
print(json.dumps(out, indent=1))
