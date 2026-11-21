"""Execution-path checks: differing contexts, latency (cache-hit signs), and the baseline empty-answer sensitivity.
Usage: python check_paths.py <experiments_dir> <out_json>"""
import difflib
import json
import statistics as st
import sys
from collections import Counter
from pathlib import Path

EXP = Path(sys.argv[1])
WS = {"gpt_oss_20b": "gpt-oss-20b", "gpt_oss_120b": "gpt-oss-120b", "nemotron_3_nano": "nemotron-nano", "nemotron_3_super": "nemotron-super"}
GEN = {"openai/gpt-oss-20b": "gpt-oss-20b", "openai/gpt-oss-120b": "gpt-oss-120b",
       "nvidia/nemotron-3-nano-30b-a3b": "nemotron-nano", "nvidia/nemotron-3-super-120b-a12b": "nemotron-super"}
MAIN = EXP / "hybridqa_openrouter_200q_4models_gptoss_nemotron"


def idx(r):
    w = r["raw_system_metadata"]["workspace_dir"].replace("\\", "/")
    return next(v for k, v in WS.items() if f"/{k}/" in w)


cells = {}
for f in list(MAIN.glob("*/standard_graphrag/predictions.jsonl")) + list((EXP / "hybridqa_openrouter_200q_ablation").glob("*/standard_graphrag/predictions.jsonl")):
    rs = [json.loads(l) for l in open(f, encoding="utf-8")]
    cells[(idx(rs[0]), GEN[rs[0]["generation_model"]])] = {r["question_id"]: r for r in rs}


def ctx(r):
    return "\n".join(c["text"] for c in r["retrieved_contexts"])


out = {}
odd, sims, sec = Counter(), [], Counter()
for i in WS.values():
    for q in cells[(i, i)]:
        c = {g: ctx(cells[(i, g)][q]) for g in WS.values()}
        if len(set(c.values())) > 1:
            maj = Counter(c.values()).most_common(1)[0][0]
            for g, v in c.items():
                if v != maj:
                    odd["matched" if g == i else "mismatched"] += 1
                    sims.append(difflib.SequenceMatcher(None, v[:4000], maj[:4000]).ratio())
                    sec[(v.count("\n") - maj.count("\n") > 0, len(v) - len(maj))] += 0
out["differing_contexts_odd_one_out"] = dict(odd)
out["differing_contexts_similarity_median"] = round(st.median(sims), 3) if sims else None
out["latency"] = {}
for (i, g), d in sorted(cells.items()):
    L = sorted(r["latency_seconds"] for r in d.values())
    out["latency"][f"{i}|{g}"] = dict(min=round(L[0], 2), median=round(st.median(L), 2), under_1s=sum(x < 1 for x in L))

# baseline empty-answer sensitivity: GraphRAG vs baseline on questions where the baseline answered
sens = {}
for k, m in WS.items():
    b = {r["question_id"]: r for r in (json.loads(l) for l in open(MAIN / k / "standard_hybrid_rag/per_question_metrics.jsonl", encoding="utf-8"))}
    g = {r["question_id"]: r for r in (json.loads(l) for l in open(MAIN / k / "standard_graphrag/per_question_metrics.jsonl", encoding="utf-8"))}
    ne = [q for q in b if (b[q]["predicted_answer"] or "").strip()]
    em = lambda d, qs, key: round(100 * sum(d[q]["metrics"][key] for q in qs) / len(qs), 1)
    sens[m] = dict(baseline_nonempty=len(ne),
                   baseline_em_all=em(b, list(b), "normalized_exact_match"), graphrag_em_all=em(g, list(b), "normalized_exact_match"),
                   baseline_em_nonempty=em(b, ne, "normalized_exact_match"), graphrag_em_same_qs=em(g, ne, "normalized_exact_match"),
                   baseline_cg_nonempty=em(b, ne, "answer_contains_gold"), graphrag_cg_same_qs=em(g, ne, "answer_contains_gold"),
                   baseline_halluc_all=em(b, list(b), "likely_hallucination"), baseline_halluc_nonempty=em(b, ne, "likely_hallucination"),
                   graphrag_halluc_all=em(g, list(g), "likely_hallucination"),
                   baseline_halluc_from_empty=sum(b[q]["metrics"]["likely_hallucination"] for q in b if q not in ne))
out["baseline_empty_sensitivity"] = sens
Path(sys.argv[2]).write_text(json.dumps(out, indent=1), encoding="utf-8")
print(json.dumps(out, indent=1))
