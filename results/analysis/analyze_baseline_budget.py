"""Analysis of the budget-matched baseline rerun for the paper (Table 5 and Section 3.3).

Usage: python analyze_baseline_budget.py <repo_dir> [run_name, default full_run_1]
Writes results/analysis/baseline_budget_analysis.json.

For each gpt-oss model and rerun condition: EM, token F1, contains-gold, abstention, likely hallucination,
empty answers, finish reasons, completion tokens; paired bootstrap (B=5,000, seed 12345) of GraphRAG minus
baseline for EM and contains-gold, with GraphRAG taken from the main experiment's matched cell.
"""
import json
import random
import statistics as st
import sys
from collections import Counter
from pathlib import Path

REPO = Path(sys.argv[1]).resolve()
sys.path.insert(0, str(REPO))
from src.evaluation.answer_metrics import compute_answer_metrics  # noqa: E402
from src.evaluation.hallucination_metrics import compute_hallucination_metrics  # noqa: E402
from src.evaluation.schemas import RetrievedContext  # noqa: E402

THESIS = Path(__file__).resolve().parents[2]
MAIN = THESIS / "results" / "experiments" / "hybridqa_openrouter_200q_4models_gptoss_nemotron"
RUN = THESIS / "results" / "experiments" / "hybridqa_openrouter_200q_baseline_budget" / (
    sys.argv[2] if len(sys.argv) > 2 else "full_run_1")
OUT_NAME = "baseline_budget_analysis.json" if RUN.name == "full_run_1" else f"baseline_budget_analysis_{RUN.name}.json"
MODELS = ["gpt_oss_20b", "gpt_oss_120b"]


def load(p):
    return [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]


def metrics(pred, gold, ctxs):
    am = compute_answer_metrics(pred, gold)
    hm = compute_hallucination_metrics(predicted_answer=pred, gold_answers=gold, retrieved_contexts=ctxs,
                                       answer_metrics=am, judge_metrics={})
    return {"em": float(am["normalized_exact_match"]), "f1": float(am["token_f1"]),
            "cg": float(am["answer_contains_gold"]), "abst": float(hm["abstention"]),
            "hal": float(hm["likely_hallucination"]), "empty": float(not (pred or "").strip())}


def boot(qids, a, b_, B=5000, seed=12345):
    """Same procedure as paired_bootstrap_delta in scripts/deep_analyze_results.py (Table 4 of the paper)."""
    rng = random.Random(seed)
    n = len(qids)
    ds = []
    for _ in range(B):
        s = rng.choices(qids, k=n)
        ds.append(st.mean(b_[q] for q in s) - st.mean(a[q] for q in s))
    ds.sort()
    return [100 * ds[int(0.025 * B)], 100 * ds[int(0.975 * B)]], sum(1 for d in ds if d > 0) / B


def main():
    out = {"source": str(RUN.relative_to(THESIS)), "models": {}}
    calls = load(RUN / "baseline_calls.jsonl")
    assert len(calls) == 800 and not any(c.get("error") for c in calls)
    out["cost_usd"] = sum(c["cost_usd"] or 0 for c in calls)
    out["providers"] = dict(Counter(f"{c['model']}:{c['provider']}" for c in calls))
    for m in MODELS:
        preds = {r["question_id"]: r for r in load(MAIN / m / "standard_hybrid_rag" / "predictions.jsonl")}
        grag = {r["question_id"]: r for r in load(MAIN / m / "standard_graphrag" / "per_question_metrics.jsonl")}
        ctx = {q: [RetrievedContext(**{k: d[k] for k in ("id", "text", "score", "rank", "source_type")})
                   for d in r["retrieved_contexts"]] for q, r in preds.items()}
        res = {}
        # original baseline answers, rescored (identical to the logged metrics, checked in score_baseline.py)
        rows = {"original": {q: metrics(r["predicted_answer"], r["gold_answer"], ctx[q]) for q, r in preds.items()}}
        for cond in ("cap128", "uncapped"):
            cs = [c for c in calls if c["model"] == m and c["condition"] == cond]
            rows[cond] = {c["question_id"]: metrics(c["predicted_answer"], preds[c["question_id"]]["gold_answer"],
                                                    ctx[c["question_id"]]) for c in cs}
            ct = sorted(c["usage"]["completion_tokens"] for c in cs)
            res[cond + "_calls"] = {
                "finish_reasons": dict(Counter(c["finish_reason"] for c in cs)),
                "completion_tokens_median": st.median(ct), "completion_tokens_p90": ct[int(0.9 * len(ct))],
                "completion_tokens_max": ct[-1], "over_128": sum(1 for t in ct if t > 128)}
        g = {q: {"em": float(r["normalized_exact_match"]), "cg": float(r["answer_contains_gold"])} for q, r in grag.items()}
        # question order of the baseline per-question metrics, as in deep_analyze_results.py
        qids = [r["question_id"] for r in load(MAIN / m / "standard_hybrid_rag" / "per_question_metrics.jsonl")]
        res["graphrag"] = {"em": 100 * st.mean(g[q]["em"] for q in qids), "cg": 100 * st.mean(g[q]["cg"] for q in qids)}
        for name, rr in rows.items():
            agg = {k: 100 * st.mean(rr[q][k] for q in qids) for k in ("em", "f1", "cg", "abst", "hal")}
            agg["empty"] = int(sum(rr[q]["empty"] for q in qids))
            for k in ("em", "cg"):
                ci, pos = boot(qids, {q: rr[q][k] for q in qids}, {q: g[q][k] for q in qids})
                agg[f"delta_{k}"] = 100 * st.mean(g[q][k] - rr[q][k] for q in qids)
                agg[f"delta_{k}_ci95"] = ci
                agg[f"delta_{k}_frac_pos"] = pos
            res[name] = agg
        out["models"][m] = res
    (Path(__file__).parent / OUT_NAME).write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
