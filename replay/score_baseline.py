"""Score the budget-matched baseline rerun with the paper's own scoring code.

Usage: python score_baseline.py <repo_dir> <run_dir>

1. Validation: re-scores the ORIGINAL baseline answers and checks that EM and likely-hallucination equal the
   logged per_question_metrics.jsonl of the main experiment exactly.
2. Scores every rerun call (same retrieved passages as context) and writes <run_dir>/scored_calls.jsonl and
   <run_dir>/score_summary.json, with per (condition, model): EM, empty answers, finish reasons, abstention,
   likely hallucination, answered-only EM, completion tokens, and the paired EM difference to GraphRAG
   (main experiment, matched cell) with a 5,000-sample bootstrap 95% CI (seed 12345).
"""
import json
import random
import statistics as st
import sys
from collections import Counter
from pathlib import Path

REPO = Path(sys.argv[1]).resolve()
RUN = Path(sys.argv[2]).resolve()
sys.path.insert(0, str(REPO))
from src.evaluation.answer_metrics import compute_answer_metrics  # noqa: E402
from src.evaluation.hallucination_metrics import compute_hallucination_metrics  # noqa: E402
from src.evaluation.schemas import RetrievedContext  # noqa: E402

MAIN = Path(__file__).resolve().parents[1] / "results" / "experiments" / "hybridqa_openrouter_200q_4models_gptoss_nemotron"
MODELS = ["gpt_oss_20b", "gpt_oss_120b"]


def load(path):
    return [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]


def score(pred, gold, ctxs):
    am = compute_answer_metrics(pred, gold)
    hm = compute_hallucination_metrics(predicted_answer=pred, gold_answers=gold, retrieved_contexts=ctxs,
                                       answer_metrics=am, judge_metrics={})
    return {"em": float(am["normalized_exact_match"]), "hallucination": int(hm["likely_hallucination"]),
            "abstained": int(hm["abstention"]), "empty": int(not (pred or "").strip()),
            "gold_in_context": int(hm["gold_in_context"])}


def boot_ci(diffs, b=5000, seed=12345):
    rng = random.Random(seed)
    n = len(diffs)
    means = sorted(sum(diffs[rng.randrange(n)] for _ in range(n)) / n for _ in range(b))
    return means[int(0.025 * b)], means[int(0.975 * b) - 1]


def main():
    ctx, gold, orig_metrics, graphrag_em = {}, {}, {}, {}
    for m in MODELS:
        for r in load(MAIN / m / "standard_hybrid_rag" / "predictions.jsonl"):
            ctx[(m, r["question_id"])] = [RetrievedContext(**{k: d[k] for k in ("id", "text", "score", "rank", "source_type")})
                                          for d in r["retrieved_contexts"]]
            gold[(m, r["question_id"])] = r["gold_answer"]
        for r in load(MAIN / m / "standard_hybrid_rag" / "per_question_metrics.jsonl"):
            orig_metrics[(m, r["question_id"])] = (r["predicted_answer"], float(r["normalized_exact_match"]),
                                                   int(r["likely_hallucination"]))
        for r in load(MAIN / m / "standard_graphrag" / "per_question_metrics.jsonl"):
            graphrag_em[(m, r["question_id"])] = float(r["normalized_exact_match"])

    # 1. validation on the original answers
    bad = 0
    for k, (pred, em, hal) in orig_metrics.items():
        s = score(pred, gold[k], ctx[k])
        bad += (s["em"] != em) or (s["hallucination"] != hal)
    print(f"validation: {len(orig_metrics)} original baseline answers re-scored, {bad} mismatches")
    assert bad == 0

    # 2. score the rerun
    calls = [r for r in load(RUN / "baseline_calls.jsonl") if not r.get("error")]
    errors = sum(1 for r in load(RUN / "baseline_calls.jsonl") if r.get("error"))
    rows = []
    for r in calls:
        k = (r["model"], r["question_id"])
        s = score(r["predicted_answer"], gold[k], ctx[k])
        rows.append({**{f: r[f] for f in ("call_key", "condition", "model", "question_id", "predicted_answer",
                                          "finish_reason", "provider")},
                     "completion_tokens": (r.get("usage") or {}).get("completion_tokens"),
                     "graphrag_em": graphrag_em[k], **s})
    with open(RUN / "scored_calls.jsonl", "w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    summary = {"validation_mismatches": bad, "errors": errors, "cost_usd": sum(r.get("cost_usd") or 0 for r in calls),
               "groups": {}}
    orig = {m: [v for k, v in orig_metrics.items() if k[0] == m] for m in MODELS}
    for m in MODELS:
        summary["groups"][f"original|{m}"] = {
            "n": len(orig[m]), "em": 100 * st.mean(v[1] for v in orig[m]),
            "empty": sum(1 for v in orig[m] if not v[0].strip()),
            "hallucination": 100 * st.mean(v[2] for v in orig[m]),
            "graphrag_em": 100 * st.mean(graphrag_em[(m, q)] for (mm, q) in orig_metrics if mm == m)}
    for cond in ("cap128", "uncapped"):
        for m in MODELS:
            g = [r for r in rows if r["condition"] == cond and r["model"] == m]
            if not g:
                continue
            ans = [r for r in g if not r["empty"]]
            diffs = [r["graphrag_em"] - r["em"] for r in g]
            ct = sorted(r["completion_tokens"] for r in g if r["completion_tokens"] is not None)
            summary["groups"][f"{cond}|{m}"] = {
                "n": len(g), "em": 100 * st.mean(r["em"] for r in g), "empty": sum(r["empty"] for r in g),
                "finish_reasons": dict(Counter(r["finish_reason"] for r in g)),
                "providers": dict(Counter(r["provider"] for r in g)),
                "abstention": 100 * st.mean(r["abstained"] for r in g),
                "hallucination": 100 * st.mean(r["hallucination"] for r in g),
                "answered": len(ans), "answered_em": 100 * st.mean(r["em"] for r in ans) if ans else None,
                "graphrag_em": 100 * st.mean(r["graphrag_em"] for r in g),
                "graphrag_minus_baseline_em": 100 * st.mean(diffs),
                "graphrag_minus_baseline_ci95": [100 * x for x in boot_ci(diffs)],
                "completion_tokens_median": ct[len(ct) // 2] if ct else None,
                "completion_tokens_max": ct[-1] if ct else None}
    (RUN / "score_summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
