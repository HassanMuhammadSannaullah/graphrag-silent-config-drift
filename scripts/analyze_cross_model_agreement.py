"""
Cross-model question-agreement analysis for the main 4-model experiment.

Answers the supervisor's question: on the shared 200-question set, do the
four models fail on the same questions (genuinely hard questions), or do
they fail on different questions (in which case a mix/ensemble of models
could in principle answer more questions correctly than any single model)?

Uses answer_contains_gold as the correctness signal, consistent with this
thesis's existing preference for the tolerant metric over strict exact
match (Section 4.10): EM penalises correct-but-differently-phrased answers,
which would conflate "model was wrong" with "model phrased it differently"
in a per-question agreement analysis.
"""
import json
from itertools import combinations
from pathlib import Path

EXPERIMENT_DIR = Path(
    "results/experiments/hybridqa_openrouter_200q_4models_gptoss_nemotron"
)
MODELS = ["gpt_oss_20b", "gpt_oss_120b", "nemotron_3_nano", "nemotron_3_super"]
SYSTEMS = ["standard_hybrid_rag", "standard_graphrag"]


def load_correctness(model: str, system: str) -> dict:
    path = EXPERIMENT_DIR / model / system / "per_question_metrics.jsonl"
    out = {}
    for line in path.open(encoding="utf-8"):
        rec = json.loads(line)
        out[rec["question_id"]] = bool(rec["answer_contains_gold"])
    return out


def analyze_system(system: str) -> dict:
    per_model = {m: load_correctness(m, system) for m in MODELS}
    question_ids = set(per_model[MODELS[0]])
    for m in MODELS[1:]:
        assert set(per_model[m]) == question_ids, f"question ID mismatch for {m}"

    n_correct_by_question = {
        qid: sum(per_model[m][qid] for m in MODELS) for qid in question_ids
    }
    distribution = {k: 0 for k in range(len(MODELS) + 1)}
    for count in n_correct_by_question.values():
        distribution[count] += 1

    n = len(question_ids)
    individual_acc = {m: sum(per_model[m].values()) / n for m in MODELS}
    best_single_model = max(individual_acc, key=individual_acc.get)
    oracle_correct = sum(1 for c in n_correct_by_question.values() if c > 0)

    pairwise_jaccard = {}
    for a, b in combinations(MODELS, 2):
        correct_a = {q for q, v in per_model[a].items() if v}
        correct_b = {q for q, v in per_model[b].items() if v}
        union = correct_a | correct_b
        pairwise_jaccard[f"{a}__{b}"] = (
            len(correct_a & correct_b) / len(union) if union else None
        )

    return {
        "n_questions": n,
        "individual_accuracy": individual_acc,
        "best_single_model": best_single_model,
        "best_single_model_accuracy": individual_acc[best_single_model],
        "oracle_any_model_correct": oracle_correct,
        "oracle_accuracy": oracle_correct / n,
        "oracle_minus_best_single_pp": 100
        * (oracle_correct / n - individual_acc[best_single_model]),
        "agreement_distribution_models_correct": distribution,
        "universally_correct_pct": 100 * distribution[len(MODELS)] / n,
        "universally_wrong_pct": 100 * distribution[0] / n,
        "pairwise_jaccard": pairwise_jaccard,
    }


def main():
    report = {system: analyze_system(system) for system in SYSTEMS}
    print(json.dumps(report, indent=2))
    out_path = EXPERIMENT_DIR / "cross_model_agreement.json"
    out_path.write_text(json.dumps(report, indent=2))
    print(f"\nWritten to {out_path}")


if __name__ == "__main__":
    main()
