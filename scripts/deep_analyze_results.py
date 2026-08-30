"""Deep, cross-cutting analysis of the main 4-model experiment and the
index-vs-generation ablation study.

Reads already-completed results (questions.jsonl / predictions.jsonl /
comparison_summary.json) for every experiment in both matrix configs --
no re-running, no API calls. Recomputes answer metrics on both the raw
predicted text and a citation/markdown-stripped version of it (GraphRAG's
local-search answers frequently carry "[Data: Sources (...)]" style
citation footers that break exact-match scoring even when the underlying
answer is correct), assembles the 4x4 index-model x generation-model
matrix implied by the two configs, bootstraps confidence intervals over
the 200-question sample for the headline deltas, and buckets every
question into a mutually-exclusive error-taxonomy category.

Outputs:
  - results/analysis/deep_analysis_data.json   (all computed numbers)
  - results/analysis/deep_analysis_report.md   (auto-generated tables)
"""
from __future__ import annotations

import json
import os
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean, pstdev
from typing import Any

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.config import settings as cfg
from src.evaluation.answer_metrics import compute_answer_metrics
from src.evaluation.hallucination_metrics import compute_hallucination_metrics
from src.evaluation.normalization import normalize_tokens
from src.evaluation.schemas import RetrievedContext

ROOT = cfg.PROJECT_ROOT
MAIN_CONFIG = ROOT / "configs" / "hybridqa_openrouter_200q_4models_gptoss_nemotron.json"
ABLATION_CONFIG = ROOT / "configs" / "hybridqa_openrouter_200q_ablation_index_vs_generation.json"
OUT_DIR = ROOT / "results" / "analysis"

SHORT_MODEL = {
    "openai/gpt-oss-20b": "gpt-oss-20b",
    "openai/gpt-oss-120b": "gpt-oss-120b",
    "nvidia/nemotron-3-nano-30b-a3b": "nemotron-nano",
    "nvidia/nemotron-3-super-120b-a12b": "nemotron-super",
}
MODEL_ORDER = ["gpt-oss-20b", "gpt-oss-120b", "nemotron-nano", "nemotron-super"]

CITATION_RE = re.compile(
    r"[\[［【][^\]］】]{0,120}?"
    r"(?:Data|Sources?|Entities|Relationships)[^\]］】]{0,120}?"
    r"[\]］】]",
    re.IGNORECASE,
)
ANSWER_PREFIX_RE = re.compile(r"^\s*(\[answer\]|answer\s*:)\s*", re.IGNORECASE)
ABSTENTION_RE = re.compile(
    r"\b(i\s*(?:do\s*not|don.?t)\s*know|unknown|insufficient\s*(?:evidence|information|data)"
    r"|not\s*enough\s*information|no\s*(?:information|data|evidence)\s*(?:available|found)?"
    r"|cannot\s*(?:determine|find|answer)|unable\s*to\s*(?:determine|find|answer)"
    r"|no\s*museum\s*matches|does\s*not\s*(?:contain|provide))\b",
    re.IGNORECASE,
)

BOOT_SEED = 12345
B_DELTA = 5000
B_SPREAD = 2000

TAXONOMY_LABELS = [
    "exact_match_correct",
    "citation_format_artifact",
    "substantively_correct_verbose",
    "abstained",
    "retrieval_miss",
    "generation_error",
]


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _resolve(path: str, base: Path) -> Path:
    value = Path(path)
    return value if value.is_absolute() else (base / value).resolve()


def has_citation_marker(text: str) -> bool:
    return bool(CITATION_RE.search(text or ""))


def strip_citation_and_markdown(text: str) -> str:
    cleaned = CITATION_RE.sub("", text or "")
    cleaned = cleaned.replace("**", "").replace("*", "")
    cleaned = ANSWER_PREFIX_RE.sub("", cleaned.strip())
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned


def is_abstention_fixed(text: str) -> bool:
    return bool(ABSTENTION_RE.search(text or ""))


def gold_len_bucket(gold_answers: list[str]) -> str:
    if not gold_answers:
        return "unknown"
    n = len(normalize_tokens(gold_answers[0]))
    if n <= 1:
        return "1_word"
    if n <= 3:
        return "2_3_words"
    return "4plus_words"


def taxonomy_label(row: dict[str, Any]) -> str:
    if row["abstention_fixed"]:
        return "abstained"
    if row["raw_em"]:
        return "exact_match_correct"
    if row["clean_em"]:
        return "citation_format_artifact"
    if row["raw_contains_gold"]:
        return "substantively_correct_verbose"
    if not row["gold_in_context"]:
        return "retrieval_miss"
    return "generation_error"


def load_questions(output_dir: Path) -> dict[str, list[str]]:
    gold: dict[str, list[str]] = {}
    path = output_dir / "questions.jsonl"
    if not path.exists():
        return gold
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            gold[rec["question_id"]] = rec.get("gold_answers") or []
    return gold


def load_predictions(output_dir: Path) -> dict[str, list[dict[str, Any]]]:
    by_system: dict[str, list[dict[str, Any]]] = defaultdict(list)
    path = output_dir / "predictions.jsonl"
    if not path.exists():
        return by_system
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            by_system[rec["system_name"]].append(rec)
    return by_system


def analyze_experiment(output_dir: Path) -> tuple[dict[str, Any], dict[str, list[dict[str, Any]]]]:
    """Returns (aggregate_by_system, raw_rows_by_system)."""
    gold_by_qid = load_questions(output_dir)
    preds_by_system = load_predictions(output_dir)
    result: dict[str, Any] = {}
    rows_by_system: dict[str, list[dict[str, Any]]] = {}
    for system_name, records in preds_by_system.items():
        rows = []
        for rec in records:
            qid = rec["question_id"]
            gold_answers = gold_by_qid.get(qid, [])
            pred = rec.get("predicted_answer") or ""
            cleaned = strip_citation_and_markdown(pred)

            raw_metrics = compute_answer_metrics(pred, gold_answers)
            clean_metrics = compute_answer_metrics(cleaned, gold_answers)

            contexts = [RetrievedContext.from_dict(c) for c in (rec.get("retrieved_contexts") or [])]
            halluc_raw = compute_hallucination_metrics(
                predicted_answer=pred,
                gold_answers=gold_answers,
                retrieved_contexts=contexts,
                answer_metrics=raw_metrics,
                judge_metrics={},
            )
            halluc_clean = compute_hallucination_metrics(
                predicted_answer=cleaned,
                gold_answers=gold_answers,
                retrieved_contexts=contexts,
                answer_metrics=clean_metrics,
                judge_metrics={},
            )

            row = {
                "qid": qid,
                "bucket": gold_len_bucket(gold_answers),
                "citation": has_citation_marker(pred),
                "abstention_fixed": is_abstention_fixed(pred),
                "abstention_buggy": bool(halluc_raw["abstention"]),
                "raw_em": raw_metrics["normalized_exact_match"],
                "raw_f1": raw_metrics["token_f1"],
                "raw_contains_gold": raw_metrics["answer_contains_gold"],
                "clean_em": clean_metrics["normalized_exact_match"],
                "clean_f1": clean_metrics["token_f1"],
                "clean_contains_gold": clean_metrics["answer_contains_gold"],
                "gold_in_context": halluc_raw["gold_in_context"],
                "pred_in_context_raw": halluc_raw["prediction_in_context"],
                "pred_in_context_clean": halluc_clean["prediction_in_context"],
                "halluc_raw": halluc_raw["likely_hallucination"],
                "halluc_clean": halluc_clean["likely_hallucination"],
                "latency": rec.get("latency_seconds"),
            }
            row["taxonomy"] = taxonomy_label(row)
            rows.append(row)

        rows_by_system[system_name] = rows
        n = len(rows) or 1

        def avg(key: str) -> float:
            vals = [r[key] for r in rows if r[key] is not None]
            return mean(vals) if vals else 0.0

        buckets: dict[str, Any] = {}
        for bucket_name in ("1_word", "2_3_words", "4plus_words"):
            bucket_rows = [r for r in rows if r["bucket"] == bucket_name]
            if not bucket_rows:
                continue
            buckets[bucket_name] = {
                "n": len(bucket_rows),
                "raw_em": mean(r["raw_em"] for r in bucket_rows),
                "clean_em": mean(r["clean_em"] for r in bucket_rows),
                "raw_f1": mean(r["raw_f1"] for r in bucket_rows),
            }

        taxonomy_counts = Counter(r["taxonomy"] for r in rows)

        result[system_name] = {
            "n": len(rows),
            "raw_em": avg("raw_em"),
            "raw_f1": avg("raw_f1"),
            "raw_contains_gold": avg("raw_contains_gold"),
            "clean_em": avg("clean_em"),
            "clean_f1": avg("clean_f1"),
            "clean_contains_gold": avg("clean_contains_gold"),
            "citation_rate": sum(r["citation"] for r in rows) / n,
            "abstention_fixed_rate": sum(r["abstention_fixed"] for r in rows) / n,
            "abstention_buggy_rate": sum(r["abstention_buggy"] for r in rows) / n,
            "gold_in_context": avg("gold_in_context"),
            "pred_in_context_raw": avg("pred_in_context_raw"),
            "pred_in_context_clean": avg("pred_in_context_clean"),
            "halluc_raw_rate": avg("halluc_raw"),
            "halluc_clean_rate": avg("halluc_clean"),
            "latency_mean": avg("latency"),
            "latency_std": pstdev([r["latency"] for r in rows if r["latency"] is not None]) or 0.0,
            "buckets": buckets,
            "taxonomy": {label: taxonomy_counts.get(label, 0) / n for label in TAXONOMY_LABELS},
        }
    return result, rows_by_system


def build_matrix(cell_data: dict[tuple[str, str], dict[str, Any]], metric: str) -> dict[str, Any]:
    rows = {}
    for idx in MODEL_ORDER:
        rows[idx] = {gen: cell_data.get((idx, gen), {}).get(metric) for gen in MODEL_ORDER}
    row_means = {idx: mean(v for v in rows[idx].values() if v is not None) for idx in MODEL_ORDER}
    col_means = {
        gen: mean(rows[idx][gen] for idx in MODEL_ORDER if rows[idx][gen] is not None)
        for gen in MODEL_ORDER
    }
    diag = [cell_data.get((m, m), {}).get(metric) for m in MODEL_ORDER]
    diag = [v for v in diag if v is not None]
    off_diag = [
        cell_data.get((idx, gen), {}).get(metric)
        for idx in MODEL_ORDER
        for gen in MODEL_ORDER
        if idx != gen
    ]
    off_diag = [v for v in off_diag if v is not None]
    return {
        "rows": rows,
        "row_means_by_index_model": row_means,
        "col_means_by_generation_model": col_means,
        "row_effect_spread": max(row_means.values()) - min(row_means.values()),
        "col_effect_spread": max(col_means.values()) - min(col_means.values()),
        "matched_mean": mean(diag) if diag else None,
        "mismatched_mean": mean(off_diag) if off_diag else None,
        "matched_minus_mismatched": (mean(diag) - mean(off_diag)) if diag and off_diag else None,
    }


def fmt(v: Any, pct: bool = True) -> str:
    if v is None:
        return "n/a"
    if isinstance(v, (int, float)) and not isinstance(v, bool):
        v = float(v)
        return f"{v * 100:.1f}%" if pct else f"{v:.2f}"
    return str(v)


NON_PCT_METRICS = {"latency_mean", "latency_std"}


# ---------------------------------------------------------------------------
# Bootstrap helpers. Everything resamples the shared pool of 200 question IDs
# (all experiments ask the same 200 HybridQA-dev questions), so a bootstrap
# draw is a set of 200 qids drawn with replacement from the original 200.
# This quantifies uncertainty from the finite question sample; it does NOT
# capture run-to-run LLM sampling variance (each cell is a single pass) --
# see the Limitations section of the report.
# ---------------------------------------------------------------------------


def paired_bootstrap_delta(qids: list[str], vals_a: dict[str, float], vals_b: dict[str, float]) -> dict[str, Any]:
    rng = random.Random(BOOT_SEED)
    n = len(qids)
    observed = mean(vals_b[q] for q in qids) - mean(vals_a[q] for q in qids)
    deltas = []
    for _ in range(B_DELTA):
        sample = rng.choices(qids, k=n)
        deltas.append(mean(vals_b[q] for q in sample) - mean(vals_a[q] for q in sample))
    deltas.sort()
    lo = deltas[int(0.025 * B_DELTA)]
    hi = deltas[int(0.975 * B_DELTA)]
    p_b_gt_a = sum(1 for d in deltas if d > 0) / B_DELTA
    return {"observed_delta": observed, "ci95": [lo, hi], "p_b_greater_a": p_b_gt_a}


def group_bootstrap_delta(
    qids: list[str], group_a: list[dict[str, float]], group_b: list[dict[str, float]]
) -> dict[str, Any]:
    rng = random.Random(BOOT_SEED)
    n = len(qids)

    def group_mean(sample_qids: list[str], dicts: list[dict[str, float]]) -> float:
        vals = [d[q] for d in dicts for q in sample_qids]
        return mean(vals)

    observed = group_mean(qids, group_b) - group_mean(qids, group_a)
    deltas = []
    for _ in range(B_DELTA):
        sample = rng.choices(qids, k=n)
        deltas.append(group_mean(sample, group_b) - group_mean(sample, group_a))
    deltas.sort()
    lo = deltas[int(0.025 * B_DELTA)]
    hi = deltas[int(0.975 * B_DELTA)]
    p_b_gt_a = sum(1 for d in deltas if d > 0) / B_DELTA
    return {"observed_delta": observed, "ci95": [lo, hi], "p_b_greater_a": p_b_gt_a}


def spread_bootstrap(qids: list[str], cell_values: dict[tuple[str, str], dict[str, float]]) -> dict[str, Any]:
    rng = random.Random(BOOT_SEED)
    n = len(qids)

    def compute_spreads(sample_qids: list[str]) -> tuple[float, float]:
        cell_means = {k: mean(v[q] for q in sample_qids) for k, v in cell_values.items()}
        row_means = {idx: mean(cell_means[(idx, gen)] for gen in MODEL_ORDER) for idx in MODEL_ORDER}
        col_means = {gen: mean(cell_means[(idx, gen)] for idx in MODEL_ORDER) for gen in MODEL_ORDER}
        return max(row_means.values()) - min(row_means.values()), max(col_means.values()) - min(col_means.values())

    obs_row, obs_col = compute_spreads(qids)
    row_dist, col_dist = [], []
    col_gt_row = 0
    for _ in range(B_SPREAD):
        sample = rng.choices(qids, k=n)
        r, c = compute_spreads(sample)
        row_dist.append(r)
        col_dist.append(c)
        if c > r:
            col_gt_row += 1
    row_dist.sort()
    col_dist.sort()
    lo_i, hi_i = int(0.025 * B_SPREAD), int(0.975 * B_SPREAD)
    return {
        "observed_row_spread": obs_row,
        "observed_col_spread": obs_col,
        "row_spread_ci95": [row_dist[lo_i], row_dist[hi_i]],
        "col_spread_ci95": [col_dist[lo_i], col_dist[hi_i]],
        "p_col_greater_row": col_gt_row / B_SPREAD,
    }


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    main_matrix = _load_json(MAIN_CONFIG)
    ablation_matrix = _load_json(ABLATION_CONFIG)

    main_experiments: dict[str, Any] = {}
    main_rows: dict[str, dict[str, list[dict[str, Any]]]] = {}
    for exp in main_matrix["experiments"]:
        if not exp.get("enabled", True):
            continue
        out_dir = _resolve(exp["output_dir"], ROOT)
        print(f"Analyzing (main): {exp['id']}")
        agg, rows = analyze_experiment(out_dir)
        main_experiments[exp["id"]] = {"models": exp["models"], "output_dir": str(out_dir), "systems": agg}
        main_rows[exp["id"]] = rows

    ablation_experiments: dict[str, Any] = {}
    ablation_rows: dict[str, dict[str, list[dict[str, Any]]]] = {}
    for exp in ablation_matrix["experiments"]:
        if not exp.get("enabled", True):
            continue
        out_dir = _resolve(exp["output_dir"], ROOT)
        print(f"Analyzing (ablation): {exp['id']}")
        agg, rows = analyze_experiment(out_dir)
        ablation_experiments[exp["id"]] = {"models": exp["models"], "output_dir": str(out_dir), "systems": agg}
        ablation_rows[exp["id"]] = rows

    # ---- Build unified 4x4 index-model x generation-model matrix ----
    cell_data: dict[tuple[str, str], dict[str, Any]] = {}
    cell_rows: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for exp in main_experiments.values():
        idx = SHORT_MODEL.get(exp["models"]["graphrag_index_model"])
        gen = SHORT_MODEL.get(exp["models"]["generation_model"])
        sysdata = exp["systems"].get("standard_graphrag")
        if idx and gen and sysdata:
            cell_data[(idx, gen)] = sysdata
    for exp_id, exp in main_experiments.items():
        idx = SHORT_MODEL.get(exp["models"]["graphrag_index_model"])
        gen = SHORT_MODEL.get(exp["models"]["generation_model"])
        if idx and gen and "standard_graphrag" in main_rows[exp_id]:
            cell_rows[(idx, gen)] = main_rows[exp_id]["standard_graphrag"]
    for exp in ablation_experiments.values():
        idx = SHORT_MODEL.get(exp["models"]["graphrag_index_model"])
        gen = SHORT_MODEL.get(exp["models"]["generation_model"])
        sysdata = exp["systems"].get("standard_graphrag")
        if idx and gen and sysdata:
            cell_data[(idx, gen)] = sysdata
    for exp_id, exp in ablation_experiments.items():
        idx = SHORT_MODEL.get(exp["models"]["graphrag_index_model"])
        gen = SHORT_MODEL.get(exp["models"]["generation_model"])
        if idx and gen and "standard_graphrag" in ablation_rows[exp_id]:
            cell_rows[(idx, gen)] = ablation_rows[exp_id]["standard_graphrag"]

    matrix_metrics = [
        "raw_em",
        "clean_em",
        "raw_contains_gold",
        "raw_f1",
        "citation_rate",
        "abstention_fixed_rate",
        "gold_in_context",
        "halluc_raw_rate",
        "halluc_clean_rate",
        "latency_mean",
    ]
    matrices = {metric: build_matrix(cell_data, metric) for metric in matrix_metrics}

    # ---- Main experiment: baseline vs graphrag per model ----
    main_summary = {}
    for exp_id, exp in main_experiments.items():
        model_label = SHORT_MODEL.get(exp["models"]["generation_model"], exp["models"]["generation_model"])
        main_summary[model_label] = exp["systems"]

    # ---- Bootstrap: main experiment baseline vs graphrag (paired) ----
    main_bootstrap: dict[str, Any] = {}
    for exp_id, rows in main_rows.items():
        model_label = SHORT_MODEL.get(main_experiments[exp_id]["models"]["generation_model"], exp_id)
        base_rows = rows.get("standard_hybrid_rag")
        graph_rows = rows.get("standard_graphrag")
        if not base_rows or not graph_rows:
            continue
        qids = [r["qid"] for r in base_rows]
        base_by_qid = {r["qid"]: r for r in base_rows}
        graph_by_qid = {r["qid"]: r for r in graph_rows}
        common_qids = [q for q in qids if q in graph_by_qid]
        model_result = {}
        for metric in ("raw_em", "raw_contains_gold"):
            vals_a = {q: base_by_qid[q][metric] for q in common_qids}
            vals_b = {q: graph_by_qid[q][metric] for q in common_qids}
            model_result[metric] = paired_bootstrap_delta(common_qids, vals_a, vals_b)
        main_bootstrap[model_label] = model_result

    # ---- Bootstrap: ablation matched vs mismatched (pooled groups) ----
    common_qids = [r["qid"] for r in next(iter(cell_rows.values()))]
    ablation_bootstrap: dict[str, Any] = {}
    for key_map in ("raw_em", "clean_em", "raw_contains_gold", "citation", "abstention_fixed", "halluc_clean"):
        group_matched = []
        group_mismatched = []
        for (idx, gen), rows in cell_rows.items():
            by_qid = {r["qid"]: float(r[key_map]) for r in rows}
            if idx == gen:
                group_matched.append(by_qid)
            else:
                group_mismatched.append(by_qid)
        ablation_bootstrap[key_map] = group_bootstrap_delta(common_qids, group_matched, group_mismatched)

    # ---- Bootstrap: row-spread vs col-spread ----
    spread_bootstrap_results: dict[str, Any] = {}
    for metric_key in ("clean_em", "raw_f1", "raw_contains_gold", "abstention_fixed", "citation", "latency"):
        cell_values = {}
        for (idx, gen), rows in cell_rows.items():
            cell_values[(idx, gen)] = {r["qid"]: float(r[metric_key]) if r[metric_key] is not None else 0.0 for r in rows}
        spread_bootstrap_results[metric_key] = spread_bootstrap(common_qids, cell_values)

    # ---- Error taxonomy: aggregate by generation model / index model / matched-mismatched ----
    def pool_taxonomy(rows_list: list[list[dict[str, Any]]]) -> dict[str, float]:
        all_rows = [r for rows in rows_list for r in rows]
        n = len(all_rows) or 1
        counts = Counter(r["taxonomy"] for r in all_rows)
        return {label: counts.get(label, 0) / n for label in TAXONOMY_LABELS}

    taxonomy_by_generation_model = {}
    taxonomy_by_index_model = {}
    for model in MODEL_ORDER:
        taxonomy_by_generation_model[model] = pool_taxonomy(
            [rows for (idx, gen), rows in cell_rows.items() if gen == model]
        )
        taxonomy_by_index_model[model] = pool_taxonomy(
            [rows for (idx, gen), rows in cell_rows.items() if idx == model]
        )
    taxonomy_matched = pool_taxonomy([rows for (idx, gen), rows in cell_rows.items() if idx == gen])
    taxonomy_mismatched = pool_taxonomy([rows for (idx, gen), rows in cell_rows.items() if idx != gen])

    data_out = {
        "main_experiments": main_experiments,
        "ablation_experiments": ablation_experiments,
        "matrices": matrices,
        "main_summary_by_model": main_summary,
        "bootstrap": {
            "main_baseline_vs_graphrag": main_bootstrap,
            "ablation_matched_vs_mismatched": ablation_bootstrap,
            "spread_row_vs_col": spread_bootstrap_results,
        },
        "taxonomy": {
            "by_generation_model": taxonomy_by_generation_model,
            "by_index_model": taxonomy_by_index_model,
            "matched": taxonomy_matched,
            "mismatched": taxonomy_mismatched,
        },
    }
    (OUT_DIR / "deep_analysis_data.json").write_text(
        json.dumps(data_out, indent=2, default=str), encoding="utf-8"
    )

    # ---- Markdown report (auto-generated data tables) ----
    lines: list[str] = []
    lines.append("# Deep Analysis: Main Experiment + Index-vs-Generation Ablation Study")
    lines.append("")
    lines.append(
        "Auto-generated from on-disk `predictions.jsonl` / `questions.jsonl` for every "
        "experiment in `configs/hybridqa_openrouter_200q_4models_gptoss_nemotron.json` "
        "(main) and `configs/hybridqa_openrouter_200q_ablation_index_vs_generation.json` "
        "(ablation). Regenerate with `python scripts/deep_analyze_results.py`.\n"
    )
    lines.append(
        "`raw_*` = metrics computed on the predicted answer text exactly as generated. "
        "`clean_*` = same metrics after stripping GraphRAG citation footers "
        "(`[Data: Sources (...)]` / `【Data: Sources (...)】`) and markdown bold "
        "before scoring.\n"
    )

    lines.append("## 1. Main experiment: baseline vs GraphRAG per model\n")
    lines.append(
        "| Model | System | N | Raw EM | Clean EM | Token F1 | Contains-Gold | "
        "Citation Rate | Abstain (fixed) | Gold-in-Ctx | Halluc (raw) | Halluc (clean) | Latency (s) |"
    )
    lines.append("| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |")
    for model_label in MODEL_ORDER:
        systems = main_summary.get(model_label, {})
        for sys_name, s in systems.items():
            lines.append(
                f"| {model_label} | {sys_name} | {s['n']} | {fmt(s['raw_em'])} | {fmt(s['clean_em'])} | "
                f"{fmt(s['raw_f1'])} | {fmt(s['raw_contains_gold'])} | {fmt(s['citation_rate'])} | "
                f"{fmt(s['abstention_fixed_rate'])} | {fmt(s['gold_in_context'])} | "
                f"{fmt(s['halluc_raw_rate'])} | {fmt(s['halluc_clean_rate'])} | {fmt(s['latency_mean'], pct=False)} |"
            )
    lines.append("")

    lines.append("## 2. Ablation study: full 4x4 index-model x generation-model matrices\n")
    lines.append(
        "Rows = model that built the GraphRAG index. Columns = model used for answer "
        "generation at query time. Diagonal = matched (also the main experiment); "
        "off-diagonal = cross/mismatched (the ablation cells).\n"
    )
    for metric in matrix_metrics:
        pct = metric not in NON_PCT_METRICS
        unit = "" if pct else " (s)"
        m = matrices[metric]
        lines.append(f"### {metric}{unit}\n")
        header = "| index \\ generate | " + " | ".join(MODEL_ORDER) + " | row mean |"
        lines.append(header)
        lines.append("| --- | " + " | ".join(["---"] * len(MODEL_ORDER)) + " | --- |")
        for idx in MODEL_ORDER:
            row_vals = " | ".join(fmt(m["rows"][idx][gen], pct=pct) for gen in MODEL_ORDER)
            lines.append(f"| **{idx}** | {row_vals} | {fmt(m['row_means_by_index_model'][idx], pct=pct)} |")
        col_vals = " | ".join(fmt(m["col_means_by_generation_model"][gen], pct=pct) for gen in MODEL_ORDER)
        lines.append(f"| col mean | {col_vals} | |")
        lines.append("")
        lines.append(
            f"- Index-model effect spread (max-min row mean): **{fmt(m['row_effect_spread'], pct=pct)}**"
        )
        lines.append(
            f"- Generation-model effect spread (max-min col mean): **{fmt(m['col_effect_spread'], pct=pct)}**"
        )
        lines.append(
            f"- Matched (diagonal) mean: {fmt(m['matched_mean'], pct=pct)} | Mismatched (off-diagonal) mean: "
            f"{fmt(m['mismatched_mean'], pct=pct)} | Delta: **{fmt(m['matched_minus_mismatched'], pct=pct)}**"
        )
        lines.append("")

    lines.append("## 3. Gold-answer-length breakdown (does answer length explain low EM?)\n")
    lines.append("| Experiment | System | Bucket | N | Raw EM | Clean EM | Token F1 |")
    lines.append("| --- | --- | --- | --- | --- | --- | --- |")
    all_experiments = {**main_experiments, **ablation_experiments}
    for exp_id, exp in all_experiments.items():
        for sys_name, s in exp["systems"].items():
            for bucket_name, b in s.get("buckets", {}).items():
                lines.append(
                    f"| {exp_id} | {sys_name} | {bucket_name} | {b['n']} | {fmt(b['raw_em'])} | "
                    f"{fmt(b['clean_em'])} | {fmt(b['raw_f1'])} |"
                )
    lines.append("")

    lines.append("## 4. Bootstrap confidence intervals (B=5000/2000, resampling the 200 questions)\n")
    lines.append(
        "Resamples the shared pool of 200 question IDs with replacement. This quantifies "
        "sampling uncertainty from the finite 200-question benchmark; it does **not** capture "
        "run-to-run LLM output variance, since each cell is a single generation pass (see Limitations).\n"
    )
    lines.append("### 4a. Main experiment: GraphRAG vs baseline, per model (paired bootstrap)\n")
    lines.append("| Model | Metric | Observed delta (graphrag - baseline) | 95% CI | P(graphrag > baseline) |")
    lines.append("| --- | --- | --- | --- | --- |")
    for model_label in MODEL_ORDER:
        for metric in ("raw_em", "raw_contains_gold"):
            r = main_bootstrap.get(model_label, {}).get(metric)
            if not r:
                continue
            lines.append(
                f"| {model_label} | {metric} | {fmt(r['observed_delta'])} | "
                f"[{fmt(r['ci95'][0])}, {fmt(r['ci95'][1])}] | {r['p_b_greater_a']:.3f} |"
            )
    lines.append("")

    lines.append("### 4b. Ablation: matched vs mismatched (pooled group bootstrap)\n")
    lines.append("| Metric | Observed delta (mismatched - matched) | 95% CI | P(mismatched > matched) |")
    lines.append("| --- | --- | --- | --- |")
    for key_map, r in ablation_bootstrap.items():
        lines.append(
            f"| {key_map} | {fmt(r['observed_delta'])} | [{fmt(r['ci95'][0])}, {fmt(r['ci95'][1])}] | "
            f"{r['p_b_greater_a']:.3f} |"
        )
    lines.append("")

    lines.append("### 4c. Index-model effect spread vs. generation-model effect spread (bootstrap)\n")
    lines.append("| Metric | Row (index) spread | 95% CI | Col (generation) spread | 95% CI | P(col > row) |")
    lines.append("| --- | --- | --- | --- | --- | --- |")
    for metric_key, r in spread_bootstrap_results.items():
        pct = metric_key not in NON_PCT_METRICS and metric_key != "latency"
        lines.append(
            f"| {metric_key} | {fmt(r['observed_row_spread'], pct=pct)} | "
            f"[{fmt(r['row_spread_ci95'][0], pct=pct)}, {fmt(r['row_spread_ci95'][1], pct=pct)}] | "
            f"{fmt(r['observed_col_spread'], pct=pct)} | [{fmt(r['col_spread_ci95'][0], pct=pct)}, {fmt(r['col_spread_ci95'][1], pct=pct)}] | "
            f"{r['p_col_greater_row']:.3f} |"
        )
    lines.append("")

    lines.append("## 5. Automatic error taxonomy\n")
    lines.append(
        "Every (question, cell) pair is bucketed into exactly one mutually-exclusive category, "
        "in priority order: `abstained` (matched the fixed abstention regex) > `exact_match_correct` "
        "(raw EM=1) > `citation_format_artifact` (wrong raw EM only because of citation/markdown "
        "noise; clean EM=1) > `substantively_correct_verbose` (contains the gold fact somewhere in "
        "a longer, non-exact answer) > `retrieval_miss` (gold answer was never in the retrieved "
        "context -- not the generator's fault) > `generation_error` (context had the fact, model "
        "didn't abstain, still got it wrong).\n"
    )
    lines.append("### 5a. By generation model (pooled across all 4 index models it was paired with)\n")
    lines.append("| Generation model | " + " | ".join(TAXONOMY_LABELS) + " |")
    lines.append("| --- | " + " | ".join(["---"] * len(TAXONOMY_LABELS)) + " |")
    for model in MODEL_ORDER:
        t = taxonomy_by_generation_model[model]
        lines.append(f"| {model} | " + " | ".join(fmt(t[label]) for label in TAXONOMY_LABELS) + " |")
    lines.append("")

    lines.append("### 5b. By index model (pooled across all 4 generation models that queried it)\n")
    lines.append("| Index model | " + " | ".join(TAXONOMY_LABELS) + " |")
    lines.append("| --- | " + " | ".join(["---"] * len(TAXONOMY_LABELS)) + " |")
    for model in MODEL_ORDER:
        t = taxonomy_by_index_model[model]
        lines.append(f"| {model} | " + " | ".join(fmt(t[label]) for label in TAXONOMY_LABELS) + " |")
    lines.append("")

    lines.append("### 5c. Matched vs. mismatched (pooled)\n")
    lines.append("| Group | " + " | ".join(TAXONOMY_LABELS) + " |")
    lines.append("| --- | " + " | ".join(["---"] * len(TAXONOMY_LABELS)) + " |")
    lines.append(f"| matched | " + " | ".join(fmt(taxonomy_matched[label]) for label in TAXONOMY_LABELS) + " |")
    lines.append(f"| mismatched | " + " | ".join(fmt(taxonomy_mismatched[label]) for label in TAXONOMY_LABELS) + " |")
    lines.append("")

    (OUT_DIR / "deep_analysis_report.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"\nWrote {OUT_DIR / 'deep_analysis_data.json'}")
    print(f"Wrote {OUT_DIR / 'deep_analysis_report.md'}")


if __name__ == "__main__":
    main()
