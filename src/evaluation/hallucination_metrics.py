"""Hallucination-oriented evaluation metrics for RAG experiments."""
from __future__ import annotations

import re
from typing import Any

from .normalization import normalize_answer_text
from .schemas import RetrievedContext


# Matched against the raw (pre-normalization) predicted answer. normalize_answer_text
# deliberately keeps trailing periods and turns apostrophes into spaces (so numeric/date
# answers like "3.14" or "U.S." survive normalization), which meant the previous
# exact-set-membership check here (comparing a normalized string like "i do not know."
# against un-normalized entries like "do not know") could never match. A regex over the
# raw text sidesteps that mismatch entirely. Validated by hand against 60 sampled
# predictions from this project's benchmark runs (100% agreement) -- see
# results/analysis/deep_analysis_report.md, section "Regex heuristic validation".
ABSTENTION_RE = re.compile(
    r"\b(i\s*(?:do\s*not|don.?t)\s*know|unknown|insufficient\s*(?:evidence|information|data)"
    r"|not\s*enough\s*information|no\s*(?:information|data|evidence)\s*(?:available|found)?"
    r"|cannot\s*(?:determine|find|answer)|unable\s*to\s*(?:determine|find|answer))\b",
    re.IGNORECASE,
)


def _is_abstention(predicted_answer: str) -> bool:
    return bool(ABSTENTION_RE.search(predicted_answer or ""))


def _joined_context(retrieved_contexts: list[RetrievedContext] | None) -> str:
    if not retrieved_contexts:
        return ""
    return "\n\n".join(ctx.text or ctx.id or "" for ctx in retrieved_contexts)


def compute_hallucination_metrics(
    *,
    predicted_answer: str,
    gold_answers: list[str],
    retrieved_contexts: list[RetrievedContext] | None,
    answer_metrics: dict[str, Any],
    judge_metrics: dict[str, Any],
) -> dict[str, Any]:
    normalized_prediction = normalize_answer_text(predicted_answer or "")
    normalized_context = normalize_answer_text(_joined_context(retrieved_contexts))
    normalized_gold = [normalize_answer_text(answer) for answer in gold_answers if answer]

    abstained = int(_is_abstention(predicted_answer))
    prediction_in_context = int(bool(normalized_prediction) and normalized_prediction in normalized_context)
    gold_in_context = int(any(answer and answer in normalized_context for answer in normalized_gold))

    unsupported_prediction = int(
        bool(normalized_prediction)
        and not abstained
        and not prediction_in_context
        and bool(normalized_context)
    )

    faithfulness = judge_metrics.get("faithfulness")
    if faithfulness is None:
        faithfulness_gap = 1.0 - float(answer_metrics.get("normalized_exact_match", 0)) if unsupported_prediction else 0.0
    else:
        faithfulness_gap = max(0.0, min(1.0, 1.0 - float(faithfulness)))

    likely_hallucination = int(
        not abstained
        and float(answer_metrics.get("normalized_exact_match", 0)) == 0.0
        and (
            unsupported_prediction == 1
            or (gold_in_context == 1 and prediction_in_context == 0)
            or faithfulness_gap >= 0.5
        )
    )

    return {
        "abstention": abstained,
        "prediction_in_context": prediction_in_context,
        "gold_in_context": gold_in_context,
        "unsupported_prediction": unsupported_prediction,
        "likely_hallucination": likely_hallucination,
        "hallucination_score": faithfulness_gap,
    }
