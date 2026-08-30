"""Closed-book (no-retrieval) baseline over the same 200 HybridQA questions.

Prompts each model with only the question, no retrieved context at all, so the
answer can only come from what the model already knows. Reuses the existing
model client, dataset adapter, and Evaluator so metrics are directly
comparable to the hybrid-RAG and GraphRAG runs.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

from tqdm import tqdm

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.benchmark.adapters import build_dataset_adapter
from src.benchmark.runner import _apply_model_config
from src.config import settings as cfg
from src.evaluation.evaluator import Evaluator
from src.evaluation.experiment_io import ensure_dir, write_json
from src.evaluation.schemas import SystemPrediction
from src.utils.model_client import generate_text

SYSTEM_NAME = "closed_book_no_rag"

# Same four models as the main experiment, same directory-naming convention.
# gpt-oss has no official "reasoning off" switch (unlike nemotron's
# reasoning.enabled=false) -- only a low/medium/high effort dial -- so it gets
# reasoning_effort="low" plus a bigger token budget so it doesn't run out of
# room mid-thought and return an empty answer, as it did at max_tokens=128.
MODEL_SETTINGS = {
    "gpt_oss_20b": {"model": "openai/gpt-oss-20b", "max_tokens": 512, "reasoning_effort": "low"},
    "gpt_oss_120b": {"model": "openai/gpt-oss-120b", "max_tokens": 512, "reasoning_effort": "low"},
    "nemotron_3_nano": {"model": "nvidia/nemotron-3-nano-30b-a3b", "max_tokens": 128, "reasoning_effort": None},
    "nemotron_3_super": {"model": "nvidia/nemotron-3-super-120b-a12b", "max_tokens": 128, "reasoning_effort": None},
}

DATASET_CONFIG = {
    "type": "hybridqa",
    "split": "dev",
    "limit": 200,
    "prefer_raw": True,
}

MODEL_BASE_CONFIG = {
    "backend": "local_openai",
    "base_url": "https://openrouter.ai/api/v1",
    "api_key_env": "OPENROUTER_API_KEY",
}

MAX_RETRIES = 3


def build_prompt(question: str) -> str:
    return f"""Answer the question using only what you already know.

Rules:
- Return the shortest exact answer possible.
- If you do not know the answer, return: INSUFFICIENT EVIDENCE
- Do not include explanations, markdown, or citations.

Question: {question}

Answer:"""


def answer_one(question_id: str, question_text: str, model: str, max_tokens: int, reasoning_effort: str | None) -> SystemPrediction:
    prompt = build_prompt(question_text)
    started = time.perf_counter()
    last_error: str | None = None
    for attempt in range(MAX_RETRIES):
        try:
            answer = generate_text(
                prompt,
                model=model,
                max_tokens=max_tokens,
                reasoning_effort=reasoning_effort,
            ).strip()
            return SystemPrediction(
                question_id=question_id,
                system_name=SYSTEM_NAME,
                predicted_answer=answer,
                retrieved_contexts=[],
                latency_seconds=time.perf_counter() - started,
                metadata={"generation_model": model, "no_context": True, "reasoning_effort": reasoning_effort},
            )
        except Exception as exc:  # transient OpenRouter/network errors
            last_error = str(exc)
            if attempt < MAX_RETRIES - 1:
                time.sleep(5 * (attempt + 1))
    return SystemPrediction(
        question_id=question_id,
        system_name=SYSTEM_NAME,
        predicted_answer="ERROR",
        retrieved_contexts=[],
        latency_seconds=time.perf_counter() - started,
        error=last_error,
        metadata={"generation_model": model, "no_context": True, "reasoning_effort": reasoning_effort},
    )


def run(output_root: str, concurrency: int, model_slugs: list[str]) -> None:
    # All four models share the same backend/base_url/key; the specific model
    # id is passed explicitly to generate_text() on each call below.
    _apply_model_config(MODEL_BASE_CONFIG)

    dataset = build_dataset_adapter(DATASET_CONFIG).load()
    questions = dataset.questions
    examples = dataset.evaluation_examples()
    print(f"Loaded {len(questions)} questions ({dataset.name}).")

    output_root_path = cfg.PROJECT_ROOT / output_root
    ensure_dir(output_root_path)

    active_models = [(slug, MODEL_SETTINGS[slug]) for slug in model_slugs]

    # One shared pool across all model x question pairs, so all selected
    # models run concurrently rather than one after another.
    tasks = [
        (slug, settings, question)
        for slug, settings in active_models
        for question in questions
    ]
    predictions_by_model: dict[str, list[SystemPrediction]] = {slug: [] for slug, _ in active_models}

    print(f"Dispatching {len(tasks)} requests across {len(active_models)} model(s) (concurrency={concurrency}) ...")
    with ThreadPoolExecutor(max_workers=concurrency) as executor:
        future_to_slug = {
            executor.submit(
                answer_one,
                question.question_id,
                question.question,
                settings["model"],
                settings["max_tokens"],
                settings["reasoning_effort"],
            ): slug
            for slug, settings, question in tasks
        }
        errors = 0
        with tqdm(total=len(tasks), unit="q", dynamic_ncols=True) as bar:
            for future in as_completed(future_to_slug):
                slug = future_to_slug[future]
                prediction = future.result()
                predictions_by_model[slug].append(prediction)
                if prediction.error:
                    errors += 1
                bar.set_postfix(errors=errors, refresh=False)
                bar.update(1)

    summary_path = output_root_path / "closed_book_summary.json"
    summary = {"output_root": str(output_root_path), "systems": {}}
    if summary_path.exists():
        summary = json.loads(summary_path.read_text(encoding="utf-8"))

    for slug, settings in active_models:
        model = settings["model"]
        model_dir = output_root_path / slug / SYSTEM_NAME
        evaluator = Evaluator(
            dataset_name=dataset.name,
            system_name=SYSTEM_NAME,
            model_backend=cfg.MODEL_BACKEND,
            generation_model=model,
            embedding_model="none",
            experiment_id=f"{slug}_{SYSTEM_NAME}",
            dataset_version=dataset.metadata.get("split"),
            query_mode="closed_book_no_rag",
            command="scripts/run_closed_book_baseline.py",
            run_metadata={"benchmark_dataset": dataset.metadata, "no_context": True},
        )
        result = evaluator.evaluate(examples=examples, predictions=predictions_by_model[slug], output_dir=model_dir)
        overall = result["aggregate_metrics"].get("overall", [{}])
        summary["systems"][slug] = {
            "generation_model": model,
            "prediction_count": len(predictions_by_model[slug]),
            "output_dir": str(model_dir),
            "overall_metrics": overall[0] if overall else {},
        }
        print(f"{slug} ({model}): wrote {model_dir}")

    write_json(output_root_path / "closed_book_summary.json", summary)
    print(f"\nDone. Summary: {output_root_path / 'closed_book_summary.json'}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Closed-book (no-RAG) baseline over the same 200 HybridQA questions.")
    parser.add_argument(
        "--output-dir",
        default="results/experiments/hybridqa_openrouter_200q_closed_book_no_rag",
        help="Output directory, relative to project root unless absolute.",
    )
    parser.add_argument(
        "--concurrency",
        type=int,
        default=32,
        help="Max concurrent in-flight requests across all models combined.",
    )
    parser.add_argument(
        "--models",
        default=",".join(MODEL_SETTINGS.keys()),
        help=f"Comma-separated model slugs to run. Choices: {', '.join(MODEL_SETTINGS.keys())}.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    model_slugs = [slug.strip() for slug in args.models.split(",") if slug.strip()]
    unknown = [slug for slug in model_slugs if slug not in MODEL_SETTINGS]
    if unknown:
        raise SystemExit(f"Unknown model slug(s): {unknown}. Choices: {list(MODEL_SETTINGS.keys())}")
    run(args.output_dir, args.concurrency, model_slugs)


if __name__ == "__main__":
    main()
