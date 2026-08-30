"""
Seed the GraphRAG query cache from existing predictions.jsonl files.

Reads saved predictions from previous runs and writes them into
cache/graphrag_queries/ so the pipeline can read them instead of calling the API.

The cache key must match EXACTLY what graphrag_pipeline.py will use:
    sha256({resolved_workspace_dir}::{query_method}::{response_type}::{max_context_tokens}::{generation_model}::{question})

Usage:
    python scripts/seed_graphrag_query_cache.py
"""
import hashlib
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from src.config import settings as cfg

CACHE_DIR = cfg.PROJECT_ROOT / "cache" / "graphrag_queries"

EXPERIMENTS = [
    {
        "label": "mistral_nemo",
        "predictions_path": "results/experiments/hybridqa_openrouter_200q_3models/mistral_nemo_12b/standard_graphrag/predictions.jsonl",
        "workspace_dir":    "results/experiments/hybridqa_openrouter_200q_3models/mistral_nemo_12b/graphrag_workspace",
        "query_method":     "local",
        "response_type":    "shortest exact answer, as few words as possible",
        "max_context_tokens": 10000,
        "generation_model": "mistralai/mistral-nemo",
    },
    {
        "label": "qwen_2_5_7b",
        "predictions_path": "results/experiments/hybridqa_openrouter_200q_3models/qwen_2_5_7b/standard_graphrag/predictions.jsonl",
        "workspace_dir":    "results/experiments/hybridqa_openrouter_200q_3models/qwen_2_5_7b/graphrag_workspace",
        "query_method":     "local",
        "response_type":    "shortest exact answer, as few words as possible",
        "max_context_tokens": 10000,
        "generation_model": "qwen/qwen-2.5-7b-instruct",
    },
    {
        "label": "llama_3_1_8b",
        "predictions_path": "results/experiments/hybridqa_openrouter_200q_3models/llama_3_1_8b/standard_graphrag/predictions.jsonl",
        "workspace_dir":    "results/experiments/hybridqa_openrouter_200q_3models/llama_3_1_8b/graphrag_workspace",
        "query_method":     "local",
        "response_type":    "shortest exact answer, as few words as possible",
        "max_context_tokens": 10000,
        "generation_model": "meta-llama/llama-3.1-8b-instruct",
    },
]


def main() -> None:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Cache directory: {CACHE_DIR}\n")

    grand_total = 0
    for exp in EXPERIMENTS:
        predictions_path = cfg.PROJECT_ROOT / exp["predictions_path"]
        workspace_dir    = str((cfg.PROJECT_ROOT / exp["workspace_dir"]).resolve())

        if not predictions_path.exists():
            print(f"[{exp['label']}] SKIP — file not found: {predictions_path}")
            continue

        written = skipped = 0
        for raw in predictions_path.read_text(encoding="utf-8").splitlines():
            if not raw.strip():
                continue
            pred = json.loads(raw)
            question = pred.get("question", "")
            if not question:
                continue

            cache_key = (
                f"{workspace_dir}"
                f"::{exp['query_method']}"
                f"::{exp['response_type']}"
                f"::{exp['max_context_tokens']}"
                f"::{exp['generation_model']}"
                f"::{question}"
            )
            digest = hashlib.sha256(cache_key.encode("utf-8")).hexdigest()
            cache_file = CACHE_DIR / f"{digest}.json"

            if cache_file.exists():
                skipped += 1
            else:
                cache_file.write_text(json.dumps(pred, ensure_ascii=False), encoding="utf-8")
                written += 1

        print(f"[{exp['label']}]  written={written}  already_cached={skipped}")
        grand_total += written

    total_files = len(list(CACHE_DIR.glob("*.json")))
    print(f"\nNew entries written : {grand_total}")
    print(f"Total files in cache: {total_files}")

    # Quick sanity check — show one sample entry
    sample_file = next(CACHE_DIR.glob("*.json"), None)
    if sample_file:
        sample = json.loads(sample_file.read_text(encoding="utf-8"))
        print(f"\nSample entry:")
        print(f"  question_id : {sample.get('question_id')}")
        print(f"  question    : {sample.get('question', '')[:90]}")
        print(f"  answer      : {sample.get('predicted_answer')}")


if __name__ == "__main__":
    main()
