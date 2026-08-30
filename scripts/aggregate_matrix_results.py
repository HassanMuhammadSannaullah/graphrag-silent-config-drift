"""Rebuild the combined matrix_summary.json / model_comparison_report.md for a
benchmark matrix whose experiments were run as separate `--run-id` invocations
(e.g. one per terminal, for parallelism) instead of a single full matrix run.

Each separate invocation overwrites the shared top-level output_path/report_path
with only its own single experiment, so the combined view never gets written.
This script reads each experiment's own on-disk results (benchmark_config.json +
comparison_summary.json) and reconstructs the same combined report the full
matrix run would have produced -- no re-running, no API calls, read-only over
already-completed results.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.config import settings as cfg
from src.evaluation.experiment_io import write_json
from src.evaluation.reporting import build_comparison_report


def _resolve(path: str | Path, base: Path) -> Path:
    value = Path(path)
    if not value.is_absolute():
        value = base / value
    return value.resolve()


def _load_matrix(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload.get("experiments"), list):
        raise ValueError("Matrix must contain an experiments list.")
    return payload


def _experiment_result(row: dict[str, Any], base: Path) -> dict[str, Any] | None:
    run_id = row.get("id")
    output_dir = _resolve(row["output_dir"], base)
    config_path = output_dir / "benchmark_config.json"
    summary_path = output_dir / "comparison_summary.json"

    if not config_path.exists() or not summary_path.exists():
        print(f"  SKIP {run_id}: missing benchmark_config.json or comparison_summary.json in {output_dir}")
        return None

    config = json.loads(config_path.read_text(encoding="utf-8"))
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    systems = summary.get("systems", {})
    if not systems:
        print(f"  SKIP {run_id}: comparison_summary.json has no systems")
        return None

    models_cfg = config.get("models", {})
    dataset_cfg = config.get("dataset", {})
    dataset_name = f"{dataset_cfg.get('type', 'unknown')}_{dataset_cfg.get('split', '')}".rstrip("_")

    metrics_by_system: dict[str, Any] = {}
    for system_name, metrics in systems.items():
        row_metrics = dict(metrics)
        row_metrics.setdefault("system_name", system_name)
        row_metrics.setdefault("dataset_name", dataset_name)
        row_metrics.setdefault("generation_model", models_cfg.get("generation_model"))
        row_metrics.setdefault("embedding_model", models_cfg.get("embedding_model"))
        row_metrics.setdefault("model_backend", models_cfg.get("backend"))
        metrics_by_system[system_name] = {
            "aggregate_metrics": {"overall": [row_metrics]},
            "config": {
                "dataset_name": dataset_name,
                "generation_model": models_cfg.get("generation_model"),
                "embedding_model": models_cfg.get("embedding_model"),
                "model_backend": models_cfg.get("backend"),
            },
        }

    return {
        "id": run_id,
        "status": "completed",
        "summary": {
            "output_dir": str(output_dir),
            "metrics_by_system": metrics_by_system,
        },
    }


def _overall_row(result: dict[str, Any]) -> dict[str, Any]:
    aggregate = result.get("aggregate_metrics", {})
    rows = aggregate.get("overall") or []
    return dict(rows[0]) if rows else {}


def _comparison_rows(results: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for result in results:
        run_id = result.get("id")
        summary = result.get("summary", {})
        output_dir = summary.get("output_dir")
        for system_name, metrics in summary.get("metrics_by_system", {}).items():
            row = _overall_row(metrics)
            if not row:
                continue
            metric_config = dict(metrics.get("config", {}))
            row["matrix_experiment_id"] = run_id
            row["run_output_dir"] = output_dir
            row.setdefault("system_name", system_name)
            row.setdefault("dataset_name", metric_config.get("dataset_name"))
            row.setdefault("generation_model", metric_config.get("generation_model"))
            row.setdefault("embedding_model", metric_config.get("embedding_model"))
            row.setdefault("model_backend", metric_config.get("model_backend"))
            if run_id:
                row["experiment_id"] = f"{run_id}:{row.get('system_name', system_name)}"
            rows.append(row)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Rebuild combined matrix results from already-completed, separately-run experiments.")
    parser.add_argument("--matrix", required=True, help="Path to the benchmark matrix JSON file.")
    args = parser.parse_args()

    matrix_path = _resolve(args.matrix, cfg.PROJECT_ROOT)
    matrix = _load_matrix(matrix_path)
    experiments = matrix["experiments"]
    base = cfg.PROJECT_ROOT

    output_path = _resolve(matrix.get("output_path", "results/experiments/matrix_summary.json"), base)
    report_path = _resolve(matrix.get("report_path", output_path.with_suffix(".md")), base)

    results: list[dict[str, Any]] = []
    for row in experiments:
        if not row.get("enabled", True):
            continue
        result = _experiment_result(row, base)
        if result is not None:
            results.append(result)
            print(f"  OK {row.get('id')}")

    comparison_rows = _comparison_rows(results)
    write_json(
        output_path,
        {
            "matrix": str(matrix_path),
            "results": results,
            "comparison_rows": comparison_rows,
            "report_path": str(report_path),
        },
    )
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(build_comparison_report(comparison_rows), encoding="utf-8")

    print(f"\nWrote {output_path}")
    print(f"Wrote {report_path}")
    print(json.dumps({"aggregated_experiments": len(results), "comparison_rows": len(comparison_rows)}, indent=2))


if __name__ == "__main__":
    main()
