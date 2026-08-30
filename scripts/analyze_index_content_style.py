"""Compare the LLM-generated content style (entity/relationship descriptions,
community reports) across the four already-built GraphRAG indexes, to test
whether index-model "house style" (verbosity, citation-marker usage, markdown
usage) could plausibly explain why cross-model (index != generation) queries
show heavy citation-footer leakage while matched queries show none.

Reads only already-built graphrag_workspace/output/*.parquet files -- no
LLM calls, no re-indexing.
"""
from __future__ import annotations

import json
import os
import re
import sys
from pathlib import Path

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import pandas as pd

from src.config import settings as cfg

ROOT = cfg.PROJECT_ROOT
BASE = ROOT / "results" / "experiments" / "hybridqa_openrouter_200q_4models_gptoss_nemotron"
WORKSPACES = {
    "gpt-oss-20b": BASE / "gpt_oss_20b" / "graphrag_workspace" / "output",
    "gpt-oss-120b": BASE / "gpt_oss_120b" / "graphrag_workspace" / "output",
    "nemotron-nano": BASE / "nemotron_3_nano" / "graphrag_workspace" / "output",
    "nemotron-super": BASE / "nemotron_3_super" / "graphrag_workspace" / "output",
}

CITATION_RE = re.compile(
    r"[\[［【][^\]］】]{0,120}?(?:Data|Sources?|Entities|Relationships)[^\]］】]{0,120}?[\]］】]",
    re.IGNORECASE,
)
MARKDOWN_BOLD_RE = re.compile(r"\*\*[^*]+\*\*")
HEADING_RE = re.compile(r"(?m)^#{1,6}\s")


def word_count(s: str) -> int:
    return len(s.split()) if isinstance(s, str) else 0


def stats_for_series(series: pd.Series) -> dict:
    texts = series.dropna().astype(str)
    n = len(texts)
    if n == 0:
        return {"n": 0}
    lengths = texts.map(word_count)
    citation = texts.map(lambda t: bool(CITATION_RE.search(t)))
    bold = texts.map(lambda t: bool(MARKDOWN_BOLD_RE.search(t)))
    heading = texts.map(lambda t: bool(HEADING_RE.search(t)))
    return {
        "n": n,
        "avg_words": round(float(lengths.mean()), 2),
        "citation_marker_rate": round(float(citation.mean()), 4),
        "markdown_bold_rate": round(float(bold.mean()), 4),
        "heading_rate": round(float(heading.mean()), 4),
    }


def main() -> None:
    results: dict[str, dict] = {}
    for model, out_dir in WORKSPACES.items():
        print(f"Analyzing index content style: {model}")
        entities = pd.read_parquet(out_dir / "entities.parquet")
        relationships = pd.read_parquet(out_dir / "relationships.parquet")
        community_reports = pd.read_parquet(out_dir / "community_reports.parquet")

        results[model] = {
            "entities_description": stats_for_series(entities["description"]),
            "relationships_description": stats_for_series(relationships["description"]),
            "community_report_summary": stats_for_series(community_reports["summary"]),
            "community_report_full_content": stats_for_series(community_reports["full_content"]),
            "counts": {
                "n_entities": int(len(entities)),
                "n_relationships": int(len(relationships)),
                "n_community_reports": int(len(community_reports)),
            },
        }

    out_path = ROOT / "results" / "analysis" / "index_content_style.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nWrote {out_path}")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
