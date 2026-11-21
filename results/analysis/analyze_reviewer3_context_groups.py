"""Tie-free breakdown of the GraphRAG index/question groups whose contexts differ across generators.

Usage: python analyze_reviewer3_context_groups.py <thesis_root> <out_json>
For each of the 33 differing groups, records the partition of the four generators by identical
context, and whether the matched generator's context is shared with at least one mismatched one.
"""
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT, OUT = Path(sys.argv[1]), Path(sys.argv[2])
EXP = ROOT / "results" / "experiments"
MAIN = EXP / "hybridqa_openrouter_200q_4models_gptoss_nemotron"
ABL = EXP / "hybridqa_openrouter_200q_ablation"
WS = {"gpt_oss_20b": "gpt-oss-20b", "gpt_oss_120b": "gpt-oss-120b",
      "nemotron_3_nano": "nemotron-nano", "nemotron_3_super": "nemotron-super"}
GEN = {"openai/gpt-oss-20b": "gpt-oss-20b", "openai/gpt-oss-120b": "gpt-oss-120b",
       "nvidia/nemotron-3-nano-30b-a3b": "nemotron-nano", "nvidia/nemotron-3-super-120b-a12b": "nemotron-super"}


def idx_of(rec):
    ws = rec["raw_system_metadata"]["workspace_dir"]
    for k, v in WS.items():
        if f"\\{k}\\" in ws or f"/{k}/" in ws:
            return v
    raise ValueError(ws)


files = list(MAIN.glob("*/standard_graphrag/predictions.jsonl")) + list(ABL.glob("*/standard_graphrag/predictions.jsonl"))
groups = defaultdict(dict)
for f in files:
    for line in open(f, encoding="utf-8"):
        r = json.loads(line)
        ctx = "\n".join(c["text"] for c in r["retrieved_contexts"])
        groups[(idx_of(r), r["question_id"])][GEN[r["generation_model"]]] = ctx

partitions = Counter()
matched_shared = matched_unique = 0
for (ix, q), d in groups.items():
    if len(set(d.values())) == 1:
        continue
    sizes = tuple(sorted(Counter(d.values()).values(), reverse=True))
    partitions[str(sizes)] += 1
    others = [d[g] for g in d if g != ix]
    if d[ix] in others:
        matched_shared += 1
    else:
        matched_unique += 1
out = {"groups_total": len(groups),
       "differing_groups": sum(partitions.values()),
       "partition_sizes": dict(partitions),
       "matched_context_shared_with_a_mismatched_generator": matched_shared,
       "matched_context_unique_in_group": matched_unique}
Path(OUT).write_text(json.dumps(out, indent=1), encoding="utf-8")
print(json.dumps(out, indent=1))
