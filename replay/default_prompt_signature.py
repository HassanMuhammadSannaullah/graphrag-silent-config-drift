"""Offline: how often do original answers carry signatures of GraphRAG's DEFAULT local-search prompt
(its citation example 'Claims (2, 7, 34, 46, 64, +more)', '+more', 'Claims', markdown) in matched vs
mismatched cells? No API calls."""
import json
import re
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import replay_contexts as rc  # noqa: E402

CITATION_RE = re.compile(r"[\[［【][^\]］】]{0,120}?(?:Data|Sources?|Entities|Relationships)[^\]］】]{0,120}?[\]］】]", re.I)
sig = {
    "citation": lambda a: bool(CITATION_RE.search(a)),
    "Claims": lambda a: "Claims" in a,
    "+more": lambda a: "+more" in a,
    "Reports (": lambda a: "Reports (" in a,
    "markdown **": lambda a: "**" in a,
    "over 25 words": lambda a: len(a.split()) > 25,
}
tab = {g: Counter() for g in ("matched", "mismatched")}
n = Counter()
per_cell = {}
for c in rc.load_cells():
    g = "matched" if c["index_model"] == c["gen_model"] else "mismatched"
    a = c["original_answer"] or ""
    n[g] += 1
    for k, f in sig.items():
        if f(a):
            tab[g][k] += 1
    key = (c["index_model"], c["gen_model"])
    per_cell.setdefault(key, Counter())
    per_cell[key]["n"] += 1
    per_cell[key]["claims_or_more"] += ("Claims" in a or "+more" in a)
    per_cell[key]["cite"] += bool(CITATION_RE.search(a))
for g in tab:
    print(g, n[g], {k: f"{v} ({100*v/n[g]:.1f}%)" for k, v in tab[g].items()})
print()
for k, v in sorted(per_cell.items()):
    print(f"idx={k[0]:<15} gen={k[1]:<15} cite={v['cite']:>3}  Claims/+more={v['claims_or_more']:>3}  source={'main' if k[0]==k[1] else 'ablation'}")
