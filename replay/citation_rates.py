"""Citation rates (paper's regex) for matched vs mismatched cells in replay runs, against the original answers.
Usage: python citation_rates.py <run_dir> [<run_dir> ...]"""
import json
import re
import sys
from collections import Counter
from pathlib import Path

CITATION_RE = re.compile(r"[\[［【][^\]］】]{0,120}?(?:Data|Sources?|Entities|Relationships)[^\]］】]{0,120}?[\]］】]", re.I)


def rate(c):
    return f"{c[1]}/{c[0]} ({100 * c[1] / c[0]:.0f}%)" if c[0] else "-"


for d in sys.argv[1:]:
    recs = [json.loads(l) for l in open(Path(d) / "replay_calls.jsonl", encoding="utf-8")]
    new, orig, md, cost, err = {}, {}, {}, 0.0, 0
    for r in recs:
        if r.get("error"):
            err += 1
            continue
        g = "matched" if r["matched"] else "mismatched"
        for tab, ans in ((new, r.get("predicted_answer") or ""), (orig, r["original_answer"] or "")):
            c = tab.setdefault(g, [0, 0])
            c[0] += 1
            c[1] += bool(CITATION_RE.search(ans))
        m = md.setdefault(g, [0, 0])
        m[0] += 1
        m[1] += "**" in (r.get("predicted_answer") or "")
        cost += r.get("cost_usd") or 0
    print(f"== {d}  (prompt={recs[0].get('prompt', 'custom')}, calls={len(recs)}, errors={err}, charged ${cost:.4f})")
    for g in ("matched", "mismatched"):
        print(f"   {g:<11} replay citation {rate(new.get(g, [0, 0])):<14} original citation {rate(orig.get(g, [0, 0])):<14} replay markdown {rate(md.get(g, [0, 0]))}")
