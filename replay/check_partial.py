"""Read-only check of a running replay: rates by prompt and group, compared with the original answers.
Usage: python check_partial.py <run_dir>"""
import json
import random
import re
import sys
from collections import defaultdict
from pathlib import Path

CITATION_RE = re.compile(r"[\[［【][^\]］】]{0,120}?(?:Data|Sources?|Entities|Relationships)[^\]］】]{0,120}?[\]］】]", re.I)
ABST = re.compile(r"\b(i\s*(?:do\s*not|don.?t)\s*know|unknown|insufficient|not\s*enough\s*information|cannot\s*(?:determine|find|answer))", re.I)
recs = []
for l in open(Path(sys.argv[1]) / "replay_calls.jsonl", encoding="utf-8"):
    try:
        recs.append(json.loads(l))
    except json.JSONDecodeError:
        pass  # a line being written right now
ok = [r for r in recs if not r.get("error")]
print(f"saved {len(recs)}, errors {len(recs) - len(ok)}, spent ${sum(r.get('cost_usd') or 0 for r in recs):.4f}")
g = defaultdict(lambda: defaultdict(int))
for r in ok:
    k = (r["prompt"], "matched" if r["matched"] else "mismatched")
    a, o = r.get("predicted_answer") or "", r["original_answer"] or ""
    g[k]["n"] += 1
    g[k]["cite"] += bool(CITATION_RE.search(a))
    g[k]["orig_cite"] += bool(CITATION_RE.search(o))
    g[k]["abst"] += bool(ABST.search(a))
    g[k]["md"] += "**" in a
    g[k]["empty"] += not a.strip()
    g[k]["words"] += len(a.split())
print(f"{'prompt':<8}{'group':<12}{'n':>5}{'cite%':>7}{'orig cite%':>11}{'abstain%':>9}{'markdown%':>10}{'empty':>6}{'avg words':>10}")
for k in sorted(g):
    d = g[k]
    n = d["n"]
    print(f"{k[0]:<8}{k[1]:<12}{n:>5}{100*d['cite']/n:>7.1f}{100*d['orig_cite']/n:>11.1f}{100*d['abst']/n:>9.1f}{100*d['md']/n:>10.1f}{d['empty']:>6}{d['words']/n:>10.1f}")
print("\nrandom sample of answers:")
for r in random.Random(3).sample(ok, min(10, len(ok))):
    print(f"  [{r['prompt']:<7} {'M ' if r['matched'] else 'MM'} gen={r['gen_model']:<14}] {(r.get('predicted_answer') or '').replace(chr(10), ' ')[:110]}")
