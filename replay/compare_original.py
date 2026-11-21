"""Compare replayed answers with the original logged answers for the same cell and question.
Usage: python compare_original.py <run_dir> [condition]"""
import json
import re
import sys
from collections import Counter
from pathlib import Path

CITATION_RE = re.compile(r"[\[［【][^\]］】]{0,120}?(?:Data|Sources?|Entities|Relationships)[^\]］】]{0,120}?[\]］】]", re.I)
run = Path(sys.argv[1])
cond = sys.argv[2] if len(sys.argv) > 2 else "control"
recs = [json.loads(l) for l in open(run / "replay_calls.jsonl", encoding="utf-8")]
tab = Counter()
for r in sorted(recs, key=lambda r: (r["matched"], r["index_model"], r["gen_model"])):
    if r["condition"] != cond or r.get("error"):
        continue
    o = r["original_answer"] or ""
    n = r.get("predicted_answer") or ""
    oc, nc = bool(CITATION_RE.search(o)), bool(CITATION_RE.search(n))
    tab[("matched" if r["matched"] else "mismatched", "orig_cite" if oc else "orig_none", "new_cite" if nc else "new_none")] += 1
    print(f"{'M ' if r['matched'] else 'MM'} idx={r['index_model']:<15} gen={r['gen_model']:<15} q={r['question_id']}")
    print(f"     original: {o.replace(chr(10), ' ')[:150]}")
    print(f"     replay  : {n.replace(chr(10), ' ')[:150]}")
print()
for k, v in sorted(tab.items()):
    print(k, v)
