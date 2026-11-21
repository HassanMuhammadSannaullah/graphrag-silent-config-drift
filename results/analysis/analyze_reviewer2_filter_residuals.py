"""Categorise identifier text left after stripping citation markers. Usage: python residual_kinds.py <ablation_dir>"""
import json
import re
import sys
from collections import Counter
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")
CIT = re.compile(r"[\[［【][^\]］】]{0,120}?(?:Data|Sources?|Entities|Relationships)[^\]］】]{0,120}?[\]］】]", re.I)
RESID = re.compile(r"\b(sources?|entities|relationships?|reports?|record\s*ids?|ids?)\b\s*[\(:#]?\s*\d+|\[\s*\d+\s*\]|data_\w*\s*:", re.I)


def strip(t):
    c = CIT.sub("", t or "").replace("**", "").replace("*", "")
    c = re.sub(r"^\s*(\[answer\]|answer\s*:)\s*", "", c.strip(), flags=re.I)
    return re.sub(r"\s+", " ", c).strip()


kinds, ex = Counter(), []
for f in Path(sys.argv[1]).glob("*/standard_graphrag/predictions.jsonl"):
    for line in open(f, encoding="utf-8"):
        p = json.loads(line)["predicted_answer"] or ""
        if not CIT.search(p):
            continue
        c = strip(p)
        m = RESID.search(c)
        if not m:
            continue
        if re.search(r"[\[【]\s*Data", c, re.I):
            kinds["marker not matched by pattern (unclosed or over-long bracket)"] += 1
        elif re.search(r"\[\s*\d+\s*\]", c):
            kinds["bare bracketed number"] += 1
        else:
            kinds["identifier in prose"] += 1
        ex.append(c[max(0, m.start() - 50):m.end() + 30])
print(dict(kinds), sum(kinds.values()))
for e in ex[:6]:
    print(" -", e)
