"""Diagnose contexts flagged by check_transform_offline.py (no API calls)."""
import random
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import replay_contexts as rc  # noqa: E402

cells = rc.load_cells()[:800]
why = Counter()
examples = []
for c in cells:
    ctx = c["context"]
    ren, info = rc.transform(ctx, "renamed", random.Random(1))
    rem, _ = rc.transform(ctx, "removed", random.Random(1))
    old_ids = set(info["id_map"])
    if len(ren.split("\n")) != len(ctx.split("\n")):
        why["renamed line count"] += 1
    if any(rc.ROW_RE.match(l) and rc.ROW_RE.match(l).group(1) in old_ids for l in ren.split("\n")):
        why["renamed keeps an old id at row start"] += 1
    left = [l for l in rem.split("\n") if rc.ROW_RE.match(l)]
    if left:
        why["removed: line still starts with digits|"] += 1
        if len(examples) < 6:
            examples.append(left[0][:100])
    # check whether the original had a row whose value after the id also starts with digits|
    double = [l for l in ctx.split("\n") if __import__("re").match(r"^\d+\|\d+\|", l)]
    if double:
        why["original has rows like 'id|<number>|'"] += 1
print(dict(why))
for e in examples:
    print("  ", e)
