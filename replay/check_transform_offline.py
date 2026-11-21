"""Offline checks of replay_contexts.py (no API calls)."""
import random
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import replay_contexts as rc  # noqa: E402

cells = rc.load_cells()
print("cells", len(cells), "matched", sum(c["index_model"] == c["gen_model"] for c in cells))
prompt = rc.PROMPT_FILE.read_text(encoding="utf-8")
print("prompt placeholders", re.findall(r"\{(\w+)\}", prompt))

bad = 0
for c in cells[:800]:
    ctx = c["context"]
    n_rows = sum(1 for l in ctx.split("\n") if rc.ROW_RE.match(l))
    ren, info = rc.transform(ctx, "renamed", random.Random(1))
    rem, _ = rc.transform(ctx, "removed", random.Random(1))
    ctl, _ = rc.transform(ctx, "control", random.Random(1))
    old_ids = set(info["id_map"])
    # every original row id replaced; non-row text unchanged in line count
    rows_left_old = sum(1 for l in ren.split("\n") if rc.ROW_RE.match(l) and rc.ROW_RE.match(l).group(1) in old_ids)
    rows_removed_left = sum(1 for l in rem.split("\n") if rc.ROW_RE.match(l))
    if ctl != ctx or rows_left_old or rows_removed_left or len(ren.split("\n")) != len(ctx.split("\n")):
        bad += 1
print("contexts checked 800, problems", bad)
c = cells[0]
ren, info = rc.transform(c["context"], "renamed", random.Random(1))
rem, _ = rc.transform(c["context"], "removed", random.Random(1))
for name, t in (("original", c["context"]), ("renamed", ren), ("removed", rem)):
    lines = t.split("\n")
    print(f"--- {name}")
    for l in lines[2:9]:
        print("   ", l[:110])
sys_msg = prompt.format(response_type=rc.RESPONSE_TYPE, context_data=c["context"])
print("system message chars", len(sys_msg))
