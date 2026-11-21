"""Offline: citation rate and default-prompt signatures in every logged GraphRAG run (no API calls)."""
import json
import re
from collections import Counter
from pathlib import Path

CITATION_RE = re.compile(r"[\[［【][^\]］】]{0,120}?(?:Data|Sources?|Entities|Relationships)[^\]］】]{0,120}?[\]］】]", re.I)
EXP = Path(__file__).resolve().parents[1] / "results" / "experiments"
for f in sorted(EXP.glob("*/*/standard_graphrag/predictions.jsonl")):
    rs = [json.loads(l) for l in open(f, encoding="utf-8")]
    ws = (rs[0].get("raw_system_metadata") or {}).get("workspace_dir", "")
    gen = rs[0].get("generation_model")
    cite = sum(bool(CITATION_RE.search(r.get("predicted_answer") or "")) for r in rs)
    sig = sum(("+more" in (r.get("predicted_answer") or "")) or ("Claims" in (r.get("predicted_answer") or "")) for r in rs)
    md = sum("**" in (r.get("predicted_answer") or "") for r in rs)
    mtime = f.stat().st_mtime
    import datetime
    print(f"{f.parent.parent.parent.name[:38]:<40}{f.parent.parent.name[:42]:<44}n={len(rs):>4} cite={cite:>4} +more/Claims={sig:>3} md={md:>3} "
          f"gen={gen} ws={'/'.join(Path(ws.replace(chr(92), '/')).parts[-2:-1])} file={datetime.datetime.fromtimestamp(mtime):%Y-%m-%d}")
