import json
import zipfile
import statistics
from pathlib import Path

zip_path = Path("data/raw/hybridqa/WikiTables-WithLinks.zip")
questions_path = Path("data/raw/hybridqa/dev.json")

questions = json.loads(questions_path.read_text())[:200]
print(f"Loaded {len(questions)} questions")

counts = []
skipped = 0

with zipfile.ZipFile(zip_path) as zf:
    for q in questions:
        tid = str(q["table_id"])
        try:
            data = zf.read(f"WikiTables-WithLinks-master/request_tok/{tid}.json")
            passages = json.loads(data)
            n = len([v for v in passages.values() if v and str(v).strip()])
            counts.append(n)
        except Exception:
            skipped += 1

print(f"Analyzed {len(counts)} tables, skipped {skipped}")
print(f"Mean:   {statistics.mean(counts):.1f}")
print(f"Median: {statistics.median(counts):.1f}")
print(f"Min:    {min(counts)},  Max: {max(counts)}")
print()
for cap in [10, 20, 30, 40, 50, 60, 75, 100]:
    pct = sum(1 for c in counts if c <= cap) / len(counts) * 100
    print(f"  <= {cap:3d} passages: {pct:5.1f}% of tables fully covered")
