"""Summarise a replay run: providers, tokens, charged cost, errors, citations; extrapolate full-run cost.
Usage: python summarize_run.py <run_dir> [--full-calls-per-condition 3200]"""
import json
import re
import statistics as st
import sys
from collections import Counter, defaultdict
from pathlib import Path

CITATION_RE = re.compile(r"[\[［【][^\]］】]{0,120}?(?:Data|Sources?|Entities|Relationships)[^\]］】]{0,120}?[\]］】]", re.I)
run = Path(sys.argv[1])
recs = [json.loads(l) for l in open(run / "replay_calls.jsonl", encoding="utf-8")]
print(f"calls {len(recs)}, errors {sum(1 for r in recs if r.get('error'))}")
for r in recs:
    if r.get("error"):
        print("  ERROR", r["gen_model"], r["error"][:200])

by_gen = defaultdict(list)
for r in recs:
    if not r.get("error"):
        by_gen[r["gen_model"]].append(r)
print()
print(f"{'generator':<15}{'provider(s)':<28}{'n':>3}{'prompt tok':>11}{'compl tok':>10}{'reason tok':>11}{'$/call':>11}{'finish':>18}")
per_call_cost = {}
for g, rs in sorted(by_gen.items()):
    prov = Counter(str(r.get("provider")) for r in rs)
    pt = st.mean(r["usage"].get("prompt_tokens") or 0 for r in rs)
    ct = st.mean(r["usage"].get("completion_tokens") or 0 for r in rs)
    rt = st.mean(((r["usage"].get("completion_tokens_details") or {}).get("reasoning_tokens") or 0) for r in rs)
    cost = st.mean(r.get("cost_usd") or 0 for r in rs)
    per_call_cost[g] = cost
    fin = Counter(str(r.get("finish_reason")) for r in rs)
    print(f"{g:<15}{','.join(f'{k}:{v}' for k, v in prov.items()):<28}{len(rs):>3}{pt:>11.0f}{ct:>10.0f}{rt:>11.0f}{cost:>11.6f}{str(dict(fin)):>18}")
    # effective $/M input and output
    ins = sum(r["usage"].get("prompt_tokens") or 0 for r in rs)
    outs = sum(r["usage"].get("completion_tokens") or 0 for r in rs)
    print(f"{'':<15}charged total ${sum(r.get('cost_usd') or 0 for r in rs):.5f} for {ins} input + {outs} output tokens")

print()
print("answers (first 100 chars) and citation markers:")
for r in sorted(recs, key=lambda r: (r["condition"], r["index_model"], r["gen_model"])):
    if r.get("error"):
        continue
    a = (r.get("predicted_answer") or "").replace("\n", " ")
    print(f"  {r['condition']:<8} idx={r['index_model']:<15} gen={r['gen_model']:<15} cite={'Y' if CITATION_RE.search(a) else '-'}  {a[:100]}")

calls = int(sys.argv[sys.argv.index("--full-calls-per-condition") + 1]) if "--full-calls-per-condition" in sys.argv else 3200
per_cond = sum(per_call_cost.get(g, 0) * calls / 4 for g in per_call_cost)
print()
print(f"Extrapolated cost of ONE full condition ({calls} calls, 800 per generator): ${per_cond:.2f}")
print("  note: based on few calls per generator; reasoning length varies by question")
