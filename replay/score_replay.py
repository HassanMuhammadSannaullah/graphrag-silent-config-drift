"""Score replay calls with the paper's own scoring code (src.evaluation of the article's repository).

Usage:
  python score_replay.py <repo_dir> original                 # score the ORIGINAL logged answers (validation)
  python score_replay.py <repo_dir> <run_dir> [<run_dir> ...] # score replay runs

Outputs per group (prompt, repeat, matched/mismatched) and per cell: raw EM, clean EM, contains-gold,
citation rate, abstention rate, empty answers, errors. For replay runs it also writes
<run_dir>/scored_calls.jsonl with one scored row per call.
"""
import json
import re
import statistics as st
import sys
from collections import defaultdict
from pathlib import Path

REPO = Path(sys.argv[1])
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(Path(__file__).parent))
from src.evaluation.answer_metrics import compute_answer_metrics  # noqa: E402
from src.evaluation.hallucination_metrics import compute_hallucination_metrics  # noqa: E402
from src.evaluation.schemas import RetrievedContext  # noqa: E402
import replay_contexts as rc  # noqa: E402

CITATION_RE = re.compile(r"[\[［【][^\]］】]{0,120}?(?:Data|Sources?|Entities|Relationships)[^\]］】]{0,120}?[\]］】]", re.I)
ANSWER_PREFIX_RE = re.compile(r"^\s*(\[answer\]|answer\s*:)\s*", re.I)
ABSTENTION_RE = re.compile(
    r"\b(i\s*(?:do\s*not|don.?t)\s*know|unknown|insufficient\s*(?:evidence|information|data)"
    r"|not\s*enough\s*information|no\s*(?:information|data|evidence)\s*(?:available|found)?"
    r"|cannot\s*(?:determine|find|answer)|unable\s*to\s*(?:determine|find|answer)"
    r"|no\s*museum\s*matches|does\s*not\s*(?:contain|provide))\b", re.I)


def strip(text):
    c = CITATION_RE.sub("", text or "").replace("**", "").replace("*", "")
    c = ANSWER_PREFIX_RE.sub("", c.strip())
    return re.sub(r"\s+", " ", c).strip()


# gold answers exactly as the paper's analysis loads them
GOLD = {}
for l in open(rc.MAIN / "gpt_oss_20b" / "questions.jsonl", encoding="utf-8"):
    if l.strip():
        q = json.loads(l)
        GOLD[str(q["question_id"])] = q.get("gold_answers") or []
CTX = {(c["index_model"], c["gen_model"], c["question_id"]): c["context"] for c in rc.load_cells()}


def score_answer(pred, qid, context):
    gold = GOLD[qid]
    raw = compute_answer_metrics(pred, gold)
    cl = compute_answer_metrics(strip(pred), gold)
    h = compute_hallucination_metrics(predicted_answer=pred, gold_answers=gold,
                                      retrieved_contexts=[RetrievedContext(id="ctx", text=context, score=1.0, rank=1, source_type="graphrag")],
                                      answer_metrics=raw, judge_metrics={})
    return {"raw_em": raw["normalized_exact_match"], "clean_em": cl["normalized_exact_match"],
            "contains_gold": raw["answer_contains_gold"], "citation": bool(CITATION_RE.search(pred)),
            "abstained": bool(ABSTENTION_RE.search(pred)), "empty": not pred.strip(),
            "gold_in_context": h["gold_in_context"]}


def summarise(rows, label):
    groups = defaultdict(list)
    for r in rows:
        groups[(r.get("prompt", "original"), r.get("repeat", 0), "matched" if r["matched"] else "mismatched")].append(r)
    print(f"\n== {label}")
    print(f"{'prompt':<9}{'rep':>4} {'group':<11}{'n':>6}{'raw EM':>8}{'clean EM':>9}{'cont.gold':>10}{'cite':>8}{'abstain':>8}{'empty':>6}")
    for k in sorted(groups):
        g = groups[k]
        m = lambda f: 100 * st.mean(float(x[f]) for x in g)  # noqa: E731
        print(f"{k[0]:<9}{k[1]:>4} {k[2]:<11}{len(g):>6}{m('raw_em'):>8.1f}{m('clean_em'):>9.1f}{m('contains_gold'):>10.1f}{m('citation'):>8.1f}{m('abstained'):>8.1f}{sum(x['empty'] for x in g):>6}")
    cells = defaultdict(list)
    for r in rows:
        cells[(r.get("prompt", "original"), r.get("repeat", 0), r["index_model"], r["gen_model"])].append(r)
    print("  per cell (citation %, clean EM %):")
    for k in sorted(cells):
        g = cells[k]
        print(f"    {k[0]:<8} r{k[1]} idx={k[2]:<15} gen={k[3]:<15} n={len(g):>4} cite={100*st.mean(x['citation'] for x in g):5.1f} cleanEM={100*st.mean(x['clean_em'] for x in g):5.1f}")


if sys.argv[2] == "original":
    rows = []
    for c in rc.load_cells():
        s = score_answer(c["original_answer"] or "", c["question_id"], c["context"])
        s.update(index_model=c["index_model"], gen_model=c["gen_model"], matched=c["index_model"] == c["gen_model"])
        rows.append(s)
    summarise(rows, "ORIGINAL logged answers (must match the paper)")
else:
    for d in sys.argv[2:]:
        rows = []
        recs = [json.loads(l) for l in open(Path(d) / "replay_calls.jsonl", encoding="utf-8")]
        with open(Path(d) / "scored_calls.jsonl", "w", encoding="utf-8") as fh:
            for r in recs:
                if r.get("error"):
                    continue
                s = score_answer(r.get("predicted_answer") or "", r["question_id"],
                                 CTX[(r["index_model"], r["gen_model"], r["question_id"])])
                s.update({k: r[k] for k in ("call_key", "condition", "repeat", "index_model", "gen_model", "matched", "question_id")})
                s["prompt"] = r.get("prompt", "custom")
                rows.append(s)
                fh.write(json.dumps(s) + "\n")
        summarise(rows, f"{d} ({len(rows)} scored, {sum(1 for r in recs if r.get('error'))} errors)")
