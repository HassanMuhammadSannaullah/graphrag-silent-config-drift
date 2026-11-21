"""Second-pass and per-contrast analysis of the controlled replay (no API calls).

Usage: python analyze_replay_passes.py <thesis_root> <out_json> <run_dir> [<run_dir> ...]

Each run_dir holds a replay_calls.jsonl with one pass (repeat r1 in full_run_1, r2 in full_run_2).
Scoring is identical to analyze_replay.py (the article's evaluation code, same citation, clean-EM,
abstention and taxonomy rules). Bootstrap: question IDs resampled with replacement, B = 5,000,
numpy default_rng(12345), each resample applied jointly to every cell, prompt and pass; percentile 95% CI.

Outputs, per pass and for the mean of the passes:
  - matched vs mismatched (mismatched - matched) under each prompt, with CI
  - default - custom prompt, pooled, with CI
  - per-index contrasts: matched cell minus the mean of the three foreign generators on that index
  - per-generator contrasts: matched cell minus the mean of the three foreign indexes for that generator
  - question-level agreement between passes, per prompt and metric
"""
import json
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT, OUT = Path(sys.argv[1]), Path(sys.argv[2])
RUNS = [Path(p) for p in sys.argv[3:]]
sys.path.insert(0, str(ROOT / "thesis-rag-graphrag"))
sys.path.insert(0, str(ROOT / "replay"))
from src.evaluation.answer_metrics import compute_answer_metrics  # noqa: E402
import replay_contexts as rc  # noqa: E402

CITATION_RE = re.compile(r"[\[［【][^\]］】]{0,120}?(?:Data|Sources?|Entities|Relationships)[^\]］】]{0,120}?[\]］】]", re.I)
ANSWER_PREFIX_RE = re.compile(r"^\s*(\[answer\]|answer\s*:)\s*", re.I)
ABSTENTION_RE = re.compile(
    r"\b(i\s*(?:do\s*not|don.?t)\s*know|unknown|insufficient\s*(?:evidence|information|data)"
    r"|not\s*enough\s*information|no\s*(?:information|data|evidence)\s*(?:available|found)?"
    r"|cannot\s*(?:determine|find|answer)|unable\s*to\s*(?:determine|find|answer)"
    r"|no\s*museum\s*matches|does\s*not\s*(?:contain|provide))\b", re.I)
ORDER = ["gpt-oss-20b", "gpt-oss-120b", "nemotron-nano", "nemotron-super"]
METRICS = ["raw_em", "clean_em", "contains_gold", "citation", "abstained"]
PROMPTS = ("custom", "default")


def strip(text):
    c = CITATION_RE.sub("", text or "").replace("**", "").replace("*", "")
    c = ANSWER_PREFIX_RE.sub("", c.strip())
    return re.sub(r"\s+", " ", c).strip()


GOLD = {}
for l in open(rc.MAIN / "gpt_oss_20b" / "questions.jsonl", encoding="utf-8"):
    if l.strip():
        q = json.loads(l)
        GOLD[str(q["question_id"])] = q.get("gold_answers") or []
QIDS = sorted(GOLD)
CELL_LIST = [(i, g) for i in ORDER for g in ORDER]
MATCHED = np.array([i == g for i, g in CELL_LIST])


def score(pred, qid):
    raw = compute_answer_metrics(pred, GOLD[qid])
    cl = compute_answer_metrics(strip(pred), GOLD[qid])
    return {"raw_em": raw["normalized_exact_match"], "clean_em": cl["normalized_exact_match"],
            "contains_gold": raw["answer_contains_gold"], "citation": int(bool(CITATION_RE.search(pred))),
            "abstained": int(bool(ABSTENTION_RE.search(pred)))}


# A[pass][prompt][metric] -> (16, 200)
A, META = [], []
for run in RUNS:
    calls = [json.loads(l) for l in open(run / "replay_calls.jsonl", encoding="utf-8")]
    ok = [c for c in calls if not c.get("error")]
    assert len(ok) == 6400, (run, len(ok))
    arrs = {p: {m: np.zeros((16, 200)) for m in METRICS} for p in PROMPTS}
    for c in ok:
        s = score(c.get("predicted_answer") or "", c["question_id"])
        ci, qi = CELL_LIST.index((c["index_model"], c["gen_model"])), QIDS.index(c["question_id"])
        for m in METRICS:
            arrs[c["prompt"]][m][ci, qi] = s[m]
    A.append(arrs)
    META.append({"run": run.name, "calls": len(calls), "errors": len(calls) - len(ok),
                 "repeats": sorted({c["repeat"] for c in calls}),
                 "charged_usd": round(sum(c.get("cost_usd") or 0 for c in calls), 4),
                 "empty_answers": sum(1 for c in ok if not (c.get("predicted_answer") or "").strip()),
                 "providers": dict(Counter(f"{c['gen_model']}:{c.get('provider')}" for c in ok)),
                 "finish_reasons": dict(Counter(c.get("finish_reason") for c in ok)),
                 "first_timestamp": min(c["timestamp"] for c in ok), "last_timestamp": max(c["timestamp"] for c in ok)})
if len(A) > 1:
    A.append({p: {m: np.mean([a[p][m] for a in A], axis=0) for m in METRICS} for p in PROMPTS})
    names = [f"pass{i + 1}" for i in range(len(RUNS))] + ["mean_of_passes"]
else:
    names = ["pass1"]

rng = np.random.default_rng(12345)
IDX = rng.integers(0, 200, size=(5000, 200))


def boot(fn):
    obs = fn(np.arange(200))
    vals = np.array([fn(ix) for ix in IDX])
    return {"obs": round(100 * obs, 2), "ci": [round(100 * np.percentile(vals, 2.5), 2),
                                              round(100 * np.percentile(vals, 97.5), 2)],
            "excludes_zero": bool(np.percentile(vals, 2.5) > 0 or np.percentile(vals, 97.5) < 0)}


def cell(i, g):
    return CELL_LIST.index((i, g))


R = {"runs": META, "bootstrap": "B=5000, numpy default_rng(12345), questions resampled jointly", "by_pass": {}}
for name, arrs in zip(names, A):
    res = {"group_means": {}, "mismatch_minus_match": {}, "default_minus_custom": {},
           "per_index_own_minus_foreign": {}, "per_generator_own_minus_foreign": {}}
    for p in PROMPTS:
        for m in METRICS:
            a = arrs[p][m]
            res["group_means"][f"{p}|{m}"] = {"matched": round(100 * a[MATCHED].mean(), 2),
                                              "mismatched": round(100 * a[~MATCHED].mean(), 2)}
            res["mismatch_minus_match"][f"{p}|{m}"] = boot(
                lambda ix, a=a: a[~MATCHED][:, ix].mean() - a[MATCHED][:, ix].mean())
    for m in METRICS:
        res["default_minus_custom"][m] = boot(
            lambda ix, d=arrs["default"][m], c=arrs["custom"][m]: d[:, ix].mean() - c[:, ix].mean())
    for p in PROMPTS:
        for m in ("raw_em", "clean_em", "contains_gold"):
            a = arrs[p][m]
            for x in ORDER:
                own = cell(x, x)
                fi = [cell(x, g) for g in ORDER if g != x]   # same index, foreign generators
                fg = [cell(i, x) for i in ORDER if i != x]   # same generator, foreign indexes
                res["per_index_own_minus_foreign"][f"{p}|{m}|{x}"] = {
                    "own": round(100 * a[own].mean(), 1), "foreign_mean": round(100 * a[fi].mean(), 1),
                    **boot(lambda ix, a=a, own=own, fi=fi: a[own, ix].mean() - a[fi][:, ix].mean())}
                res["per_generator_own_minus_foreign"][f"{p}|{m}|{x}"] = {
                    "own": round(100 * a[own].mean(), 1), "foreign_mean": round(100 * a[fg].mean(), 1),
                    **boot(lambda ix, a=a, own=own, fg=fg: a[own, ix].mean() - a[fg][:, ix].mean())}
    # pairing interaction: double-centred 4x4 matrix (cell - row mean - column mean + grand mean);
    # the diagonal residual is the matched-pairing effect net of index quality and generator quality
    def diag_inter(a, ix, which=None):
        m = a[:, ix].mean(axis=1).reshape(4, 4)
        r = m - m.mean(axis=1, keepdims=True) - m.mean(axis=0, keepdims=True) + m.mean()
        d = np.diag(r)
        return d.mean() if which is None else d[which]
    res["pairing_interaction"] = {}
    for p in PROMPTS:
        for m in ("raw_em", "clean_em", "contains_gold"):
            a = arrs[p][m]
            res["pairing_interaction"][f"{p}|{m}|pooled_diagonal"] = boot(lambda ix, a=a: diag_inter(a, ix))
            for k, x in enumerate(ORDER):
                res["pairing_interaction"][f"{p}|{m}|{x}"] = boot(lambda ix, a=a, k=k: diag_inter(a, ix, k))
    R["by_pass"][name] = res

if len(RUNS) > 1:
    ag = {}
    for p in PROMPTS:
        for m in METRICS:
            x, y = A[0][p][m], A[1][p][m]
            ag[f"{p}|{m}"] = {"agree_pct": round(100 * float((x == y).mean()), 1),
                              "pass1_mean": round(100 * x.mean(), 2), "pass2_mean": round(100 * y.mean(), 2)}
    R["pass_agreement"] = ag

OUT.write_text(json.dumps(R, indent=1), encoding="utf-8")
for name in names:
    r = R["by_pass"][name]
    print(name, "custom EM mismatch-match", r["mismatch_minus_match"]["custom|raw_em"],
          "| default-custom citation", r["default_minus_custom"]["citation"])
    for x in ORDER:
        v = r["per_index_own_minus_foreign"][f"custom|raw_em|{x}"]
        w = r["per_generator_own_minus_foreign"][f"custom|raw_em|{x}"]
        u = r["pairing_interaction"][f"custom|raw_em|{x}"]
        print(f"   index {x}: own {v['own']} foreign {v['foreign_mean']} d {v['obs']} {v['ci']}"
              f" | generator {x}: d {w['obs']} {w['ci']} | interaction {u['obs']} {u['ci']}")
    print("   pooled diagonal interaction", r["pairing_interaction"]["custom|raw_em|pooled_diagonal"])
if "pass_agreement" in R:
    print(json.dumps(R["pass_agreement"], indent=1))
