"""Analysis of the controlled replay (all numbers used in the revised Sections 3.5, 3.6, 3.8, 4.1 and Appendix A).

No API calls. Scoring uses the article's own code (thesis-rag-graphrag/src/evaluation) with the same
normalisation, citation regex, clean-EM stripping, abstention regex and taxonomy rules as the paper.
Bootstrap: question IDs resampled with replacement, each resample applied jointly to every cell,
B = 5,000, seed 12345, percentile 95% intervals (as in the paper).

Usage: python analyze_replay.py <thesis_root> <out_json>
"""
import json
import re
import statistics as st
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT, OUT = Path(sys.argv[1]), Path(sys.argv[2])
sys.path.insert(0, str(ROOT / "thesis-rag-graphrag"))
sys.path.insert(0, str(ROOT / "replay"))
from src.evaluation.answer_metrics import compute_answer_metrics  # noqa: E402
from src.evaluation.hallucination_metrics import compute_hallucination_metrics  # noqa: E402
from src.evaluation.schemas import RetrievedContext  # noqa: E402
import replay_contexts as rc  # noqa: E402

RUN = ROOT / "results" / "experiments" / "hybridqa_openrouter_200q_replay" / "full_run_1"
CITATION_RE = re.compile(r"[\[［【][^\]］】]{0,120}?(?:Data|Sources?|Entities|Relationships)[^\]］】]{0,120}?[\]］】]", re.I)
ANSWER_PREFIX_RE = re.compile(r"^\s*(\[answer\]|answer\s*:)\s*", re.I)
ABSTENTION_RE = re.compile(
    r"\b(i\s*(?:do\s*not|don.?t)\s*know|unknown|insufficient\s*(?:evidence|information|data)"
    r"|not\s*enough\s*information|no\s*(?:information|data|evidence)\s*(?:available|found)?"
    r"|cannot\s*(?:determine|find|answer)|unable\s*to\s*(?:determine|find|answer)"
    r"|no\s*museum\s*matches|does\s*not\s*(?:contain|provide))\b", re.I)
ORDER = ["gpt-oss-20b", "gpt-oss-120b", "nemotron-nano", "nemotron-super"]
METRICS = ["raw_em", "clean_em", "f1", "contains_gold", "citation", "abstained"]


def strip(text):
    c = CITATION_RE.sub("", text or "").replace("**", "").replace("*", "")
    c = ANSWER_PREFIX_RE.sub("", c.strip())
    return re.sub(r"\s+", " ", c).strip()


GOLD = {}
for l in open(rc.MAIN / "gpt_oss_20b" / "questions.jsonl", encoding="utf-8"):
    if l.strip():
        q = json.loads(l)
        GOLD[str(q["question_id"])] = q.get("gold_answers") or []
CELLS = rc.load_cells()
CTX = {(c["index_model"], c["gen_model"], c["question_id"]): c["context"] for c in CELLS}
ORIG = {(c["index_model"], c["gen_model"], c["question_id"]): c["original_answer"] or "" for c in CELLS}


def score(pred, qid, ctx):
    gold = GOLD[qid]
    raw = compute_answer_metrics(pred, gold)
    cl = compute_answer_metrics(strip(pred), gold)
    h = compute_hallucination_metrics(predicted_answer=pred, gold_answers=gold,
                                      retrieved_contexts=[RetrievedContext(id="c", text=ctx, score=1.0, rank=1, source_type="graphrag")],
                                      answer_metrics=raw, judge_metrics={})
    r = {"raw_em": raw["normalized_exact_match"], "clean_em": cl["normalized_exact_match"], "f1": raw["token_f1"],
         "contains_gold": raw["answer_contains_gold"], "citation": int(bool(CITATION_RE.search(pred))),
         "abstained": int(bool(ABSTENTION_RE.search(pred))), "gold_in_context": int(bool(h["gold_in_context"])),
         "empty": int(not pred.strip()), "words": len(pred.split())}
    if r["abstained"]:
        t = "abstained"
    elif r["raw_em"]:
        t = "exact_match"
    elif r["clean_em"]:
        t = "citation_artefact"
    elif r["contains_gold"]:
        t = "correct_verbose"
    elif not r["gold_in_context"]:
        t = "retrieval_miss"
    else:
        t = "generation_error"
    r["taxonomy"] = t
    return r


# ---- load and score replay ----
rows = {}  # (prompt, idx, gen, qid) -> scored
answers = {}
calls = [json.loads(l) for l in open(RUN / "replay_calls.jsonl", encoding="utf-8")]
assert all(not c.get("error") for c in calls) and len(calls) == 6400
for c in calls:
    k = (c["index_model"], c["gen_model"], c["question_id"])
    rows[(c["prompt"],) + k] = score(c.get("predicted_answer") or "", c["question_id"], CTX[k])
    answers[(c["prompt"],) + k] = c.get("predicted_answer") or ""
orig_rows = {k: score(a, k[2], CTX[k]) for k, a in ORIG.items()}
QIDS = sorted(GOLD)
assert len(QIDS) == 200
R = {"calls": len(calls), "charged_usd": round(sum(c.get("cost_usd") or 0 for c in calls), 4),
     "providers": dict(Counter(f"{c['gen_model']}:{c.get('provider')}" for c in calls)),
     "finish_reasons": dict(Counter(c.get("finish_reason") for c in calls)),
     "date": sorted(c["timestamp"] for c in calls)[0][:10]}

# ---- arrays for bootstrap: A[prompt][metric] shape (16 cells, 200 questions) ----
CELL_LIST = [(i, g) for i in ORDER for g in ORDER]
MATCHED = np.array([i == g for i, g in CELL_LIST])


def arr(prompt, metric, source=None):
    a = np.zeros((16, 200))
    for ci, (i, g) in enumerate(CELL_LIST):
        for qi, q in enumerate(QIDS):
            a[ci, qi] = (orig_rows[(i, g, q)] if source == "orig" else rows[(prompt, i, g, q)])[metric]
    return a


A = {p: {m: arr(p, m) for m in METRICS + ["gold_in_context"]} for p in ("custom", "default")}
AO = {m: arr(None, m, "orig") for m in METRICS}

rng = np.random.default_rng(12345)
IDX = rng.integers(0, 200, size=(5000, 200))


def boot(fn):
    """fn maps a question-index vector to a scalar; returns observed, CI, fraction > 0."""
    obs = fn(np.arange(200))
    vals = np.array([fn(ix) for ix in IDX])
    return {"obs": round(100 * obs, 2), "ci": [round(100 * np.percentile(vals, 2.5), 2), round(100 * np.percentile(vals, 97.5), 2)],
            "frac_pos": round(float((vals > 0).mean()), 3)}


def gmean(a, mask, ix):
    return a[mask][:, ix].mean()


R["group_means"] = {}
for p in ("custom", "default"):
    for gname, mask in (("matched", MATCHED), ("mismatched", ~MATCHED), ("all", np.ones(16, bool))):
        R["group_means"][f"{p}|{gname}"] = {m: round(100 * A[p][m][mask].mean(), 2) for m in METRICS}
for gname, mask in (("matched", MATCHED), ("mismatched", ~MATCHED)):
    R["group_means"][f"original|{gname}"] = {m: round(100 * AO[m][mask].mean(), 2) for m in METRICS}

# mismatched - matched, within each prompt
R["boot_mismatch_minus_match"] = {p: {m: boot(lambda ix, a=A[p][m]: gmean(a, ~MATCHED, ix) - gmean(a, MATCHED, ix))
                                      for m in METRICS} for p in ("custom", "default")}
# default - custom, pooled over all 16 cells, and within matched / mismatched
R["boot_default_minus_custom"] = {}
for gname, mask in (("all", np.ones(16, bool)), ("matched", MATCHED), ("mismatched", ~MATCHED)):
    R["boot_default_minus_custom"][gname] = {m: boot(lambda ix, d=A["default"][m], c=A["custom"][m], mk=mask: gmean(d, mk, ix) - gmean(c, mk, ix))
                                             for m in METRICS}

# ---- 4x4 matrices ----
R["matrices"] = {}
for p in ("custom", "default"):
    for m in METRICS + ["gold_in_context"]:
        R["matrices"][f"{p}|{m}"] = {i: {g: round(100 * A[p][m][CELL_LIST.index((i, g))].mean(), 1) for g in ORDER} for i in ORDER}
R["latency_replay_mean_s"] = {f"{c}": None for c in []}
lat = defaultdict(list)
for c in calls:
    lat[(c["prompt"], c["gen_model"])].append(c["latency_s"])
R["latency_replay_by_generator"] = {f"{p}|{g}": round(st.mean(v), 2) for (p, g), v in sorted(lat.items())}

# ---- within-index / within-generator contrasts (custom prompt) ----
wc = {}
for p in ("custom", "default"):
    for m in ("raw_em", "clean_em", "contains_gold", "citation"):
        mat = R["matrices"][f"{p}|{m}"]
        for x in ORDER:
            own = mat[x][x]
            idx_foreign = round(st.mean(mat[x][g] for g in ORDER if g != x), 1)
            gen_foreign = round(st.mean(mat[i][x] for i in ORDER if i != x), 1)
            wc[f"{p}|{m}|{x}"] = {"own": own, "index_fixed_foreign_gen": idx_foreign, "gen_fixed_foreign_index": gen_foreign}
R["within_contrasts"] = wc

# ---- index vs generator spread (custom): range of row means vs column means ----
for p in ("custom", "default"):
    for m in ("clean_em", "contains_gold", "citation"):
        mat = R["matrices"][f"{p}|{m}"]
        rows_m = {i: round(st.mean(mat[i].values()), 1) for i in ORDER}
        cols_m = {g: round(st.mean(mat[i][g] for i in ORDER), 1) for g in ORDER}
        R[f"spread|{p}|{m}"] = {"row_means_by_index": rows_m, "col_means_by_generator": cols_m,
                                "index_range": round(max(rows_m.values()) - min(rows_m.values()), 1),
                                "generator_range": round(max(cols_m.values()) - min(cols_m.values()), 1)}

# ---- paired transitions ----
def trans(pairs):
    c = Counter(pairs)
    return {"both_1": c[(1, 1)], "first_only": c[(1, 0)], "second_only": c[(0, 1)], "both_0": c[(0, 0)], "n": len(pairs)}


for m in ("clean_em", "contains_gold"):
    # custom prompt: matched answer vs each mismatched answer for the same index and question
    R[f"transitions_custom_match_vs_mismatch|{m}"] = trans(
        [(rows[("custom", i, i, q)][m], rows[("custom", i, g, q)][m]) for i in ORDER for g in ORDER if g != i for q in QIDS])
    # same cell and question: custom vs default prompt
    R[f"transitions_custom_vs_default|{m}"] = trans(
        [(rows[("custom", i, g, q)][m], rows[("default", i, g, q)][m]) for i in ORDER for g in ORDER for q in QIDS])

# ---- taxonomy ----
tax = defaultdict(Counter)
for (p, i, g, q), r in rows.items():
    tax[f"{p}|{'matched' if i == g else 'mismatched'}"][r["taxonomy"]] += 1
    tax[f"{p}|all"][r["taxonomy"]] += 1
for (i, g, q), r in orig_rows.items():
    tax[f"original|{'matched' if i == g else 'mismatched'}"][r["taxonomy"]] += 1
R["taxonomy"] = {k: dict(v) for k, v in tax.items()}

# surface checks on correct-but-verbose answers
sc = {}
for p in ("custom", "default"):
    sel = [answers[k] for k, r in rows.items() if k[0] == p and r["taxonomy"] == "correct_verbose"]
    sc[p] = {"n": len(sel), "over_25_words": sum(len(a.split()) > 25 for a in sel),
             "alternative": sum(bool(re.search(r"\bor\b|/|;", strip(a))) for a in sel),
             "negation": sum(bool(re.search(r"\b(not|no|never|n't)\b", strip(a), re.I)) for a in sel),
             "markdown": sum("**" in a for a in sel)}
R["verbose_surface_checks"] = sc
R["answer_words_median"] = {p: st.median(r["words"] for k, r in rows.items() if k[0] == p) for p in ("custom", "default")}
R["markdown_rate"] = {p: round(100 * st.mean("**" in a for k, a in answers.items() if k[0] == p), 1) for p in ("custom", "default")}
R["empty_answers"] = {p: sum(r["empty"] for k, r in rows.items() if k[0] == p) for p in ("custom", "default")}

# ---- reproducibility against the original runs ----
def agree(keys, prompt, metric):
    pairs = [(orig_rows[k][metric], rows[(prompt,) + k][metric]) for k in keys]
    same = sum(a == b for a, b in pairs)
    return {"n": len(pairs), "agree": same, "agree_pct": round(100 * same / len(pairs), 1),
            "orig_mean": round(100 * st.mean(a for a, _ in pairs), 1), "replay_mean": round(100 * st.mean(b for _, b in pairs), 1)}


mk = [(i, i, q) for i in ORDER for q in QIDS]
mm = [(i, g, q) for i in ORDER for g in ORDER if g != i for q in QIDS]
R["reproduction"] = {
    "matched_custom_vs_original_matched": {m: agree(mk, "custom", m) for m in ("raw_em", "clean_em", "contains_gold", "citation", "abstained")},
    "mismatched_default_vs_original_mismatched": {m: agree(mm, "default", m) for m in ("raw_em", "clean_em", "contains_gold", "citation", "abstained")},
    "mismatched_custom_vs_original_mismatched": {m: agree(mm, "custom", m) for m in ("raw_em", "clean_em", "contains_gold", "citation", "abstained")},
}
# default-prompt signatures
sig = lambda a: ("+more" in a) or ("Claims" in a)  # noqa: E731
R["default_prompt_signatures"] = {
    "original_matched": sum(sig(ORIG[k]) for k in mk), "original_mismatched": sum(sig(ORIG[k]) for k in mm),
    "replay_custom": sum(sig(a) for k, a in answers.items() if k[0] == "custom"),
    "replay_default": sum(sig(a) for k, a in answers.items() if k[0] == "default")}

# ---- risk profiles per generator (custom prompt, pooled over the four indexes) ----
rp = {}
for g in ORDER:
    rs = [rows[("custom", i, g, q)] for i in ORDER for q in QIDS]
    n = len(rs)
    rp[g] = {"contains_gold": round(100 * sum(r["contains_gold"] for r in rs) / n, 1),
             "abstained": round(100 * sum(r["taxonomy"] == "abstained" for r in rs) / n, 1),
             "generation_error": round(100 * sum(r["taxonomy"] == "generation_error" for r in rs) / n, 1),
             "clean_em": round(100 * sum(r["clean_em"] for r in rs) / n, 1)}
R["risk_profiles_custom"] = rp

OUT.write_text(json.dumps(R, indent=1), encoding="utf-8")
print(json.dumps({k: R[k] for k in ("calls", "charged_usd", "group_means", "boot_mismatch_minus_match", "boot_default_minus_custom")}, indent=1))
