"""Reviewer 2 evidence, computed offline from logged predictions (no model or API calls).

Usage: python analyze_r2.py <repo_dir> <thesis_root> <out_dir>
Scoring reuses the paper's own code (src.evaluation) and the taxonomy rules of
scripts/deep_analyze_results.py, so every number matches the paper's definitions.
"""
import csv
import json
import random
import re
import statistics as st
import sys
from collections import Counter, defaultdict
from pathlib import Path

REPO, ROOT, OUT = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
sys.path.insert(0, str(REPO))
OUT.mkdir(parents=True, exist_ok=True)

import pandas as pd  # noqa: E402
from src.evaluation.answer_metrics import compute_answer_metrics  # noqa: E402
from src.evaluation.hallucination_metrics import compute_hallucination_metrics  # noqa: E402
from src.evaluation.schemas import RetrievedContext  # noqa: E402

CITATION_RE = re.compile(r"[\[［【][^\]］】]{0,120}?(?:Data|Sources?|Entities|Relationships)[^\]］】]{0,120}?[\]］】]", re.I)
ANSWER_PREFIX_RE = re.compile(r"^\s*(\[answer\]|answer\s*:)\s*", re.I)
ABSTENTION_RE = re.compile(
    r"\b(i\s*(?:do\s*not|don.?t)\s*know|unknown|insufficient\s*(?:evidence|information|data)"
    r"|not\s*enough\s*information|no\s*(?:information|data|evidence)\s*(?:available|found)?"
    r"|cannot\s*(?:determine|find|answer)|unable\s*to\s*(?:determine|find|answer)"
    r"|no\s*museum\s*matches|does\s*not\s*(?:contain|provide))\b",
    re.I,
)


def strip(text):
    c = CITATION_RE.sub("", text or "").replace("**", "").replace("*", "")
    c = ANSWER_PREFIX_RE.sub("", c.strip())
    return re.sub(r"\s+", " ", c).strip()


EXP = ROOT / "results" / "experiments"
MAIN = EXP / "hybridqa_openrouter_200q_4models_gptoss_nemotron"
ABL = EXP / "hybridqa_openrouter_200q_ablation"
WS = {"gpt_oss_20b": "gpt-oss-20b", "gpt_oss_120b": "gpt-oss-120b", "nemotron_3_nano": "nemotron-nano", "nemotron_3_super": "nemotron-super"}
GEN = {"openai/gpt-oss-20b": "gpt-oss-20b", "openai/gpt-oss-120b": "gpt-oss-120b",
       "nvidia/nemotron-3-nano-30b-a3b": "nemotron-nano", "nvidia/nemotron-3-super-120b-a12b": "nemotron-super"}
ORDER = list(WS.values())


def idx_of(rec):
    ws = (rec.get("raw_system_metadata") or {}).get("workspace_dir", "")
    for k, v in WS.items():
        if f"\\{k}\\" in ws or f"/{k}/" in ws:
            return v
    raise ValueError(ws)


def ctx_text(rec):
    return "\n".join(c.get("text", "") for c in (rec.get("retrieved_contexts") or []))


def score(rec, gold):
    pred = rec.get("predicted_answer") or ""
    cleaned = strip(pred)
    raw = compute_answer_metrics(pred, gold)
    cl = compute_answer_metrics(cleaned, gold)
    ctxs = [RetrievedContext.from_dict(c) for c in (rec.get("retrieved_contexts") or [])]
    h = compute_hallucination_metrics(predicted_answer=pred, gold_answers=gold, retrieved_contexts=ctxs,
                                      answer_metrics=raw, judge_metrics={})
    row = dict(qid=rec["question_id"], pred=pred, cleaned=cleaned, gold=gold,
               citation=bool(CITATION_RE.search(pred)), abstained=bool(ABSTENTION_RE.search(pred)),
               raw_em=raw["normalized_exact_match"], clean_em=cl["normalized_exact_match"],
               contains_gold=raw["answer_contains_gold"], gold_in_context=h["gold_in_context"],
               latency=rec.get("latency_seconds"), error=rec.get("error"), ctx=ctx_text(rec))
    if row["abstained"]:
        t = "abstained"
    elif row["raw_em"]:
        t = "exact_match_correct"
    elif row["clean_em"]:
        t = "citation_format_artifact"
    elif row["contains_gold"]:
        t = "substantively_correct_verbose"
    elif not row["gold_in_context"]:
        t = "retrieval_miss"
    else:
        t = "generation_error"
    row["taxonomy"] = t
    return row


def load(folder):
    gold = {}
    for l in open(folder / "questions.jsonl", encoding="utf-8"):
        if l.strip():
            q = json.loads(l)
            gold[str(q["question_id"])] = q.get("gold_answers") or []
    return gold


# ---------------- load and score all cells ----------------
cells = {}
for f in sorted(MAIN.glob("*/standard_graphrag/predictions.jsonl")):
    gold = load(f.parent.parent)
    recs = [json.loads(l) for l in open(f, encoding="utf-8")]
    m = GEN[recs[0]["generation_model"]]
    cells[(m, m)] = [score(r, gold[r["question_id"]]) for r in recs]
for f in sorted(ABL.glob("*/standard_graphrag/predictions.jsonl")):
    gold = load(f.parent.parent)
    recs = [json.loads(l) for l in open(f, encoding="utf-8")]
    cells[(idx_of(recs[0]), GEN[recs[0]["generation_model"]])] = [score(r, gold[r["question_id"]]) for r in recs]
base = {}
for f in sorted(MAIN.glob("*/standard_hybrid_rag/predictions.jsonl")):
    gold = load(f.parent.parent)
    recs = [json.loads(l) for l in open(f, encoding="utf-8")]
    base[GEN[recs[0]["generation_model"]]] = [score(r, gold[r["question_id"]]) for r in recs]
assert len(cells) == 16 and len(base) == 4
R = {}

# check: taxonomy reproduces the paper (Table 10)
tax = {g: Counter() for g in ("matched", "mismatched")}
for (i, g), rows in cells.items():
    for r in rows:
        tax["matched" if i == g else "mismatched"][r["taxonomy"]] += 1
R["taxonomy_counts"] = {k: dict(v) for k, v in tax.items()}

# ---------------- R2.1 execution path ----------------
by = {k: {r["qid"]: r for r in rows} for k, rows in cells.items()}
qids = sorted(by[("gpt-oss-20b", "gpt-oss-20b")])
ident = Counter()
for i in ORDER:
    for q in qids:
        ctxs = {by[(i, g)][q]["ctx"] for g in ORDER}
        ident["identical" if len(ctxs) == 1 else "differs"] += 1
R["context_identical_across_generators"] = dict(ident)
R["errors"] = {f"{i}|{g}": sum(1 for r in rows if r["error"]) for (i, g), rows in cells.items()}
R["empty_answers"] = {f"{i}|{g}": sum(1 for r in rows if not r["pred"].strip()) for (i, g), rows in cells.items()}
R["empty_answers_baseline"] = {m: sum(1 for r in rows if not r["pred"].strip()) for m, rows in base.items()}


def lat(rows):
    v = sorted(r["latency"] for r in rows if r["latency"] is not None)
    q = st.quantiles(v, n=4)
    return dict(median=round(st.median(v), 2), p25=round(q[0], 2), p75=round(q[2], 2), min=round(v[0], 3),
                under_0_5s=sum(1 for x in v if x < 0.5), mean=round(st.mean(v), 2))


R["latency_graphrag"] = {f"{i}|{g}": lat(rows) for (i, g), rows in cells.items()}
R["latency_baseline"] = {m: lat(rows) for m, rows in base.items()}
R["latency_ratio_main_mean"] = {m: round(st.mean(r["latency"] for r in cells[(m, m)]) / st.mean(r["latency"] for r in base[m]), 1) for m in ORDER}

# ---------------- R2.4 paired transitions ----------------
def trans(pairs):
    c = Counter((a, b) for a, b in pairs)
    return {"both_1": c[(1, 1)], "matched_only": c[(1, 0)], "mismatched_only": c[(0, 1)], "both_0": c[(0, 0)], "n": len(pairs)}


for metric in ("contains_gold", "clean_em", "raw_em"):
    within_index = [(by[(i, i)][q][metric], by[(i, g)][q][metric]) for i in ORDER for g in ORDER if g != i for q in qids]
    within_gen = [(by[(g, g)][q][metric], by[(i, g)][q][metric]) for g in ORDER for i in ORDER if i != g for q in qids]
    R[f"transitions_{metric}_within_index"] = trans(within_index)
    R[f"transitions_{metric}_within_generator"] = trans(within_gen)

# within-index and within-generator contrasts per model (clean EM, contains gold)
def mean_of(keys, metric):
    return round(100 * st.mean(by[k][q][metric] for k in keys for q in qids), 1)


R["contrast_by_index"] = {i: {m: (mean_of([(i, i)], m), mean_of([(i, g) for g in ORDER if g != i], m)) for m in ("clean_em", "contains_gold", "citation")} for i in ORDER}
R["contrast_by_generator"] = {g: {m: (mean_of([(g, g)], m), mean_of([(i, g) for i in ORDER if i != g], m)) for m in ("clean_em", "contains_gold", "citation")} for g in ORDER}

# ---------------- R2.7 924 vs 917 ----------------
mm = [r for (i, g), rows in cells.items() if i != g for r in rows]
ma = [r for (i, g), rows in cells.items() if i == g for r in rows]
for name, grp in (("mismatched", mm), ("matched", ma)):
    cg = [r for r in grp if r["contains_gold"]]
    R[f"contains_gold_{name}"] = dict(total=len(cg), by_taxonomy=dict(Counter(r["taxonomy"] for r in cg)))

# ---------------- R2.4 verbose-correct diagnostics ----------------
NEG = re.compile(r"\b(not|no|never|neither|nor)\b|n't\b", re.I)
ALT = re.compile(r"\bor\b|/|;", re.I)
HEDGE = re.compile(r"\b(possibly|likely|probably|may|might|perhaps|unclear|appears?)\b", re.I)
diag = {}
for name, grp in (("matched", ma), ("mismatched", mm)):
    v = [r for r in grp if r["taxonomy"] == "substantively_correct_verbose"]
    words = [len(r["cleaned"].split()) for r in v]
    diag[name] = dict(n=len(v), median_words=st.median(words) if words else None,
                      over_25_words=sum(w > 25 for w in words),
                      negation=sum(bool(NEG.search(r["cleaned"])) for r in v),
                      alternatives=sum(bool(ALT.search(r["cleaned"])) for r in v),
                      hedging=sum(bool(HEDGE.search(r["cleaned"])) for r in v))
R["verbose_correct_flags"] = diag

# ---------------- R2.3 output filter ----------------
RESID = re.compile(r"\b(sources?|entities|relationships?|reports?|record\s*ids?|ids?)\b\s*[\(:#]?\s*\d+|\[\s*\d+\s*\]|data_\w*\s*:", re.I)
cit = [r for r in mm if r["citation"]]
R["output_filter"] = dict(answers_with_marker=len(cit),
                          residual_after_filter=sum(bool(RESID.search(r["cleaned"])) for r in cit),
                          residual_examples=[r["cleaned"][:160] for r in cit if RESID.search(r["cleaned"])][:5])

# ---------------- R2.6 budgets and preprocessing ----------------
def wc(rows):
    return round(st.median(len(r["cleaned"].split()) for r in rows), 1)


R["answer_words_median"] = dict(baseline={m: wc(rows) for m, rows in base.items()},
                                graphrag_matched={m: wc(cells[(m, m)]) for m in ORDER},
                                graphrag_mismatched=round(st.median(len(r["cleaned"].split()) for r in mm), 1))
gctx = [len(r["ctx"]) for rows in [cells[(m, m)] for m in ORDER] for r in rows]
bctx = [len(r["ctx"]) for rows in base.values() for r in rows]
R["context_chars"] = dict(graphrag=dict(median=st.median(gctx), mean=round(st.mean(gctx)), max=max(gctx)),
                          baseline=dict(median=st.median(bctx), mean=round(st.mean(bctx)), max=max(bctx)))
chunk = {}
for k, m in WS.items():
    o = MAIN / k / "graphrag_workspace" / "output"
    chunk[m] = dict(documents=len(pd.read_parquet(o / "documents.parquet", columns=["id"])),
                    text_units=len(pd.read_parquet(o / "text_units.parquet", columns=["id"])))
R["chunking"] = chunk
units = [json.loads(l) for l in open(MAIN / "gpt_oss_20b" / "index_units.jsonl", encoding="utf-8")]
tq = defaultdict(set)
for u in units:
    tq[u["metadata"].get("table_id")].add(u["metadata"].get("question_id"))
qs = [json.loads(l) for l in open(MAIN / "gpt_oss_20b" / "questions.jsonl", encoding="utf-8")]
R["tables"] = dict(questions=len(qs), distinct_tables=len(tq), tables_with_multiple_questions=sum(len(v) > 1 for v in tq.values()), index_units=len(units))
for fn in ("indexing_cost_estimate.json", "query_cost_token_estimate.json"):
    p = MAIN / fn
    R[fn] = json.loads(p.read_text(encoding="utf-8")) if p.exists() else None

# ---------------- R2.4 blinded annotation sample ----------------
rng = random.Random(20261115)
items = []
for name, grp in (("matched", [(k, r) for k, rows in cells.items() if k[0] == k[1] for r in rows]),
                  ("mismatched", [(k, r) for k, rows in cells.items() if k[0] != k[1] for r in rows])):
    for cat, n in (("substantively_correct_verbose", 25), ("generation_error", 25), ("retrieval_miss", 15),
                   ("citation_format_artifact", 10), ("exact_match_correct", 10)):
        pool = [(k, r) for k, r in grp if r["taxonomy"] == cat]
        for k, r in rng.sample(pool, min(n, len(pool))):
            items.append(dict(group=name, index_model=k[0], generation_model=k[1], category=cat, qid=r["qid"],
                              question=None, gold=" | ".join(r["gold"]), answer=r["cleaned"]))
qtext = {str(q["question_id"]): q["question"] for q in qs}
for it in items:
    it["question"] = qtext[it["qid"]]
rng.shuffle(items)
for n, it in enumerate(items, 1):
    it["item_id"] = f"A{n:03d}"
ann = OUT / "annotation"
ann.mkdir(exist_ok=True)
with open(ann / "annotation_sheet_blinded.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["item_id", "question", "gold_answer", "system_answer", "correct (1/0)", "supported_by_evidence (1/0/unsure)",
                "contradiction_or_wrong_alternative (1/0)", "notes"])
    for it in items:
        w.writerow([it["item_id"], it["question"], it["gold"], it["answer"], "", "", "", ""])
with open(ann / "annotation_key_DO_NOT_SHOW_ANNOTATORS.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["item_id", "qid", "group", "index_model", "generation_model", "automatic_category"])
    for it in items:
        w.writerow([it["item_id"], it["qid"], it["group"], it["index_model"], it["generation_model"], it["category"]])
R["annotation_sample"] = dict(items=len(items), by_group_category=dict(Counter(f"{i['group']}|{i['category']}" for i in items)))

(OUT / "reviewer2_analysis.json").write_text(json.dumps(R, indent=2, ensure_ascii=False), encoding="utf-8")
print("written", OUT / "reviewer2_analysis.json")
