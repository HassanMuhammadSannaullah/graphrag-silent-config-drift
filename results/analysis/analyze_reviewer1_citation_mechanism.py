"""Reviewer 1 evidence: citation-marker mechanism and identifier resolution.

Usage: python analyze_r1.py <thesis_root> <out_dir>
Uses the same CITATION_RE as scripts/deep_analyze_results.py in the paper's repo.
"""
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import pandas as pd

ROOT = Path(sys.argv[1])
OUT = Path(sys.argv[2])
OUT.mkdir(parents=True, exist_ok=True)
EXP = ROOT / "results" / "experiments"
MAIN = EXP / "hybridqa_openrouter_200q_4models_gptoss_nemotron"
ABL = EXP / "hybridqa_openrouter_200q_ablation"

CITATION_RE = re.compile(
    r"[\[［【][^\]］】]{0,120}?"
    r"(?:Data|Sources?|Entities|Relationships)[^\]］】]{0,120}?"
    r"[\]］】]",
    re.IGNORECASE,
)
STRICT_CTX_RE = re.compile(r"\[[^\]\n]{0,40}?Data\s*:|(?:Sources|Entities|Relationships|Reports)\s*\(\s*\d", re.IGNORECASE)
REF_RE = re.compile(r"(Sources|Entities|Relationships|Reports|Claims)\s*\(([^)]*)\)", re.IGNORECASE)
SEC_RE = re.compile(r"^-----(\w+)-----\s*$")
ROW_ID_RE = re.compile(r"^(\d+)\|")

WS_TO_MODEL = {"gpt_oss_20b": "gpt-oss-20b", "gpt_oss_120b": "gpt-oss-120b",
               "nemotron_3_nano": "nemotron-nano", "nemotron_3_super": "nemotron-super"}
GEN_TO_MODEL = {"openai/gpt-oss-20b": "gpt-oss-20b", "openai/gpt-oss-120b": "gpt-oss-120b",
                "nvidia/nemotron-3-nano-30b-a3b": "nemotron-nano",
                "nvidia/nemotron-3-super-120b-a12b": "nemotron-super"}
ORDER = ["gpt-oss-20b", "gpt-oss-120b", "nemotron-nano", "nemotron-super"]


def idx_model(row):
    ws = (row.get("raw_system_metadata") or {}).get("workspace_dir", "")
    for k, v in WS_TO_MODEL.items():
        if f"\\{k}\\" in ws or f"/{k}/" in ws:
            return v
    raise ValueError(ws)


def context_text(row):
    return "\n".join(c.get("text", "") for c in (row.get("retrieved_contexts") or []))


def context_ids(text):
    out = defaultdict(set)
    sec = None
    for line in text.splitlines():
        m = SEC_RE.match(line.strip())
        if m:
            sec = m.group(1).lower()
            continue
        m = ROW_ID_RE.match(line)
        if sec and m:
            out[sec].add(m.group(1))
    return out


def load_index(model):
    ws = MAIN / {v: k for k, v in WS_TO_MODEL.items()}[model] / "graphrag_workspace" / "output"
    ids = {}
    for sec, fname in [("sources", "text_units"), ("entities", "entities"),
                       ("relationships", "relationships"), ("reports", "community_reports")]:
        df = pd.read_parquet(ws / f"{fname}.parquet")
        s = set(df["human_readable_id"].astype(str))
        if sec == "reports" and "community" in df:
            s |= set(df["community"].astype(str))
        ids[sec] = s
    return ids


# ---- load all 16 cells ----
cells = {}
for f in sorted(MAIN.glob("*/standard_graphrag/predictions.jsonl")):
    rows = [json.loads(l) for l in open(f, encoding="utf-8")]
    m = GEN_TO_MODEL[rows[0]["generation_model"]]
    assert idx_model(rows[0]) == m
    cells[(m, m)] = rows
for f in sorted(ABL.glob("*/standard_graphrag/predictions.jsonl")):
    rows = [json.loads(l) for l in open(f, encoding="utf-8")]
    key = (idx_model(rows[0]), GEN_TO_MODEL[rows[0]["generation_model"]])
    assert key not in cells, key
    cells[key] = rows
assert len(cells) == 16

index_ids = {m: load_index(m) for m in ORDER}
res = {"citation_matrix": {}, "reports_in_context": {}, "per_group": {}}

grp = {g: defaultdict(int) for g in ("matched", "mismatched")}
ids_stats = defaultdict(int)
per_cell_ids = {}
for (im, gm), rows in cells.items():
    g = "matched" if im == gm else "mismatched"
    cit = 0
    rep = 0
    cs = defaultdict(int)
    for r in rows:
        ans = r.get("predicted_answer") or ""
        ctx = context_text(r)
        cids = context_ids(ctx)
        has_cit = bool(CITATION_RE.search(ans))
        has_rep = bool(cids.get("reports"))
        ctx_cit = bool(STRICT_CTX_RE.search(ctx))
        has_idcols = any(cids.get(s) for s in ("sources", "entities", "relationships"))
        cit += has_cit
        rep += has_rep
        G = grp[g]
        G["ctx_bracket_meta"] += "[SOURCE_TYPE:" in ctx
        G["n"] += 1
        G["cite"] += has_cit
        G["ctx_has_id_columns"] += has_idcols
        G["rep"] += has_rep
        G["rep_cite"] += has_cit and has_rep
        G["ctx_cit"] += ctx_cit
        G["ctx_cit_cite"] += has_cit and ctx_cit
        G["clean"] += (not has_rep) and (not ctx_cit)
        G["clean_cite"] += has_cit and (not has_rep) and (not ctx_cit)
        if has_cit and g == "mismatched":
            for mk in CITATION_RE.finditer(ans):
                for sec, nums in REF_RE.findall(mk.group(0)):
                    sec = sec.lower()
                    for n in re.findall(r"\d+", nums):
                        st = "total"
                        cs[st] += 1
                        allctx = set().union(*cids.values()) if cids else set()
                        if n in cids.get(sec, set()):
                            cs["in_ctx_same_table"] += 1
                        elif n in allctx:
                            cs["in_ctx_other_table"] += 1
                        elif n in index_ids[im].get(sec, set()):
                            cs["in_index_not_ctx"] += 1
                        else:
                            cs["unresolved"] += 1
    res["citation_matrix"][f"{im}|{gm}"] = round(100 * cit / len(rows), 1)
    res["reports_in_context"][f"{im}|{gm}"] = rep
    if g == "mismatched":
        per_cell_ids[f"{im}|{gm}"] = dict(cs)
        for k, v in cs.items():
            ids_stats[k] += v

for g, G in grp.items():
    d = dict(G)
    d["cite_rate"] = round(100 * G["cite"] / G["n"], 1)
    d["cite_rate_with_reports"] = round(100 * G["rep_cite"] / G["rep"], 1) if G["rep"] else None
    nr = G["n"] - G["rep"]
    d["cite_rate_without_reports"] = round(100 * (G["cite"] - G["rep_cite"]) / nr, 1)
    d["cite_rate_ctx_has_citation_syntax"] = round(100 * G["ctx_cit_cite"] / G["ctx_cit"], 1) if G["ctx_cit"] else None
    d["cite_rate_clean_context"] = round(100 * G["clean_cite"] / G["clean"], 1)
    res["per_group"][g] = d

tot = ids_stats["total"]
res["id_resolution_mismatched"] = {k: (v, round(100 * v / tot, 1)) for k, v in ids_stats.items()}
res["id_resolution_per_cell"] = per_cell_ids

# ---- worked example: University of Warwick on the gpt-oss-20b index ----
ex = {}
for gm in ORDER:
    for r in cells[("gpt-oss-20b", gm)]:
        if "Warwick" in (r.get("predicted_answer") or "") and "Warwick" in " ".join(r.get("gold_answer") or []):
            ex.setdefault("question_id", r["question_id"])
for gm in ORDER:
    for r in cells[("gpt-oss-20b", gm)]:
        if r["question_id"] == ex["question_id"]:
            ex[gm] = {"answer": r["predicted_answer"], "question": r["question"], "gold": r["gold_answer"]}
            ctx = context_text(r)
            (OUT / f"example_context_idx-gpt-oss-20b_gen-{gm}.txt").write_text(ctx, encoding="utf-8")
            ex[gm]["context_chars"] = len(ctx)
            ex[gm]["context_sections"] = {k: len(v) for k, v in context_ids(ctx).items()}
res["example"] = ex
(OUT / "reviewer1_analysis.json").write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
print(json.dumps(res, indent=1, ensure_ascii=False))
