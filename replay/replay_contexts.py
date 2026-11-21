"""Controlled replay of logged GraphRAG local-search contexts (reviewer requests R1.2, R2.1, R2.2, R3.1, R2.5/R3.4).

Re-sends the exact logged context of every (index, generator, question) cell to the generator through
OpenRouter, bypassing GraphRAG and its query cache, under one or more conditions:

  control  the logged context unchanged (an interleaved, fresh-cache rerun of all 16 cells)
  renamed  every record identifier (first column of every context table) replaced by a random
           6-digit number, consistent within the context; the mapping is stored per call
  removed  the identifier column dropped from every context table

The request reproduces the original GraphRAG 3.0.9 local-search call: one system message (the
workspace prompt file formatted with response_type and context_data) and one user message (the
question); no temperature or max_tokens (GraphRAG set none); nemotron models receive
reasoning={"enabled": false} exactly as in the original call_args; gpt-oss receives no reasoning field.

Every call is appended as one JSON line as soon as it completes; reruns skip calls already done
successfully, so the script can be resumed. A budget guard stops the run when the charged cost
reported by OpenRouter exceeds --max-cost.

Usage:
  python replay_contexts.py --key-file PATH --out-dir DIR --conditions control renamed removed
                            --repeats 1 [--limit-per-cell N] [--max-cost USD] [--workers 8]
"""
import argparse
import concurrent.futures as cf
import hashlib
import json
import random
import re
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

from openai import OpenAI

THESIS = Path(__file__).resolve().parents[1]
EXP = THESIS / "results" / "experiments"
MAIN = EXP / "hybridqa_openrouter_200q_4models_gptoss_nemotron"
ABL = EXP / "hybridqa_openrouter_200q_ablation"
PROMPT_FILE = MAIN / "gpt_oss_20b" / "graphrag_workspace" / "prompts" / "local_search_system_prompt.txt"
PROMPT_MD5 = "e56d373c9b2f292d6e86a590348e8ee2"
RESPONSE_TYPE = "shortest exact answer, as few words as possible"

WS = {"gpt_oss_20b": "gpt-oss-20b", "gpt_oss_120b": "gpt-oss-120b",
      "nemotron_3_nano": "nemotron-nano", "nemotron_3_super": "nemotron-super"}
MODEL_ID = {"gpt-oss-20b": "openai/gpt-oss-20b", "gpt-oss-120b": "openai/gpt-oss-120b",
            "nemotron-nano": "nvidia/nemotron-3-nano-30b-a3b", "nemotron-super": "nvidia/nemotron-3-super-120b-a12b"}
GEN = {v: k for k, v in MODEL_ID.items()}
# Cheapest healthy OpenRouter endpoints (checked 2026-11-18), pinned without fallback to pricier ones.
PROVIDERS = {"gpt-oss-20b": ["akashml/fp4", "darkbloom/fp8"],
             "gpt-oss-120b": ["near-ai/fp4", "coreweave/fp4"],
             "nemotron-nano": ["nebius/fp8"],
             "nemotron-super": ["deepinfra/bf16/flex", "deepinfra/bf16"]}

SECTION_RE = re.compile(r"^-----(\w+)-----$")
ROW_RE = re.compile(r"^(\d+)\|")
HEADER_RE = re.compile(r"^id\|")


def idx_of(rec):
    ws = rec["raw_system_metadata"]["workspace_dir"]
    for k, v in WS.items():
        if f"\\{k}\\" in ws or f"/{k}/" in ws:
            return v
    raise ValueError(ws)


def transform(context, condition, rng):
    """Return (new_context, info). Row starts are lines '<digits>|' inside a table section."""
    if condition == "control":
        return context, {}
    out, mapping, in_table = [], {}, False
    used = set()
    for line in context.split("\n"):
        if SECTION_RE.match(line):
            in_table = True
            out.append(line)
            continue
        if in_table and HEADER_RE.match(line):
            out.append(line[3:] if condition == "removed" else line)
            continue
        m = ROW_RE.match(line) if in_table else None
        if m:
            old = m.group(1)
            if condition == "removed":
                out.append(line[m.end():])
            else:
                if old not in mapping:
                    new = str(rng.randint(100000, 999999))
                    while new in used:
                        new = str(rng.randint(100000, 999999))
                    used.add(new)
                    mapping[old] = new
                out.append(mapping[old] + line[m.end() - 1:])
            continue
        out.append(line)
    info = {"rows_changed": sum(1 for _ in mapping) if condition == "renamed" else None}
    if condition == "renamed":
        info["id_map"] = mapping
    return "\n".join(out), info


def load_cells():
    files = [MAIN / k / "standard_graphrag" / "predictions.jsonl" for k in WS]
    files += sorted(ABL.glob("*/standard_graphrag/predictions.jsonl"))
    tasks = []
    for f in files:
        for line in open(f, encoding="utf-8"):
            r = json.loads(line)
            tasks.append({"index_model": idx_of(r), "gen_model": GEN[r["generation_model"]],
                          "question_id": r["question_id"], "question": r["question"],
                          "gold_answer": r["gold_answer"], "context": r["retrieved_contexts"][0]["text"],
                          "original_answer": r["predicted_answer"], "source_file": str(f.relative_to(THESIS))})
    return tasks


def sha(s):
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--key-file", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--conditions", nargs="+", default=["control"], choices=["control", "renamed", "removed"])
    ap.add_argument("--repeats", type=int, default=1)
    ap.add_argument("--first-repeat", type=int, default=1,
                    help="first repeat index to send (e.g. 2 with --repeats 2 sends only the second pass)")
    ap.add_argument("--limit-per-cell", type=int, default=0, help="0 = all 200 questions")
    ap.add_argument("--max-cost", type=float, default=1.0, help="stop when charged cost exceeds this (USD)")
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--seed", type=int, default=20261118)
    ap.add_argument("--prompts", nargs="+", choices=["custom", "default"], default=["custom"],
                    help="custom = the article's workspace prompt (no citations); "
                         "default = GraphRAG 3.0.9's built-in local-search prompt (asks for citations). "
                         "Several prompts are interleaved in one run.")
    ap.add_argument("--dry-run", action="store_true", help="build every request, check it, send nothing")
    a = ap.parse_args()

    prompt_texts = {}
    if "custom" in a.prompts:
        prompt_texts["custom"] = PROMPT_FILE.read_text(encoding="utf-8")
        assert hashlib.md5(PROMPT_FILE.read_bytes()).hexdigest() == PROMPT_MD5, "prompt file differs from the original"
    if "default" in a.prompts:
        prompt_texts["default"] = (Path(__file__).parent / "graphrag_3.0.9_default_local_search_prompt.txt").read_text(encoding="utf-8")
    key = Path(a.key_file).read_text(encoding="utf-8").strip().strip("'\"")
    client = OpenAI(base_url="https://openrouter.ai/api/v1", api_key=key, timeout=240, max_retries=0)

    cells = load_cells()
    assert len(cells) == 3200, len(cells)
    if a.limit_per_cell:
        qids = sorted({c["question_id"] for c in cells})
        keep = set(random.Random(a.seed).sample(qids, a.limit_per_cell))
        cells = [c for c in cells if c["question_id"] in keep]

    out_dir = Path(a.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / "replay_calls.jsonl"
    done, spent = set(), 0.0
    if out_file.exists():
        for line in open(out_file, encoding="utf-8"):
            r = json.loads(line)
            spent += r.get("cost_usd") or 0.0
            if not r.get("error"):
                done.add(r["call_key"])
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    (out_dir / f"run_config_{stamp}{'_dryrun' if a.dry_run else ''}.json").write_text(json.dumps({
        "started": datetime.now(timezone.utc).isoformat(), "conditions": a.conditions, "repeats": a.repeats, "first_repeat": a.first_repeat,
        "limit_per_cell": a.limit_per_cell, "seed": a.seed, "providers": PROVIDERS, "allow_fallbacks": False,
        "response_type": RESPONSE_TYPE, "prompts": a.prompts,
        "prompt_md5": {k: hashlib.md5(v.encode("utf-8")).hexdigest() for k, v in prompt_texts.items()},
        "max_cost": a.max_cost, "workers": a.workers, "dry_run": a.dry_run},
        indent=1), encoding="utf-8")

    jobs = []
    for pr in a.prompts:
        for cond in a.conditions:
            for rep in range(a.first_repeat, a.repeats + 1):
                for c in cells:
                    ck = f"{pr}|{cond}|r{rep}|{c['index_model']}|{c['gen_model']}|{c['question_id']}"
                    if ck not in done:
                        jobs.append((ck, pr, cond, rep, c))
    random.Random(a.seed + 1).shuffle(jobs)  # interleave prompts, cells, conditions and repeats
    print(f"{len(jobs)} calls to make ({len(done)} already done); spent so far ${spent:.4f}", flush=True)

    def build(job):
        ck, pr, cond, rep, c = job
        # deterministic per-call RNG so the renamed mapping is reproducible
        rng = random.Random(int(sha(ck)[:12], 16))
        ctx, info = transform(c["context"], cond, rng)
        system = prompt_texts[pr].format(response_type=RESPONSE_TYPE, context_data=ctx)
        body = {"provider": {"order": PROVIDERS[c["gen_model"]], "allow_fallbacks": False},
                "usage": {"include": True}}
        if c["gen_model"].startswith("nemotron"):
            body["reasoning"] = {"enabled": False}
        return ctx, info, system, body

    if a.dry_run:
        from collections import Counter
        per = Counter()
        lens = []
        for job in jobs:
            ck, pr, cond, rep, c = job
            ctx, info, system, body = build(job)
            assert ctx == c["context"] or cond != "control"
            assert "{" + "context_data}" not in system and "{" + "response_type}" not in system
            assert ("reasoning" in body) == c["gen_model"].startswith("nemotron")
            per[(pr, c["index_model"] == c["gen_model"])] += 1
            lens.append(len(system))
        ck, pr, cond, rep, c = jobs[0]
        ctx, info, system, body = build(jobs[0])
        (out_dir / f"example_request_{stamp}.json").write_text(json.dumps({
            "model": MODEL_ID[c["gen_model"]], "extra_body": body, "call_key": ck,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": c["question"]}]},
            indent=1, ensure_ascii=False), encoding="utf-8")
        print("DRY RUN, nothing sent.")
        print("calls per (prompt, matched):", dict(per))
        print(f"system message chars: min {min(lens)}, median {sorted(lens)[len(lens)//2]}, max {max(lens)}")
        print("first 12 calls in run order:")
        for j in jobs[:12]:
            print("   ", j[0])
        return

    lock = threading.Lock()
    state = {"spent": spent, "n": 0, "stop": False}

    def run(job):
        ck, pr, cond, rep, c = job
        if state["stop"]:
            return
        ctx, info, system, body = build(job)
        rec = {"call_key": ck, "prompt": pr, "condition": cond, "repeat": rep, "index_model": c["index_model"],
               "gen_model": c["gen_model"], "matched": c["index_model"] == c["gen_model"],
               "question_id": c["question_id"], "question": c["question"], "gold_answer": c["gold_answer"],
               "original_answer": c["original_answer"], "context_sha256": sha(ctx),
               "original_context_sha256": sha(c["context"]), "system_sha256": sha(system),
               "transform_info": info, "request_extra_body": body}
        err = None
        for attempt in range(6):
            if state["stop"]:
                return
            t0 = time.time()
            try:
                resp = client.chat.completions.create(
                    model=MODEL_ID[c["gen_model"]],
                    messages=[{"role": "system", "content": system}, {"role": "user", "content": c["question"]}],
                    extra_body=body)
                ch = resp.choices[0]
                u = resp.usage.model_dump() if resp.usage else {}
                rec.update({"predicted_answer": ch.message.content or "", "finish_reason": ch.finish_reason,
                            "provider": getattr(resp, "provider", None) or (resp.model_extra or {}).get("provider"),
                            "served_model": resp.model, "response_id": resp.id, "usage": u,
                            "cost_usd": u.get("cost"), "latency_s": round(time.time() - t0, 3),
                            "attempts": attempt + 1, "error": None,
                            "timestamp": datetime.now(timezone.utc).isoformat()})
                err = None
                break
            except Exception as e:  # noqa: BLE001
                err = f"{type(e).__name__}: {str(e)[:300]}"
                time.sleep(min(60, 2 ** attempt * 3))
        if err:
            rec.update({"error": err, "cost_usd": 0.0, "attempts": 6,
                        "timestamp": datetime.now(timezone.utc).isoformat()})
        with lock:
            with open(out_file, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            # if the provider did not report a cost, count a conservative 0.001 USD for the budget guard
            state["spent"] += rec["cost_usd"] if rec.get("cost_usd") is not None else (0.0 if err else 0.001)
            state["n"] += 1
            if state["spent"] > a.max_cost:
                state["stop"] = True
            if state["n"] % 50 == 0 or err:
                print(f"{state['n']}/{len(jobs)} done, spent ${state['spent']:.4f}" + (f"  ERROR {err}" if err else ""), flush=True)

    with cf.ThreadPoolExecutor(max_workers=a.workers) as ex:
        list(ex.map(run, jobs))
    print(f"finished: {state['n']} calls this session, total spent ${state['spent']:.4f}"
          + ("  (stopped by budget guard)" if state["stop"] else ""), flush=True)


if __name__ == "__main__":
    sys.exit(main())
