"""Budget-matched rerun of the standard hybrid RAG baseline for gpt-oss (reviewer requests R2.6, R3.5).

In the main experiment the baseline answered with temperature 0.1 and max_tokens=128 while GraphRAG set no
answer cap. gpt-oss reasons before answering (provider default), so most baseline answers came back empty.
This script re-sends the exact baseline prompt of every (model, question) pair, rebuilt from the logged
retrieved passages with the original formatting code (StandardRagPipeline._format_context and answer() at
commit 7794bd4, max_context_chars=40000), under two conditions:

  cap128    temperature 0.1, max_tokens 128: the original setting (checks that the empty answers reproduce)
  uncapped  temperature 0.1, no max_tokens: the same answer budget as GraphRAG (no cap)

Retrieval is not rerun: the ranked passages are taken from the logged predictions. Reasoning is left at the
provider default for gpt-oss, as in the original baseline and GraphRAG runs. Every call is appended as one
JSON line; reruns skip completed calls; a budget guard stops the run when the charged cost exceeds --max-cost.
"""
import argparse
import concurrent.futures as cf
import hashlib
import json
import random
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

from openai import OpenAI

THESIS = Path(__file__).resolve().parents[1]
MAIN = THESIS / "results" / "experiments" / "hybridqa_openrouter_200q_4models_gptoss_nemotron"
MODELS = {"gpt_oss_20b": "openai/gpt-oss-20b", "gpt_oss_120b": "openai/gpt-oss-120b"}
PROVIDERS = {"gpt_oss_20b": ["akashml/fp4", "darkbloom/fp8"],
             "gpt_oss_120b": ["near-ai/fp4", "coreweave/fp4"]}
MAX_CONTEXT_CHARS = 40000
CONDITIONS = {"cap128": 128, "uncapped": None}


def format_context(contexts):
    """Copy of StandardRagPipeline._format_context (commit 7794bd4)."""
    sections, total = [], 0
    for rank, d in enumerate(contexts, start=1):
        header = f"[{rank}] id={d['id']} type={d['source_type']}"
        text = f"{header}\n{d['text']}".strip()
        if total + len(text) > MAX_CONTEXT_CHARS:
            remaining = MAX_CONTEXT_CHARS - total
            if remaining > 300:
                sections.append(text[:remaining])
            break
        sections.append(text)
        total += len(text)
    return "\n\n".join(sections)


def build_prompt(question, context):
    """Copy of StandardRagPipeline.answer's prompt (commit 7794bd4)."""
    return f"""Answer the question using only the provided context.

Rules:
- Return the shortest exact answer possible.
- If the answer is not supported by the context, return: INSUFFICIENT EVIDENCE
- Do not include explanations, markdown, or citations.

Context:
{context}

Question: {question}

Answer:"""


def sha(s):
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def load_cells():
    cells = []
    for ws in MODELS:
        for line in open(MAIN / ws / "standard_hybrid_rag" / "predictions.jsonl", encoding="utf-8"):
            r = json.loads(line)
            ctxs = sorted(r["retrieved_contexts"], key=lambda d: d["rank"])
            cells.append({"model": ws, "question_id": r["question_id"], "question": r["question"],
                          "gold_answer": r["gold_answer"], "original_answer": r["predicted_answer"],
                          "prompt": build_prompt(r["question"], format_context(ctxs))})
    return cells


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--key-file", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--conditions", nargs="+", default=list(CONDITIONS), choices=list(CONDITIONS))
    ap.add_argument("--limit-per-model", type=int, default=0, help="0 = all 200 questions")
    ap.add_argument("--max-cost", type=float, default=1.0)
    ap.add_argument("--workers", type=int, default=24)
    ap.add_argument("--seed", type=int, default=20261119)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()

    cells = load_cells()
    assert len(cells) == 400, len(cells)
    if a.limit_per_model:
        qids = sorted({c["question_id"] for c in cells})
        keep = set(random.Random(a.seed).sample(qids, a.limit_per_model))
        cells = [c for c in cells if c["question_id"] in keep]

    out_dir = Path(a.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / "baseline_calls.jsonl"
    done, spent = set(), 0.0
    if out_file.exists():
        for line in open(out_file, encoding="utf-8"):
            r = json.loads(line)
            spent += r.get("cost_usd") or 0.0
            if not r.get("error"):
                done.add(r["call_key"])
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    (out_dir / f"run_config_{stamp}{'_dryrun' if a.dry_run else ''}.json").write_text(json.dumps({
        "started": datetime.now(timezone.utc).isoformat(), "conditions": {k: CONDITIONS[k] for k in a.conditions},
        "temperature": 0.1, "max_context_chars": MAX_CONTEXT_CHARS, "limit_per_model": a.limit_per_model,
        "seed": a.seed, "providers": PROVIDERS, "allow_fallbacks": False, "max_cost": a.max_cost,
        "workers": a.workers, "dry_run": a.dry_run}, indent=1), encoding="utf-8")

    jobs = [(f"{cond}|{c['model']}|{c['question_id']}", cond, c)
            for cond in a.conditions for c in cells
            if f"{cond}|{c['model']}|{c['question_id']}" not in done]
    random.Random(a.seed + 1).shuffle(jobs)
    print(f"{len(jobs)} calls to make ({len(done)} already done); spent so far ${spent:.4f}", flush=True)

    def body_for(c):
        return {"provider": {"order": PROVIDERS[c["model"]], "allow_fallbacks": False}, "usage": {"include": True}}

    if a.dry_run:
        lens = sorted(len(c["prompt"]) for c in cells)
        ck, cond, c = jobs[0]
        req = {"model": MODELS[c["model"]], "temperature": 0.1, "extra_body": body_for(c),
               "messages": [{"role": "user", "content": c["prompt"]}]}
        if CONDITIONS[cond] is not None:
            req["max_tokens"] = CONDITIONS[cond]
        (out_dir / f"example_request_{stamp}.json").write_text(json.dumps(req, indent=1, ensure_ascii=False),
                                                               encoding="utf-8")
        print("DRY RUN, nothing sent.")
        print(f"prompt chars: min {lens[0]}, median {lens[len(lens)//2]}, max {lens[-1]}")
        print("first calls:", [j[0] for j in jobs[:6]])
        return

    key = Path(a.key_file).read_text(encoding="utf-8").strip().strip("'\"")
    client = OpenAI(base_url="https://openrouter.ai/api/v1", api_key=key, timeout=300, max_retries=0)
    lock = threading.Lock()
    state = {"spent": spent, "n": 0, "stop": False}

    def run(job):
        ck, cond, c = job
        if state["stop"]:
            return
        body = body_for(c)
        kwargs = {"model": MODELS[c["model"]], "temperature": 0.1,
                  "messages": [{"role": "user", "content": c["prompt"]}], "extra_body": body}
        if CONDITIONS[cond] is not None:
            kwargs["max_tokens"] = CONDITIONS[cond]
        rec = {"call_key": ck, "condition": cond, "max_tokens": CONDITIONS[cond], "model": c["model"],
               "question_id": c["question_id"], "question": c["question"], "gold_answer": c["gold_answer"],
               "original_answer": c["original_answer"], "prompt_sha256": sha(c["prompt"]),
               "prompt_chars": len(c["prompt"]), "request_extra_body": body}
        err = None
        for attempt in range(6):
            if state["stop"]:
                return
            t0 = time.time()
            try:
                resp = client.chat.completions.create(**kwargs)
                ch = resp.choices[0]
                u = resp.usage.model_dump() if resp.usage else {}
                rec.update({"predicted_answer": (ch.message.content or "").strip(),
                            "finish_reason": ch.finish_reason,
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
            state["spent"] += rec["cost_usd"] if rec.get("cost_usd") is not None else (0.0 if err else 0.001)
            state["n"] += 1
            if state["spent"] > a.max_cost:
                state["stop"] = True
            if state["n"] % 50 == 0 or err:
                print(f"{state['n']}/{len(jobs)} done, spent ${state['spent']:.4f}" + (f"  ERROR {err}" if err else ""),
                      flush=True)

    with cf.ThreadPoolExecutor(max_workers=a.workers) as ex:
        list(ex.map(run, jobs))
    print(f"finished: {state['n']} calls this session, total spent ${state['spent']:.4f}"
          + ("  (stopped by budget guard)" if state["stop"] else ""), flush=True)


if __name__ == "__main__":
    sys.exit(main())
