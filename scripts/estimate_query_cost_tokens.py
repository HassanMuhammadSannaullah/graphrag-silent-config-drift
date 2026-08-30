"""
Reconstruct approximate query-time prompt/completion token counts and dollar
cost for the main 4-model experiment, since the real API usage fields
(prompt_tokens/output_tokens/total_tokens) were never populated at run time
(they are null in every predictions.jsonl produced by this repo's pipelines).

This is a POST-HOC APPROXIMATION:
- Tokenized with tiktoken's cl100k_base encoding, the same approximation the
  GraphRAG library itself already uses internally for chunk sizing and for
  its own (discarded) SearchResult token counts. It does not exactly match
  gpt-oss's or Nemotron's own tokenizers.
- The baseline prompt is rebuilt exactly from the fixed, deterministic
  `_format_context` + f-string template in src/benchmark/baseline_rag.py,
  applied to the full per-passage text already stored in retrieved_contexts.
- The GraphRAG prompt is rebuilt exactly from the fixed LOOKUP_SEARCH_PROMPT
  template in src/graphrag_system/runner.py, applied to the full synthesized
  context text already stored in retrieved_contexts[0].text.
- Completion tokens are estimated by tokenizing the stored predicted_answer.
- Dollar cost uses OpenRouter's published list pricing (fetched 2026-07-30),
  which may not exactly match pricing in effect when these experiments were
  actually run (2026-07-13/14 per the indexing logs), and does not account
  for any prompt-caching discount OpenRouter may have applied.
"""
import json
import statistics
from pathlib import Path

import tiktoken

ENC = tiktoken.get_encoding("cl100k_base")

EXPERIMENT_DIR = Path(
    "results/experiments/hybridqa_openrouter_200q_4models_gptoss_nemotron"
)

MODELS = ["gpt_oss_20b", "gpt_oss_120b", "nemotron_3_nano", "nemotron_3_super"]

# OpenRouter list pricing, $ per 1M tokens (input, output), fetched 2026-07-30.
PRICING = {
    "gpt_oss_20b": (0.03, 0.13),
    "gpt_oss_120b": (0.03, 0.17),
    "nemotron_3_nano": (0.05, 0.20),
    "nemotron_3_super": (0.085, 0.40),
}

MAX_CONTEXT_CHARS = 40000  # src/benchmark/baseline_rag.py StandardRagConfig, this run
RESPONSE_TYPE = "shortest exact answer, as few words as possible"

LOOKUP_SEARCH_PROMPT = """---Role---

You answer questions using only the data tables provided.

---Rules---

- Use only facts that appear in the data tables.
- For direct lookup questions, copy the exact value from the most relevant record.
- If a transaction record already contains the requested field, prefer that explicit field over inferring from policy thresholds.
- If the question asks for an amount, return only the amount itself. If the value already uses a currency symbol such as $, omit a trailing currency code like USD unless the user asks for it.
- If the question asks for an approval level, return the exact approval text from the relevant transaction when available.
- Keep the answer concise and do not add explanations unless they are required to answer the question.
- Do not use markdown headings, bullets, citations, or commentary.
- If the tables do not contain the answer, say: I do not know.

---Target response length and format---

{response_type}

---Data tables---

{context_data}
"""


def n_tokens(text: str) -> int:
    return len(ENC.encode(text or "", disallowed_special=()))


def format_baseline_context(contexts: list[dict]) -> str:
    sections = []
    total = 0
    for c in sorted(contexts, key=lambda x: x["rank"]):
        header = f"[{c['rank']}] id={c['id']} type={c['source_type']}"
        text = f"{header}\n{c['text']}".strip()
        if total + len(text) > MAX_CONTEXT_CHARS:
            remaining = MAX_CONTEXT_CHARS - total
            if remaining > 300:
                sections.append(text[:remaining])
            break
        sections.append(text)
        total += len(text)
    return "\n\n".join(sections)


def build_baseline_prompt(question: str, contexts: list[dict]) -> str:
    context = format_baseline_context(contexts)
    return f"""Answer the question using only the provided context.

Rules:
- Return the shortest exact answer possible.
- If the answer is not supported by the context, return: INSUFFICIENT EVIDENCE
- Do not include explanations, markdown, or citations.

Context:
{context}

Question: {question}

Answer:"""


def build_graphrag_prompt(question: str, contexts: list[dict]) -> str:
    context_data = contexts[0]["text"] if contexts else ""
    system_prompt = LOOKUP_SEARCH_PROMPT.format(
        response_type=RESPONSE_TYPE, context_data=context_data
    )
    return system_prompt + "\n" + question


def load_records(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.open(encoding="utf-8") if line.strip()]


def summarize(values: list[float], decimals: int = 1) -> dict:
    if not values:
        return {"mean": None, "median": None, "n": 0}
    return {
        "mean": round(statistics.mean(values), decimals),
        "median": round(statistics.median(values), decimals),
        "n": len(values),
    }


def main():
    report = {}
    for model in MODELS:
        in_price, out_price = PRICING[model]
        model_report = {}
        for system, builder in [
            ("standard_hybrid_rag", build_baseline_prompt),
            ("standard_graphrag", build_graphrag_prompt),
        ]:
            path = EXPERIMENT_DIR / model / system / "predictions.jsonl"
            records = load_records(path)
            prompt_tok, compl_tok, total_tok, cost = [], [], [], []
            for r in records:
                if r.get("error"):
                    continue
                contexts = r.get("retrieved_contexts") or []
                prompt_text = builder(r["question"], contexts)
                pt = n_tokens(prompt_text)
                ct = n_tokens(r.get("predicted_answer") or "")
                tt = pt + ct
                prompt_tok.append(pt)
                compl_tok.append(ct)
                total_tok.append(tt)
                cost.append(pt / 1e6 * in_price + ct / 1e6 * out_price)
            model_report[system] = {
                "prompt_tokens": summarize(prompt_tok),
                "completion_tokens": summarize(compl_tok),
                "total_tokens": summarize(total_tok),
                "cost_usd_per_query": summarize(cost, decimals=6),
                "cost_usd_total": round(sum(cost), 4),
            }
        report[model] = model_report

    print(json.dumps(report, indent=2))
    out_path = EXPERIMENT_DIR / "query_cost_token_estimate.json"
    out_path.write_text(json.dumps(report, indent=2))
    print(f"\nWritten to {out_path}")


if __name__ == "__main__":
    main()
