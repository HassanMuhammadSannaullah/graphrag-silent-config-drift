"""
Reconstruct indexing-time token counts and dollar cost per index-building
model for the main 4-model experiment.

Token counts (prompt_tokens/completion_tokens/total_tokens per model) are
real, logged by the GraphRAG library itself during indexing, in
<workspace>/logs/indexing-engine.log. This repo's own runner
(src/graphrag_system/runner.py) does not parse or persist them, so they only
exist as unstructured text in that log. Each log contains multiple metrics
blocks per model (indexing was retried/resumed at least once for
gpt_oss_120b, nemotron_3_nano and nemotron_3_super); this script keeps only
the LAST block per model name, which reflects the final, successful run.

Dollar cost is NOT logged anywhere (cost_per_response is 0.0 in every block,
since pricing was never configured for the OpenRouter proxy backend used
here). The cost figures below are reconstructed by multiplying the real
token counts by OpenRouter's published list pricing (fetched 2026-07-30),
which may not exactly match pricing in effect when these experiments were
actually run (2026-07-13/14 per the log timestamps), and does not account
for any prompt-caching discount OpenRouter may have applied.
"""
import json
import re
from pathlib import Path

EXPERIMENT_DIR = Path(
    "results/experiments/hybridqa_openrouter_200q_4models_gptoss_nemotron"
)

MODELS = ["gpt_oss_20b", "gpt_oss_120b", "nemotron_3_nano", "nemotron_3_super"]

# OpenRouter list pricing, $ per 1M tokens (input, output), fetched 2026-07-30.
GEN_PRICING = {
    "gpt_oss_20b": (0.03, 0.13),
    "gpt_oss_120b": (0.03, 0.17),
    "nemotron_3_nano": (0.05, 0.20),
    "nemotron_3_super": (0.085, 0.40),
}
EMBEDDING_PRICE_PER_1M = 0.02  # openai/text-embedding-3-small

BLOCK_RE = re.compile(r"Metrics for ([^\n:]+): (\{.*?\n\})", re.DOTALL)


def last_blocks_by_model(log_path: Path) -> dict:
    text = log_path.read_text(encoding="utf-8", errors="ignore")
    last = {}
    for name, blob in BLOCK_RE.findall(text):
        try:
            last[name.strip()] = json.loads(blob)
        except json.JSONDecodeError:
            continue
    return last


def main():
    report = {}
    for model in MODELS:
        log_path = EXPERIMENT_DIR / model / "graphrag_workspace" / "logs" / "indexing-engine.log"
        blocks = last_blocks_by_model(log_path)

        gen_key = next(k for k in blocks if "text-embedding" not in k)
        emb_key = next(k for k in blocks if "text-embedding" in k)
        gen, emb = blocks[gen_key], blocks[emb_key]

        in_price, out_price = GEN_PRICING[model]
        gen_cost = (
            gen["prompt_tokens"] / 1e6 * in_price
            + gen["completion_tokens"] / 1e6 * out_price
        )
        emb_cost = emb["total_tokens"] / 1e6 * EMBEDDING_PRICE_PER_1M

        report[model] = {
            "index_llm_requests": gen["successful_response_count"],
            "index_llm_prompt_tokens": gen["prompt_tokens"],
            "index_llm_completion_tokens": gen["completion_tokens"],
            "index_llm_total_tokens": gen["total_tokens"],
            "embedding_requests": emb["successful_response_count"],
            "embedding_tokens": emb["total_tokens"],
            "index_llm_cost_usd": round(gen_cost, 4),
            "embedding_cost_usd": round(emb_cost, 4),
            "total_indexing_cost_usd": round(gen_cost + emb_cost, 4),
        }

    print(json.dumps(report, indent=2))
    out_path = EXPERIMENT_DIR / "indexing_cost_estimate.json"
    out_path.write_text(json.dumps(report, indent=2))
    print(f"\nWritten to {out_path}")


if __name__ == "__main__":
    main()
