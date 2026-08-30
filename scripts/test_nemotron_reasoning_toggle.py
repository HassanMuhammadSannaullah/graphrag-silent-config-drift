"""
One-off verification: confirm `extra_body={"reasoning": {"enabled": False}}`
actually suppresses Nemotron 3's default-on thinking mode via OpenRouter.

Usage (PowerShell):
    $env:OPENROUTER_API_KEY = "sk-or-v1-..."
    python scripts/test_nemotron_reasoning_toggle.py

Usage (bash):
    OPENROUTER_API_KEY=sk-or-v1-... python scripts/test_nemotron_reasoning_toggle.py

Makes exactly ONE request (reasoning disabled) by default. Pass --compare to
also make a second request with default (reasoning-on) behavior, so you can
see the token-count difference side by side.
"""
import argparse
import os
import sys

from openai import OpenAI

MODEL = "nvidia/nemotron-3-nano-30b-a3b"
PROMPT = "What is 2+2? Answer with just the number."


def run(client: OpenAI, label: str, extra_body: dict | None) -> None:
    resp = client.chat.completions.create(
        model=MODEL,
        temperature=0.1,
        max_tokens=64,
        messages=[{"role": "user", "content": PROMPT}],
        extra_body=extra_body,
    )
    msg = resp.choices[0].message
    reasoning = getattr(msg, "reasoning", None) or getattr(msg, "reasoning_content", None) or ""
    print(f"--- {label} ---")
    print("content:", repr(msg.content))
    print("reasoning field present:", bool(reasoning), "| reasoning length (chars):", len(reasoning or ""))
    print("usage:", resp.usage)
    print()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--compare",
        action="store_true",
        help="Also run a second request with default (reasoning-on) behavior for comparison.",
    )
    args = parser.parse_args()

    api_key = os.environ.get("OPENROUTER_API_KEY")
    if not api_key:
        print("ERROR: set OPENROUTER_API_KEY in your environment first.", file=sys.stderr)
        sys.exit(1)

    client = OpenAI(api_key=api_key, base_url="https://openrouter.ai/api/v1", timeout=60.0)

    if args.compare:
        run(client, "DEFAULT (no reasoning param)", None)

    run(client, "reasoning.enabled=false", {"reasoning": {"enabled": False}})


if __name__ == "__main__":
    main()
