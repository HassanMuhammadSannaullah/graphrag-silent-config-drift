"""
Quick API diagnostic test for OpenRouter.
Tests all components used by baseline RAG and GraphRAG before running the full pipeline.

Usage:
  python scripts/test_openrouter_api.py                          # uses $OPENROUTER_API_KEY
  python scripts/test_openrouter_api.py sk-or-v1-your-key-here  # pass key as argument
"""
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

MODELS = [
    "mistralai/mistral-nemo",
    "qwen/qwen-2.5-7b-instruct",
    "meta-llama/llama-3.1-8b-instruct",
]
EMBEDDING_MODEL = "openai/text-embedding-3-small"
BASE_URL = "https://openrouter.ai/api/v1"
TEST_PROMPT = "What is the capital of France? Answer in one word."
TEST_TEXT = "Paris is the capital and most populous city of France."

try:
    import openai
except ImportError:
    print("ERROR: openai package not found. Run: pip install openai")
    sys.exit(1)

# Accept API key from command line arg or environment
api_key = sys.argv[1] if len(sys.argv) > 1 else os.environ.get("OPENROUTER_API_KEY")
if not api_key:
    print("ERROR: OPENROUTER_API_KEY environment variable not set.")
    sys.exit(1)

client = openai.OpenAI(api_key=api_key, base_url=BASE_URL)

def check(label, fn):
    print(f"  {label}... ", end="", flush=True)
    try:
        t0 = time.time()
        result = fn()
        elapsed = time.time() - t0
        print(f"✅  ({elapsed:.2f}s)  → {result}")
        return True
    except Exception as e:
        print(f"❌  {e}")
        return False

print("\n" + "="*60)
print("OpenRouter API Diagnostic Test")
print("="*60)

# ── 1. Embedding (used by baseline FAISS + GraphRAG LanceDB) ──────────────
print("\n[1] Embedding model (baseline FAISS + GraphRAG LanceDB)")
check(
    f"  embed with {EMBEDDING_MODEL}",
    lambda: f"dim={len(client.embeddings.create(model=EMBEDDING_MODEL, input=TEST_TEXT, encoding_format='float').data[0].embedding)}"
)

# ── 2. Generation (used by baseline RAG answer generation) ───────────────
print("\n[2] Generation — baseline RAG (chat completions)")
for model in MODELS:
    check(
        model,
        lambda m=model: client.chat.completions.create(
            model=m,
            messages=[{"role": "user", "content": TEST_PROMPT}],
            max_tokens=32
        ).choices[0].message.content.strip()
    )

# ── 3. GraphRAG entity extraction (JSON-mode chat, longer output) ─────────
print("\n[3] Generation — GraphRAG entity extraction (JSON mode)")
ENTITY_PROMPT = (
    "Extract entities from this text as JSON with fields 'entities' (list of names): "
    + TEST_TEXT
)
for model in MODELS:
    check(
        model,
        lambda m=model: client.chat.completions.create(
            model=m,
            messages=[{"role": "user", "content": ENTITY_PROMPT}],
            max_tokens=128
        ).choices[0].message.content.strip()[:80]
    )

# ── 4. GraphRAG community report (longer generation) ─────────────────────
print("\n[4] Generation — GraphRAG community report (longer output)")
REPORT_PROMPT = (
    "Write a one-sentence summary of the community containing the entity 'Paris' "
    "based on the fact that it is the capital of France."
)
for model in MODELS:
    check(
        model,
        lambda m=model: client.chat.completions.create(
            model=m,
            messages=[{"role": "user", "content": REPORT_PROMPT}],
            max_tokens=64
        ).choices[0].message.content.strip()[:80]
    )

print("\n" + "="*60)
print("If all ✅ above — your full pipeline will work.")
print("If embedding ❌ — GraphRAG LanceDB step will fail (encoding_format issue).")
print("If generation ❌ — check model name / API key.")
print("="*60 + "\n")

# ── 5. LiteLLM route test (exact path GraphRAG uses) ─────────────────────
print("\n[5] LiteLLM route — exact call GraphRAG makes (encoding_format in call_args)")
try:
    import litellm
    os.environ["GRAPHRAG_API_KEY"] = api_key  # set the env var GraphRAG uses

    def litellm_embed(enc_format):
        resp = litellm.embedding(
            model=EMBEDDING_MODEL,
            input=[TEST_TEXT],
            api_base=BASE_URL,
            api_key=api_key,
            encoding_format=enc_format,
            drop_params=True,
        )
        emb = resp.data[0]
        embedding = emb['embedding'] if isinstance(emb, dict) else emb.embedding
        return f"dim={len(embedding)}"

    float_ok = check(
        "  encoding_format='float' via litellm (what call_args injects)",
        lambda: litellm_embed("float")
    )
    none_ok = check(
        "  encoding_format=None via litellm (old broken behavior)",
        lambda: litellm_embed(None)
    )

    print("\n" + "="*60)
    print("Test complete.")
    if float_ok and not none_ok:
        print("  ✅ [5] float works, None fails → encoding_format fix is NEEDED (already applied)")
    elif float_ok and none_ok:
        print("  ✅ [5] both work              → OpenRouter accepts both (lucky)")
    else:
        print("  ❌ [5] float fails            → different issue, investigate below")
        if not float_ok:
            print("      float error: see ❌ above")
        if not none_ok:
            print("      None error:  see ❌ above")
    print("="*60 + "\n")
except ImportError:
    print("  ⚠️  litellm not installed — skipping LiteLLM route test")
    print("\n" + "="*60)
    print("Test complete. (LiteLLM not installed — skipped)")
    print("="*60 + "\n")
