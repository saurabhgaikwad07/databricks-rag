"""
Smoke test — three checks:
  (a) chat call via OpenRouter
  (b) embeddings: OpenRouter first, Mistral mistral-embed fallback
  (c) Pinecone: connect and list indexes

Run from repo root:  python scripts/smoke_test.py
Exit code 0 = all pass.
"""
import sys
import os
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from dotenv import load_dotenv
load_dotenv()
import config

PASS = "PASS"
FAIL = "FAIL"
all_ok = True


def check_chat():
    model = config.CHAT_MODEL or "openai/gpt-4o-mini"
    from langchain_openai import ChatOpenAI
    llm = ChatOpenAI(
        model=model,
        api_key=config.OPENROUTER_API_KEY,
        base_url=config.OPENROUTER_BASE_URL,
        max_tokens=20,
    )
    resp = llm.invoke("Say hello in one word.")
    print(f"{PASS} chat ({model}): {resp.content.strip()!r}")


def check_embed():
    # --- try OpenRouter ---
    try:
        from langchain_openai import OpenAIEmbeddings
        embedder = OpenAIEmbeddings(
            model=config.EMBED_MODEL,
            api_key=config.OPENROUTER_API_KEY,
            base_url=config.OPENROUTER_BASE_URL,
        )
        vec = embedder.embed_query("Databricks Delta Lake")
        print(f"{PASS} embed (OpenRouter / {config.EMBED_MODEL}): dim={len(vec)}")
        return len(vec)
    except Exception as e:
        print(f"  OpenRouter embed failed: {e}")

    # --- fallback: Mistral ---
    print("  Switching to Mistral mistral-embed ...")
    from langchain_mistralai import MistralAIEmbeddings
    embedder = MistralAIEmbeddings(
        model="mistral-embed",
        api_key=config.MISTRAL_API_KEY,
    )
    vec = embedder.embed_query("Databricks Delta Lake")
    dim = len(vec)
    print(f"{PASS} embed (Mistral fallback): dim={dim}")
    _log_mistral_fallback(dim)
    return dim


def _log_mistral_fallback(dim: int):
    notes = Path(__file__).parent.parent / "NOTES.md"
    entry = (
        f"\n{date.today()} — Smoke test: OpenRouter embeddings unavailable; "
        f"switched to Mistral mistral-embed (dim={dim}). "
        "Set EMBED_DIM=1024 in .env before creating the Pinecone index.\n"
    )
    with open(notes, "a") as fh:
        fh.write(entry)
    print(f"  Logged fallback to NOTES.md")


def check_pinecone():
    from pinecone import Pinecone
    pc = Pinecone(api_key=config.PINECONE_API_KEY)
    names = [idx.name for idx in pc.list_indexes()]
    print(f"{PASS} pinecone: indexes={names}")


checks = [
    ("chat", check_chat),
    ("embed", check_embed),
    ("pinecone", check_pinecone),
]

for label, fn in checks:
    try:
        fn()
    except Exception as exc:
        print(f"{FAIL} {label}: {exc}")
        all_ok = False

sys.exit(0 if all_ok else 1)
