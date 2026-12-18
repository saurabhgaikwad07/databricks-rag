# NOTES.md — decisions, iterations, failures

## 2026-12-18 — Phase 2

- LangGraph pipeline: retrieve → grade (one LLM call, JSON array output) → conditional route → generate | refuse.
- Grader parses JSON; on parse failure falls back to keeping all chunks (conservative, avoids silent refusals).
- Generator appends sources list programmatically after the model answer so URLs are always correct.
- Refusal returns 2 distinct page titles from the retrieved chunks (deduplicated by title).
- CHAT_MODEL defaults to openai/gpt-4o-mini if not set in .env.

## 2026-12-18 — Phase 1

- Ingest design: trafilatura fetch → MarkdownHeaderTextSplitter (H1/H2/H3) → RecursiveCharacterTextSplitter (500 tok / 75 overlap, tiktoken cl100k_base). Unclosed fenced code blocks repaired by merging chunk with its successor.
- Chunk IDs: sha256(url + "::" + section + "::" + position)[:16] — stable across re-runs for same content.
- Pinecone metadata stores text truncated at 1000 chars (API limit); full text lives in chunks.jsonl for BM25.
- Hybrid retrieval: dense(k=10) + BM25(k=10) fused with RRF (k=60), returning top 6.

## 2026-12-18 — Phase 0

- Scaffolded repo: config.py, requirements.txt, .env.example, data/urls.yaml, scripts/smoke_test.py, NOTES.md, PROMPTS.md.
- Embedding strategy: smoke_test.py tries OpenRouter (openai/text-embedding-3-small, 1536-dim) first; falls back to Mistral mistral-embed (1024-dim) if OpenRouter embeddings fail. EMBED_DIM env var controls Pinecone index dimension — set to 1024 if Mistral fallback activates.
- URL corpus: 50 docs.databricks.com pages across 6 topics. Verified all HTTP 200. 14 initial guesses were 404 and replaced via probe script (Databricks docs URL structure has changed since training data).
- Smoke test result (2026-12-18): all three checks passed — OpenRouter chat OK, OpenRouter embeddings OK (dim=1536, no Mistral fallback needed), Pinecone connect OK. EMBED_DIM stays at 1536.
- Notable URL corrections: delta/merge.html (not table-deletes-updates-merges), delta/update-schema.html (not schema-evolution), lakehouse-monitoring/* lives at top-level not under lakehouse/, jobs conditionals at conditional-tasks.html not run-if.html.
