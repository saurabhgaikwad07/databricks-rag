# NOTES.md — decisions, iterations, failures

## 2026-12-18 — Phase 0

- Scaffolded repo: config.py, requirements.txt, .env.example, data/urls.yaml, scripts/smoke_test.py, NOTES.md, PROMPTS.md.
- Embedding strategy: smoke_test.py tries OpenRouter (openai/text-embedding-3-small, 1536-dim) first; falls back to Mistral mistral-embed (1024-dim) if OpenRouter embeddings fail. EMBED_DIM env var controls Pinecone index dimension — set to 1024 if Mistral fallback activates.
- URL corpus: 50 docs.databricks.com pages across 6 topics. Verified all HTTP 200. 14 initial guesses were 404 and replaced via probe script (Databricks docs URL structure has changed since training data).
- Notable URL corrections: delta/merge.html (not table-deletes-updates-merges), delta/update-schema.html (not schema-evolution), lakehouse-monitoring/* lives at top-level not under lakehouse/, jobs conditionals at conditional-tasks.html not run-if.html.
