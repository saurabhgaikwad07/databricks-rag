# PLAN.md — Week 2 RAG build: Databricks Lakehouse docs assistant

This file is the build plan for Claude Code. Read it fully before doing anything.
Work one phase at a time. At the end of every phase, STOP, show me the checkpoint
result, and wait for my go-ahead before starting the next phase.

## 1. What we are building

One-liner: My RAG app helps data engineers and architects answer Databricks Lakehouse
how-to and design questions from about 50 official Databricks documentation pages in a
Streamlit chat, with 90% faithfulness and answers in under 8 seconds.

- Track: LangChain + LangGraph (Python).
- Vector store: **Pinecone** (serverless index, cohort credits on my Maven-email account).
- Models: called through **OpenRouter** (OpenAI-compatible API), for embeddings and generation.
- Retrieval: **hybrid** = Pinecone dense search + local BM25, fused by rank. Optional Pinecone hosted rerank.
- Must cite every claim, and must refuse when the docs do not contain the answer.
- Deadline: Builder of the Week, Sunday Dec 20 2026, 11:59 PM PT (Monday Dec 21, 1:29 PM IST).

## 2. Deliverables (Gen Academy Week 2)

1. GitHub repo with the code (this repo).
2. A Google Doc write-up (I own it): overview, dataset, prompts used, iterations tried, learnings.
3. A video of 5 minutes or less: walkthrough, how AI coding tools were used, live demo.

To feed the write-up, keep these two files current as you work:
- `NOTES.md` — one dated line per decision, iteration, failure and fix.
- `PROMPTS.md` — the system and grading prompts in use, plus the main prompts I gave you.

## 3. Rules for Claude

- Never print, log or commit secrets. Keys live only in `.env`, which is in `.gitignore`.
  Provide `.env.example` with empty values.
- Do not open or copy the Gen Academy "solutions kit". Copied solutions score zero.
- Python 3.11, a local `.venv`, dependencies pinned in `requirements.txt`.
- Keep the code small and readable: one module per concern (see layout). No frameworks beyond the list below.
- Commit at the end of each phase with a clear message. Do not push until I say so.
- If something costs money beyond the cohort credits (a paid plan, a new paid key), stop and ask me.
- If a step fails twice the same way, stop and tell me what you tried.

## 4. Repo layout

```
databricks-rag/
  PLAN.md  CLAUDE.md  NOTES.md  PROMPTS.md  README.md
  .env.example  .gitignore  requirements.txt
  config.py            # model names, index name, chunk sizes, top-k (read from .env with defaults)
  data/urls.yaml       # the corpus URL list, grouped by topic
  data/chunks.jsonl    # written by ingest; used by BM25 and for debugging
  rag/ingest.py        # fetch -> clean -> chunk -> embed -> upsert to Pinecone
  rag/retrieve.py      # dense, bm25, hybrid (and optional rerank)
  rag/graph.py         # LangGraph: retrieve -> grade -> generate | refuse
  rag/prompts.py
  app.py               # Streamlit chat UI
  eval/questions.csv
  eval/run_eval.py     # writes eval/results.csv and eval/results.md
```

## 5. Configuration (.env)

```
OPENROUTER_API_KEY=
PINECONE_API_KEY=
OPENROUTER_BASE_URL=https://openrouter.ai/api/v1
EMBED_MODEL=openai/text-embedding-3-small     # 1536 dims
CHAT_MODEL=                                    # a cheap, capable model on OpenRouter; I will choose
JUDGE_MODEL=                                   # can equal CHAT_MODEL
PINECONE_INDEX=databricks-docs
PINECONE_CLOUD=aws
PINECONE_REGION=us-east-1
PINECONE_NAMESPACE=v1
```

Libraries: langchain, langchain-openai, langchain-community, langchain-pinecone, pinecone,
langgraph, rank-bm25, trafilatura (or beautifulsoup4 + markdownify), tiktoken, pyyaml,
python-dotenv, pandas, streamlit.

## 6. Phases

### Phase 0 — Setup and corpus list (Friday evening, ~60 min)

Tasks:
1. Create the layout above, `.venv`, `requirements.txt`, `.gitignore`, `.env.example`, README stub.
2. Write `scripts/smoke_test.py` that (a) makes one chat call through OpenRouter, (b) embeds one
   string and prints the vector length, (c) connects to Pinecone and lists indexes.
3. Draft `data/urls.yaml`: about 50 pages from docs.databricks.com only, grouped as
   Delta Lake (10), Auto Loader and ingestion (8), Lakeflow declarative pipelines (10),
   Unity Catalog (10), Workflows / Jobs (6), medallion and architecture guidance (6).
   Check each URL returns HTTP 200 and is a real docs page, not a landing page.
4. Start `NOTES.md` and `PROMPTS.md`.

Checkpoint 0: smoke test passes all three checks; I have reviewed `urls.yaml`.
If OpenRouter embeddings do not work, report it and propose Pinecone hosted embeddings as the fallback
(this changes the index dimension).

### Phase 1 — Ingest and index (Saturday morning, ~2 h)

Tasks:
1. `rag/ingest.py`: fetch each URL, extract the main content to markdown, drop navigation,
   footers, cookie banners and "Was this helpful" text; keep code blocks intact.
2. Chunk: split on markdown headings first, then recursive split to ~500 tokens with ~75 overlap.
   Never split inside a fenced code block. Metadata per chunk: `url`, `title`, `section`, `topic`, `chunk_id`.
3. Write all chunks to `data/chunks.jsonl`.
4. Create the Pinecone serverless index if missing (dimension = embedding length, metric cosine),
   then upsert in batches into `PINECONE_NAMESPACE`. Re-running must be idempotent (stable ids).
5. `rag/retrieve.py` with `dense(q, k)`, `bm25(q, k)` (built from chunks.jsonl), and
   `hybrid(q)` = both at k=10 fused with reciprocal rank fusion, returning top 6.
6. `scripts/try_retrieve.py "question"` prints the top 6 with score, url and section.

Checkpoint 1: index stats show the expected vector count; for these three questions the
right page is in the top 6 for hybrid:
- "How does Auto Loader detect new files?"
- "What does OPTIMIZE with ZORDER do?"
- "How do I grant SELECT on a table in Unity Catalog?"

### Phase 2 — Answering with citations and refusal (Saturday afternoon, ~2 h)

Tasks:
1. `rag/graph.py` — LangGraph state: question, chunks, graded_chunks, answer, citations, route.
   - retrieve: `hybrid()` (or dense, by a `mode` flag).
   - grade: one call to CHAT_MODEL with structured output, marking each chunk relevant or not.
     If none are relevant, route to refuse.
   - generate: temperature 0; answer only from the relevant chunks; tag claims with [1], [2]...
     mapped to url + section; list sources at the end.
   - refuse: "I couldn't find this in the Databricks pages I've indexed." plus the 2 closest page titles.
2. Prompts in `rag/prompts.py`, copied into `PROMPTS.md`.
3. `scripts/ask.py "question" --mode hybrid` prints answer, sources and latency.

Checkpoint 2: the three Phase 1 questions get correct, cited answers; "What is the price of
Snowflake credits?" is refused; median latency under 8 seconds.

### Phase 3 — Evaluation (Sunday morning, ~2 h)

Tasks:
1. Draft `eval/questions.csv` with columns
   `id, question, type, expected_url, expected_answer, answerable`:
   12 single-page facts, 4 multi-page questions, 4 questions the corpus cannot answer.
   I will review and edit it before you run anything.
2. `eval/run_eval.py --modes dense,hybrid` (add `hybrid_rerank` if the optional rerank exists). Per question record:
   hit (expected_url in top 6), faithfulness (JUDGE_MODEL: is every claim supported by the cited
   chunks, yes/no with a reason), refusal correctness, latency.
3. Write `eval/results.csv` and `eval/results.md` with a summary table per mode
   (hit rate, faithfulness %, refusal accuracy, median latency) and the 3 worst failures with a cause.

Checkpoint 3: results.md exists and hybrid is compared with dense. Log the comparison in NOTES.md.

Optional, only if Checkpoint 3 is done by Sunday 1 PM IST: add a rerank step with Pinecone's
hosted reranker (20 candidates -> 6) and rerun the eval as `hybrid_rerank`.

### Phase 4 — UI and packaging (Sunday afternoon, ~1.5 h)

Tasks:
1. `app.py`: Streamlit chat; answer with numbered citations; an expander listing source
   chunks (title, section, url); latency shown; a sidebar toggle for dense / hybrid.
2. README: what it is, architecture diagram (mermaid), setup steps, how to run ingest, app and eval,
   and the results table.
3. Draft `WRITEUP_DRAFT.md` for my Google Doc: overview, dataset, prompts, iterations
   (from NOTES.md), eval results, learnings, what I would do next.

Checkpoint 4: `streamlit run app.py` works locally; README and write-up draft are complete.
Then I record the video, you push to GitHub when I say so, and I submit the form.

## 7. Cut lines if time runs short

- Behind at Saturday night: skip rerank and the UI; demo from `scripts/ask.py`.
- Behind at Sunday noon: evaluate 10 questions, hybrid only, and hand-check them.
- Pinecone blocked for more than 30 minutes: switch the store to local Chroma behind the
  same `retrieve.py` interface and note it in NOTES.md.
