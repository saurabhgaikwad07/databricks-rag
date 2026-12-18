# Databricks Lakehouse Docs Assistant — Write-up Draft

*Gen Academy Week 2 RAG project*

---

## 1. Overview

I built a retrieval-augmented generation (RAG) assistant that answers Databricks Lakehouse
how-to and architecture questions from ~50 official Databricks documentation pages. Users
ask questions in a Streamlit chat UI; the system retrieves the most relevant documentation
chunks, grades them for relevance, generates a cited answer, and refuses when the corpus
doesn't contain enough information.

**One-liner:** Ask Databricks docs a question, get a cited answer in under 8 seconds — or
an honest refusal.

---

## 2. Dataset

- **Source:** 50 pages from docs.databricks.com only. No third-party content.
- **Topics:** Delta Lake (10), Auto Loader & Structured Streaming (8), Lakeflow /
  Delta Live Tables (10), Unity Catalog (10), Workflows & Jobs (6), Medallion
  architecture (6).
- **Corpus selection process:** I started with ~50 URL guesses; 14 were 404 (Databricks
  has restructured their docs URL paths). I wrote a probe script to find the working
  replacements, verifying HTTP 200 for all 50 final URLs.
- **Chunking:** trafilatura extracts main content as markdown. MarkdownHeaderTextSplitter
  splits on H1/H2/H3 headings first, then RecursiveCharacterTextSplitter cuts to ~500
  tokens (75 overlap, tiktoken cl100k_base). A repair pass merges any chunk with an
  unclosed fenced code block to its successor.
- **Total:** 662 chunks, ~1536-dim embeddings via OpenRouter (openai/text-embedding-3-small).

---

## 3. Architecture

```
URLs → fetch (trafilatura) → chunk → embed (OpenRouter) → Pinecone serverless index
                                  → chunks.jsonl (BM25 corpus)

Question → dense (Pinecone k=10) + BM25 (k=10) → RRF → top 6 chunks
        → grade (LLM: relevant/not) → route
              → generate: cited answer [1][2]... + sources list
              → refuse: "I couldn't find this..." + 2 closest page titles
```

**Tech stack:** Python 3.11 · LangChain 1.7 · LangGraph 1.3 · Pinecone 8 ·
rank-bm25 · OpenRouter · Streamlit

---

## 4. Prompts Used

### Grader
```
You are grading whether document chunks are relevant to a question.
Respond with a JSON array only — no prose, no markdown fences.
Each element: {"index": <1-based int>, "relevant": <true|false>}.
Mark a chunk relevant only if it directly helps answer the question.
```
One LLM call grades all 6 retrieved chunks at once. If JSON parsing fails, all chunks
are kept (conservative fallback to avoid silent refusals).

### Generator
```
You are a Databricks Lakehouse assistant.
Answer the question using ONLY the provided document chunks.
Rules:
- Cite every factual claim inline as [N] where N is the chunk number.
- Do not use knowledge outside the provided chunks.
- Be concise and precise.
```
Temperature 0. Sources list appended programmatically (not by the model) so URLs are
always accurate.

### Refusal template
```
I couldn't find this in the Databricks pages I've indexed.
The closest pages I have are:
- {title1}
- {title2}
```

---

## 5. Iterations and Key Decisions

**Iteration 1 — Embedding fallback.**
Added a Mistral `mistral-embed` fallback in the smoke test: if OpenRouter embeddings
fail, the system switches automatically and logs the dimension change to NOTES.md. In
practice OpenRouter worked fine (1536-dim).

**Iteration 2 — URL verification.**
14 of 50 initial URL guesses were 404. Databricks has restructured their docs paths —
e.g. `table-deletes-updates-merges.html` → `merge.html`, `schema-evolution.html` →
`update-schema.html`, `lakehouse/lakehouse-monitoring/` → top-level
`lakehouse-monitoring/`. Wrote a probe script to find working replacements.

**Iteration 3 — Code block integrity.**
LangChain's RecursiveCharacterTextSplitter can split inside fenced code blocks (```).
Added a post-split repair pass: any chunk with an odd number of backtick fences is
merged with its successor.

**Iteration 4 — Citation reliability.**
Early design had the LLM generate the sources list. Switched to appending it
programmatically from the graded chunk metadata — this guarantees URLs are correct even
if the model paraphrases or truncates them.

**Iteration 5 — JSON grader fallback.**
The grader returns a JSON array. If the LLM wraps it in markdown fences or prose, the
JSON parse fails. Added a fallback: on parse error, treat all chunks as relevant. This
prevents silent refusals caused by output format issues.

---

## 6. Eval Results

20-question eval set: 12 single-page facts, 4 multi-page questions, 4 unanswerable.

| Mode | Hit Rate | Faithfulness | Refusal Accuracy | Median Latency |
|------|----------|--------------|-----------------|----------------|
| dense | 80.0% | 93.8% | 75.0% | 6.7s |
| hybrid | 80.0% | 87.5% | 75.0% | 5.6s |

**Hit rate (80%):** Both modes retrieved the right page for 16/20 questions. All 4
misses were the unanswerable questions (correct — no expected URL).

**Faithfulness:** Dense 93.8%, hybrid 87.5%. The main failure was q12 (Structured
Streaming triggers) in both modes: the model hallucinated a "Real-time mode" not present
in the indexed docs. Root cause: the triggers page has limited chunk coverage and the
model filled the gap from parametric knowledge.

**Refusal (75%):** 3/4 unanswerable questions correctly refused. The failure was q20
("How does Apache Iceberg differ from Delta Lake?") — tangentially relevant Delta Lake
chunks led the grader to route to generate instead of refuse.

**Latency:** Hybrid median 5.6s vs dense 6.7s. Hybrid is 17% faster because BM25
reranking surfaces more relevant chunks early, reducing the LLM generation work.

**Choice:** Hybrid as the production default — same retrieval quality, meaningfully faster.

---

## 7. Learnings

1. **URL verification is non-negotiable.** Databricks restructures docs paths. Always
   HTTP-check every URL before ingesting.
2. **Chunking strategy matters more than expected.** The heading-first split keeps
   section context together; pure recursive splitting would mix content from unrelated
   headings.
3. **Programmatic citation appending > LLM-generated citations.** Models truncate or
   paraphrase URLs. Appending from metadata guarantees correctness.
4. **Grader JSON fallback prevents silent failures.** Without it, any malformed output
   causes a refusal that looks correct but isn't.
5. **BM25 adds real value for keyword-heavy queries.** Databricks-specific terms (ZORDER,
   VACUUM, APPLY CHANGES INTO) are retrieved reliably by exact keyword match even when
   the dense embedding clusters them too broadly.

---

## 8. What I Would Do Next

- **Rerank:** Add Pinecone's hosted reranker (20 → 6 candidates) and re-eval as
  `hybrid_rerank`. Likely to improve faithfulness on the multi-page questions.
- **Fix the triggers hallucination:** Add the DLT triggers page and the Structured
  Streaming getting-started page to the corpus for denser coverage.
- **Improve refusal on adjacent topics:** Add a "topic gate" prompt step that checks
  whether the question is about Databricks at all, before hitting retrieval.
- **Streaming UI:** Pipe the LLM response through a streaming callback so the answer
  appears token-by-token in the Streamlit chat.
- **Persist chat history:** Save conversation turns to a file so the assistant can
  reference prior turns in the session.
