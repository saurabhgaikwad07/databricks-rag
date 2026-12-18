# Databricks Lakehouse Docs Assistant

A RAG-powered chat assistant that answers Databricks Lakehouse how-to and design
questions from ~50 official Databricks documentation pages, with cited answers and
refusal when the answer is not in the corpus.

**Stack:** LangChain · LangGraph · Pinecone (serverless) · OpenRouter · Streamlit  
**Retrieval:** Hybrid = dense vector search + BM25, fused with Reciprocal Rank Fusion

---

## Architecture

```mermaid
flowchart LR
    subgraph Ingest
        U[50 URLs] --> F[trafilatura fetch]
        F --> C[Chunk\n500 tok / 75 overlap]
        C --> E[OpenRouter\ntext-embedding-3-small]
        E --> P[(Pinecone\nserverless index)]
        C --> B[(chunks.jsonl\nfor BM25)]
    end

    subgraph Query
        Q[Question] --> D[Dense\nPinecone k=10]
        Q --> BM[BM25 k=10]
        D --> R[RRF fusion\ntop 6]
        BM --> R
        R --> G[Grade chunks\nCHAT_MODEL]
        G -->|relevant| GEN[Generate\nwith citations]
        G -->|none relevant| REF[Refuse]
        GEN --> A[Answer + Sources]
        REF --> A
    end
```

---

## Setup

**Requirements:** Python 3.11, accounts on [OpenRouter](https://openrouter.ai) and [Pinecone](https://pinecone.io).

```bash
git clone <repo-url>
cd databricks-rag

python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

cp .env.example .env
# edit .env — fill in OPENROUTER_API_KEY, PINECONE_API_KEY, CHAT_MODEL
```

`.env` values:
| Key | Description |
|-----|-------------|
| `OPENROUTER_API_KEY` | OpenRouter API key |
| `PINECONE_API_KEY` | Pinecone API key |
| `CHAT_MODEL` | e.g. `openai/gpt-4o-mini` |
| `EMBED_MODEL` | default: `openai/text-embedding-3-small` |
| `EMBED_DIM` | `1536` for OpenAI, `1024` for Mistral fallback |

---

## Usage

### 1 — Ingest docs (run once)
```bash
python -m rag.ingest
```
Fetches 50 Databricks docs pages, chunks them, embeds with OpenRouter, and upserts to Pinecone. Creates `data/chunks.jsonl` for BM25. Takes ~5 minutes.

### 2 — Run the app
```bash
streamlit run app.py
```
Opens the chat UI at `http://localhost:8501`. Use the sidebar to switch between hybrid and dense retrieval modes.

### 3 — CLI retrieval test
```bash
python scripts/try_retrieve.py "What does OPTIMIZE with ZORDER do?"
```

### 4 — CLI question answering
```bash
python scripts/ask.py "How does Auto Loader detect new files?" --mode hybrid
```

### 5 — Run evaluation
```bash
python eval/run_eval.py --modes dense,hybrid
# writes eval/results.csv and eval/results.md
```

---

## Eval Results

| Mode | Hit Rate | Faithfulness | Refusal Accuracy | Median Latency |
|------|----------|--------------|-----------------|----------------|
| dense | 80.0% | 93.8% | 75.0% | 6.7s |
| **hybrid** | **80.0%** | **87.5%** | **75.0%** | **5.6s** |

20 questions: 12 single-page facts, 4 multi-page, 4 unanswerable.  
Hybrid is the production default: same retrieval quality, 17% faster.

**Known gaps:**
- Q about "Iceberg vs Delta Lake" is answered instead of refused — corpus contains Delta Lake overview pages that the grader considers relevant.
- "Structured Streaming trigger types" answer hallucinates a "Real-time mode" not present in the indexed chunks (sparse page coverage).
