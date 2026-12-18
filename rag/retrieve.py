"""
Retrieval: dense (Pinecone), BM25 (local), hybrid (RRF fusion).
"""
import json
from pathlib import Path

from rank_bm25 import BM25Okapi
from langchain_openai import OpenAIEmbeddings
from pinecone import Pinecone

import config

ROOT = Path(__file__).parent.parent
CHUNKS_PATH = ROOT / "data" / "chunks.jsonl"

# Module-level lazy singletons
_embedder: OpenAIEmbeddings | None = None
_pinecone_index = None
_bm25_model: BM25Okapi | None = None
_bm25_chunks: list[dict] | None = None


def _get_embedder() -> OpenAIEmbeddings:
    global _embedder
    if _embedder is None:
        _embedder = OpenAIEmbeddings(
            model=config.EMBED_MODEL,
            api_key=config.OPENROUTER_API_KEY,
            base_url=config.OPENROUTER_BASE_URL,
        )
    return _embedder


def _get_index():
    global _pinecone_index
    if _pinecone_index is None:
        pc = Pinecone(api_key=config.PINECONE_API_KEY)
        _pinecone_index = pc.Index(config.PINECONE_INDEX)
    return _pinecone_index


def _get_bm25():
    global _bm25_model, _bm25_chunks
    if _bm25_model is None:
        chunks = []
        with open(CHUNKS_PATH) as f:
            for line in f:
                chunks.append(json.loads(line))
        tokenized = [c["text"].lower().split() for c in chunks]
        _bm25_model = BM25Okapi(tokenized)
        _bm25_chunks = chunks
    return _bm25_model, _bm25_chunks


def dense(q: str, k: int = 10) -> list[dict]:
    vec = _get_embedder().embed_query(q)
    res = _get_index().query(
        vector=vec,
        top_k=k,
        namespace=config.PINECONE_NAMESPACE,
        include_metadata=True,
    )
    return [
        {
            "chunk_id": m.id,
            "score": m.score,
            "url": m.metadata.get("url", ""),
            "title": m.metadata.get("title", ""),
            "section": m.metadata.get("section", ""),
            "topic": m.metadata.get("topic", ""),
            "text": m.metadata.get("text", ""),
        }
        for m in res.matches
    ]


def bm25(q: str, k: int = 10) -> list[dict]:
    model, chunks = _get_bm25()
    tokens = q.lower().split()
    scores = model.get_scores(tokens)
    top_indices = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:k]
    return [
        {
            "chunk_id": chunks[i]["chunk_id"],
            "score": float(scores[i]),
            "url": chunks[i]["url"],
            "title": chunks[i]["title"],
            "section": chunks[i]["section"],
            "topic": chunks[i]["topic"],
            "text": chunks[i]["text"],
        }
        for i in top_indices
    ]


def _rrf(lists: list[list[dict]], rrf_k: int = 60) -> list[dict]:
    scores: dict[str, float] = {}
    items: dict[str, dict] = {}
    for ranked in lists:
        for rank, item in enumerate(ranked):
            cid = item["chunk_id"]
            scores[cid] = scores.get(cid, 0.0) + 1.0 / (rrf_k + rank + 1)
            items[cid] = item
    return [
        dict(items[cid], score=scores[cid])
        for cid in sorted(scores, key=lambda c: scores[c], reverse=True)
    ]


def hybrid(q: str, k: int | None = None) -> list[dict]:
    k = k or config.TOP_K
    return _rrf([dense(q, k=10), bm25(q, k=10)])[:k]
