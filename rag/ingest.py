"""
Ingest pipeline: fetch → clean → chunk → embed → upsert to Pinecone.
Run: python -m rag.ingest
"""
import json
import hashlib
import time
from pathlib import Path

import yaml
import trafilatura
from langchain_text_splitters import MarkdownHeaderTextSplitter, RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
from pinecone import Pinecone, ServerlessSpec

import config

ROOT = Path(__file__).parent.parent
CHUNKS_PATH = ROOT / "data" / "chunks.jsonl"
URLS_PATH = ROOT / "data" / "urls.yaml"

HEADERS_TO_SPLIT_ON = [("#", "h1"), ("##", "h2"), ("###", "h3")]


def fetch_markdown(url: str) -> str:
    html = trafilatura.fetch_url(url)
    if not html:
        raise ValueError(f"fetch_url returned nothing for {url}")
    text = trafilatura.extract(
        html,
        output_format="markdown",
        include_formatting=True,
        include_tables=True,
        no_fallback=False,
    )
    if not text:
        raise ValueError(f"trafilatura extracted empty content from {url}")
    return text


def _has_unclosed_fence(text: str) -> bool:
    return text.count("```") % 2 != 0


def chunk_document(md: str, url: str, title: str, topic: str) -> list[dict]:
    header_splitter = MarkdownHeaderTextSplitter(
        headers_to_split_on=HEADERS_TO_SPLIT_ON,
        strip_headers=False,
    )
    char_splitter = RecursiveCharacterTextSplitter.from_tiktoken_encoder(
        encoding_name="cl100k_base",
        chunk_size=config.CHUNK_SIZE,
        chunk_overlap=config.CHUNK_OVERLAP,
        separators=["\n\n", "\n", ". ", " ", ""],
    )

    sections = header_splitter.split_text(md)

    chunks = []
    for sec in sections:
        section_heading = (
            sec.metadata.get("h3")
            or sec.metadata.get("h2")
            or sec.metadata.get("h1")
            or ""
        )
        pieces = char_splitter.split_text(sec.page_content)

        # Merge any chunk that has an unclosed code fence with the next chunk.
        repaired: list[str] = []
        i = 0
        while i < len(pieces):
            chunk = pieces[i]
            if _has_unclosed_fence(chunk) and i + 1 < len(pieces):
                chunk = chunk + "\n" + pieces[i + 1]
                i += 2
            else:
                i += 1
            repaired.append(chunk)

        for j, text in enumerate(repaired):
            text = text.strip()
            if not text:
                continue
            chunk_id = hashlib.sha256(
                f"{url}::{section_heading}::{j}".encode()
            ).hexdigest()[:16]
            chunks.append(
                {
                    "chunk_id": chunk_id,
                    "url": url,
                    "title": title,
                    "section": section_heading,
                    "topic": topic,
                    "text": text,
                }
            )
    return chunks


def ensure_index(pc: Pinecone):
    existing = [i.name for i in pc.list_indexes()]
    if config.PINECONE_INDEX not in existing:
        print(f"Creating Pinecone index '{config.PINECONE_INDEX}' (dim={config.EMBED_DIM}) ...")
        pc.create_index(
            name=config.PINECONE_INDEX,
            dimension=config.EMBED_DIM,
            metric="cosine",
            spec=ServerlessSpec(cloud=config.PINECONE_CLOUD, region=config.PINECONE_REGION),
        )
        for _ in range(60):
            desc = pc.describe_index(config.PINECONE_INDEX)
            if getattr(desc.status, "ready", None) or desc.status.get("ready", False):
                break
            time.sleep(2)
    return pc.Index(config.PINECONE_INDEX)


def embed_and_upsert(index, chunks: list[dict], embedder: OpenAIEmbeddings):
    batch_size = 100
    for start in range(0, len(chunks), batch_size):
        batch = chunks[start : start + batch_size]
        vectors = embedder.embed_documents([c["text"] for c in batch])
        records = [
            {
                "id": c["chunk_id"],
                "values": v,
                "metadata": {
                    "url": c["url"],
                    "title": c["title"],
                    "section": c["section"],
                    "topic": c["topic"],
                    "text": c["text"][:1000],
                },
            }
            for c, v in zip(batch, vectors)
        ]
        index.upsert(vectors=records, namespace=config.PINECONE_NAMESPACE)
        print(f"  upserted {start + len(batch)}/{len(chunks)}")
        time.sleep(0.3)


def main():
    with open(URLS_PATH) as f:
        url_data = yaml.safe_load(f)

    embedder = OpenAIEmbeddings(
        model=config.EMBED_MODEL,
        api_key=config.OPENROUTER_API_KEY,
        base_url=config.OPENROUTER_BASE_URL,
    )
    pc = Pinecone(api_key=config.PINECONE_API_KEY)
    index = ensure_index(pc)

    all_chunks: list[dict] = []
    for topic, pages in url_data.items():
        for page in pages:
            url, title = page["url"], page["title"]
            print(f"Fetching {url}")
            try:
                md = fetch_markdown(url)
                chunks = chunk_document(md, url, title, topic)
                all_chunks.extend(chunks)
                print(f"  → {len(chunks)} chunks")
            except Exception as exc:
                print(f"  SKIP: {exc}")

    with open(CHUNKS_PATH, "w") as f:
        for c in all_chunks:
            f.write(json.dumps(c) + "\n")
    print(f"\nWrote {len(all_chunks)} chunks to {CHUNKS_PATH}")

    print(f"\nEmbedding and upserting to '{config.PINECONE_INDEX}' ...")
    embed_and_upsert(index, all_chunks, embedder)

    stats = index.describe_index_stats()
    ns = stats.namespaces.get(config.PINECONE_NAMESPACE, {})
    count = getattr(ns, "vector_count", None) or ns.get("vector_count", "?")
    print(f"\nDone. Namespace '{config.PINECONE_NAMESPACE}' vector count: {count}")


if __name__ == "__main__":
    main()
