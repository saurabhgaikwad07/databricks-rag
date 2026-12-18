import sys
import time
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv

load_dotenv(Path(__file__).parent / ".env")
sys.path.insert(0, str(Path(__file__).parent))

from rag.graph import graph

st.set_page_config(
    page_title="Databricks Docs Assistant",
    page_icon="🧱",
    layout="wide",
)

st.title("🧱 Databricks Lakehouse Docs Assistant")
st.caption("Answers sourced from ~50 official Databricks documentation pages.")

# --- sidebar ---
with st.sidebar:
    st.header("Settings")
    mode = st.radio(
        "Retrieval mode",
        ["hybrid", "dense"],
        index=0,
        help="Hybrid fuses dense vector search with BM25 keyword search using RRF.",
    )
    st.divider()
    st.markdown(
        "**Topics covered**\n"
        "- Delta Lake\n"
        "- Auto Loader & Structured Streaming\n"
        "- Lakeflow / Delta Live Tables\n"
        "- Unity Catalog\n"
        "- Workflows & Jobs\n"
        "- Medallion architecture"
    )
    if st.button("Clear chat"):
        st.session_state.messages = []
        st.rerun()

# --- session state ---
if "messages" not in st.session_state:
    st.session_state.messages = []

# --- render history ---
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg["role"] == "assistant":
            if msg.get("citations"):
                with st.expander(f"📄 Sources ({len(msg['citations'])} chunks used)"):
                    for c in msg["citations"]:
                        section = f" — {c['section']}" if c.get("section") else ""
                        st.markdown(f"**[{c['index']}] {c['title']}**{section}")
                        st.caption(c["url"])
            if msg.get("latency") is not None:
                st.caption(
                    f"⏱ {msg['latency']:.1f}s · mode: {msg.get('mode', '?')}"
                )

# --- input ---
if question := st.chat_input("Ask about Databricks Lakehouse…"):
    with st.chat_message("user"):
        st.markdown(question)
    st.session_state.messages.append({"role": "user", "content": question})

    with st.chat_message("assistant"):
        with st.spinner("Retrieving and generating…"):
            t0 = time.time()
            result = graph.invoke({"question": question, "mode": mode})
            latency = time.time() - t0

        answer = result.get("answer", "")
        citations = result.get("citations", [])

        st.markdown(answer)
        if citations:
            with st.expander(f"📄 Sources ({len(citations)} chunks used)"):
                for c in citations:
                    section = f" — {c['section']}" if c.get("section") else ""
                    st.markdown(f"**[{c['index']}] {c['title']}**{section}")
                    st.caption(c["url"])
        st.caption(f"⏱ {latency:.1f}s · mode: {mode}")

    st.session_state.messages.append(
        {
            "role": "assistant",
            "content": answer,
            "citations": citations,
            "latency": latency,
            "mode": mode,
        }
    )
