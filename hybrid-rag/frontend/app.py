import requests
import streamlit as st
import os

API_BASE_URL = os.getenv("API_BASE_URL", "http://127.0.0.1:8000")

st.set_page_config(
    page_title="Hybrid RAG Financial Intelligence",
    page_icon="📊",
    layout="wide",
)

st.title("📊 Hybrid RAG Financial Intelligence")
st.caption("Dense (BGE) + BM25 + RRF + Cross-Encoder Reranking over annual financial reports")

# --- Sidebar: Health Check, Settings & Upload ---
with st.sidebar:
    st.header("System Status")
    try:
        health = requests.get(f"{API_BASE_URL}/health", timeout=3)
        if health.status_code == 200:
            info = health.json()
            st.success(f"API Online — Collection: `{info.get('qdrant_collection')}`")
        else:
            st.error(f"API returned {health.status_code}")
    except requests.RequestException:
        st.error("Backend offline. Start Uvicorn on port 8000.")

    st.divider()

    st.header("Retrieval Settings")
    mode = st.selectbox(
        "Retrieval Mode",
        options=["hybrid_rerank", "hybrid", "dense", "bm25"],
        index=0,
        help="Switch pipelines to compare lexical, semantic, fused, and reranked results.",
    )
    top_k = st.slider("Top-K Chunks", min_value=1, max_value=10, value=5)
    candidate_k = st.slider("Candidate-K (per retriever)", min_value=5, max_value=40, value=20)
    abstention_threshold = st.number_input(
        "Abstention Threshold (rerank mode)",
        value=-2.0,
        step=0.5,
        help="If the top Cross-Encoder logit falls below this, the API abstains.",
    )

    st.divider()

    st.header("Upload Financial Report")
    uploaded_file = st.file_uploader("Choose a PDF or TXT file", type=["pdf", "txt"])
    if uploaded_file is not None and st.button("Ingest & Index Document", use_container_width=True):
        with st.spinner(f"Parsing, chunking, and indexing {uploaded_file.name}..."):
            try:
                files = {"file": (uploaded_file.name, uploaded_file.getvalue(), uploaded_file.type)}
                resp = requests.post(f"{API_BASE_URL}/documents", files=files, timeout=300)
                if resp.status_code == 200:
                    data = resp.json()
                    st.success(
                        f"Indexed **{data['filename']}**\n\n"
                        f"- Pages: {data['total_pages']}\n"
                        f"- Chunks: {data['total_chunks']}\n"
                        f"- Doc ID: `{data['document_id']}`"
                    )
                else:
                    st.error(f"Upload failed ({resp.status_code}): {resp.text}")
            except requests.RequestException as exc:
                st.error(f"Request error: {exc}")

# --- Main Area: Query Input & Results ---
query = st.text_input(
    "Ask a question about the indexed financial reports:",
    placeholder="e.g., What was Apple's total net sales for fiscal year 2024?",
)

if st.button("Run Query", type="primary") and query.strip():
    payload = {
        "query": query.strip(),
        "mode": mode,
        "top_k": top_k,
        "candidate_k": candidate_k,
        "abstention_threshold": abstention_threshold,
    }
    with st.spinner(f"Running `{mode}` retrieval..."):
        try:
            resp = requests.post(f"{API_BASE_URL}/query", json=payload, timeout=120)
            if resp.status_code != 200:
                st.error(f"Query failed ({resp.status_code}): {resp.text}")
            else:
                result = resp.json()

                # Latency & Mode Metrics
                col1, col2, col3, col4 = st.columns(4)
                col1.metric("Mode", result["mode"])
                col2.metric("Retrieval Latency", f"{result['retrieval_ms']:.1f} ms")
                col3.metric("Total Latency", f"{result['total_ms']:.1f} ms")
                col4.metric("LLM Used", "Yes" if result["used_llm"] else "Dry-Run")

                st.subheader("Answer")
                if result["abstained"]:
                    st.warning(result["answer"])
                else:
                    st.info(result["answer"])

                # Verifiable Citations
                st.subheader(f"Citations ({len(result['citations'])})")
                if not result["citations"]:
                    st.caption("No citations returned (query abstained).")
                else:
                    for i, cit in enumerate(result["citations"], start=1):
                        st.markdown(
                            f"**[{i}] `{cit['filename']}`** — Page **{cit['page_number']}** | "
                            f"Chunk `{cit['chunk_id']}` | Score: `{cit['score']}`"
                        )

                # Expandable Raw Retrieved Chunks
                st.subheader("Retrieved Chunk Previews")
                for chunk in result["retrieved_chunks"]:
                    label = (
                        f"#{chunk['rank']} | {chunk['filename']} (p.{chunk['page_number']}) "
                        f"| score={chunk['score']:.4f} | {chunk['chunk_id']}"
                    )
                    with st.expander(label):
                        st.write(chunk["text_preview"])
        except requests.RequestException as exc:
            st.error(f"Could not reach backend API: {exc}")