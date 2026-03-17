"""
app.py — Streamlit chatbot UI for the Bank Policy RAG system.
Run with: streamlit run app.py
"""

import os
import streamlit as st
from pathlib import Path

# ── Page config ──────────────────────────────────────────────
st.set_page_config(
    page_title="Bank Policy Assistant",
    page_icon="🏦",
    layout="centered"
)

# ── Custom CSS ────────────────────────────────────────────────
st.markdown("""
<style>
    .stChatMessage { border-radius: 12px; }
    .source-box {
        background: #f0f4f8;
        border-left: 3px solid #1a73e8;
        border-radius: 6px;
        padding: 10px 14px;
        margin-top: 8px;
        font-size: 0.85rem;
        color: #444;
    }
    .disclaimer {
        font-size: 0.75rem;
        color: #888;
        text-align: center;
        margin-top: 4px;
    }
</style>
""", unsafe_allow_html=True)

# ── Header ────────────────────────────────────────────────────
st.title("🏦 Bank Policy Assistant")
st.caption("Ask questions about our loan, KYC, account, and other policy documents.")

# ── Check if vector store exists ─────────────────────────────
CHROMA_DIR = "./chroma_db"
if not Path(CHROMA_DIR).exists():
    st.error(
        "**Vector store not found.** "
        "Please run `python ingest.py` first to index your policy documents."
    )
    st.stop()

# ── Load RAG chain (cached so it loads only once) ────────────
@st.cache_resource(show_spinner="Loading policy knowledge base...")
def get_chain():
    try:
        from rag_chain import build_rag_chain
        return build_rag_chain(), None
    except Exception as e:
        return None, str(e)

chain, load_error = get_chain()

if chain is None:
    st.error(f"**Could not load the RAG chain.**{load_error}"
        "Make sure Ollama is running (`ollama serve`) and "
        "`llama3.2` + `nomic-embed-text` are pulled."
    )
    st.stop()

# ── Session state for chat history ───────────────────────────
if "messages" not in st.session_state:
    st.session_state.messages = [
        {
            "role": "assistant",
            "content": "Hello! I'm your Bank Policy Assistant. I can answer questions about our loan policies, KYC requirements, account terms, and more. How can I help you today?",
            "sources": ""
        }
    ]

# ── Sidebar ───────────────────────────────────────────────────
with st.sidebar:
    st.header("ℹ️ About")
    st.markdown("""
    This assistant answers questions using your bank's official policy documents.
    
    **Model:** llama3.2 (local)  
    **Embeddings:** nomic-embed-text  
    **Vector DB:** ChromaDB  
    """)

    st.divider()
    st.subheader("💡 Sample questions")
    sample_questions = [
        "What is the minimum credit score for a personal loan?",
        "What documents are required for KYC?",
        "What are the charges for early loan repayment?",
        "How long does account opening take?",
        "What is the maximum loan tenure?",
    ]
    for q in sample_questions:
        if st.button(q, use_container_width=True, key=q):
            st.session_state.pending_question = q

    st.divider()
    if st.button("🗑️ Clear chat", use_container_width=True):
        st.session_state.messages = [st.session_state.messages[0]]
        st.rerun()

    st.markdown('<p class="disclaimer">Answers are based on indexed policy documents only. Always verify with official bank sources.</p>', unsafe_allow_html=True)

# ── Render chat history ───────────────────────────────────────
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("sources"):
            st.markdown(
                f'<div class="source-box">📚 <strong>Sources</strong><br>{msg["sources"]}</div>',
                unsafe_allow_html=True
            )

# ── Handle input (typed or sidebar button) ───────────────────
user_input = st.chat_input("Ask a question about bank policies...")

# Handle sidebar sample question click
if "pending_question" in st.session_state:
    user_input = st.session_state.pop("pending_question")

if user_input:
    # Show user message
    st.session_state.messages.append({"role": "user", "content": user_input, "sources": ""})
    with st.chat_message("user"):
        st.markdown(user_input)

    # Generate answer
    with st.chat_message("assistant"):
        with st.spinner("Searching policy documents..."):
            try:
                result = chain.invoke(user_input)
                answer = result["result"]
                source_docs = result.get("source_documents", [])

                # Format citations
                from rag_chain import format_sources
                sources_text = format_sources(source_docs)

                st.markdown(answer)
                if sources_text:
                    st.markdown(
                        f'<div class="source-box">📚 <strong>Sources</strong><br>{sources_text}</div>',
                        unsafe_allow_html=True
                    )

                st.session_state.messages.append({
                    "role": "assistant",
                    "content": answer,
                    "sources": sources_text
                })

            except Exception as e:
                error_msg = f"⚠️ Error generating response: {str(e)}\n\nMake sure Ollama is running with `ollama serve`."
                st.error(error_msg)
                st.session_state.messages.append({
                    "role": "assistant",
                    "content": error_msg,
                    "sources": ""
                })