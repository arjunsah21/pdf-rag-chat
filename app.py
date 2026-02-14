"""Streamlit RAG Chat Application — Upload PDFs & Query Over Them."""

import logging
import uuid
import re
import streamlit as st
from pdf_processor import process_pdf
from vector_store import add_documents
from rag_graph import query

# ---------------------------------------------------------------------------
# Logging — with line numbers
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(name)s:%(lineno)d | %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Page config
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="PDF RAG Chat",
    page_icon="📄",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ---------------------------------------------------------------------------
# Session state initialisation
# ---------------------------------------------------------------------------
if "thread_id" not in st.session_state:
    st.session_state.thread_id = str(uuid.uuid4())
if "collection_name" not in st.session_state:
    st.session_state.collection_name = None
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
if "pdf_indexed" not in st.session_state:
    st.session_state.pdf_indexed = False
if "chunk_count" not in st.session_state:
    st.session_state.chunk_count = 0
if "pdf_name" not in st.session_state:
    st.session_state.pdf_name = None

# ---------------------------------------------------------------------------
# Sidebar — PDF upload & stats
# ---------------------------------------------------------------------------
with st.sidebar:
    st.title("📄 PDF RAG Chat")
    st.caption("Upload a PDF and ask questions about it using AI.")

    st.divider()

    # PDF Upload
    st.markdown("### 📤 Upload Document")
    uploaded_file = st.file_uploader(
        "Choose a PDF file",
        type=["pdf"],
        help="Upload a PDF document to index and query over.",
    )

    if uploaded_file is not None and not st.session_state.pdf_indexed:
        if st.button("🚀 Index Document", use_container_width=True, type="primary"):
            with st.spinner("Processing & indexing PDF..."):
                # Create a sanitised collection name from filename
                safe_name = re.sub(r"[^a-zA-Z0-9]", "_", uploaded_file.name.rsplit(".", 1)[0]).lower()
                collection_name = f"rag_{safe_name}"
                logger.info("Indexing PDF: %s → collection: %s", uploaded_file.name, collection_name)

                # Process PDF
                chunks = process_pdf(uploaded_file.read(), uploaded_file.name)
                logger.info("PDF processed into %d chunks", len(chunks))

                # Index into Qdrant
                count = add_documents(chunks, collection_name)
                logger.info("Indexed %d chunks into Qdrant", count)

                # Update state
                st.session_state.collection_name = collection_name
                st.session_state.pdf_indexed = True
                st.session_state.chunk_count = count
                st.session_state.pdf_name = uploaded_file.name
                st.session_state.chat_history = []
                st.session_state.thread_id = str(uuid.uuid4())

            st.success(f"✅ Indexed **{count} chunks** from *{uploaded_file.name}*")
            st.rerun()

    # Show status & stats
    if st.session_state.pdf_indexed:
        st.divider()
        st.subheader("📊 Document Info")
        st.metric("Document", st.session_state.pdf_name)
        st.metric("Chunks Indexed", st.session_state.chunk_count)
        st.metric("Messages", len(st.session_state.chat_history))

        st.divider()

        # New conversation button
        if st.button("🔄 New Conversation", use_container_width=True):
            st.session_state.chat_history = []
            st.session_state.thread_id = str(uuid.uuid4())
            st.rerun()

        # Upload new PDF button
        if st.button("📄 Upload New PDF", use_container_width=True):
            st.session_state.pdf_indexed = False
            st.session_state.collection_name = None
            st.session_state.chat_history = []
            st.session_state.thread_id = str(uuid.uuid4())
            st.session_state.chunk_count = 0
            st.session_state.pdf_name = None
            st.rerun()

# ---------------------------------------------------------------------------
# Main area — Chat interface
# ---------------------------------------------------------------------------

if not st.session_state.pdf_indexed:
    # Landing state
    st.title("PDF RAG Chat")
    st.write("Upload a PDF document in the sidebar, index it, and start asking questions.")
    st.write("Powered by LangGraph memory for contextual follow-up conversations.")

    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown("### 📤 Upload")
        st.caption("Drop your PDF")
    with col2:
        st.markdown("### 🔍 Index")
        st.caption("AI chunks & embeds")
    with col3:
        st.markdown("### 💬 Chat")
        st.caption("Ask anything")

else:
    # Chat header
    st.subheader(f"💬 Chat with {st.session_state.pdf_name}")

    # Display chat history
    for msg in st.session_state.chat_history:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            # Show retrieved chunks expander for assistant messages
            if msg["role"] == "assistant" and msg.get("context"):
                with st.expander("📚 Retrieved Chunks", expanded=False):
                    st.markdown(msg["context"])

    # Chat input
    if user_question := st.chat_input("Ask a question about your PDF..."):
        logger.info("User question: %s", user_question)

        # Add user message
        st.session_state.chat_history.append({"role": "user", "content": user_question})
        with st.chat_message("user"):
            st.markdown(user_question)

        # Generate response
        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                result = query(
                    question=user_question,
                    collection_name=st.session_state.collection_name,
                    thread_id=st.session_state.thread_id,
                )
            answer = result["answer"]
            context = result["context"]
            logger.info("Answer received (%d chars), context (%d chars)", len(answer), len(context))

            st.markdown(answer)

            # Show retrieved chunks in an expander
            with st.expander("📚 Retrieved Chunks", expanded=False):
                st.markdown(context)

        # Add assistant message with context for history
        st.session_state.chat_history.append({
            "role": "assistant",
            "content": answer,
            "context": context,
        })
