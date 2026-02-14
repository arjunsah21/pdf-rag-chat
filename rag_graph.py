"""LangGraph RAG pipeline with stateful memory."""

import logging
import os
from typing import TypedDict, Annotated
from dotenv import load_dotenv

from langchain_groq import ChatGroq
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langgraph.checkpoint.memory import MemorySaver

import vector_store

load_dotenv()

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# LLM
# ---------------------------------------------------------------------------
logger.info("Initializing ChatGroq with model: %s", os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile"))
llm = ChatGroq(
    api_key=os.getenv("GROQ_API_KEY"),
    model=os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile"),
    temperature=0.3,
)

# ---------------------------------------------------------------------------
# State
# ---------------------------------------------------------------------------


class RAGState(TypedDict):
    """State that flows through the graph."""

    messages: Annotated[list, add_messages]
    context: str
    question: str
    collection_name: str


# ---------------------------------------------------------------------------
# Nodes
# ---------------------------------------------------------------------------

SYSTEM_PROMPT = """You are a helpful assistant that answers questions based on the provided context from uploaded PDF documents.

Rules:
- Answer ONLY based on the provided context. If the context doesn't contain enough information, say so clearly.
- Be concise and accurate.
- If the user asks a follow-up question, use the conversation history for context.
- Cite the source page numbers when available.

Context:
{context}"""


def retrieve(state: RAGState) -> dict:
    """Retrieve relevant documents from Qdrant."""
    question = state["question"]
    collection_name = state["collection_name"]

    logger.info("Retrieving documents for question: '%s'", question[:100])
    results = vector_store.search(query=question, collection_name=collection_name, k=5)

    # Format context from results
    context_parts = []
    for i, doc in enumerate(results, 1):
        source = doc["metadata"].get("source", "Unknown")
        page = doc["metadata"].get("page", "?")
        context_parts.append(
            f"[{i}] (Source: {source}, Page: {page})\n{doc['page_content']}"
        )
        logger.debug("Chunk %d: source=%s, page=%s, score=%.4f", i, source, page, doc["score"])

    context = "\n\n---\n\n".join(context_parts) if context_parts else "No relevant documents found."
    logger.info("Retrieved %d chunks, total context length: %d chars", len(results), len(context))

    return {"context": context}


def generate(state: RAGState) -> dict:
    """Generate response using the LLM with retrieved context."""
    context = state["context"]
    question = state["question"]
    messages = state.get("messages", [])

    logger.info("Generating response for: '%s' (history: %d messages)", question[:100], len(messages))

    system_msg = SystemMessage(content=SYSTEM_PROMPT.format(context=context))

    # Build message list: system + history + current question
    llm_messages = [system_msg] + list(messages) + [HumanMessage(content=question)]

    response = llm.invoke(llm_messages)
    logger.info("LLM response generated (%d chars)", len(response.content))

    return {
        "messages": [HumanMessage(content=question), response],
    }


# ---------------------------------------------------------------------------
# Graph
# ---------------------------------------------------------------------------

def build_graph(checkpointer=None):
    """Build and compile the RAG graph."""
    logger.info("Building RAG graph...")
    workflow = StateGraph(RAGState)

    workflow.add_node("retrieve", retrieve)
    workflow.add_node("generate", generate)

    workflow.add_edge(START, "retrieve")
    workflow.add_edge("retrieve", "generate")
    workflow.add_edge("generate", END)

    graph = workflow.compile(checkpointer=checkpointer)

    logger.info("RAG graph compiled successfully (nodes: retrieve → generate, checkpointer=%s)",
                type(checkpointer).__name__ if checkpointer else "None")
    return graph


# Exported for langgraph dev (no checkpointer — the platform provides its own)
rag_graph = build_graph()

# Internal graph with MemorySaver for Streamlit use
_rag_graph_with_memory = build_graph(checkpointer=MemorySaver())


def query(question: str, collection_name: str, thread_id: str) -> dict:
    """Run a RAG query and return the answer with retrieved chunks.

    Args:
        question: User's question.
        collection_name: Qdrant collection to search.
        thread_id: Unique conversation thread ID for memory.

    Returns:
        Dict with 'answer' (str) and 'context' (str) keys.
    """
    logger.info("=== RAG Query === thread=%s, collection=%s", thread_id, collection_name)
    logger.info("Question: %s", question)

    config = {"configurable": {"thread_id": thread_id}}

    result = _rag_graph_with_memory.invoke(
        {
            "question": question,
            "collection_name": collection_name,
        },
        config=config,
    )

    # The last message should be the AI response
    ai_messages = [m for m in result["messages"] if isinstance(m, AIMessage)]
    answer = ai_messages[-1].content if ai_messages else "Sorry, I couldn't generate a response."
    context = result.get("context", "")

    logger.info("Answer generated (%d chars), context (%d chars)", len(answer), len(context))
    return {"answer": answer, "context": context}
