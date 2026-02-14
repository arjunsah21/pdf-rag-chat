"""Qdrant vector store integration with HuggingFace embeddings."""

import logging
import os
import uuid
from dotenv import load_dotenv
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams, PointStruct
from langchain_huggingface import HuggingFaceEmbeddings

load_dotenv()

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Embeddings — local model, no API key needed
# ---------------------------------------------------------------------------
logger.info("Loading HuggingFace embeddings model: all-MiniLM-L6-v2")
_embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
VECTOR_SIZE = 384  # dimension of all-MiniLM-L6-v2

# ---------------------------------------------------------------------------
# Qdrant client
# ---------------------------------------------------------------------------
logger.info("Connecting to Qdrant at %s", os.getenv("QDRANT_URL"))
_client = QdrantClient(
    url=os.getenv("QDRANT_URL"),
    api_key=os.getenv("QDRANT_API_KEY"),
    timeout=600,  # seconds — avoids write timeouts on large upserts
)


def _ensure_collection(collection_name: str) -> None:
    """Create the collection if it doesn't already exist."""
    collections = [c.name for c in _client.get_collections().collections]
    if collection_name not in collections:
        logger.info("Creating new Qdrant collection: %s (vector_size=%d)", collection_name, VECTOR_SIZE)
        _client.create_collection(
            collection_name=collection_name,
            vectors_config=VectorParams(size=VECTOR_SIZE, distance=Distance.COSINE),
        )
    else:
        logger.debug("Collection already exists: %s", collection_name)


def add_documents(docs: list, collection_name: str) -> int:
    """Embed and upsert documents into Qdrant.

    Args:
        docs: List of LangChain Document objects.
        collection_name: Qdrant collection to store in.

    Returns:
        Number of points upserted.
    """
    _ensure_collection(collection_name)

    logger.info("Embedding %d documents...", len(docs))
    texts = [doc.page_content for doc in docs]
    vectors = _embeddings.embed_documents(texts)
    logger.info("Embedding complete. Upserting to collection: %s", collection_name)

    points = [
        PointStruct(
            id=str(uuid.uuid4()),
            vector=vector,
            payload={
                "page_content": doc.page_content,
                "metadata": doc.metadata,
            },
        )
        for doc, vector in zip(docs, vectors)
    ]

    # Batch upsert in groups of 100
    batch_size = 100
    for i in range(0, len(points), batch_size):
        batch_num = i // batch_size + 1
        batch_end = min(i + batch_size, len(points))
        logger.info("Upserting batch %d (%d-%d of %d points)", batch_num, i + 1, batch_end, len(points))
        _client.upsert(
            collection_name=collection_name,
            points=points[i : i + batch_size],
        )

    logger.info("Successfully upserted %d points to %s", len(points), collection_name)
    return len(points)


def search(query: str, collection_name: str, k: int = 5) -> list[dict]:
    """Similarity search in Qdrant.

    Args:
        query: The search query string.
        collection_name: Qdrant collection to search.
        k: Number of results to return.

    Returns:
        List of dicts with 'page_content', 'metadata', and 'score' keys.
    """
    _ensure_collection(collection_name)

    logger.info("Searching collection '%s' for: '%s' (top_k=%d)", collection_name, query[:100], k)
    query_vector = _embeddings.embed_query(query)

    results = _client.query_points(
        collection_name=collection_name,
        query=query_vector,
        limit=k,
    )

    hits = [
        {
            "page_content": hit.payload["page_content"],
            "metadata": hit.payload.get("metadata", {}),
            "score": hit.score,
        }
        for hit in results.points
    ]
    logger.info("Found %d results (top score: %.4f)", len(hits), hits[0]["score"] if hits else 0.0)
    return hits
