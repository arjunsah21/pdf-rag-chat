"""PDF processing module — load and chunk PDFs for RAG."""

import logging
import tempfile
import os
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

logger = logging.getLogger(__name__)


def process_pdf(
    pdf_bytes: bytes,
    filename: str,
    chunk_size: int = 1000,
    chunk_overlap: int = 200,
) -> list:
    """Load a PDF from bytes, split into chunks, and return Documents.

    Args:
        pdf_bytes: Raw PDF file bytes.
        filename: Original filename (used for metadata).
        chunk_size: Max characters per chunk.
        chunk_overlap: Overlap between consecutive chunks.

    Returns:
        List of LangChain Document objects.
    """
    logger.info("Processing PDF: %s (%d bytes)", filename, len(pdf_bytes))

    # Write bytes to a temp file so PyPDFLoader can read it
    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
        tmp.write(pdf_bytes)
        tmp_path = tmp.name

    try:
        loader = PyPDFLoader(tmp_path)
        pages = loader.load()
        logger.info("Loaded %d pages from %s", len(pages), filename)

        # Add source filename to metadata
        for page in pages:
            page.metadata["source"] = filename

        splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            length_function=len,
        )
        chunks = splitter.split_documents(pages)
        logger.info("Split into %d chunks (size=%d, overlap=%d)", len(chunks), chunk_size, chunk_overlap)
        return chunks
    except Exception:
        logger.exception("Failed to process PDF: %s", filename)
        raise
    finally:
        os.unlink(tmp_path)
        logger.debug("Cleaned up temp file: %s", tmp_path)
