# 📄 PDF RAG Chat

A **Retrieval-Augmented Generation (RAG)** chatbot that lets you upload PDF documents, index them into a vector database, and ask natural language questions — with conversational memory for context-aware follow-ups.

Built with **Streamlit**, **LangGraph**, **Qdrant**, and **Groq**.

---

## Table of Contents

- [What is RAG?](#what-is-rag)
- [Architecture](#architecture)
- [Retrieval Strategy](#retrieval-strategy)
- [Tech Stack](#tech-stack)
- [Project Structure](#project-structure)
- [Setup & Installation](#setup--installation)
- [Running the App](#running-the-app)
- [How It Works — Step by Step](#how-it-works--step-by-step)
- [LangGraph Studio (Optional)](#langgraph-studio-optional)

---

## What is RAG?

**Retrieval-Augmented Generation (RAG)** is a technique that enhances Large Language Models (LLMs) by grounding their responses in external knowledge. Instead of relying solely on an LLM's training data (which may be outdated or lack domain-specific knowledge), RAG retrieves relevant information from a knowledge base at query time and feeds it into the LLM as context.

### The RAG Pipeline

```
User Question
     │
     ▼
┌─────────────┐     ┌──────────────┐     ┌─────────────┐
│  Embed the  │────▶│  Search the  │────▶│  Return Top  │
│  Question   │     │  Vector DB   │     │  K Results   │
└─────────────┘     └──────────────┘     └──────┬──────┘
                                                │
     ┌──────────────────────────────────────────┘
     ▼
┌─────────────────────────────────────────┐
│  LLM receives:                          │
│  • System prompt with instructions      │
│  • Retrieved context chunks             │
│  • Conversation history (memory)        │
│  • User's current question              │
└────────────────┬────────────────────────┘
                 │
                 ▼
          Grounded Answer
    (cites sources & page numbers)
```

### Why RAG over Fine-Tuning?

| Aspect | RAG | Fine-Tuning |
|--------|-----|-------------|
| **Data freshness** | Always uses latest documents | Frozen at training time |
| **Cost** | No training cost | Expensive GPU training |
| **Transparency** | Can show source chunks | Black-box answers |
| **Domain switching** | Swap the document, done | Retrain the model |
| **Hallucination** | Reduced — grounded in context | Still possible |

---

## Architecture

```mermaid
graph TB
    subgraph "Streamlit UI (app.py)"
        A[PDF Upload] --> B[Index Button]
        C[Chat Input] --> D[Send Question]
    end

    subgraph "PDF Processing (pdf_processor.py)"
        B --> E[PyPDFLoader]
        E --> F[RecursiveCharacterTextSplitter]
        F --> G["Chunks (1000 chars, 200 overlap)"]
    end

    subgraph "Vector Store (vector_store.py)"
        G --> H[HuggingFace Embeddings]
        H --> I["all-MiniLM-L6-v2 (384 dim)"]
        I --> J[Qdrant Cloud Upsert]
    end

    subgraph "Qdrant Cloud"
        K[(Vector Collection)]
    end
    J --> K

    subgraph "LangGraph RAG Pipeline (rag_graph.py)"
        D --> L[Retrieve Node]
        L --> M[Similarity Search]
        M --> K
        K --> N[Top 5 Chunks]
        N --> O[Generate Node]
        O --> P[Groq LLM]
        P --> Q[AI Response]
    end

    subgraph "Memory"
        R[MemorySaver]
        O <--> R
    end

    Q --> S[Display Answer + Chunks Expander]
```

### Data Flow — Indexing

```mermaid
sequenceDiagram
    participant U as User
    participant ST as Streamlit
    participant PP as pdf_processor
    participant VS as vector_store
    participant Q as Qdrant Cloud

    U->>ST: Upload PDF
    U->>ST: Click "Index Document"
    ST->>PP: process_pdf(bytes, filename)
    PP->>PP: PyPDFLoader → pages
    PP->>PP: RecursiveCharacterTextSplitter → chunks
    PP-->>ST: List[Document]
    ST->>VS: add_documents(docs, collection)
    VS->>VS: HuggingFace embed_documents()
    VS->>Q: Batch upsert (100 points/batch)
    Q-->>VS: 200 OK
    VS-->>ST: count
    ST-->>U: "✅ Indexed N chunks"
```

### Data Flow — Querying

```mermaid
sequenceDiagram
    participant U as User
    participant ST as Streamlit
    participant RG as rag_graph
    participant VS as vector_store
    participant Q as Qdrant Cloud
    participant LLM as Groq LLM

    U->>ST: "Tell me about Newton's third law"
    ST->>RG: query(question, collection, thread_id)
    RG->>RG: [Retrieve Node]
    RG->>VS: search(query, collection, k=5)
    VS->>VS: embed_query()
    VS->>Q: query_points()
    Q-->>VS: Top 5 results + scores
    VS-->>RG: chunks with metadata
    RG->>RG: [Generate Node]
    RG->>LLM: system_prompt + context + history + question
    LLM-->>RG: AI response
    RG-->>ST: {answer, context}
    ST-->>U: Display answer + "📚 Retrieved Chunks" expander
```

---

## Retrieval Strategy

This project uses **Dense Retrieval** with **Cosine Similarity** — here's exactly what happens under the hood:

### 1. Embedding Model — `all-MiniLM-L6-v2`

| Property | Value |
|----------|-------|
| **Model** | `sentence-transformers/all-MiniLM-L6-v2` |
| **Vector Dimensions** | 384 |
| **Max Sequence Length** | 256 tokens |
| **Runs on** | Locally (CPU/MPS) — no API key needed |
| **Training** | Trained on 1B+ sentence pairs |
| **Use case** | General-purpose semantic similarity |

This is a **bi-encoder** model: it encodes the query and documents independently into dense vectors in the same embedding space. Documents that are semantically similar to the query end up close together in this space.

### 2. Vector Database — Qdrant Cloud

- **Distance Metric**: Cosine Similarity (normalized dot product)
- **Index Type**: HNSW (Hierarchical Navigable Small World) — Qdrant's default
- **HNSW Properties**: Approximate nearest neighbor search with ~95%+ recall at sub-millisecond latency
- Each PDF gets its own **collection** (named `rag_<sanitized_filename>`)

### 3. Chunking Strategy — `RecursiveCharacterTextSplitter`

```
chunk_size = 1000 characters
chunk_overlap = 200 characters
```

**Why recursive?** It tries to split on these separators in order:
1. `\n\n` (paragraph breaks)
2. `\n` (line breaks)
3. ` ` (spaces)
4. `""` (character-level, last resort)

This preserves semantic coherence — paragraphs stay together when possible.

**Why 200-char overlap?** Ensures that information at chunk boundaries isn't lost. If a key sentence spans two chunks, the overlap means it appears fully in at least one.

### 4. Search — Top-K Similarity

- Query is embedded with the same `all-MiniLM-L6-v2` model
- Qdrant finds the **top 5** most similar chunks by cosine distance
- Results include similarity scores and source metadata (filename, page number)

### 5. Context Assembly

Retrieved chunks are formatted as:

```
[1] (Source: physics.pdf, Page: 42)
<chunk text here>

---

[2] (Source: physics.pdf, Page: 43)
<chunk text here>

...
```

This formatted context is injected into the LLM system prompt.

### Types of Retrieval (for reference)

| Method | Used Here? | Description |
|--------|:----------:|-------------|
| **Dense Retrieval** | ✅ | Embed query + docs, cosine similarity |
| **Sparse Retrieval (BM25)** | ❌ | Keyword/TF-IDF based, no embeddings |
| **Hybrid Retrieval** | ❌ | Combines dense + sparse scores |
| **Re-ranking** | ❌ | Cross-encoder re-scores top results |
| **Multi-Query** | ❌ | Generate multiple query variants |
| **HyDE** | ❌ | Generate hypothetical answer, embed that |

---

## Tech Stack

| Component | Technology | Purpose |
|-----------|------------|---------|
| **UI** | Streamlit | Upload PDFs, chat interface |
| **LLM** | Groq (Llama 3.3 70B) | Answer generation |
| **Embeddings** | HuggingFace `all-MiniLM-L6-v2` | Local, free vector embeddings |
| **Vector DB** | Qdrant Cloud | Store & search document vectors |
| **Orchestration** | LangGraph | Stateful RAG pipeline with memory |
| **Memory** | LangGraph MemorySaver | Per-session conversation history |
| **PDF Parsing** | PyPDF | Extract text from PDF pages |
| **Chunking** | LangChain RecursiveCharacterTextSplitter | Split docs into searchable chunks |
| **Package Manager** | uv | Fast Python dependency management |

---

## Project Structure

```
qdrant/
├── app.py                 # Streamlit UI — upload + chat
├── pdf_processor.py       # PDF loading & chunking
├── vector_store.py        # Qdrant + HuggingFace embeddings
├── rag_graph.py           # LangGraph RAG pipeline (retrieve → generate)
├── langgraph.json         # LangGraph Studio dev server config
├── .env                   # API keys (git-ignored)
├── .env.example           # Template for .env
├── pyproject.toml         # Dependencies
├── uv.lock                # Locked dependencies
└── .python-version        # Python 3.11.11
```

---

## Setup & Installation

### Prerequisites

- **Python 3.11+** (managed via pyenv or similar)
- **uv** package manager ([install guide](https://docs.astral.sh/uv/getting-started/installation/))
- **Qdrant Cloud** account ([free tier](https://cloud.qdrant.io/))
- **Groq API key** ([free tier](https://console.groq.com/keys))

### Step 1: Clone & Enter Project

```bash
git clone <your-repo-url>
cd qdrant
```

### Step 2: Set Up Environment

```bash
# Create .env from template
cp .env.example .env
```

Edit `.env` with your credentials:

```env
GROQ_API_KEY=gsk_your_actual_api_key_here
GROQ_MODEL=llama-3.3-70b-versatile

QDRANT_URL=https://your-cluster-id.region.aws.cloud.qdrant.io:6333
QDRANT_API_KEY=your_qdrant_api_key_here
```

### Step 3: Install Dependencies

```bash
uv sync
```

This installs all dependencies including:
- `streamlit` — UI framework
- `langchain`, `langchain-groq`, `langchain-huggingface` — LLM orchestration
- `langgraph` — stateful graph with memory
- `qdrant-client` — vector database client
- `sentence-transformers` — local embedding model
- `pypdf` — PDF text extraction

---

## Running the App

### Streamlit UI (primary)

```bash
uv run streamlit run app.py
```

Opens at `http://localhost:8501`. Then:

1. **Upload** a PDF in the sidebar
2. **Click** "🚀 Index Document" — wait for chunking + embedding + upsert
3. **Ask** questions in the chat input
4. **Expand** "📚 Retrieved Chunks" below each answer to see the source context

### Watch the logs

All modules emit structured logs with **module name + line number**:

```
23:57:59 | INFO     | rag_graph:65 | Retrieving documents for question: 'tell me about newtons third law'
23:58:00 | INFO     | vector_store:103 | Searching collection 'rag_fundamentals_of_physics' for: '...' (top_k=5)
23:58:00 | INFO     | vector_store:120 | Found 5 results (top score: 0.6449)
23:58:01 | INFO     | rag_graph:98 | LLM response generated (875 chars)
```

---

## LangGraph Studio (Optional)

You can also run the RAG graph in LangGraph's visual dev environment:

```bash
uv run langgraph dev
```

- **API**: `http://127.0.0.1:2024`
- **Studio UI**: Opens automatically at `https://smith.langchain.com/studio/`
- **API Docs**: `http://127.0.0.1:2024/docs`

> **Note**: LangGraph Studio provides its own persistence, so the graph is exported without a checkpointer. The Streamlit app uses its own `MemorySaver` internally.

---

## How It Works — Step by Step

### 1. PDF Upload & Indexing

```python
# pdf_processor.py
PyPDFLoader(file)           # Extract text from each page
RecursiveCharacterTextSplitter(
    chunk_size=1000,         # ~1 paragraph per chunk
    chunk_overlap=200        # overlap preserves context at boundaries
)
```

### 2. Embedding & Storage

```python
# vector_store.py
HuggingFaceEmbeddings("all-MiniLM-L6-v2")   # 384-dim vectors, runs locally
QdrantClient.upsert(points, batch_size=100)  # batch upload to cloud
```

### 3. Query → Retrieve → Generate (LangGraph)

```python
# rag_graph.py — the graph has two nodes:

# Node 1: RETRIEVE
def retrieve(state):
    results = vector_store.search(query, collection, k=5)
    return {"context": formatted_chunks}

# Node 2: GENERATE
def generate(state):
    response = llm.invoke([system_prompt + context + history + question])
    return {"messages": [question, response]}
```

The graph is compiled with `MemorySaver`, which means each `thread_id` maintains its own conversation history. Follow-up questions like "tell me more" or "what about the second law?" work because the LLM sees previous Q&A pairs.

### 4. Display

The Streamlit app shows:
- The AI's answer
- A collapsible **"📚 Retrieved Chunks"** expander with the raw context that was fed to the LLM — full transparency into what the model saw

---

## License

MIT
