---
title: CG Legal RAG
emoji: ⚖️
colorFrom: blue
colorTo: green
sdk: gradio
sdk_version: 5.49.1
app_file: app_gradio.py
pinned: false
---

# ⚖️ CG Legal RAG

**Live Demo:** [huggingface.co/spaces/Muzzammil55/cg-legal-rag](https://huggingface.co/spaces/Muzzammil55/cg-legal-rag)

A legal research assistant for Indian Central Law and Chhattisgarh State Law. The system supports standard Q&A with citations and a reasoning mode that extracts legal issues from a fact pattern to simulate courtroom arguments.

Pipeline: Data Ingestion → Semantic Chunking → Embeddings → Hybrid Retrieval → Corrective RAG → LLM Generation → N-Gram Verification → Docker Deployment.

---

## Architecture & Features

*   **Hybrid Retrieval:** Combines BM25 (sparse) and MiniLM-L6 (dense) via Reciprocal Rank Fusion (RRF).
*   **Stratified Reranking:** Uses a Cross-Encoder (ms-marco-MiniLM-L-6-v2) and enforces a 50/50 split between Bare Acts and High Court Judgments to provide statutory and case-law context.
*   **Corrective RAG (CRAG):** In reasoning mode, if the initial multi-query retrieval misses the core penal code (e.g., failing to retrieve BNS/IPC sections for a theft fact pattern), the system triggers a secondary search to fill the semantic gap.
*   **Graceful Fallback:** If the LLM determines the answer is not in the context, it returns a strict "Not found" response. The backend then extracts the top retrieved sections and presents them as "Related Provisions" to maintain utility without hallucinating.
*   **Quote Verification:** Uses a ratio-based N-gram overlap check to verify that quotes returned by the LLM actually exist in the retrieved text.

---

## System Pipeline

    User Query
        │
        ▼
    [ Query Analysis & Multi-Query Expansion ]
        │
        ▼
    [ Hybrid Retrieval ]
        │ • BM25 + ChromaDB (MiniLM-L6)
        │ • Reciprocal Rank Fusion (RRF)
        ▼
    [ Corrective RAG (CRAG) Check ]
        │ • Verify presence of core penal code
        │ • Trigger secondary search if missing
        ▼
    [ Stratified Reranking ]
        │ • Cross-Encoder scoring
        │ • 50/50 split (Acts / Judgments)
        ▼
    [ LLM Generation & Guardrails ]
        │ • Strict context-only prompt
        │ • N-Gram Quote Verification
        ▼
    Cited answer + retrieved chunks

---

## Corpus & Data

| Category | Count |
|----------|-------|
| Central Acts | 42 |
| Chhattisgarh Acts | 22 |
| CG High Court Judgments | 2,576 |
| **Total documents** | **2,640** |
| **Total indexed chunks** | **30,234** |

*The database (ChromaDB) is versioned via Git LFS and copied to `/tmp` on Hugging Face startup to avoid rebuilding embeddings on cold starts.*

---

## Evaluation Metrics

*Evaluated on a set of 58 strict bare-act matching questions. The 50/50 stratified split intentionally retrieves judgments, which lowers strict bare-act recall.*

| Metric | Value |
|--------|-------|
| Recall@1 | 0.310 |
| Recall@3 | 0.397 |
| Recall@5 | 0.397 |
| Recall@10 | 0.466 |
| MRR | 0.358 |
| Not-Found Guardrail | 3/3 PASS |

---

## Stack

| Layer | Tool |
|-------|------|
| PDF Extraction | PyMuPDF |
| Chunking | Custom Python (Sections/Paragraphs) |
| Embeddings | sentence-transformers/all-MiniLM-L6-v2 |
| Vector Store | ChromaDB (cosine) |
| Sparse Retrieval | rank_bm25 (Porter stemming) |
| Reranking | cross-encoder/ms-marco-MiniLM-L-6-v2 |
| LLM | Groq (openai/gpt-oss-120b) |
| API | FastAPI + Pydantic |
| UI | Gradio |
| Deployment | Hugging Face Spaces + Docker |

---

## Technical Notes

*   **Chunking Limits:** Long statutes (e.g., Section 11 of the CG Rent Control Act) are split into overlapping chunks with `(Part X)` metadata to prevent truncation by the embedding model's 256-token limit.
*   **Metadata Handling:** The pipeline dynamically assigns `[Section]`, `[Article]`, or `[Para]` labels based on the document type, preventing mislabeling of judgments or constitutional articles.
*   **Noise Filtering:** The chunker includes monotonic checks and length filters to drop table-of-contents entries and footnotes that often get mistaken for statutory text.

---

## Running Locally

    # Install dependencies
    pip install -r requirements.txt

    # Set up environment variables
    cp .env.example .env
    # Add GROQ_API_KEY to the .env file

    # Build the database (optional if ChromaDB is cached)
    python src/ingestion/extract_pdf.py
    python src/chunking/chunker.py
    python src/embeddings/embed.py

    # Run the UI
    python app_gradio.py

### Docker

    docker compose build
    docker compose up

---

## Limitations

*   **Table Extraction:** Penalty amounts in schedule tables (e.g., DPDP Act fines) are often parsed as noise by the text chunker. Table-specific extraction (e.g., `pdfplumber`) is required for accurate retrieval of tabular data.
*   **Layman Acronyms:** Pure neural retrieval struggles with acronyms not present in the bare act text (e.g., "FIR" vs. "Information in cognizable cases"). An LLM query-expansion layer would address this.
*   **Corpus Size:** The judgment corpus is a 2,576-document sample, not the complete Indian Kanoon archive.

---

## License
MIT