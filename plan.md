# COEP Tech Information Retrieval RAG System - Project Plan and Analysis

This document provides a comprehensive analysis of the current RAG (Retrieval-Augmented Generation) prototype for the College of Engineering, Pune (COEP) information retrieval system. It outlines the current architecture, identifies critical issues and bottlenecks, and proposes a strategic plan for development and system stability.

## 1. System Overview & Architecture

The current repository (`RAG_Prototype_2`) implements a hybrid RAG system designed to crawl, process, and query institutional data from the COEP Tech website and its associated assets (PDFs, DOCX, etc.).

**The pipeline is broken down into four main phases:**
1. **Web Crawl Phase:** Uses `crawl4ai` to asynchronously scrape the WordPress site map and extract Markdown content.
2. **Data Cleaning & Enrichment Phase:** Cleans the scraped data, deduplicates content, extracts document links, downloads the files, and appends extracted text (using OCR and parsers) back to the markdown files.
3. **Chunking & Embedding Phase:** Splits the cleaned text and asset blocks into chunks, embeds them using `sentence-transformers/all-MiniLM-L6-v2`, and stores them in a FAISS vector index.
4. **Application & Retrieval Phase:** A Streamlit UI (`app/streamlit_app.py`) that executes user queries through a multi-stage retrieval pipeline:
   - **HyDE (Hypothetical Document Embeddings):** Expands the query using an LLM.
   - **Dense Retrieval:** FAISS vector search.
   - **Sparse Retrieval:** BM25 keyword search.
   - **RRF (Reciprocal Rank Fusion):** Merges dense and sparse results.
   - **Cross-Encoder Reranking:** Reranks the fused candidates for higher relevance.
   - **Generation:** Feeds the top context to a Groq-hosted LLM to generate the final answer.

---

## 2. Identified Problems and Vulnerabilities

A thorough analysis of the codebase reveals several critical flaws, architectural bottlenecks, and security issues that need to be addressed for the system to be reliable and scalable.

### A. Data Crawling and Cleaning Issues
* **Destructive Trimming (Stage 01-04):** The early cleaning scripts (`stage01` to `stage04`) perform in-place, destructive operations. Specifically, `stage01_trim_crawled_output_files.py` blindly truncates the first 665 lines of every file. Any file shorter than 710 lines is completely erased. This destroys metadata (like the source URL) and ruins the dataset.
* **Missing Stage 05:** There is a missing script in the pipeline sequence. Stage 06 expects a combined text file that is never generated, causing it to crash with a `FileNotFoundError`.
* **Fragile Regex/Hardcoding:** Scripts heavily rely on exact string matches and hardcoded numbers (e.g., matching exactly 2 spaces in Gymkhana breadcrumbs or specific image URLs). Any change in the website's layout breaks the pipeline.
* **Redundant Files:** The pipeline creates tens of thousands of tiny individual text/metadata files during chunking (`01_chunk_crawled_output.py`), causing massive I/O bottlenecks and filesystem bloat.

### B. Application Runtime Bugs (`streamlit_app.py`)
* **Fatal Start-up Crash:** If `GROQ_API_KEY` is missing from the `.env` file, the app assigns `None` to `os.environ`, crashing immediately with a `TypeError`.
* **Invalid LLM Model String:** The LLM is configured to use `"openai/gpt-oss-120b"` via the `groq` provider. This model does not exist on Groq, which will cause API failures when generating answers.
* **Severe UI/UX Glitch:** The Streamlit spinner for "Generating answer..." wraps synchronous UI rendering *after* the blocking LLM call has already finished. Users stare at a frozen screen while waiting, followed by a momentary flash of the spinner.
* **Memory Exhaustion (BM25):** The BM25 sparse index is built in-memory on application startup by iterating over ~150,000 chunks. This takes 30-90+ seconds and consumes gigabytes of RAM. Because it's stored in `st.session_state`, every new user session duplicates this massive index in memory, guaranteeing server OOM (Out of Memory) crashes under load.
* **Private API Usage:** The app relies on LangChain's internal private attribute `vectorstore.docstore._dict`. This is brittle and will break upon library updates.

### C. Pipeline Conflicts & Security
* **Divergent Chunking Pipelines:** There are two competing chunking/embedding pipelines. The primary pipeline uses `all-MiniLM-L6-v2` (384 dimensions) with LangChain, while a legacy pipeline (`build_faiss_index.py`) uses `all-mpnet-base-v2` (768 dimensions) with native FAISS. Running the legacy script overwrites the index with incompatible formats, instantly breaking the app.
* **Deserialization Vulnerability:** The Streamlit app loads the FAISS index with `allow_dangerous_deserialization=True` (loading a raw `.pkl` file). This is a major security risk that permits arbitrary code execution if the pickle file is tampered with.
* **Python Environment Issue:** `.python-version` targets Python 3.14, an unstable pre-release that lacks compiled binary wheels for essential packages like PyTorch and FAISS on Windows, breaking dependency installation.

---

## 3. Development Roadmap and Action Plan

To stabilize and evolve the RAG prototype into a robust application, the following actions should be taken in order of priority:

### Phase 1: Critical Application Fixes (Immediate)
1. **Fix API Key Handling:** Add graceful error handling for missing `.env` variables instead of crashing.
2. **Update LLM Model:** Change the Groq model string to a valid, supported model (e.g., `llama-3.3-70b-versatile`).
3. **Fix UI Spinner Bug:** Move the blocking `answer_chain.invoke()` call *inside* the `with st.spinner():` block to provide proper loading feedback.
4. **Offline BM25 Indexing:** Remove the in-memory BM25 build from `streamlit_app.py`. The BM25 index should be pre-calculated during the offline pipeline phase (e.g., saved as a pickle or SQLite FTS5 db) and loaded efficiently at runtime via `@st.cache_resource` to prevent memory exhaustion and long startup times.

### Phase 2: Pipeline Cleanup & Stabilization
1. **Remove Destructive Scripts:** Delete or archive the fragile and destructive legacy cleaning scripts (`stage01` through `stage04`).
2. **Standardize Execution Flow:** Make `stage07_smart_cleanup.py` the definitive step immediately following the raw crawl (`stage00`). It is much more robust and performs algorithmic cleaning without destroying data.
3. **Consolidate Chunking:** Retire the legacy `build_faiss_index.py` and `chunk_txt_files.py` scripts. Merge the structure-aware chunker (`01_chunk_crawled_output.py`) directly with the document builder to avoid writing thousands of intermediate `.txt` files to disk.
4. **Fix Environment Setup:** Downgrade `.python-version` to `3.11` or `3.12` to ensure stable library installations, and clean up the `requirements.txt` to remove unused packages.

### Phase 3: Enhancements & Future Features
1. **Conversational Memory:** Upgrade the Streamlit UI to use `st.chat_input` and `st.chat_message` to support multi-turn conversations and message history, rather than a single-shot input field.
2. **Streaming Output:** Implement token streaming from the Groq API for faster perceived response times.
3. **Citation Formatting:** Ensure that the rich metadata captured during extraction (e.g., URLs, section headers) is properly passed through to the LLM context so the system can provide accurate, clickable citations.
4. **Architectural Refactoring:** Move the heavy retrieval logic (BM25 indexing, FAISS loading, RRF fusion) out of the monolithic `streamlit_app.py` UI file and into modular Python packages inside a `src/` directory.
