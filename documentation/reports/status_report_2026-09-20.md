# RAG_Prototype_2 — Technical Status Report

**Date:** 20 September 2026
**Project:** Hybrid RAG Query System for College of Engineering, Pune (CoEP) website data
**Author:** Sujal Vairagi

**Documentation revised:** 28 September 2026. Project name, paths, and pipeline
descriptions have been aligned with the current source. Counts, sizes, and the
change noted in section 3 are historical observations from 20 September, not a
fresh runtime audit.

---

## 1. Project Summary

RAG_Prototype_2 is a Retrieval-Augmented Generation (RAG) system built over crawled
content from the CoEP (College of Engineering, Pune) website — departments, committees,
admissions, library, administration, etc. The system lets a user ask a natural-language
question and get an answer grounded in the crawled institutional data, with retrieved
source chunks shown alongside the answer.

## 2. Current Architecture

The pipeline is split into two halves: an offline **data pipeline** (crawl → clean →
chunk → embed → index) and an online **query app** (Streamlit).

### 2.1 Data pipeline (`pipeline/`)

| Stage | Script | Purpose |
|---|---|---|
| Crawl | `pipeline/crawl/stage00_crawl_sitemap_in_parallel.py` | Crawls the CoEP site sitemap in parallel |
| Trim / clean | `stage01`–`stage04`, `stage07_smart_cleanup.py` | Strips boilerplate, image lines, irrelevant sections (e.g. gymkhana), near-duplicate content |
| Similarity check | `stage06_tfidf_similarity_analysis.py` | TF-IDF based dedup/similarity analysis across pages |
| Inventory | `stage08_project_inventory_report.py` | Generates a report of what was crawled |
| Asset extraction | `09_download_assets_from_crawled_output.py`, `10_extract_from_downloaded_pdfs.py` | Downloads and extracts text from linked PDFs/assets |
| Chunking | `pipeline/chunking/01_chunk_crawled_output.py` | Splits cleaned text into per-chunk text and metadata files |
| Document build | `pipeline/embedding/12_make_documents.py` | Converts chunks into LangChain `Document` objects with metadata |
| Embedding + indexing | `pipeline/embedding/13_embed_and_build_faiss.py` | Embeds documents (`sentence-transformers/all-MiniLM-L6-v2`) and builds the LangChain FAISS index used by the app |

The abbreviated crawl script names above are under `pipeline/crawl/`.
Initial crawl output goes to `data/crawl/raw/crawled_output/`; cleanup writes
per-page text to `data/raw/`. Downloaded assets live in
`data/crawl/assets/downloaded/`, and extraction appends their content to the
source text. Pipeline reports live in `data/crawl/reports/`.

**Cleaned source data** lives in `data/raw/`. The original report recorded **1,617 text files**, ~51 MB,
one file per crawled page (named after the URL path, e.g.
`about-us_authorities-and-committees_academic-council.txt`). A handful of pages exist
but are empty (0 bytes), likely pages with no extractable body text.

**Built artifacts (historical counts and sizes):**
- `artifacts/chunking/chunks_txt/` — ~150k chunk + metadata files (chunk-per-file form)
- `artifacts/vector/faiss_index/` — FAISS index (`index.faiss` ~115 MB, `index.pkl` ~72 MB)
- `artifacts/eval/ragas_log.jsonl` — 91 logged queries at the original report date, RAGAS-style (query, HyDE query, retrieval hits, contexts, answer, config snapshot)

Document snapshots between chunking and embedding are written to
`artifacts/documents/`.

The alternate experimental route is `pipeline/chunking/chunk_txt_files.py`
followed by `pipeline/chunking/build_faiss_index.py`. It uses JSONL chunks and
defaults to `sentence-transformers/all-mpnet-base-v2`. Its raw FAISS output and
JSON metadata do not include the LangChain `index.pkl` needed by the app.
Experiments need a separate `--output-dir`, because the builder defaults to the
same directory as the app's index.

### 2.2 Query app (`app/streamlit_app.py`)

A single-file Streamlit app implementing a **hybrid retrieval pipeline**:

1. **HyDE query expansion** — LLM generates a hypothetical answer passage from the
   user's question, used to improve the search query (toggleable).
2. **Dense retrieval** — FAISS similarity search over the embedded chunk index.
3. **Sparse retrieval** — BM25 (`rank_bm25`) over the same docstore, tokenized on the fly.
4. **Fusion** — Reciprocal Rank Fusion (RRF) merges dense + sparse ranked lists.
5. **Reranking** — local cross-encoder (`cross-encoder/ms-marco-MiniLM-L-6-v2`) reranks
   fused candidates against the original query.
6. **Answering** — top reranked chunks are packed into a context block and passed to an
   LLM (Groq-hosted, currently `openai/gpt-oss-120b`) with a simple grounded-QA prompt.

All retrieval parameters (`dense_k`, `sparse_k`, `fusion_k`, `rrf_k`, `rerank_top_k`,
`max_context_docs`, HyDE toggles, reranker model, logging) are defined in
`config/rag_pipeline.yaml` and are also editable live from the Streamlit sidebar, with
optional `RAG_*` environment variable overrides.

The UI shows three columns per query: the input query (+ HyDE query, optional debug
counts), the retrieved/reranked chunks with scores, and the generated answer. When
logging is enabled, queries are logged (JSONL and/or CSV) with full retrieval trace
and the config snapshot used, for later evaluation. Logging does not itself
compute RAGAS metrics.

## 3. Model Change Recorded on 20 September

`app/streamlit_app.py` — the chat model was switched from
`groq:llama-3.3-70b-versatile` to `openai/gpt-oss-120b` (still served via Groq's
`init_chat_model`). The original report described this as a 1-line uncommitted
change. The current source still selects `openai/gpt-oss-120b`; the earlier
commit-status observation is historical.

## 4. Observations / Open Items

- The original report identified an empty `about-us.txt` and possibly other empty
  pages. Audit the current `data/raw/` contents before deciding what to re-crawl.
- Two parallel chunk representations exist: `artifacts/chunking/chunks_txt/` (per-chunk
  files) and a `chunks.jsonl` path referenced by `chunk_txt_files.py`. The primary
  app workflow uses per-chunk files through scripts 12 and 13; JSONL is experimental.
- Working logic lives in `app/streamlit_app.py` and `pipeline/`. There is no `src/`
  directory in the inspected project root. Modularization remains a possible
  maintainability improvement.
- The historical evaluation logs provide a starting point for a separate RAGAS
  evaluation pass (faithfulness, answer relevancy, and context precision).

## 5. Suggested Next Steps

1. Run/extend a formal evaluation (RAGAS metrics) over the logged queries to get a
   baseline retrieval + answer-quality score before making further pipeline changes.
2. Keep experimental JSONL index outputs separate from the primary LangChain index.
3. Extract retrieval, generation, and vector-store logic from `streamlit_app.py`
   into dedicated modules so the app file becomes UI-only.
4. Audit and re-crawl/backfill empty source files if they represent real missing content.
