# RAG_Prototype_2

Hybrid Retrieval-Augmented Generation (RAG) prototype for questions about the
College of Engineering, Pune (CoEP). An offline pipeline crawls and processes
website content and linked assets; a Streamlit app answers questions using a
LangChain FAISS index, BM25 retrieval, and a Groq-hosted language model.

## Quick Start (FAISS App)

Run commands from the project root in an environment with the dependencies from
`requirements.txt` installed (`python -m pip install -r requirements.txt`).

1. Create a `.env` file with your Groq key:
	```bash
	GROQ_API_KEY=your_key
	```
2. Ensure `artifacts/vector/faiss_index/` contains the matching LangChain
   `index.faiss` and `index.pkl` files. If missing, build them using the data
   pipeline below.
3. Run the app:
	```bash
	streamlit run app/streamlit_app.py
	```

The app uses normalized `BAAI/bge-base-en-v1.5` embeddings,
`cross-encoder/ms-marco-MiniLM-L-6-v2` reranking, and
`openai/gpt-oss-120b` served by Groq. Local model weights may need to download
on first use.

## Project Layout and Data Pipeline

| Path | Purpose |
|---|---|
| `app/streamlit_app.py` | Query interface, retrieval, generation, and logging |
| `config/rag_pipeline.yaml` | Retrieval and logging defaults |
| `pipeline/crawl/` | Crawl, cleanup, similarity analysis, inventory, asset download, and extraction scripts |
| `pipeline/chunking/` | Primary chunker and alternate JSONL utilities |
| `pipeline/embedding/` | LangChain document creation and FAISS indexing |
| `data/crawl/raw/crawled_output/` | Initial crawl output |
| `data/raw/` | Cleaned page text, including appended asset extractions |
| `data/crawl/assets/downloaded/` | Downloaded assets and their index |
| `data/crawl/reports/` | Pipeline reports |
| `artifacts/` | Chunks, documents, vector index, and evaluation logs |

The crawl starts with `pipeline/crawl/stage00_crawl_sitemap_in_parallel.py`.
Cleanup scripts `stage01` through `stage04` and `stage07_smart_cleanup.py`
prepare the page text. Stage 06 provides similarity analysis; stage 08 produces
an inventory. Scripts `09_download_assets_from_crawled_output.py` and
`10_extract_from_downloaded_pdfs.py` download and extract linked PDF, Word,
CSV, Excel, and ZIP content.

Once `data/raw/` is prepared, the primary index build is:

```bash
python pipeline/chunking/01_chunk_crawled_output.py
python pipeline/embedding/12_make_documents.py
python pipeline/embedding/13_embed_and_build_faiss.py
python pipeline/embedding/14_build_bm25_index.py
```

To run every stage with live output, GPU embeddings, and a final per-stage
timing report, use the shared parent virtual environment through:

```powershell
.\run_all_pipeline.ps1
```

Timing reports are saved as
`data/crawl/reports/pipeline_timing_report_YYYYMMDD_HHMMSS.txt`. CUDA is used
for dense embedding, the compute-heavy model stage. Crawling, downloading,
PDF parsing, cleanup, chunking, document serialization, and BM25 remain on the
CPU because those stages do not perform CUDA-compatible tensor computation.

To run the complete pipeline with live output, stage banners, failure exit codes,
and a heartbeat during quiet operations, use:

```bash
python -u pipeline/run_full_pipeline.py
```

OCR is disabled by default in this runner. Pass `--with-ocr` when Tesseract and
the PDF rendering dependencies are installed. Use `--help` to see options for
skipping stages or including the optional reports.

During asset extraction, files with the same case-insensitive basename are
extracted only once. The extraction report records how many duplicate filenames
were skipped.

This writes per-chunk text and metadata to `artifacts/chunking/chunks_txt/`,
creates document snapshots in `artifacts/documents/`, builds the LangChain
index in `artifacts/vector/faiss_index/`, and creates the prebuilt sparse index
in `artifacts/vector/bm25_index/` consumed by the app.

### GPU index build

The FAISS builder embeds documents on an NVIDIA CUDA GPU. Install the matching
CUDA-enabled PyTorch build before running script 13:

```powershell
E:\RAG_PROTOTYPING\.venv\Scripts\python.exe -m pip install --force-reinstall torch==2.7.0 --index-url https://download.pytorch.org/whl/cu128
```

Verify CUDA before starting the pipeline:

```powershell
E:\RAG_PROTOTYPING\.venv\Scripts\python.exe -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'no GPU')"
```

`pipeline/chunking/chunk_txt_files.py` and `build_faiss_index.py` form an
alternate experimental JSONL pipeline. Its builder defaults to
`sentence-transformers/all-mpnet-base-v2` and writes a raw FAISS index with
JSON metadata, without the LangChain `index.pkl` required by the app. Use a
separate `--output-dir` for experiments: its default output directory overlaps
the app's index directory.

## Hybrid Retrieval Pipeline (FAISS App)

The FAISS app now follows this flow:

1. **HyDE query expansion**: generate a hypothetical answer to expand the search query.
2. **Dense retrieval**: FAISS similarity search over the vector index.
3. **Sparse retrieval**: BM25 search over the same docstore.
4. **Fusion**: Reciprocal Rank Fusion (RRF) merges dense and sparse results.
5. **Reranking**: local cross-encoder ranks the fused candidates.
6. **Answering**: build a context pack from the top reranked chunks and answer.

## Manual Controls (Config + Sidebar)

Defaults live in:

- `config/rag_pipeline.yaml`

You can also override them at runtime in the Streamlit sidebar. Useful knobs include:

- `dense_k`, `sparse_k`, `fusion_k`, `rrf_k`, `rerank_top_k`, `max_context_docs`
- `sparse_enabled`, `hyde_enabled`, `use_hyde_for_sparse`
- `reranker_model`

Optional environment overrides (prefix `RAG_`) are supported, for example:

```bash
RAG_DENSE_K=30
RAG_SPARSE_K=30
RAG_RERANK_TOP_K=8
```

To load a different config file, set:

```bash
RAG_CONFIG_PATH=path/to/your_config.yaml
```

## Evaluation Logging (RAGAS Style)

When logging is enabled, each query is appended to:

- `artifacts/eval/ragas_log.jsonl`
- `artifacts/eval/ragas_log.csv` (if `log_format: csv` or `both`)

Logs include query, HyDE query, retrieval hits, reranked results, contexts, answer, and a config snapshot.

These are evaluation traces; logging does not compute RAGAS metrics such as
faithfulness, answer relevancy, or context precision. A separate evaluation
step is needed to calculate those scores.
