# Data ingestion in RAG Prototype 2: stages 1–13

**Date:** 5 October 2026  
**Purpose:** A code-based guide to what each stage does, what it reads and writes, and how to explain it in an interview.

This document describes the Python files as they exist in `RAG_Prototype_2` today. A number in a filename is historical and does not always match its position in the full runner. Here, **stage** means the execution order in `pipeline/run_full_pipeline.py` when optional reports are enabled, stopping after FAISS. Stages 7 and 8 are optional analysis; the remaining stages make the ingestion path. The runner also has a subsequent BM25 stage, outside the requested 1–13 scope.

## The complete path

```text
COEP sitemap → website pages → raw page .txt files
             → simple cleanup → smart cleanup → data/raw/*.txt
             → download linked files → download index
             → extract assets and append text to data/raw/*.txt
             → structure-aware chunks → LangChain Documents
             → BGE embeddings → FAISS index
```

The downloaded binary files, extracted text, chunks, `Document` objects, and vectors are different representations of the same source material. A **LangChain Document** is just a Python object with `page_content` (one chunk's text) and `metadata` (source references). Stage 12 does not download anything or create embeddings. Stage 13 turns those Documents into numeric vectors and writes the searchable FAISS index.

Run commands below assume PowerShell is in the project root and the parent virtual environment `E:\RAG_PROTOTYPING\.venv` is activated. Run stages in order when rebuilding data. The scripts do not all clean old outputs before writing, so inspect the output folders and reports when rerunning individual stages.

| Stage | Script | Main result |
|---:|---|---|
| 1 | `pipeline/crawl/stage00_crawl_sitemap_in_parallel.py` | Website page text |
| 2 | `pipeline/crawl/stage01_trim_crawled_output_files.py` | Trimmed page text |
| 3 | `pipeline/crawl/stage02_remove_image_lines_from_crawled_output.py` | Known image lines removed |
| 4 | `pipeline/crawl/stage03_remove_samarth_lines_from_crawled_output.py` | Samarth boilerplate removed |
| 5 | `pipeline/crawl/stage04_remove_gymkhana_section.py` | Known Gymkhana/navigation lines removed |
| 6 | `pipeline/crawl/stage07_smart_cleanup.py` | Clean per-page text in `data/raw` |
| 7* | `pipeline/crawl/stage06_tfidf_similarity_analysis.py` | Similarity analysis only |
| 8* | `pipeline/crawl/stage08_project_inventory_report.py` | Project inventory only |
| 9 | `pipeline/crawl/09_download_assets_from_crawled_output.py` | Downloaded assets and index |
| 10 | `pipeline/crawl/10_extract_from_downloaded_pdfs.py` | Asset text appended to source pages |
| 11 | `pipeline/chunking/01_chunk_crawled_output.py` | Chunk text and metadata files |
| 12 | `pipeline/embedding/12_make_documents.py` | Pickled and JSON LangChain Documents |
| 13 | `pipeline/embedding/13_embed_and_build_faiss.py` | FAISS search index |

\*Stages 7 and 8 run only with `--include-reports`. The full runner normally includes stage 14, BM25, after FAISS. The `run_all_pipeline.ps1` wrapper enables both optional reports and OCR.

## Stage 1 — Crawl the COEP website

**File:** `pipeline/crawl/stage00_crawl_sitemap_in_parallel.py`  
**Command:** `python -u pipeline\crawl\stage00_crawl_sitemap_in_parallel.py`

**Input:** The live `https://www.coeptech.ac.in/wp-sitemap.xml` WordPress sitemap and its child sitemaps. **Output:** One UTF-8 `.txt` per successfully crawled URL in `data/crawl/raw/crawled_output/`, plus `combined_raw_crawl.txt` in that folder. Each per-page file starts with `URL: ...` followed by the page's Markdown or HTML.

**How it works:** `requests` fetches the sitemap XML; `xml.etree.ElementTree` collects page URLs. Crawl4AI uses a headless Playwright/Chromium browser, processes URLs in batches of 30, and allows up to 10 browser sessions. It streams completed results instead of waiting for the whole batch, saves each result immediately, and shows a `tqdm` bar with completed/total, success and failure counts. Browser page timeout is 45 seconds and the batch timeout is 180 seconds. It uses `psutil` for memory information. URL paths become safe filenames; collisions receive an MD5 suffix.

**Interview explanation:** “I seeded the corpus from the site's own sitemap, rendered pages in parallel with Crawl4AI, and persisted each successful page immediately so an interruption did not lose the whole crawl.”

## Stage 2 — Trim fixed page wrapper lines

**File:** `pipeline/crawl/stage01_trim_crawled_output_files.py`  
**Command:** `python -u pipeline\crawl\stage01_trim_crawled_output_files.py`

**Input/output:** Every top-level `.txt` in `data/crawl/raw/crawled_output/` is read and rewritten **in place**. **Libraries:** Python `pathlib` only.

The script keeps `lines[665 : len(lines) - 45]`: it removes the first 665 and final 45 lines of every file, regardless of their content. Its purpose is to strip a large, recurring website wrapper. This is a fixed-position rule, not a semantic parser. It can remove useful content from a short or differently formatted page, and rerunning it trims the already trimmed result again. The full runner currently includes it.

**Interview explanation:** “An early cleanup pass removes a known repeated page wrapper by line position. It is site-specific and should be monitored because layout changes can make fixed offsets unsafe.”

## Stage 3 — Remove two known image Markdown lines

**File:** `pipeline/crawl/stage02_remove_image_lines_from_crawled_output.py`  
**Command:** `python -u pipeline\crawl\stage02_remove_image_lines_from_crawled_output.py`

**Input/output:** The same raw crawl `.txt` files, modified in place. **Libraries:** `pathlib`.

It compares each stripped line with a small hard-coded set containing a known banner image and logo Markdown line. Only exact matches are removed. It reports how many files changed and lines were removed. This is a narrow rule: it does not remove every image in the corpus.

## Stage 4 — Remove Samarth login/manual boilerplate

**File:** `pipeline/crawl/stage03_remove_samarth_lines_from_crawled_output.py`  
**Command:** `python -u pipeline\crawl\stage03_remove_samarth_lines_from_crawled_output.py`

**Input/output:** Raw crawl `.txt` files, modified in place. **Libraries:** `pathlib`.

`should_remove()` detects the Samarth login URL, known headings, employee manual links, and repeated account/leave instructions. It combines exact text checks with substring and prefix checks so minor whitespace or suffix changes still match. It counts modified files and removed lines. This targets repeated navigation/help text; it is not a general document classifier.

## Stage 5 — Remove known Gymkhana and navigation lines

**File:** `pipeline/crawl/stage04_remove_gymkhana_section.py`  
**Command:** `python -u pipeline\crawl\stage04_remove_gymkhana_section.py`

**Input/output:** Raw crawl `.txt` files, modified in place. **Libraries:** `pathlib`.

It filters a hard-coded list of exact lines, including the Gymkhana heading, banner and repeated university-section navigation items. Comparison removes only the line ending, so content must otherwise match exactly. Despite the filename, it does **not** detect and delete an arbitrary whole section between headings.

## Stage 6 — Smart cleanup and per-page corpus

**File:** `pipeline/crawl/stage07_smart_cleanup.py`  
**Command:** `python -u pipeline\crawl\stage07_smart_cleanup.py`

**Input:** `data/crawl/raw/crawled_output/*.txt`. **Outputs:** One cleaned `.txt` per input in `data/raw/`; `data/crawl/processed/analysis_output_cleanest/combined_cleaned_smart.txt`; two cleanup reports in that same analysis folder. **Libraries:** Python `argparse`, `pathlib`, `re`, `hashlib`, collections; NumPy and scikit-learn TF-IDF/cosine similarity.

**How it works:** It counts in how many files each normalized line appears. Lines appearing in at least 3% of files become template candidates. It also removes structural noise such as image/navigation-heavy lines, adjacent duplicate links, and repeated PDF URLs in each file. It splits remaining text into paragraphs. For the **combined analytical corpus**, it drops short/noisy paragraphs, removes exact duplicates using SHA-1, represents the rest with TF-IDF, and groups near duplicates at cosine similarity 0.95 using union-find. The longest paragraph in each group is kept. For the **per-file `data/raw` outputs**, it deliberately uses a gentler path: line cleanup plus local exact paragraph deduplication, preserving more content and its source file association.

This distinction matters: later downloading and chunking read `data/raw/*.txt`, not the globally deduplicated combined corpus. Stage 6 is CPU processing; it does not use an embedding model or GPU.

**Interview explanation:** “I removed recurrent website templates and duplicate links, then used TF-IDF similarity to inspect near-duplicate paragraphs. I kept source-specific cleaned files for traceability and downstream retrieval.”

## Stage 7 — Optional TF-IDF similarity analysis

**File:** `pipeline/crawl/stage06_tfidf_similarity_analysis.py`  
**Command:** `python -u pipeline\crawl\stage06_tfidf_similarity_analysis.py`

**Input:** `data/crawl/processed/analysis_output/combined_all_crawled_data.txt`. **Outputs:** `stage06_tfidf_similarity_report.txt` and `tfidf_similarity_histogram.png` in `data/crawl/processed/analysis_output/`. **Libraries:** scikit-learn TF-IDF and cosine similarity, NumPy, Matplotlib, `re`, `pathlib`.

It splits text into paragraphs, discards very short paragraphs, builds TF-IDF vectors, calculates paragraph similarity in batches, and summarizes similarity ranges and examples in a report and histogram. It is diagnostic; it does not write cleaned page files or feed the FAISS builder. The required `combined_all_crawled_data.txt` is **not** the `combined_cleaned_smart.txt` written by stage 6, so this optional script can fail if its separate input file has not been prepared.

## Stage 8 — Optional project inventory

**File:** `pipeline/crawl/stage08_project_inventory_report.py`  
**Command:** `python -u pipeline\crawl\stage08_project_inventory_report.py`

**Input:** Walks files in the project and scans text for links and artifact names, excluding common development folders. **Outputs:** `data/crawl/reports/stage08_project_inventory_report.txt` and `stage08_pdf_doc_names.txt`. **Libraries:** `pathlib`, `re`, `collections.Counter`.

It counts file types, text/URL occurrences, linked PDFs and DOC/DOCX names, duplicate link hits, and source text files that mention each document. This helps audit what was found, but it does not download or extract files.

## Stage 9 — Download linked documents

**File:** `pipeline/crawl/09_download_assets_from_crawled_output.py`  
**Command:** `python -u pipeline\crawl\09_download_assets_from_crawled_output.py`

**Input:** Cleaned `data/raw/*.txt` files containing Markdown or plain asset URLs. **Outputs:** Binary files under `data/crawl/assets/downloaded/<source-page-folder>/`; `data/crawl/assets/downloaded/pdf_download_index.json`; a timestamped `data/crawl/reports/download_run_report_06_*.txt`. **Libraries:** `requests`, `urllib3`, `HTTPAdapter`/`Retry`, URL parsing, `re`, `hashlib`, `json`, `pathlib`.

**How it works:** It finds both Markdown links and bare HTTP URLs, normalizes URL encoding and removes fragments, and accepts `.pdf`, `.doc`, `.docx`, `.csv`, `.xlsx`, and `.zip`. A `requests.Session` reuses connections and retries selected connection/server errors. Downloads stream in 8 KB chunks, with 10-second connect and 60-second read timeouts and a 50 MB file limit. It tries an HTTPS form of an HTTP URL; two legacy COEP domains have a specific SSL fallback. Filenames and per-page folders are sanitized and bounded in length.

The JSON index is the handoff to extraction. Each record contains the source page, asset URL, local path, status, error information, and run information. Repeated normalized URLs in a run are marked `skipped_duplicate`; previously downloaded URLs with a still-existing file are reused. The index is saved periodically and at completion, so progress is recoverable. Duplicate handling here is URL-based; a different URL with the same basename is not necessarily the same file. The run report aggregates found, downloaded, reused, duplicate and failed counts by extension.

**Interview explanation:** “The downloader turns links discovered in cleaned pages into local files and a provenance index. It streams with limits, retries recoverable HTTP failures, and reuses prior downloads so a rerun does not start over.”

## Stage 10 — Extract downloaded assets and attach text to source pages

**File:** `pipeline/crawl/10_extract_from_downloaded_pdfs.py`  
**GPU helper:** `pipeline/crawl/gpu_ocr_worker.py`  
**Command:** `python -u pipeline\crawl\10_extract_from_downloaded_pdfs.py`

**Input:** `data/crawl/assets/downloaded/pdf_download_index.json`, the referenced local assets, and the corresponding `data/raw/<source>.txt` files. **Output:** Extracted text and tables are appended to the associated `data/raw/*.txt`; a timestamped `data/crawl/reports/document_extraction_report_*.txt` records counts and failures. No separate universal `data/extracted` folder is the primary output. **Libraries:** `pdfplumber`, `python-docx`, Pandas, ZIP/temporary-file/subprocess modules, optional `unstructured`, and PaddleOCR/PaddlePaddle in the isolated GPU worker. The code also imports `pytesseract` and `pdf2image`, but the current normal OCR fallback calls the PaddleOCR worker.

**How it works:** The script reads eligible `downloaded`/`reused` records, skips duplicate basenames, checks that both asset and source page exist, then checks an asset marker in the source page to avoid appending the same asset again. It routes by extension. CSV and XLSX become text and Markdown-like tables; DOCX paragraphs and tables are read directly; DOC may be converted through LibreOffice when available; ZIP contents are processed recursively within file-count, depth, and uncompressed-size limits.

For a PDF, `pdfplumber` attempts direct text and table extraction first. When the digital result has confidence at least 0.70 and either at least 1,200 text characters or a table, OCR is skipped. Otherwise the script sends the PDF path to a persistent `gpu_ocr_worker.py` process in `E:\RAG_PROTOTYPING\.ocr-gpu-venv`. That worker renders pages at 220 DPI with PyMuPDF, runs English PaddleOCR on `gpu:0`, and returns page text and recognition scores through JSON lines. Keeping OCR in a companion process avoids a Windows cuDNN DLL conflict with CUDA PyTorch in the main `E:\RAG_PROTOTYPING\.venv`. The optional `unstructured` path is disabled by default.

Each appended block is delimited by `===== EXTRACTED ASSET START =====` and `===== EXTRACTED ASSET END =====`. It includes asset URL, source file, extraction strategy, confidence, page/table counts, elapsed time, text and table Markdown. These markers let stage 11 distinguish page text from an extracted asset. Failure messages and an extraction report make incomplete content visible. `--no-ocr` disables the OCR fallback; `--max-assets`, `--source-filter`, and `--extensions` can limit a run.

**Interview explanation:** “The extractor first uses the PDF's embedded text, then sends image-only pages to a persistent GPU OCR process. It appends the result to the originating page with provenance and an idempotency marker, so retrieval can later cite the source page and asset.”


## Stage 11 — Create structure-aware chunks

**File:** `pipeline/chunking/01_chunk_crawled_output.py`  
**Command:** `python -u pipeline\chunking\01_chunk_crawled_output.py`

**Input:** `data/raw/*.txt`, including any extracted-asset blocks appended by stage 10. **Outputs:** `artifacts/chunking/chunks_txt/<name>_chunk_0000.txt` and a matching `<name>_chunk_0000_metadata.txt` for each chunk; timestamped `data/crawl/reports/chunking_report_*.txt`. **Libraries:** `re`, `pathlib`, `hashlib`, `multiprocessing.Pool`, `tqdm` and Python standard modules. It uses up to eight CPU processes.

**How it works:** It separates original page material from delimited extracted assets. Within each block, it recognizes Markdown headings, prose, numbered lists and tables. Prose is grouped around a 200-word target; long text is split at sentence boundaries with up to 15 words of sentence overlap. It normally discards fragments shorter than eight words. A special path keeps very short source files as one chunk. Numbered lists are grouped by item. Tables keep their header, and long tables are split into groups of 12 body rows; it tracks potential merged cells. Headings are copied into chunk text to retain context. Each chunk receives an index and source metadata internally, but the written metadata sidecar deliberately contains only `source_site` and `asset_url`.

The chunk `.txt` is the material to embed. Its sidecar answers “where did this text come from?” The chunking report counts chunks, block types, domains and failed files. The current script writes deterministic names and can overwrite same-name chunk files; it does not remove stale files from a previous, larger run.

**Interview explanation:** “I split by document structure rather than arbitrary character count: headings and table headers stay with their content, sentence boundaries are respected, and a small overlap preserves context across prose chunks.”

## Stage 12 — Make LangChain Documents

**File:** `pipeline/embedding/12_make_documents.py`  
**Command:** `python -u pipeline\embedding\12_make_documents.py`

**Input:** Chunk text files and matching `_metadata.txt` sidecars in `artifacts/chunking/chunks_txt/`. **Outputs:** `artifacts/documents/documents_YYYYMMDD_HHMMSS.pkl`, a readable `.json` with the same timestamp, and `data/crawl/reports/document_report_*.txt`. **Libraries:** LangChain `Document` class (`langchain.schema` or `langchain_core.documents`), `pickle`, `json`, `pathlib`, `tqdm`.

**How it works:** It finds filenames matching `*_chunk_[0-9]*.txt` and excludes metadata sidecars. For each nonempty chunk, it reads the chunk text as `page_content` and parses the paired metadata file. It builds `Document(page_content=..., metadata={"source_site": ..., "asset_url": ...})`. An ordinary page chunk has `asset_url=None`; an extracted document chunk has the downloaded asset URL. Missing metadata yields an empty source site and `None` asset URL. Empty or unreadable chunks are skipped and counted. The complete list is serialized with `pickle` for the FAISS builder and with JSON for people to inspect. The report records total, skipped, page/asset counts and examples.

**What “make documents” means:** A Document is a wrapper around **one chunk**, not necessarily one PDF or one webpage. If a PDF produces 20 chunks, this stage creates 20 Documents, each carrying source metadata. No neural model runs in this stage. The `.pkl` is Python-specific and should only be loaded from a trusted local artifact; the `.json` is the human-readable audit copy.

**Interview explanation:** “I converted each cleaned text chunk into the standard LangChain Document shape, attaching source URLs before embedding. This gives the vector index both searchable text and citation metadata.”

## Stage 13 — Embed Documents and build FAISS

**File:** `pipeline/embedding/13_embed_and_build_faiss.py`  
**Command:** `python -u pipeline\embedding\13_embed_and_build_faiss.py`

**Input:** The latest `artifacts/documents/documents_*.pkl` file. **Outputs:** `artifacts/vector/faiss_index/index.faiss`, `artifacts/vector/faiss_index/index.pkl`, and a timestamped `data/crawl/reports/embedding_report_*.txt`. **Libraries:** CUDA PyTorch, `langchain_huggingface.HuggingFaceEmbeddings`, LangChain's FAISS vector store, Python `pickle` and `pathlib`.

**How it works:** It loads the most recent timestamped Document snapshot. `BAAI/bge-base-en-v1.5` converts each chunk's text into a 768-dimensional numeric vector. It batches 32 Documents at a time, normalizes vectors, and uses CUDA by default through `RAG_EMBEDDING_DEVICE=cuda`. It checks for CUDA before starting and fails clearly if unavailable; `RAG_EMBEDDING_DEVICE=cpu` is supported for an explicit CPU run. LangChain `FAISS.from_documents` builds the vector store and saves the FAISS vector index and its document/metadata mapping. A sample similarity query is run to verify the saved build path, and the report records model, device, document/vector counts, embedding time and total time.

`index.faiss` contains the searchable vector structure. `index.pkl` holds LangChain's supporting docstore and mapping back to original chunk text and metadata. Both files are needed when the app loads the index. The query app must use the **same BGE model and normalization setting** as the builder; using a different embedding space makes similarity results invalid. FAISS similarity is the dense retrieval part of the RAG system. It does not generate answers or call the Groq LLM.

**Interview explanation:** “I embedded every chunk with normalized BGE Base vectors on the GPU, built a FAISS nearest-neighbor index, retained a mapping from vectors to source Documents, and verified retrieval with a sample query.”

## Two useful distinctions for interviews

1. **Download vs extract:** Stage 9 stores PDF/DOCX/etc. bytes locally and records their paths. Stage 10 reads those bytes and turns their content into text, then appends that text to the originating source page. A successfully downloaded PDF can still fail extraction.
2. **Chunk vs Document vs vector:** Stage 11 makes bounded text passages. Stage 12 wraps each passage with source metadata in a LangChain `Document`. Stage 13 embeds each Document into a numeric vector and indexes it for similarity search. One source file can produce many chunks, Documents and vectors.

## Rebuild commands, in sequence

```powershell
python -u pipeline\crawl\stage00_crawl_sitemap_in_parallel.py
python -u pipeline\crawl\stage01_trim_crawled_output_files.py
python -u pipeline\crawl\stage02_remove_image_lines_from_crawled_output.py
python -u pipeline\crawl\stage03_remove_samarth_lines_from_crawled_output.py
python -u pipeline\crawl\stage04_remove_gymkhana_section.py
python -u pipeline\crawl\stage07_smart_cleanup.py
# Optional, only if its separate input exists:
python -u pipeline\crawl\stage06_tfidf_similarity_analysis.py
python -u pipeline\crawl\stage08_project_inventory_report.py
python -u pipeline\crawl\09_download_assets_from_crawled_output.py
python -u pipeline\crawl\10_extract_from_downloaded_pdfs.py
python -u pipeline\chunking\01_chunk_crawled_output.py
python -u pipeline\embedding\12_make_documents.py
python -u pipeline\embedding\13_embed_and_build_faiss.py
```

To build the additional sparse keyword index used by the app after stage 13, run `python -u pipeline\embedding\14_build_bm25_index.py`. BM25 is outside this guide's requested thirteen stages.
