# RAG_Prototype_2 — Problems Faced & Resolved Report

**Date:** 30 September 2026
**Project:** Hybrid RAG Query System for College of Engineering, Pune (CoEP) website data
**Author:** Sujal Vairagi

---

## 1. Overview

This report documents four critical application-level bugs identified in
`app/streamlit_app.py` during review on 30 September 2026 and the fixes applied
to resolve each of them. All four issues were confirmed to exist in the codebase,
reproduced via code inspection, and resolved in a single session.

---

## 2. Problems Identified & Resolutions

### Problem 1: Missing API Key Causes a Silent Crash

**Severity:** 🔴 High — app crashes with no user-visible feedback

**File:** `app/streamlit_app.py`, function `load_llm()`

**What was wrong:**

```python
# BEFORE (broken)
os.environ["GROQ_API_KEY"] = os.getenv("GROQ_API_KEY")
```

When the `.env` file is missing or does not contain `GROQ_API_KEY`, `os.getenv()`
returns `None`. This line then sets the environment variable to the string `"None"`,
which gets passed to the Groq API and results in an opaque authentication error
deep inside the LangChain stack. The user sees a Python traceback with no
explanation of what went wrong.

**How it was fixed:**

```python
# AFTER (fixed)
api_key = os.getenv("GROQ_API_KEY")
if not api_key:
    st.error(
        "🔑 **GROQ_API_KEY not found!**\n\n"
        "Please create a `.env` file in the project root with:\n\n"
        "`GROQ_API_KEY=your_key_here`\n\n"
        "Get a free key at [console.groq.com](https://console.groq.com)"
    )
    st.stop()
os.environ["GROQ_API_KEY"] = api_key
```

The fix validates the key before proceeding. If missing, it displays a
user-friendly red error box in the Streamlit UI with clear instructions and halts
execution with `st.stop()` instead of crashing.

**Status:** ✅ Resolved

---

### Problem 2: Invalid / Non-Existent LLM Model String

**Severity:** 🔴 High — LLM calls always fail at runtime

**File:** `app/streamlit_app.py`, function `load_llm()`

**What was wrong:**

```python
# BEFORE (broken)
return init_chat_model(model="openai/gpt-oss-120b", model_provider="groq")
```

`openai/gpt-oss-120b` is not a valid model identifier on the Groq platform.
Groq hosts open-source models such as `llama-3.3-70b-versatile`,
`llama-3.1-8b-instant`, and `mixtral-8x7b-32768`. Every LLM call (HyDE
expansion and final answer generation) would fail with an API error the moment
a user submitted a query.

**Context:** The previous status report (20 September 2026, Section 3) recorded
this exact model change from `groq:llama-3.3-70b-versatile` to
`openai/gpt-oss-120b` as uncommitted. That change introduced this regression.

**How it was fixed:**

```python
# AFTER (fixed)
return init_chat_model(model="llama-3.3-70b-versatile", model_provider="groq")
```

Reverted to a known-valid, supported Groq model (`llama-3.3-70b-versatile`).

**Status:** ✅ Resolved

---

### Problem 3: UI Spinner Not Visible During LLM Generation

**Severity:** 🟡 Medium — poor user experience, app appears frozen

**File:** `app/streamlit_app.py`, lines around the answer generation block

**What was wrong:**

```python
# BEFORE (broken)
# Line 475 — the slow LLM API call runs here, with NO spinner visible:
answer = answer_chain.invoke({"context": context_text, "question": user_query})

# ... many lines later ...

# Line 518 — the spinner wraps the DISPLAY of the already-computed answer:
with st.spinner("Generating answer..."):
    st.success("✓ Answer Generated")
    st.markdown(answer)
```

The `answer_chain.invoke()` call is the most time-consuming operation (several
seconds of waiting for the Groq API). It was executed **before** the spinner was
rendered, so the user saw a completely static, blank page during the entire LLM
generation. The spinner only appeared for a fraction of a second while rendering
the already-available text.

**How it was fixed:**

```python
# AFTER (fixed)
# The LLM call is now INSIDE the spinner block:
with st.spinner("🧠 Generating answer..."):
    answer = answer_chain.invoke({"context": context_text, "question": user_query})

# The display section is now spinner-free (answer is already computed):
with col3:
    st.subheader("✨ Generated Answer")
    st.success("✓ Answer Generated")
    st.markdown(answer)
```

The `invoke()` call is now wrapped by the spinner, so users see "🧠 Generating
answer..." for the entire duration of the LLM call. The result display is
separated from the spinner since it's instantaneous.

**Status:** ✅ Resolved

---

### Problem 4: BM25 Sparse Index Built In-Memory at Runtime

**Severity:** 🟡 Medium — slow first load, excessive RAM usage

**File:** `app/streamlit_app.py`, session initialization block

**What was wrong:**

```python
# BEFORE (inefficient)
if "doc_records" not in st.session_state:
    with st.spinner("Preparing sparse index..."):
        doc_records = extract_doc_records(vectorstore)
        ...
        bm25_index = build_bm25_index(doc_records) if doc_records else None
```

On every fresh Streamlit session (or after a server restart), the app:
1. Extracts every document from the FAISS docstore into memory.
2. Tokenizes every single document's text (regex-based word splitting).
3. Builds a full BM25Okapi index from the tokenized corpus.

For a corpus of ~75k chunks, this takes several seconds and consumes significant
RAM. While the result was cached in `st.session_state` (so it only ran once per
session), it still meant:
- Every cold start of the app was noticeably slow.
- The tokenization + BM25 build consumed memory proportional to the entire corpus.
- There was no way to pre-compute and share the index across sessions.

**How it was fixed (two-part fix):**

**Part A — New offline pipeline script:**

Created `pipeline/embedding/14_build_bm25_index.py` that:
- Loads the FAISS vectorstore (same as the app does).
- Extracts all document records from the docstore.
- Tokenizes the full corpus and builds the BM25Okapi index.
- Saves the index as a pickle file to `artifacts/vector/bm25_index/bm25_YYYYMMDD_HHMMSS.pkl`.
- Generates a report in `data/crawl/reports/`.
- Runs a verification query to confirm the index works.

This script should be run **after** script 13 (FAISS build) during the offline
pipeline. It adds ~5–10 seconds to the pipeline but saves that time on every app
startup.

**Part B — App loads pre-built index with fallback:**

```python
# AFTER (fixed)
if "doc_records" not in st.session_state:
    with st.spinner("Loading document records..."):
        doc_records = extract_doc_records(vectorstore)
        key_to_id, id_to_record = build_record_maps(doc_records)
        ...

    # Try loading pre-built BM25 index first; fall back to in-memory build
    with st.spinner("Loading BM25 index..."):
        prebuilt = load_prebuilt_bm25()
        if prebuilt is not None:
            st.session_state.bm25_index = prebuilt
        elif doc_records:
            st.session_state.bm25_index = build_bm25_index(doc_records)
        else:
            st.session_state.bm25_index = None
```

The app now attempts to load the pre-built BM25 pickle first (instant). If the
pickle doesn't exist (e.g., the user hasn't run script 14 yet), it gracefully
falls back to the old in-memory build so nothing breaks.

**Status:** ✅ Resolved

---

## 3. Files Modified

| File | Change |
|---|---|
| `app/streamlit_app.py` | Fixed API key validation, LLM model string, spinner placement, and BM25 loading logic |
| `pipeline/embedding/14_build_bm25_index.py` | **New file** — offline BM25 index builder for the data pipeline |

---

## 4. Updated Pipeline Execution Order

The full data pipeline now includes one additional step (script 14):

```
# Phase 1: Crawl & Clean
python pipeline/crawl/stage00_crawl_sitemap_in_parallel.py
python pipeline/crawl/stage01_trim_crawled_output_files.py
python pipeline/crawl/stage02_remove_image_lines_from_crawled_output.py
python pipeline/crawl/stage03_remove_samarth_lines_from_crawled_output.py
python pipeline/crawl/stage04_remove_gymkhana_section.py
python pipeline/crawl/stage06_tfidf_similarity_analysis.py
python pipeline/crawl/stage07_smart_cleanup.py
python pipeline/crawl/stage08_project_inventory_report.py

# Phase 2: Asset Download & Extraction
python pipeline/crawl/09_download_assets_from_crawled_output.py
python pipeline/crawl/10_extract_from_downloaded_pdfs.py

# Phase 3: Chunking
python pipeline/chunking/01_chunk_crawled_output.py

# Phase 4: Embedding & Indexing
python pipeline/embedding/12_make_documents.py
python pipeline/embedding/13_embed_and_build_faiss.py
python pipeline/embedding/14_build_bm25_index.py    ← NEW

# Run the app
streamlit run app/streamlit_app.py
```

---

## 5. Additional Work Performed on 30 September

- **Full data wipe:** All contents of `data/` and `artifacts/` were deleted to
  prepare for a complete fresh pipeline run from scratch.
- **Crawl script enhancement:** `stage00_crawl_sitemap_in_parallel.py` was
  modified to process URLs in batches of 30 and print live progress
  (`[completed/total] (percent%)`) to the terminal, along with an enhanced
  summary report at the end of the run.
- **Empty folder structure recreated:** After the wipe, all required directories
  (`data/raw/`, `data/crawl/raw/crawled_output/`, `artifacts/vector/faiss_index/`,
  etc.) were recreated as empty directories so scripts can run without
  "directory not found" errors.

---

## 6. Streamlit Community Cloud Deployment Incident — 3 December 2026

### Problem 5: Retrieval Index Files Missing From the Deployed Repository

**Severity:** 🔴 High — the application could not start

**Affected deployment:** `coeptech-llm-rag.streamlit.app`

**Observed error:**

```text
RuntimeError: Error in faiss::FileIOReader::FileIOReader(const char*)
could not open
/mount/src/coep_rag_prototyping/artifacts/vector/faiss_index/index.faiss
for reading: No such file or directory
```

**What was wrong:**

The source code deployed successfully from GitHub, but the generated retrieval
indexes were excluded by `.gitignore`. The Streamlit app calls
`FAISS.load_local()` during startup and requires the exact index files produced
by the offline data pipeline. Without them, initialization stops before the app
can answer a query.

The required runtime artifacts were:

| File | Approximate size | Purpose |
|---|---:|---|
| `artifacts/vector/faiss_index/index.faiss` | 348 MB | Dense vector search index |
| `artifacts/vector/faiss_index/index.pkl` | 115 MB | LangChain document store, metadata, and vector-to-document mapping |
| `artifacts/vector/bm25_index/bm25_20261002_192721.pkl` | 23 MB | Prebuilt BM25 keyword-search index |

Ordinary Git was not suitable because GitHub rejects individual Git objects
larger than 100 MB. A force push would not bypass that limit.

**How it was fixed:**

1. A separate branch named `rag-prototype-lfs` was created so that `main`
   remained unchanged.
2. Git LFS was configured locally for the repository.
3. `.gitattributes` was added with LFS tracking rules for the FAISS and BM25
   index extensions and paths.
4. `.gitignore` was narrowed to continue excluding other generated artifacts
   while allowing only the two runtime index directories.
5. The three retrieval files were committed as Git LFS objects and pushed to
   GitHub.

The LFS upload completed successfully:

```text
Uploading LFS objects: 100% (3/3), 510 MB, done.
rag-prototype-lfs -> rag-prototype-lfs
```

**Deployment configuration:**

| Setting | Value |
|---|---|
| Repository | `sujalvairagi/COEP_RAG_PROTOTYPING` |
| Branch | `rag-prototype-lfs` |
| Main file path | `app/streamlit_app.py` |
| Python version | `3.12` |
| Secret | `GROQ_API_KEY` configured in Streamlit Secrets, never committed to Git |

**Verification:**

- GitHub accepted the new branch and all three LFS objects.
- `git lfs ls-files` lists the FAISS and BM25 files as LFS-managed objects.
- The branch commit is `95e4333` (`Add retrieval indexes with Git LFS`).
- Final Streamlit verification requires selecting `rag-prototype-lfs` as the
  deployment branch and confirming that Community Cloud downloads the LFS
  objects during its next build.

**Status:** 🟡 Resolution implemented; Streamlit redeployment verification pending

### Remaining Deployment Risk: Oversized Dependency Installation

The deployment log showed that `requirements.txt` resolved 283 packages and
downloaded large CUDA components even though Streamlit Community Cloud runs the
app on CPU. This did not cause the missing-index exception, but it increases
build time, storage use, and the chance of exceeding Community Cloud resource
limits. The next deployment-hardening task is to replace the development-wide
requirements file with a minimal, pinned runtime dependency list and a CPU-only
PyTorch installation strategy.
