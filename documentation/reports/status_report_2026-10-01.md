# RAG_Prototype_2 — Embedding Model Upgrade Status Report

**Date:** 1 October 2026  
**Project:** Hybrid RAG Query System for College of Engineering, Pune (CoEP) website data  
**Author:** Sujal Vairagi

---

## 1. Change Summary

The dense embedding model was upgraded from
`sentence-transformers/all-MiniLM-L6-v2` to `BAAI/bge-base-en-v1.5`.
Embedding normalization is now enabled during both document indexing and query
retrieval so the app and FAISS build use the same vector representation.

This model was selected as the practical quality upgrade for the current
English-heavy CoEP website and document corpus. It provides stronger retrieval
representations than the previous compact MiniLM model while remaining more
reasonable for local CPU execution than larger multilingual models such as
`BAAI/bge-m3`.

## 2. Files Changed

| File | Change |
|---|---|
| `app/streamlit_app.py` | Loads `BAAI/bge-base-en-v1.5` with normalized query embeddings |
| `pipeline/embedding/13_embed_and_build_faiss.py` | Builds the FAISS index with normalized BGE Base document embeddings |
| `pipeline/embedding/14_build_bm25_index.py` | Uses the matching BGE model when loading the FAISS vector store |
| `pipeline/run_full_pipeline.py` | Runs the offline BM25 build after the FAISS build |
| `README.md` | Documents the new embedding model and complete indexing sequence |

## 3. Compatibility Requirement

The previous MiniLM FAISS index is incompatible with BGE Base. MiniLM produces
384-dimensional vectors, while BGE Base produces 768-dimensional vectors, and
the models use different embedding spaces. The application and index builder
must always use the same model and normalization setting.

Any existing FAISS index must therefore be rebuilt before starting the updated
Streamlit application. Loading an old MiniLM index with the updated app will
fail because of the dimension mismatch or return invalid retrieval behavior.

## 4. Updated Indexing Sequence

After document extraction and chunking, run:

```powershell
python pipeline/embedding/12_make_documents.py
python pipeline/embedding/13_embed_and_build_faiss.py
python pipeline/embedding/14_build_bm25_index.py
```

Alternatively, run the complete pipeline with live terminal progress:

```powershell
python -u pipeline/run_full_pipeline.py
```

## 5. Current Status

- Source code configuration: **updated**
- App/index model consistency: **verified in code**
- Python syntax validation: **passed**
- New BGE model weights: **download on first execution if not already cached**
- BGE FAISS index: **not yet built; the current FAISS directory is empty**
- Retrieval quality comparison against MiniLM: **not yet evaluated**

The next required operation is a complete FAISS rebuild followed by retrieval
evaluation on representative CoEP questions. Because the current machine uses
CPU embeddings, the BGE build will take longer and produce a larger index than
the previous MiniLM build.

## 6. Validation

The modified Python files were compiled with `py_compile`, and the configured
model name and normalization settings were checked across the application,
FAISS builder, and BM25 builder. No full embedding build was performed as part
of this source configuration change.
