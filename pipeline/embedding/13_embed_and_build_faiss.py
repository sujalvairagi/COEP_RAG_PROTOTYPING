"""
13_embed_and_build_faiss.py
---------------------------
Loads documents from script 12 output.
Embeds using BAAI/bge-base-en-v1.5 with normalized vectors (matches the app).
Builds a LangChain FAISS index and saves everything for retrieval.

Output:
    artifacts/vector/faiss_index/index.faiss
    artifacts/vector/faiss_index/index.pkl
    data/crawl/reports/embedding_report_YYYYMMDD_HHMMSS.txt

Install:
    pip install langchain langchain-community langchain-huggingface faiss-cpu
"""

from __future__ import annotations

import os
import pickle
import time
from datetime import datetime
from pathlib import Path

import torch

try:
    from langchain.schema import Document
except Exception:  # pragma: no cover - fallback for newer langchain installs
    from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

# --- PATHS ---
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DOCS_DIR = PROJECT_ROOT / "artifacts" / "documents"
FAISS_DIR = PROJECT_ROOT / "artifacts" / "vector" / "faiss_index"
REPORTS_DIR = PROJECT_ROOT / "data" / "crawl" / "reports"
FAISS_DIR.mkdir(parents=True, exist_ok=True)
REPORTS_DIR.mkdir(parents=True, exist_ok=True)

# --- CONFIG ---
MODEL_NAME = "BAAI/bge-base-en-v1.5"
DEVICE = os.getenv("RAG_EMBEDDING_DEVICE", "cuda").strip().lower()
EMBEDDING_BATCH_SIZE = 32


def load_latest_documents() -> tuple[list[Document], Path]:
    """Load the most recent documents pickle from artifacts/documents."""
    pkl_files = sorted(DOCS_DIR.glob("documents_*.pkl"))
    if not pkl_files:
        raise FileNotFoundError(
            f"No documents pickle found in {DOCS_DIR}\n"
            "Run script 12 first."
        )
    latest = pkl_files[-1]
    print(f"Loading documents from: {latest.name}")
    with latest.open("rb") as f:
        docs = pickle.load(f)
    print(f"Loaded {len(docs)} documents")
    return docs, latest


def build_vectorstore(docs: list[Document]) -> tuple[FAISS, float, str]:
    """Create a LangChain FAISS vectorstore from documents."""
    if DEVICE not in {"cuda", "cpu"}:
        raise ValueError(f"Unsupported RAG_EMBEDDING_DEVICE: {DEVICE!r}")
    if DEVICE == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA embedding was requested, but CUDA-enabled PyTorch is not available.\n"
            f"Installed PyTorch: {torch.__version__}\n"
            "Install the CUDA build documented in README.md, then rerun this stage."
        )

    device_name = torch.cuda.get_device_name(0) if DEVICE == "cuda" else "CPU"
    print(f"\nEmbedding {len(docs)} documents...")
    print(f"Model      : {MODEL_NAME}")
    print(f"Device     : {DEVICE} ({device_name})")
    print(f"Batch size : {EMBEDDING_BATCH_SIZE}")
    embeddings = HuggingFaceEmbeddings(
        model_name=MODEL_NAME,
        model_kwargs={"device": DEVICE},
        show_progress=True,
        encode_kwargs={
            "normalize_embeddings": True,
            "batch_size": EMBEDDING_BATCH_SIZE,
        },
    )

    start = time.time()
    vectorstore = FAISS.from_documents(docs, embeddings)
    elapsed = time.time() - start
    print(f"Embedding complete in {elapsed:.1f}s")
    return vectorstore, elapsed, device_name


def save_vectorstore(vectorstore: FAISS) -> None:
    """Save the FAISS index + docstore to artifacts/vector/faiss_index."""
    vectorstore.save_local(str(FAISS_DIR))
    print(f"\nFAISS index saved : {FAISS_DIR}")


def verify_vectorstore(vectorstore: FAISS) -> None:
    """Run a quick test query to verify the index works correctly."""
    test_query = "who is the vice chancellor of COEP"
    print(f"\nVerification query: '{test_query}'")

    results = vectorstore.similarity_search_with_score(test_query, k=3)

    print("\nTop 3 results:")
    for rank, (doc, score) in enumerate(results, 1):
        text = doc.page_content[:120].replace("\n", " ")
        print(f"\n  Rank {rank} (score: {score:.4f})")
        print(f"  Source : {doc.metadata.get('source_site', 'N/A')}")
        print(f"  Text   : {text}...")


def main() -> None:
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    start = time.time()

    # --- Load documents ---
    docs, source_file = load_latest_documents()

    # --- Build vectorstore ---
    vectorstore, embed_time, device_name = build_vectorstore(docs)

    # --- Save ---
    save_vectorstore(vectorstore)

    # --- Verify ---
    verify_vectorstore(vectorstore)

    total_time = time.time() - start
    vector_count = getattr(vectorstore.index, "ntotal", 0)

    # --- Report ---
    report_path = REPORTS_DIR / f"embedding_report_{ts}.txt"
    with report_path.open("w", encoding="utf-8") as rpt:
        rpt.write("=" * 60 + "\n")
        rpt.write("EMBEDDING REPORT — SCRIPT 13\n")
        rpt.write("=" * 60 + "\n")
        rpt.write(f"Generated      : {datetime.now().isoformat(timespec='seconds')}\n")
        rpt.write(f"Model          : {MODEL_NAME}\n")
        rpt.write(f"Device         : {DEVICE} ({device_name})\n")
        rpt.write(f"Batch size     : {EMBEDDING_BATCH_SIZE}\n")
        rpt.write("Normalized     : true\n")
        rpt.write(f"Source file    : {source_file.name}\n")
        rpt.write(f"Documents      : {len(docs)}\n")
        rpt.write(f"Vectors indexed: {vector_count}\n\n")
        rpt.write(f"Embed time     : {embed_time:.1f}s\n")
        rpt.write(f"Total time     : {total_time:.1f}s\n\n")
        rpt.write(f"FAISS dir      : {FAISS_DIR}\n")

    print(f"\n{'='*50}")
    print(f"Total time : {total_time:.1f}s")
    print(f"Report     : {report_path}")
    print(f"\nDone. FAISS index ready for retrieval.")


if __name__ == "__main__":
    main()
