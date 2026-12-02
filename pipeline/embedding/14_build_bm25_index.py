"""
14_build_bm25_index.py
-----------------------
Pre-builds a BM25Okapi sparse index from the FAISS vectorstore docstore.
Saves the index as a pickle so the Streamlit app can load it instantly
instead of tokenizing every document at startup.

Output:
    artifacts/vector/bm25_index/bm25_YYYYMMDD_HHMMSS.pkl
    data/crawl/reports/bm25_report_YYYYMMDD_HHMMSS.txt

Run AFTER script 13 (embed_and_build_faiss.py).

Install: pip install rank-bm25 langchain langchain-community langchain-huggingface
"""

from __future__ import annotations

import pickle
import re
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List

from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from rank_bm25 import BM25Okapi

# --- PATHS ---
PROJECT_ROOT = Path(__file__).resolve().parents[2]
FAISS_DIR = PROJECT_ROOT / "artifacts" / "vector" / "faiss_index"
BM25_DIR = PROJECT_ROOT / "artifacts" / "vector" / "bm25_index"
REPORTS_DIR = PROJECT_ROOT / "data" / "crawl" / "reports"
BM25_DIR.mkdir(parents=True, exist_ok=True)
REPORTS_DIR.mkdir(parents=True, exist_ok=True)

MODEL_NAME = "BAAI/bge-base-en-v1.5"


def tokenize(text: str) -> List[str]:
    return re.findall(r"\b\w+\b", text.lower())


def extract_doc_records(vectorstore: FAISS) -> List[Dict[str, Any]]:
    docstore_dict = getattr(vectorstore.docstore, "_dict", {}) or {}
    index_to_docstore_id = getattr(vectorstore, "index_to_docstore_id", {})
    records: List[Dict[str, Any]] = []

    if isinstance(index_to_docstore_id, dict):
        for idx in sorted(index_to_docstore_id.keys()):
            doc_id = index_to_docstore_id[idx]
            doc = docstore_dict.get(doc_id)
            if doc is not None:
                records.append({"doc_id": doc_id, "doc": doc, "index": idx})
    elif isinstance(index_to_docstore_id, list):
        for idx, doc_id in enumerate(index_to_docstore_id):
            doc = docstore_dict.get(doc_id)
            if doc is not None:
                records.append({"doc_id": doc_id, "doc": doc, "index": idx})
    else:
        for doc_id, doc in docstore_dict.items():
            records.append({"doc_id": doc_id, "doc": doc, "index": None})

    return records


def main() -> None:
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    start = time.time()

    # --- Load FAISS vectorstore ---
    print(f"\nScript 14 — BM25 Index Builder")
    print(f"Loading FAISS index from: {FAISS_DIR}")

    if not (FAISS_DIR / "index.faiss").exists():
        raise FileNotFoundError(
            f"No FAISS index found in {FAISS_DIR}\n"
            "Run script 13 first."
        )

    embeddings = HuggingFaceEmbeddings(
        model_name=MODEL_NAME,
        encode_kwargs={"normalize_embeddings": True},
    )
    vectorstore = FAISS.load_local(
        str(FAISS_DIR),
        embeddings,
        allow_dangerous_deserialization=True,
    )

    # --- Extract document records ---
    print("Extracting document records from docstore...")
    records = extract_doc_records(vectorstore)
    print(f"Found {len(records)} documents")

    if not records:
        raise ValueError("No documents found in the FAISS docstore.")

    # --- Build BM25 index ---
    print(f"\nTokenizing {len(records)} documents for BM25...")
    tokenize_start = time.time()
    corpus = [tokenize(rec["doc"].page_content) for rec in records]
    tokenize_time = time.time() - tokenize_start
    print(f"Tokenization complete in {tokenize_time:.1f}s")

    print("Building BM25Okapi index...")
    bm25_start = time.time()
    bm25_index = BM25Okapi(corpus)
    bm25_time = time.time() - bm25_start
    print(f"BM25 index built in {bm25_time:.1f}s")

    # --- Save pickle ---
    pkl_path = BM25_DIR / f"bm25_{ts}.pkl"
    with pkl_path.open("wb") as f:
        pickle.dump(bm25_index, f)
    pkl_size_mb = pkl_path.stat().st_size / (1024 * 1024)
    print(f"\nBM25 index saved: {pkl_path} ({pkl_size_mb:.2f} MB)")

    # --- Verify ---
    print(f"\nVerification: testing BM25 query...")
    test_query = "who is the vice chancellor of COEP"
    scores = bm25_index.get_scores(tokenize(test_query))
    ranked = sorted(enumerate(scores), key=lambda x: x[1], reverse=True)
    print(f"Query: '{test_query}'")
    print(f"Top 3 results:")
    for rank, (idx, score) in enumerate(ranked[:3], start=1):
        text = records[idx]["doc"].page_content[:100].replace("\n", " ")
        print(f"  Rank {rank} (score: {score:.4f}): {text}...")

    total_time = time.time() - start

    # --- Report ---
    report_path = REPORTS_DIR / f"bm25_report_{ts}.txt"
    avg_tokens = sum(len(c) for c in corpus) / max(len(corpus), 1)
    with report_path.open("w", encoding="utf-8") as rpt:
        rpt.write("=" * 60 + "\n")
        rpt.write("BM25 INDEX REPORT — SCRIPT 14\n")
        rpt.write("=" * 60 + "\n")
        rpt.write(f"Generated       : {datetime.now().isoformat(timespec='seconds')}\n")
        rpt.write(f"Documents       : {len(records)}\n")
        rpt.write(f"Avg tokens/doc  : {avg_tokens:.1f}\n")
        rpt.write(f"Tokenize time   : {tokenize_time:.1f}s\n")
        rpt.write(f"BM25 build time : {bm25_time:.1f}s\n")
        rpt.write(f"Total time      : {total_time:.1f}s\n")
        rpt.write(f"Index size      : {pkl_size_mb:.2f} MB\n\n")
        rpt.write(f"Pickle path     : {pkl_path}\n")

    print(f"\n{'='*50}")
    print(f"Total time : {total_time:.1f}s")
    print(f"Report     : {report_path}")
    print(f"\nDone. BM25 index ready for the app.")


if __name__ == "__main__":
    main()
