#!/usr/bin/env python3
"""Build a FAISS index from JSONL chunks using SentenceTransformers."""

from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path
from typing import Iterable, Dict, Any, List

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CHUNKS_FILE = PROJECT_ROOT / "artifacts" / "chunking" / "chunks.jsonl"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "artifacts" / "vector" / "faiss_index"


def iter_chunks(chunks_path: Path) -> Iterable[Dict[str, Any]]:
    with chunks_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                payload = json.loads(line)
            except json.JSONDecodeError:
                continue
            if not payload.get("text"):
                continue
            yield payload


def write_metadata(
    metadata_path: Path, rows: List[Dict[str, Any]], start_id: int
) -> int:
    current_id = start_id
    with metadata_path.open("a", encoding="utf-8") as f:
        for row in rows:
            row_out = {
                "vector_id": current_id,
                "source_file": row.get("source_file"),
                "chunk_id": row.get("chunk_id"),
                "heading": row.get("heading"),
                "is_asset": row.get("is_asset", False),
                "token_count": row.get("token_count", 0),
            }
            f.write(json.dumps(row_out, ensure_ascii=True) + "\n")
            current_id += 1
    return current_id


def main() -> int:
    parser = argparse.ArgumentParser(description="Build FAISS index from chunks")
    parser.add_argument(
        "--chunks-file",
        default=str(DEFAULT_CHUNKS_FILE),
        help="JSONL chunks file",
    )
    parser.add_argument(
        "--output-dir",
        default=str(DEFAULT_OUTPUT_DIR),
        help="Output directory for FAISS index and metadata",
    )
    parser.add_argument(
        "--model",
        default="sentence-transformers/all-mpnet-base-v2",
        help="SentenceTransformers model name",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=64,
        help="Embedding batch size",
    )
    parser.add_argument(
        "--normalize",
        action="store_true",
        help="Normalize embeddings to use cosine similarity",
    )
    args = parser.parse_args()

    chunks_file = Path(args.chunks_file)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    index_path = output_dir / "index.faiss"
    metadata_path = output_dir / "metadata.jsonl"
    meta_path = output_dir / "index_meta.json"

    model = SentenceTransformer(args.model)

    index = None
    total = 0
    vector_id = 0

    if metadata_path.exists():
        metadata_path.unlink()

    batch_texts: List[str] = []
    batch_rows: List[Dict[str, Any]] = []

    def flush_batch() -> None:
        nonlocal index, total, vector_id, batch_texts, batch_rows
        if not batch_texts:
            return
        embeddings = model.encode(
            batch_texts,
            batch_size=args.batch_size,
            show_progress_bar=False,
            normalize_embeddings=args.normalize,
        )
        embeddings = np.asarray(embeddings, dtype="float32")
        if index is None:
            dim = embeddings.shape[1]
            if args.normalize:
                index = faiss.IndexFlatIP(dim)
            else:
                index = faiss.IndexFlatL2(dim)
        index.add(embeddings)
        vector_id = write_metadata(metadata_path, batch_rows, vector_id)
        total += len(batch_texts)
        batch_texts = []
        batch_rows = []

    for payload in iter_chunks(chunks_file):
        batch_texts.append(payload.get("text", ""))
        batch_rows.append(payload)
        if len(batch_texts) >= args.batch_size:
            flush_batch()

    flush_batch()

    if index is None:
        raise SystemExit("No chunks found to index.")

    faiss.write_index(index, str(index_path))

    meta = {
        "model": args.model,
        "normalize": bool(args.normalize),
        "index_type": type(index).__name__,
        "vectors": total,
        "created_at": datetime.utcnow().strftime("%Y-%m-%dT%H:%M:%SZ"),
        "chunks_file": str(chunks_file.as_posix()),
    }
    meta_path.write_text(json.dumps(meta, ensure_ascii=True, indent=2), encoding="utf-8")

    print(
        "Indexed {count} vectors into {index_path}".format(
            count=total, index_path=index_path
        )
    )
    print("Metadata written to {path}".format(path=metadata_path))
    print("Index meta written to {path}".format(path=meta_path))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
