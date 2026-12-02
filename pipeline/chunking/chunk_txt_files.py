#!/usr/bin/env python3
"""
Chunk TXT files in a directory, preserving file boundaries and section structure.
Outputs JSONL chunks suitable for embedding.

NOTE: this is an alternate/experimental chunker (JSONL output, paired with
build_faiss_index.py). It is NOT what produced the FAISS index currently shipped
in artifacts/vector/faiss_index/ — that index was built via
01_chunk_crawled_output.py -> 12_make_documents.py -> 13_embed_and_build_faiss.py.
Use this pair only if you want to try the alternate chunking scheme.
"""

from __future__ import annotations

import argparse
import json
import os
import re
from pathlib import Path
from typing import Iterable, List, Dict, Any

ASSET_START = "===== EXTRACTED ASSET START ====="
ASSET_END = "===== EXTRACTED ASSET END ====="

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_INPUT_DIR = PROJECT_ROOT / "data" / "raw"
DEFAULT_OUTPUT_FILE = PROJECT_ROOT / "artifacts" / "chunking" / "chunks.jsonl"


def iter_txt_files(root: Path) -> Iterable[Path]:
    for path in sorted(root.rglob("*.txt")):
        if path.is_file():
            yield path


def normalize_text(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    lines = [line.rstrip() for line in text.split("\n")]
    return "\n".join(lines)


def is_heading(line: str) -> bool:
    stripped = line.strip()
    if not stripped:
        return False
    if stripped.startswith("#"):
        return True
    if stripped.startswith("**") and stripped.endswith("**") and len(stripped) <= 120:
        return True
    if stripped.endswith(":") and len(stripped) <= 80:
        return True
    return False


def clean_heading(line: str) -> str:
    stripped = line.strip()
    stripped = re.sub(r"^#+\s*", "", stripped)
    if stripped.startswith("**") and stripped.endswith("**"):
        stripped = stripped.strip("*")
    return stripped.strip()


def split_blocks(lines: List[str]) -> List[Dict[str, Any]]:
    blocks: List[Dict[str, Any]] = []
    current: List[str] = []
    current_heading: str | None = None
    in_asset = False
    asset_buffer: List[str] = []

    def flush_current() -> None:
        nonlocal current
        if current:
            blocks.append(
                {
                    "text": "\n".join(current).strip(),
                    "heading": current_heading,
                    "is_asset": False,
                }
            )
            current = []

    for line in lines:
        if ASSET_START in line:
            flush_current()
            in_asset = True
            asset_buffer.append(line)
            continue

        if in_asset:
            asset_buffer.append(line)
            if ASSET_END in line:
                blocks.append(
                    {
                        "text": "\n".join(asset_buffer).strip(),
                        "heading": current_heading,
                        "is_asset": True,
                    }
                )
                asset_buffer = []
                in_asset = False
            continue

        if is_heading(line):
            flush_current()
            current_heading = clean_heading(line)
            current.append(line.strip())
            continue

        if not line.strip():
            flush_current()
            continue

        current.append(line)

    if asset_buffer:
        blocks.append(
            {
                "text": "\n".join(asset_buffer).strip(),
                "heading": current_heading,
                "is_asset": True,
            }
        )

    if current:
        blocks.append(
            {
                "text": "\n".join(current).strip(),
                "heading": current_heading,
                "is_asset": False,
            }
        )

    return [b for b in blocks if b["text"].strip()]


def split_long_block(text: str, max_tokens: int) -> List[str]:
    words = text.split()
    if len(words) <= max_tokens:
        return [text]
    chunks: List[str] = []
    start = 0
    while start < len(words):
        end = min(len(words), start + max_tokens)
        chunks.append(" ".join(words[start:end]))
        start = end
    return chunks


def build_chunks(
    blocks: List[Dict[str, Any]], max_tokens: int, overlap_tokens: int
) -> List[Dict[str, Any]]:
    chunks: List[Dict[str, Any]] = []
    current_text = ""
    current_tokens = 0
    current_heading: str | None = None
    current_is_asset = False

    for block in blocks:
        block_text = block["text"]
        parts = split_long_block(block_text, max_tokens)
        for part in parts:
            part_tokens = len(part.split())
            if current_tokens + part_tokens > max_tokens and current_text:
                chunks.append(
                    {
                        "text": current_text.strip(),
                        "heading": current_heading,
                        "is_asset": current_is_asset,
                        "token_count": current_tokens,
                    }
                )
                overlap_text = ""
                if overlap_tokens > 0:
                    overlap_text = " ".join(
                        current_text.split()[-overlap_tokens:]
                    )
                current_text = overlap_text
                current_tokens = len(current_text.split()) if current_text else 0
                current_heading = block.get("heading")
                current_is_asset = block.get("is_asset", False)

                if overlap_text:
                    current_text = overlap_text + "\n" + part
                    current_tokens = len(current_text.split())
                else:
                    current_text = part
                    current_tokens = part_tokens
            else:
                if current_text:
                    current_text = current_text + "\n" + part
                    current_tokens += part_tokens
                else:
                    current_text = part
                    current_tokens = part_tokens
                    current_heading = block.get("heading")
                current_is_asset = current_is_asset or block.get("is_asset", False)

    if current_text:
        chunks.append(
            {
                "text": current_text.strip(),
                "heading": current_heading,
                "is_asset": current_is_asset,
                "token_count": current_tokens,
            }
        )

    return chunks


def main() -> int:
    parser = argparse.ArgumentParser(description="Chunk TXT files into JSONL")
    parser.add_argument(
        "--input-dir",
        default=str(DEFAULT_INPUT_DIR),
        help="Directory containing TXT files",
    )
    parser.add_argument(
        "--output-file",
        default=str(DEFAULT_OUTPUT_FILE),
        help="Output JSONL file path",
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=450,
        help="Max tokens per chunk (approx by word count)",
    )
    parser.add_argument(
        "--overlap",
        type=int,
        default=60,
        help="Overlap tokens between chunks (approx by word count)",
    )
    args = parser.parse_args()

    input_dir = Path(args.input_dir)
    output_file = Path(args.output_file)
    output_file.parent.mkdir(parents=True, exist_ok=True)

    total_files = 0
    skipped_empty = 0
    total_chunks = 0

    with output_file.open("w", encoding="utf-8") as out_f:
        for path in iter_txt_files(input_dir):
            total_files += 1
            text = path.read_text(encoding="utf-8", errors="replace")
            text = normalize_text(text)
            if not text.strip():
                skipped_empty += 1
                continue

            lines = text.split("\n")
            blocks = split_blocks(lines)
            if not blocks:
                skipped_empty += 1
                continue

            chunks = build_chunks(blocks, args.max_tokens, args.overlap)
            rel_path = path.relative_to(input_dir).as_posix()

            for idx, chunk in enumerate(chunks, start=1):
                payload = {
                    "source_file": rel_path,
                    "chunk_id": idx,
                    "heading": chunk.get("heading"),
                    "is_asset": chunk.get("is_asset", False),
                    "token_count": chunk.get("token_count", 0),
                    "text": chunk.get("text", ""),
                }
                out_f.write(json.dumps(payload, ensure_ascii=True) + "\n")
                total_chunks += 1

    print(
        "Processed {files} files, skipped {skipped} empty, wrote {chunks} chunks to {out}".
        format(
            files=total_files,
            skipped=skipped_empty,
            chunks=total_chunks,
            out=os.fspath(output_file),
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
