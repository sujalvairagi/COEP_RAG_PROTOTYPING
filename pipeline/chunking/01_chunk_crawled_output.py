"""
01_chunk_crawled_output.py
--------------------------
Fast structure-aware chunker for COEP Tech RAG pipeline.
This is the chunker actually used to build the current artifacts/vector/faiss_index —
its chunks_txt/ output feeds 12_make_documents.py -> 13_embed_and_build_faiss.py.

Output: artifacts/chunking/chunks_txt/
    - one .txt per chunk (page_content only)
    - one _metadata.txt per chunk (source_site + asset_url)

Install: pip install tqdm
"""

from __future__ import annotations

import json
import re
import os
import hashlib
from datetime import datetime
from pathlib import Path
from multiprocessing import Pool, cpu_count
from tqdm import tqdm

# ── PATHS ─────────────────────────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parents[2]
CRAWLED_DIR = PROJECT_ROOT / "data" / "raw"
OUTPUT_DIR = PROJECT_ROOT / "artifacts" / "chunking" / "chunks_txt"
REPORTS_DIR = PROJECT_ROOT / "data" / "crawl" / "reports"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
REPORTS_DIR.mkdir(parents=True, exist_ok=True)

# ── CONFIG ────────────────────────────────────────────────────────────────────
TARGET_WORDS     = 200
MAX_WORDS        = 280
OVERLAP_WORDS    = 15
TABLE_MAX_ROWS   = 15
TABLE_SPLIT_ROWS = 12
MIN_WORDS        = 8

# ── CONSTANTS ─────────────────────────────────────────────────────────────────
ASSET_START = "===== EXTRACTED ASSET START ====="
ASSET_END   = "===== EXTRACTED ASSET END ====="

DOMAIN_MAP = {
    "academics"     : "academics",
    "admissions"    : "admissions",
    "hostel"        : "hostel",
    "facilities"    : "facilities",
    "useful-links"  : "notices",
    "student-corner": "student",
    "about-us"      : "about",
    "research"      : "research",
    "placements"    : "placements",
    "annual"        : "reports",
    "faculty"       : "faculty",
}

SKIP_LINE_PATTERNS = [
    "[no extractable content found]",
    "[pdf_extracted_failed",
]

ASSET_META_PREFIXES = (
    "asset_rel:", "asset_marker:", "asset_url:", "source_file:",
    "extracted_at:", "warnings:", "## metadata", "asset_type:",
    "extraction_strategy:", "confidence:", "table_count:",
    "elapsed_ms:", "page_count:",
)

# ── HELPERS ───────────────────────────────────────────────────────────────────

def word_count(text: str) -> int:
    return len(text.split())

def infer_domain(filename: str) -> str:
    lower = filename.lower()
    for key, domain in DOMAIN_MAP.items():
        if key in lower:
            return domain
    return "general"

def infer_url(stem: str) -> str:
    if re.search(r'_e[0-9a-f]_[0-9a-f]', stem):
        return "https://www.coeptech.ac.in/"
    return "https://www.coeptech.ac.in/" + stem.replace("_", "/") + "/"

def is_header(line: str) -> bool:
    return bool(re.match(r"^#{1,6}\s+", line.strip()))

def is_table_row(line: str) -> bool:
    s = line.strip()
    return (
        (s.startswith("|") and s.count("|") >= 2) or
        (s.count("|") >= 3 and not s.startswith("#") and not s.startswith("**"))
    )

def is_separator_row(line: str) -> bool:
    return bool(re.match(r"^\|[\s\-\|:]+\|", line.strip()))

def is_fragment_table(rows: list[str]) -> bool:
    if len(rows) > 2:
        return False
    pipes = [r.count("|") for r in rows]
    return max(pipes) <= 2 if pipes else True

def is_numbered_list(text: str) -> bool:
    return bool(re.search(r'(^|\s)\d{1,2}\.\s', text)) and text.count('. ') >= 3

def split_sentences(text: str) -> list[str]:
    parts = re.split(r'(?<=[.!?])\s+(?=[A-Z0-9])', text.strip())
    return [p.strip() for p in parts if p.strip()]

def should_skip_line(line: str) -> bool:
    low = line.strip().lower()
    return any(low.startswith(p) for p in SKIP_LINE_PATTERNS)

# ── ASSET METADATA ────────────────────────────────────────────────────────────

def parse_asset_meta(lines: list[str]) -> dict:
    meta = {}
    for line in lines[:20]:
        for key in ("asset_url", "asset_type", "extracted_at", "source_file", "asset_rel"):
            if line.startswith(f"{key}:"):
                meta[key] = line.split(":", 1)[1].strip()
    return meta

# ── TABLE CHUNKER ─────────────────────────────────────────────────────────────

def chunk_table(rows: list[str], context: str) -> list[tuple[str, bool]]:
    if is_fragment_table(rows):
        return []

    header    = rows[0] if rows else ""
    data_rows = [r for r in rows if not is_separator_row(r)]
    if not data_rows:
        return []

    col_count = max(header.count("|") - 1, 1)
    sep       = "| " + " | ".join(["---"] * col_count) + " |"

    has_merged = any(
        re.match(r"^\|\s*\|", r.strip()) or r.strip().startswith("||")
        for r in rows
    )

    prefix = f"{context}\n" if context else ""

    if len(data_rows) <= TABLE_MAX_ROWS:
        text = prefix + "\n".join([header, sep] + data_rows[1:])
        return [(text, has_merged)]

    chunks_out = []
    body = data_rows[1:]
    for i in range(0, len(body), TABLE_SPLIT_ROWS):
        batch = body[i:i + TABLE_SPLIT_ROWS]
        text  = prefix + "\n".join([header, sep] + batch)
        chunks_out.append((text, has_merged))
    return chunks_out

# ── TEXT CHUNKER ──────────────────────────────────────────────────────────────

def chunk_text(text: str) -> list[str]:
    text = text.strip()
    if not text:
        return []

    if is_numbered_list(text):
        items = re.split(r'(?=\s\d{1,2}\.\s)', text)
        items = [i.strip() for i in items if i.strip()]
        chunks_out   = []
        current_items = []
        current_wc   = 0
        for item in items:
            iwc = word_count(item)
            if current_wc + iwc > TARGET_WORDS and current_items:
                joined = " ".join(current_items)
                if word_count(joined) >= MIN_WORDS:
                    chunks_out.append(joined)
                current_items = []
                current_wc   = 0
            current_items.append(item)
            current_wc += iwc
        if current_items:
            joined = " ".join(current_items)
            if word_count(joined) >= MIN_WORDS:
                chunks_out.append(joined)
        return chunks_out

    if word_count(text) <= TARGET_WORDS:
        return [text] if word_count(text) >= MIN_WORDS else []

    sentences  = split_sentences(text)
    if not sentences:
        return [text] if word_count(text) >= MIN_WORDS else []

    chunks_out = []
    current    = []
    current_wc = 0

    for sent in sentences:
        swc = word_count(sent)
        if current_wc + swc > TARGET_WORDS and current:
            chunk_str = " ".join(current)
            if word_count(chunk_str) >= MIN_WORDS:
                chunks_out.append(chunk_str)
            overlap    = []
            overlap_wc = 0
            for s in reversed(current):
                swc2 = word_count(s)
                if overlap_wc + swc2 <= OVERLAP_WORDS:
                    overlap.insert(0, s)
                    overlap_wc += swc2
                else:
                    break
            current    = overlap
            current_wc = overlap_wc
        current.append(sent)
        current_wc += swc

    if current:
        final = " ".join(current)
        if word_count(final) >= MIN_WORDS:
            chunks_out.append(final)

    return chunks_out

# ── BLOCK SPLITTER ────────────────────────────────────────────────────────────

def split_blocks(text: str) -> list[dict]:
    lines      = text.splitlines()
    blocks     = []
    page_lines = []
    i          = 0

    while i < len(lines):
        line = lines[i]
        if line.strip() == ASSET_START:
            if page_lines:
                blocks.append({"type": "page", "lines": page_lines[:]})
                page_lines = []
            asset_lines = []
            i += 1
            while i < len(lines) and lines[i].strip() != ASSET_END:
                asset_lines.append(lines[i])
                i += 1
            blocks.append({
                "type" : "asset",
                "lines": asset_lines,
                "meta" : parse_asset_meta(asset_lines)
            })
        else:
            page_lines.append(line)
        i += 1

    if page_lines:
        blocks.append({"type": "page", "lines": page_lines})

    return blocks

# ── LINES → CHUNKS ────────────────────────────────────────────────────────────

def lines_to_chunks(
    lines     : list[str],
    base_meta : dict,
    is_asset  : bool
) -> list[dict]:

    chunks      = []
    i           = 0
    last_header = ""
    pending     = []
    prefix      = "asset_" if is_asset else ""

    def flush_pending():
        nonlocal pending
        if not pending:
            return
        text = " ".join(pending).strip()
        text = re.sub(r'\s+', ' ', text)
        for chunk_str in chunk_text(text):
            if word_count(chunk_str) >= MIN_WORDS:
                display = f"{last_header}\n{chunk_str}".strip() if last_header else chunk_str
                chunks.append({
                    **base_meta,
                    "text"            : display,
                    "block_type"      : f"{prefix}text",
                    "has_merged_cells": False,
                    "section_header"  : last_header,
                })
        pending = []

    clean_lines = []
    for line in lines:
        if should_skip_line(line):
            continue
        if any(line.strip().startswith(p) for p in ASSET_META_PREFIXES):
            continue
        clean_lines.append(line)

    while i < len(clean_lines):
        line      = clean_lines[i]
        next_line = clean_lines[i + 1] if i + 1 < len(clean_lines) else ""

        if is_header(line):
            flush_pending()
            last_header = line.strip()
            pending     = []
            i += 1
            continue

        if is_table_row(line) and (is_table_row(next_line) or is_separator_row(next_line)):
            flush_pending()
            table_rows = []
            while i < len(clean_lines) and (
                is_table_row(clean_lines[i]) or
                is_separator_row(clean_lines[i]) or
                clean_lines[i].strip() == ""
            ):
                if clean_lines[i].strip():
                    table_rows.append(clean_lines[i])
                i += 1

            for tbl_text, has_merged in chunk_table(table_rows, last_header):
                if word_count(tbl_text) >= MIN_WORDS:
                    chunks.append({
                        **base_meta,
                        "text"            : tbl_text,
                        "block_type"      : f"{prefix}table",
                        "has_merged_cells": has_merged,
                        "section_header"  : last_header,
                    })
            continue

        stripped = line.strip()
        if stripped:
            pending.append(stripped)
        i += 1

    flush_pending()
    return chunks

# ── PROCESS ONE FILE ──────────────────────────────────────────────────────────

def process_file(txt_path: Path) -> tuple[list[dict], str, str]:
    try:
        text = txt_path.read_text(encoding="utf-8", errors="ignore")
    except (FileNotFoundError, OSError):
        try:
            from urllib.parse import unquote
            decoded = txt_path.parent / unquote(txt_path.name)
            text    = decoded.read_text(encoding="utf-8", errors="ignore")
        except Exception:
            return [], txt_path.name, txt_path.stem

    if not text.strip():
        return [], txt_path.name, txt_path.stem

    filename   = txt_path.name
    domain     = infer_domain(filename)
    source_url = infer_url(txt_path.stem)

    if word_count(text) < 60:
        return [{
            "page_content": text.strip(),
            "metadata": {
                "source_file"       : filename,
                "source_url"        : source_url,
                "domain"            : domain,
                "block_type"        : "text",
                "section_header"    : "",
                "has_merged_cells"  : False,
                "is_extracted_asset": False,
                "asset_url"         : None,
                "chunk_index"       : 0,
                "word_count"        : word_count(text),
            }
        }], txt_path.name, txt_path.stem

    blocks     = split_blocks(text)
    all_chunks = []
    idx        = 0

    for block in blocks:
        if block["type"] == "page":
            base = {
                "source_file"       : filename,
                "source_url"        : source_url,
                "domain"            : domain,
                "is_extracted_asset": False,
                "asset_url"         : None,
            }
            new = lines_to_chunks(block["lines"], base, is_asset=False)

        elif block["type"] == "asset":
            m = block.get("meta", {})
            base = {
                "source_file"       : filename,
                "source_url"        : source_url,
                "domain"            : domain,
                "is_extracted_asset": True,
                "asset_url"         : m.get("asset_url", ""),
                "asset_type"        : m.get("asset_type", ""),
                "extracted_at"      : m.get("extracted_at", ""),
            }
            new = lines_to_chunks(block["lines"], base, is_asset=True)
        else:
            continue

        for c in new:
            page_content = c.pop("text")
            lc_chunk = {
                "page_content": page_content,
                "metadata": {
                    **c,
                    "chunk_index": idx,
                    "word_count" : word_count(page_content),
                }
            }
            idx += 1
            all_chunks.append(lc_chunk)

    return all_chunks, txt_path.name, txt_path.stem

# ── MULTIPROCESSING WRAPPER ───────────────────────────────────────────────────

def _worker(path_str: str) -> tuple[list[dict], str, str, str]:
    path = Path(path_str)
    try:
        chunks, fname, fstem = process_file(path)
        return chunks, fname, fstem, ""
    except Exception as e:
        return [], path.name, path.stem, str(e)


def safe_stem(stem: str, max_len: int = 60) -> str:
    if len(stem) <= max_len:
        return stem
    digest = hashlib.md5(stem.encode("utf-8", errors="ignore")).hexdigest()[:8]
    return f"{stem[:max_len - 9]}_{digest}"

# ── MAIN ──────────────────────────────────────────────────────────────────────

def main():
    txt_files = sorted(CRAWLED_DIR.glob("*.txt"))
    txt_files = [f for f in txt_files if "analysis_output" not in str(f)]

    if not txt_files:
        raise FileNotFoundError(f"No .txt files in {CRAWLED_DIR}")

    ts          = datetime.now().strftime("%Y%m%d_%H%M%S")
    report_path = REPORTS_DIR / f"chunking_report_{ts}.txt"

    print(f"\nScript 11 — Structure-Aware Chunker")
    print(f"Files      : {len(txt_files)}")
    print(f"Workers    : {min(cpu_count(), 8)}")
    print(f"Output dir : {OUTPUT_DIR}\n")

    path_strs     = [str(f) for f in txt_files]
    workers       = min(cpu_count(), 8)
    total_chunks  = 0
    failed_files  = []
    domain_counts = {}
    block_counts  = {}

    start = datetime.now()

    with Pool(processes=workers) as pool:
        for result in tqdm(
            pool.imap(_worker, path_strs, chunksize=10),
            total=len(txt_files),
            desc="Chunking"
        ):
            chunks, fname, fstem, err = result

            if err:
                failed_files.append((fname, err))
                continue

            if not chunks:
                continue

            # ── Write one txt + one metadata txt per chunk ──
            for chunk in chunks:
                idx  = chunk["metadata"]["chunk_index"]
                meta = chunk["metadata"]

                base_name = f"{safe_stem(fstem)}_chunk_{idx:04d}"

                # Content file
                content_path = OUTPUT_DIR / f"{base_name}.txt"
                with content_path.open("w", encoding="utf-8") as f:
                    f.write(chunk["page_content"])

                # Metadata file — only 2 fields as requested
                meta_path = OUTPUT_DIR / f"{base_name}_metadata.txt"
                with meta_path.open("w", encoding="utf-8") as f:
                    f.write(f"source_site : {meta.get('source_url', '')}\n")
                    f.write(f"asset_url   : {meta.get('asset_url') or 'N/A'}\n")

                total_chunks += 1
                d  = meta.get("domain", "general")
                bt = meta.get("block_type", "text")
                domain_counts[d]  = domain_counts.get(d, 0) + 1
                block_counts[bt]  = block_counts.get(bt, 0) + 1

    elapsed = (datetime.now() - start).total_seconds()

    # ── Report ──
    with report_path.open("w", encoding="utf-8") as rpt:
        rpt.write("=" * 70 + "\n")
        rpt.write("CHUNKING REPORT — SCRIPT 11\n")
        rpt.write("=" * 70 + "\n")
        rpt.write(f"Generated  : {datetime.now().isoformat(timespec='seconds')}\n")
        rpt.write(f"Runtime    : {elapsed:.1f} seconds\n")
        rpt.write(f"Files      : {len(txt_files)}\n")
        rpt.write(f"Chunks     : {total_chunks}\n")
        rpt.write(f"Failed     : {len(failed_files)}\n\n")

        rpt.write("-" * 70 + "\n")
        rpt.write("BY BLOCK TYPE\n")
        rpt.write("-" * 70 + "\n")
        for bt, c in sorted(block_counts.items(), key=lambda x: -x[1]):
            rpt.write(f"  {bt:<25} : {c}\n")

        rpt.write("\n")
        rpt.write("-" * 70 + "\n")
        rpt.write("BY DOMAIN\n")
        rpt.write("-" * 70 + "\n")
        for d, c in sorted(domain_counts.items(), key=lambda x: -x[1]):
            rpt.write(f"  {d:<20} : {c}\n")

        if failed_files:
            rpt.write("\n")
            rpt.write("-" * 70 + "\n")
            rpt.write("FAILED FILES\n")
            rpt.write("-" * 70 + "\n")
            for fname, reason in failed_files:
                rpt.write(f"  {fname}\n  {reason}\n\n")

    print(f"\n{'='*50}")
    print(f"Done in    : {elapsed:.1f}s")
    print(f"Chunks     : {total_chunks}")
    print(f"Output dir : {OUTPUT_DIR}")
    print(f"Report     : {report_path}")


if __name__ == "__main__":
    main()