"""
12_make_documents.py
--------------------
Reads artifacts/chunking/chunks_txt/ (output of script 11)
Creates LangChain Documents with only 2 metadata fields:
    - source_site : page URL where content came from
    - asset_url   : PDF/DOCX URL if extracted from asset, else None

Saves to:
    artifacts/documents/documents_YYYYMMDD_HHMMSS.pkl  (for embedding)
    artifacts/documents/documents_YYYYMMDD_HHMMSS.json (human readable)

Install: pip install langchain tqdm
"""

from __future__ import annotations

import json
import pickle
from datetime import datetime
from pathlib import Path
from tqdm import tqdm

try:
    from langchain.schema import Document
except Exception:  # pragma: no cover - fallback for newer langchain installs
    from langchain_core.documents import Document

# ── PATHS ─────────────────────────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parents[2]
CHUNKS_DIR = PROJECT_ROOT / "artifacts" / "chunking" / "chunks_txt"
OUTPUT_DIR = PROJECT_ROOT / "artifacts" / "documents"
REPORTS_DIR = PROJECT_ROOT / "data" / "crawl" / "reports"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
REPORTS_DIR.mkdir(parents=True, exist_ok=True)


# ── HELPERS ───────────────────────────────────────────────────────────────────

def parse_metadata_file(meta_path: Path) -> dict:
    """
    Reads _metadata.txt file.
    Returns only source_site and asset_url.
    """
    meta = {
        "source_site": "",
        "asset_url"  : None,
    }
    try:
        for line in meta_path.read_text(encoding="utf-8").splitlines():
            if ":" in line:
                key, _, value = line.partition(":")
                key   = key.strip().lower().replace(" ", "_")
                value = value.strip()
                if key == "source_site":
                    meta["source_site"] = value
                elif key == "asset_url":
                    meta["asset_url"] = None if value in ("N/A", "", "None") else value
    except Exception as e:
        print(f"  Warning: could not parse {meta_path.name}: {e}")
    return meta


# ── MAIN ──────────────────────────────────────────────────────────────────────

def main():
    chunk_files = sorted(CHUNKS_DIR.glob("*_chunk_[0-9]*.txt"))
    chunk_files = [f for f in chunk_files if "_metadata" not in f.name]

    if not chunk_files:
        raise FileNotFoundError(
            f"No chunk files found in {CHUNKS_DIR}\n"
            f"Run script 11 first."
        )

    print(f"\nScript 12 — Document Maker")
    print(f"Chunk files : {len(chunk_files)}")
    print(f"Output dir  : {OUTPUT_DIR}\n")

    ts          = datetime.now().strftime("%Y%m%d_%H%M%S")
    pkl_path    = OUTPUT_DIR / f"documents_{ts}.pkl"
    json_path   = OUTPUT_DIR / f"documents_{ts}.json"
    report_path = REPORTS_DIR / f"document_report_{ts}.txt"

    documents = []
    skipped   = 0

    for chunk_path in tqdm(chunk_files, desc="Building documents"):

        # Read chunk content
        try:
            page_content = chunk_path.read_text(
                encoding="utf-8", errors="ignore"
            ).strip()
        except Exception:
            skipped += 1
            continue

        if not page_content:
            skipped += 1
            continue

        # Read matching metadata file
        meta_path = chunk_path.with_name(
            chunk_path.stem + "_metadata.txt"
        )

        if meta_path.exists():
            metadata = parse_metadata_file(meta_path)
        else:
            metadata = {
                "source_site": "",
                "asset_url"  : None,
            }

        # Build Document — only 2 metadata fields
        doc = Document(
            page_content = page_content,
            metadata     = {
                "source_site": metadata["source_site"],
                "asset_url"  : metadata["asset_url"],
            }
        )
        documents.append(doc)

    print(f"\nTotal documents : {len(documents)}")
    print(f"Skipped         : {skipped}")

    # ── Save pickle ──
    with pkl_path.open("wb") as f:
        pickle.dump(documents, f)
    print(f"\nPickle : {pkl_path}")

    # ── Save JSON ──
    json_data = [
        {
            "page_content": doc.page_content,
            "metadata"    : doc.metadata
        }
        for doc in documents
    ]
    with json_path.open("w", encoding="utf-8") as f:
        json.dump(json_data, f, ensure_ascii=False, indent=2)
    print(f"JSON   : {json_path}")

    # ── Report ──
    with report_path.open("w", encoding="utf-8") as rpt:
        rpt.write("=" * 60 + "\n")
        rpt.write("DOCUMENT REPORT — SCRIPT 12\n")
        rpt.write("=" * 60 + "\n")
        rpt.write(f"Generated      : {datetime.now().isoformat(timespec='seconds')}\n")
        rpt.write(f"Source dir     : {CHUNKS_DIR}\n")
        rpt.write(f"Total documents: {len(documents)}\n")
        rpt.write(f"Skipped        : {skipped}\n\n")

        asset_docs = [d for d in documents if d.metadata.get("asset_url")]
        rpt.write(f"Asset chunks   : {len(asset_docs)}\n")
        rpt.write(f"Page chunks    : {len(documents) - len(asset_docs)}\n\n")

        rpt.write("-" * 60 + "\n")
        rpt.write("SAMPLE — FIRST 5 DOCUMENTS\n")
        rpt.write("-" * 60 + "\n")
        for i, doc in enumerate(documents[:5]):
            rpt.write(f"\nDocument {i+1}:\n")
            rpt.write(f"  page_content : {doc.page_content[:100]}...\n")
            rpt.write(f"  source_site  : {doc.metadata['source_site']}\n")
            rpt.write(f"  asset_url    : {doc.metadata['asset_url']}\n")

    print(f"Report : {report_path}")
    print(f"\n{'='*50}")
    print(f"Done. {len(documents)} documents ready for embedding.")
    print(f"Load with: pickle.load(open('{pkl_path}', 'rb'))")


if __name__ == "__main__":
    main()