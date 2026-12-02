"""Universal asset extraction and append pipeline.

Reads assets/pdf_download_index.json produced by script 06.
For every downloaded/reused asset it:
    - Extracts text and table-like structure from supported assets
    - Handles .pdf, .docx, .doc, .csv, .xlsx and .zip
    - Appends extracted content back to the original source crawled_output .txt
    - Preserves idempotency using asset markers
    - Writes a run report with failure details and extraction strategy metadata
"""

from __future__ import annotations

import argparse
import atexit
import json
import os
import time
import re
import subprocess
import tempfile
import zipfile
from datetime import datetime
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional, Any

import pytesseract  # type: ignore

try:
    from docx import Document
except Exception:
    Document = None  # type: ignore[assignment]

try:
    import pandas as pd
except Exception:
    pd = None  # type: ignore[assignment]

try:
    import pdfplumber  # type: ignore
except Exception:
    pdfplumber = None  # type: ignore[assignment]

try:
    import chardet  # type: ignore
except Exception:
    chardet = None  # type: ignore[assignment]

try:
    from pdf2image import convert_from_path
except Exception:
    convert_from_path = None  # type: ignore[assignment]

# ── SET PATHS ──────────────────────────────────────────────────────────────────
# If Tesseract is installed, set the exe path here.
# If NOT installed yet, set USE_OCR = False to use fast (text-only) strategy.
USE_OCR = True
ENABLE_UNSTRUCTURED = False
TESSERACT_PATH = r"C:\Program Files\Tesseract-OCR\tesseract.exe"
OCR_DEVICE = os.environ.get("OCR_DEVICE", "gpu:0").strip()
ZIP_MAX_FILE_COUNT = 50
ZIP_MAX_DEPTH = 2
ZIP_MAX_UNCOMPRESSED_BYTES = 200 * 1024 * 1024
PDF_SKIP_OCR_CONFIDENCE = 0.70
PDF_SKIP_OCR_TEXT_CHARS = 1200

if USE_OCR and Path(TESSERACT_PATH).exists():
    pytesseract.pytesseract.tesseract_cmd = TESSERACT_PATH

# Allow env override without code edits.
ENV_ENABLE_UNSTRUCTURED = os.environ.get("EXTRACT_ENABLE_UNSTRUCTURED", "0").strip().lower() in {"1", "true", "yes"}
if ENV_ENABLE_UNSTRUCTURED:
    ENABLE_UNSTRUCTURED = True

# ── DIRECTORIES ────────────────────────────────────────────────────────────────
BASE_DIR        = Path(__file__).resolve().parent
PROJECT_ROOT    = BASE_DIR.parents[1]
CRAWLED_DIR     = PROJECT_ROOT / "data" / "raw"
ASSETS_DIR      = PROJECT_ROOT / "data" / "crawl" / "assets" / "downloaded"
INDEX_FILE      = ASSETS_DIR / "pdf_download_index.json"
REPORTS_DIR     = PROJECT_ROOT / "data" / "crawl" / "reports"
REPORTS_DIR.mkdir(parents=True, exist_ok=True)
PADDLEX_CACHE_DIR = PROJECT_ROOT / "artifacts" / "models" / "paddlex"
os.environ.setdefault("PADDLE_PDX_CACHE_HOME", str(PADDLEX_CACHE_DIR))
GPU_OCR_PYTHON = Path(
    os.environ.get(
        "GPU_OCR_PYTHON",
        str(PROJECT_ROOT.parent / ".ocr-gpu-venv" / "Scripts" / "python.exe"),
    )
)
GPU_OCR_WORKER = BASE_DIR / "gpu_ocr_worker.py"

ELIGIBLE_EXTENSIONS = {".pdf", ".docx", ".doc", ".csv", ".xlsx", ".zip"}
ELIGIBLE_STATUSES   = {"downloaded", "reused", "reused_existing_download"}
SUPPORTED_INNER_EXTENSIONS = {".pdf", ".docx", ".doc", ".csv", ".xlsx"}
_GPU_OCR_PROCESS: Optional[subprocess.Popen[str]] = None
OCR_RESULT_PREFIX = "OCR_RESULT_JSON="


def stop_gpu_ocr_worker() -> None:
    global _GPU_OCR_PROCESS
    if _GPU_OCR_PROCESS is not None and _GPU_OCR_PROCESS.poll() is None:
        _GPU_OCR_PROCESS.terminate()
    _GPU_OCR_PROCESS = None


atexit.register(stop_gpu_ocr_worker)


def get_gpu_ocr_worker() -> subprocess.Popen[str]:
    """Start one persistent isolated CUDA worker and reuse it for every PDF."""
    global _GPU_OCR_PROCESS
    if _GPU_OCR_PROCESS is not None and _GPU_OCR_PROCESS.poll() is None:
        return _GPU_OCR_PROCESS
    if not GPU_OCR_PYTHON.exists():
        raise FileNotFoundError(f"GPU OCR Python not found: {GPU_OCR_PYTHON}")
    if not GPU_OCR_WORKER.exists():
        raise FileNotFoundError(f"GPU OCR worker not found: {GPU_OCR_WORKER}")

    environment = os.environ.copy()
    environment["PADDLE_PDX_CACHE_HOME"] = str(PADDLEX_CACHE_DIR)
    environment["PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK"] = "True"
    environment["PYTHONIOENCODING"] = "utf-8"
    _GPU_OCR_PROCESS = subprocess.Popen(
        [str(GPU_OCR_PYTHON), "-u", str(GPU_OCR_WORKER)],
        cwd=PROJECT_ROOT,
        env=environment,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
        bufsize=1,
    )
    return _GPU_OCR_PROCESS


def run_gpu_ocr(asset_path: Path) -> dict[str, Any]:
    process = get_gpu_ocr_worker()
    if process.stdin is None or process.stdout is None:
        raise RuntimeError("GPU OCR worker pipes are unavailable")
    process.stdin.write(json.dumps({"pdf_path": str(asset_path)}) + "\n")
    process.stdin.flush()
    while True:
        line = process.stdout.readline()
        if not line:
            raise RuntimeError(
                f"GPU OCR worker exited unexpectedly with code {process.poll()}"
            )
        clean_line = line.rstrip()
        if clean_line.startswith(OCR_RESULT_PREFIX):
            return json.loads(clean_line[len(OCR_RESULT_PREFIX):])
        if clean_line:
            print(f"[PaddleOCR] {clean_line}", flush=True)


@dataclass
class ExtractionResult:
    text: str = ""
    tables_markdown: list[str] = field(default_factory=list)
    strategy: str = "unknown"
    confidence: float = 0.0
    warnings: list[str] = field(default_factory=list)
    extra_metadata: dict[str, Any] = field(default_factory=dict)


def _clamp(value: float) -> float:
    return max(0.0, min(1.0, value))


# ── HELPERS ────────────────────────────────────────────────────────────────────

def load_index() -> list[dict]:
    if not INDEX_FILE.exists():
        raise FileNotFoundError(f"Index not found: {INDEX_FILE}")
    data = json.loads(INDEX_FILE.read_text(encoding="utf-8"))
    return data.get("records", [])


def deduplicate_by_filename(records: list[dict]) -> tuple[list[dict], list[dict]]:
    """Keep the first asset for each case-insensitive downloaded filename."""
    unique: list[dict] = []
    duplicates: list[dict] = []
    seen_names: set[str] = set()

    for record in records:
        filename = Path(str(record.get("local_pdf_path", ""))).name.casefold()
        if filename in seen_names:
            duplicates.append(record)
            continue
        seen_names.add(filename)
        unique.append(record)

    return unique, duplicates


def build_asset_marker(local_path: str) -> str:
    """Stable lowercase slug used to detect if already appended."""
    return Path(local_path).name.lower().replace(" ", "-")


def already_appended(source_txt: Path, marker: str, cached_content: Optional[str] = None) -> bool:
    if cached_content is not None:
        return marker in cached_content
    if not source_txt.exists():
        return False
    return marker in source_txt.read_text(encoding="utf-8", errors="ignore")


def elements_to_markdown(elements) -> tuple[str, list[str]]:
    """Convert unstructured elements list to markdown and extract table blocks."""
    lines = []
    tables = []
    for el in elements:
        category = el.category if hasattr(el, "category") else type(el).__name__
        text = el.text.strip() if el.text else ""

        if not text:
            continue

        if category in ("Title", "Header"):
            lines.append(f"## {text}")
        elif category == "Table":
            # unstructured gives HTML table in el.metadata.text_as_html
            html = getattr(el.metadata, "text_as_html", None)
            if html:
                md = _html_table_to_markdown(html)
                lines.append(md)
                tables.append(md)
            else:
                lines.append(text)
                tables.append(text)
        elif category in ("ListItem",):
            lines.append(f"- {text}")
        else:
            lines.append(text)

    return "\n\n".join(lines), tables


def _html_table_to_markdown(html: str) -> str:
    """Convert simple HTML table to markdown table."""
    try:
        rows = re.findall(r"<tr[^>]*>(.*?)</tr>", html, re.DOTALL | re.IGNORECASE)
        md_rows = []
        for i, row in enumerate(rows):
            cells = re.findall(r"<t[dh][^>]*>(.*?)</t[dh]>", row, re.DOTALL | re.IGNORECASE)
            clean = [re.sub(r"<[^>]+>", "", c).strip().replace("\n", " ") for c in cells]
            md_rows.append("| " + " | ".join(clean) + " |")
            if i == 0:
                md_rows.append("| " + " | ".join(["---"] * len(clean)) + " |")
        return "\n".join(md_rows)
    except Exception:
        return re.sub(r"<[^>]+>", " ", html).strip()


def _df_to_markdown_table(df, max_rows: int = 200) -> str:
    if df.empty:
        return "[Empty table]"

    preview = df.head(max_rows).fillna("")
    columns = [str(col) for col in preview.columns]

    lines = []
    lines.append("| " + " | ".join(columns) + " |")
    lines.append("| " + " | ".join(["---"] * len(columns)) + " |")

    for _, row in preview.iterrows():
        cells = [str(value).replace("\n", " ").strip() for value in row.tolist()]
        lines.append("| " + " | ".join(cells) + " |")

    if len(df) > max_rows:
        lines.append("")
        lines.append(f"[Truncated preview: showing first {max_rows} of {len(df)} rows]")

    return "\n".join(lines)


def _read_csv_with_fallback(file_path: Path):
    if pd is None:
        raise RuntimeError("pandas is required for CSV extraction. Install pandas.")

    encodings = ["utf-8", "utf-8-sig", "cp1252", "latin1"]
    data = file_path.read_bytes()
    if chardet is not None:
        detected = chardet.detect(data).get("encoding")
        if detected and detected not in encodings:
            encodings.insert(0, detected)

    last_error = None
    for enc in encodings:
        try:
            return pd.read_csv(file_path, encoding=enc), enc
        except Exception as exc:
            last_error = exc

    raise RuntimeError(f"CSV parsing failed after encoding fallbacks: {last_error}")


def extract_csv_content(file_path: Path) -> ExtractionResult:
    if pd is None:
        raise RuntimeError("pandas is required for CSV extraction. Install pandas.")

    df, used_encoding = _read_csv_with_fallback(file_path)
    table_md = _df_to_markdown_table(df, max_rows=300)

    lines = []
    lines.append("## CSV Summary")
    lines.append(f"Rows: {len(df)}")
    lines.append(f"Columns: {len(df.columns)}")
    lines.append(f"Encoding: {used_encoding}")
    lines.append(f"Column names: {', '.join([str(c) for c in df.columns])}")
    lines.append("")
    lines.append("## CSV Data")
    lines.append(table_md)
    return ExtractionResult(
        text="\n".join(lines).strip(),
        tables_markdown=[table_md],
        strategy="csv-pandas",
        confidence=0.98,
        extra_metadata={"row_count": len(df), "column_count": len(df.columns), "encoding": used_encoding},
    )


def extract_xlsx_content(file_path: Path) -> ExtractionResult:
    if pd is None:
        raise RuntimeError("pandas is required for XLSX extraction. Install pandas + openpyxl.")

    excel_file = pd.ExcelFile(file_path)
    lines = []
    table_blocks: list[str] = []
    truncations = 0

    for sheet_name in excel_file.sheet_names:
        df = pd.read_excel(file_path, sheet_name=sheet_name)
        table_md = _df_to_markdown_table(df, max_rows=300)
        if len(df) > 300:
            truncations += 1
        lines.append(f"## Sheet: {sheet_name}")
        lines.append(f"Rows: {len(df)}")
        lines.append(f"Columns: {len(df.columns)}")
        lines.append(f"Column names: {', '.join([str(c) for c in df.columns])}")
        lines.append("")
        lines.append(table_md)
        table_blocks.append(table_md)
        lines.append("")

    confidence = 0.97 if truncations == 0 else 0.92
    warnings = []
    if truncations:
        warnings.append(f"{truncations} sheet(s) truncated to 300 rows")

    return ExtractionResult(
        text="\n".join(lines).strip(),
        tables_markdown=table_blocks,
        strategy="xlsx-pandas",
        confidence=confidence,
        warnings=warnings,
        extra_metadata={"sheet_count": len(excel_file.sheet_names), "truncated_sheets": truncations},
    )


def _table_to_markdown(rows: list[list[str]]) -> str:
    if not rows:
        return "[Empty table]"
    width = max(len(row) for row in rows)
    normalized = [row + [""] * (width - len(row)) for row in rows]
    header = normalized[0]
    lines = [
        "| " + " | ".join(header) + " |",
        "| " + " | ".join(["---"] * width) + " |",
    ]
    for row in normalized[1:]:
        lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines)


def extract_pdf_with_pdfplumber(asset_path: Path) -> ExtractionResult:
    if pdfplumber is None:
        return ExtractionResult(strategy="pdfplumber", warnings=["pdfplumber not installed"])

    text_chunks = []
    tables = []
    page_count = 0

    with pdfplumber.open(asset_path) as pdf:
        for page_index, page in enumerate(pdf.pages, start=1):
            page_count += 1
            page_text = (page.extract_text() or "").strip()
            if page_text:
                text_chunks.append(f"## Page {page_index}\n\n{page_text}")

            raw_tables = page.extract_tables() or []
            for table_index, table in enumerate(raw_tables, start=1):
                cleaned = []
                for row in table:
                    if row is None:
                        continue
                    cleaned_row = [str(cell).strip() if cell is not None else "" for cell in row]
                    if any(cleaned_row):
                        cleaned.append(cleaned_row)
                if cleaned:
                    table_md = f"### Table {table_index} (Page {page_index})\n" + _table_to_markdown(cleaned)
                    tables.append(table_md)

    text = "\n\n".join(text_chunks)
    score = 0.0
    if text:
        score += 0.45
    if tables:
        score += 0.5
    if page_count:
        score += 0.05
    return ExtractionResult(
        text=text,
        tables_markdown=tables,
        strategy="pdfplumber-digital",
        confidence=_clamp(score),
        extra_metadata={"page_count": page_count, "table_count": len(tables)},
    )


def extract_pdf_with_unstructured(asset_path: Path) -> ExtractionResult:
    if not ENABLE_UNSTRUCTURED:
        return ExtractionResult(strategy="unstructured-disabled", warnings=["unstructured disabled by configuration"])

    try:
        from unstructured.partition.auto import partition
    except Exception as exc:
        return ExtractionResult(strategy="unstructured", warnings=[f"unstructured unavailable: {exc}"])

    strategies = ["hi_res", "fast"] if USE_OCR else ["fast"]
    warnings = []
    best = ExtractionResult(strategy="unstructured")

    for strategy in strategies:
        try:
            elements = partition(
                filename=str(asset_path),
                strategy=strategy,
                infer_table_structure=True,
                include_page_breaks=False,
            )
            text, tables = elements_to_markdown(elements)
            candidate_score = 0.3
            if text.strip():
                candidate_score += 0.35
            if tables:
                candidate_score += 0.35
            candidate = ExtractionResult(
                text=text,
                tables_markdown=tables,
                strategy=f"unstructured-{strategy}",
                confidence=_clamp(candidate_score),
            )
            if candidate.confidence > best.confidence:
                best = candidate
        except Exception as exc:
            warnings.append(f"unstructured {strategy} failed: {exc}")

    best.warnings.extend(warnings)
    return best


def extract_pdf_with_ocr(asset_path: Path) -> ExtractionResult:
    if not USE_OCR:
        return ExtractionResult(strategy="ocr-fallback", warnings=["OCR disabled"])
    try:
        response = run_gpu_ocr(asset_path)
    except Exception as exc:
        return ExtractionResult(
            strategy="paddleocr-gpu-worker",
            warnings=[f"PaddleOCR GPU worker failed: {exc}"],
        )

    if not response.get("ok"):
        return ExtractionResult(
            strategy="paddleocr-gpu-worker",
            warnings=[f"PaddleOCR GPU extraction failed: {response.get('error')}"],
        )

    chunks = []
    confidence_scores: list[float] = []
    pages = response.get("pages", [])
    for page in pages:
        page_text = str(page.get("text", "")).strip()
        confidence_scores.extend(float(value) for value in page.get("scores", []))
        if page_text:
            chunks.append(f"## OCR Page {page.get('page')}\n\n{page_text}")

    text = "\n\n".join(chunks)
    confidence = (
        sum(confidence_scores) / len(confidence_scores)
        if confidence_scores else (0.55 if text else 0.0)
    )
    return ExtractionResult(
        text=text,
        strategy="paddleocr-gpu-worker",
        confidence=_clamp(confidence),
        warnings=[],
        extra_metadata={
            "ocr_page_count": len(pages),
            "ocr_device": response.get("device", OCR_DEVICE),
            "ocr_engine": "PaddleOCR",
        },
    )


def choose_best_pdf_result(results: list[ExtractionResult]) -> ExtractionResult:
    non_empty = [r for r in results if r.text.strip() or r.tables_markdown]
    if not non_empty:
        warnings = []
        for r in results:
            warnings.extend(r.warnings)
        return ExtractionResult(strategy="pdf-none", warnings=warnings)

    non_empty.sort(key=lambda r: (r.confidence, len(r.tables_markdown), len(r.text)), reverse=True)
    best = non_empty[0]
    merged_warnings = []
    for res in results:
        merged_warnings.extend(res.warnings)
    best.warnings.extend([w for w in merged_warnings if w not in best.warnings])
    return best


def extract_pdf_content(asset_path: Path) -> ExtractionResult:
    digital = extract_pdf_with_pdfplumber(asset_path)

    # Fast path: skip expensive OCR when digital extraction is already strong.
    if (
        digital.confidence >= PDF_SKIP_OCR_CONFIDENCE
        and (len(digital.text) >= PDF_SKIP_OCR_TEXT_CHARS or len(digital.tables_markdown) > 0)
    ):
        digital.warnings.append("OCR skipped: digital extraction confidence is high")
        return digital

    candidates = [digital, extract_pdf_with_ocr(asset_path)]
    if ENABLE_UNSTRUCTURED:
        candidates.append(extract_pdf_with_unstructured(asset_path))
    return choose_best_pdf_result(candidates)


def extract_docx_content(asset_path: Path) -> ExtractionResult:
    if Document is None:
        return ExtractionResult(strategy="docx-parser", warnings=["python-docx is not installed"])

    doc = Document(str(asset_path))
    paragraph_lines = [p.text.strip() for p in doc.paragraphs if p.text and p.text.strip()]
    table_blocks = []

    for table_index, table in enumerate(doc.tables, start=1):
        rows = []
        for row in table.rows:
            cells = [cell.text.strip().replace("\n", " ") for cell in row.cells]
            if any(cells):
                rows.append(cells)
        if rows:
            table_blocks.append(f"### Table {table_index}\n" + _table_to_markdown(rows))

    parts = []
    if paragraph_lines:
        parts.append("## Paragraphs\n\n" + "\n\n".join(paragraph_lines))
    if table_blocks:
        parts.append("## Tables\n\n" + "\n\n".join(table_blocks))

    text = "\n\n".join(parts).strip()
    confidence = 0.95 if text else 0.0
    return ExtractionResult(
        text=text,
        tables_markdown=table_blocks,
        strategy="docx-python-docx",
        confidence=confidence,
        extra_metadata={"paragraph_count": len(paragraph_lines), "table_count": len(table_blocks)},
    )


def extract_doc_content(asset_path: Path) -> ExtractionResult:
    # Try lightweight conversion via LibreOffice when available; this improves .doc support.
    converted = _convert_doc_to_docx(asset_path)
    if converted is not None:
        result = extract_docx_content(converted)
        result.strategy = "doc-converted-docx"
        result.warnings.append("Source was .doc and converted to .docx before extraction")
        return result

    if not ENABLE_UNSTRUCTURED:
        return ExtractionResult(
            strategy="doc-unstructured-disabled",
            warnings=["legacy .doc extraction requires unstructured; enable ENABLE_UNSTRUCTURED"],
        )

    # Use unstructured auto partition as primary path for legacy .doc.
    try:
        from unstructured.partition.auto import partition
    except Exception as exc:
        return ExtractionResult(strategy="doc-unstructured", warnings=[f"unstructured unavailable: {exc}"])

    warnings = []
    for strategy in ("hi_res", "fast"):
        try:
            elements = partition(
                filename=str(asset_path),
                strategy=strategy,
                infer_table_structure=True,
                include_page_breaks=False,
            )
            text, tables = elements_to_markdown(elements)
            confidence = 0.88 if text else 0.0
            if tables:
                confidence += 0.08
            return ExtractionResult(
                text=text,
                tables_markdown=tables,
                strategy=f"doc-unstructured-{strategy}",
                confidence=_clamp(confidence),
                warnings=warnings,
            )
        except Exception as exc:
            warnings.append(f"doc strategy {strategy} failed: {exc}")

    return ExtractionResult(strategy="doc-unstructured", warnings=warnings)


def _aggregate_results(results: list[ExtractionResult], strategy: str, metadata: dict[str, Any]) -> ExtractionResult:
    chunks = []
    all_tables = []
    warnings = []
    confidence = 0.0
    for result in results:
        if result.text.strip():
            chunks.append(result.text.strip())
        all_tables.extend(result.tables_markdown)
        warnings.extend(result.warnings)
        confidence = max(confidence, result.confidence)
    return ExtractionResult(
        text="\n\n".join(chunks).strip(),
        tables_markdown=all_tables,
        strategy=strategy,
        confidence=confidence,
        warnings=warnings,
        extra_metadata=metadata,
    )


def extract_zip_content(asset_path: Path, depth: int = 0) -> ExtractionResult:
    if depth >= ZIP_MAX_DEPTH:
        return ExtractionResult(strategy="zip-recursive", warnings=["zip max recursion depth reached"])

    try:
        with zipfile.ZipFile(asset_path, "r") as zf:
            infos = zf.infolist()
            if len(infos) > ZIP_MAX_FILE_COUNT:
                infos = infos[:ZIP_MAX_FILE_COUNT]

            total_uncompressed = sum(info.file_size for info in infos)
            if total_uncompressed > ZIP_MAX_UNCOMPRESSED_BYTES:
                return ExtractionResult(
                    strategy="zip-recursive",
                    warnings=["zip skipped because uncompressed size exceeds configured limit"],
                )

            inner_results = []
            with tempfile.TemporaryDirectory(prefix="asset_zip_") as temp_dir:
                root = Path(temp_dir)
                processed = 0
                for info in infos:
                    if info.is_dir():
                        continue

                    inner_name = Path(info.filename)
                    ext = inner_name.suffix.lower()
                    if ext not in SUPPORTED_INNER_EXTENSIONS and ext != ".zip":
                        continue

                    extracted_path = root / inner_name
                    extracted_path.parent.mkdir(parents=True, exist_ok=True)
                    with zf.open(info, "r") as src, extracted_path.open("wb") as dst:
                        dst.write(src.read())

                    processed += 1
                    if ext == ".zip":
                        result = extract_zip_content(extracted_path, depth=depth + 1)
                    else:
                        result = extract_asset_content(extracted_path, depth=depth + 1)

                    if result.text.strip() or result.tables_markdown or result.warnings:
                        result.extra_metadata["inner_asset"] = str(inner_name).replace("\\", "/")
                        inner_results.append(result)

            return _aggregate_results(
                inner_results,
                strategy="zip-recursive",
                metadata={"inner_processed_count": processed, "depth": depth},
            )
    except Exception as exc:
        return ExtractionResult(strategy="zip-recursive", warnings=[f"zip extraction failed: {exc}"])


def extract_asset_content(asset_path: Path, depth: int = 0) -> ExtractionResult:
    suffix = asset_path.suffix.lower()
    if suffix == ".pdf":
        return extract_pdf_content(asset_path)
    if suffix == ".docx":
        return extract_docx_content(asset_path)
    if suffix == ".doc":
        return extract_doc_content(asset_path)
    if suffix == ".csv":
        return extract_csv_content(asset_path)
    if suffix == ".xlsx":
        return extract_xlsx_content(asset_path)
    if suffix == ".zip":
        return extract_zip_content(asset_path, depth=depth)

    return ExtractionResult(strategy="unsupported", warnings=[f"Unsupported extension: {suffix}"])


def _find_soffice_executable() -> Optional[str]:
    candidates = [
        "soffice",
        r"C:\Program Files\LibreOffice\program\soffice.exe",
        r"C:\Program Files (x86)\LibreOffice\program\soffice.exe",
    ]
    for item in candidates:
        if item == "soffice":
            return item
        if Path(item).exists():
            return item
    return None


def _convert_doc_to_docx(asset_path: Path) -> Optional[Path]:
    soffice = _find_soffice_executable()
    if not soffice:
        return None

    with tempfile.TemporaryDirectory(prefix="doc_convert_") as temp_dir:
        out_dir = Path(temp_dir)
        try:
            command = [
                soffice,
                "--headless",
                "--convert-to",
                "docx",
                "--outdir",
                str(out_dir),
                str(asset_path),
            ]
            subprocess.run(command, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            expected = out_dir / f"{asset_path.stem}.docx"
            if expected.exists():
                persisted = asset_path.with_suffix(".converted.docx")
                persisted.write_bytes(expected.read_bytes())
                return persisted
        except Exception:
            return None
    return None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Extract assets and append content to originating crawled source files.")
    parser.add_argument("--max-assets", type=int, default=0, help="Process only first N eligible assets (0 means all).")
    parser.add_argument("--source-filter", default="", help="Process only assets whose source_file contains this substring.")
    parser.add_argument(
        "--extensions",
        default="",
        help="Comma-separated list of extensions to include, e.g. .pdf,.docx,.xlsx",
    )
    parser.add_argument(
        "--enable-unstructured",
        action="store_true",
        help="Enable unstructured extraction path (disabled by default for stability).",
    )
    parser.add_argument("--no-ocr", action="store_true", help="Disable OCR fallback for faster runs.")
    return parser.parse_args()


def append_to_source(
    source_txt: Path,
    result: ExtractionResult,
    asset_rel: str,
    asset_marker: str,
    asset_url: str,
    source_file: str,
    elapsed_ms: int,
) -> None:
    warnings_text = "; ".join(result.warnings) if result.warnings else "none"
    metadata = {
        "asset_type": Path(asset_rel).suffix.lower() or "unknown",
        "extraction_strategy": result.strategy,
        "confidence": round(result.confidence, 4),
        "table_count": len(result.tables_markdown),
        "elapsed_ms": elapsed_ms,
    }
    metadata.update(result.extra_metadata)

    metadata_lines = "\n".join(f"{k}: {v}" for k, v in metadata.items())
    tables_block = ""
    if result.tables_markdown:
        tables_block = "\n\n## Tables\n" + "\n\n".join(result.tables_markdown)

    block = (
        f"\n\n===== EXTRACTED ASSET START =====\n"
        f"asset_rel: {asset_rel}\n"
        f"asset_marker: {asset_marker}\n"
        f"asset_url: {asset_url}\n"
        f"source_file: {source_file}\n"
        f"warnings: {warnings_text}\n"
        f"extracted_at: {datetime.now().isoformat(timespec='seconds')}\n\n"
        f"## Metadata\n{metadata_lines}\n\n"
        f"## Text\n{result.text or '[No extractable content found]'}{tables_block}\n\n"
        f"===== EXTRACTED ASSET END =====\n"
    )
    with source_txt.open("a", encoding="utf-8") as f:
        f.write(block)


# ── MAIN ───────────────────────────────────────────────────────────────────────

def main() -> None:
    global ENABLE_UNSTRUCTURED
    global USE_OCR

    args = parse_args()
    if args.enable_unstructured:
        ENABLE_UNSTRUCTURED = True
    if args.no_ocr:
        USE_OCR = False

    records = load_index()

    extension_filter: Optional[set[str]] = None
    if args.extensions.strip():
        extension_filter = {e.strip().lower() for e in args.extensions.split(",") if e.strip()}

    source_filter = args.source_filter.strip().lower()

    # Filter eligible records
    eligible = [
        r for r in records
        if r.get("status") in ELIGIBLE_STATUSES
        and Path(r.get("local_pdf_path", "")).suffix.lower() in ELIGIBLE_EXTENSIONS
        and r.get("local_pdf_path")
        and r.get("source_file")
    ]

    if source_filter:
        eligible = [r for r in eligible if source_filter in str(r.get("source_file", "")).lower()]

    if extension_filter is not None:
        eligible = [
            r
            for r in eligible
            if Path(str(r.get("local_pdf_path", ""))).suffix.lower() in extension_filter
        ]

    eligible, duplicate_filename_records = deduplicate_by_filename(eligible)
    duplicate_filenames = len(duplicate_filename_records)

    if args.max_assets > 0:
        eligible = eligible[: args.max_assets]

    total = len(eligible)
    appended = 0
    skipped = 0
    failed = 0
    fail_log = []
    by_type: dict[str, int] = {}
    source_content_cache: dict[Path, str] = {}

    print(f"\nScript 07 — Extract & Append")
    print(f"Total eligible assets : {total}")
    print(f"Duplicate filenames   : {duplicate_filenames} skipped")
    print(
        f"Strategy              : hybrid direct extraction"
        f"{' + PaddleOCR on ' + OCR_DEVICE if USE_OCR else ''}\n"
    )
    if args.max_assets > 0:
        print(f"Asset limit active    : {args.max_assets}")
    if source_filter:
        print(f"Source filter         : {source_filter}")
    if extension_filter:
        print(f"Extension filter      : {', '.join(sorted(extension_filter))}")
    print(f"Unstructured enabled  : {ENABLE_UNSTRUCTURED}\n")

    for idx, record in enumerate(eligible, start=1):
        local_path = record["local_pdf_path"].replace("\\", "/")
        source_file = record["source_file"]
        asset_url = record.get("pdf_url", record.get("asset_url", ""))

        asset_path = ASSETS_DIR / local_path
        source_txt = CRAWLED_DIR / source_file
        marker = build_asset_marker(local_path)
        asset_ext = asset_path.suffix.lower() or "unknown"
        by_type[asset_ext] = by_type.get(asset_ext, 0) + 1

        percent = (idx / total * 100.0) if total else 100.0
        print(f"[{idx}/{total} | {percent:6.2f}%] {asset_path.name}", flush=True)

        # ── Validation ──
        if not asset_path.exists():
            reason = f"Asset file not found: {asset_path}"
            print(f"  SKIP (missing asset)")
            fail_log.append((local_path, source_file, reason))
            failed += 1
            continue

        if not source_txt.exists():
            reason = f"Source .txt not found: {source_txt}"
            print(f"  SKIP (missing source txt)")
            fail_log.append((local_path, source_file, reason))
            failed += 1
            continue

        if source_txt not in source_content_cache:
            source_content_cache[source_txt] = source_txt.read_text(encoding="utf-8", errors="ignore")

        # ── Already appended? ──
        if already_appended(source_txt, marker, source_content_cache[source_txt]):
            print(f"  SKIP (already appended)")
            skipped += 1
            continue

        # ── Extract ──
        try:
            started = time.perf_counter()
            result = extract_asset_content(asset_path)
            elapsed_ms = int((time.perf_counter() - started) * 1000)

            if not result.text.strip() and not result.tables_markdown and not result.warnings:
                result.warnings.append("Extraction returned empty content")
                print(f"  SKIP (empty extraction)")
                append_to_source(source_txt, result, local_path, marker, asset_url, source_file, elapsed_ms)
                skipped += 1
                continue

            append_to_source(source_txt, result, local_path, marker, asset_url, source_file, elapsed_ms)
            source_content_cache[source_txt] += f"\n{marker}\n"
            print(
                f"  OK  -> {source_file} "
                f"[{result.strategy}; conf={result.confidence:.2f}; tables={len(result.tables_markdown)}; {elapsed_ms} ms]"
            )
            appended += 1

        except Exception as exc:
            reason = str(exc)[:400]
            print(f"  FAIL: {reason}")
            fail_log.append((local_path, source_file, reason))
            # Append failure marker so pipeline knows this was attempted
            try:
                with source_txt.open("a", encoding="utf-8") as f:
                    f.write(
                        f"\n[EXTRACTED_FAILED: {asset_path.name} "
                        f"| URL: {asset_url} "
                        f"| ERROR: {reason}]\n"
                    )
            except Exception:
                pass
            failed += 1

        # Small pause to reduce sustained CPU spikes in large batches.
        time.sleep(0.05)

    # ── Write report ──
    report_path = REPORTS_DIR / f"document_extraction_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt"
    with report_path.open("w", encoding="utf-8") as rpt:
        rpt.write("=" * 80 + "\n")
        rpt.write("DOCUMENT EXTRACTION REPORT — SCRIPT 07\n")
        rpt.write("=" * 80 + "\n")
        rpt.write(f"Generated  : {datetime.now().isoformat(timespec='seconds')}\n")
        rpt.write(
            f"Strategy   : hybrid direct extraction"
            f"{' + PaddleOCR on ' + OCR_DEVICE if USE_OCR else ''}\n\n"
        )
        rpt.write(f"Total eligible : {total}\n")
        rpt.write(f"Duplicate filenames skipped: {duplicate_filenames}\n")
        rpt.write(f"Appended       : {appended}\n")
        rpt.write(f"Skipped        : {skipped}\n")
        rpt.write(f"Failed         : {failed}\n\n")
        rpt.write("By extension\n")
        for ext in sorted(by_type):
            rpt.write(f"  {ext}: {by_type[ext]}\n")
        rpt.write("\n")

        if fail_log:
            rpt.write("-" * 80 + "\n")
            rpt.write(f"FAILURES ({len(fail_log)})\n")
            rpt.write("-" * 80 + "\n")
            for asset, src, reason in fail_log:
                rpt.write(f"Asset  : {asset}\n")
                rpt.write(f"Source : {src}\n")
                rpt.write(f"Reason : {reason}\n\n")

    print(f"\n{'='*60}")
    print(f"Done. Appended={appended} Skipped={skipped} Failed={failed}")
    print(f"Report: {report_path}")


if __name__ == "__main__":
    main()
