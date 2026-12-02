from __future__ import annotations

from pathlib import Path
import re
from collections import Counter


BASE = Path(__file__).resolve().parent
PROJECT_ROOT = BASE.parents[1]
FINAL_STAGE7_DIR = PROJECT_ROOT / "data" / "raw"
OUT_DIR = PROJECT_ROOT / "data" / "crawl" / "reports"
OUT_DIR.mkdir(parents=True, exist_ok=True)
REPORT_FILE = OUT_DIR / "stage08_project_inventory_report.txt"
ARTIFACT_NAMES_FILE = OUT_DIR / "stage08_pdf_doc_names.txt"


TEXT_EXTS = {".txt", ".md"}
DOC_EXTS = {".pdf", ".doc", ".docx"}
IMG_EXTS = {".jpg", ".jpeg", ".png", ".gif", ".webp", ".bmp", ".tiff"}
SKIP_DIRS = {".git", "__pycache__", ".venv", "node_modules"}
URL_RE = re.compile(r"https?://[^\s\]\[\)\(\"'>]+", re.I)
ARTIFACT_EXT_RE = re.compile(
    r"\.((?:pdf)|(?:docx?)|(?:jpe?g)|(?:png)|(?:gif)|(?:webp)|(?:bmp)|(?:tiff))(?:(?:\?|#)[^\s]*)?$",
    re.I,
)
PATH_NAME_RE = re.compile(r"/([^/?#]+?\.(?:pdf|docx?|jpe?g|png|gif|webp|bmp|tiff))(?:[?#].*)?$", re.I)
URL_EXT_RE = re.compile(r"\.([a-z0-9]{1,10})(?:(?:\?|#)[^\s]*)?$", re.I)

TRACKED_LINK_EXTS = {
    "pdf", "doc", "docx", "xls", "xlsx", "csv", "zip", "rar", "7z",
    "ppt", "pptx", "jpg", "jpeg", "png", "gif", "webp", "bmp", "tiff",
    "txt", "rtf", "json", "xml",
}


def display_artifact_name(name: str) -> str:
    # Remove spaces in the visible name to make scanning easier while preserving the extension.
    return re.sub(r"\s+", "", name)


def format_sources(source_map: dict[str, set[str]], key: str) -> str:
    sources = sorted(source_map.get(key, set()), key=str.lower)
    if not sources:
        return ""
    return ", ".join(sources)


def sentence_count(text: str) -> int:
    # Split on English and Marathi sentence boundaries.
    parts = re.split(r"(?<=[.!?\u0964])\s+", text)
    return sum(1 for p in parts if p.strip())


def iter_files(root: Path):
    for p in root.rglob("*"):
        if not p.is_file():
            continue
        if any(part in SKIP_DIRS for part in p.parts):
            continue
        yield p


def main() -> None:
    if not FINAL_STAGE7_DIR.exists():
        raise FileNotFoundError(f"Stage-7 output folder not found: {FINAL_STAGE7_DIR}")

    all_files = list(iter_files(FINAL_STAGE7_DIR))
    ext_counts = Counter()
    total_size_bytes = 0

    txt_count = 0
    txt_total_lines = 0
    txt_total_sentences = 0

    pdf_count = 0
    doc_count = 0
    image_count = 0
    link_pdf_count = 0
    link_doc_count = 0
    link_image_count = 0
    total_url_count = 0
    unique_urls = set()
    pdf_names = []
    doc_names = []
    seen_pdf_names = set()
    seen_doc_names = set()
    pdf_name_counts = Counter()
    doc_name_counts = Counter()
    pdf_sources: dict[str, set[str]] = {}
    doc_sources: dict[str, set[str]] = {}
    link_ext_counts = Counter()

    for fp in all_files:
        total_size_bytes += fp.stat().st_size
        ext = fp.suffix.lower()
        ext_counts[ext if ext else "[no_ext]"] += 1

        if ext in TEXT_EXTS:
            txt_count += 1
            text = fp.read_text(encoding="utf-8", errors="ignore")
            txt_total_lines += len(text.splitlines())
            txt_total_sentences += sentence_count(text)

            urls = URL_RE.findall(text)
            total_url_count += len(urls)
            for u in urls:
                url = u.rstrip(".,;:!?)\"]\'\"")
                unique_urls.add(url)

                ext_match = URL_EXT_RE.search(url)
                if ext_match:
                    ext = ext_match.group(1).lower()
                    if ext in TRACKED_LINK_EXTS:
                        link_ext_counts[ext] += 1

                m = ARTIFACT_EXT_RE.search(url)
                if not m:
                    continue
                ext_link = f".{m.group(1).lower()}"
                if ext_link == ".pdf":
                    link_pdf_count += 1
                    name_match = PATH_NAME_RE.search(url)
                    if name_match:
                        name = name_match.group(1)
                        key = name.lower()
                        pdf_name_counts[key] += 1
                        if key not in seen_pdf_names:
                            seen_pdf_names.add(key)
                            pdf_names.append(name)
                        pdf_sources.setdefault(key, set()).add(fp.name)
                elif ext_link in {".doc", ".docx"}:
                    link_doc_count += 1
                    name_match = PATH_NAME_RE.search(url)
                    if name_match:
                        name = name_match.group(1)
                        key = name.lower()
                        doc_name_counts[key] += 1
                        if key not in seen_doc_names:
                            seen_doc_names.add(key)
                            doc_names.append(name)
                        doc_sources.setdefault(key, set()).add(fp.name)
                elif ext_link in IMG_EXTS:
                    link_image_count += 1

        if ext == ".pdf":
            pdf_count += 1
        if ext in {".doc", ".docx"}:
            doc_count += 1
        if ext in IMG_EXTS:
            image_count += 1

    top_exts = ext_counts.most_common(25)

    with REPORT_FILE.open("w", encoding="utf-8") as f:
        f.write("Stage 08 Project Inventory Report\n")
        f.write("=" * 88 + "\n\n")
        f.write(f"Scan root (final stage-7 output only): {FINAL_STAGE7_DIR}\n")
        f.write(f"Total files scanned: {len(all_files)}\n")
        f.write(f"Total size scanned (MB): {total_size_bytes / (1024 * 1024):.2f}\n\n")

        f.write("Text corpus summary (.txt + .md)\n")
        f.write("-" * 88 + "\n")
        f.write(f"Text files: {txt_count}\n")
        f.write(f"Total lines in text files: {txt_total_lines}\n")
        f.write(f"Estimated total sentences in text files: {txt_total_sentences}\n\n")

        f.write("Artifact summary\n")
        f.write("-" * 88 + "\n")
        f.write(f"PDF files physically present: {pdf_count}\n")
        f.write(f"DOC/DOCX files physically present: {doc_count}\n")
        f.write(f"Image files physically present (jpg/jpeg/png/gif/webp/bmp/tiff): {image_count}\n\n")

        f.write("Referenced artifact links inside text\n")
        f.write("-" * 88 + "\n")
        f.write(f"Total URLs found in text: {total_url_count}\n")
        f.write(f"Unique URLs found in text: {len(unique_urls)}\n")
        f.write(f"Referenced .pdf links (total hits): {link_pdf_count}\n")
        f.write(f"Distinct .pdf filenames: {len(pdf_names)}\n")
        f.write(f"Duplicate .pdf hits beyond first occurrence: {link_pdf_count - len(pdf_names)}\n")
        f.write(f"Referenced .doc/.docx links (total hits): {link_doc_count}\n")
        f.write(f"Distinct .doc/.docx filenames: {len(doc_names)}\n")
        f.write(f"Duplicate .doc/.docx hits beyond first occurrence: {link_doc_count - len(doc_names)}\n")
        f.write(f"Referenced image links (jpg/jpeg/png/gif/webp/bmp/tiff): {link_image_count}\n\n")

        f.write("Referenced link extension counts (all tracked)\n")
        f.write("-" * 88 + "\n")
        if link_ext_counts:
            for ext, cnt in sorted(link_ext_counts.items(), key=lambda x: (-x[1], x[0])):
                f.write(f".{ext}: {cnt}\n")
        else:
            f.write("No tracked file-extension links found.\n")
        f.write("\n")

        f.write("Top file extensions\n")
        f.write("-" * 88 + "\n")
        for ext, cnt in top_exts:
            f.write(f"{ext}: {cnt}\n")

    with ARTIFACT_NAMES_FILE.open("w", encoding="utf-8") as f:
        f.write("PDF and DOC/DOCX Artifact Names\n")
        f.write("=" * 88 + "\n\n")
        f.write("PDF names\n")
        f.write("-" * 88 + "\n")
        for idx, name in enumerate(sorted(pdf_names, key=str.lower), start=1):
            key = name.lower()
            sources = format_sources(pdf_sources, key)
            f.write(f"PDF {idx}: {display_artifact_name(name)} | source_txt: {sources}\n")
        f.write("\nDOC/DOCX names\n")
        f.write("-" * 88 + "\n")
        for idx, name in enumerate(sorted(doc_names, key=str.lower), start=1):
            key = name.lower()
            sources = format_sources(doc_sources, key)
            f.write(f"DOC {idx}: {display_artifact_name(name)} | source_txt: {sources}\n")

    print("Done.")
    print("Inventory report:", REPORT_FILE)
    print("Artifact names file:", ARTIFACT_NAMES_FILE)


if __name__ == "__main__":
    main()
