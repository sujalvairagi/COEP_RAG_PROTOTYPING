from __future__ import annotations

import argparse
from pathlib import Path
import re
import hashlib
from collections import Counter, defaultdict
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# ---------------- CONFIG ----------------
BASE = Path(__file__).resolve().parent
PROJECT_ROOT = BASE.parents[1]
DEFAULT_INPUT_DIR = PROJECT_ROOT / "data" / "crawl" / "raw" / "crawled_output"
DEFAULT_OUT_DIR = PROJECT_ROOT / "data" / "crawl" / "processed" / "analysis_output_cleanest"
DEFAULT_PER_FILE_OUT_DIR = PROJECT_ROOT / "data" / "raw"

TEMPLATE_DF_RATIO = 0.03     # line appears in >3% files => template line
NEAR_DUP_THRESHOLD = 0.95    # paragraph cosine threshold
MIN_PAR_LEN = 80
BATCH = 350
# ----------------------------------------

img_re = re.compile(r"^\s*!\[[^\]]*\]\((https?://[^)]+)\)\s*$", re.I)
md_link_full_re = re.compile(r"\[([^\]]*)\]\((https?://[^)]+)\)", re.I)
md_link_re = re.compile(r"\[[^\]]+\]\((https?://[^)]+)\)")
url_re = re.compile(r"https?://\S+", re.I)
bare_url_re = re.compile(r"(?<!\()https?://\S+", re.I)
pdf_url_re = re.compile(r"\.pdf(?:(?:\?|#).*)?$", re.I)
blank_split_re = re.compile(r"(?:\r?\n\s*){2,}")
adjacent_sep_re = re.compile(r"^[\s|,;:/\\-]*$")


def normalize_line(s: str) -> str:
    s = s.replace("\u00a0", " ").strip()
    s = re.sub(r"\s+", " ", s)
    return s.lower()


def normalize_para(s: str) -> str:
    s = s.replace("\u00a0", " ")
    s = re.sub(r"\s+", " ", s).strip()
    return s


def preserve_para_structure(s: str) -> str:
    s = s.replace("\u00a0", " ").strip()
    if not s:
        return ""

    out_lines = []
    for line in s.splitlines():
        # Keep line boundaries for chunking, only normalize noisy spacing per line.
        cleaned = re.sub(r"\s+", " ", line).strip()
        if cleaned:
            out_lines.append(cleaned)
    return "\n".join(out_lines)


def normalize_url_for_dedup(url: str) -> str:
    return url.strip().rstrip('.,;:!?)\"]\'\"')


def dedup_adjacent_matches_by_url(
    text: str,
    pattern: re.Pattern[str],
    url_getter,
) -> tuple[str, int]:
    matches = list(pattern.finditer(text))
    if len(matches) < 2:
        return text, 0

    removed = 0
    cursor = 0
    prev_url_key: str | None = None
    out_parts: list[str] = []

    for match in matches:
        start, end = match.span()
        between = text[cursor:start]
        url_key = normalize_url_for_dedup(url_getter(match)).lower()

        if (
            prev_url_key is not None
            and url_key == prev_url_key
            and adjacent_sep_re.fullmatch(between or "")
        ):
            removed += 1
            cursor = end
            continue

        out_parts.append(between)
        out_parts.append(match.group(0))
        prev_url_key = url_key
        cursor = end

    out_parts.append(text[cursor:])
    return "".join(out_parts), removed


def dedup_adjacent_duplicate_links_in_line(line: str) -> tuple[str, int]:
    line, removed_md = dedup_adjacent_matches_by_url(
        line,
        md_link_full_re,
        lambda m: m.group(2),
    )
    line, removed_bare = dedup_adjacent_matches_by_url(
        line,
        bare_url_re,
        lambda m: m.group(0),
    )
    line = re.sub(r"[ \t]{2,}", " ", line).strip()
    line = re.sub(r"\|\s*$", "", line)
    return line, removed_md + removed_bare


def dedup_duplicate_pdf_links(text: str) -> tuple[str, int]:
    seen_pdf_urls = set()
    removed = 0

    def repl_md(match: re.Match[str]) -> str:
        nonlocal removed
        url = normalize_url_for_dedup(match.group(2))
        if pdf_url_re.search(url):
            key = url.lower()
            if key in seen_pdf_urls:
                removed += 1
                return ""
            seen_pdf_urls.add(key)
        return match.group(0)

    text = md_link_full_re.sub(repl_md, text)

    def repl_bare(match: re.Match[str]) -> str:
        nonlocal removed
        url = normalize_url_for_dedup(match.group(0))
        if pdf_url_re.search(url):
            key = url.lower()
            if key in seen_pdf_urls:
                removed += 1
                return ""
            seen_pdf_urls.add(key)
        return match.group(0)

    text = bare_url_re.sub(repl_bare, text)
    text = re.sub(r"[ \t]{2,}", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip(), removed


def line_is_structural_junk(raw: str) -> bool:
    t = raw.strip()
    if not t:
        return True
    if img_re.match(t):
        return True
    links = md_link_re.findall(t)
    if len(links) >= 2:
        return True
    if re.match(r"^\*\s", t) and len(links) >= 1 and len(t) < 260:
        return True
    if set(t) <= set("-|: "):
        return True
    return False


def para_is_junk(p: str) -> bool:
    t = p.strip()
    if len(t) < MIN_PAR_LEN:
        return True
    link_count = len(md_link_re.findall(t))
    if link_count >= 3 and len(t) < 650:
        return True
    url_chars = sum(len(m.group(0)) for m in url_re.finditer(t))
    if len(t) > 0 and (url_chars / len(t)) > 0.35:
        return True
    return False


def union_find_make(n: int):
    parent = list(range(n))
    rank = [0] * n

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra == rb:
            return
        if rank[ra] < rank[rb]:
            parent[ra] = rb
        elif rank[ra] > rank[rb]:
            parent[rb] = ra
        else:
            parent[rb] = ra
            rank[ra] += 1

    return find, union


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Smart cleanup for crawled text corpus")
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=DEFAULT_INPUT_DIR,
        help="Folder containing source .txt files.",
    )
    parser.add_argument(
        "--analysis-out-dir",
        type=Path,
        default=DEFAULT_OUT_DIR,
        help="Folder for summary reports and combined cleaned corpus.",
    )
    parser.add_argument(
        "--per-file-out-dir",
        type=Path,
        default=DEFAULT_PER_FILE_OUT_DIR,
        help="Folder where per-file cleaned .txt outputs are written.",
    )
    return parser.parse_args()


def main(input_dir: Path, out_dir: Path, per_file_out_dir: Path) -> None:
    input_dir = input_dir.resolve()
    out_dir = out_dir.resolve()
    per_file_out_dir = per_file_out_dir.resolve()

    out_dir.mkdir(parents=True, exist_ok=True)
    per_file_out_dir.mkdir(parents=True, exist_ok=True)

    cleaned_combined = out_dir / "combined_cleaned_smart.txt"
    cleanup_report = out_dir / "stage07_smart_cleanup_metrics_report.txt"
    general_report = out_dir / "stage07_cleanup_full_explanation_report.txt"

    files = sorted(input_dir.glob("*.txt"))
    if not files:
        raise FileNotFoundError(f"No .txt files found in {input_dir}")

    # 1) Load
    file_lines = {}
    for fp in files:
        txt = fp.read_text(encoding="utf-8", errors="ignore")
        file_lines[fp.name] = txt.splitlines()

    n_files = len(files)

    # 2) Global line document frequency
    line_df = Counter()
    for lines in file_lines.values():
        seen = set()
        for ln in lines:
            nln = normalize_line(ln)
            if nln:
                seen.add(nln)
        line_df.update(seen)

    # 3) Template lines by DF
    template_lines = {
        ln for ln, df in line_df.items()
        if (df / n_files) >= TEMPLATE_DF_RATIO
    }

    # 4) Line-level cleaning
    removed_line_count = 0
    removed_adjacent_duplicate_links = 0
    removed_duplicate_pdf_links = 0
    total_line_count = 0
    cleaned_paras = []
    per_file_paras = {}

    for filename, lines in file_lines.items():
        kept = []
        for ln in lines:
            total_line_count += 1
            ln, removed_adj = dedup_adjacent_duplicate_links_in_line(ln)
            removed_adjacent_duplicate_links += removed_adj
            nln = normalize_line(ln)

            drop = False
            if line_is_structural_junk(ln):
                drop = True
            elif nln in template_lines:
                drop = True

            if drop:
                removed_line_count += 1
            else:
                kept.append(ln)

        cleaned_text = "\n".join(kept)
        cleaned_text, removed_pdf_in_file = dedup_duplicate_pdf_links(cleaned_text)
        removed_duplicate_pdf_links += removed_pdf_in_file
        raw_paras = [p for p in blank_split_re.split(cleaned_text) if p.strip()]

        # Strict normalized paragraphs for global dedup/analysis pipeline.
        paras = [normalize_para(p) for p in raw_paras]

        # For global corpus quality metrics, keep strict paragraph filtering.
        strict_paras = [p for p in paras if p and not para_is_junk(p)]
        cleaned_paras.extend(strict_paras)

        # For per-file comparison output, keep a safer mode to avoid over-empty files.
        # This still keeps line-level junk removal but relaxes aggressive paragraph pruning.
        compare_paras = [preserve_para_structure(p) for p in raw_paras]
        compare_paras = [p for p in compare_paras if p]
        per_file_paras[filename] = compare_paras

    raw_para_count = len(cleaned_paras)

    # 5) Exact dedup
    uniq = []
    seen_hash = set()
    for p in cleaned_paras:
        h = hashlib.sha1(p.encode("utf-8")).hexdigest()
        if h not in seen_hash:
            seen_hash.add(h)
            uniq.append(p)

    exact_dedup_count = len(uniq)

    if not uniq:
        raise RuntimeError("All paragraphs removed by cleaning. Relax thresholds.")

    # 6) Near dedup
    vectorizer = TfidfVectorizer(
        sublinear_tf=True,
        strip_accents="unicode",
        token_pattern=r"(?u)\b\w\w+\b",
        min_df=2,
        max_df=0.98,
    )
    X = vectorizer.fit_transform(uniq)
    n = X.shape[0]

    find, union = union_find_make(n)

    for s in range(0, n, BATCH):
        e = min(s + BATCH, n)
        sim = cosine_similarity(X[s:e], X)
        for i_local in range(e - s):
            i = s + i_local
            row = sim[i_local]
            js = np.where(row[i + 1:] >= NEAR_DUP_THRESHOLD)[0]
            for j_off in js:
                j = i + 1 + int(j_off)
                union(i, j)

    clusters = defaultdict(list)
    for i in range(n):
        clusters[find(i)].append(i)

    keep_idx = []
    near_dup_removed = 0
    for members in clusters.values():
        members = sorted(members, key=lambda k: len(uniq[k]), reverse=True)
        keep_idx.append(members[0])
        near_dup_removed += max(0, len(members) - 1)

    keep_idx = sorted(keep_idx)
    final_paras = [uniq[i] for i in keep_idx]

    # 7a) Per-file cleaned outputs for direct comparison with originals.
    per_file_written = 0
    per_file_empty = 0
    for filename in sorted(file_lines.keys()):
        src_paras = per_file_paras.get(filename, [])
        kept_paras = []
        seen_local = set()
        for p in src_paras:
            if p not in seen_local:
                seen_local.add(p)
                kept_paras.append(p)

        out_fp = per_file_out_dir / filename
        out_fp.write_text("\n\n\n".join(kept_paras), encoding="utf-8")
        per_file_written += 1
        if not kept_paras:
            per_file_empty += 1

    # 7b) Write cleaned corpus
    cleaned_combined.write_text("\n\n\n".join(final_paras), encoding="utf-8")

    # 8) Local cleanup report
    top_template = sorted(
        ((ln, c) for ln, c in line_df.items() if ln in template_lines),
        key=lambda x: x[1], reverse=True
    )[:40]

    with cleanup_report.open("w", encoding="utf-8") as f:
        f.write("Smart Cleanup Report\n")
        f.write("=" * 80 + "\n\n")
        f.write(f"Input folder: {input_dir}\n")
        f.write(f"Files processed: {n_files}\n")
        f.write(f"Total lines scanned: {total_line_count}\n")
        f.write(f"Template DF ratio: {TEMPLATE_DF_RATIO}\n")
        f.write(f"Lines removed (template + structural): {removed_line_count}\n")
        f.write(f"Adjacent duplicate links removed: {removed_adjacent_duplicate_links}\n")
        f.write(f"Duplicate PDF links removed (file-wide): {removed_duplicate_pdf_links}\n")
        f.write(f"Paragraphs after line-clean: {raw_para_count}\n")
        f.write(f"Paragraphs after exact dedup: {exact_dedup_count}\n")
        f.write(f"Near-dup threshold: {NEAR_DUP_THRESHOLD}\n")
        f.write(f"Paragraphs removed as near-dup: {near_dup_removed}\n")
        f.write(f"Final paragraphs kept: {len(final_paras)}\n")
        f.write(f"Vocabulary size (for near-dup TF-IDF): {len(vectorizer.vocabulary_)}\n")
        f.write(f"Per-file output folder: {per_file_out_dir}\n")
        f.write(f"Per-file outputs written: {per_file_written}\n")
        f.write(f"Per-file outputs with no kept paragraphs: {per_file_empty}\n")
        f.write("Per-file output mode: line-level cleanup + local exact dedup (comparison-safe)\n")
        f.write(f"\nOutput cleaned corpus: {cleaned_combined}\n\n")
        f.write("Top template lines (normalized)\n")
        f.write("-" * 80 + "\n")
        for ln, c in top_template:
            f.write(f"[{c:4d} files] {ln[:260]}\n")

    # 9) Outer general report summary
    with general_report.open("w", encoding="utf-8") as f:
        f.write("General Cleaning Summary (Crawled Text Pipeline)\n")
        f.write("=" * 90 + "\n\n")
        f.write("This report summarizes what was implemented in the smart cleanup phase.\n\n")
        f.write("Implemented steps\n")
        f.write("-" * 90 + "\n")
        f.write(f"1. Read all crawled .txt files from {input_dir}.\n")
        f.write("2. Built global line document-frequency map (line appears in how many files).\n")
        f.write("3. Marked high-frequency template lines as junk (DF ratio > configured threshold).\n")
        f.write("4. Removed structural junk lines (image markdown, nav-link heavy bullets, separators).\n")
        f.write("5. Removed adjacent duplicate links when the same URL appeared back-to-back in a line.\n")
        f.write("6. Removed duplicate PDF links when exact same PDF URL appeared more than once in a file.\n")
        f.write("7. Split remaining content into paragraphs and filtered short/noisy URL-heavy paragraphs.\n")
        f.write("8. Applied near-duplicate deduplication using TF-IDF + cosine similarity.\n")
        f.write("9. Kept one representative per near-duplicate cluster (longest paragraph).\n")
        f.write("10. Applied exact deduplication using SHA1 hash.\n")
        f.write("11. Wrote final cleaned combined file for downstream RAG indexing.\n")
        f.write("12. Wrote per-file cleaned outputs for direct before-vs-after comparison.\n\n")

        f.write("Previous scripts in the pipeline\n")
        f.write("-" * 90 + "\n")
        f.write("stage01_trim_crawled_output_files.py\n")
        f.write("stage02_remove_image_lines_from_crawled_output.py\n")
        f.write("stage03_remove_samarth_lines_from_crawled_output.py\n")
        f.write("stage04_remove_gymkhana_section.py\n")
        f.write("stage00_crawl_sitemap_in_parallel.py\n")
        f.write("stage06_tfidf_similarity_analysis.py\n")
        f.write("stage07_smart_cleanup.py (this step)\n\n")

        f.write("Key configuration\n")
        f.write("-" * 90 + "\n")
        f.write(f"TEMPLATE_DF_RATIO = {TEMPLATE_DF_RATIO}\n")
        f.write(f"NEAR_DUP_THRESHOLD = {NEAR_DUP_THRESHOLD}\n")
        f.write(f"MIN_PAR_LEN = {MIN_PAR_LEN}\n")
        f.write(f"BATCH = {BATCH}\n\n")

        f.write("Current run outputs\n")
        f.write("-" * 90 + "\n")
        f.write(f"Local cleanup report: {cleanup_report}\n")
        f.write(f"Cleaned combined file: {cleaned_combined}\n")
        f.write(f"Per-file cleaned output folder: {per_file_out_dir}\n")
        f.write(f"General summary file: {general_report}\n\n")

        f.write("Run metrics (this execution)\n")
        f.write("-" * 90 + "\n")
        f.write(f"Files processed: {n_files}\n")
        f.write(f"Total lines scanned: {total_line_count}\n")
        f.write(f"Lines removed: {removed_line_count}\n")
        f.write(f"Adjacent duplicate links removed: {removed_adjacent_duplicate_links}\n")
        f.write(f"Duplicate PDF links removed (file-wide): {removed_duplicate_pdf_links}\n")
        f.write(f"Paragraphs after cleaning: {raw_para_count}\n")
        f.write(f"After exact dedup: {exact_dedup_count}\n")
        f.write(f"Removed near-duplicates: {near_dup_removed}\n")
        f.write(f"Final paragraphs kept: {len(final_paras)}\n")
        f.write(f"TF-IDF vocabulary size: {len(vectorizer.vocabulary_)}\n")
        f.write(f"Per-file outputs written: {per_file_written}\n")
        f.write(f"Per-file outputs with no kept paragraphs: {per_file_empty}\n")
        f.write("\n")
        f.write("Important note\n")
        f.write("-" * 90 + "\n")
        f.write(f"Original files in {input_dir} were not overwritten.\n")
        f.write(f"Per-file cleaned outputs are written to {per_file_out_dir}.\n")

    print("Done.")
    print("Cleaned corpus:", cleaned_combined)
    print("Per-file cleaned outputs:", per_file_out_dir)
    print("Cleanup report:", cleanup_report)
    print("General report:", general_report)


if __name__ == "__main__":
    args = parse_args()
    main(
        input_dir=args.input_dir,
        out_dir=args.analysis_out_dir,
        per_file_out_dir=args.per_file_out_dir,
    )
