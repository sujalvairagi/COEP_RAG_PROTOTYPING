"""
Analyze paragraph similarity for combined_all_crawled_data.txt using TF-IDF.

Outputs in analysis_output:
- tfidf_similarity_histogram.png
- stage06_tfidf_similarity_report.txt

Requested outputs:
- Count of paragraphs having at least one similarity > 0.9
- Pair-count buckets for similarities in ranges:
  0.1-0.2, 0.2-0.3, ..., 0.9-1.0, and 1.0
- Example paragraph pairs for each bucket.
"""

from __future__ import annotations

from pathlib import Path
import re
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


# Paths
BASE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = BASE_DIR.parents[1]
ANALYSIS_DIR = PROJECT_ROOT / "data" / "crawl" / "processed" / "analysis_output"
INPUT_FILE = ANALYSIS_DIR / "combined_all_crawled_data.txt"
REPORT_FILE = ANALYSIS_DIR / "stage06_tfidf_similarity_report.txt"
HIST_FILE = ANALYSIS_DIR / "tfidf_similarity_histogram.png"

# Parameters
MIN_PARAGRAPH_CHARS = 40
BATCH_SIZE = 300
EXAMPLES_PER_BUCKET = 3
HIGH_SIM_THRESHOLD = 0.9

# Buckets for the requested report examples and counts
BUCKET_LABELS = [
    "0.1-0.2",
    "0.2-0.3",
    "0.3-0.4",
    "0.4-0.5",
    "0.5-0.6",
    "0.6-0.7",
    "0.7-0.8",
    "0.8-0.9",
    "0.9-1.0",
    "1.0",
]


def normalize_paragraph(text: str) -> str:
    text = text.replace("\u00a0", " ")
    text = re.sub(r"\s+", " ", text).strip()
    return text


def split_paragraphs(text: str) -> List[str]:
    # Paragraphs are separated by 2+ blank lines in the merged file.
    raw = re.split(r"(?:\r?\n\s*){2,}", text)
    paragraphs = []
    for p in raw:
        p = normalize_paragraph(p)
        if len(p) >= MIN_PARAGRAPH_CHARS:
            paragraphs.append(p)
    return paragraphs


def bucket_label(sim: float) -> str | None:
    if sim < 0.1:
        return None
    if np.isclose(sim, 1.0):
        return "1.0"
    if sim < 1.0:
        idx = int(np.floor(sim * 10))
        idx = max(1, min(9, idx))
        return BUCKET_LABELS[idx - 1]
    return None


def preview(text: str, max_len: int = 500) -> str:
    if len(text) <= max_len:
        return text
    return text[:max_len] + " ..."


def main() -> None:
    if not INPUT_FILE.exists():
        raise FileNotFoundError(f"Input file not found: {INPUT_FILE}")

    ANALYSIS_DIR.mkdir(parents=True, exist_ok=True)

    print(f"Reading input: {INPUT_FILE}")
    text = INPUT_FILE.read_text(encoding="utf-8", errors="ignore")
    paragraphs = split_paragraphs(text)
    n = len(paragraphs)

    if n < 2:
        raise ValueError("Need at least 2 paragraphs for similarity analysis.")

    print(f"Paragraphs loaded: {n}")

    print("Building TF-IDF vectors...")
    vectorizer = TfidfVectorizer(
        sublinear_tf=True,
        strip_accents="unicode",
        analyzer="word",
        token_pattern=r"(?u)\b\w\w+\b",
        min_df=2,
        max_df=0.98,
    )
    X = vectorizer.fit_transform(paragraphs)

    print(f"Vocabulary size: {len(vectorizer.vocabulary_)}")

    # Stats containers
    pair_bucket_counts: Dict[str, int] = {label: 0 for label in BUCKET_LABELS}
    bucket_examples: Dict[str, List[Tuple[int, int, float]]] = {label: [] for label in BUCKET_LABELS}
    has_match_over_09 = np.zeros(n, dtype=bool)

    # Histogram over all upper-triangle similarities (not sampled)
    hist_bins = np.linspace(0.0, 1.0, 51)  # 50 bins
    hist_counts = np.zeros(len(hist_bins) - 1, dtype=np.int64)

    total_pairs = n * (n - 1) // 2
    processed_pairs = 0

    print("Computing cosine similarities in batches...")
    for start in range(0, n, BATCH_SIZE):
        end = min(start + BATCH_SIZE, n)
        block = cosine_similarity(X[start:end], X)

        for local_i in range(end - start):
            i = start + local_i
            row = block[local_i]

            # Use only upper triangle to avoid double-counting and self-pairs.
            valid = row[i + 1 :]
            if valid.size == 0:
                continue

            # Histogram update (all similarities).
            hist_counts += np.histogram(valid, bins=hist_bins)[0]

            # Paragraphs with at least one match > 0.9.
            high_mask = valid > HIGH_SIM_THRESHOLD
            if np.any(high_mask):
                has_match_over_09[i] = True
                js = np.nonzero(high_mask)[0] + (i + 1)
                has_match_over_09[js] = True

            # Pair bucket counts + examples for >= 0.1
            idxs = np.nonzero(valid >= 0.1)[0]
            if idxs.size == 0:
                processed_pairs += valid.size
                continue

            sims = valid[idxs]
            js = idxs + (i + 1)

            # Count exact 1.0 separately
            exact_one = np.isclose(sims, 1.0)
            if np.any(exact_one):
                pair_bucket_counts["1.0"] += int(np.sum(exact_one))

            non_exact = ~exact_one
            if np.any(non_exact):
                bucket_idx = np.floor(sims[non_exact] * 10).astype(int)
                bucket_idx = np.clip(bucket_idx, 1, 9)
                binc = np.bincount(bucket_idx, minlength=10)
                for k in range(1, 10):
                    pair_bucket_counts[BUCKET_LABELS[k - 1]] += int(binc[k])

            # Collect a few examples per bucket.
            for pos, sim in enumerate(sims):
                label = bucket_label(float(sim))
                if label is None:
                    continue
                if len(bucket_examples[label]) < EXAMPLES_PER_BUCKET:
                    bucket_examples[label].append((i, int(js[pos]), float(sim)))

            processed_pairs += valid.size

        print(f"  Processed rows {start}-{end - 1} / {n - 1}")

    high_para_count = int(np.sum(has_match_over_09))

    # Plot histogram
    print(f"Saving histogram: {HIST_FILE}")
    fig, ax = plt.subplots(figsize=(11, 5.5))
    centers = (hist_bins[:-1] + hist_bins[1:]) / 2
    widths = np.diff(hist_bins)
    ax.bar(centers, hist_counts, width=widths, align="center", color="#4C72B0", edgecolor="white", linewidth=0.5)
    ax.axvline(HIGH_SIM_THRESHOLD, color="#D62728", linewidth=2, label="> 0.9 threshold")
    ax.set_title("Paragraph Pair Similarity Distribution (TF-IDF Cosine)")
    ax.set_xlabel("Cosine similarity")
    ax.set_ylabel("Number of paragraph pairs")
    ax.set_yscale("log")
    ax.legend()
    plt.tight_layout()
    fig.savefig(HIST_FILE, dpi=160)
    plt.close(fig)

    # Write report
    print(f"Saving report: {REPORT_FILE}")
    with REPORT_FILE.open("w", encoding="utf-8") as f:
        f.write("TF-IDF Paragraph Similarity Report\n")
        f.write("=" * 80 + "\n\n")
        f.write(f"Input file: {INPUT_FILE}\n")
        f.write(f"Total paragraphs analyzed: {n}\n")
        f.write(f"Vocabulary size: {len(vectorizer.vocabulary_)}\n")
        f.write(f"Total unique paragraph pairs: {total_pairs}\n")
        f.write(f"Processed pairs: {processed_pairs}\n")
        f.write(f"Paragraphs having at least one match > 0.9: {high_para_count}\n")
        f.write(f"Percent paragraphs with >0.9 match: {100.0 * high_para_count / n:.2f}%\n\n")

        f.write("Pair counts by similarity bucket\n")
        f.write("-" * 80 + "\n")
        for label in BUCKET_LABELS:
            count = pair_bucket_counts[label]
            pct = (100.0 * count / total_pairs) if total_pairs else 0.0
            f.write(f"{label:>8}: {count:>12} pairs ({pct:6.3f}%)\n")
        f.write("\n")

        f.write("Example paragraph pairs for each bucket\n")
        f.write("-" * 80 + "\n\n")

        for label in BUCKET_LABELS:
            f.write(f"Bucket {label}\n")
            f.write("~" * 80 + "\n")
            examples = bucket_examples[label]
            if not examples:
                f.write("No pair found in this bucket.\n\n")
                continue

            for idx, (i, j, sim) in enumerate(examples, 1):
                f.write(f"Example {idx}: paragraph #{i} vs paragraph #{j} | similarity={sim:.4f}\n")
                f.write("Paragraph A:\n")
                f.write(preview(paragraphs[i]) + "\n")
                f.write("Paragraph B:\n")
                f.write(preview(paragraphs[j]) + "\n")
                f.write("-" * 80 + "\n")
            f.write("\n")

    print("Done.")
    print(f"Histogram: {HIST_FILE}")
    print(f"Report:    {REPORT_FILE}")


if __name__ == "__main__":
    main()
