#!/usr/bin/env python3
"""Build a simple manifest for TXT files in a directory."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Iterable

ASSET_START = "===== EXTRACTED ASSET START ====="

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_INPUT_DIR = PROJECT_ROOT / "data" / "raw"
DEFAULT_OUTPUT_FILE = PROJECT_ROOT / "artifacts" / "chunking" / "manifest.csv"


def iter_txt_files(root: Path) -> Iterable[Path]:
    for path in sorted(root.rglob("*.txt")):
        if path.is_file():
            yield path


def main() -> int:
    parser = argparse.ArgumentParser(description="Build a TXT file manifest")
    parser.add_argument(
        "--input-dir",
        default=str(DEFAULT_INPUT_DIR),
        help="Directory containing TXT files",
    )
    parser.add_argument(
        "--output-file",
        default=str(DEFAULT_OUTPUT_FILE),
        help="Output CSV file path",
    )
    args = parser.parse_args()

    input_dir = Path(args.input_dir)
    output_file = Path(args.output_file)
    output_file.parent.mkdir(parents=True, exist_ok=True)

    total_files = 0
    empty_files = 0
    asset_files = 0
    total_words = 0

    with output_file.open("w", encoding="utf-8", newline="") as csv_f:
        writer = csv.writer(csv_f)
        writer.writerow(
            [
                "rel_path",
                "bytes",
                "lines",
                "words",
                "non_empty",
                "has_asset_block",
            ]
        )

        for path in iter_txt_files(input_dir):
            total_files += 1
            text = path.read_text(encoding="utf-8", errors="replace")
            rel_path = path.relative_to(input_dir).as_posix()
            byte_size = path.stat().st_size
            lines = text.splitlines()
            words = text.split()
            non_empty = bool(text.strip())
            has_asset = ASSET_START in text

            if not non_empty:
                empty_files += 1
            if has_asset:
                asset_files += 1

            total_words += len(words)

            writer.writerow(
                [
                    rel_path,
                    byte_size,
                    len(lines),
                    len(words),
                    str(non_empty).lower(),
                    str(has_asset).lower(),
                ]
            )

    avg_words = (total_words / total_files) if total_files else 0
    print(
        "Files: {total}, empty: {empty}, asset: {asset}, avg words: {avg:.1f}".
        format(
            total=total_files,
            empty=empty_files,
            asset=asset_files,
            avg=avg_words,
        )
    )
    print("Wrote manifest to {path}".format(path=output_file))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
