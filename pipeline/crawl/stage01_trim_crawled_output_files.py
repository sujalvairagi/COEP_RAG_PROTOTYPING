from pathlib import Path


START_INDEX = 665
TRAILING_LINES_TO_DROP = 45
PROJECT_ROOT = Path(__file__).resolve().parents[2]
TARGET_DIR = PROJECT_ROOT / "data" / "crawl" / "raw" / "crawled_output"


def trim_file(file_path: Path) -> None:
    with file_path.open("r", encoding="utf-8") as source_file:
        lines = source_file.readlines()

    trimmed_lines = lines[START_INDEX : len(lines) - TRAILING_LINES_TO_DROP]

    with file_path.open("w", encoding="utf-8") as target_file:
        target_file.writelines(trimmed_lines)


def main() -> None:
    txt_files = sorted(TARGET_DIR.glob("*.txt"))
    if not txt_files:
        raise FileNotFoundError(f"No .txt files found in {TARGET_DIR}")

    for file_path in txt_files:
        trim_file(file_path)

    print(f"Processed {len(txt_files)} files in {TARGET_DIR}")


if __name__ == "__main__":
    main()