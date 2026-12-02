from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
TARGET_DIR = PROJECT_ROOT / "data" / "crawl" / "raw" / "crawled_output"

LINES_TO_REMOVE = {
    "## Gymkhana Section",
    "![](https://www.coeptech.ac.in/wp-content/uploads/2025/04/bnr-single-300x68-1.png)",
    "[Home](https://www.coeptech.ac.in)[Facilities](https://www.coeptech.ac.in/useful-links/)[University Sections](https://www.coeptech.ac.in/useful-links/university-sections/)[Gymkhana Section](https://www.coeptech.ac.in/useful-links/university-sections/gymkhana-section/)",
    "  * [Central Purchase & Stores](https://www.coeptech.ac.in/useful-links/university-sections/central-store/)",
    "  * [Gymkhana Section](https://www.coeptech.ac.in/useful-links/university-sections/gymkhana-section/)",
    "  * [Account Section](https://www.coeptech.ac.in/useful-links/university-sections/ac-section/)",
    "    * [Downloads](https://www.coeptech.ac.in/useful-links/university-sections/ac-section/downloads/)",
    "    * [Fees Structure](https://www.coeptech.ac.in/useful-links/university-sections/ac-section/fees-structure/)",
    "    * [Notices](https://www.coeptech.ac.in/useful-links/university-sections/ac-section/notices/)",
    "    * [Staff](https://www.coeptech.ac.in/useful-links/university-sections/ac-section/staff/)",
    "  * [Establishment Section](https://www.coeptech.ac.in/useful-links/university-sections/est-section/)",
    "    * [About](https://www.coeptech.ac.in/useful-links/university-sections/est-section/about/)",
    "    * [Notices](https://www.coeptech.ac.in/useful-links/university-sections/est-section/notices/)",
    "    * [Staff](https://www.coeptech.ac.in/useful-links/university-sections/est-section/staff/)",
    "  * [Students Section](https://www.coeptech.ac.in/useful-links/university-sections/students-section/)",
    "    * [About](https://www.coeptech.ac.in/useful-links/university-sections/students-section/about/)",
    "    * [Downloads](https://www.coeptech.ac.in/useful-links/university-sections/students-section/downloads/)",
    "    * [Notices](https://www.coeptech.ac.in/useful-links/university-sections/students-section/notices/)",
    "    * [Staff](https://www.coeptech.ac.in/useful-links/university-sections/students-section/staff/)",
    "  * [Scholarship Section](https://www.coeptech.ac.in/useful-links/university-sections/mis-section/)",
    "    * [Downloads](https://www.coeptech.ac.in/useful-links/university-sections/mis-section/downloads/)",
    "    * [Notices](https://www.coeptech.ac.in/useful-links/university-sections/mis-section/notices/)",
    "    * [Staff](https://www.coeptech.ac.in/useful-links/university-sections/mis-section/staff/)",
    "  * [Examination Section](https://www.coeptech.ac.in/useful-links/university-sections/notices/)",
    "    * [Examination](https://www.coeptech.ac.in/useful-links/university-sections/notices/examination/)",
}


def remove_lines_from_file(file_path: Path) -> tuple[int, int]:
    with file_path.open("r", encoding="utf-8") as file_handle:
        lines = file_handle.readlines()

    kept_lines = []
    removed_lines = 0
    for line in lines:
        if line.rstrip("\r\n") in LINES_TO_REMOVE:
            removed_lines += 1
        else:
            kept_lines.append(line)

    if removed_lines > 0:
        with file_path.open("w", encoding="utf-8") as file_handle:
            file_handle.writelines(kept_lines)

    return removed_lines, len(lines)


def main() -> None:
    txt_files = sorted(TARGET_DIR.glob("*.txt"))
    if not txt_files:
        raise FileNotFoundError(f"No .txt files found in {TARGET_DIR}")

    updated_files = 0
    total_removed = 0

    for file_path in txt_files:
        removed_lines, _ = remove_lines_from_file(file_path)
        if removed_lines:
            updated_files += 1
            total_removed += removed_lines

    print(
        f"Processed {len(txt_files)} files in {TARGET_DIR}. "
        f"Updated {updated_files} files and removed {total_removed} lines."
    )


if __name__ == "__main__":
    main()