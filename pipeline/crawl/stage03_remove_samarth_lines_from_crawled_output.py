from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
TARGET_DIR = PROJECT_ROOT / "data" / "crawl" / "raw" / "crawled_output"

# Exact lines requested by the user.
EXACT_LINES = {
    "[ Samarth Login ](https://coep.samarth.ac.in/index.php/site/login)",
    "## Samarth eGov User Manuals",
    "### **Employee Module**",
    "**Note:** Please use **MIS** as your username and **Coep@1234** as your initial password. Kindly log in and reset your password upon first access.",
}


def should_remove(line: str) -> bool:
    text = line.strip()

    if "https://coep.samarth.ac.in/index.php/site/login" in text:
        return True

    if text in EXACT_LINES:
        return True

    if "Samarth eGov User Manuals" in text:
        return True
    if text in {"### Employee Module", "### **Employee Module**"}:
        return True
    if text.startswith("**Note:**") and "MIS" in text and "username" in text:
        return True
    if text.startswith("**Note:**") and "Casual Leave" in text and "Adjunct Faculty" in text:
        return True

    # These two lines can vary slightly with spacing or trailing sentence text.
    if text.startswith("**Employee Login & Profile Updation Manual"):
        return True
    if text.startswith("**Leave Application User Manual**"):
        return True
    if text.startswith("Steps to apply for leaves") and "Casual Leave" in text and "Adjunct Faculty" in text:
        return True

    return False


def clean_file(file_path: Path) -> int:
    with file_path.open("r", encoding="utf-8") as source_file:
        lines = source_file.readlines()

    filtered_lines = [line for line in lines if not should_remove(line)]
    removed_count = len(lines) - len(filtered_lines)

    if removed_count:
        with file_path.open("w", encoding="utf-8") as target_file:
            target_file.writelines(filtered_lines)

    return removed_count


def main() -> None:
    txt_files = sorted(TARGET_DIR.glob("*.txt"))
    if not txt_files:
        raise FileNotFoundError(f"No .txt files found in {TARGET_DIR}")

    files_changed = 0
    lines_removed = 0

    for file_path in txt_files:
        removed_count = clean_file(file_path)
        if removed_count:
            files_changed += 1
            lines_removed += removed_count

    print(
        f"Processed {len(txt_files)} files in {TARGET_DIR}. "
        f"Updated {files_changed} files and removed {lines_removed} lines."
    )


if __name__ == "__main__":
    main()