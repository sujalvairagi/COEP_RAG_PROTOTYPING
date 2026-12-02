from __future__ import annotations

import json
import hashlib
import re
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Set
from urllib.parse import quote, unquote, urlparse

import requests
import urllib3
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry


BASE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = BASE_DIR.parents[1]
TARGET_DIR = PROJECT_ROOT / "data" / "raw"
ASSETS_DIR = PROJECT_ROOT / "data" / "crawl" / "assets" / "downloaded"
INDEX_FILE = ASSETS_DIR / "pdf_download_index.json"
REPORTS_DIR = PROJECT_ROOT / "data" / "crawl" / "reports"
CONNECT_TIMEOUT_SECONDS = 10
READ_TIMEOUT_SECONDS = 60
MAX_DOWNLOAD_BYTES = 50 * 1024 * 1024
MAX_FILENAME_LENGTH = 100
MAX_SOURCE_FOLDER_LENGTH = 80
SAVE_INDEX_EVERY = 25

MAX_RETRIES = 2
USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) "
    "Chrome/124.0.0.0 Safari/537.36"
)
DEFAULT_HEADERS = {
    "User-Agent": USER_AGENT,
    "Accept": "application/pdf,application/msword,application/vnd.openxmlformats-officedocument.wordprocessingml.document,*/*",
}
INSECURE_SSL_FALLBACK_DOMAINS = {"coep.org.in", "www.coep.org.in"}

ASSET_EXTENSIONS = (".pdf", ".docx", ".doc", ".csv", ".xlsx", ".zip")

MD_LINK_PATTERN = re.compile(r"!?\[[^\]]*\]\((https?://[^)\s]+)\)", re.IGNORECASE)
RAW_URL_PATTERN = re.compile(r"https?://[^\s)\]>\"']+", re.IGNORECASE)


@dataclass
class FileStats:
    source_file: str
    found_assets: int = 0
    downloaded: int = 0
    reused: int = 0
    skipped_duplicates: int = 0
    failed: int = 0
    by_extension: Dict[str, Dict[str, int]] = field(default_factory=dict)


@dataclass
class DownloadRecord:
    source_file: str
    source_stem: str
    pdf_url: str
    local_pdf_path: str
    status: str
    downloaded_at: Optional[str] = None
    reused: bool = False
    error: Optional[str] = None
    error_type: Optional[str] = None
    asset_extension: Optional[str] = None
    run_id: Optional[str] = None
    processed_at: Optional[str] = None


def create_http_session() -> requests.Session:
    session = requests.Session()
    retry = Retry(
        total=MAX_RETRIES,
        connect=MAX_RETRIES,
        read=MAX_RETRIES,
        status=MAX_RETRIES,
        backoff_factor=0.5,
        status_forcelist=(429, 500, 502, 503, 504),
        allowed_methods=frozenset({"GET"}),
        raise_on_status=False,
    )
    adapter = HTTPAdapter(max_retries=retry)
    session.mount("http://", adapter)
    session.mount("https://", adapter)
    session.headers.update(DEFAULT_HEADERS)
    return session


def fix_url_encoding(url: str) -> str:
    parsed = urlparse(url.strip())
    # Decode and re-encode to keep non-ASCII paths stable (for example Marathi/Hindi URLs).
    fixed_path = quote(unquote(parsed.path), safe="/-_.~%")
    fixed_query = quote(unquote(parsed.query), safe="=&/%-_.~+") if parsed.query else ""
    return parsed._replace(path=fixed_path, query=fixed_query).geturl()


def normalize_url(url: str) -> str:
    parsed = urlparse(fix_url_encoding(url))
    clean = parsed._replace(fragment="")
    return clean.geturl()


def extract_pdf_urls(markdown_text: str) -> List[str]:
    matches: List[str] = []

    matches.extend(MD_LINK_PATTERN.findall(markdown_text))
    matches.extend(RAW_URL_PATTERN.findall(markdown_text))

    unique_urls: List[str] = []
    seen: Set[str] = set()

    for raw_url in matches:
        normalized = normalize_url(raw_url)
        if normalized in seen:
            continue
        seen.add(normalized)
        unique_urls.append(normalized)

    return [u for u in unique_urls if u.lower().split("?")[0].endswith(ASSET_EXTENSIONS)]


def build_safe_filename(url: str) -> str:
    parsed = urlparse(url)
    name = Path(unquote(parsed.path)).name.strip()
    if not name:
        url_hash = hashlib.sha1(url.encode("utf-8")).hexdigest()[:10]
        return f"unknown_asset_{url_hash}"

    safe_name = re.sub(r'[<>:"/\\|?*]', "_", name)
    safe_name = safe_name.rstrip(". ")
    if not safe_name:
        url_hash = hashlib.sha1(url.encode("utf-8")).hexdigest()[:10]
        return f"unknown_asset_{url_hash}"

    suffix = Path(safe_name).suffix
    stem = Path(safe_name).stem
    url_hash = hashlib.sha1(url.encode("utf-8")).hexdigest()[:10]

    max_stem = MAX_FILENAME_LENGTH - len(suffix) - len(url_hash) - 1
    if max_stem < 8:
        max_stem = 8

    if len(safe_name) > MAX_FILENAME_LENGTH:
        stem = stem[:max_stem]
        safe_name = f"{stem}_{url_hash}{suffix}"

    return safe_name


def build_safe_source_folder(source_stem: str) -> str:
    safe = re.sub(r'[<>:"/\\|?*]', "_", source_stem).rstrip(". ")
    if not safe:
        return "source_unknown"
    if len(safe) <= MAX_SOURCE_FOLDER_LENGTH:
        return safe
    stem_hash = hashlib.sha1(source_stem.encode("utf-8")).hexdigest()[:10]
    keep = MAX_SOURCE_FOLDER_LENGTH - len(stem_hash) - 1
    if keep < 8:
        keep = 8
    return f"{safe[:keep]}_{stem_hash}"


def ensure_unique_path(dest_dir: Path, file_name: str) -> Path:
    candidate = dest_dir / file_name
    if not candidate.exists():
        return candidate

    stem = Path(file_name).stem
    suffix = Path(file_name).suffix

    index = 2
    while True:
        candidate = dest_dir / f"{stem}_{index}{suffix}"
        if not candidate.exists():
            return candidate
        index += 1


def _stream_download(session: requests.Session, url: str, dest_path: Path, verify_ssl: bool) -> None:
    with session.get(
        url,
        timeout=(CONNECT_TIMEOUT_SECONDS, READ_TIMEOUT_SECONDS),
        stream=True,
        verify=verify_ssl,
        allow_redirects=True,
    ) as response:
        response.raise_for_status()

        total_bytes = 0
        with dest_path.open("wb") as target:
            for chunk in response.iter_content(chunk_size=8192):
                if not chunk:
                    continue
                total_bytes += len(chunk)
                if total_bytes > MAX_DOWNLOAD_BYTES:
                    raise ValueError(f"download exceeded {MAX_DOWNLOAD_BYTES} bytes")
                target.write(chunk)


def _candidate_urls(url: str) -> List[str]:
    normalized_input = normalize_url(url)
    parsed = urlparse(normalized_input)
    candidates = [normalized_input]
    if parsed.scheme == "http":
        candidates.append(parsed._replace(scheme="https").geturl())
    unique: List[str] = []
    seen: Set[str] = set()
    for item in candidates:
        normalized = normalize_url(item)
        if normalized in seen:
            continue
        seen.add(normalized)
        unique.append(item)
    return unique


def classify_download_exception(exc: Exception) -> str:
    if isinstance(exc, requests.exceptions.SSLError):
        return "SSL_ERROR"
    if isinstance(exc, requests.exceptions.Timeout):
        return "TIMEOUT"
    if isinstance(exc, requests.exceptions.ConnectionError):
        return "CONNECTION_ERROR"
    if isinstance(exc, requests.exceptions.HTTPError):
        status_code = None
        if getattr(exc, "response", None) is not None:
            status_code = exc.response.status_code
        if status_code is not None:
            return f"HTTP_{status_code}"
        return "HTTP_ERROR"
    if isinstance(exc, ValueError):
        return "SIZE_LIMIT"
    return f"UNKNOWN_{type(exc).__name__.upper()}"


def error_type_from_message(message: str) -> str:
    token = message.split("|", 1)[0].strip()
    if re.fullmatch(r"[A-Z0-9_]+", token or ""):
        return token
    return "UNKNOWN"


def download_file(session: requests.Session, url: str, dest_path: Path) -> str:
    errors: List[str] = []
    dest_path.parent.mkdir(parents=True, exist_ok=True)

    for candidate_url in _candidate_urls(url):
        try:
            _stream_download(session=session, url=candidate_url, dest_path=dest_path, verify_ssl=True)
            return candidate_url
        except requests.exceptions.SSLError as exc:
            host = urlparse(candidate_url).netloc.lower()
            if host in INSECURE_SSL_FALLBACK_DOMAINS:
                urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)
                try:
                    _stream_download(session=session, url=candidate_url, dest_path=dest_path, verify_ssl=False)
                    return candidate_url
                except Exception as insecure_exc:
                    reason = classify_download_exception(insecure_exc)
                    errors.append(f"{reason}|{candidate_url}: {insecure_exc}")
                    continue
            errors.append(f"SSL_ERROR|{candidate_url}: {exc}")
        except Exception as exc:
            reason = classify_download_exception(exc)
            errors.append(f"{reason}|{candidate_url}: {exc}")

    raise RuntimeError(" ; ".join(errors[:3]))


def load_existing_downloads() -> tuple[Set[str], Dict[str, str], List[DownloadRecord]]:
    if not INDEX_FILE.exists():
        return set(), {}, []

    try:
        with INDEX_FILE.open("r", encoding="utf-8") as index_file:
            payload = json.load(index_file)
    except Exception:
        return set(), {}, []

    raw_records = payload.get("records", [])
    existing_records: List[DownloadRecord] = []
    downloaded_urls: Set[str] = set()
    url_to_local_path: Dict[str, str] = {}

    for record in raw_records:
        try:
            existing_records.append(
                DownloadRecord(
                    source_file=str(record.get("source_file", "")),
                    source_stem=str(record.get("source_stem", "")),
                    pdf_url=str(record.get("pdf_url", "")),
                    local_pdf_path=str(record.get("local_pdf_path", "")),
                    status=str(record.get("status", "")),
                    downloaded_at=record.get("downloaded_at"),
                    reused=bool(record.get("reused", False)),
                    error=record.get("error"),
                    error_type=record.get("error_type"),
                    asset_extension=record.get("asset_extension"),
                    run_id=record.get("run_id"),
                    processed_at=record.get("processed_at"),
                )
            )
        except Exception:
            # Skip malformed historical entries but keep processing usable ones.
            pass

        status = str(record.get("status", ""))
        raw_url = str(record.get("pdf_url", "")).strip()
        local_path = str(record.get("local_pdf_path", "")).strip()
        if status not in {"downloaded", "reused_existing_download"}:
            continue
        if not raw_url or not local_path:
            continue

        normalized_url = normalize_url(raw_url)
        local_fs_path = ASSETS_DIR / Path(local_path.replace("/", "\\"))
        if not local_fs_path.exists():
            continue

        downloaded_urls.add(normalized_url)
        url_to_local_path[normalized_url] = local_path.replace("\\", "/")

    return downloaded_urls, url_to_local_path, existing_records


def save_index(records: List[DownloadRecord]) -> None:
    payload = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "records": [record.__dict__ for record in records],
    }
    with INDEX_FILE.open("w", encoding="utf-8") as index_file:
        json.dump(payload, index_file, indent=2)


def init_ext_bucket(stats_map: Dict[str, Dict[str, int]], extension: str) -> None:
    if extension not in stats_map:
        stats_map[extension] = {
            "found": 0,
            "downloaded": 0,
            "reused": 0,
            "skipped_duplicates": 0,
            "failed": 0,
        }


def extension_from_url(url: str) -> str:
    suffix = Path(urlparse(url).path).suffix.lower()
    return suffix if suffix else ".unknown"


def write_run_report(
    run_id: str,
    total_found_assets: int,
    total_downloaded: int,
    total_reused: int,
    total_skipped_duplicates: int,
    total_failed: int,
    by_extension: Dict[str, Dict[str, int]],
) -> Path:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    report_path = REPORTS_DIR / f"download_run_report_06_{run_id}.txt"

    lines: List[str] = []
    lines.append("=" * 100)
    lines.append("DOWNLOAD RUN REPORT - SCRIPT 06")
    lines.append("=" * 100)
    lines.append(f"Generated at: {datetime.now().isoformat(timespec='seconds')}")
    lines.append(f"Run ID: {run_id}")
    lines.append("")
    lines.append("OVERALL")
    lines.append(f"assets_found={total_found_assets}")
    lines.append(f"downloaded={total_downloaded}")
    lines.append(f"reused={total_reused}")
    lines.append(f"skipped_duplicates={total_skipped_duplicates}")
    lines.append(f"failed={total_failed}")
    lines.append("")
    lines.append("BY EXTENSION")

    for ext in sorted(by_extension.keys()):
        data = by_extension[ext]
        lines.append(
            f"{ext}: found={data['found']}, downloaded={data['downloaded']}, reused={data['reused']}, "
            f"skipped_duplicates={data['skipped_duplicates']}, failed={data['failed']}"
        )

    lines.append("=" * 100)

    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return report_path


def process_one_source_file(
    source_path: Path,
    session: requests.Session,
    downloaded_urls: Set[str],
    run_seen_urls: Set[str],
    url_to_local_path: Dict[str, str],
    records: List[DownloadRecord],
    run_id: str,
) -> FileStats:
    source_key = str(source_path.relative_to(TARGET_DIR)).replace("\\", "/")
    source_stem = source_path.stem
    file_stats = FileStats(source_file=source_key)

    try:
        with source_path.open("r", encoding="utf-8") as source_file:
            content = source_file.read()
    except Exception as exc:
        print(f"  Failed to read {source_key}: {exc}")
        file_stats.failed += 1
        return file_stats

    pdf_urls = extract_pdf_urls(content)
    all_urls = pdf_urls

    file_stats.found_assets = len(pdf_urls)

    source_folder = ASSETS_DIR / build_safe_source_folder(source_path.stem)
    source_folder.mkdir(parents=True, exist_ok=True)

    for url in all_urls:
        now_iso = datetime.now().isoformat(timespec="seconds")
        normalized_url = normalize_url(url)
        extension = extension_from_url(url)
        init_ext_bucket(file_stats.by_extension, extension)
        file_stats.by_extension[extension]["found"] += 1

        # Duplicate within current run (already handled in a previous source file during this run).
        if normalized_url in run_seen_urls:
            local_path = url_to_local_path.get(normalized_url, "")
            records.append(
                DownloadRecord(
                    source_file=source_key,
                    source_stem=source_stem,
                    pdf_url=url,
                    local_pdf_path=local_path,
                    status="skipped_duplicate",
                    reused=True,
                    asset_extension=Path(local_path).suffix.lower() if local_path else Path(urlparse(url).path).suffix.lower(),
                    run_id=run_id,
                    processed_at=now_iso,
                )
            )
            file_stats.skipped_duplicates += 1
            file_stats.by_extension[extension]["skipped_duplicates"] += 1
            continue

        # Reuse from historical index (downloaded in a previous run).
        if normalized_url in downloaded_urls:
            local_path = url_to_local_path.get(normalized_url, "")
            records.append(
                DownloadRecord(
                    source_file=source_key,
                    source_stem=source_stem,
                    pdf_url=url,
                    local_pdf_path=local_path,
                    status="reused_existing_download",
                    reused=True,
                    asset_extension=Path(local_path).suffix.lower() if local_path else Path(urlparse(url).path).suffix.lower(),
                    run_id=run_id,
                    processed_at=now_iso,
                )
            )
            file_stats.reused += 1
            file_stats.by_extension[extension]["reused"] += 1
            run_seen_urls.add(normalized_url)
            continue

        file_name = build_safe_filename(url)
        destination = ensure_unique_path(source_folder, file_name)

        try:
            final_url = download_file(session=session, url=url, dest_path=destination)
            final_normalized = normalize_url(final_url)
            relative_path = str(destination.relative_to(ASSETS_DIR)).replace("\\", "/")

            downloaded_urls.add(normalized_url)
            downloaded_urls.add(final_normalized)
            run_seen_urls.add(normalized_url)
            run_seen_urls.add(final_normalized)
            url_to_local_path[normalized_url] = relative_path
            url_to_local_path[final_normalized] = relative_path
            file_stats.downloaded += 1
            file_stats.by_extension[extension]["downloaded"] += 1
            records.append(
                DownloadRecord(
                    source_file=source_key,
                    source_stem=source_stem,
                    pdf_url=url,
                    local_pdf_path=relative_path,
                    status="downloaded",
                    downloaded_at=now_iso,
                    asset_extension=Path(relative_path).suffix.lower(),
                    run_id=run_id,
                    processed_at=now_iso,
                )
            )
        except Exception as exc:
            file_stats.failed += 1
            if destination.exists():
                destination.unlink(missing_ok=True)
            error_message = str(exc)
            error_type = classify_download_exception(exc)
            if isinstance(exc, RuntimeError):
                error_type = error_type_from_message(error_message)

            print(f"  Failed downloading {url}: [{error_type}] {error_message}")
            file_stats.by_extension[extension]["failed"] += 1
            records.append(
                DownloadRecord(
                    source_file=source_key,
                    source_stem=source_stem,
                    pdf_url=url,
                    local_pdf_path="",
                    status="failed",
                    error=error_message,
                    error_type=error_type,
                    asset_extension=Path(urlparse(url).path).suffix.lower(),
                    run_id=run_id,
                    processed_at=now_iso,
                )
            )

    return file_stats


def main() -> None:
    txt_files = sorted(TARGET_DIR.glob("*.txt"))
    if not txt_files:
        txt_files = sorted(TARGET_DIR.rglob("*.txt"))
    if not txt_files:
        raise FileNotFoundError(f"No .txt files found in {TARGET_DIR}")

    ASSETS_DIR.mkdir(parents=True, exist_ok=True)

    downloaded_urls, url_to_local_path, records = load_existing_downloads()
    run_seen_urls: Set[str] = set()
    current_run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    session = create_http_session()

    total_found_assets = 0
    total_downloaded = 0
    total_reused = 0
    total_skipped_duplicates = 0
    total_failed = 0
    total_by_extension: Dict[str, Dict[str, int]] = {}

    interrupted = False
    try:
        for index, source_path in enumerate(txt_files, start=1):
            percent = index / len(txt_files) * 100.0
            print(
                f"[{index}/{len(txt_files)} | {percent:6.2f}%] Processing {source_path.name}",
                flush=True,
            )
            stats = process_one_source_file(
                source_path=source_path,
                session=session,
                downloaded_urls=downloaded_urls,
                run_seen_urls=run_seen_urls,
                url_to_local_path=url_to_local_path,
                records=records,
                run_id=current_run_id,
            )

            total_found_assets += stats.found_assets
            total_downloaded += stats.downloaded
            total_reused += stats.reused
            total_skipped_duplicates += stats.skipped_duplicates
            total_failed += stats.failed

            for ext, values in stats.by_extension.items():
                init_ext_bucket(total_by_extension, ext)
                total_by_extension[ext]["found"] += values["found"]
                total_by_extension[ext]["downloaded"] += values["downloaded"]
                total_by_extension[ext]["reused"] += values["reused"]
                total_by_extension[ext]["skipped_duplicates"] += values["skipped_duplicates"]
                total_by_extension[ext]["failed"] += values["failed"]

            print(
                "  "
                f"assets={stats.found_assets}, "
                f"downloaded={stats.downloaded}, reused={stats.reused}, skipped_duplicates={stats.skipped_duplicates}, failed={stats.failed}"
            )

            if index % SAVE_INDEX_EVERY == 0:
                save_index(records)
    except KeyboardInterrupt:
        interrupted = True
        print("\nInterrupted by user. Saving partial index and summary...")
    finally:
        save_index(records)
        session.close()

    print("\nDownload complete.")
    if interrupted:
        print("Run was interrupted, but partial progress has been saved.")
    print(f"Assets folder: {ASSETS_DIR}")
    print(f"Download index: {INDEX_FILE}")
    print(f"Run ID: {current_run_id}")
    print(
        "Summary: "
        f"assets_found={total_found_assets}, "
        f"downloaded={total_downloaded}, "
        f"reused={total_reused}, "
        f"skipped_duplicates={total_skipped_duplicates}, "
        f"failed={total_failed}"
    )

    print("By extension:")
    for ext in sorted(total_by_extension.keys()):
        data = total_by_extension[ext]
        print(
            f"  {ext}: found={data['found']}, downloaded={data['downloaded']}, reused={data['reused']}, "
            f"skipped_duplicates={data['skipped_duplicates']}, failed={data['failed']}"
        )

    run_report_path = write_run_report(
        run_id=current_run_id,
        total_found_assets=total_found_assets,
        total_downloaded=total_downloaded,
        total_reused=total_reused,
        total_skipped_duplicates=total_skipped_duplicates,
        total_failed=total_failed,
        by_extension=total_by_extension,
    )
    print(f"Run report: {run_report_path}")


if __name__ == "__main__":
    main()
