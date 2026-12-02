#!/usr/bin/env python3
"""Run the complete crawl-to-index pipeline with live output and timing reports."""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
REPORTS_DIR = PROJECT_ROOT / "data" / "crawl" / "reports"


@dataclass
class StageResult:
    number: int
    name: str
    script: str
    status: str
    elapsed_seconds: float
    exit_code: int | None = None


class StageFailed(RuntimeError):
    def __init__(self, result: StageResult):
        self.result = result
        super().__init__(
            f"{result.name} failed with exit code {result.exit_code} "
            f"after {result.elapsed_seconds:.1f}s"
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the RAG data pipeline and stream progress to this terminal."
    )
    parser.add_argument("--skip-crawl", action="store_true")
    parser.add_argument("--skip-cleanup", action="store_true")
    parser.add_argument("--skip-download", action="store_true")
    parser.add_argument("--skip-extraction", action="store_true")
    parser.add_argument("--skip-index", action="store_true")
    parser.add_argument(
        "--with-ocr", action="store_true",
        help="Enable CPU Tesseract OCR. Requires Tesseract and PDF rendering tools.",
    )
    parser.add_argument(
        "--include-reports", action="store_true",
        help="Run the optional similarity analysis and inventory reports.",
    )
    parser.add_argument(
        "--embedding-device", choices=("cuda", "cpu"), default="cuda",
        help="Device used by the dense embedding stage (default: cuda).",
    )
    parser.add_argument(
        "--heartbeat-seconds", type=int, default=15,
        help="Print an alive message during quiet stages (default: 15).",
    )
    return parser.parse_args()


def format_duration(seconds: float) -> str:
    hours, remainder = divmod(int(round(seconds)), 3600)
    minutes, secs = divmod(remainder, 60)
    return f"{hours:02d}:{minutes:02d}:{secs:02d}"


def run_stage(
    number: int, total: int, name: str, script: str, heartbeat_seconds: int,
    environment: dict[str, str], extra: list[str] | None = None,
) -> StageResult:
    script_path = PROJECT_ROOT / script
    if not script_path.exists():
        raise StageFailed(StageResult(number, name, script, "FAILED", 0.0))

    command = [sys.executable, "-u", str(script_path), *(extra or [])]
    print("\n" + "=" * 78, flush=True)
    print(f"STAGE {number}/{total}: {name}", flush=True)
    print(f"Command: {' '.join(command)}", flush=True)
    print("=" * 78, flush=True)
    started = time.monotonic()
    process = subprocess.Popen(command, cwd=PROJECT_ROOT, env=environment)
    try:
        while True:
            try:
                return_code = process.wait(timeout=max(1, heartbeat_seconds))
                break
            except subprocess.TimeoutExpired:
                elapsed = time.monotonic() - started
                print(
                    f"[pipeline] {name} is still running "
                    f"({format_duration(elapsed)} elapsed)...", flush=True,
                )
    except KeyboardInterrupt:
        print(f"\n[pipeline] Interrupting {name}...", flush=True)
        process.terminate()
        process.wait()
        raise StageFailed(StageResult(
            number, name, script, "INTERRUPTED",
            time.monotonic() - started, process.returncode,
        ))

    elapsed = time.monotonic() - started
    result = StageResult(
        number, name, script, "SUCCESS" if return_code == 0 else "FAILED",
        elapsed, return_code,
    )
    if return_code != 0:
        raise StageFailed(result)
    print(f"[pipeline] Finished {name} in {format_duration(elapsed)}", flush=True)
    return result


def build_stages(args: argparse.Namespace) -> list[tuple[str, str, list[str]]]:
    stages: list[tuple[str, str, list[str]]] = []
    if not args.skip_crawl:
        stages.append(("Crawl sitemap", "pipeline/crawl/stage00_crawl_sitemap_in_parallel.py", []))
    if not args.skip_cleanup:
        stages.extend([
            ("Trim crawled output", "pipeline/crawl/stage01_trim_crawled_output_files.py", []),
            ("Remove known image lines", "pipeline/crawl/stage02_remove_image_lines_from_crawled_output.py", []),
            ("Remove Samarth boilerplate", "pipeline/crawl/stage03_remove_samarth_lines_from_crawled_output.py", []),
            ("Remove Gymkhana boilerplate", "pipeline/crawl/stage04_remove_gymkhana_section.py", []),
            ("Smart cleanup", "pipeline/crawl/stage07_smart_cleanup.py", []),
        ])
    if args.include_reports:
        stages.extend([
            ("TF-IDF similarity report", "pipeline/crawl/stage06_tfidf_similarity_analysis.py", []),
            ("Project inventory report", "pipeline/crawl/stage08_project_inventory_report.py", []),
        ])
    if not args.skip_download:
        stages.append(("Download linked documents", "pipeline/crawl/09_download_assets_from_crawled_output.py", []))
    if not args.skip_extraction:
        extraction_args = [] if args.with_ocr else ["--no-ocr"]
        stages.append(("Extract downloaded documents", "pipeline/crawl/10_extract_from_downloaded_pdfs.py", extraction_args))
    if not args.skip_index:
        stages.extend([
            ("Chunk cleaned content", "pipeline/chunking/01_chunk_crawled_output.py", []),
            ("Build LangChain documents", "pipeline/embedding/12_make_documents.py", []),
            ("Build and verify FAISS index", "pipeline/embedding/13_embed_and_build_faiss.py", []),
            ("Build and verify BM25 index", "pipeline/embedding/14_build_bm25_index.py", []),
        ])
    return stages


def write_timing_report(
    started_at: datetime, finished_at: datetime, results: list[StageResult],
    selected_count: int, outcome: str, embedding_device: str,
) -> Path:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    report_path = REPORTS_DIR / f"pipeline_timing_report_{started_at:%Y%m%d_%H%M%S}.txt"
    total_seconds = (finished_at - started_at).total_seconds()
    with report_path.open("w", encoding="utf-8") as report:
        report.write("=" * 88 + "\nFULL PIPELINE TIMING REPORT\n" + "=" * 88 + "\n")
        report.write(f"Started          : {started_at.isoformat(timespec='seconds')}\n")
        report.write(f"Finished         : {finished_at.isoformat(timespec='seconds')}\n")
        report.write(f"Outcome          : {outcome}\n")
        report.write(f"Python           : {sys.executable}\n")
        report.write(f"Embedding device : {embedding_device}\n")
        report.write(f"Stages selected  : {selected_count}\n")
        report.write(f"Stages completed : {len(results)}\n")
        report.write(f"Total elapsed    : {format_duration(total_seconds)} ({total_seconds:.1f}s)\n\n")
        report.write(f"{'#':>3}  {'Status':<11} {'Duration':>10}  Stage\n")
        report.write("-" * 88 + "\n")
        for item in results:
            report.write(
                f"{item.number:>3}  {item.status:<11} "
                f"{format_duration(item.elapsed_seconds):>10}  {item.name}\n"
            )
            report.write(f"     Script: {item.script}\n")
            if item.exit_code not in (None, 0):
                report.write(f"     Exit code: {item.exit_code}\n")
    return report_path


def main(args: argparse.Namespace) -> int:
    stages = build_stages(args)
    if not stages:
        print("No stages selected.", flush=True)
        return 0

    environment = os.environ.copy()
    environment["PYTHONUNBUFFERED"] = "1"
    environment["RAG_EMBEDDING_DEVICE"] = args.embedding_device
    started_at = datetime.now()
    results: list[StageResult] = []
    outcome, exit_code = "SUCCESS", 0

    print(f"Project          : {PROJECT_ROOT}", flush=True)
    print(f"Python           : {sys.executable}", flush=True)
    print(f"Embedding device : {args.embedding_device}", flush=True)
    print(f"Stages           : {len(stages)}", flush=True)
    try:
        for number, (name, script, extra) in enumerate(stages, start=1):
            try:
                results.append(run_stage(
                    number, len(stages), name, script, args.heartbeat_seconds,
                    environment, extra,
                ))
            except StageFailed as exc:
                results.append(exc.result)
                outcome = exc.result.status
                exit_code = exc.result.exit_code or 1
                print(f"[pipeline] {exc}", file=sys.stderr, flush=True)
                break
    finally:
        finished_at = datetime.now()
        report_path = write_timing_report(
            started_at, finished_at, results, len(stages), outcome,
            args.embedding_device,
        )
        print("\n" + "=" * 78, flush=True)
        print(f"PIPELINE {outcome}", flush=True)
        print(f"Total time: {format_duration((finished_at - started_at).total_seconds())}", flush=True)
        print(f"Timing report: {report_path}", flush=True)
        print("=" * 78, flush=True)
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main(parse_args()))
