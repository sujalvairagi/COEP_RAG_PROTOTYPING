"""
3-crawl_docs_FAST.py
--------------------
Batch-crawls a list of documentation URLs in parallel using Crawl4AI's arun_many and a memory-adaptive dispatcher.
Tracks memory usage, prints a summary of successes/failures, and is suitable for large-scale doc scraping jobs.
Usage: Call main() or run as a script. Adjust max_concurrent for parallelism.
"""
import os
import sys
import re
import hashlib
import psutil
import asyncio
import requests
from tqdm import tqdm
from typing import List, Set
from pathlib import Path
from urllib.parse import urlparse
from xml.etree import ElementTree
from crawl4ai import AsyncWebCrawler, BrowserConfig, CrawlerRunConfig, CacheMode, MemoryAdaptiveDispatcher

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parents[1]
OUTPUT_DIR = PROJECT_ROOT / "data" / "crawl" / "raw" / "crawled_output"
COMBINED_OUTPUT_FILE = OUTPUT_DIR / "combined_raw_crawl.txt"
PAGE_TIMEOUT_MS = 45_000
BATCH_TIMEOUT_SECONDS = 180
BATCH_SIZE = 30


def safe_filename_from_url(url: str, used_filenames: Set[str]) -> str:
    """Generate a stable, filesystem-safe filename from a URL."""
    parsed = urlparse(url)
    path = parsed.path.strip("/")
    base_name = path.replace("/", "_") if path else "home"

    if parsed.query:
        query_suffix = re.sub(r"[^A-Za-z0-9]+", "_", parsed.query).strip("_")
        if query_suffix:
            base_name = f"{base_name}_{query_suffix}"

    base_name = re.sub(r"[^A-Za-z0-9._-]+", "_", base_name).strip("._-")
    if not base_name:
        base_name = "page"

    candidate = f"{base_name}.txt"
    if candidate in used_filenames:
        url_hash = hashlib.md5(url.encode("utf-8")).hexdigest()[:8]
        candidate = f"{base_name}_{url_hash}.txt"

    used_filenames.add(candidate)
    return candidate

async def crawl_parallel(urls: List[str], max_concurrent: int = 10):
    print("\n=== Parallel Crawling with arun_many + Dispatcher ===")
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    used_filenames: Set[str] = set()

    # Track the peak memory usage for observability
    peak_memory = 0
    process = psutil.Process(os.getpid())
    def log_memory(prefix: str = ""):
        nonlocal peak_memory
        current_mem = process.memory_info().rss  # in bytes
        if current_mem > peak_memory:
            peak_memory = current_mem
        print(f"{prefix} Current Memory: {current_mem // (1024 * 1024)} MB, Peak: {peak_memory // (1024 * 1024)} MB")

    # Configure the browser for headless operation and resource limits
    browser_config = BrowserConfig(
        headless=True,
        verbose=False,
        extra_args=["--disable-gpu", "--disable-dev-shm-usage", "--no-sandbox"],
    )
    # Stream completed pages immediately. The explicit page and batch timeouts
    # prevent one broken site response from holding the complete crawl forever.
    crawl_config = CrawlerRunConfig(
        cache_mode=CacheMode.BYPASS,
        stream=True,
        page_timeout=PAGE_TIMEOUT_MS,
        wait_until="domcontentloaded",
    )
    dispatcher = MemoryAdaptiveDispatcher(
        memory_threshold_percent=70.0,  # Don't exceed 70% memory usage
        check_interval=1.0,             # Check memory every second
        max_session_permit=max_concurrent  # Max parallel browser sessions
    )

    async with AsyncWebCrawler(config=browser_config) as crawler:
        log_memory("Before crawl: ")
        
        total_urls = len(urls)
        success_count = 0
        fail_count = 0
        completed_count = 0
        print(
            f"\nStarting crawl for {total_urls} URLs "
            f"(batch={BATCH_SIZE}, page timeout={PAGE_TIMEOUT_MS // 1000}s, "
            f"batch timeout={BATCH_TIMEOUT_SECONDS}s)..."
        )

        # Save each result as soon as it arrives. A stopped run therefore keeps
        # all pages that completed before the interruption.
        with open(COMBINED_OUTPUT_FILE, "w", encoding="utf-8") as combined_file:
            with tqdm(
                total=total_urls,
                desc="Sites crawled",
                unit="site",
                position=0,
                leave=True,
                dynamic_ncols=True,
                bar_format=(
                    "{desc}: {n_fmt}/{total_fmt} |{bar}| {percentage:5.1f}% "
                    "[{elapsed}<{remaining}, {rate_fmt}] {postfix}"
                ),
            ) as progress:
                progress.set_postfix(success=0, failed=0, refresh=True)
                for i in range(0, total_urls, BATCH_SIZE):
                    batch_urls = urls[i:i + BATCH_SIZE]
                    batch_completed = 0
                    try:
                        async with asyncio.timeout(BATCH_TIMEOUT_SECONDS):
                            result_stream = await crawler.arun_many(
                                urls=batch_urls,
                                config=crawl_config,
                                dispatcher=dispatcher,
                            )
                            async for result in result_stream:
                                batch_completed += 1
                                completed_count += 1
                                if result.success:
                                    success_count += 1
                                    content = result.markdown or result.html or ""
                                    page_filename = safe_filename_from_url(
                                        result.url, used_filenames
                                    )
                                    page_file_path = OUTPUT_DIR / page_filename
                                    with page_file_path.open("w", encoding="utf-8") as page_file:
                                        page_file.write(f"URL: {result.url}\n\n{content}\n")

                                    combined_file.write(f"{'=' * 80}\n")
                                    combined_file.write(f"URL: {result.url}\n")
                                    combined_file.write(f"{'=' * 80}\n\n{content}\n\n")
                                    combined_file.flush()
                                else:
                                    fail_count += 1
                                    progress.write(
                                        f"ERROR: {result.url}: {result.error_message}"
                                    )

                                progress.update(1)
                                progress.set_postfix(
                                    success=success_count,
                                    failed=fail_count,
                                    refresh=True,
                                )
                    except TimeoutError:
                        timed_out = len(batch_urls) - batch_completed
                        fail_count += timed_out
                        completed_count += timed_out
                        progress.update(timed_out)
                        progress.set_postfix(
                            success=success_count, failed=fail_count, refresh=True
                        )
                        progress.write(
                            f"WARNING: Batch {i // BATCH_SIZE + 1} exceeded "
                            f"{BATCH_TIMEOUT_SECONDS}s; skipped {timed_out} unfinished "
                            "URL(s) and continued."
                        )

        print(f"\n{'='*40}")
        print(f"CRAWL RUN COMPLETE")
        print(f"{'='*40}")
        print(f"Per-page output folder: {OUTPUT_DIR}")
        print(f"Combined output file: {COMBINED_OUTPUT_FILE}")

        print(f"\nSummary:")
        print(f"  - Total URLs processed: {total_urls}")
        print(f"  - Successfully crawled: {success_count}")
        print(f"  - Failed: {fail_count}")
        log_memory("After crawl: ")
        print(f"Peak memory usage (MB): {peak_memory // (1024 * 1024)}")
        print(f"{'='*40}\n")

def get_sitemap_urls():
    """
    Fetches all URLs from the COEP Tech website sitemap.
    Uses the sitemap (https://www.coeptech.ac.in/wp-sitemap.xml) to get these URLs.
    
    Returns:
        List[str]: List of URLs
    """            
    sitemap_url = "https://www.coeptech.ac.in/wp-sitemap.xml"
    try:
        response = requests.get(sitemap_url, timeout=30)
        response.raise_for_status()
        
        namespace = {'ns': 'http://www.sitemaps.org/schemas/sitemap/0.9'}
        root = ElementTree.fromstring(response.content)

        # WordPress wp-sitemap.xml is a sitemap index — it lists child sitemaps, not pages.
        # Check for <sitemap> entries first; if found, fetch each child sitemap for actual page URLs.
        child_sitemaps = [loc.text for loc in root.findall('.//ns:sitemap/ns:loc', namespace)]
        
        if child_sitemaps:
            print(f"Found sitemap index with {len(child_sitemaps)} child sitemaps")
            urls = []
            for child_url in child_sitemaps:
                print(f"  Fetching child sitemap: {child_url}")
                child_resp = requests.get(child_url, timeout=30)
                child_resp.raise_for_status()
                child_root = ElementTree.fromstring(child_resp.content)
                urls.extend(loc.text for loc in child_root.findall('.//ns:loc', namespace))
            return urls
        
        # Flat sitemap — extract URLs directly
        urls = [loc.text for loc in root.findall('.//ns:loc', namespace)]
        return urls
    except Exception as e:
        print(f"Error fetching sitemap: {e}")
        return []        

async def main():
    urls = get_sitemap_urls()
    if urls:
        print(f"Found {len(urls)} URLs to crawl")
        await crawl_parallel(urls, max_concurrent=10)
    else:
        print("No URLs found to crawl")    

if __name__ == "__main__":
    asyncio.run(main())
