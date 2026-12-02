# RAG_Prototype_2 — Pipeline Performance and Reliability Status Report

**Date:** 3 October 2026  
**Project:** Hybrid RAG Query System for College of Engineering, Pune (COEP) website data  
**Author:** Sujal Vairagi

---

## 1. Summary

The complete crawl-to-index pipeline was updated to use the NVIDIA GPU for the
dense embedding stage, display live elapsed time, and create a final report of
the duration of every executed stage. The crawler was also corrected after a
run remained blocked in its first stage for more than six hours.

GPU execution applies to the transformer-based dense embedding calculation.
Crawling, downloading, PDF parsing, cleanup, chunking, document serialization,
and BM25 indexing remain CPU or network operations because they do not perform
CUDA-compatible tensor computation.

## 2. GPU Embedding Configuration

The FAISS embedding builder now reads its device from the
`RAG_EMBEDDING_DEVICE` environment variable. The default value is `cuda`.

The complete pipeline runner exposes the following option:

```text
--embedding-device {cuda,cpu}
```

The normal complete run selects CUDA automatically. CPU can still be selected
explicitly for troubleshooting:

```powershell
E:\RAG_PROTOTYPING\.venv\Scripts\python.exe `
    pipeline\run_full_pipeline.py --embedding-device cpu
```

The correct shared environment is:

```text
E:\RAG_PROTOTYPING\.venv
```

CUDA validation completed successfully with:

- PyTorch: `2.7.0+cu128`
- CUDA available: `True`
- GPU: NVIDIA GeForce RTX 4060 Laptop GPU

## 3. Full-Pipeline Timing Report

`pipeline/run_full_pipeline.py` now measures each stage independently and
prints elapsed time in `HH:MM:SS` format while the pipeline is running.

At the end of a run it writes a timestamped report to:

```text
data/crawl/reports/pipeline_timing_report_YYYYMMDD_HHMMSS.txt
```

The report contains:

- start and finish timestamps;
- overall outcome;
- Python executable used;
- selected embedding device;
- number of selected and completed stages;
- total pipeline duration;
- status and duration of every completed or failed stage;
- failed stage exit code, when available.

A report is also written when a stage fails or the run is interrupted. The
terminal heartbeat now shows formatted elapsed time for a quiet stage.

The missing `stage01_trim_crawled_output_files.py` step was restored to the
Python full-pipeline sequence.

## 4. PowerShell Pipeline Launcher

`run_all_pipeline.ps1` was simplified to call the canonical Python pipeline
runner instead of maintaining a second independent list of scripts. It always
uses the shared parent virtual environment and streams unbuffered output.

The full launcher includes OCR and the optional similarity and inventory
reports:

```powershell
.\run_all_pipeline.ps1
```

Additional options are forwarded to the Python runner. For example:

```powershell
.\run_all_pipeline.ps1 --skip-crawl
```

## 5. Crawl-Stall Investigation

The crawl started at approximately `04:46:37` on 3 October 2026 and remained in
the sitemap crawl stage for more than six hours. The terminal repeatedly showed
only messages such as:

```text
[pipeline] Crawl sitemap is still running (06:06:46 elapsed)...
```

Process inspection showed that Python, Playwright, Chromium, and Crawl4AI were
still alive. However, none of the crawl output files had been modified after
the current run began. The newest existing output files were from
`04:43:49`, before the blocked run started.

The cause was the crawler's batch behavior:

1. It submitted 30 URLs through `arun_many()`.
2. It used non-streaming mode.
3. It waited for the complete batch before saving results or printing URL-level
   progress.
4. A browser/dispatcher request that never completed prevented the batch call
   from returning.
5. The outer pipeline heartbeat confirmed only that the process existed; it
   did not indicate successful crawl progress.

## 6. Crawler Reliability Changes

`pipeline/crawl/stage00_crawl_sitemap_in_parallel.py` now has the following
safeguards:

| Setting | Value | Purpose |
|---|---:|---|
| Page timeout | 45 seconds | Limits an individual browser navigation |
| Batch timeout | 180 seconds | Prevents a broken batch from blocking the pipeline indefinitely |
| Batch size | 30 URLs | Preserves controlled parallel crawling |
| Sitemap request timeout | 30 seconds | Prevents sitemap HTTP requests from hanging |
| Crawl result mode | Streaming | Saves and reports each page as soon as it completes |

Each successful page is now written immediately to its individual output file
and flushed to `combined_raw_crawl.txt`. If the run is interrupted, pages that
already completed are retained. If a batch exceeds three minutes, unfinished
URLs are counted as failed and the crawler proceeds to the next batch.

Terminal progress now includes the completed count, percentage, and URL:

```text
-> Progress: [125/2100] (6.0%) - https://www.coeptech.ac.in/...
```

## 7. Files Changed

| File | Change |
|---|---|
| `pipeline/embedding/13_embed_and_build_faiss.py` | Selects CUDA or CPU through `RAG_EMBEDDING_DEVICE`; CUDA remains the default |
| `pipeline/run_full_pipeline.py` | Adds device selection, stage timers, formatted heartbeats, failure handling, and final timing reports |
| `pipeline/crawl/stage00_crawl_sitemap_in_parallel.py` | Adds streaming saves, page/batch/sitemap timeouts, and per-URL progress |
| `run_all_pipeline.ps1` | Uses the correct shared virtual environment and canonical Python runner |
| `README.md` | Documents GPU scope, the launcher, and timing-report location |

## 8. Validation

- Python compilation passed for the full pipeline runner.
- Python compilation passed for the GPU FAISS builder.
- Python compilation passed for the updated crawler.
- Timing-report generation was tested with a sample stage and produced the
  expected duration, device, status, and stage information.
- CUDA availability and the RTX 4060 device were verified from the shared
  virtual environment.

The six-hour crawl process was started before the crawler fix and therefore has
the old code loaded in memory. It must be stopped and restarted before the new
timeouts and streaming behavior can take effect.

## 9. Current Run Command

After stopping the old process with `Ctrl+C`, start the corrected complete run:

```powershell
cd E:\RAG_PROTOTYPING\RAG_Prototype_2
.\run_all_pipeline.ps1
```

The next run should show URL-level crawl progress and will create its final
timing report under `data/crawl/reports/`.
