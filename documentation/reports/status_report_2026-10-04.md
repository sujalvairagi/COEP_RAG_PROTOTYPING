# RAG_Prototype_2 — GPU OCR Integration Status Report

**Date:** 4 October 2026  
**Project:** Hybrid RAG Query System for COEP website data

## Summary

The production PDF extraction fallback now uses PaddleOCR on the NVIDIA RTX
4060 GPU. Direct extraction for digital PDFs remains unchanged. DOCX, DOC,
CSV, XLSX, ZIP, and digitally readable PDF handling also remain unchanged.

## Architecture

The pipeline continues to run from the main parent environment:

```text
E:\RAG_PROTOTYPING\.venv
```

PaddleOCR runs through a persistent CUDA worker in:

```text
E:\RAG_PROTOTYPING\.ocr-gpu-venv
```

The separate process is required on Windows because PaddlePaddle GPU and the
CUDA PyTorch build used by BGE embeddings load incompatible cuDNN DLLs when
imported into the same Python process. Installing both directly in the main
environment reproduced a DLL procedure error. The conflicting Paddle packages
were removed from the main environment, and CUDA PyTorch embedding was verified
again afterward.

The worker is started automatically by the main extraction script and reused
for every OCR-required PDF. Model initialization therefore happens once per
run. Communication occurs through a JSON-line protocol over standard input and
output.

## Production Behavior

1. `pdfplumber` first attempts digital PDF extraction.
2. High-confidence digital text skips OCR.
3. Low-text or image-only PDFs are sent to the persistent PaddleOCR worker.
4. The worker renders pages at 220 DPI and runs PaddleOCR on `gpu:0`.
5. Recognized text, page count, confidence, engine, and device metadata return
   to the main extraction process.
6. The existing extracted-asset append format is preserved.

Paddle models are cached under:

```text
artifacts\models\paddlex\official_models
```

## Files Changed

| File | Change |
|---|---|
| `pipeline/crawl/10_extract_from_downloaded_pdfs.py` | Routes OCR-required PDFs through the persistent GPU worker |
| `pipeline/crawl/gpu_ocr_worker.py` | New isolated PaddleOCR CUDA worker |
| `pipeline/crawl/requirements_ocr_gpu.txt` | Pins the companion environment dependencies |
| `OCR TESTING/report.md` | Records benchmark findings and the post-test production decision |

## Validation

- Main environment CUDA PyTorch: `2.7.0+cu128`
- BGE embedding test: `(1, 768)` on `cuda:0`
- PaddleOCR worker device: `gpu:0`
- Test scanned PDF: one page, 987 extracted characters, confidence `0.7363`
- Worker returned no extraction warnings
- Persistent-worker reuse was tested across consecutive PDFs
- Digital PDF fast path returned `pdfplumber-digital` without starting OCR
- Python compilation passed for the extractor and worker

## Command

Run the extraction stage normally from the activated main environment:

```powershell
python -u pipeline\crawl\10_extract_from_downloaded_pdfs.py
```

No separate worker command is required.
