"""Persistent PaddleOCR CUDA worker used by the main extraction environment."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
os.environ.setdefault(
    "PADDLE_PDX_CACHE_HOME",
    str(PROJECT_ROOT / "artifacts" / "models" / "paddlex"),
)
os.environ.setdefault("PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK", "True")

import pymupdf as fitz
import numpy as np
import paddle
from paddleocr import PaddleOCR

RESULT_PREFIX = "OCR_RESULT_JSON="


def result_text(result: object) -> tuple[str, list[float]]:
    data = getattr(result, "json", {})
    if callable(data):
        data = data()
    if isinstance(data, str):
        data = json.loads(data)
    payload = data.get("res", data) if isinstance(data, dict) else {}
    texts = payload.get("rec_texts", []) or []
    scores = payload.get("rec_scores", []) or []
    return "\n".join(str(value) for value in texts), [float(value) for value in scores]


def extract_pdf(ocr: PaddleOCR, pdf_path: Path) -> dict:
    pages = []
    scale = 220 / 72
    with fitz.open(pdf_path) as document:
        for page_number, page in enumerate(document, start=1):
            pixmap = page.get_pixmap(matrix=fitz.Matrix(scale, scale), alpha=False)
            image = np.frombuffer(pixmap.samples, dtype=np.uint8).reshape(
                pixmap.height, pixmap.width, pixmap.n
            )
            texts, scores = [], []
            for output in ocr.predict(image):
                text, output_scores = result_text(output)
                if text:
                    texts.append(text)
                scores.extend(output_scores)
            pages.append({
                "page": page_number,
                "text": "\n".join(texts),
                "scores": scores,
            })
    return {"ok": True, "pages": pages, "device": paddle.device.get_device()}


def main() -> None:
    if not paddle.device.is_compiled_with_cuda():
        raise RuntimeError("PaddlePaddle worker is not compiled with CUDA")
    paddle.set_device("gpu:0")
    ocr = PaddleOCR(
        lang="en",
        device="gpu:0",
        use_doc_orientation_classify=False,
        use_doc_unwarping=False,
        use_textline_orientation=False,
    )
    print("PaddleOCR CUDA worker ready on gpu:0", flush=True)

    for line in sys.stdin:
        try:
            request = json.loads(line)
            response = extract_pdf(ocr, Path(request["pdf_path"]))
        except Exception as exc:
            response = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
        print(RESULT_PREFIX + json.dumps(response, ensure_ascii=True), flush=True)


if __name__ == "__main__":
    main()
