"""Pluggable OCR backends."""

from __future__ import annotations

import logging
from typing import Protocol

import numpy as np

logger = logging.getLogger(__name__)


class OCRBackend(Protocol):
    name: str

    def read(self, image: np.ndarray) -> list[tuple[str, float]]:
        """Return recognised text and confidence pairs."""


class RapidOCRBackend:
    name = "rapidocr"

    def __init__(self) -> None:
        from rapidocr_onnxruntime import RapidOCR

        self._engine = RapidOCR()

    def read(self, image: np.ndarray) -> list[tuple[str, float]]:
        result, _elapsed = self._engine(image)
        if not result:
            return []
        return [(str(text), float(score)) for _box, text, score in result]


class EasyOCRBackend:
    name = "easyocr"

    def __init__(self, gpu: bool = False) -> None:
        import easyocr

        self._engine = easyocr.Reader(["en"], gpu=gpu, verbose=False)

    def read(self, image: np.ndarray) -> list[tuple[str, float]]:
        return [
            (str(text), float(confidence))
            for _box, text, confidence in self._engine.readtext(image)
        ]


class NullBackend:
    name = "none"

    def read(self, image: np.ndarray) -> list[tuple[str, float]]:
        return []


def _available(name: str) -> bool:
    if name == "rapidocr":
        try:
            import rapidocr_onnxruntime  # noqa: F401
        except ImportError:
            return False
        return True
    if name == "easyocr":
        try:
            import easyocr  # noqa: F401
        except ImportError:
            return False
        return True
    return name == "none"


def _has_cuda() -> bool:
    try:
        import torch
    except ImportError:
        return False
    return bool(torch.cuda.is_available())


def resolve_backend_name(name: str = "auto", gpu: bool = False) -> str:
    """Resolve a backend name, taking GPU availability into account."""
    if name == "none":
        return "none"
    if name == "rapidocr":
        if gpu:
            logger.warning("RapidOCR is CPU-only; ignoring --ocr-gpu")
        return "rapidocr"
    if name == "easyocr":
        if not _available("easyocr"):
            raise ValueError(
                "EasyOCR is not installed; install the easyocr extra"
            )
        if gpu and not _has_cuda():
            raise ValueError("EasyOCR GPU requested but CUDA is not available")
        return "easyocr"
    if name != "auto":
        raise ValueError(f"unknown OCR backend: {name}")

    if gpu:
        if _available("easyocr"):
            if not _has_cuda():
                raise ValueError(
                    "EasyOCR GPU requested but CUDA is not available"
                )
            return "easyocr"
        if _available("rapidocr"):
            logger.warning("EasyOCR unavailable; falling back to RapidOCR on CPU")
            return "rapidocr"
        return "none"

    if _available("rapidocr"):
        return "rapidocr"
    if _available("easyocr"):
        return "easyocr"
    return "none"


def get_backend(name: str = "auto", gpu: bool = False) -> OCRBackend:
    """Return an OCR backend by name."""
    resolved = resolve_backend_name(name, gpu=gpu)
    if resolved == "none":
        return NullBackend()
    if resolved == "rapidocr":
        return RapidOCRBackend()
    if resolved == "easyocr":
        return EasyOCRBackend(gpu=gpu)
    raise ValueError(f"unknown OCR backend: {resolved}")
