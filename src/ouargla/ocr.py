"""Pluggable OCR backends."""

from __future__ import annotations

from typing import Protocol

import numpy as np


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

    def __init__(self) -> None:
        import easyocr

        self._engine = easyocr.Reader(["en"], gpu=False, verbose=False)

    def read(self, image: np.ndarray) -> list[tuple[str, float]]:
        return [
            (str(text), float(confidence))
            for _box, text, confidence in self._engine.readtext(image)
        ]


class NullBackend:
    name = "none"

    def read(self, image: np.ndarray) -> list[tuple[str, float]]:
        return []


def get_backend(name: str = "auto") -> OCRBackend:
    """Return an OCR backend by name."""
    if name == "none":
        return NullBackend()
    if name == "rapidocr":
        return RapidOCRBackend()
    if name == "easyocr":
        return EasyOCRBackend()
    if name == "auto":
        try:
            return RapidOCRBackend()
        except ImportError:
            try:
                return EasyOCRBackend()
            except ImportError:
                return NullBackend()
    raise ValueError(f"unknown OCR backend: {name}")
