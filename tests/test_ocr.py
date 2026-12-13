import sys
import types

import pytest

from ouargla import ocr


def test_easyocr_backend_passes_gpu(monkeypatch):
    calls = {}

    class FakeReader:
        def __init__(self, langs, gpu, verbose):
            calls["langs"] = langs
            calls["gpu"] = gpu
            calls["verbose"] = verbose

    module = types.SimpleNamespace(Reader=FakeReader)
    monkeypatch.setitem(sys.modules, "easyocr", module)

    backend = ocr.EasyOCRBackend(gpu=True)
    assert backend.name == "easyocr"
    assert calls["gpu"] is True
    assert calls["langs"] == ["en"]


def test_resolve_auto_prefers_rapidocr(monkeypatch):
    monkeypatch.setattr(ocr, "_available", lambda name: name == "rapidocr")
    assert ocr.resolve_backend_name("auto", gpu=False) == "rapidocr"


def test_resolve_auto_gpu_prefers_easyocr(monkeypatch):
    monkeypatch.setattr(
        ocr, "_available", lambda name: name in {"easyocr", "rapidocr"}
    )
    monkeypatch.setattr(ocr, "_has_cuda", lambda: True)
    assert ocr.resolve_backend_name("auto", gpu=True) == "easyocr"


def test_easyocr_gpu_requires_cuda(monkeypatch):
    monkeypatch.setattr(ocr, "_available", lambda name: True)
    monkeypatch.setattr(ocr, "_has_cuda", lambda: False)
    with pytest.raises(ValueError, match="CUDA"):
        ocr.resolve_backend_name("easyocr", gpu=True)


def test_unknown_backend_rejected():
    with pytest.raises(ValueError):
        ocr.resolve_backend_name("bogus", gpu=False)
