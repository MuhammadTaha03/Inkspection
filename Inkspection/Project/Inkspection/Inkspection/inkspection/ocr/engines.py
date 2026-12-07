"""OCR engine adapters. Each returns word-level results in the coordinates of the
image it was given: list of (text, confidence 0..1, (x0, y0, x1, y1)).

PaddleOCR and EasyOCR return phrases; those are split into words by distributing the
phrase box across characters, which is accurate for the monospaced fonts on receipts
and close enough elsewhere.
"""
from __future__ import annotations

import importlib.util
import os
import shutil
from typing import Protocol

import numpy as np

Word = tuple[str, float, tuple[float, float, float, float]]


class OcrEngine(Protocol):
    name: str

    def read(self, rgb: np.ndarray) -> list[Word]: ...


def _split_phrase(text: str, conf: float, box) -> list[Word]:
    x0, y0, x1, y1 = box
    if not text.strip():
        return []
    per_char = (x1 - x0) / max(1, len(text))
    words, i = [], 0
    for part in text.split(" "):
        if part:
            words.append((part, conf, (x0 + i * per_char, y0, x0 + (i + len(part)) * per_char, y1)))
        i += len(part) + 1
    return words


WINDOWS_TESSERACT = [r"C:\Program Files\Tesseract-OCR\tesseract.exe", r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe"]


def tesseract_binary() -> str | None:
    """Tesseract from config, PATH, or the standard Windows install folders."""
    from ..config import CONFIG
    configured = (CONFIG.ocr.get("tesseract_cmd") or "").strip()
    if configured and os.path.exists(configured):
        return configured
    found = shutil.which("tesseract")
    if found:
        return found
    return next((p for p in WINDOWS_TESSERACT if os.path.exists(p)), None)


class TesseractEngine:
    name = "tesseract"

    def __init__(self, language: str = "en"):
        import pytesseract
        pytesseract.pytesseract.tesseract_cmd = tesseract_binary() or "tesseract"
        self._pt = pytesseract
        self.lang = {"en": "eng"}.get(language, language)

    def read(self, rgb: np.ndarray) -> list[Word]:
        d = self._pt.image_to_data(rgb, lang=self.lang, config="--psm 4", output_type=self._pt.Output.DICT)
        out: list[Word] = []
        for i, text in enumerate(d["text"]):
            text = (text or "").strip()
            conf = float(d["conf"][i])
            if not text or conf < 0:
                continue
            x, y, w, h = d["left"][i], d["top"][i], d["width"][i], d["height"][i]
            out.append((text, conf / 100.0, (x, y, x + w, y + h)))
        return out


class PaddleEngine:
    """Supports PaddleOCR 2.x (`ocr.ocr`) and 3.x (`ocr.predict`)."""
    name = "paddle"

    def __init__(self, language: str = "en"):
        from paddleocr import PaddleOCR
        import paddleocr
        self.major = int(str(getattr(paddleocr, "__version__", "2")).split(".")[0] or 2)
        if self.major >= 3:
            self.ocr = PaddleOCR(lang=language, use_doc_orientation_classify=False,
                                 use_doc_unwarping=False, use_textline_orientation=False)
        else:
            self.ocr = PaddleOCR(lang=language, use_angle_cls=False, show_log=False)

    def read(self, rgb: np.ndarray) -> list[Word]:
        bgr = rgb[:, :, ::-1].copy()
        out: list[Word] = []
        if self.major >= 3:
            for res in self.ocr.predict(bgr):
                r = res.json.get("res", res.json) if hasattr(res, "json") else res
                for text, score, poly in zip(r["rec_texts"], r["rec_scores"], r["rec_polys"]):
                    p = np.asarray(poly)
                    out += _split_phrase(text, float(score), (p[:, 0].min(), p[:, 1].min(), p[:, 0].max(), p[:, 1].max()))
        else:
            result = self.ocr.ocr(bgr, cls=False) or []
            for page in result:
                for poly, (text, score) in page or []:
                    p = np.asarray(poly)
                    out += _split_phrase(text, float(score), (p[:, 0].min(), p[:, 1].min(), p[:, 0].max(), p[:, 1].max()))
        return out


class EasyOcrEngine:
    name = "easyocr"

    def __init__(self, language: str = "en"):
        import easyocr
        self.reader = easyocr.Reader([language], gpu=False, verbose=False)

    def read(self, rgb: np.ndarray) -> list[Word]:
        out: list[Word] = []
        for poly, text, conf in self.reader.readtext(rgb):
            p = np.asarray(poly)
            out += _split_phrase(text, float(conf), (p[:, 0].min(), p[:, 1].min(), p[:, 0].max(), p[:, 1].max()))
        return out


ENGINES = {"paddle": PaddleEngine, "easyocr": EasyOcrEngine, "tesseract": TesseractEngine}


def available_engines() -> dict[str, str]:
    """Which engines can be used on this machine, with a reason when one can't."""
    status = {}
    status["paddle"] = "ok" if importlib.util.find_spec("paddleocr") else "not installed (pip install paddlepaddle paddleocr)"
    status["easyocr"] = "ok" if importlib.util.find_spec("easyocr") else "not installed (pip install easyocr)"
    if not importlib.util.find_spec("pytesseract"):
        status["tesseract"] = "not installed (pip install pytesseract)"
    elif not tesseract_binary():
        status["tesseract"] = "pytesseract installed but the Tesseract program is missing (see README)"
    else:
        status["tesseract"] = "ok"
    return status


_cache: dict[str, OcrEngine] = {}


def get_engine(name: str = "auto", language: str = "en") -> OcrEngine:
    if name in _cache:
        return _cache[name]
    status = available_engines()
    order = ["paddle", "easyocr", "tesseract"] if name == "auto" else [name]
    errors = []
    for n in order:
        if status.get(n) != "ok":
            errors.append(f"{n}: {status.get(n, 'unknown engine')}")
            continue
        try:
            eng = ENGINES[n](language)
            _cache[name] = eng
            return eng
        except Exception as exc:  # engine installed but failed to start
            errors.append(f"{n}: failed to start ({exc})")
    raise RuntimeError("No OCR engine available. " + "; ".join(errors))
