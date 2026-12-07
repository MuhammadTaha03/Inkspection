"""Image loading and the OCR-only normalization step.

The original pixels are never modified: forensic detectors need the exact
compression and noise traces. Normalization (deskew + upscale) produces a
separate copy for OCR, and the affine transform lets us map every OCR box
back onto the original image.
"""
from __future__ import annotations

import io
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from .models import Box

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".webp"}


@dataclass
class LoadedDocument:
    pages: list[np.ndarray]                 # RGB uint8, original pixels
    raw_bytes: bytes
    source_format: str                      # png | jpeg | pdf | ...
    metadata: dict = field(default_factory=dict)


def load_document(data: bytes, filename: str) -> LoadedDocument:
    ext = Path(filename).suffix.lower()
    if ext == ".pdf" or data[:4] == b"%PDF":
        return _load_pdf(data)
    img = Image.open(io.BytesIO(data))
    fmt = (img.format or ext.strip(".")).lower()
    meta = {"format": fmt, "mode": img.mode}
    if "exif" in img.info:
        meta["has_exif"] = True
    if fmt == "jpeg" and hasattr(img, "quantization"):
        try:
            meta["jpeg_quant_tables"] = len(img.quantization)
        except Exception:
            pass
    rgb = np.array(img.convert("RGB"))
    return LoadedDocument(pages=[rgb], raw_bytes=data, source_format=fmt, metadata=meta)


def _load_pdf(data: bytes) -> LoadedDocument:
    try:
        import fitz  # PyMuPDF
    except ImportError as exc:
        raise RuntimeError("PDF support needs PyMuPDF: pip install pymupdf") from exc
    doc = fitz.open(stream=data, filetype="pdf")
    pages = []
    for page in doc:
        pix = page.get_pixmap(dpi=200)
        arr = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n)
        pages.append(arr[:, :, :3].copy())
    meta = {k: v for k, v in (doc.metadata or {}).items() if v}
    meta["format"] = "pdf"
    try:
        # More than one xref section means the file was saved incrementally (edited after creation).
        meta["incremental_updates"] = max(0, data.count(b"%%EOF") - 1)
    except Exception:
        pass
    return LoadedDocument(pages=pages, raw_bytes=data, source_format="pdf", metadata=meta)


def to_gray(rgb: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)


def estimate_skew(gray: np.ndarray, max_deg: float) -> float:
    """Angle (degrees) of the dominant text direction, from the min-area rectangle of ink."""
    _, bw = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    # join characters into line blobs so the rectangle follows text lines, not glyphs
    bw = cv2.morphologyEx(bw, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (25, 3)))
    contours, _ = cv2.findContours(bw, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    angles, weights = [], []
    for c in contours:
        if cv2.contourArea(c) < 300:
            continue
        (_, _), (w, h), a = cv2.minAreaRect(c)
        if w < h:
            a = a - 90 if a > 0 else a + 90
            w, h = h, w
        if w < 3 * h:          # only elongated blobs are text lines
            continue
        if abs(a) <= max_deg:
            angles.append(a)
            weights.append(w)
    if not angles:
        return 0.0
    order = np.argsort(angles)
    a, wts = np.array(angles)[order], np.array(weights)[order]
    cum = np.cumsum(wts)
    return float(a[np.searchsorted(cum, cum[-1] / 2)])   # weighted median


@dataclass
class Normalized:
    image: np.ndarray       # RGB, for OCR only
    forward: np.ndarray     # 2x3 affine, original -> normalized
    inverse: np.ndarray     # 2x3 affine, normalized -> original
    angle: float
    scale: float


def normalize_for_ocr(rgb: np.ndarray, max_deg: float = 10, min_short_side: int = 1000) -> Normalized:
    h, w = rgb.shape[:2]
    angle = estimate_skew(to_gray(rgb), max_deg)
    if abs(angle) < 0.3:
        angle = 0.0
    scale = max(1.0, min_short_side / min(h, w))
    scale = min(scale, 3.0)
    center = (w / 2, h / 2)
    M = cv2.getRotationMatrix2D(center, angle, scale)
    # expand canvas so nothing is cropped
    cos, sin = abs(M[0, 0]), abs(M[0, 1])
    nw, nh = int(h * sin + w * cos), int(h * cos + w * sin)
    M[0, 2] += nw / 2 - center[0]
    M[1, 2] += nh / 2 - center[1]
    out = cv2.warpAffine(rgb, M, (nw, nh), flags=cv2.INTER_CUBIC, borderValue=(255, 255, 255))
    return Normalized(image=out, forward=M, inverse=cv2.invertAffineTransform(M), angle=angle, scale=scale)


def map_box(box: tuple[float, float, float, float], M: np.ndarray, width: int, height: int) -> Box:
    x0, y0, x1, y1 = box
    pts = np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], dtype=np.float64)
    mapped = pts @ M[:, :2].T + M[:, 2]
    bx0, by0 = mapped.min(axis=0)
    bx1, by1 = mapped.max(axis=0)
    return (int(max(0, np.floor(bx0))), int(max(0, np.floor(by0))),
            int(min(width, np.ceil(bx1))), int(min(height, np.ceil(by1))))


def save_heatmap(heat: np.ndarray, path: Path) -> None:
    """Saves a 0..1 float map as an 8-bit grayscale PNG (the web app colours it)."""
    cv2.imwrite(str(path), np.clip(heat * 255, 0, 255).astype(np.uint8))
