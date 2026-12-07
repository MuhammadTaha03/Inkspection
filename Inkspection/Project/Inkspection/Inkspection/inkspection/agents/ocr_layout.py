"""Phase 2b: OCR on the normalised copy, line layout, and per-word typography.

Typography is the bridge between pixels and text: a retyped amount is usually a
little thinner, darker, sharper or higher than the words printed with it.
"""
from __future__ import annotations

import re

import cv2
import numpy as np

from ..imaging import map_box, save_heatmap
from ..models import Evidence, Token
from ..ocr.engines import get_engine
from .base import Agent, Workspace

DESCENDERS = set("gjpqy,;()[]{}|")
METRIC_WORDS = {
    "height": ("taller", "shorter", "px"),
    "stroke": ("thicker strokes", "thinner strokes", "px"),
    "darkness": ("darker ink", "lighter ink", ""),
    "sharpness": ("sharper edges", "softer edges", ""),
    "baseline": ("sits lower", "sits higher", "px"),
    "pitch": ("wider character spacing", "narrower character spacing", "px"),
}
MAD_FLOOR = {"height": 0.8, "stroke": 0.25, "darkness": 5.0, "sharpness": 0.05, "baseline": 1.0, "pitch": 0.5}


def group_lines(boxes: list[tuple[float, float, float, float]]) -> list[int]:
    """Assigns a line index to each box (boxes in deskewed coordinates)."""
    if not boxes:
        return []
    h = np.median([b[3] - b[1] for b in boxes])
    order = sorted(range(len(boxes)), key=lambda i: (boxes[i][1] + boxes[i][3]) / 2)
    line_of = [0] * len(boxes)
    line, line_cy, current = -1, None, []
    for i in order:
        cy = (boxes[i][1] + boxes[i][3]) / 2
        if line_cy is None or abs(cy - line_cy) > 0.55 * h:
            line += 1
            current = [cy]
        else:
            current.append(cy)
        line_cy = float(np.median(current))
        line_of[i] = line
    return line_of


def measure(gray: np.ndarray, box) -> dict[str, float] | None:
    x0, y0, x1, y1 = [int(round(v)) for v in box]
    pad = 2
    crop = gray[max(0, y0 - pad):y1 + pad, max(0, x0 - pad):x1 + pad]
    if crop.size < 30 or crop.shape[0] < 6 or crop.shape[1] < 4:
        return None
    t, ink = cv2.threshold(crop, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    ink_b = ink > 0
    if ink_b.sum() < 8 or (~ink_b).sum() < 8:
        return None
    rows = np.where(ink_b.any(axis=1))[0]
    cols = np.where(ink_b.any(axis=0))[0]
    dist = cv2.distanceTransform(ink, cv2.DIST_L2, 3)
    gx = cv2.Sobel(crop.astype(np.float32), cv2.CV_32F, 1, 0)
    gy = cv2.Sobel(crop.astype(np.float32), cv2.CV_32F, 0, 1)
    grad = np.sqrt(gx * gx + gy * gy)
    edge = cv2.dilate(ink, np.ones((3, 3), np.uint8)) ^ cv2.erode(ink, np.ones((3, 3), np.uint8))
    contrast = float(crop[~ink_b].mean() - crop[ink_b].mean()) + 1e-3
    return {
        "height": float(rows[-1] - rows[0] + 1),
        "stroke": float(2 * dist[ink_b].mean()),
        "darkness": float(255 - crop[ink_b].mean()),
        "sharpness": float(grad[edge > 0].mean() / contrast) if (edge > 0).any() else 0.0,
        "bottom": float(max(0, y0 - pad) + rows[-1]),
        "top": float(max(0, y0 - pad) + rows[0]),
        "ink_width": float(cols[-1] - cols[0] + 1),
    }


def robust_z(value: float, peers: list[float], floor: float) -> float:
    med = float(np.median(peers))
    mad = float(np.median(np.abs(np.array(peers) - med))) * 1.4826
    return (value - med) / max(mad, floor)


class OcrLayoutAgent(Agent):
    name = "ocr"
    phase = 2

    def run(self, ws: Workspace) -> str:
        cfg = ws.cfg
        engine = get_engine(cfg.ocr.engine, cfg.ocr.language)
        norm = ws.normalized
        try:
            words = engine.read(norm.image)
        except Exception as exc:
            if cfg.ocr.engine != "auto" or engine.name == "tesseract":
                raise
            # an installed engine can still fail at run time (e.g. a version mismatch); fall back
            ws.case.agents[self.name].warnings.append(f"{engine.name} failed ({exc}); used Tesseract instead.")
            engine = get_engine("tesseract", cfg.ocr.language)
            words = engine.read(norm.image)
        gray = cv2.cvtColor(norm.image, cv2.COLOR_RGB2GRAY)
        case = ws.case
        nboxes = [w[2] for w in words]
        lines = group_lines(nboxes)
        order = sorted(range(len(words)), key=lambda i: (lines[i], nboxes[i][0]))
        tokens, norm_boxes = [], {}
        for rank, i in enumerate(order):
            text, conf, nb = words[i]
            tid = f"w{rank + 1}"
            tok = Token(id=tid, text=text, conf=round(float(conf), 3),
                        box=map_box(nb, norm.inverse, case.width, case.height), line_id=lines[i])
            m = measure(gray, nb)
            if m:
                # character pitch is only meaningful for runs of letters/digits (punctuation is narrow)
                if re.fullmatch(r"[A-Za-z0-9]{3,}|[\d,]+\.\d{2}", text):
                    m["pitch"] = m["ink_width"] / max(1, len(text))
                tok.typo = {k: round(v, 3) for k, v in m.items()}
            tokens.append(tok)
            norm_boxes[tid] = nb
        case.tokens = tokens
        ws.data["norm_boxes"] = norm_boxes
        ws.data["ocr_engine"] = engine.name
        self._typography(ws)

        low = sum(1 for t in tokens if t.conf < cfg.ocr.min_confidence)
        flagged = sum(1 for e in case.evidence if e.agent == self.name)
        return (f"{engine.name}: {len(tokens)} words on {len(set(lines))} lines, "
                f"{low} low-confidence; {flagged} typographic anomal{'y' if flagged == 1 else 'ies'}")

    def _typography(self, ws: Workspace) -> None:
        case, cfg = ws.case, ws.cfg.typography
        scale = ws.normalized.scale
        measured = [t for t in case.tokens if t.typo and len(t.text) >= 2]
        by_line: dict[int, list] = {}
        for t in measured:
            by_line.setdefault(t.line_id, []).append(t)
        is_num = lambda t: bool(re.fullmatch(r"[\d.,:/\-]+", t.text))
        for t in measured:
            line = [p for p in by_line[t.line_id] if p is not t]
            # compare numbers with numbers when possible: digits and letters have different shapes
            same_class = [p for p in measured if p is not t and is_num(p) == is_num(t)]
            peers = line if len(line) >= cfg.min_line_peers else same_class
            if len(peers) < 3:
                continue
            z = {}
            irregular = bool(set(t.text) & (DESCENDERS | set("'\"-_.:!?")) and not re.fullmatch(r"[\d,]+\.\d{2}", t.text))
            for k in ("height", "stroke", "darkness", "sharpness", "pitch"):
                if k not in t.typo or (k == "height" and irregular):
                    continue
                ref = [p.typo[k] for p in peers if k in p.typo]
                if len(ref) >= 3:
                    floor = MAD_FLOOR[k] * (float(np.median(ref)) if k == "sharpness" else 1.0)
                    z[k] = robust_z(t.typo[k], ref, floor)
            if not irregular and not set(t.text) & DESCENDERS:
                flat = [p.typo["bottom"] for p in line if not set(p.text) & DESCENDERS]
                if len(flat) >= 2:
                    z["baseline"] = robust_z(t.typo["bottom"], flat, MAD_FLOOR["baseline"])
            t.typo_z = {k: round(v, 2) for k, v in z.items()}
            zt = cfg.z_threshold
            t.typo_score = round(float(max([np.clip((abs(v) - zt) / 3.0, 0, 1) for v in z.values()] or [0])), 3)

        heat = np.zeros((case.height, case.width), np.float32)
        for t in case.tokens:
            if t.typo_score <= 0:
                continue
            x0, y0, x1, y1 = t.box
            heat[y0:y1, x0:x1] = np.maximum(heat[y0:y1, x0:x1], t.typo_score)
            if t.typo_score < 0.25:
                continue
            parts = []
            for k, v in sorted(t.typo_z.items(), key=lambda kv: -abs(kv[1]))[:2]:
                if abs(v) < cfg.z_threshold:
                    continue
                up, down, unit = METRIC_WORDS[k]
                parts.append(f"{up if v > 0 else down} (z = {v:+.1f})")
            if not parts:
                continue
            case.add_evidence(Evidence(
                id=case.next_evidence_id("T"), agent=self.name, detector="typography", kind="typography",
                message=f"'{t.text}' looks different from its neighbours: {', '.join(parts)}.",
                score=t.typo_score, box=t.box, token_ids=[t.id], data={"z": t.typo_z}))
        ws.maps["typography"] = heat
        save_heatmap(heat, ws.artifacts / "layer_typography.png")
        case.layers.append({"name": "typography", "label": "Typography anomalies", "file": "layer_typography.png", "kind": "text"})
        ws.data["ocr_scale"] = scale
