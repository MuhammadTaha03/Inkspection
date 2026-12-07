"""Pixel-forensic detectors. Each works on the ORIGINAL image and returns a heatmap in
[0, 1] with the image's size, plus a small dict of diagnostics.

All scores are relative to the document itself (robust z-scores against the page's own
median), because absolute levels depend on the scanner, paper and compression.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np


@dataclass
class DetectorResult:
    name: str
    heat: np.ndarray
    info: dict = field(default_factory=dict)
    regions: list[dict] = field(default_factory=list)   # extra structured findings (e.g. copy-move pairs)


# ---------- helpers ----------

def robust_z(values: np.ndarray, ref: np.ndarray | None = None) -> np.ndarray:
    ref = values if ref is None else ref
    med = np.median(ref)
    mad = np.median(np.abs(ref - med)) * 1.4826 + 1e-6
    return (values - med) / mad


def ink_mask(gray: np.ndarray) -> np.ndarray:
    """Dark text pixels (Otsu), as bool."""
    t, _ = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return gray < t


def near(mask: np.ndarray, radius: int) -> np.ndarray:
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1, 2 * radius + 1))
    return cv2.dilate(mask.astype(np.uint8), k) > 0


def recompress(img: np.ndarray, q: int) -> np.ndarray:
    ok, enc = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, int(q)])
    return cv2.imdecode(enc, cv2.IMREAD_UNCHANGED)


def box_mean(x: np.ndarray, k: int) -> np.ndarray:
    return cv2.blur(x.astype(np.float32), (k, k), borderType=cv2.BORDER_REFLECT)


def ramp(z: np.ndarray, start: float, full: float) -> np.ndarray:
    """0 below `start`, 1 above `full`, linear in between."""
    return np.clip((z - start) / (full - start), 0, 1).astype(np.float32)


# ---------- 1. Error level analysis ----------

def error_level_analysis(rgb: np.ndarray, qualities=(90, 75)) -> DetectorResult:
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    ink = near(ink_mask(gray), 2)
    heats, raw_levels = [], []
    for q in qualities:
        diff = np.abs(rgb.astype(np.float32) - recompress(rgb, q).astype(np.float32)).mean(axis=2)
        diff = box_mean(diff, 7)
        # text and paper have very different error levels; score each against its own kind
        z = np.zeros_like(diff)
        for m in (ink, ~ink):
            if m.sum() > 100:
                z[m] = robust_z(diff[m])
        heats.append(ramp(z, 6.0, 14.0))
        raw_levels.append(float(np.percentile(diff, 99)))
    heat = np.maximum.reduce(heats)
    return DetectorResult("ela", heat, {"p99_error": raw_levels, "qualities": list(qualities)})


# ---------- 2. Noise-residual inconsistency ----------

def noise_map(gray: np.ndarray, window: int = 16) -> tuple[np.ndarray, np.ndarray]:
    """Local noise level (std of the high-pass residual) measured on paper only, as log-sigma,
    plus a validity mask where enough paper pixels were available."""
    g = gray.astype(np.float32)
    res = g - cv2.medianBlur(gray, 3).astype(np.float32)
    paper = (~near(ink_mask(gray), 2)).astype(np.float32)
    n = box_mean(paper, window)
    s1 = box_mean(res * paper, window)
    s2 = box_mean(res * res * paper, window)
    valid = n > 0.35
    with np.errstate(divide="ignore", invalid="ignore"):
        mean = np.where(valid, s1 / np.maximum(n, 1e-6), 0)
        var = np.where(valid, s2 / np.maximum(n, 1e-6) - mean ** 2, 0)
    logsig = np.log(np.sqrt(np.maximum(var, 1e-4)) + 0.05)
    return logsig, valid


def noise_inconsistency(rgb: np.ndarray, window: int = 16) -> tuple[DetectorResult, np.ndarray]:
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    logsig, valid = noise_map(gray, window)
    z = np.zeros_like(logsig)
    if valid.sum() > 500:
        z[valid] = robust_z(logsig[valid])
    heat = ramp(np.abs(z), 3.0, 7.0) * valid
    # only near text: a noise anomaly in empty margins is rarely a forgery
    heat *= near(ink_mask(gray), 14)
    sigma = float(np.exp(np.median(logsig[valid])) - 0.05) if valid.any() else 0.0
    return DetectorResult("noise", heat.astype(np.float32), {"median_noise_sigma": round(sigma, 3)}), z


# ---------- 3. JPEG artifacts: ghosts and grid ----------

def jpeg_ghost(rgb: np.ndarray, qualities) -> DetectorResult:
    """Regions compressed at a different JPEG quality than the rest of the page."""
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    textured = near(ink_mask(gray), 3)
    diffs = []
    for q in qualities:
        d = (gray.astype(np.float32) - recompress(gray, q).astype(np.float32)) ** 2
        diffs.append(box_mean(d, 16))
    D = np.stack(diffs)                                  # Q x H x W
    D = D / (D.mean(axis=0, keepdims=True) + 1e-6)       # normalise per pixel
    best = D.argmin(axis=0)
    if textured.sum() < 500:
        return DetectorResult("jpeg_ghost", np.zeros_like(gray, np.float32), {"skipped": "too little text"})
    counts = np.bincount(best[textured], minlength=len(qualities))
    dom = int(counts.argmax())
    # how much worse the dominant quality fits here than this pixel's own best quality
    ratio = (D[dom] + 0.02) / (D.min(axis=0) + 0.02)
    z = np.zeros_like(ratio)
    z[textured] = robust_z(ratio[textured])
    heat = ramp(z, 4.0, 10.0) * textured
    heat = box_mean(heat, 9)
    strength = float(counts[dom] / counts.sum())
    return DetectorResult("jpeg_ghost", heat.astype(np.float32),
                          {"dominant_quality": int(qualities[dom]), "dominance": round(strength, 3)})


def jpeg_grid(rgb: np.ndarray, tile: int = 32) -> DetectorResult:
    """Areas where the 8x8 JPEG block grid of the rest of the page is missing (pasted or retouched)."""
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    H, W = gray.shape
    dx = np.abs(np.diff(gray, axis=1))
    dy = np.abs(np.diff(gray, axis=0))
    col_b = (np.arange(W - 1) % 8) == 7
    row_b = (np.arange(H - 1) % 8) == 7
    global_ratio = (dx[:, col_b].mean() + dy[row_b, :].mean()) / (dx[:, ~col_b].mean() + dy[~row_b, :].mean() + 1e-6)
    info = {"global_block_ratio": round(float(global_ratio), 3)}
    if global_ratio < 1.03:
        info["skipped"] = "no aligned JPEG grid on this page (lossless source or resampled)"
        return DetectorResult("jpeg_grid", np.zeros((H, W), np.float32), info)
    th, tw = H // tile, W // tile
    ratios = np.zeros((th, tw), np.float32)
    weights = np.zeros((th, tw), np.float32)
    for i in range(th):
        for j in range(tw):
            ys, xs = slice(i * tile, (i + 1) * tile), slice(j * tile, (j + 1) * tile)
            bx = dx[ys, xs.start:min(xs.stop, W - 1)]
            cb = col_b[xs.start:min(xs.stop, W - 1)]
            num, den = bx[:, cb].mean(), bx[:, ~cb].mean() + 1e-3
            ratios[i, j] = num / den
            weights[i, j] = bx.std()
    active = weights > np.percentile(weights, 40)        # tiles with detail, where a grid is measurable
    z = np.zeros_like(ratios)
    if active.sum() > 10:
        z[active] = robust_z(ratios[active])
    tile_heat = ramp(-z, 3.0, 6.0) * active              # grid weaker than the page's norm
    heat = cv2.resize(tile_heat, (tw * tile, th * tile), interpolation=cv2.INTER_NEAREST)
    full = np.zeros((H, W), np.float32)
    full[:heat.shape[0], :heat.shape[1]] = heat
    return DetectorResult("jpeg_grid", full, info)


# ---------- 4. Copy-move ----------

def copy_move(rgb: np.ndarray, block: int = 8, stride: int = 2, min_pairs: int = 6,
              min_shift: int = 24, noise_sigma: float | None = None) -> DetectorResult:
    """Finds regions duplicated within the page. Receipts repeat the same glyphs everywhere,
    so a match only counts when the pixels are near-identical, i.e. the scan noise matches too.
    Naturally repeated characters always differ by at least the scan noise."""
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    H, W = gray.shape
    # local std to pick textured blocks only (flat paper repeats everywhere and means nothing)
    mean = box_mean(gray, block)
    sq = box_mean(gray * gray, block)
    std = np.sqrt(np.maximum(sq - mean ** 2, 0))
    c = block // 2
    textured = std[c:H - block + c, c:W - block + c] > 18
    # A copy can land at any pixel offset, so every textured position is a block (stride 1)
    # unless that would be too many, in which case the stride grows and odd shifts may be missed.
    eff = 1
    while textured[::eff, ::eff].sum() > 160_000:
        eff += 1
    yy, xx = np.nonzero(textured[::eff, ::eff])
    yy, xx = yy * eff, xx * eff
    min_pairs = max(3, int(round(min_pairs * (stride / eff) ** 2)))
    info = {"blocks": int(len(yy)), "stride": eff}
    heat = np.zeros((H, W), np.float32)
    if len(yy) < 10:
        return DetectorResult("copy_move", heat, info)
    idx_y = yy[:, None, None] + np.arange(block)[None, :, None]
    idx_x = xx[:, None, None] + np.arange(block)[None, None, :]
    B = gray[idx_y, idx_x].reshape(len(yy), -1)
    Bc = B - B.mean(axis=1, keepdims=True)
    # project onto the first few principal directions for sorting
    sample = Bc[np.random.default_rng(0).choice(len(Bc), min(4000, len(Bc)), replace=False)]
    _, _, Vt = np.linalg.svd(sample, full_matrices=False)
    P = Bc @ Vt[:3].T
    order = np.lexsort((P[:, 2], P[:, 1], P[:, 0]))
    sigma = noise_sigma if noise_sigma and noise_sigma > 0.3 else 3.0
    max_diff = max(0.9, 0.45 * sigma)
    shifts: dict[tuple[int, int], list[tuple[int, int]]] = {}
    window = 12
    for k in range(1, window + 1):
        a, b = order[:-k], order[k:]
        dyv, dxv = yy[b] - yy[a], xx[b] - xx[a]
        far = (dyv ** 2 + dxv ** 2) >= min_shift ** 2
        if not far.any():
            continue
        a, b, dyv, dxv = a[far], b[far], dyv[far], dxv[far]
        d = np.abs(B[a] - B[b]).mean(axis=1)
        ok = d < max_diff
        for i, j, sy, sx in zip(a[ok], b[ok], dyv[ok], dxv[ok]):
            if sy < 0 or (sy == 0 and sx < 0):
                i, j, sy, sx = j, i, -sy, -sx
            key = (int(round(sy / 2) * 2), int(round(sx / 2) * 2))
            shifts.setdefault(key, []).append((int(i), int(j)))
    clusters = []
    for key, pairs in shifts.items():
        if len(pairs) < min_pairs:
            continue
        src = [(yy[i], xx[i]) for i, _ in pairs]
        dst = [(yy[j], xx[j]) for _, j in pairs]
        s_box = (int(min(p[1] for p in src)), int(min(p[0] for p in src)),
                 int(max(p[1] for p in src)) + block, int(max(p[0] for p in src)) + block)
        d_box = (int(min(p[1] for p in dst)), int(min(p[0] for p in dst)),
                 int(max(p[1] for p in dst)) + block, int(max(p[0] for p in dst)) + block)
        for (x0, y0, x1, y1) in (s_box, d_box):
            heat[y0:y1, x0:x1] = np.maximum(heat[y0:y1, x0:x1], min(1.0, len(pairs) / (2 * min_pairs)))
        clusters.append({"shift": list(key), "pairs": len(pairs), "box_a": s_box, "box_b": d_box})
    info.update({"clusters": len(clusters), "max_mean_abs_diff": round(max_diff, 2)})
    return DetectorResult("copy_move", heat, info, regions=clusters)


# ---------- 5. Digital whiteout ----------

def whiteout(rgb: np.ndarray, noise_z: np.ndarray, min_area: int = 120) -> DetectorResult:
    """Patches next to text whose paper is much smoother than the rest of the page:
    the typical trace of painting over a value before typing a new one."""
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    smooth = (noise_z < -2.5) & near(ink_mask(gray), 10)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(smooth.astype(np.uint8), 8)
    heat = np.zeros(gray.shape, np.float32)
    found = 0
    for i in range(1, n):
        if stats[i, cv2.CC_STAT_AREA] >= min_area:
            m = lab == i
            heat[m] = ramp(-noise_z[m], 2.5, 5.0)
            found += 1
    return DetectorResult("whiteout", box_mean(heat, 5), {"patches": found})


# ---------- fusion of pixel maps ----------

WEIGHTS = {"ela": 0.6, "noise": 0.5, "jpeg_ghost": 0.5, "jpeg_grid": 0.35, "copy_move": 0.95, "whiteout": 0.7}


def combine(results: list[DetectorResult]) -> np.ndarray:
    """Noisy-OR of the weighted maps: any strong detector can raise the combined score."""
    keep = np.ones_like(results[0].heat)
    for r in results:
        keep *= 1 - WEIGHTS.get(r.name, 0.5) * np.clip(r.heat, 0, 1)
    return (1 - keep).astype(np.float32)


def regions_from_heat(heat: np.ndarray, threshold: float, min_area: int = 40) -> list[dict]:
    mask = (heat >= threshold).astype(np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    n, lab, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
    out = []
    for i in range(1, n):
        x, y, w, h, area = stats[i]
        if area < min_area:
            continue
        out.append({"box": (int(x), int(y), int(x + w), int(y + h)),
                    "score": float(heat[lab == i].mean()), "peak": float(heat[lab == i].max())})
    return sorted(out, key=lambda r: -r["score"])
