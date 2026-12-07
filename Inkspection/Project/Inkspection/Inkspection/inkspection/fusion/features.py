"""Word-level and document-level feature vectors for the Adjudicator.

Features are grouped so ablations can remove one source of evidence at a time.
"""
from __future__ import annotations

import numpy as np

from ..models import Case, Token

PIXEL_MAPS = ["ela", "noise", "jpeg_ghost", "jpeg_grid", "copy_move", "whiteout", "combined"]
TYPO_KEYS = ["height", "stroke", "darkness", "sharpness", "baseline", "pitch"]


def _token_feature_names() -> list[tuple[str, str]]:
    names = []
    for m in PIXEL_MAPS:
        names += [(f"px_{m}_mean", "vision"), (f"px_{m}_max", "vision")]
    names.append(("px_combined_rel", "vision"))
    names += [(f"ty_{k}_absz", "typography") for k in TYPO_KEYS] + [("ty_score", "typography")]
    names += [("se_fail", "semantic"), ("se_n", "semantic"), ("se_misread", "semantic"),
              ("is_amount", "semantic"), ("is_date", "semantic"), ("is_number", "semantic")]
    names += [("ocr_conf", "ocr"), ("ocr_len", "ocr"), ("rel_y", "ocr")]
    names += [("co_sem_px", "corroboration"), ("co_sem_ty", "corroboration"), ("co_px_ty", "corroboration"),
              ("co_modalities", "corroboration")]
    return names


TOKEN_FEATURES = _token_feature_names()
TOKEN_FEATURE_NAMES = [n for n, _ in TOKEN_FEATURES]
TOKEN_GROUPS = np.array([g for _, g in TOKEN_FEATURES])


def token_features(case: Case, maps: dict[str, np.ndarray]) -> np.ndarray:
    H, W = case.height, case.width
    sem: dict[str, list] = {}
    for e in case.evidence:
        if e.kind == "semantic":
            for tid in e.token_ids:
                sem.setdefault(tid, []).append(e)
    rows = []
    maxes = []
    for t in case.tokens:
        x0, y0, x1, y1 = t.box
        x0, y0, x1, y1 = max(0, x0 - 3), max(0, y0 - 3), min(W, x1 + 3), min(H, y1 + 3)
        f = []
        for m in PIXEL_MAPS:
            heat = maps.get(m)
            if heat is None or x1 <= x0 or y1 <= y0:
                f += [0.0, 0.0]
            else:
                patch = heat[y0:y1, x0:x1]
                f += [float(patch.mean()), float(patch.max())]
        maxes.append(f[-1])
        f.append(0.0)  # px_combined_rel, filled below
        f += [abs(t.typo_z.get(k, 0.0)) for k in TYPO_KEYS] + [t.typo_score]
        evs = sem.get(t.id, [])
        se_fail = max((e.score for e in evs), default=0.0)
        f += [se_fail, float(len(evs)), float(any(e.data.get("misread_risk") for e in evs)),
              float(t.entity == "amount"), float(t.entity == "date"), float(t.entity == "number")]
        f += [t.conf, float(len(t.text)), ((t.box[1] + t.box[3]) / 2) / max(1, H)]
        px = f[2 * PIXEL_MAPS.index("combined") + 1]
        mods = (px > 0.3) + (t.typo_score > 0.3) + (se_fail > 0)
        f += [se_fail * px, se_fail * t.typo_score, px * t.typo_score, float(mods)]
        rows.append(f)
    X = np.array(rows, dtype=np.float32).reshape(len(rows), len(TOKEN_FEATURE_NAMES))
    if len(rows):
        med = float(np.median(maxes)) + 0.05
        X[:, TOKEN_FEATURE_NAMES.index("px_combined_rel")] = np.array(maxes) / med
    return X


DOC_FEATURES = [
    ("tok_max", "fusion"), ("tok_top3", "fusion"), ("tok_n50", "fusion"),
    ("sem_fails", "semantic"), ("sem_misread_fails", "semantic"), ("sem_checks", "semantic"),
] + [(f"page_{m}_p999", "vision") for m in PIXEL_MAPS] + [
    ("copy_move_clusters", "vision"), ("typo_max", "typography"), ("typo_n", "typography"), ("meta", "vision"),
]
DOC_FEATURE_NAMES = [n for n, _ in DOC_FEATURES]
DOC_GROUPS = np.array([g for _, g in DOC_FEATURES])


def page_stats(maps: dict[str, np.ndarray]) -> dict[str, float]:
    """Page-level summaries of each pixel map (kept separately so benchmarks can cache them)."""
    out = {}
    for m in PIXEL_MAPS:
        heat = maps.get(m)
        out[m] = float(np.percentile(heat, 99.9)) if heat is not None else 0.0
        out[f"{m}@p99"] = float(np.percentile(heat, 99)) if heat is not None else 0.0
        out[f"{m}@frac"] = float((heat > 0.5).mean()) if heat is not None else 0.0
    return out


def doc_features(case: Case, stats: dict[str, float], token_probs: np.ndarray) -> np.ndarray:
    p = np.sort(token_probs)[::-1] if len(token_probs) else np.zeros(1)
    fails = [c for c in case.checks if c["status"] == "fail"]
    f = [float(p[0]), float(p[:3].mean()), float((p > 0.5).sum()),
         float(sum(not c.get("misread_risk") for c in fails)), float(sum(bool(c.get("misread_risk")) for c in fails)),
         float(sum(c["status"] != "n/a" for c in case.checks))]
    f += [stats.get(m, 0.0) for m in PIXEL_MAPS]
    f.append(float(sum(1 for e in case.evidence if e.detector == "copy_move") / 2))
    f.append(max((t.typo_score for t in case.tokens), default=0.0))
    f.append(float(sum(t.typo_score > 0.3 for t in case.tokens)))
    f.append(max((e.score for e in case.evidence if e.kind == "metadata"), default=0.0))
    return np.array(f, dtype=np.float32)


def fallback_token_probs(case: Case, X: np.ndarray) -> np.ndarray:
    """Hand-weighted fusion used only when no trained model exists (scores are NOT calibrated)."""
    if not len(X):
        return np.zeros(0)
    idx = {n: i for i, n in enumerate(TOKEN_FEATURE_NAMES)}
    v = np.clip(X[:, idx["px_combined_max"]], 0, 1)
    t = np.clip(X[:, idx["ty_score"]], 0, 1)
    s = np.clip(X[:, idx["se_fail"]], 0, 1)
    p = 1 - (1 - 0.55 * v) * (1 - 0.5 * t) * (1 - 0.6 * s)
    corroborated = X[:, idx["co_modalities"]] >= 2
    p = np.where(corroborated, 1 - (1 - p) * 0.6, p)
    return p.astype(np.float32)
