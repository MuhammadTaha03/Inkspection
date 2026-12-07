"""Evaluation metrics: document detection, localisation, review workload, calibration,
bootstrap confidence intervals and McNemar's test."""
from __future__ import annotations

import numpy as np
from scipy.stats import binomtest
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score

from ..models import box_iou


def doc_metrics(scores, labels, threshold) -> dict:
    s, y = np.asarray(scores), np.asarray(labels).astype(int)
    pred = s >= threshold
    tp, fp = int((pred & (y == 1)).sum()), int((pred & (y == 0)).sum())
    fn, tn = int((~pred & (y == 1)).sum()), int((~pred & (y == 0)).sum())
    prec = tp / max(1, tp + fp)
    rec = tp / max(1, tp + fn)
    both = len(set(y.tolist())) == 2
    return {
        "accuracy": (tp + tn) / max(1, len(y)), "precision": prec, "recall": rec,
        "f1": 2 * prec * rec / max(1e-9, prec + rec),
        "roc_auc": float(roc_auc_score(y, s)) if both else float("nan"),
        "pr_auc": float(average_precision_score(y, s)) if both else float("nan"),
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
    }


def workload(scores, labels, review_threshold) -> dict:
    """Share of documents sent to a human at the validation-chosen 95%-recall threshold,
    and the recall actually achieved on test at that threshold."""
    s, y = np.asarray(scores), np.asarray(labels).astype(int)
    flagged = s >= review_threshold
    return {"review_share": float(flagged.mean()) if len(s) else float("nan"),
            "achieved_recall": float(flagged[y == 1].mean()) if (y == 1).any() else float("nan")}


def ece(probs, labels, bins: int = 10) -> float:
    p, y = np.clip(np.asarray(probs, float), 0, 1), np.asarray(labels, float)
    edges = np.linspace(0, 1, bins + 1)
    total = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (p >= lo) & (p < hi if hi < 1 else p <= hi)
        if m.any():
            total += m.mean() * abs(p[m].mean() - y[m].mean())
    return float(total)


def token_prf(token_scores, token_labels, threshold) -> dict:
    s = np.concatenate(token_scores) if token_scores else np.zeros(0)
    y = np.concatenate(token_labels) if token_labels else np.zeros(0)
    pred = s >= threshold
    tp, fp, fn = int((pred & (y == 1)).sum()), int((pred & (y == 0)).sum()), int((~pred & (y == 1)).sum())
    p, r = tp / max(1, tp + fp), tp / max(1, tp + fn)
    return {"precision": p, "recall": r, "f1": 2 * p * r / max(1e-9, p + r), "tp": tp, "fp": fp, "fn": fn}


def predicted_regions(case, scores, threshold) -> list[tuple]:
    """Merges flagged words on the same line into regions, as the Adjudicator does."""
    toks = [t for t, s in zip(case.tokens, scores) if s >= threshold]
    groups = []
    for t in sorted(toks, key=lambda t: (t.line_id, t.box[0])):
        h = t.box[3] - t.box[1]
        if groups and groups[-1][-1].line_id == t.line_id and t.box[0] - groups[-1][-1].box[2] < 2.5 * h:
            groups[-1].append(t)
        else:
            groups.append([t])
    return [(min(t.box[0] for t in g), min(t.box[1] for t in g), max(t.box[2] for t in g), max(t.box[3] for t in g))
            for g in groups]


def box_f1(recs, token_scores, threshold, iou: float) -> dict:
    tp = fp = fn = 0
    for r, s in zip(recs, token_scores):
        gt = list(r["gt_boxes"])
        pred = predicted_regions(r["case"], s, threshold) if "case" in r else []
        used = set()
        for p in pred:
            best, bi = 0.0, None
            for i, g in enumerate(gt):
                if i in used:
                    continue
                v = box_iou(p, g)
                if v > best:
                    best, bi = v, i
            if bi is not None and best >= iou:
                used.add(bi)
                tp += 1
            else:
                fp += 1
        fn += len(gt) - len(used)
    p, rc = tp / max(1, tp + fp), tp / max(1, tp + fn)
    return {"precision": p, "recall": rc, "f1": 2 * p * rc / max(1e-9, p + rc)}


def bootstrap_ci(fn, n: int, samples: int, seed: int) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(samples):
        idx = rng.integers(0, n, n)
        try:
            v = fn(idx)
            if v == v:   # not NaN
                vals.append(v)
        except Exception:
            continue
    if not vals:
        return (float("nan"), float("nan"))
    return (float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5)))


def mcnemar(correct_a, correct_b) -> dict:
    a, b = np.asarray(correct_a, bool), np.asarray(correct_b, bool)
    only_a, only_b = int((a & ~b).sum()), int((~a & b).sum())
    n = only_a + only_b
    p = float(binomtest(only_a, n, 0.5).pvalue) if n else 1.0
    return {"only_first_correct": only_a, "only_second_correct": only_b, "p_value": p}


def pr_curve(scores, labels, points: int = 60) -> list[list[float]]:
    y = np.asarray(labels).astype(int)
    if len(set(y.tolist())) < 2:
        return []
    p, r, _ = precision_recall_curve(y, np.asarray(scores))
    idx = np.unique(np.linspace(0, len(p) - 1, min(points, len(p))).astype(int))
    return [[round(float(r[i]), 4), round(float(p[i]), 4)] for i in idx]
