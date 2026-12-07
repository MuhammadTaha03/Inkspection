"""Trainable, calibrated fusion: a word-level gradient-boosted model and a document-level
logistic model, each calibrated with Platt scaling on the validation split."""
from __future__ import annotations

import pickle
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .features import DOC_GROUPS, TOKEN_GROUPS


class Platt:
    """Maps raw scores to calibrated probabilities with a 1-D logistic fit."""

    def __init__(self):
        self.lr = None

    @staticmethod
    def _logit(p):
        p = np.clip(p, 1e-4, 1 - 1e-4)
        return np.log(p / (1 - p)).reshape(-1, 1)

    def fit(self, p, y):
        if len(set(np.asarray(y).tolist())) < 2:
            return self
        self.lr = LogisticRegression(C=10.0).fit(self._logit(p), y)
        return self

    def __call__(self, p):
        p = np.asarray(p, dtype=np.float64)
        if self.lr is None or not len(p):
            return p
        return self.lr.predict_proba(self._logit(p))[:, 1]


def threshold_for_recall(scores, labels, target: float) -> float:
    pos = np.sort(np.asarray(scores)[np.asarray(labels) == 1])
    if not len(pos):
        return 0.5
    k = int(np.floor((1 - target) * len(pos)))
    return float(pos[min(k, len(pos) - 1)]) - 1e-9


def threshold_for_precision(scores, labels, target: float, floor: float) -> float:
    s, y = np.asarray(scores), np.asarray(labels)
    for t in np.unique(s):
        flagged = s >= t
        if flagged.sum() and y[flagged].mean() >= target:
            return float(max(t, floor))
    return float(max(s.max() if len(s) else 1.0, floor))


def best_f1_threshold(scores, labels) -> float:
    s, y = np.asarray(scores), np.asarray(labels)
    best, best_t = -1.0, 0.5
    for t in np.unique(s):
        pred = s >= t
        tp = (pred & (y == 1)).sum()
        f1 = 2 * tp / max(1, pred.sum() + (y == 1).sum())
        if f1 > best:
            best, best_t = f1, float(t)
    return best_t


@dataclass
class FusionModel:
    groups: list[str]                                   # evidence groups the model may use
    token_model: object = None
    token_cal: Platt = field(default_factory=Platt)
    doc_model: object = None
    doc_cal: Platt = field(default_factory=Platt)
    token_threshold: float = 0.5
    review_threshold: float = 0.35
    high_threshold: float = 0.7
    doc_threshold: float = 0.5                          # best-F1 operating point (for accuracy/F1 metrics)
    meta: dict = field(default_factory=dict)

    def _tmask(self):
        return np.isin(TOKEN_GROUPS, self.groups)

    def _dmask(self):
        return np.isin(DOC_GROUPS, self.groups + ["fusion"])

    def token_probs(self, X: np.ndarray) -> np.ndarray:
        if not len(X):
            return np.zeros(0)
        raw = self.token_model.predict_proba(X[:, self._tmask()])[:, 1]
        return self.token_cal(raw)

    def doc_prob(self, D: np.ndarray) -> np.ndarray:
        D = np.atleast_2d(D)
        raw = self.doc_model.predict_proba(D[:, self._dmask()])[:, 1]
        return self.doc_cal(raw)

    # ---------- training ----------
    def fit_tokens(self, X, y, Xv, yv, seed=42):
        self.token_model = HistGradientBoostingClassifier(
            max_iter=250, learning_rate=0.06, max_leaf_nodes=15, min_samples_leaf=20,
            l2_regularization=1.0, class_weight="balanced", random_state=seed)
        self.token_model.fit(X[:, self._tmask()], y)
        raw_v = self.token_model.predict_proba(Xv[:, self._tmask()])[:, 1]
        self.token_cal = Platt().fit(raw_v, yv)
        self.token_threshold = best_f1_threshold(self.token_cal(raw_v), yv)
        return self

    def fit_docs(self, D, y, Dv, yv, target_recall: float, high_precision: float):
        self.doc_model = make_pipeline(StandardScaler(), LogisticRegression(C=0.5, class_weight="balanced", max_iter=2000))
        self.doc_model.fit(D[:, self._dmask()], y)
        raw_v = self.doc_model.predict_proba(Dv[:, self._dmask()])[:, 1]
        self.doc_cal = Platt().fit(raw_v, yv)
        pv = self.doc_cal(raw_v)
        self.review_threshold = threshold_for_recall(pv, yv, target_recall)
        self.high_threshold = threshold_for_precision(pv, yv, high_precision, floor=self.review_threshold)
        self.doc_threshold = best_f1_threshold(pv, yv)
        return self

    def save(self, path: Path) -> None:
        self.meta.setdefault("saved", time.strftime("%Y-%m-%d %H:%M"))
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as fh:
            pickle.dump(self, fh)

    @staticmethod
    def load(path: Path) -> "FusionModel | None":
        if not Path(path).exists():
            return None
        with open(path, "rb") as fh:
            return pickle.load(fh)
