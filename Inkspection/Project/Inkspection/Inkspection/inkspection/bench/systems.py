"""The systems compared in the benchmark. All of them score the same cached agent outputs.

  ela_threshold   classic pixel forensics: the page's error-level map, thresholded
  vision_only     all pixel detectors + a trained classifier, no text understanding
  rules_only      OCR + arithmetic/date/format checks (conventional invoice validation)
  naive_fusion    average of vision_only and rules_only, no word-level alignment
  inkspection     the full multi-agent fusion (ours)
plus ablations of inkspection with one source of evidence removed.
"""
from __future__ import annotations

import copy
from dataclasses import dataclass, field

import numpy as np

from ..fusion.features import TOKEN_FEATURE_NAMES, doc_features
from ..fusion.model import FusionModel, Platt, best_f1_threshold, threshold_for_recall

FI = {n: i for i, n in enumerate(TOKEN_FEATURE_NAMES)}
ALL_GROUPS = ["vision", "typography", "semantic", "ocr", "corroboration"]


def ok(recs):
    return [r for r in recs if "error" not in r]


def _X(r):
    return r["X"] if "X" in r else np.zeros((0, len(TOKEN_FEATURE_NAMES)), np.float32)


@dataclass
class Scored:
    doc: np.ndarray                     # one score per record
    tokens: list[np.ndarray]            # per record, one score per OCR word


@dataclass
class System:
    key: str
    label: str
    description: str
    kind: str = "baseline"              # baseline | ours | ablation
    doc_threshold: float = 0.5          # best F1 on validation
    review_threshold: float = 0.5       # reaches the target recall on validation
    token_threshold: float = 0.5        # best word-level F1 on validation
    fpr_threshold: float = 0.5          # wrongly flags 10% of genuine validation documents
    model: FusionModel | None = None
    meta: dict = field(default_factory=dict)

    def fit(self, train, val, cfg) -> "System":
        return self

    def score(self, recs) -> Scored:
        raise NotImplementedError

    def set_thresholds(self, val, target_recall: float) -> None:
        s = self.score(val)
        y = np.array([int(r["forged"]) for r in val])
        self.doc_threshold = best_f1_threshold(s.doc, y)
        self.review_threshold = threshold_for_recall(s.doc, y, target_recall)
        genuine = np.sort(s.doc[y == 0])
        if len(genuine):
            # smallest threshold that flags at most 10% of genuine validation documents
            self.fpr_threshold = float(genuine[min(len(genuine) - 1, int(np.ceil(0.9 * len(genuine))) - 1)]) + 1e-9
        ty = np.concatenate([r.get("y", np.zeros(0)) for r in val]) if val else np.zeros(0)
        ts = np.concatenate(s.tokens) if s.tokens else np.zeros(0)
        if len(ty) and ty.sum():
            self.token_threshold = best_f1_threshold(ts, ty)


class ElaThreshold(System):
    """The page-level ELA statistic (99.9th or 99th percentile, or share of bright pixels) is
    chosen on validation by PR-AUC, so the classic baseline is tuned as fairly as ours."""
    stat = "ela"

    def fit(self, train, val, cfg):
        from sklearn.metrics import average_precision_score
        val = ok(val)
        y = [int(r["forged"]) for r in val]
        best = -1
        for stat in ("ela", "ela@p99", "ela@frac"):
            s = [r["stats"].get(stat, 0.0) for r in val]
            ap = average_precision_score(y, s) if len(set(y)) == 2 else 0
            if ap > best:
                best, self.stat = ap, stat
        self.meta["statistic"] = self.stat
        return self

    def score(self, recs):
        doc = np.array([r["stats"].get(self.stat, 0.0) if "stats" in r else 0.0 for r in recs])
        return Scored(doc, [_X(r)[:, FI["px_ela_max"]] for r in recs])


class RulesOnly(System):
    def score(self, recs):
        docs, toks = [], []
        for r in recs:
            case = r.get("case")
            evs = [e.score for e in (case.evidence if case else []) if e.kind == "semantic"]
            docs.append(1 - float(np.prod([1 - s for s in evs])) if evs else 0.0)
            toks.append(_X(r)[:, FI["se_fail"]])
        return Scored(np.array(docs), toks)


class Fusion(System):
    """A trained, calibrated fusion restricted to some evidence groups."""

    def __init__(self, *a, groups=None, calibrate=True, **kw):
        super().__init__(*a, **kw)
        self.groups = groups or ALL_GROUPS
        self.calibrate = calibrate

    def fit(self, train, val, cfg):
        train, val = ok(train), ok(val)
        m = FusionModel(groups=list(self.groups))
        X = np.concatenate([_X(r) for r in train])
        y = np.concatenate([r["y"] for r in train])
        Xv = np.concatenate([_X(r) for r in val])
        yv = np.concatenate([r["y"] for r in val])
        m.fit_tokens(X, y, Xv, yv, seed=cfg.seed)
        if not self.calibrate:
            m.token_cal = Platt()
        D = np.stack([doc_features(r["case"], r["stats"], m.token_probs(_X(r))) for r in train])
        Dv = np.stack([doc_features(r["case"], r["stats"], m.token_probs(_X(r))) for r in val])
        m.fit_docs(D, np.array([int(r["forged"]) for r in train]), Dv, np.array([int(r["forged"]) for r in val]),
                   cfg.adjudicator.target_recall, cfg.adjudicator.high_risk_precision)
        if not self.calibrate:
            m.doc_cal = Platt()
        self.model = m
        return self

    def score(self, recs):
        docs, toks = [], []
        for r in recs:
            if "error" in r:
                docs.append(0.0)
                toks.append(np.zeros(0))
                continue
            p = self.model.token_probs(_X(r))
            docs.append(float(self.model.doc_prob(doc_features(r["case"], r["stats"], p))[0]))
            toks.append(p)
        return Scored(np.array(docs), toks)


class NaiveFusion(System):
    def __init__(self, *a, parts=None, **kw):
        super().__init__(*a, **kw)
        self.parts = parts

    def score(self, recs):
        a, b = (p.score(recs) for p in self.parts)
        return Scored((a.doc + b.doc) / 2, [(x + y) / 2 for x, y in zip(a.tokens, b.tokens)])


def build_systems(train, val, cfg, log=print) -> list[System]:
    vision = Fusion("vision_only", "Vision-only", "Pixel detectors with a trained classifier; no text understanding.",
                    groups=["vision"])
    rules = RulesOnly("rules_only", "Rules-only", "OCR with arithmetic, date and format checks (conventional validation).")
    systems: list[System] = [
        ElaThreshold("ela_threshold", "Classic ELA threshold", "Error level analysis map, thresholded."),
        vision, rules,
        NaiveFusion("naive_fusion", "Naive fusion", "Average of the vision-only and rules-only scores, no word-level alignment.",
                    parts=[vision, rules]),
        Fusion("inkspection", "Inkspection (ours)", "Multi-agent fusion with word-level corroboration and calibration.",
               kind="ours", groups=ALL_GROUPS),
        Fusion("abl_no_typography", "− typography", "Ours without typographic evidence.", kind="ablation",
               groups=["vision", "semantic", "ocr"]),
        Fusion("abl_no_semantic", "− semantic logic", "Ours without content checks.", kind="ablation",
               groups=["vision", "typography", "ocr"]),
        Fusion("abl_no_vision", "− pixel forensics", "Ours without pixel detectors.", kind="ablation",
               groups=["typography", "semantic", "ocr"]),
        Fusion("abl_no_corroboration", "− corroboration features", "Ours without cross-modal agreement features.",
               kind="ablation", groups=["vision", "typography", "semantic", "ocr"]),
        Fusion("abl_no_calibration", "− calibration", "Ours without Platt calibration (affects ECE only).",
               kind="ablation", groups=ALL_GROUPS, calibrate=False),
    ]
    for s in systems:
        log(f"  fitting {s.label}")
        s.fit(train, val, cfg)
        s.set_thresholds(ok(val), cfg.adjudicator.target_recall)
    return systems
