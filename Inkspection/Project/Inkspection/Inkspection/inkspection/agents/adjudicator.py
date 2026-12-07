"""Phase 4: fuses all evidence word by word, scores the document, localises the
suspicious regions, assigns a review tier, and writes the audit report."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from ..config import path as cfg_path
from ..fusion.features import doc_features, fallback_token_probs, page_stats, token_features
from ..fusion.model import FusionModel
from ..imaging import save_heatmap
from ..models import Region, box_intersection, box_union
from ..report import build_report
from .base import Agent, Workspace

_MODEL: dict[str, FusionModel | None] = {}


def active_model_path() -> Path:
    return cfg_path("models") / "fusion.pkl"


def load_model(force: bool = False) -> FusionModel | None:
    if force or "m" not in _MODEL:
        _MODEL["m"] = FusionModel.load(active_model_path())
    return _MODEL["m"]


def tier_for(score: float, review: float, high: float) -> str:
    return "high" if score >= high else "review" if score >= review else "clear"


class AdjudicatorAgent(Agent):
    name = "adjudicator"
    phase = 4

    def __init__(self, model: FusionModel | None | str = "active"):
        self.model = model

    def run(self, ws: Workspace) -> str:
        case, cfg = ws.case, ws.cfg
        model = load_model() if self.model == "active" else self.model
        X = token_features(case, ws.maps)
        ws.data["token_X"] = X
        if model is not None:
            probs = model.token_probs(X)
            D = doc_features(case, page_stats(ws.maps), probs)
            score = float(model.doc_prob(D)[0])
            review, high, tok_t = model.review_threshold, model.high_threshold, model.token_threshold
            calibrated, model_name = True, model.meta.get("name", "trained fusion model")
        else:
            probs = fallback_token_probs(case, X)
            D = doc_features(case, page_stats(ws.maps), probs)
            pixel_only = max((e.score for e in case.evidence if e.detector == "copy_move"), default=0.0)
            score = float(max(probs.max() if len(probs) else 0.0, 0.85 * pixel_only))
            review, high = cfg.adjudicator.fallback_review_threshold, cfg.adjudicator.fallback_high_threshold
            tok_t, calibrated, model_name = 0.5, False, "rule-based fallback (no trained model yet)"
        ws.data["doc_X"] = D
        for t, p in zip(case.tokens, probs):
            t.prob = round(float(p), 4)

        case.regions = self._regions(case, tok_t)
        final = np.zeros((case.height, case.width), np.float32)
        for t in case.tokens:
            if t.prob and t.prob >= 0.15:
                x0, y0, x1, y1 = t.box
                final[y0:y1, x0:x1] = np.maximum(final[y0:y1, x0:x1], t.prob)
        for r in case.regions:
            x0, y0, x1, y1 = r.box
            final[y0:y1, x0:x1] = np.maximum(final[y0:y1, x0:x1], r.prob)
        ws.maps["final"] = final
        save_heatmap(final, ws.artifacts / "layer_final.png")
        case.layers.append({"name": "final", "label": "Final suspicion (fused)", "file": "layer_final.png", "kind": "fused"})

        tier = tier_for(score, review, high)
        meta = model.meta if model is not None else {}
        case.verdict = {
            "score": round(score, 4), "tier": tier, "calibrated": calibrated, "model": model_name,
            "thresholds": {"review": round(review, 4), "high": round(high, 4), "token": round(tok_t, 4)},
            "trained_on": meta.get("dataset"), "synthetic_model": bool(meta.get("synthetic", False)),
        }
        case.report = build_report(case, cfg, ws.data.get("ocr_engine"))
        return f"score {score:.2f} → {tier.upper()}; {len(case.regions)} region(s) localised" + ("" if calibrated else " (uncalibrated)")

    @staticmethod
    def _regions(case, tok_t: float) -> list[Region]:
        pos = [t for t in case.tokens if t.prob is not None and t.prob >= tok_t]
        groups: list[list] = []
        for t in sorted(pos, key=lambda t: (t.line_id, t.box[0])):
            h = t.box[3] - t.box[1]
            if groups and groups[-1][-1].line_id == t.line_id and t.box[0] - groups[-1][-1].box[2] < 2.5 * h:
                groups[-1].append(t)
            else:
                groups.append([t])
        regions = []
        line_text = {}
        for t in case.tokens:
            line_text.setdefault(t.line_id, []).append(t)
        for g in groups:
            box = box_union([t.box for t in g])
            ids = {t.id for t in g}
            evs = [e.id for e in case.evidence
                   if (set(e.token_ids) & ids) or (e.box is not None and box_intersection(e.box, box) > 0)]
            line = " ".join(w.text for w in sorted(line_text[g[0].line_id], key=lambda w: w.box[0]))
            label = line if len(line) <= 48 else line[:47] + "…"
            regions.append(Region(id=f"R{len(regions) + 1}", box=box, prob=round(max(t.prob for t in g), 4),
                                  token_ids=sorted(ids, key=lambda i: int(i[1:])), evidence_ids=evs, label=label))
        # strong pixel findings that no word covers (e.g. the source of a copy-move)
        for e in case.evidence:
            if e.detector != "copy_move" or e.box is None:
                continue
            if any(box_intersection(e.box, r.box) > 0 for r in regions):
                continue
            regions.append(Region(id=f"R{len(regions) + 1}", box=e.box, prob=round(min(0.95, e.score * 0.85), 4),
                                  token_ids=[], evidence_ids=[e.id], label="Duplicated pixel area"))
        regions.sort(key=lambda r: -r.prob)
        for i, r in enumerate(regions):
            r.id = f"R{i + 1}"
        return regions
