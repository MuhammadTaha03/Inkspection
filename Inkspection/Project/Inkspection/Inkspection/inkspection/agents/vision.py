"""Phase 2a: pixel forensics on the ORIGINAL image."""
from __future__ import annotations

import numpy as np

from ..forensics import detectors as D
from ..imaging import save_heatmap
from ..models import Evidence
from .base import Agent, Workspace

LABELS = {
    "ela": "Error level analysis",
    "noise": "Noise inconsistency",
    "jpeg_ghost": "JPEG ghost",
    "jpeg_grid": "JPEG grid",
    "copy_move": "Copy-move",
    "whiteout": "Digital whiteout",
    "combined": "Combined pixel suspicion",
}
EXPLAIN = {
    "ela": "recompresses differently from the rest of the page",
    "noise": "has a different scan-noise level from the surrounding paper",
    "jpeg_ghost": "fits a different JPEG quality than the rest of the page",
    "jpeg_grid": "lacks the page's 8x8 JPEG block pattern",
    "copy_move": "is a pixel-identical copy of another area",
    "whiteout": "has unnaturally smooth paper next to text",
}


class VisionForensicAgent(Agent):
    name = "vision"
    phase = 2

    def run(self, ws: Workspace) -> str:
        img = ws.original
        vc = ws.cfg.vision
        results = [D.error_level_analysis(img, tuple(vc.ela_qualities))]
        noise, noise_z = D.noise_inconsistency(img, vc.noise_window)
        results.append(noise)
        results.append(D.jpeg_ghost(img, list(vc.jpeg_ghost_qualities)))
        results.append(D.jpeg_grid(img))
        cm = vc.copymove
        results.append(D.copy_move(img, cm.block, cm.stride, cm.min_pairs, cm.min_shift,
                                   noise_sigma=noise.info.get("median_noise_sigma")))
        results.append(D.whiteout(img, noise_z))
        combined = D.combine(results)

        case = ws.case
        own = {r.name: r.heat for r in results}
        own["combined"] = combined
        ws.maps.update(own)
        ws.data["vision_info"] = {r.name: r.info for r in results}
        for name, heat in own.items():
            fname = f"layer_{name}.png"
            save_heatmap(heat, ws.artifacts / fname)
            case.layers.append({"name": name, "label": LABELS[name], "file": fname, "kind": "pixel"})

        # copy-move pairs are reported as explicit evidence: both copies, with the shift
        cmr = next(r for r in results if r.name == "copy_move")
        for cl in cmr.regions:
            for which in ("box_a", "box_b"):
                case.add_evidence(Evidence(
                    id=case.next_evidence_id("V"), agent=self.name, detector="copy_move", kind="pixel",
                    message=f"Pixel-identical copy of another area ({cl['pairs']} matching blocks, shifted "
                            f"{abs(cl['shift'][1])} px horizontally and {abs(cl['shift'][0])} px vertically).",
                    score=float(min(1.0, 0.6 + cl["pairs"] / 40)), box=tuple(cl[which]),
                    data={"shift": cl["shift"], "pairs": cl["pairs"], "pair_box": cl["box_b" if which == "box_a" else "box_a"]}))

        regions = D.regions_from_heat(combined, vc.region_threshold)
        for reg in regions[:15]:
            x0, y0, x1, y1 = reg["box"]
            contrib = {r.name: float(r.heat[y0:y1, x0:x1].mean()) for r in results if r.name != "copy_move"}
            top = [k for k, v in sorted(contrib.items(), key=lambda kv: -kv[1]) if v > 0.08][:2]
            if not top:
                continue
            why = " and ".join(EXPLAIN[t] for t in top)
            case.add_evidence(Evidence(
                id=case.next_evidence_id("V"), agent=self.name, detector=top[0], kind="pixel",
                message=f"This area {why}.", score=round(reg["score"], 3), box=reg["box"],
                data={"contributions": {k: round(v, 3) for k, v in contrib.items()}, "peak": round(reg["peak"], 3)}))

        info = ws.data["vision_info"]
        skipped = [n for n, i in info.items() if "skipped" in i]
        for n in skipped:
            case.agents[self.name].warnings.append(f"{LABELS[n]}: {info[n]['skipped']}")
        n_ev = sum(1 for e in case.evidence if e.agent == self.name)
        return (f"6 detectors, {len(regions)} suspicious area(s), {len(cmr.regions)} copy-move cluster(s), "
                f"{n_ev} evidence item(s)")
