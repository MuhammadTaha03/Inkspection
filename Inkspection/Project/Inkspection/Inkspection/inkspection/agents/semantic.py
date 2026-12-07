"""Phase 3: extracts receipt fields from the OCR words and checks that they agree."""
from __future__ import annotations

from ..models import Evidence, box_union
from ..semantic.checks import run_checks
from ..semantic.extract import extract
from .base import Agent, Workspace


class SemanticLogicAgent(Agent):
    name = "semantic"
    phase = 3

    def run(self, ws: Workspace) -> str:
        case = ws.case
        if not case.tokens:
            raise RuntimeError("No OCR words available (the OCR agent failed or found no text).")
        ex = extract(case.tokens)
        if ex.doc_type != "unknown":
            case.doc_type = ex.doc_type
        checks = run_checks(ex, ws.cfg)
        min_conf = ws.cfg.ocr.min_confidence
        tok = {t.id: t for t in case.tokens}
        for c in checks:
            c.misread_risk = any(tok[i].conf < min_conf for i in c.token_ids if i in tok)
        case.checks = [c.__dict__ for c in checks]
        case.fields = {
            name: [{"value": f.value, "token": f.token.id, "text": f.token.text} for f in fs]
            for name, fs in ex.fields.items()
        }
        case.fields["items"] = [{"amount": it.amount.value, "token": it.amount.token.id, "qty": it.qty, "unit": it.unit}
                                for it in ex.items]
        case.fields["dates"] = [{"text": d.text, "valid": d.value is not None,
                                 "value": d.value.isoformat() if d.value else None} for d in ex.dates]

        failed = [c for c in checks if c.status == "fail"]
        for c in failed:
            boxes = [tok[i].box for i in c.token_ids if i in tok]
            score = 0.35 if c.misread_risk else 0.8
            msg = c.message + (" (one of these words was read with low confidence, so this may be an OCR misread)"
                               if c.misread_risk else "")
            case.add_evidence(Evidence(
                id=case.next_evidence_id("S"), agent=self.name, detector=c.id, kind="semantic",
                message=f"{c.name}: {msg}.", score=score, box=box_union(boxes) if boxes else None,
                token_ids=list(c.token_ids), data={"expected": c.expected, "found": c.found, "misread_risk": c.misread_risk}))
        ws.data["extraction"] = ex
        applicable = [c for c in checks if c.status != "n/a"]
        return (f"{case.doc_type}: {len(ex.items)} item(s), fields {', '.join(sorted(ex.fields)) or 'none'}; "
                f"{len(applicable)} check(s) run, {len(failed)} failed")
