"""Phase 1: load, keep the original untouched, build the OCR-only normalised copy,
identify the document type, and record metadata evidence."""
from __future__ import annotations

from ..imaging import load_document, normalize_for_ocr
from ..models import Evidence
from .base import Agent, Workspace


class OrchestratorAgent(Agent):
    name = "orchestrator"
    phase = 1

    def __init__(self, data: bytes, filename: str):
        self.data = data
        self.filename = filename

    def run(self, ws: Workspace) -> str:
        doc = load_document(self.data, self.filename)
        case = ws.case
        case.pages = len(doc.pages)
        ws.original = doc.pages[0]                      # page 1 is analysed; multi-page is noted
        case.height, case.width = ws.original.shape[:2]
        ws.data["source_format"] = doc.source_format
        ws.data["metadata"] = doc.metadata
        oc = ws.cfg.orchestrator
        ws.normalized = normalize_for_ocr(ws.original, oc.deskew_max_degrees, ws.cfg.ocr.upscale_min_short_side)

        aspect = case.height / max(1, case.width)
        case.doc_type = "receipt" if aspect > 1.6 else "document"   # refined later from the text

        notes = []
        if case.pages > 1:
            notes.append(f"{case.pages} pages; page 1 analysed")
            case.agents[self.name].warnings.append(f"Only page 1 of {case.pages} is analysed in this version.")
        md = doc.metadata
        if md.get("incremental_updates", 0) > 0:
            case.add_evidence(Evidence(
                id=case.next_evidence_id("M"), agent=self.name, detector="pdf_structure", kind="metadata",
                message=f"The PDF was saved {md['incremental_updates']} more time(s) after it was created (incremental updates).",
                score=0.35, data={"incremental_updates": md["incremental_updates"]}))
        if md.get("modDate") and md.get("creationDate") and md["modDate"] != md["creationDate"]:
            case.add_evidence(Evidence(
                id=case.next_evidence_id("M"), agent=self.name, detector="pdf_dates", kind="metadata",
                message="The PDF's modification date differs from its creation date.",
                score=0.2, data={"created": md["creationDate"], "modified": md["modDate"]}))
        n = ws.normalized
        return (f"{doc.source_format.upper()} {case.width}x{case.height}, {case.doc_type}; "
                f"OCR copy deskewed {n.angle:+.1f}°, scaled x{n.scale:.2f}" + (f"; {'; '.join(notes)}" if notes else ""))
