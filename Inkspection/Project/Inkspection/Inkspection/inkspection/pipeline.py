"""Runs the four phases. Phase 2's two agents run concurrently in threads
(OpenCV, NumPy and the OCR engines release the GIL for their heavy work)."""
from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Callable

import cv2

from .agents.adjudicator import AdjudicatorAgent
from .agents.base import Workspace
from .agents.ocr_layout import OcrLayoutAgent
from .agents.orchestrator import OrchestratorAgent
from .agents.semantic import SemanticLogicAgent
from .agents.vision import VisionForensicAgent
from .config import CONFIG, Cfg
from .models import AgentRun, Case


def analyse(data: bytes, filename: str, artifacts: Path, case: Case | None = None, cfg: Cfg = CONFIG,
            on_progress: Callable[[Case], None] | None = None, model="active",
            stop_before_adjudicator: bool = False) -> Workspace:
    case = case or Case.new(filename)
    artifacts.mkdir(parents=True, exist_ok=True)
    for name, phase in (("orchestrator", 1), ("vision", 2), ("ocr", 2), ("semantic", 3), ("adjudicator", 4)):
        case.agents.setdefault(name, AgentRun(name, phase))
    ws = Workspace(case=case, cfg=cfg, artifacts=artifacts, on_progress=on_progress)
    case.status = "running"
    ws.notify()

    if not OrchestratorAgent(data, filename).execute(ws):
        case.status, case.error = "failed", case.agents["orchestrator"].error
        for n in ("vision", "ocr", "semantic", "adjudicator"):
            case.agents[n].status = "skipped"
        ws.notify()
        return ws
    cv2.imwrite(str(artifacts / "original.png"), cv2.cvtColor(ws.original, cv2.COLOR_RGB2BGR))

    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(VisionForensicAgent().execute, ws), pool.submit(OcrLayoutAgent().execute, ws)]
        [f.result() for f in futures]

    if case.agents["ocr"].status == "done":
        SemanticLogicAgent().execute(ws)
    else:
        case.agents["semantic"].status = "skipped"
        case.agents["semantic"].warnings.append("Skipped because OCR failed.")
    if stop_before_adjudicator:
        return ws
    AdjudicatorAgent(model).execute(ws)
    case.status = "done" if case.agents["adjudicator"].status == "done" else "failed"
    if case.status == "failed":
        case.error = case.agents["adjudicator"].error
    (artifacts / "case.json").write_text(json.dumps(case.to_dict(), indent=1, default=str), encoding="utf-8")
    ws.notify()
    return ws


def analyse_file(path: str | Path, artifacts: Path, **kw) -> Workspace:
    path = Path(path)
    return analyse(path.read_bytes(), path.name, artifacts, **kw)
