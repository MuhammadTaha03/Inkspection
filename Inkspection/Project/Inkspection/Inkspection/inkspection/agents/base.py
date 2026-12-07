"""Agent base class and the shared workspace.

The Case (models.py) is the serialisable record shown to users. The Workspace holds
the heavy in-memory objects agents pass to each other: pixel arrays, heatmaps and the
OCR-normalised image. Each agent reads from the workspace and writes only its own keys.
"""
from __future__ import annotations

import time
import traceback
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import numpy as np

from ..config import Cfg
from ..models import AgentRun, Case


@dataclass
class Workspace:
    case: Case
    cfg: Cfg
    artifacts: Path                                   # folder for this case's files
    original: np.ndarray | None = None                # RGB, untouched
    normalized: Any = None                            # imaging.Normalized
    maps: dict[str, np.ndarray] = field(default_factory=dict)   # name -> heatmap (original coords)
    data: dict[str, Any] = field(default_factory=dict)          # agent outputs not shown to users
    on_progress: Callable[[Case], None] | None = None

    def notify(self) -> None:
        if self.on_progress:
            try:
                self.on_progress(self.case)
            except Exception:
                pass


class Agent:
    name = "agent"
    phase = 0

    def run(self, ws: Workspace) -> str:
        """Do the work; return a one-line summary for the timeline."""
        raise NotImplementedError

    def execute(self, ws: Workspace) -> bool:
        """Runs the agent with timing and failure isolation. Returns True on success."""
        rec = ws.case.agents.setdefault(self.name, AgentRun(self.name, self.phase))
        rec.status, rec.started = "running", time.time()
        ws.notify()
        try:
            rec.summary = self.run(ws) or ""
            rec.status = "done"
            return True
        except Exception as exc:  # one failing agent degrades the case instead of crashing it
            rec.status = "failed"
            rec.error = f"{type(exc).__name__}: {exc}"
            ws.data.setdefault("tracebacks", {})[self.name] = traceback.format_exc()
            return False
        finally:
            rec.ended = time.time()
            ws.notify()


def clip01(x: float) -> float:
    return float(min(1.0, max(0.0, x)))
