"""Shared data contract passed between agents.

Every agent writes its findings as Evidence items. Coordinates are always in
ORIGINAL image pixels, (x0, y0, x1, y1), so every layer lines up on the canvas.
"""
from __future__ import annotations

import time
import uuid
from dataclasses import asdict, dataclass, field
from typing import Any

Box = tuple[int, int, int, int]


def box_area(b: Box) -> float:
    return max(0, b[2] - b[0]) * max(0, b[3] - b[1])


def box_intersection(a: Box, b: Box) -> float:
    x0, y0 = max(a[0], b[0]), max(a[1], b[1])
    x1, y1 = min(a[2], b[2]), min(a[3], b[3])
    return max(0, x1 - x0) * max(0, y1 - y0)


def box_iou(a: Box, b: Box) -> float:
    inter = box_intersection(a, b)
    union = box_area(a) + box_area(b) - inter
    return inter / union if union > 0 else 0.0


def box_union(boxes: list[Box]) -> Box:
    return (min(b[0] for b in boxes), min(b[1] for b in boxes),
            max(b[2] for b in boxes), max(b[3] for b in boxes))


@dataclass
class Token:
    id: str
    text: str
    conf: float                      # OCR confidence 0..1
    box: Box
    line_id: int
    typo: dict[str, float] = field(default_factory=dict)      # raw typography measurements
    typo_z: dict[str, float] = field(default_factory=dict)    # robust z-scores vs line/doc peers
    typo_score: float = 0.0
    entity: str = "text"             # text | amount | date | number (set by semantic agent)
    prob: float | None = None        # fused probability (set by adjudicator)


@dataclass
class Evidence:
    id: str
    agent: str
    detector: str
    kind: str                        # pixel | typography | semantic | metadata
    message: str
    score: float                     # 0..1 strength of this single signal
    box: Box | None = None
    token_ids: list[str] = field(default_factory=list)
    data: dict[str, Any] = field(default_factory=dict)


@dataclass
class AgentRun:
    name: str
    phase: int
    status: str = "pending"          # pending | running | done | failed | skipped
    started: float | None = None
    ended: float | None = None
    warnings: list[str] = field(default_factory=list)
    error: str | None = None
    summary: str = ""

    @property
    def duration_ms(self) -> float | None:
        if self.started is None or self.ended is None:
            return None
        return round((self.ended - self.started) * 1000, 1)


@dataclass
class Region:
    id: str
    box: Box
    prob: float
    token_ids: list[str]
    evidence_ids: list[str]
    label: str


@dataclass
class Case:
    id: str
    filename: str
    created: float = field(default_factory=time.time)
    status: str = "queued"           # queued | running | done | failed
    width: int = 0
    height: int = 0
    doc_type: str = "unknown"
    pages: int = 1
    agents: dict[str, AgentRun] = field(default_factory=dict)
    tokens: list[Token] = field(default_factory=list)
    evidence: list[Evidence] = field(default_factory=list)
    checks: list[dict[str, Any]] = field(default_factory=list)   # every semantic check, pass or fail
    fields: dict[str, Any] = field(default_factory=dict)         # extracted receipt fields
    regions: list[Region] = field(default_factory=list)
    layers: list[dict[str, str]] = field(default_factory=list)   # heatmap layers saved as PNG
    verdict: dict[str, Any] = field(default_factory=dict)
    report: dict[str, Any] = field(default_factory=dict)
    error: str | None = None

    @staticmethod
    def new(filename: str) -> "Case":
        return Case(id=uuid.uuid4().hex[:12], filename=filename)

    def add_evidence(self, ev: Evidence) -> Evidence:
        self.evidence.append(ev)
        return ev

    def next_evidence_id(self, prefix: str) -> str:
        n = sum(1 for e in self.evidence if e.id.startswith(prefix)) + 1
        return f"{prefix}{n}"

    def token(self, tid: str) -> Token | None:
        for t in self.tokens:
            if t.id == tid:
                return t
        return None

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        for name, run in self.agents.items():
            d["agents"][name]["duration_ms"] = run.duration_ms
        return d
