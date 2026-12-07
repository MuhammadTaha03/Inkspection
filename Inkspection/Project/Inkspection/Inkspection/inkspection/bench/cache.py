"""Runs agents 1-3 on every dataset image once and caches what the Adjudicator and the
baselines need. Every system in the comparison is then scored from the SAME agent outputs,
so differences come from how evidence is combined, not from different preprocessing."""
from __future__ import annotations

import hashlib
import os
import pickle
import shutil
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

from .. import __version__
from ..config import CONFIG, ROOT
from ..fusion.features import page_stats, token_features
from ..models import box_area, box_intersection
from .datasets import Sample


def token_labels(case, gt_boxes) -> np.ndarray:
    y = np.zeros(len(case.tokens), dtype=np.int8)
    for i, t in enumerate(case.tokens):
        a = box_area(t.box) or 1
        for g in gt_boxes:
            inter = box_intersection(t.box, g)
            if inter / a >= 0.5 or inter / (box_area(g) or 1) >= 0.5:
                y[i] = 1
                break
    return y


def _config_fingerprint() -> str:
    raw = (ROOT / "config.yaml").read_bytes() + __version__.encode()
    return hashlib.sha1(raw).hexdigest()[:10]


def process(sample: Sample, cache_dir: str) -> dict:
    os.environ.setdefault("OMP_THREAD_LIMIT", "1")
    from ..pipeline import analyse   # imported in the worker process
    out = Path(cache_dir) / f"{sample.split}__{sample.id}.pkl"
    if out.exists():
        try:
            with open(out, "rb") as fh:
                rec = pickle.load(fh)
            if rec.get("fingerprint") == _config_fingerprint():
                return rec
        except Exception:
            pass
    tmp = Path(cache_dir) / "_tmp" / sample.id
    t0 = time.time()
    rec = {"id": sample.id, "split": sample.split, "forged": sample.forged, "gt_boxes": sample.boxes,
           "entities": sample.entities, "modifications": sample.modifications, "artifacts": sample.artifacts,
           "path": str(sample.path), "fingerprint": _config_fingerprint()}
    try:
        ws = analyse(sample.path.read_bytes(), sample.path.name, tmp, stop_before_adjudicator=True)
        case = ws.case
        rec["case"] = case
        rec["X"] = token_features(case, ws.maps)
        rec["y"] = token_labels(case, sample.boxes)
        rec["stats"] = page_stats(ws.maps)
        rec["agent_ms"] = {n: a.duration_ms for n, a in case.agents.items() if a.duration_ms is not None}
        rec["failed_agents"] = [n for n, a in case.agents.items() if a.status == "failed"]
    except Exception as exc:
        rec["error"] = f"{type(exc).__name__}: {exc}"
    rec["seconds"] = round(time.time() - t0, 2)
    shutil.rmtree(tmp, ignore_errors=True)
    with open(out, "wb") as fh:
        pickle.dump(rec, fh)
    return rec


def build_cache(samples: list[Sample], cache_dir: Path, workers: int | None = None, log=print) -> list[dict]:
    cache_dir.mkdir(parents=True, exist_ok=True)
    workers = workers or max(1, (os.cpu_count() or 2))
    recs: list[dict] = []
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futs = {pool.submit(process, s, str(cache_dir)): s for s in samples}
        for i, f in enumerate(as_completed(futs), 1):
            rec = f.result()
            recs.append(rec)
            if i % 10 == 0 or i == len(samples):
                rate = i / max(1e-6, time.time() - t0)
                log(f"  analysed {i}/{len(samples)} ({rate:.1f} docs/s, ~{(len(samples) - i) / max(rate, 1e-6) / 60:.1f} min left)")
    order = {(s.split, s.id): k for k, s in enumerate(samples)}
    recs.sort(key=lambda r: order[(r["split"], r["id"])])
    shutil.rmtree(cache_dir / "_tmp", ignore_errors=True)
    return recs
