"""HTTP API and web app server (Starlette, the framework FastAPI is built on).

    python -m inkspection.api            # then open http://127.0.0.1:8000
"""
from __future__ import annotations

import asyncio
import csv
import io
import json
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import FileResponse, JSONResponse, PlainTextResponse, Response, StreamingResponse
from starlette.routing import Mount, Route
from starlette.staticfiles import StaticFiles

from .. import __version__, storage
from ..agents.adjudicator import active_model_path, load_model
from ..bench.datasets import IMAGE_EXTS, is_synthetic, load_split
from ..config import CONFIG, ROOT, path
from ..models import Case
from ..ocr.engines import available_engines
from ..pipeline import analyse

WEB = ROOT / "web"
DATA = ROOT / "data"
MAX_UPLOAD = 25 * 1024 * 1024
SAFE = re.compile(r"^[A-Za-z0-9_.\-]+$")

_executor = ThreadPoolExecutor(max_workers=1)      # one analysis at a time keeps OCR responsive
_live: dict[str, dict] = {}                         # case id -> latest snapshot while running
_live_lock = threading.Lock()


def _snapshot(case: Case) -> None:
    with _live_lock:
        _live[case.id] = json.loads(json.dumps(case.to_dict(), default=str))


def _run(case: Case, data: bytes, source: str) -> None:
    try:
        analyse(data, case.filename, storage.case_dir(case.id), case=case, on_progress=_snapshot)
    except Exception as exc:  # last-resort guard; agents already isolate their own failures
        case.status, case.error = "failed", f"{type(exc).__name__}: {exc}"
        (storage.case_dir(case.id) / "case.json").write_text(json.dumps(case.to_dict(), default=str))
    finally:
        _snapshot(case)
        storage.upsert_case(case, source)


def _start(data: bytes, filename: str, source: str) -> Case:
    case = Case.new(filename)
    storage.upsert_case(case, source)
    _snapshot(case)
    _executor.submit(_run, case, data, source)
    return case


def _load_case(case_id: str) -> dict | None:
    if not SAFE.match(case_id):
        return None
    with _live_lock:
        if case_id in _live and _live[case_id].get("status") in ("queued", "running"):
            return _live[case_id]
    f = path("storage") / "cases" / case_id / "case.json"
    if f.exists():
        return json.loads(f.read_text(encoding="utf-8"))
    with _live_lock:
        return _live.get(case_id)


# ---------- routes ----------

async def index(request: Request):
    return FileResponse(WEB / "index.html")


async def system(request: Request):
    m = load_model(force=True)
    return JSONResponse({
        "version": __version__,
        "ocr": {"configured": CONFIG.ocr.engine, "engines": available_engines()},
        "model": None if m is None else {
            "name": m.meta.get("name"), "dataset": m.meta.get("dataset"), "synthetic": m.meta.get("synthetic", False),
            "run_id": m.meta.get("run_id"), "saved": m.meta.get("saved"),
            "thresholds": {"review": m.review_threshold, "high": m.high_threshold}},
        "llm_report": bool(CONFIG.report.llm.enabled),
    })


async def create_case(request: Request):
    form = await request.form(max_part_size=MAX_UPLOAD)
    up = form.get("file")
    if up is None or not getattr(up, "filename", None):
        return JSONResponse({"error": "Attach a file in the 'file' field."}, 400)
    name = Path(up.filename).name
    if Path(name).suffix.lower() not in IMAGE_EXTS + (".pdf", ".bmp", ".webp"):
        return JSONResponse({"error": "Use a PNG, JPEG, TIFF or PDF file."}, 400)
    data = await up.read()
    if len(data) > MAX_UPLOAD:
        return JSONResponse({"error": "File is larger than 25 MB."}, 413)
    case = _start(data, name, "upload")
    return JSONResponse({"id": case.id}, 201)


async def create_from_sample(request: Request):
    body = await request.json()
    ds, split, sid = body.get("dataset", ""), body.get("split", ""), body.get("id", "")
    if not all(SAFE.match(x or "-") for x in (ds, split, sid)) or split not in ("train", "val", "test"):
        return JSONResponse({"error": "Unknown sample."}, 400)
    sample = next((s for s in load_split(DATA / ds, split) if s.id == sid), None)
    if sample is None or not sample.path.exists():
        return JSONResponse({"error": "Sample not found."}, 404)
    case = _start(sample.path.read_bytes(), sample.path.name, f"{ds}/{split}")
    gt = {"forged": sample.forged, "boxes": sample.boxes, "entities": sample.entities, "modifications": sample.modifications}
    (storage.case_dir(case.id) / "ground_truth.json").write_text(json.dumps(gt))
    return JSONResponse({"id": case.id}, 201)


async def list_cases(request: Request):
    return JSONResponse(storage.list_cases(int(request.query_params.get("limit", 50))))


async def get_case(request: Request):
    cid = request.path_params["cid"]
    c = _load_case(cid)
    if c is None:
        return JSONResponse({"error": "Case not found."}, 404)
    c = dict(c)
    c["reviews"] = storage.reviews_for(cid)
    gt = path("storage") / "cases" / cid / "ground_truth.json"
    c["ground_truth"] = json.loads(gt.read_text()) if gt.exists() else None
    return JSONResponse(c)


async def case_events(request: Request):
    cid = request.path_params["cid"]

    async def stream():
        last = None
        for _ in range(2400):                      # ~10 minutes max
            if await request.is_disconnected():
                break
            c = _load_case(cid)
            if c is None:
                yield "event: error\ndata: {\"error\": \"not found\"}\n\n"
                break
            light = {"status": c["status"], "agents": c["agents"], "verdict": c.get("verdict"), "error": c.get("error")}
            payload = json.dumps(light)
            if payload != last:
                yield f"data: {payload}\n\n"
                last = payload
            if c["status"] in ("done", "failed"):
                yield "event: end\ndata: {}\n\n"
                break
            await asyncio.sleep(0.25)

    return StreamingResponse(stream(), media_type="text/event-stream", headers={"Cache-Control": "no-cache"})


async def case_file(request: Request):
    cid, name = request.path_params["cid"], request.path_params["name"]
    if not SAFE.match(cid) or not SAFE.match(name):
        return Response(status_code=404)
    f = path("storage") / "cases" / cid / name
    return FileResponse(f) if f.exists() else Response(status_code=404)


async def review_case(request: Request):
    cid = request.path_params["cid"]
    if _load_case(cid) is None:
        return JSONResponse({"error": "Case not found."}, 404)
    body = await request.json()
    try:
        row = storage.add_review(cid, str(body.get("reviewer", "")), str(body.get("decision", "")), str(body.get("note", "")))
    except ValueError as exc:
        return JSONResponse({"error": str(exc)}, 400)
    return JSONResponse(row, 201)


async def review_queue(request: Request):
    cases = storage.list_cases(500)
    pending = [c for c in cases if c["status"] == "done" and c["tier"] in ("review", "high") and not c["review"]]
    pending.sort(key=lambda c: (c["tier"] != "high", -(c["score"] or 0)))
    return JSONResponse({"pending": pending, "decided": storage.all_reviews()[:200]})


async def reviews_csv(request: Request):
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow(["case_id", "filename", "tier", "score", "decision", "reviewer", "note", "decided_at"])
    for r in storage.all_reviews():
        w.writerow([r["case_id"], r["filename"], r["tier"], r["score"], r["decision"], r["reviewer"], r["note"],
                    time.strftime("%Y-%m-%d %H:%M", time.localtime(r["created"]))])
    return PlainTextResponse(buf.getvalue(), media_type="text/csv",
                             headers={"Content-Disposition": "attachment; filename=inkspection_reviews.csv"})


def _runs() -> list[Path]:
    root = path("results")
    return sorted([p for p in root.iterdir() if (p / "results.json").exists()], reverse=True)


async def list_benchmarks(request: Request):
    out = []
    for p in _runs():
        r = json.loads((p / "results.json").read_text(encoding="utf-8"))
        out.append({"run_id": r["run_id"], "created": r["created"], "synthetic": r["synthetic"],
                    "dataset": r["dataset"]["name"], "model_activated": r.get("model_activated")})
    return JSONResponse(out)


async def get_benchmark(request: Request):
    rid = request.path_params["rid"]
    f = path("results") / rid / "results.json"
    if not SAFE.match(rid) or not f.exists():
        return JSONResponse({"error": "Run not found."}, 404)
    return Response(f.read_bytes(), media_type="application/json")


async def benchmark_file(request: Request):
    rid, name = request.path_params["rid"], request.path_params["name"]
    if not SAFE.match(rid) or name not in ("tables.tex", "metrics.csv"):
        return Response(status_code=404)
    f = path("results") / rid / name
    return FileResponse(f, filename=f"{rid}_{name}") if f.exists() else Response(status_code=404)


async def list_datasets(request: Request):
    out = []
    if DATA.exists():
        for d in sorted(DATA.iterdir()):
            if d.is_dir() and any((d / f"{s}.txt").exists() for s in ("train", "val", "test")):
                out.append({"name": d.name, "synthetic": is_synthetic(d)})
    return JSONResponse(out)


async def list_samples(request: Request):
    ds, split = request.path_params["ds"], request.path_params["split"]
    if not SAFE.match(ds) or split not in ("train", "val", "test"):
        return JSONResponse({"error": "Unknown dataset."}, 400)
    try:
        samples = load_split(DATA / ds, split)
    except FileNotFoundError:
        return JSONResponse({"error": "Dataset not found."}, 404)
    limit = int(request.query_params.get("limit", 60))
    return JSONResponse([{"id": s.id, "forged": s.forged, "modifications": s.modifications,
                          "entities": s.entities, "artifacts": s.artifacts} for s in samples[:limit]])


async def sample_image(request: Request):
    ds, split, sid = (request.path_params[k] for k in ("ds", "split", "sid"))
    if not all(SAFE.match(x) for x in (ds, split, sid)) or split not in ("train", "val", "test"):
        return Response(status_code=404)
    folder = DATA / ds / split
    src = next((p for p in folder.glob(sid + ".*") if p.suffix.lower() in IMAGE_EXTS), None)
    if src is None:
        return Response(status_code=404)
    thumbs = path("storage") / "thumbs" / ds / split
    thumbs.mkdir(parents=True, exist_ok=True)
    t = thumbs / f"{sid}.jpg"
    if not t.exists():
        img = cv2.imread(str(src))
        h, w = img.shape[:2]
        s = 320 / w
        cv2.imwrite(str(t), cv2.resize(img, (320, int(h * s)), interpolation=cv2.INTER_AREA), [cv2.IMWRITE_JPEG_QUALITY, 82])
    return FileResponse(t, headers={"Cache-Control": "max-age=86400"})


routes = [
    Route("/", index),
    Route("/api/system", system),
    Route("/api/cases", list_cases, methods=["GET"]),
    Route("/api/cases", create_case, methods=["POST"]),
    Route("/api/cases/from-sample", create_from_sample, methods=["POST"]),
    Route("/api/cases/{cid}", get_case),
    Route("/api/cases/{cid}/events", case_events),
    Route("/api/cases/{cid}/files/{name}", case_file),
    Route("/api/cases/{cid}/review", review_case, methods=["POST"]),
    Route("/api/review-queue", review_queue),
    Route("/api/reviews.csv", reviews_csv),
    Route("/api/benchmarks", list_benchmarks),
    Route("/api/benchmarks/{rid}", get_benchmark),
    Route("/api/benchmarks/{rid}/{name}", benchmark_file),
    Route("/api/datasets", list_datasets),
    Route("/api/datasets/{ds}/{split}", list_samples),
    Route("/api/datasets/{ds}/{split}/{sid}/thumb", sample_image),
    Mount("/static", StaticFiles(directory=str(WEB)), name="static"),
]


def create_app() -> Starlette:
    storage.init()
    return Starlette(routes=routes)


app = create_app()
