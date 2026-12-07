"""Benchmark: runs the agents over a dataset, trains Inkspection and the trained baselines,
and evaluates every system on the TEST split with identical data and metrics.

    python -m inkspection.bench.run --data data/findit
    python -m inkspection.bench.run --data data/synthetic        # development only

Thresholds and calibration are fitted on the validation split; the test split is touched
only once, for reporting. The trained Inkspection model becomes the app's active model
unless --no-activate is given.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import shutil
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

from .. import __version__
from ..config import CONFIG, path
from . import metrics as M
from .cache import build_cache
from .datasets import describe, is_synthetic, load_split
from .latex import write_tables
from .systems import build_systems, ok


def _clean(o):
    if isinstance(o, dict):
        return {k: _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, (np.floating, float)):
        return None if math.isnan(float(o)) else round(float(o), 5)
    if isinstance(o, np.integer):
        return int(o)
    return o


def evaluate(systems, test, cfg, log=print) -> dict:
    recs = ok(test)
    failed = [r["id"] for r in test if "error" in r]
    y = np.array([int(r["forged"]) for r in recs])
    tok_y = [r["y"] for r in recs]
    B = cfg.benchmark.bootstrap_samples
    out_systems, correct, scored = [], {}, {}
    for s in systems:
        sc = s.score(recs)
        scored[s.key] = sc
        dm = M.doc_metrics(sc.doc, y, s.doc_threshold)
        correct[s.key] = (sc.doc >= s.doc_threshold) == (y == 1)
        n = len(y)
        ci = {
            "f1": M.bootstrap_ci(lambda i: M.doc_metrics(sc.doc[i], y[i], s.doc_threshold)["f1"], n, B, cfg.seed),
            "pr_auc": M.bootstrap_ci(lambda i: M.doc_metrics(sc.doc[i], y[i], s.doc_threshold)["pr_auc"], n, B, cfg.seed),
            "roc_auc": M.bootstrap_ci(lambda i: M.doc_metrics(sc.doc[i], y[i], s.doc_threshold)["roc_auc"], n, B, cfg.seed),
            "review_share": M.bootstrap_ci(lambda i: M.workload(sc.doc[i], y[i], s.review_threshold)["review_share"], n, B, cfg.seed),
        }
        tok = M.token_prf(sc.tokens, tok_y, s.token_threshold)
        ci["token_f1"] = M.bootstrap_ci(
            lambda i: M.token_prf([sc.tokens[k] for k in i], [tok_y[k] for k in i], s.token_threshold)["f1"], n, min(B, 300), cfg.seed)
        out_systems.append({
            "key": s.key, "label": s.label, "description": s.description, "kind": s.kind,
            "thresholds": {"doc": s.doc_threshold, "review": s.review_threshold, "token": s.token_threshold, "fpr10": s.fpr_threshold},
            "metrics": {
                "doc": dm, "ci": ci, "workload": M.workload(sc.doc, y, s.review_threshold),
                "ece": M.ece(sc.doc, y) if s.kind != "baseline" or s.key == "vision_only" else None,
                "token": tok,
                "box": {str(iou): M.box_f1(recs, sc.tokens, s.token_threshold, iou) for iou in cfg.benchmark.iou_thresholds},
            },
            "pr_curve": M.pr_curve(sc.doc, y),
        })
        log(f"  {s.label:28s} F1 {dm['f1']:.3f}  PR-AUC {dm['pr_auc']:.3f}  review@95%rec {out_systems[-1]['metrics']['workload']['review_share']:.3f}  word F1 {tok['f1']:.3f}")

    baselines = [s for s in out_systems if s["kind"] == "baseline"]
    best_base = max(baselines, key=lambda s: s["metrics"]["doc"]["pr_auc"] or 0)
    mc = M.mcnemar(correct["inkspection"], correct[best_base["key"]])
    mc.update({"ours": "inkspection", "versus": best_base["key"]})

    # catch matrix and galleries at an equal false-alarm rate: each system's threshold flags
    # 10% of genuine VALIDATION documents, so a detector cannot look good by flagging everything
    flagged = {s.key: scored[s.key].doc > s.fpr_threshold for s in systems}
    main = [s.key for s in systems if s.kind in ("baseline", "ours")]
    by_mod, by_ent = defaultdict(lambda: defaultdict(int)), defaultdict(lambda: defaultdict(int))
    for i, r in enumerate(recs):
        if not r["forged"]:
            k = "genuine: false alarms"
            by_mod[k]["_n"] += 1
            for key in main:
                by_mod[k][key] += int(flagged[key][i])
            continue
        for group, keys in ((by_mod, set(r["modifications"]) or {"unspecified"}), (by_ent, set(r["entities"]) or {"unspecified"})):
            for k in keys:
                group[k]["_n"] += 1
                for key in main:
                    group[k][key] += int(flagged[key][i])

    def table(g):
        return {k: {"n": v["_n"], "rates": {key: v[key] / v["_n"] for key in main}}
                for k, v in sorted(g.items(), key=lambda kv: (kv[0].startswith("genuine"), kv[0]))}

    base_keys = [s["key"] for s in baselines]
    galleries = {"only_ours": [], "all_missed": [], "baseline_only": [], "ours_false_positives": []}
    for i, r in enumerate(recs):
        if r["forged"]:
            ours, bases = flagged["inkspection"][i], [k for k in base_keys if flagged[k][i]]
            if ours and not bases:
                galleries["only_ours"].append(r["id"])
            if not ours and not bases:
                galleries["all_missed"].append(r["id"])
            if not ours and bases:
                galleries["baseline_only"].append({"id": r["id"], "caught_by": bases})
        elif flagged["inkspection"][i]:
            galleries["ours_false_positives"].append(r["id"])
    docs = {r["id"]: {"path": r["path"], "split": r["split"], "forged": bool(r["forged"]),
                      "modifications": r["modifications"], "entities": r["entities"], "artifacts": r["artifacts"],
                      "scores": {k: float(scored[k].doc[i]) for k in main}} for i, r in enumerate(recs)}
    lat = defaultdict(list)
    for r in recs:
        for a, ms in r.get("agent_ms", {}).items():
            lat[a].append(ms)
    return {
        "systems": out_systems, "mcnemar": mc,
        "catch_matrix": {"by_modification": table(by_mod), "by_entity": table(by_ent)},
        "galleries": galleries, "docs": docs,
        "latency_ms": {a: float(np.mean(v)) for a, v in lat.items()},
        "test_failures": failed,
    }


def main(argv=None) -> Path:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True, help="dataset folder (Find It Again! layout)")
    ap.add_argument("--workers", type=int, default=None, help="parallel processes for analysis (default: CPU count)")
    ap.add_argument("--limit", type=int, default=None, help="use only the first N images per split (quick check)")
    ap.add_argument("--no-activate", action="store_true", help="do not make the trained model the app's active model")
    a = ap.parse_args(argv)
    cfg = CONFIG
    root = Path(a.data)
    synthetic = is_synthetic(root)
    info = describe(root)
    print(json.dumps(info["splits"], indent=1))
    splits = {s: load_split(root, s) for s in ("train", "val", "test")}
    if a.limit:
        splits = {k: v[:a.limit] for k, v in splits.items()}
    skipped = {}
    for k, v in list(splits.items()):
        missing = [s for s in v if not s.path.exists()]
        if missing:
            print(f"WARNING: skipping {len(missing)} image(s) listed in {k}.txt but not found: {[s.id for s in missing][:5]}")
            skipped[k] = [s.id for s in missing]
            splits[k] = [s for s in v if s.path.exists()]
    no_boxes = sum(1 for v in splits.values() for s in v if s.forged and not s.boxes)
    if no_boxes:
        print(f"WARNING: {no_boxes} forged image(s) have no forgery boxes; word and box localisation metrics will be "
              "unreliable. Run scripts/verify_dataset.py to see why.")

    run_id = time.strftime("%Y%m%d-%H%M%S") + ("-synthetic" if synthetic else "")
    cache_dir = path("cache") / root.name
    t0 = time.time()
    recs = {}
    for split, samples in splits.items():
        print(f"[{split}] analysing {len(samples)} images")
        recs[split] = build_cache(samples, cache_dir, a.workers)
    print("fitting systems on train, choosing thresholds on val")
    systems = build_systems(recs["train"], recs["val"], cfg)
    print("evaluating on test")
    res = evaluate(systems, recs["test"], cfg)

    out = path("results") / run_id
    out.mkdir(parents=True, exist_ok=True)
    ours = next(s for s in systems if s.key == "inkspection")
    ours.model.meta.update({"name": f"Inkspection fusion ({root.name}, run {run_id})", "dataset": root.name,
                            "synthetic": synthetic, "run_id": run_id})
    ours.model.save(out / "model.pkl")
    activated = False
    if not a.no_activate:
        shutil.copy(out / "model.pkl", path("models") / "fusion.pkl")
        activated = True
    result = {
        "run_id": run_id, "created": time.strftime("%Y-%m-%d %H:%M"), "code_version": __version__,
        "synthetic": synthetic, "dataset": {"name": root.name, "root": str(root), "splits": info["splits"]},
        "settings": {"target_recall": cfg.adjudicator.target_recall, "bootstrap_samples": cfg.benchmark.bootstrap_samples,
                     "ocr_engine": cfg.ocr.engine, "seed": cfg.seed},
        "model_activated": activated, "duration_minutes": round((time.time() - t0) / 60, 1),
        "train_failures": [r["id"] for r in recs["train"] if "error" in r],
        "skipped_missing_images": skipped,
        **res,
    }
    result = _clean(result)
    (out / "results.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
    with open(out / "metrics.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["system", "kind", "accuracy", "precision", "recall", "f1", "pr_auc", "roc_auc",
                    "review_share_at_95_recall", "achieved_recall", "word_f1", "box_f1_iou0.5", "ece"])
        for s in result["systems"]:
            m = s["metrics"]
            w.writerow([s["label"], s["kind"], m["doc"]["accuracy"], m["doc"]["precision"], m["doc"]["recall"], m["doc"]["f1"],
                        m["doc"]["pr_auc"], m["doc"]["roc_auc"], m["workload"]["review_share"], m["workload"]["achieved_recall"],
                        m["token"]["f1"], m["box"]["0.5"]["f1"], m["ece"]])
    write_tables(result, out / "tables.tex")
    print(f"\nResults: {out}")
    if synthetic:
        print("NOTE: this run used SYNTHETIC data. Use it to check the pipeline, never as research results.")
    return out


if __name__ == "__main__":
    main()
