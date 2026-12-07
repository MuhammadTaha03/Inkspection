"""Dataset loader for Find It Again! (ICDAR 2023) and the synthetic look-alike.

Expected layout (as distributed):
    <root>/train/  <root>/val/  <root>/test/      images (+ .txt transcriptions)
    <root>/train.txt  <root>/val.txt  <root>/test.txt   CSV: one row per image with the
        forged flag and the forgery annotations (VIA-style dict, Python repr or JSON).

The list files are parsed defensively because column names differ between copies of
the dataset; `python scripts/verify_dataset.py <root>` prints what was understood.
"""
from __future__ import annotations

import ast
import csv
import json
import re
from dataclasses import dataclass, field
from pathlib import Path

IMAGE_EXTS = (".png", ".jpg", ".jpeg", ".tif", ".tiff")


@dataclass
class Sample:
    id: str
    path: Path
    split: str
    forged: bool
    boxes: list[tuple[int, int, int, int]] = field(default_factory=list)      # modified areas only
    entities: list[str] = field(default_factory=list)
    modifications: list[str] = field(default_factory=list)
    software: str | None = None
    artifacts: list[str] = field(default_factory=list)


def _parse_annotation(text) -> dict | None:
    """Parses one annotation cell. Copies of the dataset store it as a Python dict repr,
    as JSON, as JSON wrapped in an extra layer of quotes, or as a bare list of regions."""
    if text is None:
        return None
    t = str(text).strip()
    for _ in range(4):                       # unwrap up to a few layers of string encoding
        if not t or t.lower() in ("0", "nan", "none", "{}", "[]"):
            return None
        if t[0] == '"' and t[-1] == '"' and '""' in t:      # CSV-escaped quotes left in the cell
            t = t[1:-1].replace('""', '"').strip()
            continue
        value = None
        for parser in (json.loads, ast.literal_eval):
            try:
                value = parser(t)
                break
            except Exception:
                continue
        if value is None and t[0] in "\"'" and t[-1] == t[0]:
            t = t[1:-1].strip().replace('""', '"')
            continue
        if isinstance(value, str):
            t = value.strip()
            continue
        if isinstance(value, dict):
            return value
        if isinstance(value, list):
            return {"regions": value}
        break
    return _regex_annotation(t) if "shape_attributes" in t or "width" in t else None


_NUM = r"['\"]?\s*:\s*['\"]?(-?\d+(?:\.\d+)?)"


def _regex_annotation(t: str) -> dict | None:
    """Last resort for cells that no parser accepts: pull each rectangle and its attributes
    out of the text directly."""
    chunks = re.split(r"['\"]?shape_attributes['\"]?", t)[1:] or [t]
    regions = []
    for ch in chunks:
        vals = {}
        for k in ("x", "y", "width", "height"):
            m = re.search(rf"['\"]{k}{_NUM}", ch)
            if m:
                vals[k] = float(m.group(1))
        if len(vals) < 4:
            continue
        attrs = {}
        m = re.search(r"['\"]Original area['\"]\s*:\s*['\"](\w+)", ch)
        if m:
            attrs["Original area"] = m.group(1)
        m = re.search(r"['\"]Entity type['\"]\s*:\s*['\"]([^'\"]+)", ch)
        if m:
            attrs["Entity type"] = m.group(1)
        m = re.search(r"['\"]Modified area['\"]\s*:\s*\{([^}]*)\}", ch)
        if m:
            attrs["Modified area"] = {k: True for k in re.findall(r"['\"](\w+)['\"]\s*:\s*(?:True|true|1)", m.group(1))}
        regions.append({"shape_attributes": {"name": "rect", **vals}, "region_attributes": attrs})
    return {"regions": regions} if regions else None


def _maybe(v):
    """Some exports JSON-encode nested objects as strings."""
    if isinstance(v, str) and v.strip()[:1] in "{[":
        for parser in (json.loads, ast.literal_eval):
            try:
                return parser(v)
            except Exception:
                continue
    return v


def _regions(ann: dict) -> list[dict]:
    regs = _maybe(ann.get("regions", []))
    if isinstance(regs, dict):           # some VIA exports use {"0": {...}, "1": {...}}
        regs = list(regs.values())
    out = []
    for r in regs or []:
        r = _maybe(r)
        if isinstance(r, dict):
            r = dict(r)
            r["shape_attributes"] = _maybe(r.get("shape_attributes", {})) or {}
            r["region_attributes"] = _maybe(r.get("region_attributes", {})) or {}
            out.append(r)
    return out


def _box(shape: dict) -> tuple[int, int, int, int] | None:
    try:
        if "width" in shape and "x" in shape:
            x, y, w, h = (int(round(float(shape[k]))) for k in ("x", "y", "width", "height"))
            return (x, y, x + w, y + h)
        if "all_points_x" in shape:
            xs, ys = shape["all_points_x"], shape["all_points_y"]
            return (int(min(xs)), int(min(ys)), int(max(xs)), int(max(ys)))
    except (TypeError, ValueError):
        return None
    return None


def _truthy(v) -> bool | None:
    s = str(v).strip().lower()
    if s in ("1", "true", "yes", "forged", "1.0"):
        return True
    if s in ("0", "false", "no", "genuine", "0.0", ""):
        return False
    return None


def _find_image(root: Path, split: str, img: str) -> Path:
    """The listed file, the same name with another extension, or the same file in another split folder."""
    stem = Path(img).stem
    for folder in [root / split] + [root / s for s in ("train", "val", "test") if s != split] + [root]:
        p = folder / Path(img).name
        if p.exists():
            return p
        if folder.exists():
            alt = next((q for q in folder.glob(stem + ".*") if q.suffix.lower() in IMAGE_EXTS), None)
            if alt is not None:
                return alt
    return root / split / Path(img).name


def raw_annotation_example(root: str | Path, split: str = "train") -> str | None:
    """The raw text of the first forged row's annotation cell (for diagnosing format problems)."""
    root = Path(root)
    csv.field_size_limit(min(2 ** 31 - 1, 10 ** 9))
    with open(root / f"{split}.txt", newline="", encoding="utf-8-sig") as fh:
        rows = list(csv.reader(fh))
    header = [h.strip().lower() for h in rows[0]]
    fc = next((i for i, h in enumerate(header) if h.startswith("forged") and "annot" not in h), None)
    ac = next((i for i, h in enumerate(header) if "annotation" in h and "forg" in h), None)
    for row in rows[1:]:
        if fc is not None and fc < len(row) and _truthy(row[fc]):
            return ",".join(row[ac:]) if ac is not None else ",".join(row)
    return None


def load_split(root: str | Path, split: str) -> list[Sample]:
    root = Path(root)
    list_file = root / f"{split}.txt"
    if not list_file.exists():
        raise FileNotFoundError(f"{list_file} not found")
    csv.field_size_limit(min(2 ** 31 - 1, 10 ** 9))   # annotation cells can be long
    with open(list_file, newline="", encoding="utf-8-sig") as fh:
        sample_text = fh.read(4096)
        fh.seek(0)
        try:
            dialect = csv.Sniffer().sniff(sample_text, delimiters=",;\t")
        except csv.Error:
            dialect = csv.excel
        rows = list(csv.reader(fh, dialect))
    header = [h.strip().lower() for h in rows[0]]
    has_header = not any(h.endswith(IMAGE_EXTS) for h in header)
    body = rows[1:] if has_header else rows
    forged_col = next((i for i, h in enumerate(header) if h == "forged" or (h.startswith("forged") and "annot" not in h)), None) if has_header else None
    ann_col = next((i for i, h in enumerate(header) if "annotation" in h and "forg" in h), None) if has_header else None
    art_col = next((i for i, h in enumerate(header) if h == "artifacts"), None) if has_header else None

    out = []
    for row in body:
        if not row:
            continue
        img = next((c.strip() for c in row if c.strip().lower().endswith(IMAGE_EXTS)), None)
        if img is None:
            continue
        path = _find_image(root, split, img)
        cell = None
        if ann_col is not None and ann_col < len(row):
            # if the annotation was written without quoting, the CSV reader splits it at its commas
            cell = ",".join(row[ann_col:]) if len(row) > len(header) else row[ann_col]
        ann = _parse_annotation(cell)
        if ann is None:
            ann = next((a for a in (_parse_annotation(c) for c in row) if a), None)
        forged = _truthy(row[forged_col]) if forged_col is not None and forged_col < len(row) else None
        if forged is None:
            forged = bool(ann and _regions(ann))
        s = Sample(id=Path(img).stem, path=path, split=split, forged=bool(forged))
        if ann:
            s.software = (ann.get("file_attributes") or {}).get("Software used")
            for reg in _regions(ann):
                attrs = reg.get("region_attributes", {}) or {}
                if str(attrs.get("Original area", "no")).strip().lower() == "yes":
                    continue       # the source of a copy, not a modification
                b = _box(reg.get("shape_attributes", {}) or {})
                if b:
                    s.boxes.append(b)
                ent = attrs.get("Entity type")
                if ent:
                    s.entities.append(str(ent))
                mod = attrs.get("Modified area")
                if isinstance(mod, dict):
                    s.modifications += [k for k, v in mod.items() if v]
                elif mod:
                    s.modifications.append(str(mod))
        if art_col is not None and art_col < len(row) and row[art_col]:
            s.artifacts = row[art_col].split(";")
        out.append(s)
    return out


def is_synthetic(root: str | Path) -> bool:
    return (Path(root) / "SYNTHETIC_DATA_README.txt").exists()


def describe(root: str | Path) -> dict:
    root = Path(root)
    info = {"root": str(root), "synthetic": is_synthetic(root), "splits": {}}
    for split in ("train", "val", "test"):
        try:
            samples = load_split(root, split)
        except FileNotFoundError as exc:
            info["splits"][split] = {"error": str(exc)}
            continue
        missing = [s.id for s in samples if not s.path.exists()]
        info["splits"][split] = {
            "images": len(samples), "forged": sum(s.forged for s in samples),
            "forged_with_boxes": sum(bool(s.boxes) for s in samples if s.forged),
            "missing_files": len(missing), "missing_examples": missing[:5],
            "entity_types": sorted({e for s in samples for e in s.entities}),
            "modification_types": sorted({m for s in samples for m in s.modifications}),
        }
    return info
