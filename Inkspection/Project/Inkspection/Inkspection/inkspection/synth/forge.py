"""Plants realistic forgeries in synthetic receipts, with exact ground truth.

Each forgery imitates something a person would do in an image editor:
  retype      cover a value with paper colour and type a new one (font/size/ink differ slightly)
  copy_move   copy a digit from elsewhere on the same receipt over a digit (identical scan noise)
  splice      paste a value cut from a different scan (different noise and compression history)
Consistent forgeries also update every dependent total, so the arithmetic still adds up and
only visual evidence remains. Innocent artifacts (stamps, pen marks, folds) are added to some
genuine receipts so detectors are tested against things that are NOT fraud.
"""
from __future__ import annotations

import datetime as dt
from dataclasses import dataclass, field

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .receipts import FONT_DIR, MAIN_FONTS, Entity, Receipt, money, simulate_scan


@dataclass
class ForgedRegion:
    box: tuple[int, int, int, int]
    entity: str
    modification: str
    original_area: bool = False      # True = the SOURCE of a copy, not a modified area


@dataclass
class ForgeryResult:
    image: np.ndarray
    kind: str                        # genuine | retype | consistent | copy_move | splice | date
    regions: list[ForgedRegion] = field(default_factory=list)
    lines: list[str] = field(default_factory=list)
    artifacts: list[str] = field(default_factory=list)


def _paper_color(img: np.ndarray, box) -> np.ndarray:
    x0, y0, x1, y1 = box
    pad = 6
    ring = img[max(0, y0 - pad):y1 + pad, max(0, x0 - pad):x1 + pad].reshape(-1, 3).astype(np.float32)
    bright = ring[ring.mean(axis=1) > np.percentile(ring.mean(axis=1), 60)]
    return np.median(bright, axis=0)


def _whiteout(img: np.ndarray, box, rng, careful: bool) -> None:
    x0, y0, x1, y1 = box
    color = _paper_color(img, box)
    patch = np.empty((y1 - y0, x1 - x0, 3), np.float32)
    patch[:] = color
    if careful:  # a careful forger adds noise so the patch is not perfectly flat
        patch += rng.normal(0, rng.uniform(1.0, 3.0), patch.shape[:2])[..., None]
    img[y0:y1, x0:x1] = np.clip(patch, 0, 255).astype(np.uint8)


def _type_text(img, text, right, top, height, rng, receipt: Receipt, careful: bool, left=None):
    """Draws text right-aligned at `right` (or left-aligned at `left`), roughly matching the receipt's font."""
    same_font = rng.random() < 0.7
    font_file = receipt.font_file if same_font else str(rng.choice([f for f in MAIN_FONTS if f != receipt.font_file]))
    size = receipt.font_size + int(rng.choice([-1, 0, 0, 0, 1]))
    font = ImageFont.truetype(str(FONT_DIR / font_file), size)
    w = int(font.getlength(text)) + 4
    bb = font.getbbox("0")
    h = bb[3] + 4
    layer = Image.new("L", (w, h), 0)
    ImageDraw.Draw(layer).text((2, 2), text, font=font, fill=255)
    alpha = np.array(layer).astype(np.float32) / 255
    if careful:
        alpha = cv2.GaussianBlur(alpha, (0, 0), 0.7)
    ink = float(np.clip(receipt.ink + rng.integers(-15, 10), 0, 120))
    x1 = int((left + w - 2 if left is not None else right) + rng.integers(-2, 3))
    y0 = int(top - (bb[1] + 2) + rng.integers(-2, 3))
    x0 = x1 - w
    H, W = img.shape[:2]
    x0c, y0c, x1c, y1c = max(0, x0), max(0, y0), min(W, x1), min(H, y0 + h)
    a = alpha[y0c - y0:y1c - y0, x0c - x0:x1c - x0][..., None]
    region = img[y0c:y1c, x0c:x1c].astype(np.float32)
    img[y0c:y1c, x0c:x1c] = np.clip(region * (1 - a) + ink * a, 0, 255).astype(np.uint8)
    return (x0c, y0c, x1c, y1c)


def _retype(img, ent: Entity, new_text: str, receipt, rng, careful: bool) -> tuple[int, int, int, int]:
    x0, y0, x1, y1 = ent.box
    left_aligned = ent.kind in ("item_unit", "date", "invoice")
    cover = (x0 - 3, y0 - 3, x1 + 3, y1 + 3)
    if len(new_text) > len(ent.text):   # longer value: cover more room on the open side
        extra = int((len(new_text) - len(ent.text)) * (x1 - x0) / max(1, len(ent.text)))
        cover = (cover[0], cover[1], cover[2] + extra, cover[3]) if left_aligned else (cover[0] - extra, cover[1], cover[2], cover[3])
    cover = (max(0, cover[0]), max(0, cover[1]), min(img.shape[1], cover[2]), cover[3])
    _whiteout(img, cover, rng, careful)
    drawn = _type_text(img, new_text, x1, y0 + 1, y1 - y0, rng, receipt, careful, left=x0 if left_aligned else None)
    return (min(cover[0], drawn[0]), min(cover[1], drawn[1]), max(cover[2], drawn[2]), max(cover[3], drawn[3]))


def _splice(img, ent: Entity, new_text: str, receipt, rng) -> tuple[int, int, int, int]:
    """Renders the value on a different 'scan' (new noise, new JPEG) and pastes it in."""
    font = ImageFont.truetype(str(FONT_DIR / receipt.font_file), receipt.font_size)
    w = int(font.getlength(new_text)) + 16
    h = receipt.font_size * 2
    canvas = Image.new("L", (w, h), 255)
    ImageDraw.Draw(canvas).text((8, h // 4), new_text, font=font, fill=0)
    donor, _ = simulate_scan(np.array(canvas), np.random.default_rng(int(rng.integers(1 << 30))),
                             int(np.clip(receipt.ink + rng.integers(-20, 20), 10, 110)))
    # crop the donor around its ink
    g = donor.mean(axis=2)
    ys, xs = np.where(g < g.max() - 60)
    dy0, dy1, dx0, dx1 = ys.min() - 3, ys.max() + 4, xs.min() - 3, xs.max() + 4
    patch = donor[dy0:dy1, dx0:dx1]
    x0, y0, x1, y1 = ent.box
    cover = (max(0, x0 - 4), max(0, y0 - 3), x1 + 3, y1 + 3)
    _whiteout(img, cover, rng, careful=False)
    ph, pw = patch.shape[:2]
    py0 = y0 + (y1 - y0 - ph) // 2
    px0 = x1 + 3 - pw
    H, W = img.shape[:2]
    py0, px0 = max(0, py0), max(0, px0)
    ph, pw = min(ph, H - py0), min(pw, W - px0)
    img[py0:py0 + ph, px0:px0 + pw] = patch[:ph, :pw]
    return (min(cover[0], px0), min(cover[1], py0), max(cover[2], px0 + pw), max(cover[3], py0 + ph))


def _copy_move(img, receipt: Receipt, target: Entity, rng):
    """Copies one digit cell from another value onto a digit of the target value."""
    digit_pos = [i for i, c in enumerate(target.text) if c.isdigit()]
    sources = []
    for e in receipt.entities:
        if e is target or e.kind not in ("item_amount", "subtotal", "tax", "cash", "change", "total", "date", "invoice"):
            continue
        for j, c in enumerate(e.text):
            if c.isdigit() and j < len(e.char_boxes):
                sources.append((e, j, c))
    if not digit_pos or not sources:
        return None
    for _ in range(30):
        i = int(rng.choice(digit_pos))
        e, j, c = sources[int(rng.integers(len(sources)))]
        if c != target.text[i] and i < len(target.char_boxes):
            break
    else:
        return None
    sb, tb = e.char_boxes[j], target.char_boxes[i]
    w = min(sb[2] - sb[0], tb[2] - tb[0])
    h = min(sb[3] - sb[1], tb[3] - tb[1])
    src = img[sb[1]:sb[1] + h, sb[0]:sb[0] + w].copy()
    img[tb[1]:tb[1] + h, tb[0]:tb[0] + w] = src
    new_text = target.text[:i] + c + target.text[i + 1:]
    return new_text, (tb[0], tb[1], tb[0] + w, tb[1] + h), (sb[0], sb[1], sb[0] + w, sb[1] + h)


def _innocent_artifacts(img: np.ndarray, rng) -> list[str]:
    added = []
    H, W = img.shape[:2]
    if rng.random() < 0.5:   # rubber stamp
        cx, cy = int(rng.integers(W // 4, 3 * W // 4)), int(rng.integers(H // 3, H - 60))
        r = int(rng.integers(35, 55))
        color = np.array([40, 60, 190] if rng.random() < 0.5 else [190, 40, 50], np.float32)
        layer = np.zeros((H, W), np.uint8)
        cv2.circle(layer, (cx, cy), r, 255, 3)
        cv2.circle(layer, (cx, cy), r - 8, 255, 1)
        cv2.putText(layer, "PAID", (cx - r // 2 - 4, cy + 8), cv2.FONT_HERSHEY_SIMPLEX, 0.8, 255, 2)
        a = cv2.GaussianBlur(layer.astype(np.float32) / 255 * rng.uniform(0.4, 0.7), (0, 0), 1.0)[..., None]
        img[:] = np.clip(img * (1 - a) + color * a, 0, 255).astype(np.uint8)
        added.append("stamp")
    if rng.random() < 0.4:   # pen tick / underline
        pts = np.array([[int(rng.integers(20, W - 120)), int(rng.integers(H // 2, H - 40))]])
        pts = np.vstack([pts, pts + [int(rng.integers(40, 110)), int(rng.integers(-8, 8))]])
        cv2.polylines(img, [pts.reshape(-1, 1, 2)], False, (35, 45, 110), 2, lineType=cv2.LINE_AA)
        added.append("pen_mark")
    if rng.random() < 0.4:   # fold line
        y = int(rng.integers(H // 4, 3 * H // 4))
        band = np.exp(-((np.arange(H) - y) ** 2) / (2 * 6.0 ** 2)) * rng.uniform(10, 25)
        img[:] = np.clip(img.astype(np.float32) - band[:, None, None], 0, 255).astype(np.uint8)
        added.append("fold")
    return added


def _replace_line_values(lines: list[str], old: str, new: str) -> list[str]:
    out, done = [], False
    for ln in lines:
        if not done and old in ln:
            ln = ln.replace(old, new, 1)
            done = True
        out.append(ln)
    return out


def forge(receipt: Receipt, kind: str, rng: np.random.Generator) -> ForgeryResult:
    img = receipt.image.copy()
    ents = {e.kind: e for e in receipt.entities}
    items = [e for e in receipt.entities if e.kind == "item_amount"]
    lines = list(receipt.lines)
    regions: list[ForgedRegion] = []
    careful = rng.random() < 0.6

    if kind == "genuine":
        arts = _innocent_artifacts(img, rng) if rng.random() < 0.45 else []
        return ForgeryResult(img, "genuine", [], lines, arts)

    if kind == "retype":
        target = ents["total"] if rng.random() < 0.6 or not items else items[int(rng.integers(len(items)))]
        old = float(target.text.replace(",", ""))
        new_text = money(round(old * rng.uniform(1.15, 2.2) + rng.uniform(1, 30), 1))
        box = _retype(img, target, new_text, receipt, rng, careful)
        regions.append(ForgedRegion(box, target.kind, "retype"))
        lines = _replace_line_values(lines, target.text, new_text)

    elif kind == "consistent":
        # change one item, then every dependent figure, so the arithmetic still adds up
        v = receipt.values
        if not items:
            return forge(receipt, "retype", rng)
        units = [e for e in receipt.entities if e.kind == "item_unit"]
        k = int(rng.integers(len(items)))
        target = items[k]
        qty, old_unit, old_amt, _ = None, None, float(target.text.replace(",", "")), None
        item_rec = v["items"][k]
        qty, old_unit = item_rec[1], item_rec[2]
        new_unit = round(old_unit + round(rng.uniform(3, 30) * 20) / 20, 2)
        new_amt = round(qty * new_unit, 2)
        subtotal = round(v["subtotal"] - old_amt + new_amt, 2)
        tax = round(subtotal * v["rate"], 2)
        raw = subtotal + tax
        total = round(round(raw * 20) / 20, 2)
        rounding = round(total - raw, 2)
        cash = v["cash"] if v["cash"] >= total else float(np.ceil(total / 10) * 10)
        change = round(cash - total, 2)
        updates = [(target, money(new_amt)), (ents["subtotal"], money(subtotal)), (ents["total"], money(total))]
        if k < len(units):
            updates.insert(0, (units[k], f"{new_unit:.2f}"))
        if "tax" in ents:
            updates.append((ents["tax"], money(tax)))
        if "rounding" in ents and f"{rounding:.2f}" != ents["rounding"].text:
            updates.append((ents["rounding"], f"{rounding:.2f}"))
        if cash != v["cash"]:
            updates.append((ents["cash"], money(cash)))
        updates.append((ents["change"], money(change)))
        # the "qty x unit" line must also agree: change unit price only when qty is 1
        for ent, txt in updates:
            if ent.text == txt:
                continue
            box = _retype(img, ent, txt, receipt, rng, careful)
            regions.append(ForgedRegion(box, ent.kind, "retype"))
            lines = _replace_line_values(lines, ent.text, txt)

    elif kind == "copy_move":
        cands = [ents["total"]] + items
        target = cands[int(rng.integers(len(cands)))]
        res = _copy_move(img, receipt, target, rng)
        if res is None:
            return forge(receipt, "retype", rng)
        new_text, tbox, sbox = res
        regions.append(ForgedRegion(tbox, target.kind, "copy_move"))
        regions.append(ForgedRegion(sbox, target.kind, "copy_move", original_area=True))
        lines = _replace_line_values(lines, target.text, new_text)

    elif kind == "splice":
        target = ents["total"] if rng.random() < 0.6 or not items else items[int(rng.integers(len(items)))]
        old = float(target.text.replace(",", ""))
        new_text = money(round(old + rng.uniform(10, 90), 1))
        box = _splice(img, target, new_text, receipt, rng)
        regions.append(ForgedRegion(box, target.kind, "splice"))
        lines = _replace_line_values(lines, target.text, new_text)

    elif kind == "date":
        target = ents["date"]
        d = dt.date.fromisoformat(receipt.values["date"]) + dt.timedelta(days=int(rng.integers(20, 300)))
        new_text = f"{d:%d/%m/%Y}"
        box = _retype(img, target, new_text, receipt, rng, careful)
        regions.append(ForgedRegion(box, "date", "retype"))
        lines = _replace_line_values(lines, target.text, new_text)
    else:
        raise ValueError(kind)

    arts = _innocent_artifacts(img, rng) if rng.random() < 0.15 else []
    return ForgeryResult(img, kind, regions, lines, arts)
