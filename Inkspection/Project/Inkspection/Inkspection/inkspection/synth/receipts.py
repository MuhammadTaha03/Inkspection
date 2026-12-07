"""Synthetic receipt renderer for development and tests.

Produces a "scanned" receipt image together with exact boxes for every field,
so forgeries can be planted with known ground truth. Synthetic data is for
building and testing the system only. It must never be reported as results.
"""
from __future__ import annotations

import datetime as dt
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

FONT_DIR = Path(__file__).parent / "fonts"
MAIN_FONTS = ["DejaVuSansMono.ttf", "LiberationMono-Regular.ttf"]

STORES = [
    ("KEDAI RUNCIT SRI MAJU", "NO 12, JALAN MERANTI 3", "TAMAN BUKIT INDAH"),
    ("GREEN LEAF MINIMART", "LOT 45 JALAN PERDANA", "SEKSYEN 7 SHAH ALAM"),
    ("ORCHID BOOK & STATIONERY", "23 JALAN TUN RAZAK", "50400 KUALA LUMPUR"),
    ("SUNRISE HARDWARE TRADING", "NO 8 JALAN INDUSTRI 2", "KAWASAN PERINDUSTRIAN"),
    ("CITY BAKERY & CAFE", "G-11 PLAZA DAMAI", "JALAN DAMAI SENTRAL"),
    ("METRO PHARMACY", "15 JALAN PASAR BARU", "41000 KLANG SELANGOR"),
]
ITEMS = [
    "MINERAL WATER 1.5L", "WHITE BREAD", "FRESH MILK 1L", "INSTANT NOODLE 5S", "EGGS GRADE A 10S",
    "A4 PAPER 80GSM", "BALL PEN BLUE", "NOTEBOOK A5", "STAPLER NO.10", "GLUE STICK",
    "PVC PIPE 1/2IN", "WOOD SCREW 2IN", "MASKING TAPE", "PAINT BRUSH 2IN", "CABLE TIE 8IN",
    "CROISSANT", "LATTE HOT", "CHOC MUFFIN", "PARACETAMOL 500MG", "VITAMIN C 1000MG",
    "HAND SANITIZER", "TISSUE BOX", "DISH SOAP 900ML", "RICE 5KG", "COOKING OIL 2KG",
]


@dataclass
class Entity:
    kind: str                       # total | subtotal | tax | cash | change | item_amount | date | company ...
    text: str
    box: tuple[int, int, int, int]  # in scanned-image coordinates
    char_boxes: list[tuple[int, int, int, int]] = field(default_factory=list)


@dataclass
class Receipt:
    image: np.ndarray               # RGB uint8 "scan"
    entities: list[Entity]
    lines: list[str]
    values: dict
    font_file: str
    font_size: int
    ink: int


def money(x: float) -> str:
    return f"{x:,.2f}"


def _content(rng: np.random.Generator) -> tuple[list[tuple[str, str, str]], dict]:
    """Returns rows (left_text, right_text, entity_kind_for_right) and the numeric values."""
    store = STORES[rng.integers(len(STORES))]
    n_items = int(rng.integers(2, 7))
    names = rng.choice(ITEMS, size=n_items, replace=False)
    items = []
    for nm in names:
        qty = int(rng.choice([1, 1, 1, 2, 3]))
        unit = round(float(rng.uniform(1.0, 45.0)) * 20) / 20       # 5-cent steps
        items.append((str(nm), qty, unit, round(qty * unit, 2)))
    subtotal = round(sum(i[3] for i in items), 2)
    rate = float(rng.choice([0.0, 0.06, 0.06]))
    tax = round(subtotal * rate, 2)
    raw_total = subtotal + tax
    total = round(round(raw_total * 20) / 20, 2)                     # round to 5 cents
    rounding = round(total - raw_total, 2)
    cash = float(np.ceil(total / 10) * 10 + rng.choice([0, 0, 10, 50]))
    change = round(cash - total, 2)
    date = dt.date(2017, 1, 1) + dt.timedelta(days=int(rng.integers(0, 700)))
    time = f"{int(rng.integers(8, 22)):02d}:{int(rng.integers(0, 60)):02d}"
    inv = f"INV{int(rng.integers(100000, 999999))}"

    rows: list[tuple[str, str, str]] = [
        ("@C" + store[0], "", "company"),
        ("@C" + store[1], "", "address"),
        ("@C" + store[2], "", "address"),
        ("@C" + f"TEL: 03-{int(rng.integers(1000, 9999))} {int(rng.integers(1000, 9999))}", "", "phone"),
        ("", "", ""),
        (f"DATE: {date:%d/%m/%Y}", time, "date"),
        (f"RECEIPT NO: {inv}", "", "invoice"),
        ("-", "", ""),
    ]
    for nm, qty, unit, amt in items:
        rows.append((nm, "", ""))
        rows.append((f"  {qty} x {unit:.2f}", money(amt), "item_amount"))
    rows.append(("-", "", ""))
    rows.append(("SUBTOTAL", money(subtotal), "subtotal"))
    if rate > 0:
        rows.append((f"GST {int(rate * 100)}%", money(tax), "tax"))
    if abs(rounding) > 0.001:
        rows.append(("ROUNDING", f"{rounding:.2f}", "rounding"))
    rows.append(("TOTAL", money(total), "total"))
    rows.append(("CASH", money(cash), "cash"))
    rows.append(("CHANGE", money(change), "change"))
    rows.append(("", "", ""))
    rows.append(("@CTHANK YOU, PLEASE COME AGAIN", "", ""))
    values = dict(items=items, subtotal=subtotal, tax=tax, rate=rate, rounding=rounding, total=total,
                  cash=cash, change=change, date=date.isoformat(), store=store[0])
    return rows, values


def render_receipt(rng: np.random.Generator, scan: bool = True) -> Receipt:
    font_file = str(rng.choice(MAIN_FONTS))
    size = int(rng.integers(18, 23))
    font = ImageFont.truetype(str(FONT_DIR / font_file), size)
    adv = font.getlength("0")
    margin = 28
    cols = 40
    W = int(margin * 2 + adv * cols)
    line_h = int(size * 1.55)
    rows, values = _content(rng)
    H = margin * 2 + line_h * len(rows)
    canvas = Image.new("L", (W, H), 255)
    draw = ImageDraw.Draw(canvas)

    entities: list[Entity] = []
    lines: list[str] = []
    y = margin
    for left, right, kind in rows:
        if left == "-":
            draw.text((margin, y), "-" * cols, font=font, fill=0)
            lines.append("-" * cols)
        elif left.startswith("@C"):
            txt = left[2:]
            x = (W - font.getlength(txt)) / 2
            draw.text((x, y), txt, font=font, fill=0)
            lines.append(txt)
            if kind in ("company", "address", "phone"):
                entities.append(_entity(kind, txt, x, y, font, adv))
        elif left or right:
            draw.text((margin, y), left, font=font, fill=0)
            line = left
            if kind == "date":
                d = left.split(": ", 1)[1]
                dx = margin + font.getlength(left.split(": ", 1)[0] + ": ")
                entities.append(_entity("date", d, dx, y, font, adv))
            if kind == "item_amount" and " x " in left:
                pre, unit_txt = left.rsplit(" x ", 1)
                ux = margin + font.getlength(pre + " x ")
                entities.append(_entity("item_unit", unit_txt, ux, y, font, adv))
            if kind == "invoice":
                d = left.split(": ", 1)[1]
                dx = margin + font.getlength(left.split(": ", 1)[0] + ": ")
                entities.append(_entity("invoice", d, dx, y, font, adv))
            if right:
                rx = W - margin - font.getlength(right)
                draw.text((rx, y), right, font=font, fill=0)
                line = left + " " * max(1, cols - len(left) - len(right)) + right
                if kind and kind not in ("date", "invoice"):
                    entities.append(_entity(kind, right, rx, y, font, adv))
            lines.append(line)
        else:
            lines.append("")
        y += line_h

    clean = np.array(canvas)
    ink = int(rng.integers(25, 70))
    if not scan:
        rgb = cv2.cvtColor(clean, cv2.COLOR_GRAY2RGB)
        return Receipt(rgb, entities, lines, values, font_file, size, ink)
    img, M = simulate_scan(clean, rng, ink)
    for e in entities:
        e.box = _map(e.box, M, img.shape[1], img.shape[0])
        e.char_boxes = [_map(b, M, img.shape[1], img.shape[0]) for b in e.char_boxes]
    return Receipt(img, entities, lines, values, font_file, size, ink)


def _entity(kind: str, text: str, x: float, y: float, font, adv: float) -> Entity:
    bb = font.getbbox(text)
    box = (int(x + bb[0]) - 1, int(y + bb[1]) - 1, int(x + bb[2]) + 1, int(y + bb[3]) + 1)
    top, bottom = int(y + font.getbbox("0")[1]) - 1, int(y + font.getbbox("0")[3]) + 1
    chars = [(int(x + i * adv), top, int(x + (i + 1) * adv), bottom) for i in range(len(text))]
    return Entity(kind, text, box, chars)


def _map(b, M, w, h):
    pts = np.array([[b[0], b[1]], [b[2], b[1]], [b[2], b[3]], [b[0], b[3]]], dtype=np.float64)
    p = pts @ M[:, :2].T + M[:, 2]
    return (int(max(0, p[:, 0].min())), int(max(0, p[:, 1].min())), int(min(w, p[:, 0].max() + 1)), int(min(h, p[:, 1].max() + 1)))


def simulate_scan(clean: np.ndarray, rng: np.random.Generator, ink: int) -> tuple[np.ndarray, np.ndarray]:
    """Turns a clean render into something that looks like a flatbed scan of thermal paper."""
    h, w = clean.shape
    pad = 30
    page = np.full((h + 2 * pad, w + 2 * pad), 255, np.uint8)
    page[pad:pad + h, pad:pad + w] = clean
    alpha = 1 - page.astype(np.float32) / 255.0                       # ink coverage
    # thermal ink is not uniform: slight fading per region
    fade = cv2.resize(rng.uniform(0.8, 1.0, size=(8, 4)).astype(np.float32), (page.shape[1], page.shape[0]))
    paper = rng.uniform(232, 248)
    shading = cv2.resize(rng.normal(0, 4, size=(6, 4)).astype(np.float32), (page.shape[1], page.shape[0]),
                         interpolation=cv2.INTER_CUBIC)
    img = (paper + shading) * (1 - alpha * fade) + ink * alpha * fade
    img = cv2.GaussianBlur(img, (0, 0), float(rng.uniform(0.5, 0.9)))
    img += rng.normal(0, rng.uniform(2.5, 5.0), img.shape)
    angle = float(rng.uniform(-1.5, 1.5))
    M = cv2.getRotationMatrix2D((page.shape[1] / 2, page.shape[0] / 2), angle, 1.0)
    img = cv2.warpAffine(img.astype(np.float32), M, (page.shape[1], page.shape[0]),
                         flags=cv2.INTER_LINEAR, borderValue=float(paper))
    img = np.clip(img, 0, 255).astype(np.uint8)
    rgb = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
    tint = np.array([rng.uniform(0.98, 1.0), rng.uniform(0.98, 1.0), rng.uniform(0.95, 1.0)])
    rgb = np.clip(rgb * tint, 0, 255).astype(np.uint8)
    q = int(rng.integers(82, 95))                                     # the scanner saves a JPEG
    ok, enc = cv2.imencode(".jpg", rgb, [cv2.IMWRITE_JPEG_QUALITY, q])
    rgb = cv2.imdecode(enc, cv2.IMREAD_COLOR)
    Mfull = M.copy()
    Mfull[:, 2] += M[:, :2] @ np.array([pad, pad])
    return rgb, Mfull
