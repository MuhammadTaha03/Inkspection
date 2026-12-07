"""Field extraction from OCR words: amounts, dates and the receipt structure
(items, subtotal, tax, rounding, total, cash, change)."""
from __future__ import annotations

import datetime as dt
import re
from dataclasses import dataclass, field

from ..models import Token

AMOUNT_RE = re.compile(r"^(?:RM|\$|MYR)?(-?)(\d{1,3}(?:,\d{3})+|\d+)\.(\d{2})-?$")
QTY_UNIT_RE = re.compile(r"(\d+(?:\.\d+)?)\s*[xX@*]\s*(?:RM)?(\d+(?:,\d{3})*\.\d{2})")
MONTHS = {m: i + 1 for i, m in enumerate(["JAN", "FEB", "MAR", "APR", "MAY", "JUN", "JUL", "AUG", "SEP", "OCT", "NOV", "DEC"])}
DATE_PATTERNS = [
    (re.compile(r"\b(\d{1,2})[/\-.](\d{1,2})[/\-.](\d{4}|\d{2})\b"), "dmy"),
    (re.compile(r"\b(\d{4})[/\-.](\d{1,2})[/\-.](\d{1,2})\b"), "ymd"),
    (re.compile(r"\b(\d{1,2})\s*-?\s*(JAN|FEB|MAR|APR|MAY|JUN|JUL|AUG|SEP|OCT|NOV|DEC)[A-Z]*\s*-?\s*(\d{4}|\d{2})\b"), "dMy"),
]

KEYWORDS = [  # order matters: first match wins
    ("subtotal", re.compile(r"SUB\s*-?\s*TOTAL|TOTAL\s*\(?\s*EXCL|TOTAL\s+BEFORE|AMOUNT\s+BEFORE")),
    ("rounding", re.compile(r"ROUND(ING)?|RNDG|ROUND\s*ADJ")),
    ("discount", re.compile(r"DISCOUNT|\bDISC\b|VOUCHER")),
    ("total", re.compile(r"TOTAL\s*\(?\s*INCL|GRAND\s+TOTAL|NETT?\s+TOTAL|TOTAL\s+AMOUNT|AMOUNT\s+DUE|\bTOTAL\b")),
    ("tax", re.compile(r"\bGST\b|\bSST\b|\bTAX\b|\bVAT\b|SERVICE\s+CHARGE")),
    ("cash", re.compile(r"\bCASH\b|TENDER|\bPAID\b|CREDIT\s+CARD|VISA|MASTER")),
    ("change", re.compile(r"\bCHANGE\b|\bCHG\b|\bBALANCE\b")),
]
NON_ITEM = re.compile(r"\bTEL\b|PHONE|FAX|DATE|TIME|RECEIPT|INVOICE|\bNO\b[:.]|GST\s*(REG|ID|NO)|CASHIER|TABLE|QTY")


def parse_amount(text: str) -> float | None:
    t = text.strip().rstrip(":;")
    m = AMOUNT_RE.match(t)
    if not m:
        return None
    sign = -1 if (m.group(1) == "-" or t.endswith("-")) else 1
    return sign * float(m.group(2).replace(",", "") + "." + m.group(3))


def parse_date(match: re.Match, kind: str) -> dt.date | None:
    try:
        if kind == "dmy":
            d, mo, y = int(match.group(1)), int(match.group(2)), int(match.group(3))
        elif kind == "ymd":
            y, mo, d = int(match.group(1)), int(match.group(2)), int(match.group(3))
        else:
            d, mo, y = int(match.group(1)), MONTHS[match.group(2)[:3]], int(match.group(3))
        if y < 100:
            y += 2000
        return dt.date(y, mo, d)
    except (ValueError, KeyError):
        return None


@dataclass
class Line:
    id: int
    tokens: list[Token]

    @property
    def text(self) -> str:
        return " ".join(t.text for t in self.tokens)

    def amounts(self) -> list[tuple[Token, float]]:
        out = []
        for t in self.tokens:
            v = parse_amount(t.text)
            if v is not None:
                out.append((t, v))
        return out


@dataclass
class Field:
    name: str
    value: float
    token: Token
    line: int


@dataclass
class Item:
    amount: Field
    qty: float | None = None
    unit: float | None = None
    unit_token: Token | None = None


@dataclass
class DateField:
    text: str
    value: dt.date | None
    tokens: list[Token]


@dataclass
class Extraction:
    lines: list[Line]
    fields: dict[str, list[Field]] = field(default_factory=dict)
    items: list[Item] = field(default_factory=list)
    dates: list[DateField] = field(default_factory=list)
    doc_type: str = "unknown"


def _tokens_for_span(line: Line, start: int, end: int) -> list[Token]:
    """Tokens of `line` overlapping character span [start, end) of line.text."""
    out, pos = [], 0
    for t in line.tokens:
        s, e = pos, pos + len(t.text)
        if s < end and e > start:
            out.append(t)
        pos = e + 1
    return out


def extract(tokens: list[Token]) -> Extraction:
    by_line: dict[int, list[Token]] = {}
    for t in tokens:
        by_line.setdefault(t.line_id, []).append(t)
    lines = [Line(i, sorted(ts, key=lambda t: t.box[0])) for i, ts in sorted(by_line.items())]
    ex = Extraction(lines=lines)

    for ln in lines:
        up = ln.text.upper()
        for pat, kind in DATE_PATTERNS:
            for m in pat.finditer(up):
                ex.dates.append(DateField(m.group(0), parse_date(m, kind), _tokens_for_span(ln, m.start(), m.end())))
        for t in ln.tokens:
            if parse_amount(t.text) is not None:
                t.entity = "amount"
            elif re.fullmatch(r"\d+", t.text):
                t.entity = "number"
        for d in ex.dates:
            for t in d.tokens:
                t.entity = "date"

    first_summary_line = None
    for ln in lines:
        up = ln.text.upper()
        amts = ln.amounts()
        kind = next((k for k, pat in KEYWORDS if pat.search(up)), None)
        if kind and amts:
            tok, val = amts[-1]                              # values are right-aligned
            ex.fields.setdefault(kind, []).append(Field(kind, val, tok, ln.id))
            if kind in ("subtotal", "total") and first_summary_line is None:
                first_summary_line = ln.id
    for ln in lines:
        if first_summary_line is not None and ln.id >= first_summary_line:
            break
        up = ln.text.upper()
        amts = ln.amounts()
        if not amts or NON_ITEM.search(up) or any(p.search(up) for _, p in KEYWORDS):
            continue
        tok, val = amts[-1]
        item = Item(Field("item", val, tok, ln.id))
        m = QTY_UNIT_RE.search(up)
        if m and len(amts) >= 2:
            item.qty = float(m.group(1))
            item.unit = float(m.group(2).replace(",", ""))
            unit_tokens = [t for t, v in amts[:-1] if abs(v - item.unit) < 1e-6]
            item.unit_token = unit_tokens[-1] if unit_tokens else None
        ex.items.append(item)

    full = " ".join(ln.text.upper() for ln in lines)
    if "INVOICE" in full and "TOTAL" in full:
        ex.doc_type = "invoice"
    elif any(k in ex.fields for k in ("total", "cash", "change")):
        ex.doc_type = "receipt"
    return ex
