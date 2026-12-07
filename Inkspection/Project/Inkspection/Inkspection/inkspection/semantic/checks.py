"""Consistency checks over extracted fields. Each check returns pass / fail / n/a and
names the exact words involved, so a failure can be located on the page."""
from __future__ import annotations

import datetime as dt
from dataclasses import dataclass, field

from ..config import Cfg
from .extract import Extraction, Field


@dataclass
class Check:
    id: str
    name: str
    status: str                       # pass | fail | n/a
    message: str
    token_ids: list[str] = field(default_factory=list)
    expected: float | str | None = None
    found: float | str | None = None
    misread_risk: bool = False        # an involved word has low OCR confidence


def _f(x: float) -> str:
    return f"{x:,.2f}"


def _first(ex: Extraction, name: str) -> Field | None:
    v = ex.fields.get(name)
    return v[0] if v else None


def _last(ex: Extraction, name: str) -> Field | None:
    v = ex.fields.get(name)
    return v[-1] if v else None


def run_checks(ex: Extraction, cfg: Cfg, today: dt.date | None = None) -> list[Check]:
    sc = cfg.semantic
    tol = sc.amount_tolerance
    rtol = sc.rounding_tolerance
    out: list[Check] = []
    sub, total, tax = _first(ex, "subtotal"), _last(ex, "total"), _first(ex, "tax")
    rounding, discount = _first(ex, "rounding"), _first(ex, "discount")
    cash, change = _first(ex, "cash"), _first(ex, "change")

    # 1. quantity x unit price = line amount
    for i, it in enumerate(ex.items):
        if it.qty is None or it.unit is None:
            continue
        exp = round(it.qty * it.unit, 2)
        ok = abs(exp - it.amount.value) <= tol
        ids = [it.amount.token.id] + ([it.unit_token.id] if it.unit_token else [])
        out.append(Check(f"qty_unit_{i + 1}", "Quantity x unit price", "pass" if ok else "fail",
                         f"{it.qty:g} x {_f(it.unit)} = {_f(exp)}" + ("" if ok else f", but the line shows {_f(it.amount.value)}"),
                         ids, exp, it.amount.value))

    # 2. items add up
    target = sub or (total if not (tax or rounding or discount) else None)
    if ex.items and target:
        s = round(sum(it.amount.value for it in ex.items), 2)
        ok = abs(s - target.value) <= tol * len(ex.items)
        ids = [it.amount.token.id for it in ex.items] + [target.token.id]
        out.append(Check("items_sum", f"Items add up to the {target.name}", "pass" if ok else "fail",
                         f"{len(ex.items)} item(s) sum to {_f(s)}; the {target.name} is {_f(target.value)}", ids, s, target.value))
    else:
        out.append(Check("items_sum", "Items add up", "n/a", "Not enough items or no subtotal/total found."))

    # 3. subtotal + tax + rounding - discount = total
    if sub and total:
        exp = sub.value + (tax.value if tax else 0) + (rounding.value if rounding else 0) - abs(discount.value if discount else 0)
        allowed = tol + (0 if rounding else rtol)
        ok = abs(exp - total.value) <= allowed + 1e-9
        ids = [x.token.id for x in (sub, tax, rounding, discount, total) if x]
        parts = " + ".join(f"{n} {_f(x.value)}" for n, x in (("subtotal", sub), ("tax", tax), ("rounding", rounding)) if x)
        out.append(Check("total_equation", "Subtotal, tax and rounding make the total", "pass" if ok else "fail",
                         f"{parts} = {_f(exp)}; the total is {_f(total.value)}", ids, round(exp, 2), total.value))
    else:
        out.append(Check("total_equation", "Subtotal, tax and rounding make the total", "n/a", "No subtotal or total found."))

    # 4. tax rate is plausible
    if sub and tax and sub.value > 0:
        rate = tax.value / sub.value
        near = min(sc.tax_rates, key=lambda r: abs(r - rate))
        ok = abs(near - rate) <= sc.tax_rate_tolerance
        out.append(Check("tax_rate", "Tax rate is plausible", "pass" if ok else "fail",
                         f"Tax is {rate * 100:.2f}% of the subtotal" + ("" if ok else f"; closest configured rate is {near * 100:g}%"),
                         [sub.token.id, tax.token.id], near, round(rate, 4)))

    # 5. cash - total = change
    if cash and change and total:
        exp = round(cash.value - total.value, 2)
        ok = abs(exp - change.value) <= tol
        out.append(Check("cash_change", "Cash minus total equals change", "pass" if ok else "fail",
                         f"{_f(cash.value)} - {_f(total.value)} = {_f(exp)}; the change is {_f(change.value)}",
                         [cash.token.id, total.token.id, change.token.id], exp, change.value))

    # 6. repeated totals agree
    totals = ex.fields.get("total", [])
    if len(totals) > 1:
        vals = {round(t.value, 2) for t in totals}
        ok = max(vals) - min(vals) <= rtol + tol
        out.append(Check("repeated_total", "Repeated totals agree", "pass" if ok else "fail",
                         "Total printed " + ", ".join(_f(t.value) for t in totals), [t.token.id for t in totals]))

    # 7. dates are valid, consistent, and not in the future
    today = today or dt.date.today()
    for i, d in enumerate(ex.dates):
        ids = [t.id for t in d.tokens]
        if d.value is None:
            out.append(Check(f"date_valid_{i + 1}", "Date is a real calendar date", "fail", f"'{d.text}' is not a valid date", ids))
        elif d.value > today + dt.timedelta(days=sc.max_future_days):
            out.append(Check(f"date_future_{i + 1}", "Date is not in the future", "fail", f"{d.value:%d %b %Y} is in the future", ids))
        else:
            out.append(Check(f"date_valid_{i + 1}", "Date is a real calendar date", "pass", f"{d.value:%d %b %Y}", ids))
    valid = [d for d in ex.dates if d.value]
    if len({d.value for d in valid}) > 1:
        out.append(Check("dates_agree", "All dates agree", "fail",
                         "Different dates appear: " + ", ".join(f"{d.value:%d/%m/%Y}" for d in valid),
                         [t.id for d in valid for t in d.tokens]))
    return out
