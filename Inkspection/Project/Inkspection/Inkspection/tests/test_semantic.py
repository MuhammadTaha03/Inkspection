import datetime as dt
import unittest

from inkspection.config import CONFIG
from inkspection.models import Token
from inkspection.semantic.checks import run_checks
from inkspection.semantic.extract import extract, parse_amount


def receipt(lines):
    """Builds OCR-like tokens from text lines (one token per word, 20 px per line)."""
    toks, n = [], 0
    for li, line in enumerate(lines):
        x = 0
        for word in line.split():
            n += 1
            toks.append(Token(id=f"w{n}", text=word, conf=0.95, box=(x, li * 20, x + 10 * len(word), li * 20 + 14), line_id=li))
            x += 10 * len(word) + 10
    return toks


GOOD = ["SHOP SDN BHD", "DATE: 12/03/2018", "TISSUE BOX", "2 x 4.50 9.00", "WHITE BREAD", "1 x 3.20 3.20",
        "SUBTOTAL 12.20", "GST 6% 0.73", "ROUNDING 0.02", "TOTAL 12.95", "CASH 20.00", "CHANGE 7.05"]


def status(checks, cid):
    return next(c.status for c in checks if c.id == cid)


class SemanticTests(unittest.TestCase):
    def test_amount_parsing(self):
        self.assertEqual(parse_amount("1,234.50"), 1234.5)
        self.assertEqual(parse_amount("RM12.90"), 12.9)
        self.assertEqual(parse_amount("-0.02"), -0.02)
        self.assertIsNone(parse_amount("12/03/2018"))
        self.assertIsNone(parse_amount("INV0042"))

    def test_consistent_receipt_passes(self):
        checks = run_checks(extract(receipt(GOOD)), CONFIG, today=dt.date(2020, 1, 1))
        failed = [c for c in checks if c.status == "fail"]
        self.assertEqual(failed, [], [c.message for c in failed])
        self.assertEqual(status(checks, "items_sum"), "pass")
        self.assertEqual(status(checks, "total_equation"), "pass")
        self.assertEqual(status(checks, "cash_change"), "pass")

    def test_changed_total_is_caught_and_located(self):
        lines = list(GOOD)
        lines[9] = "TOTAL 92.95"
        toks = receipt(lines)
        checks = run_checks(extract(toks), CONFIG, today=dt.date(2020, 1, 1))
        self.assertEqual(status(checks, "total_equation"), "fail")
        self.assertEqual(status(checks, "cash_change"), "fail")
        total_tok = next(t for t in toks if t.text == "92.95")
        self.assertIn(total_tok.id, next(c for c in checks if c.id == "total_equation").token_ids)

    def test_changed_line_amount_breaks_qty_check(self):
        lines = list(GOOD)
        lines[3] = "2 x 4.50 19.00"
        checks = run_checks(extract(receipt(lines)), CONFIG, today=dt.date(2020, 1, 1))
        self.assertEqual(status(checks, "qty_unit_1"), "fail")

    def test_invalid_and_future_dates(self):
        lines = list(GOOD)
        lines[1] = "DATE: 31/02/2018"
        checks = run_checks(extract(receipt(lines)), CONFIG, today=dt.date(2020, 1, 1))
        self.assertTrue(any(c.id.startswith("date_valid") and c.status == "fail" for c in checks))
        lines[1] = "DATE: 12/03/2031"
        checks = run_checks(extract(receipt(lines)), CONFIG, today=dt.date(2020, 1, 1))
        self.assertTrue(any(c.id.startswith("date_future") for c in checks))

    def test_missing_fields_are_not_applicable_not_failures(self):
        checks = run_checks(extract(receipt(["HELLO WORLD", "NOTHING HERE"])), CONFIG)
        self.assertFalse(any(c.status == "fail" for c in checks))


if __name__ == "__main__":
    unittest.main()
