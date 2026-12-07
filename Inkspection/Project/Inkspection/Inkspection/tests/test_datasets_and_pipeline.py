import csv
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from inkspection.bench.datasets import load_split
from inkspection.models import box_intersection
from inkspection.ocr.engines import available_engines


class DatasetTests(unittest.TestCase):
    def test_find_it_again_style_list_file(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            (root / "test").mkdir()
            cv2.imwrite(str(root / "test" / "X1.png"), np.full((20, 20, 3), 255, np.uint8))
            cv2.imwrite(str(root / "test" / "X2.png"), np.full((20, 20, 3), 255, np.uint8))
            ann = ("{'filename': 'X1.png', 'size': 1, 'regions': ["
                   "{'shape_attributes': {'name': 'rect', 'x': 10, 'y': 20, 'width': 30, 'height': 8}, "
                   "'region_attributes': {'Modified area': {'IMI': True}, 'Entity type': 'Total', 'Original area': 'no'}}, "
                   "{'shape_attributes': {'name': 'rect', 'x': 50, 'y': 60, 'width': 5, 'height': 5}, "
                   "'region_attributes': {'Modified area': {'CPI': True}, 'Entity type': 'Total', 'Original area': 'yes'}}], "
                   "'file_attributes': {'Software used': 'paint', 'Comment': ''}}")
            with open(root / "test.txt", "w", newline="") as fh:
                w = csv.writer(fh)
                w.writerow(["image", "digital annotation", "handwritten annotation", "forged", "forgery annotations"])
                w.writerow(["X1.png", 0, 0, 1, ann])
                w.writerow(["X2.png", 0, 0, 0, 0])
            s = load_split(root, "test")
            self.assertEqual([x.forged for x in s], [True, False])
            self.assertEqual(s[0].boxes, [(10, 20, 40, 28)])          # the copied source area is excluded
            self.assertEqual(s[0].modifications, ["IMI"])
            self.assertEqual(s[0].software, "paint")


@unittest.skipUnless(any(v == "ok" for v in available_engines().values()), "no OCR engine installed")
class PipelineTests(unittest.TestCase):
    def test_forged_total_is_localised(self):
        from inkspection.pipeline import analyse
        from inkspection.synth.forge import forge
        from inkspection.synth.receipts import render_receipt
        rng = np.random.default_rng(21)
        res = forge(render_receipt(rng), "retype", rng)
        ok, enc = cv2.imencode(".png", cv2.cvtColor(res.image, cv2.COLOR_RGB2BGR))
        with tempfile.TemporaryDirectory() as d:
            ws = analyse(enc.tobytes(), "forged.png", Path(d))
            case = ws.case
            self.assertEqual(case.status, "done", case.error)
            self.assertTrue(all(a.status == "done" for a in case.agents.values()),
                            {n: a.error for n, a in case.agents.items()})
            gt = res.regions[0].box
            self.assertTrue(any(box_intersection(r.box, gt) > 0 for r in case.regions[:3]),
                            f"top regions {[r.box for r in case.regions[:3]]} miss {gt}")
            self.assertIn(case.verdict["tier"], ("review", "high"))
            for layer in case.layers:
                self.assertTrue((Path(d) / layer["file"]).exists())


if __name__ == "__main__":
    unittest.main()
