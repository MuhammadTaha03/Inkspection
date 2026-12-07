import unittest

import numpy as np

from inkspection.forensics import detectors as D
from inkspection.models import box_intersection
from inkspection.synth.forge import forge
from inkspection.synth.receipts import render_receipt


def overlaps(box, regions):
    return any(box_intersection(box, r) > 0 for r in regions)


class ForensicsTests(unittest.TestCase):
    def test_copy_move_found_where_planted(self):
        rng = np.random.default_rng(3)
        res = None
        for _ in range(5):
            r = render_receipt(rng)
            res = forge(r, "copy_move", rng)
            if res.kind == "copy_move":
                break
        self.assertEqual(res.kind, "copy_move")
        noise, _ = D.noise_inconsistency(res.image)
        cm = D.copy_move(res.image, noise_sigma=noise.info["median_noise_sigma"])
        found = [c["box_a"] for c in cm.regions] + [c["box_b"] for c in cm.regions]
        target = next(g.box for g in res.regions if not g.original_area)
        self.assertTrue(overlaps(target, found), f"copy-move clusters {cm.regions} miss {target}")

    def test_copy_move_ignores_naturally_repeated_glyphs(self):
        # genuine receipts repeat the same digits everywhere; none of that is a copy
        rng = np.random.default_rng(11)
        false_hits = 0
        for _ in range(4):
            img = render_receipt(rng).image
            noise, _ = D.noise_inconsistency(img)
            false_hits += len(D.copy_move(img, noise_sigma=noise.info["median_noise_sigma"]).regions)
        self.assertEqual(false_hits, 0)

    def test_heatmaps_are_bounded_and_aligned(self):
        img = render_receipt(np.random.default_rng(5)).image
        for res in (D.error_level_analysis(img), D.noise_inconsistency(img)[0], D.jpeg_ghost(img, [70, 80, 90]), D.jpeg_grid(img)):
            self.assertEqual(res.heat.shape, img.shape[:2], res.name)
            self.assertGreaterEqual(float(res.heat.min()), 0.0)
            self.assertLessEqual(float(res.heat.max()), 1.0)


if __name__ == "__main__":
    unittest.main()
