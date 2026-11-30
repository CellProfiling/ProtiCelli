"""BackgroundSubtractor: consensus background removal on raw counts.

Expected values come from how each synthetic image is built (known background, known cells, Poisson noise
of known width), not from the estimator's own computations.
"""

import unittest

import numpy as np

from proticelli.data import BackgroundSubtractor, ImageNormalizer


def _cells(h=256, w=256, n=12, radius=18, seed=0):
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[:h, :w]
    mask = np.zeros((h, w), bool)
    for _ in range(n):
        cy, cx = rng.uniform(radius, h - radius), rng.uniform(radius, w - radius)
        mask |= (yy - cy) ** 2 + (xx - cx) ** 2 < radius ** 2
    return mask


def _counts(background, signal, seed=1):
    """Integer camera counts [H, W, C]: Poisson(background + signal), as uint16."""
    return np.random.default_rng(seed).poisson(background + signal).astype(np.uint16)


def _stack(mask, offsets, gains=(800, 300, 1200, 500)):
    c = len(offsets)
    background = np.broadcast_to(np.asarray(offsets, float), mask.shape + (c,))
    signal = mask[..., None] * np.asarray(gains[:c], float)
    return background, signal


class BackgroundSubtractorTests(unittest.TestCase):
    def test_constant_offsets_are_recovered(self):
        mask = _cells()
        background, signal = _stack(mask, [200, 90, 400, 30])
        clean, est = BackgroundSubtractor().transform(_counts(background, signal), return_background=True)
        for c, off in enumerate([200, 90, 400, 30]):
            # Sampling error of a mean over ~40,000 background pixels is far below one count.
            self.assertLess(abs(float(est[..., c].mean()) - off), 1.0, (c, float(est[..., c].mean())))
        self.assertEqual(clean.dtype, np.float32)

    def test_blank_field_is_all_background(self):
        # Regression: integer counts without cells once collapsed to the 2nd-percentile fallback.
        for lam in (20, 100, 1000):
            image = _counts(np.full((256, 256, 4), float(lam)), 0.0, seed=lam)
            est, info = BackgroundSubtractor().estimate(image)
            self.assertEqual({ch["model"] for ch in info["channels"]}, {"constant"})
            self.assertGreater(info["channels"][0]["background_fraction"], 0.9)
            self.assertLess(float(np.abs(est - lam).max()), 0.25 * np.sqrt(lam), lam)

    def test_linear_gradient_is_recovered_with_a_surface(self):
        mask = _cells(n=8)
        ramp = 100 + 300 * np.linspace(0, 1, 256)[None, :, None] * np.ones((256, 1, 3))
        signal = mask[..., None] * np.array([800.0, 1200.0, 500.0])
        est, info = BackgroundSubtractor().estimate(_counts(ramp, signal))
        for c in range(3):
            self.assertIn(info["channels"][c]["model"], ("plane", "quadratic", "mesh"))
            # Poisson width at the ramp is 10-20 counts; the surface is fitted to ~45,000 pixels.
            self.assertLess(float(np.abs(est[..., c] - ramp[..., c]).mean()), 3.0)

    def test_confluent_flat_cells_are_not_subtracted(self):
        # Regression: flat cells covering 75% of the field once passed for background inside large cells.
        mask = _cells(n=90, radius=24)
        self.assertGreater(mask.mean(), 0.7)
        gains = (200, 60, 400, 100)
        clean = BackgroundSubtractor().transform(_counts(*_stack(mask, [20, 20, 20, 20], gains=gains)))
        for c, gain in enumerate(gains):
            kept = float(clean[..., c][mask].mean())
            self.assertGreater(kept, gain - 0.5 * np.sqrt(gain + 20), (c, kept))   # the cells keep their signal

    def test_already_black_channels_are_unchanged(self):
        mask = _cells()
        image = (mask[..., None] * np.array([800.0, 0.0, 1200.0, 500.0])).astype(np.float32)
        clean, est = BackgroundSubtractor().transform(image, return_background=True)
        np.testing.assert_array_equal(clean, image)
        np.testing.assert_array_equal(est, 0)

    def test_zero_protein_placeholder_stays_zero_while_others_are_corrected(self):
        mask = _cells()
        image = _counts(*_stack(mask, [150, 0, 150, 150]))
        image[..., 1] = 0
        sub = BackgroundSubtractor()
        clean, (est, info) = sub.transform(image), sub.estimate(image)
        np.testing.assert_array_equal(clean[..., 1], 0)
        self.assertEqual(info["channels"][1]["model"], "black")
        for c in (0, 2, 3):
            self.assertLess(abs(float(est[..., c].mean()) - 150), 1.0)

    def test_output_is_nonnegative_and_never_exceeds_input(self):
        image = _counts(*_stack(_cells(), [150, 150, 150, 150]))
        clean = BackgroundSubtractor().transform(image)
        self.assertGreaterEqual(float(clean.min()), 0.0)
        self.assertTrue(np.all(clean <= image))

    def test_valid_mask_keeps_padding_out_of_the_estimate(self):
        image = _counts(*_stack(_cells(), [120, 120, 120, 120])).astype(np.float32)
        image[:40] = 5000.0                       # a bright border that is not part of the field
        valid = np.ones(image.shape[:2], bool)
        valid[:40] = False
        est, _ = BackgroundSubtractor().estimate(image, valid=valid)
        self.assertLess(float(np.abs(np.median(est[40:], axis=(0, 1)) - 120).max()), 2.0)

    def test_selected_channels_only(self):
        image = _counts(*_stack(_cells(), [150, 150, 150, 150]))
        sub = BackgroundSubtractor(channels=[0, 2])
        clean, est = sub.transform(image, return_background=True)
        np.testing.assert_array_equal(clean[..., [1, 3]], image[..., [1, 3]].astype(np.float32))
        np.testing.assert_array_equal(est[..., [1, 3]], 0)
        self.assertLess(abs(float(est[..., 0].mean()) - 150), 1.0)
        info = sub.estimate(image)[1]
        self.assertEqual([ch["model"] for ch in info["channels"]][1::2], ["skipped", "skipped"])

    def test_batch_images_are_estimated_independently(self):
        mask = _cells()
        a = _counts(*_stack(mask, [100, 100, 100, 100]), seed=2)
        b = _counts(*_stack(mask, [400, 400, 400, 400]), seed=3)
        sub = BackgroundSubtractor()
        batch = sub.transform(np.stack([a, b]))
        np.testing.assert_array_equal(batch[0], sub.transform(a))
        np.testing.assert_array_equal(batch[1], sub.transform(b))

    def test_input_is_not_modified_and_result_is_deterministic(self):
        image = _counts(*_stack(_cells(), [150, 150, 150, 150])).astype(np.float32)
        before = image.copy()
        first = BackgroundSubtractor().transform(image)
        np.testing.assert_array_equal(image, before)
        np.testing.assert_array_equal(first, BackgroundSubtractor().transform(image))

    def test_field_covered_by_cells_removes_at_most_its_darkest_2_percent(self):
        # Textured cells everywhere (no background visible): the documented fallback removes at most the
        # darkest 2 % of the field, i.e. the background stays at or below each channel's 2nd percentile.
        from scipy import ndimage
        rng = np.random.default_rng(3)
        texture = np.stack([ndimage.gaussian_filter(rng.random((128, 128)), 4) for _ in range(3)], -1)
        texture = (texture - texture.min((0, 1))) / np.ptp(texture, axis=(0, 1))
        image = _counts(500.0, 200 + 600 * texture)
        est, info = BackgroundSubtractor().estimate(image)
        for c in range(3):
            self.assertLessEqual(float(est[..., c].max()), float(np.percentile(image[..., c], 2)) + 1.0, c)

    def test_subtracted_background_reaches_minus_one_after_normalization(self):
        mask = _cells()
        image = _counts(*_stack(mask, [300, 300, 300, 300]))
        norm = ImageNormalizer(bit_depth=16).transform(BackgroundSubtractor().transform(image))
        self.assertLess(float(np.median(norm[..., 2][~mask])), -0.95)

    def test_invalid_inputs_are_rejected(self):
        sub = BackgroundSubtractor()
        for bad in (np.full((32, 32, 2), -1.0), np.full((32, 32, 2), np.nan), np.zeros((32, 32)),
                    np.zeros((0, 32, 2)), np.zeros((32, 32, 2), complex)):
            with self.assertRaises(ValueError):
                sub.transform(bad)
        with self.assertRaises(ValueError):
            sub.transform(np.ones((32, 32, 2)), valid=np.ones((32, 32)))            # not boolean
        with self.assertRaises(ValueError):
            sub.transform(np.ones((32, 32, 2)), valid=np.ones((16, 32), bool))
        with self.assertRaises(ValueError):
            BackgroundSubtractor(channels=[5]).transform(np.ones((32, 32, 2)))
        for kwargs in (dict(model="rolling"), dict(channels=[]), dict(channels=[0, 0]), dict(channels=[True]),
                       dict(zero_fraction=0), dict(zero_fraction=1.5), dict(block_size=4)):
            with self.assertRaises(ValueError):
                BackgroundSubtractor(**kwargs)


if __name__ == "__main__":
    unittest.main()
