"""Edge cases of proticelli/data/background.py and BackgroundSubtractor (from the correctness review).

Every expected value comes from how the synthetic image is built (known offset or ramp, known cells, Poisson
noise of known width), never from the estimator. ``EdgeCases`` are regressions for defects the review found;
``Guarantees`` lock in properties that held.
"""

import unittest

import numpy as np
from scipy import ndimage

from proticelli.data import BackgroundSubtractor

H = W = 256


def _cells(n=8, radius=18, seed=0, h=H, w=W):
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[:h, :w]
    mask = np.zeros((h, w), bool)
    for _ in range(n):
        cy, cx = rng.uniform(radius, h - radius), rng.uniform(radius, w - radius)
        mask |= (yy - cy) ** 2 + (xx - cx) ** 2 < radius ** 2
    return mask


def _ramp(lo=100.0, hi=400.0):
    return lo + (hi - lo) * np.linspace(0, 1, W)[None, :] * np.ones((H, 1))


class EdgeCases(unittest.TestCase):
    def test_upstream_subtracted_channel_does_not_break_the_others(self):
        # A channel whose background was removed upstream (clipped noise, ~50% exact zeros) is "black" by design.
        # Its pixels above 1% of its own 99th percentile are marked foreground for ALL channels; clipped noise
        # sits above that threshold, so the whole field becomes foreground and the other channels fall back to
        # the 2nd percentile (observed ~126 instead of 150).
        mask = _cells(n=12)
        rng = np.random.default_rng(1)
        ch0 = np.clip(rng.normal(0, 10, mask.shape) + mask * 200, 0, None).round()
        rest = rng.poisson(150 + mask[..., None] * np.array([300, 1200, 500]))
        image = np.concatenate([ch0[..., None], rest], -1).astype(np.uint16)
        est, info = BackgroundSubtractor().estimate(image)
        self.assertEqual(info["channels"][0]["model"], "black")
        for c in (1, 2, 3):
            # Same tolerance as the package's own constant-offset test (~40,000 background pixels).
            self.assertLess(abs(float(est[..., c].mean()) - 150), 1.0, (c, info["channels"][c]["model"]))

    def test_low_count_black_channel_does_not_break_the_others(self):
        # Same mechanism with a dim raw stain whose background is Poisson(3) (4% exact zeros -> black).
        mask = _cells(n=12)
        rng = np.random.default_rng(1)
        ch0 = rng.poisson(3 + mask * 50)
        rest = rng.poisson(150 + mask[..., None] * np.array([300, 1200, 500]))
        image = np.concatenate([ch0[..., None], rest], -1).astype(np.uint16)
        est, info = BackgroundSubtractor().estimate(image)
        for c in (1, 2, 3):
            self.assertLess(abs(float(est[..., c].mean()) - 150), 1.0, (c, info["channels"][c]["model"]))

    def test_zero_padding_marked_invalid_does_not_change_the_estimate(self):
        # README: valid is "e.g. False on padding". Zero padding leaks into the valid edge through the
        # Gaussian smoothing, the final check sees a strip "below" the background with a sharp rise and replaces
        # the plane by the lowest block (observed mean error ~146 counts on a 100->400 ramp).
        mask = _cells()
        truth = _ramp()
        image = np.random.default_rng(1).poisson(truth + mask * 800.0)[..., None].astype(np.uint16)
        image[:40] = 0
        valid = np.ones((H, W), bool)
        valid[:40] = False
        est, info = BackgroundSubtractor().estimate(image, valid=valid)
        # Same tolerance as the package's gradient test (Poisson width 10-20, ~40,000 background pixels).
        self.assertLess(float(np.abs(est[40:, :, 0] - truth[40:]).mean()), 3.0, info["channels"][0])

    def test_small_dark_artefacts_do_not_discard_a_fitted_gradient(self):
        # Three dust shadows (radius 8 px, 30% dimmer, <1% of the field) next to true background trip the
        # 'sharp rise' rule meant for gaps between confluent cells; the whole channel then becomes the lowest
        # block (observed mean error ~150 counts away from the shadows).
        mask = _cells()
        truth = _ramp()
        yy, xx = np.mgrid[:H, :W]
        dark = np.zeros((H, W), bool)
        for cy, cx in ((60, 200), (200, 60), (128, 240)):
            spot = (yy - cy) ** 2 + (xx - cx) ** 2 < 8 ** 2
            dark |= spot & ~ndimage.binary_dilation(mask, iterations=3)
        image = np.random.default_rng(1).poisson(truth * np.where(dark, 0.7, 1.0) + mask * 800.0)
        est, info = BackgroundSubtractor().estimate(image[..., None].astype(np.uint16))
        off = ~dark & ~mask
        self.assertLess(float(np.abs(est[..., 0] - truth)[off].mean()), 3.0, info["channels"][0])

    def test_noise_width_is_not_inflated_by_the_gradient(self):
        # The per-channel sigma that scales every bound (local cap, anchor, constant/surface thresholds) is the
        # clipped MAD of all background pixels, so a 100->400 ramp reports ~109 instead of the ~16 Poisson width.
        truth = _ramp()
        image = np.random.default_rng(1).poisson(truth)[..., None].astype(np.uint16)
        _, info = BackgroundSubtractor().estimate(image)
        true_noise = float(np.sqrt(truth.mean()))
        self.assertLess(info["channels"][0]["sigma"], 1.5 * true_noise, info["channels"][0])

    def test_mesh_follows_a_mild_vignette(self):
        # Forced mesh on illumination whose corners fall to 70% of the centre (512 px, 20% cell cover). The
        # 3x3 median of the block grid (mode="nearest") raises corner blocks and the surface is held flat
        # beyond the outer block centres, so the corners are over-estimated; the final check then lowers the whole
        # surface. Observed mean error ~12 counts; the quadratic on the same image gets 0.7.
        size = 512
        rng = np.random.default_rng(0)
        yy, xx = np.mgrid[:size, :size]
        mask = np.zeros((size, size), bool)
        for _ in range(int(0.2 * size * size / (np.pi * (size / 28) ** 2))):
            cy, cx = rng.uniform(size / 28, size - size / 28, 2)
            mask |= (yy - cy) ** 2 + (xx - cx) ** 2 < (size / 28) ** 2
        s = np.sqrt(0.5) / np.sqrt(-2 * np.log(0.7))
        truth = 100 + 300 * np.exp(-((xx / (size - 1) - .5) ** 2 + (yy / (size - 1) - .5) ** 2) / (2 * s ** 2))
        image = rng.poisson(truth + mask * 800)[..., None].astype(np.uint16)
        est, info = BackgroundSubtractor(model="mesh").estimate(image)
        self.assertEqual(info["channels"][0]["model"], "mesh")
        self.assertLess(float(np.abs(est[..., 0] - truth)[~mask].mean()), 3.0, info["channels"][0])

    def test_auto_follows_smooth_off_centre_illumination(self):
        # Smooth off-centre illumination (100 -> 175 counts), no dust, no confluence: quadratic misfit plus the
        # uniform 'lowered' shift give mean error ~9 counts and ~22 counts of over-subtraction in places.
        mask = _cells()
        yy, xx = np.mgrid[:H, :W]
        truth = 100 + 75 * np.exp(-((xx / (W - 1) - .2) ** 2 + (yy / (H - 1) - .3) ** 2) / (2 * 0.35 ** 2))
        image = np.random.default_rng(1).poisson(truth + mask * 800)[..., None].astype(np.uint16)
        est, info = BackgroundSubtractor().estimate(image)
        self.assertLess(float(np.abs(est[..., 0] - truth)[~mask].mean()), 3.0, info["channels"][0])

    def test_correlated_noise_errs_low(self):
        # Detection assumes pixel noise independent between pixels (raw counts). After 2x bilinear upsampling
        # (resized data) it is more sensitive; the documented consequence is a conservative estimate: never
        # above the true offset of 150, and at most 1.5 noise widths below it.
        mask = _cells(n=10, h=128, w=128, radius=9)
        raw = np.random.default_rng(1).poisson(150 + mask[..., None] * np.array([800, 300, 1200])).astype(np.float32)
        image = np.round(ndimage.zoom(raw, (2, 2, 1), order=1)).astype(np.uint16)
        est, info = BackgroundSubtractor().estimate(image)
        for c in range(3):
            level = float(est[..., c].mean())
            self.assertLessEqual(level, 151.0, c)
            self.assertGreater(level, 150 - 1.5 * info["channels"][c]["sigma"], c)


class Guarantees(unittest.TestCase):
    def test_tiny_and_strip_shapes_keep_the_output_guarantees(self):
        # Degenerate block grids (1 block, 1 x N blocks, block larger than the image) must still give a finite
        # background with 0 <= clean <= X and a constant offset close to the truth when there is enough data.
        rng = np.random.default_rng(0)
        for shape, kwargs in (((1, 1, 1), {}), ((2, 2, 2), {}), ((8, 8, 2), {}), ((7, 300, 2), {}),
                              ((1, 300, 2), {}), ((300, 1, 2), {}), ((64, 64, 2), dict(block_size=512)),
                              ((64, 64, 2), dict(block_size=8))):
            image = rng.poisson(100, shape).astype(np.uint16)
            clean, est = BackgroundSubtractor(**kwargs).transform(image, return_background=True)
            self.assertTrue(np.isfinite(est).all(), shape)
            self.assertTrue((clean >= 0).all() and (clean <= image).all(), shape)
            if np.prod(shape[:2]) >= 300:
                # Mean of >= 300 Poisson(100) pixels: standard error <= 0.6 count; allow 3 counts.
                self.assertLess(float(np.abs(est.reshape(-1, shape[2]).mean(0) - 100).max()), 3.0, (shape, kwargs))

    def test_unsorted_channel_subset_maps_back_to_the_right_axis(self):
        # Each channel has a distinct offset, so a permuted write-back would be visible immediately.
        offsets = np.array([50, 150, 400, 900])
        image = np.random.default_rng(0).poisson(offsets * np.ones((128, 128, 1))).astype(np.uint16)
        est, info = BackgroundSubtractor(channels=[2, 0]).estimate(image)
        np.testing.assert_allclose(est.reshape(-1, 4).mean(0), [50, 0, 400, 0], atol=1.5)
        self.assertEqual([c["model"] for c in info["channels"]], ["constant", "skipped", "constant", "skipped"])

    def test_already_black_float32_channel_is_bit_identical_beside_a_corrected_one(self):
        # The black channel (exact zeros outside cells) must come back bit-identical while the other channel
        # in the same image is corrected; this is the protein-placeholder contract.
        mask = _cells()
        rng = np.random.default_rng(2)
        image = np.stack([(mask * rng.gamma(4, 100, mask.shape)).astype(np.float32),
                          rng.poisson(200 + mask * 900).astype(np.float32)], -1)
        before = image.copy()
        clean = BackgroundSubtractor().transform(image)
        np.testing.assert_array_equal(image, before)
        np.testing.assert_array_equal(clean[..., 0], image[..., 0])
        self.assertLess(abs(float(np.median(clean[..., 1][~mask]))), 15.0)   # ~ one Poisson width at 200

    def test_dithering_never_reaches_the_output(self):
        # Integer channels are dithered only for estimation; the background is smooth, so for a constant field
        # the clean output must be X minus one spatially constant value (no per-pixel noise added).
        image = np.random.default_rng(3).poisson(120, (128, 128, 1)).astype(np.uint16)
        clean, est = BackgroundSubtractor(model="constant").transform(image, return_background=True)
        self.assertEqual(float(est.max() - est.min()), 0.0)
        pos = clean > 0
        np.testing.assert_allclose(image[pos].astype(np.float64) - clean[pos], float(est.flat[0]), atol=1e-3)


if __name__ == "__main__":
    unittest.main()
