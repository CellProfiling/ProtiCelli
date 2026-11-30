"""Functional tests of BackgroundSubtractor / proticelli.data.background on synthetic fluorescence fields.

Every expected value comes from how the image was built (known background surface, known cell mask,
Poisson noise of width sqrt(lambda)), from a physical invariance (camera gain, pedestal, storage dtype),
from the documented contract in the README / docstrings, or from an independent oracle computed here.
Errors are measured in local Poisson noise widths, sigma = sqrt(true background).

Two expectations are stated as the method's documented limits (compact glow, pedestal rounding).
"""

import unittest

import numpy as np
from scipy.interpolate import RegularGridInterpolator

from proticelli.data import BackgroundSubtractor, ImageNormalizer, center_crop_or_pad


# ---------------------------------------------------------------------------
# Synthetic field builders
# ---------------------------------------------------------------------------

def disc_cells(h, w, n, radius, seed):
    """Boolean mask of n uniformly placed discs (cells) that lie fully inside the field."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[:h, :w]
    mask = np.zeros((h, w), bool)
    for _ in range(n):
        cy, cx = rng.uniform(radius, h - radius), rng.uniform(radius, w - radius)
        mask |= (yy - cy) ** 2 + (xx - cx) ** 2 < radius ** 2
    return mask


def uv(h, w):
    """Field coordinates scaled to [-1, 1] along x (u) and y (v)."""
    yy, xx = np.mgrid[:h, :w]
    return 2 * xx / max(w - 1, 1) - 1, 2 * yy / max(h - 1, 1) - 1


def poisson_counts(mean, seed, dtype=np.uint16):
    """Integer camera counts drawn as Poisson(mean)."""
    return np.random.default_rng(seed).poisson(mean).astype(dtype)


def noise_units(est, truth):
    """Error of an estimated background in local Poisson widths."""
    return (est - truth) / np.sqrt(truth)


# ---------------------------------------------------------------------------
# 1. Known background shapes
# ---------------------------------------------------------------------------

class BackgroundShapeTests(unittest.TestCase):
    def test_quadratic_vignette_is_recovered_within_half_a_noise_width(self):
        """A radial quadratic fall-off is inside the model family, so it must be recovered almost exactly.

        Truth = level * (1 - 0.2 (u^2 + v^2)), i.e. 40 % darker in the corners. A 6-term quadratic fitted to
        > 30,000 background pixels has a statistical error of about sigma * sqrt(6 / 30000) = 0.014 sigma, so
        anything near half a noise width, under cells or in the extrapolated corners, would be a bias.
        """
        h = w = 256
        u, v = uv(h, w)
        levels = np.array([400.0, 150.0, 60.0])
        truth = (1 - 0.2 * (u ** 2 + v ** 2))[..., None] * levels
        for density, (n, radius) in {"sparse": (10, 16), "moderate": (40, 18)}.items():
            with self.subTest(density=density):
                mask = disc_cells(h, w, n, radius, seed=4)
                image = poisson_counts(truth + mask[..., None] * np.array([800.0, 300.0, 1200.0]), seed=7)
                est, info = BackgroundSubtractor().estimate(image)
                for c in range(3):
                    self.assertIn(info["channels"][c]["model"], ("quadratic", "mesh"))
                    err = noise_units(est[..., c], truth[..., c])
                    self.assertLess(float(np.abs(err).max()), 0.5, (density, c))

    def test_plane_gradient_is_not_capped_at_the_bright_corner(self):
        """An exact plane under sparse cells must be followed to the field corner, not clipped.

        The background is 100 -> 310 counts across the field (plane in u and v). A plane fitted to ~50,000
        pixels has negligible statistical error, so a systematic shortfall of more than one noise width on
        pixels that are visibly background is a bias: the module docstring caps the background at the
        highest background actually observed, per block over its full extent, not at block centres.
        """
        h = w = 256
        u, v = uv(h, w)
        truth = 100 + 150 * (u + 1) / 2 + 60 * (v + 1) / 2
        for seed in range(5):
            with self.subTest(seed=seed):
                mask = disc_cells(h, w, 10, 16, seed=seed)
                image = poisson_counts(truth[..., None] + mask[..., None] * 800.0, seed=seed + 10)
                est, info = BackgroundSubtractor().estimate(image)
                err = noise_units(est[..., 0], truth)
                self.assertIn(info["channels"][0]["model"], ("plane", "quadratic", "mesh"))
                self.assertLess(float(np.abs(err).mean()), 0.1)
                self.assertGreater(float(err[~mask].min()), -1.0,
                                   f"capped_fraction={info['channels'][0]['capped_fraction']:.3f}")

    def test_broad_glow_is_mostly_removed(self):
        """A broad smooth glow (sigma 90 px on a 256 px field, +60 % at its peak) is mostly subtracted.

        A constant background would leave a residual RMS equal to the glow's own standard deviation; the
        mesh/quadratic models must remove at least half of it, without over-subtracting anywhere by more
        than one noise width.
        """
        h = w = 256
        yy, xx = np.mgrid[:h, :w]
        truth = 100 + 60 * np.exp(-((xx - 128) ** 2 + (yy - 128) ** 2) / (2 * 90 ** 2))
        mask = disc_cells(h, w, 10, 16, seed=4)
        image = poisson_counts(truth[..., None] + mask[..., None] * np.array([800.0, 300.0]), seed=7)
        est, _ = BackgroundSubtractor().estimate(image)
        for c in range(2):
            residual = np.sqrt(np.mean((est[..., c] - truth) ** 2))
            self.assertLess(residual / truth.std(), 0.5, c)
            self.assertLess(float(noise_units(est[..., c], truth).max()), 1.0, c)

    def test_half_field_glow_is_mostly_removed_and_never_over_subtracted(self):
        """A glow doubling the background over half the field is mostly subtracted, never over-subtracted.

        Glow: +100 counts over a 100-count floor, Gaussian sigma 60 px (FWHM 141 px, 55 % of the field width),
        sparse cells (11 % of the field). The oracle is a plain 32 px block mesh: per block, the mean of the
        truly non-cell pixels, bilinearly interpolated (and linearly extrapolated) from block centres. It
        uses the true cell mask but the same noisy counts, and it shows the data determine the glow; the
        estimator must remove at least a quarter of the glow's variation. A glow this compact is hard to tell
        from a large dim cell, so its core may be left partly in place (documented limit; residual/std about
        0.7 and peak error about -4 sigma here), but nowhere may the estimate exceed the truth by more than
        1 sigma.
        """
        h = w = 256
        yy, xx = np.mgrid[:h, :w]
        truth = 100 + 100 * np.exp(-((xx - 128) ** 2 + (yy - 128) ** 2) / (2 * 60 ** 2))
        mask = disc_cells(h, w, 10, 16, seed=4)
        image = poisson_counts(truth[..., None] + mask[..., None] * np.array([800.0, 300.0]), seed=7)

        block = 32
        centres = np.arange(block / 2 - 0.5, h, block)
        grid = np.array([[image[i:i + block, j:j + block, 0][~mask[i:i + block, j:j + block]].mean()
                          for j in range(0, w, block)] for i in range(0, h, block)])
        oracle = RegularGridInterpolator((centres, centres), grid, bounds_error=False, fill_value=None)(
            np.stack([yy.ravel(), xx.ravel()], axis=1)).reshape(h, w)
        oracle_ratio = np.sqrt(np.mean((oracle - truth) ** 2)) / truth.std()
        self.assertLess(oracle_ratio, 0.25)                    # premise: the glow is recoverable from the data

        est, info = BackgroundSubtractor().estimate(image)
        ratio = np.sqrt(np.mean((est[..., 0] - truth) ** 2)) / truth.std()
        peak_error = float(noise_units(est[128, 128, 0], truth[128, 128]))
        detail = (f"residual/std={ratio:.2f} (oracle {oracle_ratio:.2f}), peak error={peak_error:.1f} sigma, "
                  f"background_fraction={info['channels'][0]['background_fraction']:.2f} "
                  f"(true non-cell share {1 - mask.mean():.2f})")
        self.assertLess(ratio, 0.8, detail)
        self.assertGreater(peak_error, -5.0, detail)          # regression guard on how much of the core is left
        self.assertLess(float(noise_units(est[..., 0], truth).max()), 1.0, detail)

    def test_gradients_follow_the_right_axes_on_a_non_square_field(self):
        """On a 160 x 288 field, an x-ramp, a y-ramp and a constant come back along the right axes.

        Each channel's estimate is regressed on (1, x, y) with numpy least squares; the fitted ramp across
        the field must match the built one (120 counts) within 10 % and the cross-axis ramp must be below
        5 counts (about 0.4 sigma). A swapped H/W or u/v anywhere would put the ramp on the wrong axis.
        """
        h, w = 160, 288
        yy, xx = np.mgrid[:h, :w]
        truth = np.stack([100 + 120 * xx / (w - 1), 100 + 120 * yy / (h - 1), np.full((h, w), 150.0)], -1)
        mask = disc_cells(h, w, 8, 14, seed=5)
        image = poisson_counts(truth + mask[..., None] * np.array([700.0, 900.0, 500.0]), seed=6)
        est, _ = BackgroundSubtractor().estimate(image)
        design = np.stack([np.ones(h * w), xx.ravel() / (w - 1), yy.ravel() / (h - 1)], axis=1)
        expected = {0: (120.0, 0.0), 1: (0.0, 120.0), 2: (0.0, 0.0)}
        for c, (ramp_x, ramp_y) in expected.items():
            _, bx, by = np.linalg.lstsq(design, est[..., c].ravel().astype(float), rcond=None)[0]
            for fitted, built in ((bx, ramp_x), (by, ramp_y)):
                tolerance = 0.1 * built if built else 5.0
                self.assertLess(abs(fitted - built), tolerance, (c, bx, by))
            self.assertLess(float(np.abs(noise_units(est[..., c], truth[..., c])).mean()), 0.15, c)


# ---------------------------------------------------------------------------
# 2. Physical invariances
# ---------------------------------------------------------------------------

def _float_field(h=256, w=256, seed=0):
    """Non-integer float32 counts: Poisson(plane + cells) plus Gaussian read noise of 3 counts."""
    u, v = uv(h, w)
    truth = (100 + 80 * (u + 1) / 2 + 30 * (v + 1) / 2)[..., None] * np.array([1.0, 1.5])
    mask = disc_cells(h, w, 14, 16, seed=seed)
    rng = np.random.default_rng(seed + 1)
    image = rng.poisson(truth + mask[..., None] * np.array([600.0, 900.0])) + rng.normal(0, 3, truth.shape)
    return np.maximum(image, 0.5).astype(np.float32), truth


class InvarianceTests(unittest.TestCase):
    def test_camera_gain_scaling_scales_the_background(self):
        """Rescaling the counts (another camera gain or unit) rescales the background by the same factor.

        All thresholds are in noise widths, so the method is scale-free. For powers of two the scaling is
        exact in floating point and the result must agree to rounding; 1/65535 (a float image in [0, 1])
        must agree within 0.02 noise widths.
        """
        image, truth = _float_field()
        base, _ = BackgroundSubtractor().estimate(image)
        for factor, atol_sigmas in ((64.0, 1e-4), (1 / 64, 1e-4), (1 / 65535, 0.02)):
            with self.subTest(factor=factor):
                scaled, _ = BackgroundSubtractor().estimate((image * factor).astype(np.float32))
                diff = np.abs(scaled / factor - base) / np.sqrt(truth)
                self.assertLess(float(diff.max()), atol_sigmas)

    def test_uniform_pedestal_is_added_to_the_background(self):
        """Adding a uniform camera pedestal of 250 counts raises the background by exactly 250 counts.

        A pedestal carries no signal; every statistic the estimator uses (medians, MADs, percentiles,
        hysteresis on differences) is translation-equivariant, so only float32 rounding may differ. Rounding
        can move a pixel across a 3-sigma clipping boundary of the surface fit, so the bound is 0.02 noise
        widths rather than exact equality.
        """
        image, _ = _float_field()
        base, info = BackgroundSubtractor().estimate(image)
        raised, _ = BackgroundSubtractor().estimate(image + np.float32(250.0))
        sigma = np.array([ch["sigma"] for ch in info["channels"]])
        self.assertLess(float((np.abs(raised - 250.0 - base).max((0, 1)) / sigma).max()), 0.02)

    def test_quantized_float_input_matches_integer_counts(self):
        """Counts stored as floats in [0, 1] (counts / 65535, as skimage's img_as_float gives) behave like counts.

        The values carry the same information, so the background must agree (after rescaling) with the one
        estimated on the integer counts within 0.15 noise widths, and the reported noise width within 10 %.
        Low counts are the hard case: integer ties bias medians and MADs, which is why integer input is
        dithered before estimation.
        """
        h = w = 256
        mask = disc_cells(h, w, 12, 18, seed=0)
        for lam in (5.0, 20.0):
            with self.subTest(lam=lam):
                counts = poisson_counts(np.full((h, w, 2), lam) + mask[..., None] * np.array([300.0, 100.0]), seed=1)
                est_counts, info_counts = BackgroundSubtractor().estimate(counts)
                est_float, info_float = BackgroundSubtractor().estimate(counts / 65535.0)
                gap = abs(float(est_float[..., 0].mean()) * 65535 - float(est_counts[..., 0].mean()))
                s_counts = info_counts["channels"][0]["sigma"]
                s_float = info_float["channels"][0]["sigma"] * 65535
                detail = (f"background {est_counts[..., 0].mean():.2f} vs {est_float[..., 0].mean() * 65535:.2f}, "
                          f"sigma {s_counts:.2f} vs {s_float:.2f}, model {info_float['channels'][0]['model']}, "
                          f"background_fraction {info_counts['channels'][0]['background_fraction']:.2f} vs "
                          f"{info_float['channels'][0]['background_fraction']:.2f}")
                self.assertLess(gap / np.sqrt(lam), 0.15, detail)
                self.assertLess(abs(s_float / s_counts - 1), 0.10, detail)


# ---------------------------------------------------------------------------
# 3. Guarantees of the public API
# ---------------------------------------------------------------------------

class GuaranteeTests(unittest.TestCase):
    def test_bounds_hold_for_every_model_and_dtype(self):
        """For every model and input dtype: 0 <= clean <= input, background finite, >= 0 and float32.

        Also checks that a requested surface is honoured when background covers the field (plane and
        quadratic on a sparse-cell gradient field) and replaced by a constant on a one-block 40 x 40 image,
        as the README states.
        """
        h = w = 128
        u, _ = uv(h, w)
        truth = (40 + 60 * (u + 1) / 2)[..., None] * np.ones(3)
        mask = disc_cells(h, w, 6, 10, seed=2)
        counts = poisson_counts(np.minimum(truth + mask[..., None] * np.array([300.0, 120.0, 500.0]), 250), seed=3)
        for model in ("auto", "constant", "plane", "quadratic", "mesh"):
            for dtype in (np.uint8, np.uint16, np.float32, np.float64):
                with self.subTest(model=model, dtype=dtype.__name__):
                    image = counts.astype(dtype)
                    clean, bg = BackgroundSubtractor(model=model).transform(image, return_background=True)
                    self.assertEqual((clean.dtype, bg.dtype), (np.float32, np.float32))
                    self.assertTrue(np.isfinite(bg).all() and bg.min() >= 0)
                    self.assertGreaterEqual(float(clean.min()), 0.0)
                    self.assertTrue(np.all(clean <= image.astype(np.float32)))
        for model in ("plane", "quadratic"):
            _, info = BackgroundSubtractor(model=model).estimate(counts)
            self.assertEqual({ch["model"] for ch in info["channels"]}, {model})
            _, info = BackgroundSubtractor(model=model).estimate(counts[:40, :40])
            self.assertEqual({ch["model"] for ch in info["channels"]}, {"constant"})

    def test_storage_dtype_and_memory_layout_do_not_change_the_estimate(self):
        """The same counts as uint8, uint16, int32, int64, float32, float64, Fortran order or a strided view
        give the identical background; with cells saturated at 255 (uint8), the offset is still recovered.

        The offset is lambda = 12 counts; over ~30,000 background pixels its sampling error is ~0.02 counts,
        and dithering the medians costs about 1/6 count, so 0.5 count is a generous bound.
        """
        h = w = 192
        mask = disc_cells(h, w, 10, 14, seed=1)
        counts = np.minimum(poisson_counts(12.0 + mask[..., None] * np.array([400.0, 900.0]), seed=2,
                                           dtype=np.int64), 255)
        strided = np.zeros((h, 2 * w, 2), np.uint16)[:, ::2]
        strided[...] = counts
        variants = [counts.astype(t) for t in (np.uint8, np.uint16, np.int32, np.int64, np.float32, np.float64)]
        variants += [np.asfortranarray(counts.astype(np.uint16)), strided]
        reference, _ = BackgroundSubtractor().estimate(variants[0])
        for k, image in enumerate(variants[1:], 1):
            with self.subTest(variant=k, dtype=image.dtype.name):
                np.testing.assert_array_equal(BackgroundSubtractor().estimate(image)[0], reference)
                np.testing.assert_array_equal(image, counts)          # the input itself is never modified
        self.assertLess(float(np.abs(np.median(reference, axis=(0, 1)) - 12.0).max()), 0.5)

    def test_zero_fraction_threshold_is_inclusive(self):
        """A channel is left untouched from exactly ``zero_fraction`` exact zeros on, and corrected below it.

        10,000-pixel field, background 50 + N(0, 5) (no natural zeros). 100 dead pixels (1 %) make the
        channel "black": output bit-identical to the input, background 0. 99 dead pixels (0.99 %) do not:
        a background is estimated and subtracted (median above half the floor). With zero_fraction=0.2,
        10 % zeros still count as a corrected channel. (Accuracy next to dead pixels is tested separately.)
        """
        rng = np.random.default_rng(0)
        base = np.maximum(50 + rng.normal(0, 5, (100, 100, 1)), 0.1).astype(np.float32)
        order = rng.permutation(10_000)
        for n_zeros, zero_fraction, black in ((100, 0.01, True), (99, 0.01, False), (1000, 0.2, False)):
            with self.subTest(n_zeros=n_zeros, zero_fraction=zero_fraction):
                image = base.copy()
                image.reshape(-1)[order[:n_zeros]] = 0.0
                sub = BackgroundSubtractor(zero_fraction=zero_fraction)
                clean, bg = sub.transform(image, return_background=True)
                model = sub.estimate(image)[1]["channels"][0]["model"]
                if black:
                    self.assertEqual(model, "black")
                    np.testing.assert_array_equal(clean, image)
                    np.testing.assert_array_equal(bg, 0)
                else:
                    self.assertNotEqual(model, "black")
                    self.assertGreater(float(np.median(bg)), 25.0)

    def test_dead_pixels_below_the_black_threshold_do_not_cap_the_background(self):
        """Exact-zero pixels too few to make a channel "black" must not stop the subtraction around them.

        Floor 50 + N(0, 5). (a) 0.8 % scattered dead pixels in a 100 x 100 field; (b) a 30 x 30 zero-filled
        patch (a dead cluster or a missing stitching seam, 0.34 % of a 512 x 512 field). Dead pixels are
        neither background nor cells; the median of the live pixels is 50, so at least 99 % of the live
        pixels must get a background within one noise width (5 counts) of 50.
        """
        rng = np.random.default_rng(0)
        scattered = np.maximum(50 + rng.normal(0, 5, (100, 100, 1)), 0.1).astype(np.float32)
        scattered.reshape(-1)[rng.permutation(10_000)[:80]] = 0.0
        cluster = np.maximum(50 + rng.normal(0, 5, (512, 512, 1)), 0.1).astype(np.float32)
        cluster[100:130, 100:130] = 0.0
        for name, image in (("scattered 0.8 %", scattered), ("30 x 30 cluster", cluster)):
            with self.subTest(case=name):
                bg, info = BackgroundSubtractor().estimate(image)
                live = image[..., 0] > 0
                within = float((np.abs(bg[..., 0][live] - 50) <= 5).mean())
                self.assertNotEqual(info["channels"][0]["model"], "black")
                self.assertGreater(within, 0.99, f"min background {bg.min():.1f}, capped_fraction "
                                                 f"{info['channels'][0]['capped_fraction']:.3f}")

    def test_featureless_fields_become_black(self):
        """A field with no structure is pure background and must come out (almost) exactly black.

        Non-integer float constant: no noise, so the output must be exactly 0. Integer constant: the
        estimator dithers by +-0.5, so the remaining output is bounded by 0.5 count.
        """
        clean = BackgroundSubtractor().transform(np.full((64, 64, 2), 100.5, np.float32))
        np.testing.assert_array_equal(clean, 0)
        clean = BackgroundSubtractor().transform(np.full((64, 64, 2), 100, np.uint16))
        self.assertLessEqual(float(clean.max()), 0.5)

    def test_tiny_and_strip_shaped_images(self):
        """Images from 1 x 1 pixel to 4 x 1000 strips run, stay in bounds, and long strips find the offset.

        Offset lambda = 100 (sigma 10). Strips of >= 1500 pixels have a sampling error of the mean of about
        0.26 count, so the median background must be within 1 count of 100. A 5 x 300 strip and its
        transpose are the same data, so they must give transposed backgrounds.
        """
        for shape in [(1, 1), (2, 2), (1, 7), (17, 17), (5, 300), (300, 5), (4, 1000)]:
            with self.subTest(shape=shape):
                image = poisson_counts(np.full(shape + (2,), 100.0), seed=sum(shape))
                clean, bg = BackgroundSubtractor().transform(image, return_background=True)
                self.assertEqual(clean.shape, image.shape)
                self.assertTrue(np.isfinite(bg).all() and bg.min() >= 0)
                self.assertTrue(np.all((clean >= 0) & (clean <= image)))
                if image[..., 0].size >= 1500:
                    self.assertLess(float(np.abs(np.median(bg, axis=(0, 1)) - 100).max()), 1.0)
        rng = np.random.default_rng(9)
        strip = (100 + rng.normal(0, 10, (5, 300, 2))).astype(np.float32)
        a, _ = BackgroundSubtractor().estimate(strip)
        b, _ = BackgroundSubtractor().estimate(np.ascontiguousarray(strip.transpose(1, 0, 2)))
        np.testing.assert_allclose(b.transpose(1, 0, 2), a, atol=1e-3)

    def test_background_mask_separates_cells_from_background(self):
        """``background_mask`` holds almost no cell pixels and most of the true background.

        Cells are 800 counts over a 150-count floor (about 65 sigma), so under 0.5 % of cell pixels may be
        taken as background; the 1 px dilation and edge blur cost about 2 px around 12 cells of radius 18
        (~2,700 of ~53,000 background pixels), so at least 85 % of the true background must be kept. With a
        valid mask, no excluded pixel may be used.
        """
        mask = disc_cells(256, 256, 12, 18, seed=0)
        image = poisson_counts(150.0 + mask[..., None] * np.array([800.0, 300.0, 1200.0]), seed=1)
        valid = np.ones(mask.shape, bool)
        valid[:, :30] = False
        for v in (None, valid):
            with self.subTest(valid=v is not None):
                bm = BackgroundSubtractor().estimate(image, valid=v)[1]["background_mask"]
                self.assertEqual((bm.shape, bm.dtype), (mask.shape, np.dtype(bool)))
                self.assertLess(float(bm[mask].mean()), 0.005)
                usable = ~mask if v is None else (~mask & v)
                self.assertGreater(float(bm[usable].mean()), 0.85)
                if v is not None:
                    self.assertFalse(np.any(bm & ~v))


# ---------------------------------------------------------------------------
# 4. ``valid`` masks and batches
# ---------------------------------------------------------------------------

class ValidMaskTests(unittest.TestCase):
    def test_zero_padding_needs_a_valid_mask(self):
        """A raw field zero-padded from 200 to 256 px: with ``valid`` the field's background is removed as if
        there were no padding.

        Without ``valid`` the 39 % padding zeros make every channel "black" (documented zero_fraction rule)
        and the input comes back unchanged. With ``valid`` the padding must be ignored (README: "e.g. False
        on padding"): for a constant 120-count floor and for a 100 -> 300 x-gradient, the background on the
        field must be within 0.25 sigma of the truth on average and never more than 1 sigma low (on the
        unpadded field the estimator is within 0.03 sigma); the padding stays exactly 0 and is never used
        as background.
        """
        mask = disc_cells(200, 200, 10, 15, seed=3)
        u, _ = uv(200, 200)
        valid = np.zeros((256, 256), bool)
        valid[28:228, 28:228] = True
        for name, floor in (("constant", np.full((200, 200), 120.0)), ("gradient", 100 + 200 * (u + 1) / 2)):
            with self.subTest(floor=name):
                field = poisson_counts(floor[..., None] + mask[..., None] * np.array([700.0, 300.0]), seed=4)
                image = np.zeros((256, 256, 2), np.uint16)
                image[28:228, 28:228] = field

                clean, info = BackgroundSubtractor().transform(image), BackgroundSubtractor().estimate(image)[1]
                self.assertEqual({ch["model"] for ch in info["channels"]}, {"black"})
                np.testing.assert_array_equal(clean, image.astype(np.float32))

                clean, bg = BackgroundSubtractor().transform(image, valid=valid, return_background=True)
                info = BackgroundSubtractor().estimate(image, valid=valid)[1]
                self.assertNotIn("black", {ch["model"] for ch in info["channels"]})
                np.testing.assert_array_equal(clean[~valid], 0)
                self.assertFalse(np.any(info["background_mask"] & ~valid))
                for c in range(2):
                    err = noise_units(bg[28:228, 28:228, c], floor)
                    ch = info["channels"][c]
                    detail = (f"channel {c}: mean {err.mean():+.2f} sigma, min {err.min():+.2f} sigma, "
                              f"model {ch['model']}, adjustment {ch.get('adjustment')}")
                    self.assertLess(abs(float(err.mean())), 0.25, detail)
                    self.assertGreater(float(err.min()), -1.0, detail)

    def test_per_image_masks_in_a_batch(self):
        """An [N, H, W] mask applies image by image; a shared [H, W] mask applies to every image.

        Image A has a 5000-count junk band in its top 30 rows, image B in its left 40 columns, and the
        offsets differ (90 vs 300). Each batch result must equal the single-image call with that image's
        mask, and each offset must be recovered within 1 count on the valid pixels.
        """
        h = w = 192
        mask = disc_cells(h, w, 8, 14, seed=6)
        a = poisson_counts(90.0 + mask[..., None] * np.array([600.0, 250.0]), seed=7).astype(np.float32)
        b = poisson_counts(300.0 + mask[..., None] * np.array([600.0, 250.0]), seed=8).astype(np.float32)
        a[:30], b[:, :40] = 5000.0, 5000.0
        va, vb = np.ones((h, w), bool), np.ones((h, w), bool)
        va[:30], vb[:, :40] = False, False
        sub = BackgroundSubtractor()
        clean, bg = sub.transform(np.stack([a, b]), valid=np.stack([va, vb]), return_background=True)
        for i, (img, v, offset) in enumerate(((a, va, 90.0), (b, vb, 300.0))):
            np.testing.assert_array_equal(clean[i], sub.transform(img, valid=v))
            self.assertLess(float(np.abs(np.median(bg[i][v], axis=0) - offset).max()), 1.0, i)
        shared = va & vb
        batch = sub.transform(np.stack([a, b]), valid=shared)
        for i, img in enumerate((a, b)):
            np.testing.assert_array_equal(batch[i], sub.transform(img, valid=shared))

    def test_masked_out_pixels_are_still_background_subtracted(self):
        """Pixels excluded with ``valid`` (a 20 x 20 dust spot of 3000 counts) still lose the 150-count floor.

        README: "Subtraction still applies to every pixel." The dust pixels must come out as their input
        minus the true offset, within 1 count (the offset's own sampling error is ~0.1 count).
        """
        mask = disc_cells(256, 256, 10, 16, seed=8)
        image = poisson_counts(150.0 + mask[..., None] * np.array([700.0, 300.0]), seed=9).astype(np.float32)
        dust = np.zeros(mask.shape, bool)
        dust[200:220, 30:50] = True
        image[dust] = np.random.default_rng(10).poisson(3150.0, (dust.sum(), 2))
        valid = np.ones(mask.shape, bool)
        valid[190:230, 20:60] = False
        clean = BackgroundSubtractor().transform(image, valid=valid)
        self.assertLess(float(np.abs(clean[dust] - (image[dust] - 150.0)).max()), 1.0)


# ---------------------------------------------------------------------------
# 5. Joint (consensus) detection and channel selection
# ---------------------------------------------------------------------------

class ConsensusTests(unittest.TestCase):
    def test_dim_cytoplasm_is_protected_by_the_other_channels(self):
        """Cytoplasm only 5 counts (0.5 sigma) above a 100-count floor is kept out of that channel's background
        when another channel shows the cells, whether that channel is raw or already black.

        Cells cover 44 % of the field. If the dim signal entered the background, the median of the mixture
        0.56 N(100, 10) + 0.44 N(105, 10) would sit ~2.2 counts high; with joint detection the estimate must be
        within 0.5 count of 100. The single-channel run must show the bias (> 1 count) to prove the case is
        not trivially easy.
        """
        mask = disc_cells(256, 256, 40, 18, seed=4)
        image = poisson_counts(100.0 + mask[..., None] * np.array([800.0, 5.0]), seed=3)
        joint, _ = BackgroundSubtractor().estimate(image)
        alone, _ = BackgroundSubtractor(channels=[1]).estimate(image)
        pre_subtracted = image.copy()
        pre_subtracted[..., 0] = np.where(mask, image[..., 0], 0)
        black_detector, info = BackgroundSubtractor().estimate(pre_subtracted)
        self.assertEqual(info["channels"][0]["model"], "black")
        self.assertLess(abs(float(joint[..., 1].mean()) - 100), 0.5)
        self.assertLess(abs(float(black_detector[..., 1].mean()) - 100), 0.5)
        self.assertGreater(float(alone[..., 1].mean()) - 100, 1.0)

    def test_channel_subset_is_order_independent_and_equals_slicing(self):
        """``channels=(3, 1)`` equals ``(1, 3)`` and equals estimating the sliced image ``X[..., [3, 1]]``.

        The consensus mask is an OR over channels, so the order is irrelevant. Non-integer float data and a
        128 x 128 field avoid the order-dependent dither and pixel subsampling. Unselected channels must pass
        through bit-identically.
        """
        h = w = 128
        mask = disc_cells(h, w, 6, 12, seed=1)
        rng = np.random.default_rng(2)
        image = (np.array([60.0, 110.0, 80.0, 140.0]) + mask[..., None] * np.array([500.0, 300.0, 700.0, 200.0])
                 + rng.normal(0, 6, (h, w, 4))).astype(np.float32)
        sub31, sub13 = BackgroundSubtractor(channels=(3, 1)), BackgroundSubtractor(channels=(1, 3))
        clean31, bg31 = sub31.transform(image, return_background=True)
        _, bg13 = sub13.transform(image, return_background=True)
        np.testing.assert_allclose(bg31, bg13, atol=1e-4)
        sliced, _ = BackgroundSubtractor().estimate(image[..., [3, 1]])
        np.testing.assert_allclose(bg31[..., [3, 1]], sliced, atol=1e-4)
        np.testing.assert_array_equal(clean31[..., [0, 2]], image[..., [0, 2]])
        info = sub31.estimate(image)[1]
        self.assertEqual([ch["model"] for ch in info["channels"]][0::2], ["skipped", "skipped"])
        for c, offset in ((1, 110.0), (3, 140.0)):
            self.assertLess(abs(float(np.median(bg31[..., c])) - offset), 1.0)


# ---------------------------------------------------------------------------
# 6. Over-subtraction bounds and stitched fields
# ---------------------------------------------------------------------------

class OverSubtractionTests(unittest.TestCase):
    def test_stitched_tiles_per_tile_and_whole_field(self):
        """2 x 2 stitched tiles with offsets 80/160/240/320: per tile exact; as one field never over-subtracted.

        Per tile (the documented usage) each offset must come back within 0.5 sigma everywhere. Run on the
        whole field, a single surface cannot follow the steps, and the bounds must then err low: the darkest
        tile may not be over-subtracted by more than one noise width (the "nothing clearly below" check
        works at 2.5 smoothed widths, ~0.7 sigma).
        """
        offsets = np.array([[80.0, 160.0], [240.0, 320.0]])
        truth = np.kron(offsets, np.ones((128, 128)))
        mask = disc_cells(256, 256, 14, 14, seed=2)
        image = poisson_counts(truth[..., None] + mask[..., None] * np.array([900.0, 400.0]), seed=5)
        for i in range(2):
            for j in range(2):
                sl = (slice(128 * i, 128 * i + 128), slice(128 * j, 128 * j + 128))
                tile_bg, _ = BackgroundSubtractor().estimate(image[sl])
                err = (tile_bg - truth[sl][..., None]) / np.sqrt(offsets[i, j])
                self.assertLess(float(np.abs(err).max()), 0.5, (i, j))
        whole, _ = BackgroundSubtractor().estimate(image)
        dark = (slice(0, 128), slice(0, 128))
        over = (whole[dark] - 80.0) / np.sqrt(80.0)
        self.assertLess(float(np.median(over)), 1.0)

    def test_confluent_flat_cells_on_a_gradient_keep_their_signal(self):
        """Flat confluent cells (74-82 % cover) on a 20 -> 120 count x-gradient must not be over-subtracted.

        Same criterion as the existing constant-offset regression test: the mean kept cell signal may not
        drop more than half a Poisson width below the true gain, and at most 1 % of the field may be
        over-subtracted by more than 2 noise widths. The README promises that where gaps between confluent
        cells lie below the estimate, the channel is re-estimated from the gaps.
        """
        h = w = 256
        u, _ = uv(h, w)
        floor = 20 + 100 * (u + 1) / 2
        gains = np.array([200.0, 60.0, 400.0, 100.0])
        for seed in range(4):
            mask = disc_cells(h, w, 90, 24, seed=seed)
            image = poisson_counts(floor[..., None] + mask[..., None] * gains, seed=1 + seed)
            clean, bg = BackgroundSubtractor().transform(image, return_background=True)
            info = BackgroundSubtractor().estimate(image)[1]
            for c, gain in enumerate(gains):
                with self.subTest(seed=seed, channel=c):
                    ch = info["channels"][c]
                    kept = float(clean[..., c][mask].mean())
                    over = float((noise_units(bg[..., c], floor) > 2).mean())
                    detail = (f"cover={mask.mean():.2f} model={ch['model']} adjustment={ch.get('adjustment')} "
                              f"initial={ch.get('initial_model')} kept={kept:.1f}/{gain:.0f} over2sigma={over:.3f}")
                    self.assertGreater(kept, gain - 0.5 * np.sqrt(gain + floor.mean()), detail)
                    self.assertLess(over, 0.01, detail)


# ---------------------------------------------------------------------------
# 7. Diagnostics
# ---------------------------------------------------------------------------

class DiagnosticsTests(unittest.TestCase):
    def test_reported_sigma_is_the_poisson_noise_width(self):
        """``info[...]["sigma"]`` is the background noise width (docstring step 2; used as "noise widths" by
        the caps), which for Poisson counts is sqrt(lambda + 1/12) after the +-0.5 dither.

        Constant 400-count floor: sigma must be 20.0 within 5 %. Plane floor 100 -> 310: the noise width is
        10 to 17.6 counts everywhere, so sigma may not exceed 1.25 x 17.6 = 22 counts; the spread of the
        gradient itself is not noise.
        """
        h = w = 256
        u, v = uv(h, w)
        mask = disc_cells(h, w, 10, 16, seed=4)
        floors = {"constant": np.full((h, w), 400.0), "plane": 100 + 150 * (u + 1) / 2 + 60 * (v + 1) / 2}
        for name, floor in floors.items():
            with self.subTest(floor=name):
                image = poisson_counts(floor[..., None] + mask[..., None] * 800.0, seed=7)
                sigma = BackgroundSubtractor().estimate(image)[1]["channels"][0]["sigma"]
                if name == "constant":
                    self.assertLess(abs(sigma / np.sqrt(400 + 1 / 12) - 1), 0.05, sigma)
                else:
                    self.assertLess(sigma, 1.25 * np.sqrt(floor.max()), sigma)


# ---------------------------------------------------------------------------
# 8. Integration with ImageNormalizer / center_crop_or_pad, and failure handling
# ---------------------------------------------------------------------------

class PipelineAndFailureTests(unittest.TestCase):
    def test_pipeline_background_matches_padding_at_minus_one(self):
        """Raw 4-channel stack -> BackgroundSubtractor -> ImageNormalizer(16) -> center_crop_or_pad(512).

        Vignetted floors (200, 0, 300, 150 counts) under cells; channel 1 is the all-zero protein placeholder.
        After the pipeline the padding is exactly -1, the placeholder is exactly -1, the true background
        (cells eroded away by 3 px) has a median <= -0.97 like the padding, and cells keep their signal
        (median > -0.5). Without subtraction the background would sit near -0.8, which the control checks.
        """
        h = w = 300
        u, v = uv(h, w)
        vignette = 1 - 0.2 * (u ** 2 + v ** 2)
        mask = disc_cells(h, w, 14, 20, seed=11)
        floors = vignette[..., None] * np.array([200.0, 0.0, 300.0, 150.0])
        stack = poisson_counts(floors + mask[..., None] * np.array([800.0, 0.0, 1500.0, 500.0]), seed=12)
        stack[..., 1] = 0
        from scipy import ndimage
        background_px = ~ndimage.binary_dilation(mask, iterations=3)
        cell_px = ndimage.binary_erosion(mask, iterations=3)
        normalizer = ImageNormalizer(bit_depth=16)

        clean = BackgroundSubtractor().transform(stack)
        ready, meta = center_crop_or_pad(normalizer.transform(clean), return_metadata=True)
        top, _, left, _ = meta["padding_tblr"]
        field = np.zeros((512, 512), bool)
        field[top:top + h, left:left + w] = True
        np.testing.assert_array_equal(ready[~field], -1.0)
        np.testing.assert_array_equal(ready[..., 1], -1.0)
        inner = ready[top:top + h, left:left + w]
        for c in (0, 2, 3):
            self.assertLessEqual(float(np.median(inner[..., c][background_px])), -0.97, c)
            self.assertGreater(float(np.median(inner[..., c][cell_px])), -0.5, c)

        control = normalizer.transform(stack)
        self.assertGreater(float(np.median(control[..., 0][background_px])), -0.9)

    def test_misuse_is_rejected_with_clear_errors(self):
        """Normalized [-1, 1] images, inf, and mis-shaped masks are rejected; numpy scalars/arrays are accepted."""
        rng = np.random.default_rng(0)
        raw = rng.poisson(100.0, (64, 64, 4)).astype(np.uint16)
        normalized = ImageNormalizer(bit_depth=16).transform(raw)
        sub = BackgroundSubtractor()
        with self.assertRaisesRegex(ValueError, "negative"):
            sub.transform(normalized)
        bad = raw.astype(np.float32)
        bad[3, 3, 0] = np.inf
        with self.assertRaises(ValueError):
            sub.transform(bad)
        batch = np.stack([raw, raw])
        with self.assertRaisesRegex(ValueError, r"\(2, 64, 64\)"):
            sub.transform(batch, valid=np.ones((3, 64, 64), bool))
        with self.assertRaises(ValueError):
            sub.transform(raw, valid=np.ones((1, 64, 64), bool))
        with self.assertRaises(ValueError):
            BackgroundSubtractor(block_size=16.0)
        with self.assertRaisesRegex(ValueError, "channel"):
            BackgroundSubtractor(channels=[4]).transform(batch)
        reference = BackgroundSubtractor(channels=[0, 2], block_size=16).transform(raw)
        numpy_args = BackgroundSubtractor(channels=np.array([0, 2]), block_size=np.int64(16),
                                          zero_fraction=np.float32(0.01)).transform(raw)
        np.testing.assert_array_equal(numpy_args, reference)
        clean, bg = sub.fit(raw).fit_transform(raw, valid=np.ones((64, 64), bool), return_background=True)
        np.testing.assert_array_equal(bg, sub.estimate(raw)[0])


if __name__ == "__main__":
    unittest.main()
