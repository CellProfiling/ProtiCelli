"""Re-estimate logic of proticelli/data/background.py: the joint re-fit gate in ``_final_check``, the cap of the
re-fitted shape in ``_refit``, and the int64 guard of ``_quantum``. Expected values
are derived by hand from the documented rule or from how the synthetic input is built, never from the estimator.
"""

import unittest
import warnings
from unittest import mock

import numpy as np

import proticelli.data.background as B
from proticelli.data import BackgroundSubtractor

H = W = 256
EDGES = B._block_edges((H, W), 32)                    # 8 x 8 blocks of 32 x 32 px
N = H * W                                             # BELOW_SHARE * N = 327.7 px


class StubRefit:
    """Refit stand-in that records its calls and returns a flat surface at ``level``."""

    def __init__(self, level):
        self.level, self.masks = level, []

    def __call__(self, mask):
        self.masks.append(mask.copy())
        return np.full((H, W), self.level, np.float32), dict(model="constant")


def state(squares, cv_rms):
    """Flat background 100, unit 1, block noise 1 (noise 8); ``squares`` (y, x, side) lie 10 units below.
    cv_rms of the chosen 'mesh' model is in block-noise widths (CONTAMINATED = 10)."""
    smk = np.full((H, W), 100.0, np.float32)
    for y, x, s in squares:
        smk[y:y + s, x:x + s] = 90.0
    return dict(background=np.full((H, W), 100.0, np.float32), smk=smk, unit_map=np.ones((H, W), np.float32),
                valid=np.ones((H, W), bool), edges=EDGES, grid=np.full((8, 8), 100.0), noise=8.0,
                info=dict(model="mesh", cv_rms_mesh=float(cv_rms)))


def run_check(squares, cv_rms, joint):
    s = state(squares, cv_rms)
    refit = StubRefit(95.0)
    out = B._final_check(s["background"], s["smk"], s["unit_map"], s["valid"], s["edges"], s["grid"], s["noise"],
                         refit, s["info"], joint)
    return out, refit, s["info"]


ONE_SQUARE = [(40, 40, 6)]                                   # 36 px in one block: spread 1/64, 0.05 % of field
EIGHT_SQUARES = [(4 + 32 * j, 4 + 32 * j, 5) for j in range(8)]  # 8 x 25 = 200 px over 8/64 = 0.125 of blocks


def dense_field(cover, seed, floor=80.0):
    """Dense field: four-channel Poisson counts on a flat floor at a target cell cover (discs of radius 24,
    256 px); channels 0-2 show every cell, channel 3 every third. Returns HWC uint16 and the floor."""
    n = int(round(-np.log(1 - cover) * 256 * 256 / (np.pi * 24 ** 2)))
    rng = np.random.default_rng(500 + seed)
    yy, xx = np.mgrid[:256, :256]
    mask = np.zeros((256, 256), bool)
    expr = np.zeros((256, 256), bool)
    for i in range(n):
        cy, cx = rng.uniform(0, 256), rng.uniform(0, 256)
        d = (yy - cy) ** 2 + (xx - cx) ** 2 < 24 ** 2
        mask |= d
        expr |= d & (i % 3 == 0)
    sig = np.stack([mask * 200.0, mask * 60.0, mask * 400.0, expr * 120.0], -1)
    return np.random.default_rng(seed).poisson(floor + sig).astype(np.uint16)


class JoinedChannelGuarantees(unittest.TestCase):
    def test_guarantees_where_a_contaminated_channel_joins_the_refit(self):
        # Flat-80 field at 60 % cover, seed 8: channel 0 is contaminated by cells, with regions below on only
        # 0.46 % of the field (< BELOW_SHARE), so it is re-estimated only because it joins the joint re-fit
        # (left alone, 10 % of its field was > 2 widths over); channel 2 calls for the re-fit itself. Checks
        # the guarantees on that path: 0 <= clean <= float32(X), finite, input untouched, repeat calls
        # identical, batch image == single image (also for a mirrored image, whose rng stream differs), and
        # both re-estimated channels end within 2 widths of the floor on 99 % of pixels.
        img = dense_field(0.6, 8)
        X = np.stack([img, img[::-1, ::-1]])
        X0 = X.copy()
        sub = BackgroundSubtractor()
        clean, bg = sub.transform(X, return_background=True)
        _, infos = sub.estimate(X)
        np.testing.assert_array_equal(X, X0)
        np.testing.assert_array_equal(clean, sub.transform(X))
        self.assertTrue(np.isfinite(clean).all() and (clean >= 0).all() and (clean <= X.astype(np.float32)).all())
        for i in range(2):
            np.testing.assert_array_equal(sub.transform(X[i]), clean[i])
        joined = [c for c in (0, 2) if infos[0]["channels"][c].get("adjustment") == "refit_below"]
        self.assertEqual(joined, [0, 2])
        for c in joined:
            err = (bg[0][..., c] - 80.0) / np.sqrt(80.0)
            self.assertLess(float(np.percentile(err, 99)), 2.0)


def labelled_discs(h, w, n, radius, seed):
    """Union of n discs with uniform centres and the (last) disc label of each pixel."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[:h, :w]
    mask = np.zeros((h, w), bool)
    lab = np.zeros((h, w), int)
    for i in range(n):
        cy, cx = rng.uniform(0, h), rng.uniform(0, w)
        d = (yy - cy) ** 2 + (xx - cx) ** 2 < radius ** 2
        mask |= d
        lab[d] = i + 1
    return mask, lab


def confluent_on(floor, cover, disc_seed, noise_seed):
    """Four-channel Poisson counts (CHW for estimate_background) of radius-24 discs at a target cover on a
    given floor; gains 200 / 60 / 400 and 120 in every third cell."""
    n = int(round(-np.log(1 - cover) * 256 * 256 / (np.pi * 24 ** 2)))
    mask, lab = labelled_discs(256, 256, n, 24, disc_seed)
    expr = np.isin(lab, np.arange(1, n + 1)[np.arange(n) % 3 == 0])
    sig = np.stack([mask * 200.0, mask * 60.0, mask * 400.0, expr * 120.0], 0)
    return np.random.default_rng(noise_seed).poisson(floor[None] + sig).astype(np.uint16)


class RefitLoop(unittest.TestCase):
    def test_refit_cap_does_not_end_the_refit_loop_over_a_dark_edge(self):
        # Regression: confluent fields (68-76 % cover) on a steep ramp (10 -> 200) and on a vignette (corners at
        # 40 % of the centre). Re-estimated over several rounds, the background must end near the floor. Capping
        # a re-fitted constant at the cleaned plane once lowered the first rounds toward the plane, so fewer
        # gaps lay below them, the next constant was fitted to brighter gaps only and the loop stopped early:
        # 5.8 % / 1.4 % of the field > 2 widths over (p99 +5.4 / +2.3, max +6.7 / +5.1 widths) at the dark edge
        # or corners. Only a quadratic or mesh re-fit is capped.
        yy, xx = np.mgrid[:256, :256] / 255
        ramp = 10 + 190 * xx
        vignette = 150 * (1 - 1.2 * ((xx - .5) ** 2 + (yy - .5) ** 2))
        cases = [("ramp 10-200, cover 0.8", ramp, 0.8, 902, 2, 2),
                 ("vignette, cover 0.75", vignette, 0.75, 505, 5, 1)]
        for name, floor, cover, disc_seed, noise_seed, c in cases:
            bg, info = B.estimate_background(confluent_on(floor, cover, disc_seed, noise_seed))
            err = (bg[c] - floor) / np.sqrt(floor)
            with self.subTest(name, model=info["channels"][c]["model"], p99=round(float(np.percentile(err, 99)), 2)):
                self.assertEqual(info["channels"][c]["adjustment"], "refit_below")
                self.assertLess(float((err > 2).mean()), 0.01)


class JointGate(unittest.TestCase):
    """Joint re-fit gate: the regions below re-estimate a channel when another channel calls for it and this channel's
    regions are spread over JOINT_SPREAD_SHARE of its blocks or its surface is contaminated, even when they
    cover less than BELOW_SHARE of the field; they need at least MIN_AREA px."""

    def test_contaminated_channel_with_few_regions_below_joins_a_joint_refit(self):
        # 36 px below (< BELOW_SHARE * N = 328) in a channel whose held-out error is 20 block-noise widths:
        # re-estimated once (the stub's 95 removes every region below, so the loop stops after round 0).
        out, refit, info = run_check(ONE_SQUARE, cv_rms=20.0, joint=True)
        self.assertEqual(len(refit.masks), 1)
        self.assertEqual(int(refit.masks[0].sum()), 36)
        np.testing.assert_array_equal(out, np.full((H, W), 95.0, np.float32))
        self.assertEqual(info["adjustment"], "refit_below")
        self.assertEqual(info["initial_model"], "mesh")

    def test_without_a_joint_call_the_same_channel_is_left_alone(self):
        # Same state but no channel calls for a re-estimate: the BELOW_SHARE early return applies, and the
        # channel's own refit_needed is False (too few regions below for 'enough').
        out, refit, info = run_check(ONE_SQUARE, cv_rms=20.0, joint=False)
        self.assertEqual(refit.masks, [])
        np.testing.assert_array_equal(out, np.full((H, W), 100.0, np.float32))
        self.assertIsNone(info["adjustment"])

    def test_clean_surface_with_concentrated_regions_below_does_not_join(self):
        # Held-out error 5 block-noise widths (< CONTAMINATED) and spread 1/64 (< JOINT_SPREAD_SHARE): an
        # isolated dark spot in a well-fitted channel must not replace its background.
        out, refit, info = run_check(ONE_SQUARE, cv_rms=5.0, joint=True)
        self.assertEqual(refit.masks, [])
        np.testing.assert_array_equal(out, np.full((H, W), 100.0, np.float32))

    def test_spread_regions_below_join_even_under_below_share(self):
        # 200 px (< 328) over exactly 8/64 = JOINT_SPREAD_SHARE of the blocks, clean surface: joins.
        out, refit, info = run_check(EIGHT_SQUARES, cv_rms=5.0, joint=True)
        self.assertAlmostEqual(info["below_spread"], 0.125)
        self.assertEqual(len(refit.masks), 1)
        self.assertEqual(info["adjustment"], "refit_below")

    def test_regions_below_need_min_area(self):
        # A 19-px region is not a region (MIN_AREA = 20) and a 20-px one is: the gate's below.sum() >=
        # MIN_AREA clause and the hysteresis area rule agree at the boundary.
        s19 = state([], 20.0)
        s19["smk"][40, 40:59] = 90.0                                   # 1 x 19 strip
        s20 = state([], 20.0)
        s20["smk"][40, 40:60] = 90.0                                   # 1 x 20 strip
        calls = []
        for s in (s19, s20):
            refit = StubRefit(95.0)
            B._final_check(s["background"], s["smk"], s["unit_map"], s["valid"], s["edges"], s["grid"],
                           s["noise"], refit, s["info"], True)
            calls.append(len(refit.masks))
        self.assertEqual(calls, [0, 1])

    def test_joint_flag_comes_from_the_refit_needed_slot(self):
        # estimate_background takes _below_state(...)[3] as the joint vote: it must be refit_needed (True for a
        # spread over SPREAD_SHARE with >= BELOW_SHARE below), not the 'contaminated' slot [4].
        squares = [(4 + 32 * i, 4 + 32 * j, 8) for i in range(4) for j in range(8)]   # 32 x 64 px, spread 0.5
        s = state(squares, 0.0)
        res = B._below_state(s["background"], s["smk"], s["unit_map"], s["valid"], s["edges"], s["grid"],
                             s["noise"], s["info"])
        self.assertEqual(len(res), 5)
        self.assertEqual((res[3], res[4]), (True, False))
        s = state(ONE_SQUARE, 20.0)
        res = B._below_state(s["background"], s["smk"], s["unit_map"], s["valid"], s["edges"], s["grid"],
                             s["noise"], s["info"])
        self.assertEqual((res[3], res[4]), (False, True))


class RefitCap(unittest.TestCase):
    """A quadratic or mesh re-fit is capped at the plane fitted to the cleaned mask + CAP_SIGMAS * unit; a constant
    or plane re-fit is not (so that the next round still sees the darkest gaps)."""

    def run_refit(self, final_model="mesh", final_conservative=False, plane_model="plane"):
        # _bounded_surface is replaced by a stand-in whose 'plane' is the mean of xk over the mask it gets (so
        # the plane of the cleaned mask differs from the first one) and whose requested shape is a known bump,
        # labelled ``final_model``. Floor 100 (unit 1) with dim cells at 112 on 1/8 of the mask: first plane
        # 101.5, cleaned plane 100.
        yy, xx = np.mgrid[:H, :W]
        cells = (yy % 64 < 16) & (xx % 64 < 32)                     # 16 x 32 px every 64 x 64: 1/8 of the field
        xk = np.where(cells, 112.0, 100.0).astype(np.float32)
        bump = (100 + 10 * np.exp(-((yy - 128) ** 2 + (xx - 128) ** 2) / (2 * 40.0 ** 2))).astype(np.float32)
        seen = []

        def stub(xk_, smk_, unit_, bg, valid, nonzero, edges, noise, spread, model, rng):
            if model == "plane":
                seen.append(float(xk_[bg].mean()))
                return (np.full((H, W), seen[-1], np.float32), dict(model=plane_model, conservative_constant=False),
                        None)
            return bump, dict(model=final_model, conservative_constant=final_conservative), None

        unit_map = np.ones((H, W), np.float32)
        tail = (np.ones((H, W), bool), np.ones((H, W), bool), EDGES, 1.0, 1.0, "auto", np.random.default_rng(0))
        with mock.patch.object(B, "_bounded_surface", stub):
            out, info = B._refit((xk, xk, unit_map), tail, EDGES, np.random.default_rng(0))(np.ones((H, W), bool))
        return out, info, seen, bump

    def test_flexible_shape_is_capped_at_the_cleaned_plane(self):
        for final_model in ("quadratic", "mesh"):
            with self.subTest(final_model=final_model):
                out, info, seen, bump = self.run_refit(final_model)
                self.assertAlmostEqual(seen[0], 101.5, places=4)      # first plane, pulled up by the cells
                self.assertAlmostEqual(seen[-1], 100.0, places=4)     # plane of the cleaned mask
                np.testing.assert_allclose(out, np.minimum(bump, 100.0 + B.CAP_SIGMAS), rtol=0, atol=1e-5)
                self.assertEqual(info["model"], final_model)

    def test_constant_or_plane_shape_is_not_capped(self):
        for final_model in ("constant", "plane"):
            with self.subTest(final_model=final_model):
                out, info, _, bump = self.run_refit(final_model)
                np.testing.assert_array_equal(out, bump)

    def test_conservative_fallback_to_the_plane_is_unchanged(self):
        # A conservative-constant final with a supported plane returns that plane itself (no cap involved).
        out, info, seen, bump = self.run_refit("constant", final_conservative=True)
        np.testing.assert_allclose(out, 100.0, rtol=0, atol=1e-5)
        self.assertEqual(info["model"], "plane")

    def test_conservative_constant_without_a_supported_plane_is_not_capped(self):
        out, info, seen, bump = self.run_refit("constant", final_conservative=True, plane_model="constant")
        np.testing.assert_array_equal(out, bump)


class QuantumGuard(unittest.TestCase):
    """The integer branch of _quantum returns the gcd of the lower-half level spacings, or 1 when the
    levels do not fit int64 (no RuntimeWarning from the cast)."""

    def quantum(self, v):
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            return B._quantum(np.asarray(v))

    def test_gcd_of_level_spacings_below_the_guard(self):
        # Multiples of 16 offset by 2^50 (exact in float64, where the spacing at 2^50 is 1/4): step 16; at 2^61
        # float64 itself rounds to multiples of 512, which is then the lattice. 3 + multiples of 6: step 6.
        base = np.arange(0, 4000, dtype=np.float64)
        self.assertEqual(self.quantum(2.0 ** 50 + 16 * base), 16.0)
        self.assertEqual(self.quantum(2.0 ** 61 + 1024 * base), 1024.0)
        self.assertEqual(self.quantum(3 + 6 * base), 6.0)

    def test_levels_beyond_int64_give_a_unit_step_without_warning(self):
        # Integer-valued float64 at 2^62 and above, and float32 x 1e20 (all integers): 1.0, no cast warning.
        self.assertEqual(self.quantum(2.0 ** 62 + 2.0 ** 12 * np.arange(1000)), 1.0)
        self.assertEqual(self.quantum((np.arange(1, 1000) * 1e20).astype(np.float32)), 1.0)
        self.assertEqual(self.quantum(np.array([2.0 ** 70, 2.0 ** 71, 2.0 ** 72, 2.0 ** 73])), 1.0)

    def test_only_the_lower_half_is_cast(self):
        # Lower half: multiples of 4 below 4000; upper half: 1e20-scale integers. The guard looks at the
        # lower-half levels only, so the background lattice step 4 is still found (and nothing overflows).
        v = np.concatenate([4 * np.arange(1000.0), 1e20 * np.arange(1, 1001.0)])
        self.assertEqual(self.quantum(v), 4.0)

    def test_fewer_than_three_levels(self):
        self.assertEqual(self.quantum(np.array([7.0, 7.0, 8.0, 9e30])), 1.0)


if __name__ == "__main__":
    unittest.main()
