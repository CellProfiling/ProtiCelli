"""The GUI's preprocessing follows the package's Python pipeline (README sections 3-4).

BackgroundRemover, then ImageNormalizer, at the image's own pixel size, then ResolutionResampler, then
center_crop_or_pad. Independent bases: that pipeline run with the package's own classes on explicitly sliced arrays,
and skimage's resize used as a linear operator to find which source pixels each resampled pixel reads.
"""

from __future__ import annotations

import io
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import tifffile
from fastapi.testclient import TestClient
from skimage.transform import resize

from proticelli.data import (BackgroundRemover, ChannelAssembler, ImageNormalizer, ResolutionResampler,
                             center_crop_or_pad)
from proticelli_web.app import create_app
from proticelli_web.imaging import (NATIVE_PIXEL_SIZE_UM as NATIVE, ImageValidationError, _source_span,
                                    prepare_reference_channels)
from tests.test_web_imaging import ROLES


def cells_field(height, width, seed, dtype=np.uint16):
    """Poisson planes: per-channel offset, a gentle gradient, and cells on a lattice covering the whole field.

    Any sub-window holds both background and cells; channels differ in offset and signal, so a channel mix-up
    changes the result. uint8 planes use counts that stay below 255.
    """
    yy, xx = np.mgrid[:height, :width]
    cells = np.hypot((yy % 90) - 45, (xx % 110) - 55) < 22
    rng = np.random.default_rng(seed)
    offset, gradient, signal = (20, 0.03, 90) if dtype == np.uint8 else (200, 0.2, 1500)
    planes = {}
    for index, role in enumerate(ROLES):
        mean = offset * (1 + index) + gradient * xx + 0.5 * gradient * yy + signal * (1 + 0.3 * index) * cells
        planes[role] = np.minimum(rng.poisson(mean), np.iinfo(dtype).max).astype(dtype)
    return planes


def readme_pipeline(planes, pixel_size_um, *, remove_background, normalize, bit_depth=16, place=None):
    """The README's end-to-end preprocessing on whole planes, returning the [MT, nucleus, ER] 512 crop.

    ``place=(x, y)`` puts the resampled image at a GUI window offset instead of ``center_crop_or_pad``'s centring;
    only valid when the image lies wholly inside the window.
    """
    image = ChannelAssembler(has_protein=False).transform(dict(planes))
    if remove_background:
        image = BackgroundRemover().transform(image)
    if normalize:
        image = ImageNormalizer(bit_depth=bit_depth).transform(image)
    image = ResolutionResampler().transform(image, xy_resolution=pixel_size_um)
    pad = -1.0 if normalize else 0.0
    if place is None:
        return center_crop_or_pad(image, pad_value=pad)[..., [0, 2, 3]]
    x, y = place
    canvas = np.full((512, 512, 4), pad, np.float32)
    canvas[-y:-y + image.shape[0], -x:-x + image.shape[1]] = image
    return canvas[..., [0, 2, 3]]


class SourceSpanAgainstSkimageTests(unittest.TestCase):
    def test_span_contains_every_source_pixel_resize_reads_and_little_more(self):
        # skimage's resize (Gaussian anti-aliasing, then grid-mode linear zoom, mirrored edges) is linear, so
        # resizing an identity matrix along one axis gives its weight matrix: column j is the response to source
        # pixel j. For every window [max(0, x), min(T, x + 512)) the source pixels with a nonzero weight must lie
        # inside _source_span, which may overshoot by at most 2 px per side. Pixel sizes cover strong shrinking
        # (0.01 um, Gaussian radius ~19 px), shrinking with radius 0 (0.09 um), no change and strong enlarging;
        # lengths include odd and short ones, and windows flush with or past the edges. This guards the copy of
        # skimage's internals in _source_span against a scikit-image change.
        failures = []
        for length in (37, 257, 600, 1201):
            for pixel_size in (0.01, 0.0333, 0.05, 0.0707, 0.09, 0.1, 0.1067, 0.11, 0.16, 0.5, 3.0):
                scale = pixel_size / NATIVE
                target = max(1, int(round(length * scale)))
                if target * length > 3e7:  # the dense weight matrix would exceed ~240 MB
                    continue
                weights = resize(np.eye(length), (target, length), order=1, preserve_range=True,
                                 anti_aliasing=scale < 1)
                self.assertGreaterEqual(float(weights.min()), 0.0)
                offsets = {-256, -255, -1, 0, 1, target - 513, target - 512, target - 511, target - 257,
                           target - 256, (target - 512) // 2}
                for x in sorted(offsets):
                    if not -256 <= x <= target - 256:
                        continue
                    start, stop = max(0, x), min(target, x + 512)
                    lo, hi = _source_span(start, stop, length, target, scale < 1)
                    read = np.nonzero(weights[start:stop].any(axis=0))[0]
                    true_lo, true_hi = int(read.min()), int(read.max()) + 1
                    if not (lo <= true_lo and true_hi <= hi and true_lo - lo <= 2 and hi - true_hi <= 2):
                        failures.append((length, pixel_size, x, (lo, hi), (true_lo, true_hi)))
        self.assertEqual(failures, [])


class RegionIsolationTests(unittest.TestCase):
    def test_pixels_outside_the_source_region_never_reach_the_crop(self):
        # On a field larger than the window, removal and normalization use only the source pixels the window is
        # interpolated from (manifest["source_region"]). With the window past the far edges and past the near
        # edges, when shrinking with a Gaussian (0.05 um, radius 2) and when enlarging (0.16 um), replacing every
        # pixel outside that region by a 0/65535 checkerboard must leave the prepared crop bit-identical. The
        # region must stay within a few pixels of the window's footprint on the source.
        for pixel_size, (height, width) in ((0.05, (1300, 1250)), (0.16, (520, 540))):
            planes = cells_field(height, width, seed=11)
            scale = pixel_size / NATIVE
            th, tw = (round(n * scale) for n in (height, width))
            radius = int(4 * max(0.0, (1 / scale - 1) / 2) + 0.5) if scale < 1 else 0
            for x, y in ((tw - 300, th - 300), (-200, -100)):
                options = dict(pixel_size_um=pixel_size, resample=True, crop_x=x, crop_y=y,
                               remove_background=True, normalize=True, normalization_bit_depth=16)
                with self.subTest(pixel_size=pixel_size, x=x, y=y):
                    prepared, manifest = prepare_reference_channels(planes, **options)
                    region = manifest["source_region"]
                    inside = np.zeros((height, width), bool)
                    inside[region["y0"]:region["y1"], region["x0"]:region["x1"]] = True
                    checker = np.where(np.add.outer(np.arange(height), np.arange(width)) % 2 == 0,
                                       np.uint16(0), np.uint16(65535))
                    changed = {role: np.where(inside, plane, checker) for role, plane in planes.items()}
                    again, _ = prepare_reference_channels(changed, **options)
                    np.testing.assert_array_equal(again, prepared)
                    for lo, hi, start, length in (("x0", "x1", x, tw), ("y0", "y1", y, th)):
                        footprint = (min(length, start + 512) - max(0, start)) / scale
                        self.assertLessEqual(region[hi] - region[lo], footprint + 2 * (radius + 3))
                        self.assertGreaterEqual(region[hi] - region[lo], footprint - 2)


class PythonPipelineEquivalenceTests(unittest.TestCase):
    """A single-cell crop that fits the canvas must equal the README pipeline bit for bit."""

    def test_uint16_crops_at_three_pixel_sizes(self):
        # Model resolution (300 x 420, padded), enlarged at 0.16 um (240 x 300 -> 360 x 450) and shrunk at
        # 0.0707 um (404 x 462 -> 268 x 306), raw and normalized. Removing the background after resampling would
        # change its estimate, and normalizing the padded canvas would change the gains.
        for (height, width), pixel_size in (((300, 420), NATIVE), ((240, 300), 0.16), ((404, 462), 0.0707)):
            planes = cells_field(height, width, seed=height)
            for normalize in (False, True):
                with self.subTest(pixel_size=pixel_size, normalize=normalize):
                    prepared, manifest = prepare_reference_channels(
                        planes, pixel_size_um=pixel_size, resample=pixel_size != NATIVE, remove_background=True,
                        normalize=normalize, normalization_bit_depth=16 if normalize else None)
                    self.assertEqual(manifest["source_region"], {"x0": 0, "y0": 0, "x1": width, "y1": height})
                    np.testing.assert_array_equal(
                        prepared, readme_pipeline(planes, pixel_size, remove_background=True, normalize=normalize))

    def test_uint8_planes_shrunk_with_auto_bit_depth(self):
        # uint8 planes (an RGB PNG export) shrunk at 0.0707 um: the auto-detected depth must be 8 and the result
        # must equal BackgroundRemover -> ImageNormalizer(bit_depth=8) -> ResolutionResampler -> center_crop_or_pad.
        planes = cells_field(404, 462, seed=5, dtype=np.uint8)
        for remove, normalize in ((True, True), (True, False), (False, True)):
            with self.subTest(remove_background=remove, normalize=normalize):
                prepared, manifest = prepare_reference_channels(
                    planes, pixel_size_um=0.0707, resample=True, remove_background=remove, normalize=normalize)
                if normalize:
                    self.assertEqual(manifest["normalization"]["bit_depth"], 8)
                expected = readme_pipeline(planes, 0.0707, remove_background=remove, normalize=normalize, bit_depth=8)
                np.testing.assert_array_equal(prepared, expected)

    def test_mixed_dtypes_with_normalization(self):
        # Mixed planes are allowed only with normalization at a chosen depth. uint16 MT, uint8 nucleus and
        # float32-count ER enlarged at 0.16 um must equal the README pipeline on ChannelAssembler's promoted stack.
        base = cells_field(240, 300, seed=9)
        planes = {"microtubules": base["microtubules"],
                  "nucleus": np.minimum(base["nucleus"] // 8, 255).astype(np.uint8),
                  "er": base["er"].astype(np.float32)}
        for remove in (True, False):
            with self.subTest(remove_background=remove):
                prepared, _ = prepare_reference_channels(
                    planes, pixel_size_um=0.16, resample=True, remove_background=remove, normalize=True,
                    normalization_bit_depth=16)
                np.testing.assert_array_equal(
                    prepared, readme_pipeline(planes, 0.16, remove_background=remove, normalize=True))

    def test_dragged_window_places_the_pipeline_output(self):
        # A non-centered window that still contains the whole resampled image: the README pipeline up to
        # resampling, placed at the window offset, padded with -1 (or 0 when raw).
        planes = cells_field(404, 462, seed=3)  # 268 x 306 after shrinking from 0.0707 um
        for remove, normalize in ((True, True), (True, False), (False, True)):
            with self.subTest(remove_background=remove, normalize=normalize):
                prepared, manifest = prepare_reference_channels(
                    planes, pixel_size_um=0.0707, resample=True, crop_x=-150, crop_y=-30,
                    remove_background=remove, normalize=normalize, normalization_bit_depth=16 if normalize else None)
                self.assertEqual(manifest["crop"]["padding"], {"left": 150, "top": 30, "right": 56, "bottom": 214})
                expected = readme_pipeline(planes, 0.0707, remove_background=remove, normalize=normalize,
                                           place=(-150, -30))
                np.testing.assert_array_equal(prepared, expected)

    def test_channel_without_signal_and_flat_channel(self):
        # An unimaged (all-zero) ER channel and a flat MT channel without cells: removal leaves the zero channel
        # black and removes the flat level; the result must equal the README pipeline and keep ER at exactly -1.
        planes = cells_field(404, 462, seed=4)
        planes["er"] = np.zeros((404, 462), np.uint16)
        planes["microtubules"] = np.random.default_rng(1).poisson(400, (404, 462)).astype(np.uint16)
        prepared, _ = prepare_reference_channels(planes, pixel_size_um=0.0707, resample=True,
                                                 remove_background=True, normalize=True)
        np.testing.assert_array_equal(prepared[..., 2], -1.0)
        np.testing.assert_array_equal(
            prepared, readme_pipeline(planes, 0.0707, remove_background=True, normalize=True))

    def test_default_centring_of_odd_margins_matches_center_crop_or_pad(self):
        # center_crop_or_pad leaves (512 - w) // 2 pixels before the image, so an odd margin's extra pixel comes
        # after it. A 301 x 415 crop has odd margins on both axes; at model resolution and enlarged at 0.16 um
        # (201 x 277 -> 301 x 415) the default window must place it the same way.
        for pixel_size, (height, width) in ((NATIVE, (301, 415)), (0.16, (201, 277))):
            planes = cells_field(height, width, seed=8)
            with self.subTest(pixel_size=pixel_size):
                prepared, manifest = prepare_reference_channels(
                    planes, pixel_size_um=pixel_size, resample=pixel_size != NATIVE, remove_background=True,
                    normalize=True)
                self.assertEqual(manifest["crop"]["padding"], {"left": 48, "top": 105, "right": 49, "bottom": 106})
                np.testing.assert_array_equal(
                    prepared, readme_pipeline(planes, pixel_size, remove_background=True, normalize=True))

    def test_near_native_pixel_size_follows_the_resampler_tolerance(self):
        # ResolutionResampler returns the image unchanged within atol = 1e-3 um/px of 0.1067. At 0.1060 um with
        # Resample on, the README pipeline keeps a 404 x 462 crop at 404 x 462, and so must the GUI.
        planes = cells_field(404, 462, seed=6)
        prepared, manifest = prepare_reference_channels(planes, pixel_size_um=0.1060, resample=True,
                                                        remove_background=True, normalize=True)
        self.assertEqual(manifest["shape_before_crop"], [404, 462])
        self.assertIs(manifest["resampled"], False)  # requested, but within the tolerance, so not done
        np.testing.assert_array_equal(
            prepared, readme_pipeline(planes, 0.1060, remove_background=True, normalize=True))

    def test_unprocessed_resampling_equals_the_resampler_and_center_crop(self):
        # Without removal or normalization the GUI must equal ResolutionResampler -> center_crop_or_pad (pad 0):
        # shrinking, enlarging with odd margins, a field larger than the window, and the near-native no-op, which
        # keeps the source dtype.
        for dtype in (np.uint8, np.uint16):
            for (height, width), pixel_size in (((404, 462), 0.0707), ((201, 277), 0.16), ((1301, 1250), 0.05),
                                                ((300, 301), 0.1060)):
                planes = cells_field(height, width, seed=2, dtype=dtype)
                with self.subTest(dtype=dtype.__name__, pixel_size=pixel_size):
                    prepared, _ = prepare_reference_channels(planes, pixel_size_um=pixel_size, resample=True)
                    self.assertEqual(prepared.dtype, dtype if pixel_size == 0.1060 else np.float32)
                    np.testing.assert_array_equal(
                        prepared, readme_pipeline(planes, pixel_size, remove_background=False, normalize=False))

    def test_bit_depth_errors_come_before_the_background_estimate(self):
        # A bad or missing normalization bit depth must be refused before BackgroundRemover runs (seconds on a
        # large field), and after the negative-value check, which keeps its precedence.
        planes = cells_field(300, 300, seed=1)
        floats = {role: plane.astype(np.float32) for role, plane in planes.items()}
        cases = ((planes, 12, "must be 8 or 16"), (floats, None, "Choose 8- or 16-bit"))
        with patch("proticelli.data.BackgroundRemover.estimate", side_effect=AssertionError("estimate ran")):
            for given, depth, message in cases:
                with self.subTest(message=message):
                    with self.assertRaisesRegex(ImageValidationError, message):
                        prepare_reference_channels(given, pixel_size_um=NATIVE, resample=False,
                                                   remove_background=True, normalize=True,
                                                   normalization_bit_depth=depth)
            negative = {role: plane.copy() for role, plane in floats.items()}
            negative["er"][0, 0] = -1.0
            with self.assertRaisesRegex(ImageValidationError, "non-negative raw intensities"):
                prepare_reference_channels(negative, pixel_size_um=NATIVE, resample=False, remove_background=True,
                                           normalize=True)


class PaddingStaysOutWithoutResamplingTests(unittest.TestCase):
    def test_window_past_an_edge_is_processed_as_its_own_array(self):
        # Without resampling the region is exactly the window's image part. A window past the right edge and above
        # the top of a 700 x 800 field must equal the package steps on that explicitly sliced part, with -1 (or 0)
        # padding, and the recorded gains must be ImageNormalizer's gains on that part (the padded canvas, 41 %
        # exact zeros, would shift them).
        planes = cells_field(700, 800, seed=21)
        part = {role: plane[0:412, 500:800] for role, plane in planes.items()}
        for remove, normalize in ((True, True), (False, True), (True, False)):
            with self.subTest(remove_background=remove, normalize=normalize):
                prepared, manifest = prepare_reference_channels(
                    planes, pixel_size_um=NATIVE, resample=False, crop_x=500, crop_y=-100,
                    remove_background=remove, normalize=normalize)
                stack = ChannelAssembler(has_protein=False).transform(part)
                if remove:
                    stack = BackgroundRemover().transform(stack)
                expected = np.full((512, 512, 3), -1.0 if normalize else 0.0, np.float32)
                if normalize:
                    stack, gains = ImageNormalizer(bit_depth=16).transform(stack, return_gains=True)
                    recorded = manifest["normalization"]["gains"]
                    np.testing.assert_array_equal(
                        np.float32([recorded[k] for k in ("microtubules", "protein", "nucleus", "er")]), gains)
                expected[100:512, 0:300] = stack[..., [0, 2, 3]]
                np.testing.assert_array_equal(prepared, expected)


class AssembleHttpTests(unittest.TestCase):
    def test_resample_remove_and_normalize_over_http_equal_the_python_pipeline(self):
        # POST /api/inputs/assemble with resample, remove_background and normalize (auto and explicit 16-bit depth)
        # must store exactly the README pipeline's crop and record the whole image as source_region.
        height, width = 404, 462
        planes = cells_field(height, width, seed=13)
        expected = readme_pipeline(planes, 0.0707, remove_background=True, normalize=True)
        payload = io.BytesIO()
        tifffile.imwrite(payload, np.stack([planes[role] for role in ROLES]), photometric="minisblack")
        mapping = {role: {"file_index": 0, "plane_index": index} for index, role in enumerate(ROLES)}
        with tempfile.TemporaryDirectory(dir=Path.cwd()) as directory:
            with patch.dict(os.environ, {"PROTICELLI_WEB_DATA_DIR": directory, "PROTICELLI_WEB_MODE": "demo"}):
                app = create_app()
            with TestClient(app) as client:
                upload = client.post("/api/uploads",
                                     files=[("files", ("cells.tiff", payload.getvalue(), "image/tiff"))])
                self.assertEqual(upload.status_code, 201, upload.text[:300])
                for depth in (None, 16):
                    with self.subTest(normalization_bit_depth=depth):
                        response = client.post("/api/inputs/assemble", json={
                            "upload_id": upload.json()["id"], "mapping": mapping, "pixel_size_um": 0.0707,
                            "resample": True, "remove_background": True, "normalize": True,
                            "normalization_bit_depth": depth})
                        self.assertEqual(response.status_code, 201, response.text[:300])
                        preprocessing = response.json()["preprocessing"]
                        self.assertEqual(preprocessing["source_region"], {"x0": 0, "y0": 0, "x1": width, "y1": height})
                        self.assertEqual(preprocessing["normalization"]["bit_depth"], 16)
                        self.assertEqual(preprocessing["background_removal"]["stage"], "before_resampling")
                        stored = np.load(Path(directory) / "inputs" / f"{response.json()['id']}.npy")
                        np.testing.assert_array_equal(stored, expected)


if __name__ == "__main__":
    unittest.main()
