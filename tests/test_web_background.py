"""Crop-level background removal: per-channel provenance, padding geometry and the HTTP flag.

Expected values come from how the synthetic planes are generated (known per-channel offsets, known cell mask,
known padding of a centred non-square image), not from the code under test.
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
from scipy import ndimage

from proticelli_web.app import create_app
from proticelli_web.imaging import prepare_reference_channels
from tests.test_web_imaging import ROLES, offset_cells


def discs(height, width):
    """Mask of four cells spread over a height x width field."""
    yy, xx = np.mgrid[:height, :width]
    radius = 0.09 * min(height, width)
    mask = np.zeros((height, width), bool)
    for fy, fx in ((0.3, 0.3), (0.3, 0.7), (0.7, 0.35), (0.65, 0.7)):
        mask |= (yy - fy * height) ** 2 + (xx - fx * width) ** 2 < radius ** 2
    return mask


class BackgroundRemovalProvenanceTests(unittest.TestCase):
    def test_manifest_background_summary_is_labelled_by_channel(self):
        # Distinct offsets per channel (100, 300, 900 counts) under the same cells: each role's recorded level and
        # median removed background must be its own offset, and each channel must come out black between the
        # cells. With equal offsets in every channel, a summary attached to the wrong channel would go unnoticed.
        cells = discs(512, 512)
        rng = np.random.default_rng(3)
        offsets = dict(zip(ROLES, (100, 300, 900)))
        planes = {role: rng.poisson(offsets[role] + 2000 * cells).astype(np.uint16) for role in ROLES}
        prepared, manifest = prepare_reference_channels(planes, pixel_size_um=0.1067, resample=False,
                                                        remove_background=True)
        gaps = ~ndimage.binary_dilation(cells, iterations=3)
        for index, role in enumerate(ROLES):
            with self.subTest(role=role):
                summary = manifest["background_removal"]["channels"][role]
                self.assertLess(abs(summary["level"] - offsets[role]), 3 * np.sqrt(offsets[role]))
                self.assertLess(abs(summary["removed_median"] - offsets[role]), 3 * np.sqrt(offsets[role]))
                self.assertLess(float(np.median(prepared[..., index][gaps])), 0.5 * np.sqrt(offsets[role]))
                self.assertLess(abs(float(prepared[..., index][cells].mean()) - 2000), 0.02 * 2000)

    def test_estimate_follows_the_window_of_a_non_square_image(self):
        # A 300 x 420 image centred in the 512 canvas has 106 px of padding above and below and 46 px left and
        # right. The estimate must use exactly that window: a window transposed or misplaced would take in padding
        # zeros (about 29 % of its pixels), every channel would count as already black, and the offset would stay.
        cells = discs(300, 420)
        rng = np.random.default_rng(4)
        planes = {role: rng.poisson(300 + 2000 * cells).astype(np.uint16) for role in ROLES}
        prepared, manifest = prepare_reference_channels(planes, pixel_size_um=0.1067, resample=False,
                                                        remove_background=True)
        image = prepared[106:406, 46:466]
        padding = np.ones((512, 512), bool)
        padding[106:406, 46:466] = False
        gaps = ~ndimage.binary_dilation(cells, iterations=3)
        for index, role in enumerate(ROLES):
            with self.subTest(role=role):
                self.assertNotEqual(manifest["background_removal"]["channels"][role]["model"], "black")
                self.assertLess(float(np.median(image[..., index][gaps])), 0.5 * np.sqrt(300))
                self.assertEqual(float(prepared[..., index][padding].max()), 0.0)

    def test_small_image_with_an_uneven_background_gets_a_fitting_surface(self):
        # A 250 px image in the 512 canvas with a curved background, 300 counts at one corner rising to 1193 at the
        # opposite one. Estimated on its own, the image supports a curved surface and the background is removed
        # everywhere between the cells; with blocks sized from the 512 canvas it got a flat level that left about
        # 200 counts in place. Between the cells only noise may remain (median under half a Poisson width).
        yy, xx = np.mgrid[:250, :250] / 249.0
        background = 300 + 893 * (xx ** 2 + yy ** 2) / 2
        cells = discs(250, 250)
        rng = np.random.default_rng(6)
        planes = {role: rng.poisson(background + 2000 * cells).astype(np.uint16) for role in ROLES}
        prepared, manifest = prepare_reference_channels(planes, pixel_size_um=0.1067, resample=False,
                                                        remove_background=True)
        pad = manifest["crop"]["padding"]
        image = prepared[pad["top"]:512 - pad["bottom"], pad["left"]:512 - pad["right"]]
        gaps = ~ndimage.binary_dilation(cells, iterations=3)
        for index, role in enumerate(ROLES):
            with self.subTest(role=role):
                self.assertLess(float(np.median(image[..., index][gaps])), 0.5 * np.sqrt(float(background.mean())))

    def test_removed_median_covers_only_the_image_window_of_an_off_centre_crop(self):
        # A 300 px field with a left-to-right ramp of 200 + 0.8 x counts, cropped at its left edge (crop_x=-200):
        # the image fills canvas columns 200..499, with 200 px of padding on the left and 12 px on the right. The
        # ramp's median over the image is 200 + 0.8 * 149.5 = 319.6 counts; a surface carried into the lopsided
        # padding would give a median far from that.
        yy, xx = np.mgrid[:300, :300]
        cells = np.zeros((300, 300), bool)
        for fy, fx in ((0.3, 0.3), (0.7, 0.7)):
            cells |= (yy - fy * 300) ** 2 + (xx - fx * 300) ** 2 < 30 ** 2
        rng = np.random.default_rng(5)
        planes = {role: rng.poisson(200 + 0.8 * xx + 2000 * cells).astype(np.uint16) for role in ROLES}
        _, manifest = prepare_reference_channels(planes, pixel_size_um=0.1067, resample=False, crop_x=-200,
                                                 remove_background=True)
        self.assertEqual(manifest["crop"]["padding"]["left"], 200)
        self.assertEqual(manifest["crop"]["padding"]["right"], 12)
        for role in ROLES:
            with self.subTest(role=role):
                self.assertLess(abs(manifest["background_removal"]["channels"][role]["removed_median"] - 319.6), 10)


    def test_signal_on_the_image_border_survives_and_the_padding_stays_black(self):
        # A 300 x 420 image (centred: 106 px of padding above and below, 46 px left and right) with a 300-count
        # offset and a 1 px frame of 2000 extra counts on its outermost rows and columns. After removal the frame
        # must keep about 2000 counts on all four sides, and the padding rows and columns touching it must be 0.
        # A window off by one pixel drops one side of the frame to 0 or carries counts into the padding.
        frame = np.zeros((300, 420), bool)
        frame[[0, -1], :] = True
        frame[:, [0, -1]] = True
        rng = np.random.default_rng(7)
        planes = {role: rng.poisson(300 + 2000 * frame).astype(np.uint16) for role in ROLES}
        prepared, _ = prepare_reference_channels(planes, pixel_size_um=0.1067, resample=False, remove_background=True)
        sides = {"top": prepared[106, 47:465], "bottom": prepared[405, 47:465],
                 "left": prepared[107:405, 46], "right": prepared[107:405, 465]}
        padding = {"above": prepared[105, :], "below": prepared[406, :],
                   "left": prepared[:, 45], "right": prepared[:, 466]}
        for index, role in enumerate(ROLES):
            for side, values in sides.items():
                with self.subTest(role=role, side=side):
                    self.assertLess(abs(float(values[..., index].mean()) - 2000), 0.02 * 2000)
            for side, values in padding.items():
                with self.subTest(role=role, padding=side):
                    self.assertEqual(float(values[..., index].max()), 0.0)


class BackgroundRemovalHttpTests(unittest.TestCase):
    def test_assemble_endpoint_threads_the_remove_background_flag(self):
        # The GUI checkbox reaches prepare_reference_channels only through POST /api/inputs/assemble. With the flag
        # the stored crop has the 300-count offset removed between the cells; without it the crop is the raw counts.
        planes, cells = offset_cells(512)
        payload = io.BytesIO()
        tifffile.imwrite(payload, np.stack([planes[role] for role in ROLES]), photometric="minisblack")
        gaps = ~ndimage.binary_dilation(cells, iterations=3)
        with tempfile.TemporaryDirectory(dir=Path.cwd()) as directory:
            with patch.dict(os.environ, {"PROTICELLI_WEB_DATA_DIR": directory, "PROTICELLI_WEB_MODE": "demo"}):
                app = create_app()
            with TestClient(app) as client:
                upload = client.post("/api/uploads",
                                     files=[("files", ("cells.tiff", payload.getvalue(), "image/tiff"))])
                self.assertEqual(upload.status_code, 201, upload.text[:300])
                mapping = {role: {"file_index": 0, "plane_index": index} for index, role in enumerate(ROLES)}
                for remove in (True, False):
                    with self.subTest(remove_background=remove):
                        response = client.post("/api/inputs/assemble", json={
                            "upload_id": upload.json()["id"], "mapping": mapping, "pixel_size_um": 0.1067,
                            "remove_background": remove})
                        self.assertEqual(response.status_code, 201, response.text[:300])
                        record = response.json()
                        self.assertIs(record["preprocessing"]["background_removal"]["applied"], remove)
                        stored = np.load(Path(directory) / "inputs" / f"{record['id']}.npy")
                        median_gap = float(np.median(stored[..., 0][gaps]))
                        if remove:
                            self.assertLess(median_gap, 0.5 * np.sqrt(300))
                        else:
                            self.assertGreater(median_gap, 300 - 3 * np.sqrt(300))


if __name__ == "__main__":
    unittest.main()
