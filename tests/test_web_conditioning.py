"""Web GUI conditioning range through the real inference engine, with a weightless model.

Every case uploads or stores an input the way the GUI does, runs a job through ``JobManager`` and the real
``RealInferenceEngine`` wrapping ``Model.predict_with_reliability`` (VAE, UNet and sampler replaced by the
small boundaries of ``tests.test_core_regressions``), and reads the conditioning tensor the VAE encoder receives.
Expected values are hand-computed from the acquisition convention ``2 * counts / (2**bits - 1) - 1``, from
``2 * v - 1`` for unit-range floats, or are the stored normalized array itself; none are derived from
``_conditioning_range`` or ``source_bit_depth``.
"""

from __future__ import annotations

import io
import json
import tempfile
import time
import unittest
from pathlib import Path

import numpy as np
import tifffile
from PIL import Image
from scipy import ndimage
from skimage.transform import resize

from proticelli.data.preprocessing import _normalize_image_range
from proticelli_web.inference import RealInferenceEngine
from proticelli_web.service import InputStore, JobManager, UnreadableInputError, UploadStore
from tests.test_core_regressions import prediction_boundaries
from tests.test_web_imaging import ROLES, offset_cells

MAPPING = {role: {"file_index": 0, "plane_index": index}
           for index, role in enumerate(("microtubules", "nucleus", "er"))}


def raw_conditioning(value, bits):
    """Conditioning of raw counts by the package's acquisition-depth rule, computed in float64."""
    return 2.0 * value / (2 ** bits - 1) - 1.0


def tiff_bytes(array):
    """Encode planes as a minisblack multi-page TIFF, as microscopes export them."""
    payload = io.BytesIO()
    tifffile.imwrite(payload, array, photometric="minisblack")
    return payload.getvalue()


def rgb_png_bytes(values):
    """An 8-bit RGB PNG of constant 600 x 600 planes."""
    payload = io.BytesIO()
    Image.fromarray(np.dstack([np.full((600, 600), value, np.uint8) for value in values])).save(payload, "PNG")
    return payload.getvalue()


class RealEngineConditioningTests(unittest.TestCase):
    def setUp(self):
        self._directory = tempfile.TemporaryDirectory(dir=Path.cwd())
        self.addCleanup(self._directory.cleanup)
        self.root = Path(self._directory.name)
        self.inputs = InputStore(self.root / "inputs")
        self.uploads = UploadStore(self.root / "uploads", self.inputs)

    def assemble(self, files, **options):
        """Upload files and map planes 0, 1, 2 to MT, nucleus, ER as the channel mapper does."""
        session = self.uploads.add_files(files)
        options.setdefault("pixel_size_um", 0.08)
        options.setdefault("crop_x", None)
        options.setdefault("crop_y", None)
        return self.uploads.assemble(upload_id=session.id, mapping=MAPPING, **options)

    def condition(self, input_id, inputs=None):
        """Run one job through the real engine and return (job, [3, 512, 512] conditioning or None).

        The conditioning is what ``Model.predict_with_reliability`` hands to the VAE encoder, i.e. after the
        package's own range handling, so it is the value the checkpoint would actually see.
        """
        captured = []
        with prediction_boundaries() as model:
            encode = model._vae.encode

            def capture(condition):
                captured.append(condition.detach().cpu().numpy().copy())
                return encode(condition)

            model._vae.encode = capture
            # Skip __init__ (device probing, weights): set only what generate() reads; _select_precision then
            # returns early because the requested dtype matches.
            engine = RealInferenceEngine.__new__(RealInferenceEngine)
            engine._model = model
            engine.device, engine.dtype, engine.trajectory_batch_size = "cpu", "float32", 1
            manager = JobManager(self.root / f"runs-{input_id}", inputs or self.inputs, engine)
            try:
                job = manager.submit(input_id=input_id, protein="A", cell_line="C", num_samples=2,
                                     num_inference_steps=1, seed=0, pixel_size_um=0.08)
                deadline = time.time() + 60
                while job["status"] not in {"succeeded", "failed", "cancelled"}:
                    self.assertLess(time.time(), deadline, "job did not finish")
                    time.sleep(0.05)
                    job = manager.public(job["id"])
            finally:
                manager.close()
        return job, (captured[0][0] if captured else None)

    def assert_succeeded(self, job, conditioning):
        self.assertEqual(job["status"], "succeeded", job.get("error"))
        self.assertIsNotNone(conditioning)
        self.assertEqual(conditioning.shape, (3, 512, 512))

    def _strip_source_depth(self, record):
        """Rewrite a prepared input as inputs were saved before ``source_bit_depth`` was recorded, then reload."""
        for path in (self.inputs.root / f"{record.id}.record.json", self.inputs.root / f"{record.id}.source.json"):
            payload = json.loads(path.read_text(encoding="utf-8"))
            payload["preprocessing"].pop("source_bit_depth", None)
            path.write_text(json.dumps(payload), encoding="utf-8")
        return InputStore(self.inputs.root)

    def test_real_engine_forwards_bit_depth_for_resampled_16bit_counts(self):
        # 600 px at 0.08 um resample to round(600 * 0.08 / 0.1067) = 450 px, centred with 31 px of zero padding.
        # Constant 300-count planes must condition the model at 2 * 300 / 65535 - 1 inside and -1 (zero counts)
        # in the padding. Without bit_depth reaching the model, "raw" float32 counts raise; with "auto" they
        # reach the encoder as 300.
        record = self.assemble([("cells.tiff", tiff_bytes(np.full((3, 600, 600), 300, np.uint16)))],
                               resample=True)
        job, conditioning = self.condition(record.id)
        self.assert_succeeded(job, conditioning)
        np.testing.assert_allclose(conditioning[:, 31:481, 31:481], raw_conditioning(300, 16), atol=1e-6)
        np.testing.assert_array_equal(conditioning[:, :31], -1.0)
        np.testing.assert_array_equal(conditioning[:, 481:], -1.0)

    def test_resampled_8bit_png_counts_use_the_8bit_scale_per_channel(self):
        # An RGB PNG is the common 8-bit upload. Distinct channel values also pin the MT/nucleus/ER order, and
        # resampling must not change the conditioning of constant planes relative to the unresampled input.
        png = rgb_png_bytes((200, 100, 50))
        expected = np.array([raw_conditioning(200, 8), raw_conditioning(100, 8), raw_conditioning(50, 8)])
        for resample, window in ((False, slice(0, 512)), (True, slice(31, 481))):
            with self.subTest(resample=resample):
                record = self.assemble([("cells.png", png)], resample=resample)
                job, conditioning = self.condition(record.id)
                self.assert_succeeded(job, conditioning)
                side = window.stop - window.start
                np.testing.assert_allclose(conditioning[:, window, window],
                                           np.broadcast_to(expected[:, None, None], (3, side, side)), atol=1e-6)

    def test_normalized_reference_reaches_the_model_unchanged(self):
        # With Normalize on, the stored reference is already ImageNormalizer output, and a 16-bit source depth is
        # also recorded. Reading it as 16-bit counts (or re-normalizing it) would change it; the model must get
        # exactly the stored array.
        rows = np.linspace(50, 3000, 600)[:, None] * np.ones((1, 600))
        planes = np.stack([rows, rows.T, 0.5 * (rows + rows.T)]).astype(np.uint16)
        record = self.assemble([("cells.tiff", tiff_bytes(planes))], resample=True, normalize=True)
        stored = self.inputs.array(record.id)
        job, conditioning = self.condition(record.id)
        self.assert_succeeded(job, conditioning)
        np.testing.assert_allclose(conditioning, np.moveaxis(stored, -1, 0).astype(np.float32), atol=0)

    def test_resampled_unit_range_float_planes_stay_unit_range(self):
        # Float planes carry no acquisition depth. Unit-range 0.25 is 2 * 0.25 - 1 = -0.5, and zero padding is -1;
        # treating floats as 8/16-bit counts would put everything at about -1.
        record = self.assemble([("cells.tiff", tiff_bytes(np.full((3, 600, 600), 0.25, np.float32)))],
                               resample=True)
        job, conditioning = self.condition(record.id)
        self.assert_succeeded(job, conditioning)
        np.testing.assert_allclose(conditioning[:, 31:481, 31:481], -0.5, atol=1e-6)
        np.testing.assert_array_equal(conditioning[:, :31], -1.0)

    def test_canonical_uint16_tiff_input_is_read_by_dtype(self):
        # The direct "canonical TIFF" input path stores the uint16 array unchanged and records no source depth.
        record = self.inputs.add_bytes("cells.tiff", tiff_bytes(np.full((512, 512, 3), 300, np.uint16)))
        job, conditioning = self.condition(record.id)
        self.assert_succeeded(job, conditioning)
        np.testing.assert_allclose(conditioning, raw_conditioning(300, 16), atol=1e-6)

    def test_saturated_counts_survive_resampling_into_the_strict_raw_range(self):
        # The raw path rejects values above 2**bits - 1, which "auto" never checked for float references. Saturated
        # 65535 counts next to zero counts, downsampled with anti-aliasing (0.05 um) or upsampled (0.2 um), must
        # still be accepted and reach exactly +1 and -1.
        planes = np.zeros((3, 600, 600), np.uint16)
        planes[:, :, :300] = 65535
        for pixel_size in (0.05, 0.2):
            with self.subTest(pixel_size_um=pixel_size):
                record = self.assemble([("cells.tiff", tiff_bytes(planes))], resample=True,
                                       pixel_size_um=pixel_size)
                job, conditioning = self.condition(record.id)
                self.assert_succeeded(job, conditioning)
                self.assertAlmostEqual(float(conditioning.max()), 1.0, places=6)
                self.assertAlmostEqual(float(conditioning.min()), -1.0, places=6)

    def test_export_manifest_conditioning_reproduces_what_the_model_received(self):
        # The manifest's input_range/bit_depth exist so an exported run can be reproduced. Applying them with the
        # package's own range rule to the stored input must give exactly the tensor the VAE encoder received, for
        # every input route. A record that says "auto" for resampled counts would reproduce 300, not -0.99.
        png = rgb_png_bytes((200, 100, 50))
        rows = np.linspace(50, 3000, 600)[:, None] * np.ones((1, 600))
        routes = {
            "uint16 resampled": lambda: self.assemble(
                [("c.tiff", tiff_bytes(np.full((3, 600, 600), 300, np.uint16)))], resample=True),
            "uint8 png resampled": lambda: self.assemble([("c.png", png)], resample=True),
            "uint16 unresampled": lambda: self.assemble(
                [("c.tiff", tiff_bytes(np.full((3, 600, 600), 300, np.uint16)))], resample=False),
            "normalized": lambda: self.assemble(
                [("c.tiff", tiff_bytes(np.stack([rows, rows.T, rows]).astype(np.uint16)))],
                resample=True, normalize=True),
            "unit float resampled": lambda: self.assemble(
                [("c.tiff", tiff_bytes(np.full((3, 600, 600), 0.25, np.float32)))], resample=True),
            "canonical uint16 tiff": lambda: self.inputs.add_bytes(
                "c.tiff", tiff_bytes(np.full((512, 512, 3), 300, np.uint16))),
        }
        for label, make in routes.items():
            with self.subTest(route=label):
                record = make()
                job, conditioning = self.condition(record.id)
                self.assert_succeeded(job, conditioning)
                recorded = job["result"]["manifest"]["conditioning"]
                replay = _normalize_image_range(self.inputs.array(record.id), input_range=recorded["input_range"],
                                                bit_depth=recorded["bit_depth"])
                np.testing.assert_array_equal(np.moveaxis(replay, -1, 0), conditioning)

    def test_unresampled_input_saved_without_source_depth_still_reads_counts(self):
        # Inputs restored from disk without source_bit_depth must keep working; unresampled ones are still uint16.
        record = self.assemble([("cells.tiff", tiff_bytes(np.full((3, 600, 600), 300, np.uint16)))],
                               resample=False)
        restored = self._strip_source_depth(record)
        job, conditioning = self.condition(record.id, inputs=restored)
        self.assert_succeeded(job, conditioning)
        np.testing.assert_allclose(conditioning, raw_conditioning(300, 16), atol=1e-6)

    def test_normalized_input_saved_without_source_depth_still_runs(self):
        # The refusal of inputs saved without source_bit_depth is only for unnormalized resampled ones. A resampled,
        # normalized input saved before source_bit_depth was recorded is already in [-1, 1] and must still run,
        # reaching the model unchanged.
        rows = np.linspace(50, 3000, 600)[:, None] * np.ones((1, 600))
        record = self.assemble([("c.tiff", tiff_bytes(np.stack([rows, rows.T, rows]).astype(np.uint16)))],
                               resample=True, normalize=True)
        restored = self._strip_source_depth(record)
        job, conditioning = self.condition(record.id, inputs=restored)
        self.assert_succeeded(job, conditioning)
        np.testing.assert_array_equal(conditioning, np.moveaxis(restored.array(record.id), -1, 0))

    def test_resampled_raw_input_saved_without_source_depth_is_refused(self):
        # A resampled, unnormalized input saved before source_bit_depth was recorded is float32 raw counts with no
        # recorded depth. The depth cannot be recovered, so the job must be refused when submitted, with a clear
        # message, instead of conditioning the model on raw counts (300 here) far outside [-1, 1].
        record = self.assemble([("cells.tiff", tiff_bytes(np.full((3, 600, 600), 300, np.uint16)))],
                               resample=True)
        restored = self._strip_source_depth(record)
        with self.assertRaisesRegex(UnreadableInputError, "Upload and map its source images again"):
            self.condition(record.id, inputs=restored)

    def test_crop_level_background_removal_reaches_the_model(self):
        # Upload -> assemble with background removal on the crop -> job, through the real engine. The planes are a
        # 300-count offset (Poisson width about 17) plus cells with 2000 extra counts. Without normalization the
        # model must see black between the cells (-1, up to the residual noise) and the cells at their own counts,
        # 2 * 2000 / 65535 - 1. With normalization the removed offset must stay removed (gaps at -1), whereas
        # normalization alone keeps it as a grey floor well above -1.
        planes, cells = offset_cells(512)
        upload = [("cells.tiff", tiff_bytes(np.stack([planes[role] for role in ROLES])))]
        gaps = ~ndimage.binary_dilation(cells, iterations=3)
        outcomes = {}
        for remove, normalize in ((True, False), (True, True), (False, True)):
            record = self.assemble(upload, pixel_size_um=0.1067, resample=False, remove_background=remove,
                                   normalize=normalize)
            job, conditioning = self.condition(record.id)
            self.assert_succeeded(job, conditioning)
            self.assertEqual(job["input"]["preprocessing"]["background_removal"]["applied"], remove)
            outcomes[remove, normalize] = conditioning
        raw = outcomes[True, False]
        for channel in range(3):
            with self.subTest(channel=channel):
                self.assertLess(float(np.median(raw[channel][gaps])), raw_conditioning(0.5 * np.sqrt(300), 16))
                self.assertAlmostEqual(float(raw[channel][cells].mean()), raw_conditioning(2000, 16),
                                       delta=2 * 0.02 * 2000 / 65535)  # 2 % of the 2000 cell counts, on [-1, 1]
                self.assertLess(float(np.median(outcomes[True, True][channel][gaps])), -0.99)
                self.assertGreater(float(np.median(outcomes[False, True][channel][gaps])), -0.9)

    def test_background_removed_before_resampling_conditions_at_the_source_depth(self):
        # 600 x 600 uint16 planes at 0.08 um shrink to 450 x 450 (31 px of padding). With the background removed
        # before resampling, the stored float32 counts must condition the model as 16-bit counts, 2 v / 65535 - 1,
        # everywhere (padding 0 -> -1): gaps at about -1, cells at about 2 * 2000 / 65535 - 1. "auto" would pass
        # values above 1 through unscaled.
        planes, cells = offset_cells(600)
        record = self.assemble([("cells.tiff", tiff_bytes(np.stack([planes[role] for role in ROLES])))],
                               resample=True, remove_background=True)
        self.assertEqual(record.preprocessing["source_bit_depth"], 16)
        stored = self.inputs.array(record.id)
        job, conditioning = self.condition(record.id)
        self.assert_succeeded(job, conditioning)
        np.testing.assert_allclose(conditioning, np.moveaxis(2.0 * stored.astype(np.float64) / 65535 - 1, -1, 0),
                                   atol=1e-6)
        resampled_cells = resize(cells.astype(float), (450, 450), order=1, anti_aliasing=True) > 0.999
        interior = ndimage.binary_erosion(resampled_cells, iterations=3)
        gaps = ~ndimage.binary_dilation(resampled_cells, iterations=3)
        for channel in range(3):
            with self.subTest(channel=channel):
                window = conditioning[channel, 31:481, 31:481]
                self.assertAlmostEqual(float(window[interior].mean()), raw_conditioning(2000, 16),
                                       delta=2 * 0.02 * 2000 / 65535)
                self.assertLess(float(np.median(window[gaps])), raw_conditioning(0.5 * np.sqrt(300), 16))
        np.testing.assert_array_equal(conditioning[:, :31], -1.0)


if __name__ == "__main__":
    unittest.main()
