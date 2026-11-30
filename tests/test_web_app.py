"""HTTP contract for an input that inference cannot read: refused with 422 before the run is bound to it."""

from __future__ import annotations

import io
import json
import os
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import tifffile
from fastapi.testclient import TestClient

from proticelli_web.app import create_app
from proticelli_web.service import InputStore, UploadStore

MAPPING = {role: {"file_index": 0, "plane_index": index}
           for index, role in enumerate(("microtubules", "nucleus", "er"))}


def prepared_input(uploads, *, resample):
    """Map a 3-plane uint16 TIFF as the GUI channel mapper does."""
    payload = io.BytesIO()
    tifffile.imwrite(payload, np.full((3, 600, 600), 300, np.uint16), photometric="minisblack")
    session = uploads.add_files([("cells.tiff", payload.getvalue())])
    return uploads.assemble(upload_id=session.id, mapping=MAPPING, pixel_size_um=0.08, resample=resample,
                            crop_x=None, crop_y=None)


class UnreadableInputHttpTests(unittest.TestCase):
    def test_job_for_a_legacy_resampled_input_is_refused_without_binding_the_run(self):
        # A resampled, unnormalized input saved before source_bit_depth existed cannot be read. POST /api/jobs must
        # answer 422 with the re-map instruction (a 500 would hide it from the GUI), create no job, and leave a
        # fresh run unbound: binding it first would make every later job on a re-mapped input a 409 mismatch.
        with tempfile.TemporaryDirectory(dir=Path.cwd()) as directory:
            data = Path(directory)
            inputs = InputStore(data / "inputs")
            uploads = UploadStore(data / "uploads", inputs)
            legacy = prepared_input(uploads, resample=True)
            for path in (inputs.root / f"{legacy.id}.record.json", inputs.root / f"{legacy.id}.source.json"):
                payload = json.loads(path.read_text(encoding="utf-8"))
                payload["preprocessing"].pop("source_bit_depth", None)
                path.write_text(json.dumps(payload), encoding="utf-8")
            remapped = prepared_input(uploads, resample=True)

            with patch.dict(os.environ, {"PROTICELLI_WEB_DATA_DIR": str(data), "PROTICELLI_WEB_MODE": "demo"}):
                app = create_app()
            with TestClient(app) as client:
                run = client.post("/api/runs", json={"name": "legacy"}).json()
                request = {"run_id": run["id"], "protein": "TOMM20", "num_samples": 1, "num_inference_steps": 5}
                refused = client.post("/api/jobs", json={**request, "input_id": legacy.id})
                self.assertEqual(refused.status_code, 422, refused.text[:300])
                self.assertIn("Upload and map its source images again", refused.json()["detail"])
                self.assertIsNone(client.get(f"/api/runs/{run['id']}").json()["input_id"])
                self.assertEqual(client.get("/api/jobs", params={"run_id": run["id"]}).json()["items"], [])

                accepted = client.post("/api/jobs", json={**request, "input_id": remapped.id})
                self.assertEqual(accepted.status_code, 202, accepted.text[:300])
                self.assertEqual(client.get(f"/api/runs/{run['id']}").json()["input_id"], remapped.id)
                # Let the demo job finish, so it does not write into the data folder after it is removed.
                job, deadline = accepted.json(), time.time() + 30
                while job["status"] not in {"succeeded", "failed", "cancelled"}:
                    self.assertLess(time.time(), deadline, "the accepted job did not finish")
                    time.sleep(0.05)
                    job = client.get(f"/api/jobs/{job['id']}").json()
                self.assertEqual(job["status"], "succeeded", job.get("error"))


if __name__ == "__main__":
    unittest.main()
