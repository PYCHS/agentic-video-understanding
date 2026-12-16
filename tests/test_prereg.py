import json
from pathlib import Path
import tempfile
import unittest

from watch_wisely.prereg import load_frozen, missing_fields
from watch_wisely.qwen import QwenSettings

ROOT = Path(__file__).resolve().parents[1]


class PreregTests(unittest.TestCase):
    def test_shipped_config_is_not_frozen(self):
        config = json.loads((ROOT/"configs/main.json").read_text())
        self.assertIn("model.revision", missing_fields(config))
        self.assertIn("dataset.manifest_sha256", missing_fields(config))

    def test_frozen_config_must_match_run(self):
        config = json.loads((ROOT/"configs/main.json").read_text())
        settings = QwenSettings(revision="a"*40, processor_revision="b"*40, min_pixels=3136,
                                max_pixels=200704, max_new_tokens=256)
        config.update(status="frozen")
        config["model"].update(revision="a"*40, processor_revision="b"*40, backend="transformers",
                               quantization="none", processor_pixel_budget=200704, max_new_tokens=256)
        config["clip"]["revision"] = "c"*40
        config["dataset"]["manifest_sha256"] = "d"*64
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"main.json"
            path.write_text(json.dumps(config))
            load_frozen(path, settings=settings, manifest_sha256="d"*64, clip_revision="c"*40)
            with self.assertRaisesRegex(ValueError, "differs"):
                load_frozen(path, settings=settings, manifest_sha256="e"*64)
            config["status"] = "planned_not_preregistered"
            path.write_text(json.dumps(config))
            with self.assertRaisesRegex(ValueError, "frozen"):
                load_frozen(path, settings=settings, manifest_sha256="d"*64)
            config["model"]["revision"] = None
            path.write_text(json.dumps(config))
            with self.assertRaisesRegex(ValueError, "incomplete"):
                load_frozen(path, settings=settings, manifest_sha256="d"*64)
