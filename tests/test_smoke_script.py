import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

try:
    import av  # noqa: F401
    from PIL import Image  # noqa: F401
except ImportError:
    av = None

ROOT = Path(__file__).resolve().parents[1]


@unittest.skipIf(av is None, "install watch-wisely[video]")
class SmokeScriptTests(unittest.TestCase):
    def test_dry_run_exercises_real_decoder_end_to_end(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)/"smoke"
            proc = subprocess.run([sys.executable, str(ROOT/"scripts/qwen_smoke.py"), "--dry-run",
                                   "--out", str(out)], capture_output=True, text=True, timeout=120)
            self.assertEqual(proc.returncode, 0, proc.stderr)
            report = json.loads(proc.stdout)
            self.assertEqual(report["failures"], 0)
            self.assertEqual([r["frames"] for r in report["runs"]], [8, 16, 24, 16])
            self.assertEqual(set(report["visual_tokens_per_image"].values()), {196.0})
            record = json.loads((out/"Adaptive-24.json").read_text())
            self.assertTrue(record["synthetic"])
            self.assertEqual(record["result"]["status"], "answered")
            # An existing output directory is refused.
            again = subprocess.run([sys.executable, str(ROOT/"scripts/qwen_smoke.py"), "--dry-run",
                                    "--out", str(out)], capture_output=True, text=True)
            self.assertNotEqual(again.returncode, 0)
