"""CLIP coarse-to-fine wiring, encoder wrapper and crash-safe resume (no real models)."""
from contextlib import nullcontext
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock
import tempfile
import unittest

from watch_wisely.clip import ClipEncoder
from watch_wisely.experiment import execute, load_questions
from tests.test_experiment import Backend, Reader


class Tensor(list):
    def detach(self): return self
    def float(self): return self
    def cpu(self): return self
    def to(self, device): return self
    def tolist(self): return [list(r) for r in self]


class ClipEncoderTests(unittest.TestCase):
    def test_encoder_returns_plain_floats_and_validates(self):
        model = Mock()
        model.eval.return_value = model
        model.get_image_features.return_value = Tensor([[1, 0], [0, 1]])
        processor = Mock(return_value={"pixel_values": Tensor([[0], [0]])})
        torch = SimpleNamespace(inference_mode=lambda: nullcontext())
        encoder = ClipEncoder(model, processor, "cpu", torch)
        self.assertEqual(encoder(["a", "b"]), [[1.0, 0.0], [0.0, 1.0]])
        with self.assertRaises(ValueError):
            encoder([])
        with self.assertRaises(ValueError):
            ClipEncoder(model, processor, "auto", torch)
        with self.assertRaises(ValueError):
            ClipEncoder.load("main", "cpu")


class ExperimentExtrasTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        (self.root/"video.mp4").write_bytes(b"fixture")
        row = dict(question_id="q1", video_id="v1", video_path="video.mp4", question="Q?",
                   options=dict(zip("ABCD", ["a", "b", "c", "d"])))
        self.manifest = self.root/"questions.json"
        self.manifest.write_text(json.dumps([row, {**row, "question_id": "q2"}]))

    def test_clip_method_records_encoder_time_and_24_frames(self):
        seen = []
        def encode(images):
            seen.append(len(images))
            return [[1.0, float(i == 3), 0.0] for i in range(len(images))]  # biggest jump at 2->3
        counts = execute(load_questions(self.manifest), Backend(), self.root/"c2f", run_id="c2f",
                         methods=["CLIP-C2F-24"], provenance={}, reader_factory=Reader,
                         synthetic=True, encode_images=encode)
        self.assertEqual(counts, dict(answered=2, failed=0))
        self.assertEqual(seen, [8, 8])
        result = json.loads((self.root/"c2f"/"CLIP-C2F-24"/"000000.json").read_text())["result"]
        self.assertEqual(result["answer"]["unique_frames"], 24)
        self.assertEqual(len(result["calls"]), 1)
        self.assertIn("encoder_latency_ms", result["selection"])
        self.assertIn("selection_latency_ms", result["selection"])
        with self.assertRaisesRegex(ValueError, "encoder"):
            execute(load_questions(self.manifest), Backend(), self.root/"x", run_id="x",
                    methods=["CLIP-C2F-24"], provenance={}, reader_factory=Reader)

    def test_resume_skips_finished_records_and_rejects_changes(self):
        class Crash(Backend):
            def generate(self, messages):
                if len(self.messages) == 1:
                    raise KeyboardInterrupt  # simulated process kill after the first call
                return super().generate(messages)
        questions = load_questions(self.manifest)
        out = self.root/"run"
        with self.assertRaises(KeyboardInterrupt):
            execute(questions, Crash(), out, run_id="r", methods=["Uniform-8"],
                    provenance={"v": 1}, reader_factory=Reader, synthetic=True)
        first = out/"Uniform-8"/"000000.json"
        self.assertTrue(first.exists())
        self.assertFalse((out/"Uniform-8"/"000001.json").exists())
        before = first.read_bytes()
        with self.assertRaises(FileExistsError):
            execute(questions, Backend(), out, run_id="r", methods=["Uniform-8"],
                    provenance={"v": 1}, reader_factory=Reader, synthetic=True)
        with self.assertRaisesRegex(ValueError, "cannot resume"):
            execute(questions, Backend(), out, run_id="r", methods=["Uniform-8"],
                    provenance={"v": 2}, reader_factory=Reader, synthetic=True, resume=True)
        backend = Backend()
        counts = execute(questions, backend, out, run_id="r", methods=["Uniform-8"],
                         provenance={"v": 1}, reader_factory=Reader, synthetic=True, resume=True)
        self.assertEqual(counts, dict(answered=2, failed=0))
        self.assertEqual(len(backend.messages), 1, "finished question must not be re-run")
        self.assertEqual(first.read_bytes(), before)
        self.assertTrue((out/"Uniform-8"/"000001.json").exists())
