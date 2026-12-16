"""The published traces and metrics must agree in every checkout."""
from pathlib import Path
import json

from evaluation.field_test import timeline
from evaluation.verify_public import verify

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "docs/field-test/results"


def test_public_metrics_and_plot():
    verify(RESULTS)
    traces = json.loads((RESULTS/"traces.json").read_text())
    assert timeline(traces) == (RESULTS/"timeline.svg").read_text()


def test_published_file_identity():
    run = json.loads((RESULTS/"run.json").read_text())
    index = json.loads((RESULTS.parent/"files.json").read_text())
    assert set(run["video_sha256"].values()) < {f["sha256"] for f in index["videos"].values()}
    for name, digest in run["provenance"]["source_sha256"].items():
        assert len(digest) == 64 and Path(name).name == name
    assert run["provenance"]["model_files"]["model-00001-of-00002.safetensors"].startswith("7c637158")
