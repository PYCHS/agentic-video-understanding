import json
import pytest
from evaluation.field_test import extract, timeline


def fixture():
    def call(times, action):
        raw = dict(action=action, evidence=[times[-1]])
        return dict(status="accepted", response=dict(frame_times=times, raw_text=json.dumps(raw),
                    model_output=json.dumps({"evidence": [len(times)]})))
    return dict(question_id="1-1", method="Adaptive-24", result=dict(
        calls=[call([1, 4], dict(name="inspect", start=1, end=3, k=4)),
               call([1, 2, 3, 4], dict(name="answer"))],
        observations=[dict(actual_s=[1, 4]), dict(actual_s=[2, 3])],
        answer=dict(option="B", evidence=[4], unique_frames=4),
        wall_latency_ms=1000, status="answered"))


def test_repeated_presentation_and_privacy():
    row = extract(fixture(), "B", 6)
    assert row["unique"] == 4 and row["presented"] == 6
    assert row["correct"] and row["latency_s"] == 1
    assert "model_output" not in json.dumps(row)
    assert "4 / 6" in timeline([row])


def test_corrupted_citation():
    r = fixture()
    r["result"]["calls"][-1]["response"]["model_output"] = '{"evidence":[0]}'
    with pytest.raises(ValueError, match="evidence"):
        extract(r, "B", 6)


def test_mismatched_grid():
    r = fixture()
    r["result"]["calls"][0]["response"]["frame_times"] = [2, 4]
    with pytest.raises(ValueError, match="frame set"):
        extract(r, "B", 6)


def test_failed_request_cannot_be_scored_as_correct():
    r = fixture()
    r["result"].update(status="failed", answer=None, calls=[dict(status="backend_error", response=None)])
    row = extract(r, "B", 6)
    assert not row["correct"] and row["presented"] is None
