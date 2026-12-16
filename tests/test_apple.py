"""Exercise the adapter boundary without Apple hardware, data or model dependencies."""
import json
import pytest
from watch_wisely.apple import prompt_parts, translate
from watch_wisely.actions import DecisionError, parse_decision


def decision(refs):
    return json.dumps(dict(option="C", evidence=refs, missing_evidence="", confidence=.9,
                           action={"name": "answer"}))


def messages(times):
    parts = [{"type": "text", "text": json.dumps({"duration_s": 10, "forced_answer": True})}]
    for i, t in enumerate(times):
        parts += [{"type": "text", "text": f"[t = {t} s]"}, {"type": "image", "image": i}]
    return [{}, {"content": parts}]


def test_identity_despite_identical_rounded_seconds():
    times = (1.11111, 1.11112)
    chat, images, stamps, duration = prompt_parts(messages(times))
    assert images == [0, 1] and times == stamps
    assert "Frame 2" in chat[1]["content"][3]["text"]
    raw = translate(decision([2]), times, duration)
    d = parse_decision(raw, duration=duration, observed_timestamps=stamps)
    assert d.candidate.evidence == (times[1],)


@pytest.mark.parametrize("refs", [[0], [-1], [3], [1.0], [True], [1, 1], ["2"]])
def test_invalid_ids(refs):
    with pytest.raises(DecisionError):
        translate(decision(refs), (0.5, 3.0), 10)


@pytest.mark.parametrize("times", [(1, 1), (2, 1), (1, 10), (-1, 1)])
def test_invalid_frame_grid(times):
    with pytest.raises(ValueError):
        prompt_parts(messages(times))


def test_no_silent_json_repair():
    with pytest.raises(DecisionError):
        translate('{"option":"A",' + decision([1])[1:], (0.1,), 2)
