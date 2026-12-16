"""Real-model smoke test: one video, Uniform-8/16/24 then Adaptive-24, with token/memory report.

    python scripts/qwen_smoke.py --settings settings.json --out runs/smoke-01 [--video clip.mp4]
    python scripts/qwen_smoke.py --dry-run --out runs/smoke-dry        # plumbing only, no model

Without --video a short synthetic clip with a large on-screen second counter is generated.
`--dry-run` uses a scripted stand-in backend: it checks decoding, prompts, parsing and
record writing, and says nothing about Qwen. A real run needs the pinned checkpoint and
processor (see docs/gpu_run.md). Output records are marked synthetic=true so that they can
never be mistaken for, or scored as, experiment results.
"""
import argparse
from fractions import Fraction
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from watch_wisely.backend import ModelResponse  # noqa: E402
from watch_wisely.experiment import run_fixed, observe_uniform  # noqa: E402
from watch_wisely.prompts import make_message_builder  # noqa: E402
from watch_wisely.results import write_question_result  # noqa: E402
from watch_wisely.runner import run_question  # noqa: E402

QUESTION = "Which number is shown on screen at the very start of the video?"
OPTIONS = {"A": "0", "B": "17", "C": "42", "D": "59"}


def make_clip(path, seconds=60, fps=8):
    import av
    from PIL import Image, ImageDraw
    with av.open(str(path), "w") as out:
        stream = out.add_stream("libx264", rate=fps)
        stream.width, stream.height = 640, 360
        stream.pix_fmt = "yuv420p"
        stream.options = {"g": str(fps * 2), "bf": "2", "preset": "ultrafast", "crf": "23"}
        for i in range(seconds * fps):
            image = Image.new("RGB", (640, 360), (30 + 3 * (i // fps) % 200, 40, 90))
            ImageDraw.Draw(image).text((250, 120), f"{i // fps:02d}", fill=(255, 255, 255), font_size=120)
            frame = av.VideoFrame.from_image(image)
            frame.pts, frame.time_base = i, Fraction(1, fps)
            for packet in stream.encode(frame):
                out.mux(packet)
        for packet in stream.encode():
            out.mux(packet)


class ScriptedBackend:
    """Stand-in that cites the first image label; inspects once when allowed."""
    def __init__(self):
        self.calls = 0

    def generate(self, messages):
        self.calls += 1
        content = messages[1]["content"]
        state = json.loads(content[0]["text"])
        label = next(c["text"] for c in content[1:] if c["type"] == "text")
        evidence = float(label.split(" = ")[1].split(" s]")[0])
        action = {"name": "answer"}
        if not state["forced_answer"] and state.get("round") == 1:
            action = {"name": "inspect", "start": 0, "end": state["duration_s"] / 2, "k": 8}
        raw = json.dumps(dict(option="A", evidence=[evidence], missing_evidence="",
                              confidence=0.5 if action["name"] == "inspect" else 0.9, action=action))
        images = sum(c["type"] == "image" for c in content)
        return ModelResponse(raw, 100 + 200 * images, 40, 196 * images, 1.0)


def peak_memory_gb(torch):
    if torch is not None and torch.cuda.is_available():
        return round(torch.cuda.max_memory_allocated() / 2**30, 2)
    return None


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--settings", help="QwenSettings JSON (immutable revisions required)")
    parser.add_argument("--video")
    parser.add_argument("--out", required=True, help="new directory for smoke records")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--allow-download", action="store_true")
    args = parser.parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=False)
    video = Path(args.video) if args.video else out / "synthetic.mp4"
    if not args.video:
        make_clip(video)
    from watch_wisely.video import VideoReader

    torch = None
    if args.dry_run:
        backend = ScriptedBackend()
    else:
        if not args.settings:
            parser.error("--settings is required without --dry-run")
        from watch_wisely.qwen import QwenBackend, QwenSettings
        settings = QwenSettings(**json.loads(Path(args.settings).read_text(encoding="utf-8")))
        backend = QwenBackend.load(settings, local_files_only=not args.allow_download)
        torch = backend._torch
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()

    rows, failures = [], 0
    def record(method, result):
        nonlocal failures
        failures += result.status != "answered"
        write_question_result(out / f"{method}.json", result, run_id=out.name, question_id="smoke-1",
                              video_id=video.stem, method=method, synthetic=True)
        calls = [c.response for c in result.calls if c.response]
        rows.append(dict(method=method, status=result.status, error=result.error,
                         frames=sum(len(o.frame_ids) for o in result.observations),
                         calls=len(result.calls), input_tokens=[r.input_tokens for r in calls],
                         visual_tokens=[r.visual_tokens for r in calls],
                         model_latency_ms=[round(r.latency_ms) for r in calls],
                         wall_ms=round(result.wall_latency_ms), peak_gb=peak_memory_gb(torch),
                         raw_first_output=(calls[0].raw_text[:300] if calls else None)))
    for count in (8, 16, 24):
        record(f"Uniform-{count}", run_fixed(VideoReader(video), backend, QUESTION, OPTIONS,
                                             lambda r, c=count: observe_uniform(r, c)))
    record("Adaptive-24", run_question(VideoReader(video), backend, make_message_builder(QUESTION, OPTIONS)))
    # Every image should cost the same number of visual tokens if resizing is consistent.
    # First call of every method sees 8 images (Adaptive survey) or all of its frames.
    per_image = {r["method"]: r["visual_tokens"][0] / (8 if r["method"] == "Adaptive-24" else r["frames"])
                 for r in rows if r["visual_tokens"] and r["visual_tokens"][0] is not None}
    print(json.dumps(dict(dry_run=args.dry_run, video=str(video), failures=failures,
                          visual_tokens_per_image=per_image, runs=rows), indent=2))
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
