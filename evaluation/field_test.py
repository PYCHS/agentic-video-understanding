"""Export a public trace without videos, questions, labels, paths or model prose."""
import argparse
from collections import defaultdict
from html import escape
import json
from pathlib import Path
from statistics import mean

from .full_report import build_full_report, to_markdown
from watch_wisely.experiment import sha256_file


def extract(record, expected, duration):
    result = record["result"]
    calls, frames, seen = [], [], set()
    shown = 0
    for step in result["observations"]:
        times = step["actual_s"]
        if any(t in seen or not 0 <= t < duration for t in times) or len(set(times)) != len(times):
            raise ValueError("repeated or out-of-range observation")
        seen.update(times)
        frames.append(times)
    if len(seen) > 24 or len(result["calls"]) > 4:
        raise ValueError("budget exceeded")
    for i, call in enumerate(result["calls"]):
        response = call["response"]
        available = sorted(t for group in frames[:i+1] for t in group)
        if response and response["frame_times"] != available:
            raise ValueError("model saw a different frame set")
        if response:
            shown += len(available)
        item = {"status": call["status"], "images": len(available) if response else None}
        if call["status"] == "accepted":
            parsed = json.loads(response["raw_text"])
            ids = json.loads(response["model_output"])["evidence"]
            if (any(type(n) is not int or n < 1 or n > len(available) for n in ids)
                    or [available[n-1] for n in ids] != parsed["evidence"]):
                raise ValueError("evidence mismatch")
            action = parsed["action"]
            item.update(action=action["name"], evidence_s=parsed["evidence"])
            if action["name"] == "inspect":
                item.update(interval_s=[action["start"], action["end"]], requested=action["k"])
        calls.append(item)
    answer = result["answer"]
    if answer and (not calls or calls[-1].get("action") != "answer"
                   or answer["evidence"] != calls[-1]["evidence_s"]
                   or answer["unique_frames"] != len(seen)):
        raise ValueError("final answer does not match the trace")
    return dict(question_id=record["question_id"], method=record["method"],
                duration_s=duration, frames_by_round_s=frames, calls=calls,
                unique=len(seen), presented=shown if all(c["images"] is not None for c in calls) else None,
                status=result["status"], correct=bool(answer and answer["option"] == expected),
                latency_s=round(result["wall_latency_ms"]/1000, 3))


def timeline(rows):
    """Each lane uses its own video duration. All positions use decoded PTS."""
    groups = defaultdict(list)
    for row in rows:
        groups[row["question_id"]].append(row)
    height = 113 + 44*len(rows) + 38*len(groups)
    svg = [f'<svg xmlns="http://www.w3.org/2000/svg" width="960" height="{height}" viewBox="0 0 960 {height}">',
           '<rect width="100%" height="100%" fill="#fbfcfa"/>',
           '<g font-family="Arial, sans-serif" fill="#1b3448">',
           '<text x="28" y="36" font-size="22" font-weight="bold">Where did each method look?</text>',
           '<text x="28" y="64" font-size="14">Each line spans one video. Blue marks the first pass, orange marks extra frames. Rings show final citations.</text>',
           '<text x="726" y="94" font-size="13">Unique / shown</text><text x="866" y="94" font-size="13">Outcome</text>']
    y = 112
    for qid, items in groups.items():
        duration = items[0]["duration_s"]
        svg.append(f'<text x="28" y="{y}" font-weight="bold" font-size="15">{escape(qid)}   ·   {duration/60:.1f} min</text>')
        for row in items:
            y += 39
            svg.append(f'<text x="28" y="{y}" font-size="14">{escape(row["method"])}</text>')
            svg.append(f'<path d="M165 {y-5}H698" stroke="#aabdc7"/>')
            for j, times in enumerate(row["frames_by_round_s"]):
                color = "#d56129" if j else "#176987"
                for t in times:
                    x = 165+533*t/duration
                    svg.append(f'<path d="M{x:.2f} {y-13}v16" stroke="{color}" stroke-width="2.7"/>')
            if row["status"] == "answered":
                for t in row["calls"][-1]["evidence_s"]:
                    svg.append(f'<circle cx="{165+533*t/duration:.2f}" cy="{y-5}" r="10" fill="none" stroke="#1b3448" stroke-width="1.4"/>')
            label = "Failed" if row["status"] == "failed" else ("Correct" if row["correct"] else "Wrong")
            svg.append(f'<text x="745" y="{y}" font-size="14">{row["unique"]} / {row["presented"]}</text>')
            svg.append(f'<text x="866" y="{y}" font-size="14">{label}</text>')
        y += 47
    return "\n".join(svg+["</g></svg>"])+"\n"


def export(run, scoring, manifest, dest):
    from watch_wisely.experiment import load_questions
    from watch_wisely.video import VideoReader
    meta = json.loads((run / "run.json").read_text())
    report = build_full_report(run, scoring)
    gold = {r["question_id"]: r["answer"] for r in json.loads(scoring.read_text())}
    if sha256_file(manifest) != meta["provenance"]["manifest_sha256"]:
        raise ValueError("wrong input manifest")
    rows = []
    for i, q in enumerate(load_questions(manifest)):
        if sha256_file(q.video_path) != meta["video_sha256"][q.video_id]:
            raise ValueError("video differs from run")
        duration = VideoReader(q.video_path).duration_s
        for method in meta["methods"]:
            record = json.loads((run / method / f"{i:06d}.json").read_text())
            if record["question_id"] != q.question_id:
                raise ValueError("record order mismatch")
            rows.append(extract(record, gold[q.question_id], duration))
    for method, info in report["methods"].items():
        presented = [r["presented"] for r in rows if r["method"] == method]
        info["mean_image_presentations"] = None if None in presented else mean(presented)
    dest.mkdir(exist_ok=False, parents=True)
    for name, obj in (("traces", rows), ("report", report)):
        (dest / f"{name}.json").write_text(json.dumps(obj, indent=2, allow_nan=False)+"\n")
    (dest / "timeline.svg").write_text(timeline(rows))
    (dest / "scores.md").write_text(to_markdown(report))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for flag in ("run", "scoring", "manifest", "dest"):
        cli.add_argument("--"+flag, required=True, type=Path)
    export(**vars(cli.parse_args()))
