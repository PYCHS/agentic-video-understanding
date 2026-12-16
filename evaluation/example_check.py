"""Post-hoc check: change only the example option, holding round-one frames fixed."""
import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

from watch_wisely.apple import AppleBackend, LIMIT, SYSTEM, prompt_parts, translate
from watch_wisely.experiment import load_questions, sha256_file
from watch_wisely.prompts import make_message_builder
from watch_wisely.session import ObservationSession
from watch_wisely.video import VideoReader


def check(run, manifest, model_dir, dest):
    from mlx_vlm import generate
    meta = json.loads((run / "run.json").read_text())
    provenance = meta["provenance"]
    if sha256_file(manifest) != provenance["manifest_sha256"]:
        raise ValueError("manifest changed")
    for name, digest in provenance["model_files"].items():
        if sha256_file(model_dir/name) != digest:
            raise ValueError("model or processor changed")
    if SYSTEM.count('"option":"B"') != 1:
        raise ValueError("expected one example letter")
    variant = SYSTEM.replace('"option":"B"', '"option":"D"')
    backend = AppleBackend(model_dir)
    dest.mkdir(parents=True, exist_ok=False)
    for index, q in enumerate(load_questions(manifest)):
        if sha256_file(q.video_path) != meta["video_sha256"][q.video_id]:
            raise ValueError("input video changed")
        record = json.loads((run/"Adaptive-24"/f"{index:06d}.json").read_text())
        original = record["result"]["calls"][0]["response"]
        session = ObservationSession(VideoReader(q.video_path))
        chat, images, pts, duration = prompt_parts(make_message_builder(q.question, q.options)(session, []))
        if q.question_id != record["question_id"] or list(pts) != original["frame_times"]:
            raise ValueError("round-one frames changed")
        chat[0]["content"] = variant
        text = backend.processor.apply_chat_template(chat, tokenize=False, add_generation_prompt=True)
        started = perf_counter()
        output = generate(backend.model, backend.processor, prompt=text, image=images,
                          temperature=0.0, max_tokens=LIMIT, verbose=False)
        info = dict(question_id=q.question_id, old=json.loads(original["raw_text"]).get("option"),
                    new=None, elapsed_s=perf_counter()-started, model_output=output.text,
                    input_tokens=output.prompt_tokens, output_tokens=output.generation_tokens,
                    system_sha256=hashlib.sha256(variant.encode()).hexdigest())
        try:
            obj = json.loads(translate(output.text, pts, duration))
            info.update(new=obj["option"], action=obj["action"]["name"])
        except (ValueError, OverflowError):
            info.update(action="invalid")
        print(q.question_id, info["old"], info["new"], info["action"], flush=True)
        (dest/f"{index:06d}.json").write_text(json.dumps(info, indent=2)+"\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("run", "manifest", "model-dir", "dest"):
        parser.add_argument("--"+flag, type=Path, required=True)
    check(**vars(parser.parse_args()))
