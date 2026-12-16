"""Rebuild each MLX prompt without loading model weights or reading answers."""
import argparse
import json
from pathlib import Path

from watch_wisely.apple import AppleResponse, prompt_parts
from watch_wisely.experiment import load_questions, run_uniform, sha256_file
from watch_wisely.prompts import make_message_builder
from watch_wisely.runner import run_question
from watch_wisely.video import VideoReader


class Replay:
    def __init__(self, processor, calls, image_id):
        self.processor, self.calls, self.image_id = processor, calls, image_id
        self.counts = []
        self.error = None

    def generate(self, messages):
        try:
            return self._rebuild(messages)
        except Exception as error:
            self.error = error
            raise

    def _rebuild(self, messages):
        from mlx_vlm.utils import prepare_inputs
        saved = self.calls[len(self.counts)]["response"]
        chat, images, times, _ = prompt_parts(messages)
        if list(times) != saved["frame_times"]:
            raise ValueError("replayed images do not match saved timestamps")
        text = self.processor.apply_chat_template(chat, tokenize=False, add_generation_prompt=True)
        inputs = prepare_inputs(self.processor, images=images, prompts=text, add_special_tokens=False)
        ids = inputs["input_ids"].tolist()[0]
        if len(ids) != saved["input_tokens"]:
            raise ValueError(f"replay token count {len(ids)} differs from record {saved['input_tokens']}")
        visual = ids.count(self.image_id)
        if visual < len(images):
            raise ValueError("missing visual tokens")
        self.counts.append(dict(images=len(images), input_tokens=len(ids), visual_tokens=visual))
        return AppleResponse(**saved)


def replay(run, manifest, model_dir):
    from mlx_vlm.utils import load_processor
    meta = json.loads((run / "run.json").read_text())
    if sha256_file(manifest) != meta["provenance"]["manifest_sha256"]:
        raise ValueError("manifest mismatch")
    for name, digest in meta["provenance"]["model_files"].items():
        if not name.endswith(".safetensors") and sha256_file(model_dir/name) != digest:
            raise ValueError("processor file changed")
    processor = load_processor(model_dir, local_files_only=True)
    image_id = json.loads((model_dir/"config.json").read_text())["image_token_id"]
    rows = []
    for i, q in enumerate(load_questions(manifest)):
        if sha256_file(q.video_path) != meta["video_sha256"][q.video_id]:
            raise ValueError("input video changed")
        for method in meta["methods"]:
            record = json.loads((run / method / f"{i:06d}.json").read_text())
            saved = record["result"]
            if record["question_id"] != q.question_id or record["method"] != method:
                raise ValueError("record identity mismatch")
            backend = Replay(processor, saved["calls"], image_id)
            reader = VideoReader(q.video_path)
            if method.startswith("Uniform-"):
                result = run_uniform(reader, backend, q.question, q.options, int(method.split("-")[1]))
            elif method in ("Adaptive-24", "Adaptive-always-24"):
                result = run_question(reader, backend, make_message_builder(q.question, q.options),
                                      always_use_24=method == "Adaptive-always-24")
            else:
                raise ValueError("replay supports uniform and adaptive methods only")
            if backend.error:
                raise backend.error
            if (result.status != saved["status"] or result.answer != saved["answer"]
                    or len(backend.counts) != len(saved["calls"])):
                raise ValueError("replayed controller decision differs from record")
            rows.append(dict(question_id=q.question_id, method=method, calls=backend.counts))
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("run", "manifest", "model-dir"):
        parser.add_argument("--"+flag, required=True, type=Path)
    print(json.dumps(replay(**vars(parser.parse_args())), indent=2))
