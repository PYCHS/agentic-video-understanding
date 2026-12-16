# A local run on Apple Silicon

The field test uses [MLX Qwen3-VL-8B-Instruct, 4-bit](https://huggingface.co/mlx-community/Qwen3-VL-8B-Instruct-4bit/tree/defcdea7cc7a4b0858fea563cbbce171d328e457).
This is a separate execution path from the original CUDA experiment. The
processor renders interleaved frame labels and images with its chat template.
A model citation is a one-based index in the current sorted grid. The adapter
requires integer IDs, validates the decision and maps each ID to the exact
decoded presentation timestamp. This avoids making the model copy a long
floating-point PTS. The next round receives prior actions, hypotheses and
missing evidence. Old frame IDs are never carried into a new grid.

The decoder resizes RGB images to a 448 px long side. The processor can further
resize them to its patch grid. Audio and subtitle files are never passed in.
The full model text and the ID-to-time map stay in the local record. Invalid
outputs end the question and are counted. No model judge or second attempt.

## Reproduce the six pairs

Use the repository root, Apple Silicon and Python 3.13. The installed MLX
packages are Mac-specific. For other platforms start with the offline tests
or see the [CUDA path](experiment.md).

```sh
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[video,test,stats-test]' -r requirements/apple-lock.txt
python -m pytest tests -q
```

To run the whole sequence, including the separate short-clip check, input
replay and example-letter diagnostic, use the command below from a fresh
checkout. It downloads about 6.2 GB plus dependencies. Review the dataset
and model terms before running it. Cached files are checked before reuse.

```sh
bash scripts/reproduce_apple.sh --download
```

## Run individual steps instead

Obtain the annotations and the first video archive from the
[pinned dataset](https://huggingface.co/datasets/lmms-lab/Video-MME/tree/ead1408f75b618502df9a1d8e0950166bf0a2a0b)
under its terms. Use the parquet file in videomme/ and MP4 files inside
videos_chunked_01.zip. Place the parquet file at data/annotations.parquet
and the seven MP4s directly in data/videos/. The [selection](field-test/plan.md)
uses 026dzf-vc5g, 1uqupftxFOM, 0w4OTD4L0GQ, 1pHkv4KUiFY, 0ncLRRLvdfk,
0ag_Qi5OEd0 and 0Jbc3Ah4EIc. No benchmark videos or gold labels are bundled.

```sh
python -m scripts.prepare_field_test --annotations data/annotations.parquet \
  --videos data/videos --dest data/inputs
python -m watch_wisely.apple --allow-download --run-id check \
  --manifest data/inputs/smoke/questions.json --output runs/check --methods Uniform-8
python -m watch_wisely.apple --run-id field-six \
  --manifest data/inputs/paired/questions.json --output runs/field-six \
  --methods Uniform-24 Adaptive-24
python -m evaluation.field_test --run runs/field-six \
  --scoring data/inputs/paired/scoring.json --manifest data/inputs/paired/questions.json \
  --dest runs/field-export
```

For a local checkpoint, pass `--model-dir PATH` on both calls. For the CLIP
method, include `--methods CLIP-C2F-24` and allow the initial download.
Use `--resume` only with the same run metadata. The inference command returns
1 if a question failed. Check summary.json before scoring. A complete batch
with failed questions can still be scored, but an interrupted batch cannot.

The default trace export omits prompts, video frames, option letters and free
text. Review any additional artifacts manually before sharing. The timing
includes decoding and inference, excludes loading weights, and depends on
device load. Input tokens include the visual prompt. A missing standalone
visual token count is left null.

## Validate token costs

The model runner records input length. To independently recover the image
tokens, `evaluation.replay_inputs` decodes the original frames, replays each
saved action, renders the chat template and counts image-pad IDs. It checks
each prompt length and final controller state against the original trace.
The replay does not call the language model. Use the commands in
[scripts/reproduce_apple.sh](../scripts/reproduce_apple.sh) to run this check
and the separate, model-based letter diagnostic.
