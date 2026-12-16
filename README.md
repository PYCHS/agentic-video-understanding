# Watch Wisely

**How many frames does a video question really need?** A fixed sampler chooses
24 timestamps in advance. The adaptive controller starts with eight, lets
the model request more from a specific time interval, and stops at 24 unique
frames or four decisions. Both methods see images only.

[Six-video comparison](docs/field-test/results/scores.md) · [Round-by-round traces](docs/field-test/results/traces.json) · [Reproduce on a Mac](docs/apple.md) · [Study plan](docs/field-test/plan.md)

## What happened on six videos

Both methods got **the same two questions right**. Adaptive sampling stopped
after eight frames on five questions, four of which it got wrong. The one multi-round
question took more than twice as long as the fixed pass.

| Metric | Uniform-24 | Adaptive-24 |
|---|---:|---:|
| Correct answers | 2/6 | 2/6 |
| Unique frames decoded for the model | 24.0 | 10.7 |
| Images sent, counting repeated context | 24.0 | 14.7 |
| Visual tokens, verified by replay | 2,688 | 1,643 |
| Model calls | 1.00 | 1.33 |
| Wall time on an Apple M2 | 48.6 s | 36.4 s |

All twelve runs produced valid answers. Costs in the table are per-question means. This is a feasibility check with
[4-bit Qwen3-VL-8B](docs/apple.md) on three medium and three long Video-MME
videos, one question per video. The sample is too small to establish
equivalence. Every paired correctness difference was zero, so every
bootstrap resample was also zero. The resulting zero-width interval says
nothing about whether the methods would agree on a new video.

![Observed times and final evidence citations for the six video pairs](docs/field-test/results/timeline.svg)

### The expensive answer on video 634

On question 634-1, the model requested eight more frames from 10–20 seconds
and another eight from 1,258–1,486 seconds. Each call included all the images
seen so far. That made **8 + 16 + 24 = 48 image presentations**, twice
the fixed pass. Total time was 118.1 seconds versus 51.2 seconds.

The final answer cited the same frame at 1,029.46 seconds that the model
had picked in its first round. The extra views might have helped it rule out
alternatives, but the citation alone cannot show that. The first request
also matches the interval in the example prompt, a potential source of bias.

### A one-character prompt check

The first three pairs all produced B, which was also the option in the
JSON example. For a [post-hoc diagnostic](docs/field-test/example-check.md),
the same model saw the same eight first-round frames again with only the
example option changed from B to D.

The first proposed choice changed on **three of six questions**.
Two switched directly from B to D. All six responses parsed successfully.
These are [first-round decisions](docs/field-test/results/letter-check.json),
including tentative choices made while requesting more frames. The original
scores above are unchanged. Before a larger study, test a letter-free schema
on a separate development set and freeze it before scoring.

## What counts as evidence?

The controller sorts frames by presentation time and assigns a one-based
ID to each image in the current prompt. A citation must refer to a displayed
image. The reader maps it back to the exact decoded timestamp. This check
can catch a nonexistent citation. It cannot tell whether a real image
actually supports a claim.

An early answer requires at least one valid citation, no stated gap in the
evidence and self-reported confidence of at least 0.80. Confidence is a
stopping heuristic. Invalid actions fail the question without a retry.
A forced final answer may acknowledge missing evidence. All failures
count as incorrect.

## Reproduce

The committed [trace](docs/field-test/results/traces.json) contains the
observation times and outcomes. Run these checks on Python 3.11+ without
downloading any videos or weights.

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[video,test,stats-test]'
python -m pytest tests -q
python -m evaluation.verify_public
```

To rerun inference, use the [Apple Silicon instructions](docs/apple.md).
The [pinned input index](docs/field-test/files.json) lets the downloader fetch
only the requested MP4 entries from the archive and verify each SHA-256 digest.
Video and annotation files stay local. The [run metadata](docs/field-test/results/run.json)
record model-file digests because the checkpoint was loaded from a local
directory. The upstream snapshot is
[defcdea7](https://huggingface.co/mlx-community/Qwen3-VL-8B-Instruct-4bit/tree/defcdea7cc7a4b0858fea563cbbce171d328e457).
Visual token totals come from [replaying the inputs](docs/field-test/results/replayed.json)
through the processor and checking the saved prompt lengths.

## Scope and authorship

This implementation builds on the [NCKU Group 128 course proposal](docs/proposal.md)
by 劉邦佑、蔡源慶、彭以呈 and 部政佑. Yi-Cheng Peng (PYCHS) maintains
this repository. Codex assisted with implementation, tests, local inference
and analysis. This repository reports a small engineering study.

The six questions were selected by file size and duration group before inference.
They have no independent visual-only review. Some may require narration.
The original [100-question plan](configs/main.json) requires two reviewers,
a full baseline comparison, and a separate 20-question sensitivity check
with Qwen2.5-VL. Those experiments remain open. The [review workflow](docs/data_screening.md)
and [Transformers runner](docs/experiment.md) are available for follow-up.

Video-MME, Qwen and CLIP retain their respective terms. The repository
contains no benchmark videos, reference answer keys or model weights.
