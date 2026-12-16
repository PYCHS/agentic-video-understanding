# Status

## Implemented and checked

- Timestamp indexing, keyframe seeking, decode fallback and duplicate rejection.
- Uniform 8/16/24, the 8+16 CLIP selector, adaptive selection with early stopping,
  and the always-24 ablation. The CLIP encoder was checked on a short video.
- Per-question publication, failure retention and resume with matching metadata.
- Two independent review sheets, agreement calculations, reconciliation input,
  deterministic selection and separate inference/scoring files.
- A six-video comparison of Uniform-24 and Adaptive-24 with MLX Qwen3-VL-8B
  on Apple Silicon. See [the local protocol](docs/field-test/plan.md).
- Paired bootstrap intervals, a video-cluster sensitivity check and exact McNemar tests.

## Open research work

1. Obtain two genuine independent reviews. Reconcile visual answerability and
   brief-event labels, reserve development clips, then freeze eligible IDs.
2. Validate and lock the original CUDA configuration. Run all six methods on
   the screened sample, targeting 50 medium and 50 long questions.
3. Validate the second backbone and run the separate 20-question comparison.
   Do not pool effects across checkpoints.
4. Review evidence against independently annotated intervals and publish
   both supported and unsupported hypotheses with contributor roles.

The [proposal](docs/proposal.md) and the engineering feasibility check have
different scopes. No human agreement values have been filled in.
