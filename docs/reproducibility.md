# Reproducibility checklist for the proposed full study

For the completed local feasibility test, see [Apple Silicon instructions](apple.md) and the [selection protocol](field-test/plan.md).

The core controller has no runtime dependencies. CUDA inference requirements remain
unlocked until hardware compatibility is tested. They are not a validated experimental
environment. Consult the official model resources linked in README.

Before scoring, commit a preregistration record with:

- Immutable model/CLIP/processor revisions, dataset revision and subset/pilot hashes.
- Python, torch, transformers, decoder, CUDA/driver versions, GPU, precision, quantization,
  deterministic settings and exact environment lock with wheel/index provenance.
- Processor pixel budget, resize/pad policy, timestamp-to-frame convention and duplicate rule.
- Prompts/hashes, action JSON schema, greedy parameters and generation limits.
- Call/retry bounds, failure handling, warmups, cache policy and latency boundaries.
- Bootstrap settings, pairing unit, exclusions, pilot overlap and primary/secondary tests.

Initial configs contain nulls for unknown values. The optional --prereg check rejects incomplete settings. The current config checker checks proposal constants only.

Save immutable per-question traces and metadata under ignored runs/. Connect reports to
predictions and source commit by hashes. Publish derived results only after verifying
provenance and redistribution terms. Record failed runs and rerun reasons. Never substitute
zero for unavailable measurements. Both backbones require real compatibility smoke tests;
no GPU requirement, latency, compatibility or accuracy is asserted by this foundation.


## Environment inventory

Run `python scripts/check_environment.py` in the intended inference environment.
It prints Python/platform information, installed package versions and the NVIDIA
GPU/driver/memory inventory when `nvidia-smi` is available. Missing packages are
null; GPU query errors are explicit. The query times out after ten seconds.
This reads package metadata without importing the inference stack or downloading
weights. It does not test CUDA kernels, model fit, processor compatibility or
available memory, and always reports `inference_verified: false`. A real smoke
run and an environment lock are still required.
