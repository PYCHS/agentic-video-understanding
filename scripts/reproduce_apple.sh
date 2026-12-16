#!/bin/bash
# Run from the repository root in an environment with requirements/apple.txt.
set -euo pipefail
if [[ $# != 1 || "$1" != "--download" ]]; then
  echo "Usage: bash scripts/reproduce_apple.sh --download" >&2
  echo "Fetches seven Video-MME clips, annotations, and Qwen3-VL 4-bit weights." >&2
  exit 2
fi
if [[ -e runs/field-six || -e runs/field-export ]]; then
  echo "Use a fresh checkout or move the existing results first." >&2
  exit 2
fi
python -m scripts.fetch_field_test --dest data
python -m scripts.prepare_field_test --annotations data/annotations.parquet \
  --videos data/videos --dest data/inputs
model_dir="$(python - <<'PY'
from huggingface_hub import snapshot_download
from watch_wisely.apple import MODEL, REVISION
print(snapshot_download(MODEL, revision=REVISION))
PY
)"
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
python -m watch_wisely.apple --model-dir "$model_dir" --run-id quickcheck \
  --manifest data/inputs/smoke/questions.json --output runs/quickcheck \
  --methods Uniform-8 Adaptive-24
questions=data/inputs/paired/questions.json
python -m watch_wisely.apple --model-dir "$model_dir" --run-id field-six \
  --manifest "$questions" --output runs/field-six --methods Uniform-24 Adaptive-24 \
  || test -f runs/field-six/summary.json
python -m evaluation.field_test --run runs/field-six --manifest "$questions" \
  --scoring data/inputs/paired/scoring.json --dest runs/field-export
python -m evaluation.replay_inputs --run runs/field-six --manifest "$questions" \
  --model-dir "$model_dir" > runs/field-export/replayed.json
cat runs/field-export/scores.md
python -m evaluation.example_check --run runs/field-six --manifest "$questions" \
  --model-dir "$model_dir" --dest runs/letter-check
