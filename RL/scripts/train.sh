#!/usr/bin/env bash
# Interactive-SDPO: replay-gated GRPO plus the interaction trace and page screenshots.
#   MODEL=/path/to/sft TRAIN_DATA=rl.jsonl VAL_DATA=val.jsonl bash scripts/train.sh --run
set -euo pipefail
rl_root=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
repo_root=$(cd "$rl_root/.." && pwd)
# shellcheck disable=SC1091
source "$rl_root/env.sh"
: "${MODEL:?set MODEL to the SFT model}"
: "${TRAIN_DATA:?set TRAIN_DATA to the RL jsonl}"
: "${VAL_DATA:?set VAL_DATA to the validation jsonl}"
output=${OUTPUT:-$rl_root/work/ckpts/interactive-sdpo}
train_py=${TRAIN_PY:-python}
export WEBVIBE_MODEL_PATH="$MODEL"
export WEBVIBE_TRAIN_DATA="$TRAIN_DATA"
export WEBVIBE_VAL_DATA="$VAL_DATA"
export WEBVIBE_OUTPUT_DIR="$output"
export PYTHONPATH="$rl_root:$repo_root${PYTHONPATH:+:$PYTHONPATH}"
exec "$train_py" -m webvibe_rl.launch -- \
  --config "$rl_root/configs/grpo_webvibe.yaml" \
  --model "$MODEL" \
  --train-data "$TRAIN_DATA" \
  --val-data "$VAL_DATA" \
  --output "$output" \
  --gpus "${GPUS:-8}" \
  "$@"
