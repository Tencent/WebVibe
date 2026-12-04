#!/usr/bin/env bash
# Switch the training mode from this command:
#   bash scripts/train.sh e1            # GRPO, print the command
#   bash scripts/train.sh e2 --run      # GRPO + verified repair oracle
#   bash scripts/train.sh e3 --run      # e2 + diff token credit
#   bash scripts/train.sh e4 --run      # e3 with hunk replay verification
#   bash scripts/train.sh e6 --run      # e2, oracle anchor divided by on-policy std
#   bash scripts/train.sh e7 --run      # e2, raw advantages + directional gain (OraRL)
#   bash scripts/train.sh e1-1 --run    # e1, in-page states also scored on their region
#   bash scripts/train.sh e1-2 --run    # e1-1 + unnormalized credit on blamed code lines
#   bash scripts/train.sh e1-3 --run    # e1 + self-distillation on the interaction trace
#   bash scripts/train.sh e1-4 --run    # e1-3 + aligned student page screenshots
#   bash scripts/train.sh negrl --run   # e1 + offline loop row (neg) paired with the gold window (pos)
#   bash scripts/train.sh negrl-neg --run  # e1 + offline loop row only
# e5 (self-distillation) is reserved and exits without starting.
# e1-1 / e1-2 need teacher regions first: python -m webvibe_rl.cli regions SITE CONTRACT_DIR.
# negrl / negrl-neg need work/negrl/negatives.jsonl first: python scripts/build_negrl.py
#   (optionally --harvest DIR with greedy scripts/rollout.py outputs).
#   Knobs: WVRL_NEGRL_PATH  WVRL_NEGRL_TAU (0.3)  WVRL_NEGRL_CAP_RATIO (1.2)
#          WVRL_NEGRL_CAP_MIN (0.05)  WVRL_NEGRL_CAP_MAX (1.0)  WVRL_NEGRL_MASK_ACTIVE (1)
#
# Repair / credit knobs, exported before the command if you want to override:
#   WVRL_REPAIR_MAX_PER_GROUP  WVRL_REPAIR_DELTA  WVRL_REPAIR_FUZZY
#   WVRL_REPAIR_MAX_TOKENS     WVRL_REPAIR_TEMPERATURE  WVRL_CREDIT_ALPHA
#   WVRL_REPAIR_BASE_URLS      WVRL_REPAIR_MODEL  (frozen writer; actor = policy)
#   WVRL_JUDGE=on              score V with the MLLM instead of OCR + DINOv2
set -euo pipefail
if [[ $# -lt 1 ]]; then
  echo "usage: bash scripts/train.sh {e1|e1-1|e1-2|e1-3|e1-4|e2|e3|e4|e5|e6|e7|negrl|negrl-neg} [--run] [extra verl args]" >&2
  exit 2
fi
MODE="$1"
shift
RL_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
# shellcheck disable=SC1091
source "$RL_ROOT/env.sh"
_ws=/workspace/tencenjiang
[[ -d $_ws/WebVibe ]] || _ws=/mnt/sn-or-0004/youtu-vl/tencenjiang
# Interpreter for torch, vllm, ray, deepspeed, and the local verl tree.
TRAIN_PY="${TRAIN_PY:-$_ws/miniconda3/envs/orarl/bin/python}"
# RL holds webvibe_rl; its parent holds the verl tree the actor loss lives in.
export PYTHONPATH="$RL_ROOT:$(dirname "$RL_ROOT"):${PYTHONPATH:-}"
export WVRL_FORMAT_PROMPT="$RL_ROOT/configs/format_identity.jinja"
export WVRL_JUDGE="${WVRL_JUDGE:-off}"
MODEL="${MODEL:-$_ws/WebVibe/SFT/outputs/swift_run_20260926/full_sp1_bs32_39k/v0-20260927-123722/checkpoint-1239}"
exec "$TRAIN_PY" -m webvibe_rl.launch "$MODE" -- \
  --config "$RL_ROOT/configs/grpo_webvibe.yaml" \
  --model "$MODEL" \
  --train-data "$RL_ROOT/work/orarl/rl.jsonl" \
  --val-data "$RL_ROOT/work/orarl/eval.jsonl" \
  --output "$RL_ROOT/work/ckpts/$MODE" \
  --gpus 8 \
  "$@"
