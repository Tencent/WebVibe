#!/usr/bin/env bash
# Full-parameter SFT with ms-swift. Vision encoder stays frozen.
#   SFT_MODEL=Qwen/Qwen3.5-9B SFT_DATASET=train.jsonl SFT_OUTPUT=outputs/sft bash scripts/train.sh
set -euo pipefail
repo=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
export PYTHONPATH="$repo/SFT/pythonpath:$repo/SFT${PYTHONPATH:+:$PYTHONPATH}"
: "${SFT_MODEL:?set SFT_MODEL to a local model directory or a hub id}"
: "${SFT_DATASET:?set SFT_DATASET to the training jsonl}"
: "${SFT_OUTPUT:?set SFT_OUTPUT to the output directory}"
epochs=${SFT_NUM_EPOCHS:-2}
save_steps=${SFT_SAVE_STEPS:-200}
nproc=${NPROC_PER_NODE:-8}
sp=${SFT_SEQUENCE_PARALLEL:-2}
global_batch=${SFT_GLOBAL_BATCH:-32}
max_length=${SFT_MAX_LENGTH:-86016}
dp=$((nproc / sp))
grad_accum=$((global_batch / dp))
report=${SFT_REPORT:-none}
val_args=()
if [[ -n ${SFT_VAL:-} ]]; then
  val_args=(--val_dataset "$SFT_VAL" --eval_strategy steps --eval_steps "$save_steps")
fi
resume_args=()
if [[ -n ${SFT_RESUME_FROM_CHECKPOINT:-} ]]; then
  resume_args=(--resume_from_checkpoint "$SFT_RESUME_FROM_CHECKPOINT" --resume_only_model false --add_version false)
fi
export NPROC_PER_NODE="$nproc"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}"
export MAX_PIXELS="${MAX_PIXELS:-921600}"
export TOKENIZERS_PARALLELISM=false
swift sft \
  --model "$SFT_MODEL" \
  --dataset "$SFT_DATASET" \
  --tuner_type full \
  --freeze_vit true \
  --freeze_aligner true \
  --torch_dtype bfloat16 \
  --attn_impl flash_attn \
  --max_length "$max_length" \
  --truncation_strategy delete \
  --add_non_thinking_prefix true \
  --loss_scale ignore_empty_think \
  --deepspeed zero3 \
  --sequence_parallel_size "$sp" \
  --gradient_checkpointing true \
  --per_device_train_batch_size 1 \
  --per_device_eval_batch_size 1 \
  --gradient_accumulation_steps "$grad_accum" \
  --learning_rate "${SFT_LEARNING_RATE:-2e-5}" \
  --warmup_ratio 0.03 \
  --output_dir "$SFT_OUTPUT" \
  --num_train_epochs "$epochs" \
  --split_dataset_ratio 0 \
  --group_by_length true \
  --save_strategy steps \
  --save_steps "$save_steps" \
  --save_only_model false \
  --save_total_limit 0 \
  --report_to "$report" \
  --logging_steps "${SFT_LOGGING_STEPS:-5}" \
  "${val_args[@]}" \
  "${resume_args[@]}"
