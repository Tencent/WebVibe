#!/bin/bash
# Full SFT on one nested v3 scaling set (10k, 20k, 30k) or all remaining sites.
# The optimization recipe matches launch_sft5k_9b_v3.sh.
set -euo pipefail

if [[ $# -ne 1 || ! $1 =~ ^(10000|20000|30000|all)$ ]]; then
    echo "usage: $0 {10000|20000|30000|all}" >&2
    exit 2
fi

size=$1
if [[ $size == all ]]; then
    label=all
else
    label=$((size / 1000))k
fi

if [[ ! -e /workspace/tencenjiang ]]; then
    ln -s /workspace/youtu-vl/tencenjiang /workspace/tencenjiang
fi

root=/workspace/tencenjiang
repo=$root/WebVibe
export PYTHONPATH="$repo/SFT/pythonpath:$repo/SFT${PYTHONPATH:+:$PYTHONPATH}"
run_dir=${SFT_RUN_ROOT:-$repo/SFT/outputs/swift_run_20261022_9b_v3_scaling}
env_dir=$root/envs/swift
model=${SFT_MODEL:-$root/models/Qwen3.5-9B}
num_epochs=${SFT_NUM_EPOCHS:-1}
output_name=${SFT_OUTPUT_NAME:-full_bs32_sft${label}_86k_sp2}
experiment_name=${SFT_EXPERIMENT_NAME:-qwen35_9b_bs32_sft${label}_v3_86k_sp2_wva}
save_steps=${SFT_SAVE_STEPS:-200}
out=$run_dir/$output_name
resume_args=()
if [[ -n ${SFT_RESUME_FROM_CHECKPOINT:-} ]]; then
    [[ -s $SFT_RESUME_FROM_CHECKPOINT/trainer_state.json ]] || {
        echo "Missing resume trainer state" >&2
        exit 1
    }
    out=$(dirname "$SFT_RESUME_FROM_CHECKPOINT")
    resume_args=(--resume_from_checkpoint "$SFT_RESUME_FROM_CHECKPOINT"
                 --resume_only_model false --add_version false)
fi
dataset=$repo/SFT/data/v3_20261022_scaling/sft_${label}.jsonl
val=$repo/SFT/data/v3_20261021/wva.jsonl

[[ $num_epochs =~ ^[1-9][0-9]*$ ]] || {
    echo "SFT_NUM_EPOCHS must be a positive integer: $num_epochs" >&2
    exit 2
}

rows=$(wc -l <"$dataset")
if [[ $size != all && $rows -ne $size ]]; then
    echo "dataset row mismatch: expected=$size actual=$rows path=$dataset" >&2
    exit 1
fi
if [[ $size == all && $rows -ne 31542 ]]; then
    echo "all-data row mismatch: expected=31542 actual=$rows path=$dataset" >&2
    exit 1
fi
[[ $rows -gt 0 ]] || { echo "empty dataset: $dataset" >&2; exit 1; }
[[ -f $val ]] || { echo "missing validation data: $val" >&2; exit 1; }
[[ -x $env_dir/bin/swift ]] || { echo "missing swift: $env_dir/bin/swift" >&2; exit 1; }
[[ -d $model ]] || { echo "missing base model: $model" >&2; exit 1; }

export PATH="$env_dir/bin:$PATH"
export NPROC_PER_NODE=8
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export MAX_PIXELS=921600
export IMAGE_MAX_TOKEN_NUM=900
export TMPDIR=/tmp TEMP=/tmp TMP=/tmp
secret=$repo/RL/env.local.sh
[ -f "$secret" ] && . "$secret"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TOKENIZERS_PARALLELISM=false

sp=2
global_batch=32
max_length=86016
dp=$((NPROC_PER_NODE / sp))
grad_accum=$((global_batch / dp))

mkdir -p "$out"
{
    echo "mode=sft${label}_v3_scaling"
    echo "sp=$sp dp=$dp grad_accum=$grad_accum"
    echo "dataset=$dataset rows=$rows"
    echo "val=$val"
    echo "model=$model"
    echo "max_length=$max_length"
    echo "num_epochs=$num_epochs"
    echo "experiment=$experiment_name"
    echo "started=$(date -Is)"
} | tee "$out/launch_info.txt"

set +e
swift sft \
    --model "$model" \
    --dataset "$dataset" \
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
    --learning_rate 2e-5 \
    --warmup_ratio 0.03 \
    --dataset_num_proc 128 \
    --dataloader_num_workers 4 \
    --output_dir "$out" \
    --num_train_epochs "$num_epochs" \
    --split_dataset_ratio 0 \
    --val_dataset "$val" \
    --group_by_length true \
    --eval_strategy steps \
    --eval_steps 200 \
    --save_strategy steps \
    --save_steps "$save_steps" \
    --save_only_model false \
    --save_total_limit 0 \
    --report_to swanlab \
    --swanlab_project WebVibe-SFT \
    --swanlab_exp_name "$experiment_name" \
    --run_name "$experiment_name" \
    --logging_steps "${SFT_LOGGING_STEPS:-5}" \
    "${resume_args[@]}"
status=$?
set -e

echo "end sft exit=$status finished=$(date -Is)" | tee -a "$out/launch_info.txt"
exit "$status"
