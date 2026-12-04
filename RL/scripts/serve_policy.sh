#!/usr/bin/env bash
# One vLLM replica per GPU (TP=1), ports BASE_PORT..BASE_PORT+N-1.
#   MODEL_PATH=... N_GPUS=8 BASE_PORT=8200 bash serve_policy.sh
set -euo pipefail
RL_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "$RL_ROOT/env.sh"
MODEL_PATH="${MODEL_PATH:?set MODEL_PATH}"
N_GPUS="${N_GPUS:-8}"
BASE_PORT="${BASE_PORT:-8200}"
LOG_DIR="${LOG_DIR:-$RL_ROOT/work/vllm_logs}"
MAX_IMAGES_PER_PROMPT="${MAX_IMAGES_PER_PROMPT:-12}"
mkdir -p "$LOG_DIR"
for ((i = 0; i < N_GPUS; i++)); do
  CUDA_VISIBLE_DEVICES=$i nohup "$WVRL_VLLM_PY" -m vllm.entrypoints.openai.api_server \
    --model "$MODEL_PATH" \
    --served-model-name policy \
    --host 127.0.0.1 \
    --port $((BASE_PORT + i)) \
    --dtype bfloat16 \
    --max-model-len "${MAX_MODEL_LEN:-49152}" \
    --max-num-seqs "${MAX_NUM_SEQS:-32}" \
    --gpu-memory-utilization 0.9 \
    --enable-prefix-caching \
    --limit-mm-per-prompt "{\"image\":${MAX_IMAGES_PER_PROMPT},\"video\":0}" \
    --default-chat-template-kwargs '{"enable_thinking":false}' \
    > "$LOG_DIR/vllm_$i.log" 2>&1 &
done
echo "launched $N_GPUS replicas from port $BASE_PORT"
