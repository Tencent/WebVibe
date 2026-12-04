#!/usr/bin/env bash
# Install ms-swift and Qwen3.5 training kernels into the swift venv.
# torch and transformers come from the naive env through system site packages.
set -uo pipefail
env=/workspace/tencenjiang/envs/swift
pip="$env/bin/python -m pip"
log=/workspace/tencenjiang/envs/install_swift.log
status=/workspace/tencenjiang/envs/install_swift.status
: > "$status"
step() {
  local name=$1; shift
  echo "=== $(date -Is) $name" >> "$log"
  if "$@" >> "$log" 2>&1; then
    echo "$name ok" >> "$status"
  else
    echo "$name FAILED" >> "$status"
  fi
}
export MAX_JOBS=${MAX_JOBS:-32}
step ms-swift $pip install "ms-swift>=4.3.1" deepspeed "qwen_vl_utils>=0.0.14" liger-kernel swanlab
step flash-linear-attention $pip install -U "flash-linear-attention>=0.4.2" --no-build-isolation
step causal-conv1d $pip install -U git+https://github.com/Dao-AILab/causal-conv1d --no-build-isolation
step flash-attn $pip install "flash-attn==2.8.3" --no-build-isolation
step verify $env/bin/python -c "import swift, deepspeed, fla, torch, transformers; print('swift', swift.__version__, 'deepspeed', deepspeed.__version__, 'torch', torch.__version__, 'transformers', transformers.__version__)"
echo "done" >> "$status"
