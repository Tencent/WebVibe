# Source before running anything under WebVibe/RL.
_ws=/workspace/tencenjiang; [ -d $_ws/WebVibe ] || _ws=/mnt/sn-or-0004/youtu-vl/tencenjiang
export PLAYWRIGHT_BROWSERS_PATH=$_ws/WebVibe/RL/ms-playwright
export WVRL_PY=$_ws/miniconda3/envs/smart-synthesis/bin/python
export WVRL_METRIC_PY=$_ws/miniconda3/envs/orarl/bin/python
export WVRL_VLLM_PY=$_ws/miniconda3/envs/naive/bin/python
export PYTHONPATH=$_ws/WebVibe/RL:${PYTHONPATH:-}
# MLLM visual judge. The default reward does not call it.
# WVRL_JUDGE=on switches V back to the MLLM. WVRL_METRIC_PY runs OCR and DINOv2.
# env.local.sh overrides these placeholders when that file exists.
[ -f "$_ws/WebVibe/RL/env.local.sh" ] && . "$_ws/WebVibe/RL/env.local.sh"
export WVRL_JUDGE_BASE_URL="${WVRL_JUDGE_BASE_URL:-YOUR BASE URL}"
export WVRL_JUDGE_MODEL="${WVRL_JUDGE_MODEL:-YOUR JUDGE MODEL}"
export WVRL_JUDGE_API_KEY="${WVRL_JUDGE_API_KEY:-YOUR API KEY}"
export WVRL_JUDGE_THINKING=${WVRL_JUDGE_THINKING:-1}
export WVRL_JUDGE=${WVRL_JUDGE:-off}
# Frozen repair writer.
# Set WVRL_REPAIR_BASE_URLS=actor to ask the training policy instead.
export WVRL_REPAIR_BASE_URLS="${WVRL_REPAIR_BASE_URLS:-YOUR BASE URL}"
export WVRL_REPAIR_MODEL="${WVRL_REPAIR_MODEL:-YOUR JUDGE MODEL}"
