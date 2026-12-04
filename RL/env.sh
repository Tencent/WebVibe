# Source this from the RL directory or via its absolute path after you clone the repo.
_rl_root=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
_repo_root=$(cd "$_rl_root/.." && pwd)
export WEBVIBE_ROOT="$_repo_root"
export PYTHONPATH="$_rl_root:$_repo_root${PYTHONPATH:+:$PYTHONPATH}"
export WVRL_FORMAT_PROMPT="$_rl_root/configs/format_identity.jinja"
if [[ -f "$_rl_root/env.local.sh" ]]; then
  # shellcheck disable=SC1091
  source "$_rl_root/env.local.sh"
fi
export WVRL_JUDGE="${WVRL_JUDGE:-off}"
