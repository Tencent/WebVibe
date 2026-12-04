#!/usr/bin/env bash
# Compatibility wrapper. Prefer: bash scripts/train.sh e1
set -euo pipefail
DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
exec bash "$DIR/train.sh" e1 "$@"
