#!/usr/bin/env python3
"""Report the v3 pool left for a larger nested SFT set without writing data."""
from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_v3_splits import load_features, read_ok  # noqa: E402

ROOT = Path("/mnt/sn-or-0004/youtu-vl/tencenjiang/WebVibe/SFT/data")
BASE = ROOT / "v3_20261021/sft_5k_ids.txt"
EXCLUDE = ROOT / "v3_20261022_rl2k/sft_exclude_ids.txt"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", type=int, default=30000)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()

    rows = read_ok()
    with ThreadPoolExecutor(32) as pool:
        features = [item for item in pool.map(load_features, rows, chunksize=32) if item]
    eligible = {item["site_id"] for item in features}
    held_out = set(EXCLUDE.read_text(encoding="utf-8").split())
    base = set(BASE.read_text(encoding="utf-8").split())
    free = eligible - held_out - base
    additional_needed = max(0, args.target - len(base))
    remaining = additional_needed - len(free)
    result = {
        "accepted": len(rows),
        "eligible": len(features),
        "held_out": len(eligible & held_out),
        "base": len(eligible & base),
        "free": len(free),
        "target": args.target,
        "additional_needed": additional_needed,
        "remaining": max(0, remaining),
        "ready": remaining <= 0,
    }
    if args.json:
        print(json.dumps(result, sort_keys=True))
    else:
        print(
            f"accepted={result['accepted']} eligible={result['eligible']} "
            f"free={result['free']}/{additional_needed} remaining={result['remaining']} "
            f"ready={str(result['ready']).lower()}"
        )
    raise SystemExit(0 if result["ready"] else 1)


if __name__ == "__main__":
    main()
