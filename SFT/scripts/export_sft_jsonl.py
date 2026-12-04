#!/usr/bin/env python3
"""Export packed site_*/sft directories to one trainer JSONL.

Skips a site when target/index.html or a listed image is missing.
Does not touch summary_rows.jsonl.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from webvibe_sft.records import training_record  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--batch",
        type=Path,
        default=Path("/mnt/sn-or-0004/youtu-vl/tencenjiang/WebVibe/SFT_Gen/output/curriculum_batch_100k"),
    )
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()
    batch = args.batch
    output = args.output or (batch / "sft_train.jsonl")
    kept = skipped = 0
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        for site in sorted(path for path in batch.iterdir() if path.is_dir() and path.name.startswith("site_")):
            meta = site / "sft" / "meta.json"
            if not meta.is_file():
                continue
            try:
                record = training_record(site / "sft")
            except (FileNotFoundError, ValueError, json.JSONDecodeError) as error:
                skipped += 1
                print(f"skip {site.name} {error}", flush=True)
                continue
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            kept += 1
            if kept % 500 == 0:
                print(f"kept {kept}", flush=True)
    temporary.replace(output)
    print(f"[done] kept={kept} skipped={skipped} → {output}", flush=True)


if __name__ == "__main__":
    main()
