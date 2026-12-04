#!/usr/bin/env python3
"""Drop SFT sequences over 35k tokens.

With --input/--output every line of the given JSONL files is scored. Without
arguments it rebuilds the original merge of the two same-standard files.

Token length matches the previous Swift preflight: chat text plus image tokens
at MAX_PIXELS=921600 (at most 900 tokens per image). A constant 2-token offset
against that preflight is subtracted so the cutoff is the same one used for
swift_hashed_novideo_le35k.jsonl.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from PIL import Image
from transformers import AutoTokenizer

ROOT = Path("/mnt/sn-or-0004/youtu-vl/tencenjiang")
OLD = ROOT / "WebVibe/SFT/data/swift_hashed_novideo.jsonl"
NEW = ROOT / "WebVibe/SFT_Gen/output/curriculum_batch_100k_sft_20260927/sft_train.jsonl"
PRE = ROOT / "WebVibe/SFT/outputs/sft_run_20260926/data/preflight.jsonl"
DST = ROOT / "WebVibe/SFT/data/swift_hashed_novideo_39820_le35k.jsonl"
LIMIT = 35000
FACTOR = 32
MAX_PIXELS = 921600
MIN_PIXELS = 4 * FACTOR * FACTOR
OFFSET = 2
SITE = re.compile(r"(site_\d+)")
PAD = "<|vision_start|><|image_pad|><|vision_end|>"


def smart_resize(height: int, width: int) -> tuple[int, int]:
    def by(number: float, fn) -> int:
        return int(fn(number / FACTOR) * FACTOR)

    h_bar = max(FACTOR, by(height, round))
    w_bar = max(FACTOR, by(width, round))
    if h_bar * w_bar > MAX_PIXELS:
        beta = math.sqrt((height * width) / MAX_PIXELS)
        h_bar = by(height / beta, math.floor)
        w_bar = by(width / beta, math.floor)
    elif h_bar * w_bar < MIN_PIXELS:
        beta = math.sqrt(MIN_PIXELS / (height * width))
        h_bar = by(height * beta, math.ceil)
        w_bar = by(width * beta, math.ceil)
    return h_bar, w_bar


def image_tokens(path: str) -> int:
    local = path.replace("/workspace/tencenjiang", str(ROOT))
    with Image.open(local) as image:
        width, height = image.size
    resized_h, resized_w = smart_resize(height, width)
    return resized_h * resized_w // 1024


def sequence_tokens(tokenizer, record: dict) -> int:
    user = record["messages"][0]["content"].replace("<image>", PAD)
    assistant = record["messages"][1]["content"]
    text = (
        "<|im_start|>user\n"
        + user
        + "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
        + assistant
        + "<|im_end|>\n"
    )
    text_tokens = len(tokenizer.encode(text, add_special_tokens=False))
    extra = sum(image_tokens(path) - 1 for path in record.get("images") or [])
    return text_tokens + extra - OFFSET


def site_id(record: dict) -> str:
    images = record.get("images") or []
    if not images:
        return ""
    match = SITE.search(images[0])
    return match.group(1) if match else ""


_TOKENIZER = None


def _init_worker() -> None:
    global _TOKENIZER
    _TOKENIZER = AutoTokenizer.from_pretrained(
        ROOT / "models/Qwen3.5-9B", trust_remote_code=True
    )


def _score(line: str) -> str | None:
    record = json.loads(line)
    if sequence_tokens(_TOKENIZER, record) > LIMIT:
        return None
    return training_line(record)


def training_line(record: dict) -> str:
    return json.dumps(
        {"images": record["images"], "messages": record["messages"]},
        ensure_ascii=False,
    ) + "\n"


def filter_files(inputs: list[Path], destination: Path, workers: int) -> None:
    """Score every line of `inputs` with the tokenizer and keep those within LIMIT."""
    temporary = destination.with_suffix(".jsonl.tmp")
    kept = dropped = 0
    with temporary.open("w") as out, ProcessPoolExecutor(
        max_workers=workers, initializer=_init_worker
    ) as pool:
        for source in inputs:
            with source.open() as handle:
                for index, scored in enumerate(pool.map(_score, handle, chunksize=4), 1):
                    if scored is None:
                        dropped += 1
                    else:
                        out.write(scored)
                        kept += 1
                    if index % 1000 == 0:
                        print(f"{source.name} {index} kept={kept} dropped={dropped}", flush=True)
    temporary.replace(destination)
    print(f"[done] kept={kept} dropped={dropped} -> {destination}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, nargs="+", help="JSONL files to score in full")
    parser.add_argument("--output", type=Path, help="destination JSONL for --input")
    args = parser.parse_args()
    workers = int(os.environ.get("FILTER_WORKERS", "16"))
    if args.input:
        if not args.output:
            parser.error("--output is required with --input")
        filter_files(args.input, args.output, workers)
        return

    known: dict[str, int] = {}
    with PRE.open() as handle:
        for line in handle:
            row = json.loads(line)
            if row.get("status") == "ok" and row.get("id"):
                known[row["id"]] = int(row["tokens"])
    print(f"preflight {len(known)}", flush=True)

    temporary = DST.with_suffix(".jsonl.tmp")
    kept = dropped = missing = 0
    with temporary.open("w") as out:
        with OLD.open() as handle:
            for line in handle:
                record = json.loads(line)
                sid = site_id(record)
                tokens = known.get(sid)
                if tokens is None:
                    missing += 1
                    continue
                if tokens > LIMIT:
                    dropped += 1
                    continue
                out.write(line if line.endswith("\n") else line + "\n")
                kept += 1
        print(f"old kept={kept} dropped={dropped} missing_preflight={missing}", flush=True)

        new_kept = new_dropped = 0
        with NEW.open() as handle, ProcessPoolExecutor(
            max_workers=workers, initializer=_init_worker
        ) as pool:
            print(f"new workers={workers}", flush=True)
            for index, scored in enumerate(pool.map(_score, handle, chunksize=4), 1):
                if scored is None:
                    new_dropped += 1
                else:
                    out.write(scored)
                    new_kept += 1
                if index % 1000 == 0:
                    print(f"new {index} kept={new_kept} dropped={new_dropped}", flush=True)
        print(f"new kept={new_kept} dropped={new_dropped}", flush=True)
        kept += new_kept
        dropped += new_dropped

    temporary.replace(DST)
    print(f"[done] kept={kept} dropped={dropped} -> {DST}", flush=True)


if __name__ == "__main__":
    main()
