"""Sample the RL site pool and a calibration pool from the SFT prompts.

Sites of the SFT validation file are held out for evaluation.  Every chosen
site keeps its SFT user prompt and prototype images, so RL prompts match SFT.
"""
from __future__ import annotations

import argparse
import json
import random
import re
from pathlib import Path

from webvibe_rl.paths import Site, workspace

SITE = re.compile(r"hashed/(site_\d+)/")


def sites_of(path: Path) -> set[str]:
    out = set()
    with path.open() as handle:
        for line in handle:
            match = SITE.search(line[:4000]) or SITE.search(line)
            if match:
                out.add(match.group(1))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    root = workspace() / "WebVibe/SFT/data"
    ap.add_argument("--train", type=Path, default=root / "swift_hashed_novideo_39820_le35k.jsonl")
    ap.add_argument("--val", type=Path, default=root / "swift_hashed_novideo_le35k_val877.jsonl")
    ap.add_argument("--rl", type=int, default=1000)
    ap.add_argument("--calib", type=int, default=100)
    ap.add_argument("--eval", type=int, default=200)
    ap.add_argument("--seed", type=int, default=20260930)
    ap.add_argument("--out", type=Path, default=Path("work/pool"))
    args = ap.parse_args()

    held_out = sites_of(args.val)
    rng = random.Random(args.seed)
    rows: dict[str, dict] = {}
    val_rows: dict[str, dict] = {}
    for path, bucket in ((args.train, rows), (args.val, val_rows)):
        with path.open() as handle:
            for line in handle:
                match = SITE.search(line[:4000]) or SITE.search(line)
                if not match or match.group(1) in bucket:
                    continue
                sid = match.group(1)
                if bucket is rows and sid in held_out:
                    continue
                record = json.loads(line)
                user = record["messages"][0]["content"]
                bucket[sid] = {"site_id": sid, "prompt": user,
                               "images": list(record.get("images") or [])}

    def usable(sid: str) -> bool:
        site = Site(sid)
        return site.teacher_html.exists() and site.contract_path.exists()

    train_ids = sorted(rows)
    rng.shuffle(train_ids)
    picked: list[str] = []
    for sid in train_ids:
        if usable(sid):
            picked.append(sid)
        if len(picked) >= args.rl + args.calib:
            break
    val_ids = sorted(val_rows)
    rng.shuffle(val_ids)
    eval_ids = [sid for sid in val_ids if usable(sid)][: args.eval]

    args.out.mkdir(parents=True, exist_ok=True)
    splits = {"calib": picked[: args.calib], "rl": picked[args.calib:], "eval": eval_ids}
    for name, ids in splits.items():
        source = val_rows if name == "eval" else rows
        with (args.out / f"{name}.jsonl").open("w") as handle:
            for sid in ids:
                handle.write(json.dumps(source[sid], ensure_ascii=False) + "\n")
    print(json.dumps({"train_sites": len(rows), "held_out": len(held_out),
                      **{k: len(v) for k, v in splits.items()}}))


if __name__ == "__main__":
    main()
