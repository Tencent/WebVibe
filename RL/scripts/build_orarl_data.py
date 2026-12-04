"""Convert a site pool into OraRL training rows.

Images are pre-resized with the SFT rule (MAX_PIXELS=921600 on a 32-pixel
grid) so OraRL's own resize and the Qwen processor leave them untouched and
the policy sees exactly its SFT inputs.

    python scripts/build_orarl_data.py work/pool/rl.jsonl work/orarl/rl.jsonl
"""
from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from webvibe_rl.images import localize, smart_resize  # noqa: E402
from webvibe_rl.paths import workspace  # noqa: E402


def resize_to(src: Path, dest: Path) -> str:
    if not dest.exists():
        im = Image.open(src).convert("RGB")
        h, w = smart_resize(im.height, im.width)
        dest.parent.mkdir(parents=True, exist_ok=True)
        im.resize((w, h), Image.BICUBIC).save(dest, format="PNG")
    return str(dest)


def convert(row: dict, idx: int, image_root: Path, root: Path) -> dict:
    sid = row["site_id"]
    images = [resize_to(localize(p, root), image_root / sid / f"{i:02d}.png")
              for i, p in enumerate(row["images"])]
    return {"problem": row["prompt"], "images": images, "answer": json.dumps({"site_id": sid}),
            "problem_type": "webvibe", "problem_id": idx, "data_type": "image"}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("pool", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--image-root", type=Path, default=Path("work/orarl/images"))
    ap.add_argument("--workers", type=int, default=32)
    args = ap.parse_args()
    root = workspace()
    image_root = args.image_root.resolve()
    rows = [json.loads(l) for l in args.pool.read_text().splitlines() if l.strip()]
    with ThreadPoolExecutor(args.workers) as pool:
        out = list(pool.map(lambda p: convert(p[1], p[0], image_root, root), enumerate(rows)))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in out))
    print(f"{len(out)} rows -> {args.out}")


if __name__ == "__main__":
    main()
