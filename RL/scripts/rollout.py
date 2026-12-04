"""Sample N responses per site from the vLLM replicas started by serve_policy.sh.

Images are resized exactly as in SFT (MAX_PIXELS=921600, 32-pixel grid), so the
policy sees training-time inputs.  Output: one JSON file per site.
"""
from __future__ import annotations

import argparse
import asyncio
import base64
import io
import json
import random
import sys
import time
from pathlib import Path

import aiohttp
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from webvibe_rl.images import localize, smart_resize  # noqa: E402


def image_url(path: Path) -> str:
    im = Image.open(path).convert("RGB")
    h, w = smart_resize(im.height, im.width)
    buf = io.BytesIO()
    im.resize((w, h), Image.BICUBIC).save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def build_messages(row: dict, root: Path) -> list[dict]:
    """SFT prompts carry one <image> tag per prototype, in order."""
    images = [localize(p, root) for p in row["images"]]
    parts, text = [], row["prompt"]
    pieces = text.split("<image>")
    if len(pieces) - 1 == len(images):
        for i, piece in enumerate(pieces):
            if piece:
                parts.append({"type": "text", "text": piece})
            if i < len(images):
                parts.append({"type": "image_url", "image_url": {"url": image_url(images[i])}})
    else:
        parts = [{"type": "image_url", "image_url": {"url": image_url(p)}} for p in images]
        parts.append({"type": "text", "text": text.replace("<image>", "")})
    return [{"role": "user", "content": parts}]


async def sample(session, url: str, messages, args) -> dict:
    body = {"model": "policy", "messages": messages, "n": args.n, "temperature": args.temperature,
            "top_p": args.top_p, "max_tokens": args.max_tokens,
            "chat_template_kwargs": {"enable_thinking": False}}
    async with session.post(url, json=body, timeout=aiohttp.ClientTimeout(total=args.timeout)) as resp:
        data = await resp.json()
    if "choices" not in data:
        raise RuntimeError(str(data)[:400])
    return data


async def worker(queue: asyncio.Queue, port: int, args, root: Path, out_dir: Path, stats: dict) -> None:
    url = f"http://127.0.0.1:{port}/v1/chat/completions"
    async with aiohttp.ClientSession() as session:
        while True:
            row = await queue.get()
            if row is None:
                return
            dest = out_dir / f"{row['site_id']}.json"
            t = time.time()
            try:
                messages = await asyncio.to_thread(build_messages, row, root)
                data = await sample(session, url, messages, args)
                dest.write_text(json.dumps({
                    "site_id": row["site_id"], "seconds": round(time.time() - t, 1),
                    "prompt_tokens": data["usage"]["prompt_tokens"],
                    "responses": [{"text": c["message"]["content"], "finish": c["finish_reason"]}
                                  for c in data["choices"]],
                    "completion_tokens": data["usage"]["completion_tokens"],
                }, ensure_ascii=False))
                stats["done"] += 1
            except Exception as error:  # noqa: BLE001
                stats["failed"] += 1
                print(f"{row['site_id']} failed: {type(error).__name__}: {str(error)[:300]}", flush=True)
            if (stats["done"] + stats["failed"]) % 10 == 0:
                print(f"{stats} {time.time() - stats['t0']:.0f}s", flush=True)


async def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("pool", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--top-p", type=float, default=1.0)
    ap.add_argument("--max-tokens", type=int, default=28000)
    ap.add_argument("--ports", default="8200-8207")
    ap.add_argument("--per-port", type=int, default=4)
    ap.add_argument("--timeout", type=int, default=5400)
    ap.add_argument("--root", type=Path, default=Path("/workspace/tencenjiang"))
    args = ap.parse_args()

    lo, hi = map(int, args.ports.split("-"))
    rows = [json.loads(l) for l in args.pool.read_text().splitlines() if l.strip()]
    if args.limit:
        rows = rows[: args.limit]
    args.out.mkdir(parents=True, exist_ok=True)
    rows = [r for r in rows if not (args.out / f"{r['site_id']}.json").exists()]
    random.Random(0).shuffle(rows)
    queue: asyncio.Queue = asyncio.Queue()
    for r in rows:
        queue.put_nowait(r)
    workers = [port for port in range(lo, hi + 1) for _ in range(args.per_port)]
    for _ in workers:
        queue.put_nowait(None)
    stats = {"done": 0, "failed": 0, "t0": time.time()}
    print(f"{len(rows)} sites, {len(workers)} concurrent requests x n={args.n}", flush=True)
    await asyncio.gather(*(worker(queue, p, args, args.root, args.out, stats) for p in workers))
    print(f"finished {stats} {time.time() - stats['t0']:.0f}s", flush=True)


if __name__ == "__main__":
    asyncio.run(main())
