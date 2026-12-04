"""Verified self-repair pilot: the policy edits its own below-average responses.

For every response whose reward is below its group mean, the policy sees the
original prompt, its own answer and the test report, and must reply with
SEARCH/REPLACE blocks.  Edits are applied and the repaired page is written as
a response file ready for `webvibe_rl.cli score`.

    python scripts/repair.py work/rollouts/NAME work/score_NAME.jsonl work/repairs/NAME
"""
from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import aiohttp

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rollout import build_messages  # noqa: E402
from webvibe_rl import edits  # noqa: E402
from webvibe_rl.prompts import INSTRUCTION, INSTRUCTION_V2  # noqa: E402


def gate_feedback(row: dict) -> str:
    lines = ["The page did not render usable content:"]
    lines += [f"- {r}" for r in row.get("gate_reasons") or []]
    return "\n".join(lines)


def candidates(scores: Path, margin: float) -> list[dict]:
    groups = defaultdict(list)
    for line in scores.read_text().splitlines():
        row = json.loads(line)
        if "error" in row:
            continue
        groups[row["task"][1]].append(row)
    out = []
    for sid, group in groups.items():
        mean = sum(r["reward"] for r in group) / len(group)
        for r in group:
            if r["reward"] < mean - margin or r["reward"] < 0.5:
                k = int(Path(r["task"][3]).stem.rsplit("_", 1)[1])
                out.append({"site_id": sid, "k": k, "reward": r["reward"], "group_mean": mean,
                            "feedback": r.get("feedback") or gate_feedback(r)})
    return out


async def run(args) -> None:
    pool = {json.loads(l)["site_id"]: json.loads(l) for l in args.pool.read_text().splitlines()}
    cands = candidates(args.scores, args.margin)
    if args.limit:
        cands = cands[: args.limit]
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "resp").mkdir(exist_ok=True)
    instruction = INSTRUCTION_V2 if args.prompt == "v2" else INSTRUCTION
    lo, hi = map(int, args.ports.split("-"))
    queue: asyncio.Queue = asyncio.Queue()
    for c in cands:
        queue.put_nowait(c)
    ports = [p for p in range(lo, hi + 1) for _ in range(args.per_port)]
    for _ in ports:
        queue.put_nowait(None)
    sink = (args.out / "repairs.jsonl").open("a")
    t0, done = time.time(), [0]
    print(f"{len(cands)} repair candidates", flush=True)

    async def worker(port: int) -> None:
        url = f"http://127.0.0.1:{port}/v1/chat/completions"
        async with aiohttp.ClientSession() as session:
            while (c := await queue.get()) is not None:
                record = json.loads((args.rollouts / f"{c['site_id']}.json").read_text())
                original = record["responses"][c["k"]]["text"] or ""
                messages = await asyncio.to_thread(build_messages, pool[c["site_id"]], args.root)
                messages += [{"role": "assistant", "content": original},
                             {"role": "user", "content": instruction.format(feedback=c["feedback"])}]
                body = {"model": "policy", "messages": messages, "n": args.n, "temperature": args.temperature,
                        "max_tokens": args.max_tokens, "chat_template_kwargs": {"enable_thinking": False}}
                try:
                    async with session.post(url, json=body,
                                            timeout=aiohttp.ClientTimeout(total=args.timeout)) as resp:
                        data = await resp.json()
                    choices = data["choices"]
                except Exception as error:  # noqa: BLE001
                    print(f"{c['site_id']}_{c['k']} failed: {str(error)[:200]}", flush=True)
                    continue
                for j, choice in enumerate(choices):
                    text = choice["message"]["content"] or ""
                    blocks = edits.parse(text)
                    repaired, stats = await asyncio.to_thread(edits.apply, original, blocks, args.fuzzy)
                    name = f"{c['site_id']}_{c['k']}_r{j}"
                    (args.out / "resp" / f"{name}.txt").write_text(repaired)
                    sink.write(json.dumps({**c, "j": j, "name": name, "finish": choice["finish_reason"],
                                           "repair_tokens": len(text) // 4, "stats": stats,
                                           "raw": text[:6000]}, ensure_ascii=False) + "\n")
                sink.flush()
                done[0] += 1
                if done[0] % 20 == 0:
                    print(f"{done[0]}/{len(cands)} {time.time() - t0:.0f}s", flush=True)

    await asyncio.gather(*(worker(p) for p in ports))
    print(f"finished {done[0]} {time.time() - t0:.0f}s", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("rollouts", type=Path)
    ap.add_argument("scores", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--pool", type=Path, default=Path("work/pool/calib.jsonl"))
    ap.add_argument("--margin", type=float, default=0.02)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--n", type=int, default=2)
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--max-tokens", type=int, default=6000)
    ap.add_argument("--ports", default="8200-8207")
    ap.add_argument("--per-port", type=int, default=8)
    ap.add_argument("--timeout", type=int, default=1800)
    ap.add_argument("--root", type=Path, default=Path("/workspace/tencenjiang"))
    ap.add_argument("--prompt", choices=["v1", "v2"], default="v1")
    ap.add_argument("--fuzzy", type=float, default=0.0)
    asyncio.run(run(ap.parse_args()))


if __name__ == "__main__":
    main()
