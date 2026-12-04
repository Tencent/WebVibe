"""Run one `webvibe_rl.cli` job per line of a task file with a hard timeout.

Task file: one JSON list of cli arguments per line.  Results are appended to
the output jsonl; tasks already recorded there are skipped, so a crashed run
can simply be restarted.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from threading import Lock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from webvibe_rl.jobs import run_cli as run_one  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("tasks", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--timeout", type=int, default=240)
    args = ap.parse_args()

    tasks = [json.loads(l) for l in args.tasks.read_text().splitlines() if l.strip()]
    done = set()
    if args.out.exists():
        for line in args.out.read_text().splitlines():
            try:
                done.add(tuple(json.loads(line)["task"]))
            except (ValueError, KeyError):
                pass
    todo = [t for t in tasks if tuple(t) not in done]
    print(f"{len(tasks)} tasks, {len(todo)} to run", flush=True)
    lock, t0, n = Lock(), time.time(), 0
    with ThreadPoolExecutor(args.workers) as pool, args.out.open("a") as sink:
        futures = [pool.submit(run_one, t, args.timeout) for t in todo]
        for fut in as_completed(futures):
            res = fut.result()
            with lock:
                n += 1
                sink.write(json.dumps(res, ensure_ascii=False) + "\n")
                sink.flush()
                if n % 20 == 0 or n == len(todo):
                    print(f"{n}/{len(todo)} {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
