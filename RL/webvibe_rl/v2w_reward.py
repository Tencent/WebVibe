"""Batch reward for GRPO on Vision2Web L2: `webvibe_rl.v2w_reward:compute_score`.

Each response is scored by `python -m webvibe_rl.v2w_score` in its own process
(see v2w_score for the protocol). A response the scorer or judge could not
score is retried once at lower concurrency; if it still fails it gets the mean
reward of the valid responses of the same task, so its advantage is ~0.

    WVRL_REWARD_WORKERS   parallel scorer processes (default 64)
    WVRL_REWARD_TIMEOUT   seconds per response (default 900)
"""
from __future__ import annotations

import json
import os
import shutil
import signal
import subprocess
import tempfile
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from .jobs import cli_env, cli_python

REWARD_NAME = "v2w"
REWARD_TYPE = "batch"


def _task(ground_truth: Any) -> str:
    return (ground_truth if isinstance(ground_truth, dict) else json.loads(ground_truth))["site_id"]


def _run(argv: list[str], timeout: int) -> dict:
    t = time.time()
    proc = subprocess.Popen([cli_python(), "-m", "webvibe_rl.v2w_score", *argv], stdout=subprocess.PIPE,
                            stderr=subprocess.PIPE, text=True, start_new_session=True, env=cli_env())
    try:
        out, err = proc.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        os.killpg(proc.pid, signal.SIGKILL)
        proc.communicate()
        return {"error": f"timeout after {timeout}s"}
    lines = [line for line in out.splitlines() if line.startswith("{")]
    if proc.returncode != 0 or not lines:
        return {"error": (err.strip().splitlines() or ["no output"])[-1][:400], "seconds": round(time.time() - t, 1)}
    return json.loads(lines[-1])


def _all(tasks: list[list[str]], workers: int, timeout: int) -> list[dict]:
    with ThreadPoolExecutor(max(1, workers)) as pool:
        return list(pool.map(lambda argv: _run(argv, timeout), tasks))


def compute_score(reward_inputs: list[dict[str, Any]]) -> list[dict[str, float]]:
    workers = int(os.environ.get("WVRL_REWARD_WORKERS", 64))
    timeout = int(os.environ.get("WVRL_REWARD_TIMEOUT", 900))
    scratch = Path(tempfile.mkdtemp(prefix="wv2w_batch_", dir=os.environ.get("WVRL_SHOTS_ROOT", "/tmp")))
    try:
        sites, tasks = [], []
        for i, item in enumerate(reward_inputs):
            task = _task(item["ground_truth"])
            path = scratch / f"{i}.txt"
            path.write_text(item["response"] or "", encoding="utf-8")
            sites.append(task)
            tasks.append([task, str(path), str(int(item.get("response_length", 0)))])
        results = _all(tasks, workers, timeout)
        failed = [i for i, r in enumerate(results) if "error" in r]
        if failed:
            for i, r in zip(failed, _all([tasks[i] for i in failed], max(1, workers // 4), timeout)):
                results[i] = r
    finally:
        shutil.rmtree(scratch, ignore_errors=True)

    valid: dict[str, list[float]] = defaultdict(list)
    for task, r in zip(sites, results):
        if "error" not in r:
            valid[task].append(float(r["reward"]))
    scores = []
    for task, r in zip(sites, results):
        if "error" in r:
            peers = valid.get(task) or [0.0]
            scores.append({"overall": sum(peers) / len(peers), "functional": 0.0, "visual": 0.0, "gate": 0.0,
                           "truncated": 0.0, "blank": 0.0, "scorer_error": 1.0})
        else:
            scores.append({"overall": float(r["reward"]), "functional": float(r["F"]), "visual": float(r["V"]),
                           "gate": float(r["gate"]), "truncated": float(r.get("truncated", 0)),
                           "blank": float(r.get("blank", 0)), "scorer_error": 0.0})
    return scores
