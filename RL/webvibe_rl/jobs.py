"""Run `python -m webvibe_rl.cli ...` in a fresh process group with a hard timeout.

Browsers occasionally hang; killing the whole group is the only reliable way
to reclaim them.  The interpreter defaults to WVRL_PY (the environment with
Playwright), so callers running under another environment still work.
"""
from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path


def cli_python() -> str:
    return os.environ.get("WVRL_PY") or sys.executable


def cli_env() -> dict[str, str]:
    env = dict(os.environ)
    root = str(Path(__file__).resolve().parents[1])
    env["PYTHONPATH"] = root + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    # Chromium runs only in these processes; the trainer keeps its own HOME and caches.
    if env.get("WVRL_BROWSER_HOME"):
        env["HOME"] = env["WVRL_BROWSER_HOME"]
    return env


def run_cli(argv: list[str], timeout: int) -> dict:
    t = time.time()
    proc = subprocess.Popen([cli_python(), "-m", "webvibe_rl.cli", *argv], stdout=subprocess.PIPE,
                            stderr=subprocess.PIPE, text=True, start_new_session=True, env=cli_env())
    try:
        out, err = proc.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        os.killpg(proc.pid, signal.SIGKILL)
        proc.communicate()
        return {"task": argv, "error": f"timeout after {timeout}s"}
    lines = [line for line in out.splitlines() if line.startswith("{")]
    if proc.returncode != 0 or not lines:
        return {"task": argv, "error": (err.strip().splitlines() or ["no output"])[-1][:400],
                "seconds": round(time.time() - t, 1)}
    res = json.loads(lines[-1])
    res["task"] = argv
    return res
