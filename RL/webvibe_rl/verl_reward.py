"""Batch reward function for OraRL / verl: `webvibe_rl.verl_reward:compute_score`.

`ground_truth` of every row is a JSON object with the site id.  Each response
is scored in its own browser process (see jobs.run_cli).  A response the
scorer or the judge could not score is retried once at lower concurrency; if
it still fails it receives the mean reward of the valid responses of the same
site, so its GRPO advantage is ~0 instead of being punished as a 0 reward.

Environment knobs:
    WVRL_REWARD_WORKERS   parallel browser processes (default 64)
    WVRL_REWARD_TIMEOUT   seconds per response (default 600)
    WVRL_SHOTS_ROOT       where screenshots are written during scoring (default /tmp)
    WVRL_METRIC_SERVERS   persistent OCR + DINOv2 servers (default one per GPU, 0 = one
                          worker process per response as before)
    WVRL_VISUAL_REGION    1 = V also scores in-page states on their region (e1-1)
    WVRL_BLAME            1 = return per-line responsibility as ``credit`` (e1-2)
    WVRL_SDPO             1 = also return the privileged interaction trace (e1-3)
"""
from __future__ import annotations

import json
import os
import shutil
import tempfile
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from .judge import JudgeUnavailable
from .jobs import run_cli
from .metric_visual import ensure_servers
from .paths import rl_dir

REWARD_NAME = "webvibe"
REWARD_TYPE = "batch"


def _raise_if_judge_unavailable(results: list[dict]) -> None:
    for result in results:
        error = str(result.get("error") or "")
        if "JudgeUnavailable" in error:
            raise JudgeUnavailable(error[:1000])


def _site_id(ground_truth: Any) -> str:
    if isinstance(ground_truth, dict):
        return ground_truth["site_id"]
    return json.loads(ground_truth)["site_id"]


def _score_all(tasks: list[list[str]], workers: int, timeout: int) -> list[dict]:
    with ThreadPoolExecutor(max(1, workers)) as pool:
        return list(pool.map(lambda t: run_cli(t, timeout), tasks))


def compute_score(reward_inputs: list[dict[str, Any]], workers: int | None = None,
                  timeout: int | None = None) -> list[dict[str, float]]:
    workers = workers or int(os.environ.get("WVRL_REWARD_WORKERS", 64))
    timeout = timeout or int(os.environ.get("WVRL_REWARD_TIMEOUT", 600))
    random_visual = os.environ.get("WVRL_VISUAL_RANDOM", "").strip().lower() not in ("", "0", "false", "off")
    if os.environ.get("WVRL_JUDGE", "off") in ("0", "false", "off") and not random_visual:
        os.environ["WVRL_METRIC_SOCKETS"] = os.pathsep.join(ensure_servers())
    root = rl_dir()
    contract_root = Path(os.environ["WVRL_CONTRACT_ROOT"]) if os.environ.get("WVRL_CONTRACT_ROOT") \
        else root / "work" / "contracts"
    scratch = Path(tempfile.mkdtemp(prefix="wvrl_batch_", dir=os.environ.get("WVRL_SHOTS_ROOT", "/tmp")))
    try:
        sites, tasks = [], []
        for i, item in enumerate(reward_inputs):
            sid = _site_id(item["ground_truth"])
            resp = scratch / f"{i}.txt"
            resp.write_text(item["response"] or "", encoding="utf-8")
            sites.append(sid)
            tasks.append(["score", sid, str(contract_root / sid), str(resp), str(scratch / f"shots_{i}")])

        results = _score_all(tasks, workers, timeout)
        _raise_if_judge_unavailable(results)
        failed = [i for i, r in enumerate(results) if "error" in r]
        if failed:
            retry = _score_all([tasks[i] for i in failed], max(1, workers // 4), timeout)
            _raise_if_judge_unavailable(retry)
            for i, r in zip(failed, retry):
                results[i] = r
    finally:
        shutil.rmtree(scratch, ignore_errors=True)

    valid_by_site: dict[str, list[float]] = defaultdict(list)
    for sid, r in zip(sites, results):
        if "error" not in r:
            valid_by_site[sid].append(float(r["reward"]))

    # Repair training reads this text back from the reward metrics. It is not a
    # number, so the trainer drops it before averaging metrics.
    want_feedback = os.environ.get("WVRL_RETURN_FEEDBACK", "") not in ("", "0", "false")
    want_credit = os.environ.get("WVRL_BLAME", "") not in ("", "0", "false")
    want_sdpo = os.environ.get("WVRL_SDPO", "") not in ("", "0", "false")
    want_region = os.environ.get("WVRL_VISUAL_REGION", "") not in ("", "0", "false", "off")
    if want_sdpo:
        from .sdpo import cleanup

        cleanup()
    scores = []
    for sid, r in zip(sites, results):
        if "error" in r:
            peers = valid_by_site.get(sid) or [0.0]
            row = {"overall": sum(peers) / len(peers), "scorer_error": 1.0}
        else:
            row = {
                "overall": float(r["reward"]),
                "functional": float(r["F"]),
                "visual": float(r["V"]),
                "gate": float(r["gate"]),
                "scorer_error": 0.0,
            }
        if want_region:
            # Every row carries the same keys, or the trainer's per-key lists lose row order.
            ok = "error" not in r and r.get("gate")
            row["visual_page"] = float(r.get("V_page", r.get("V", 0.0))) if ok else 0.0
            row["region_states"] = float(sum(1 for x in r.get("regions") or [] if x.get("reached"))) if ok else 0.0
        if want_feedback:
            row["feedback"] = "" if "error" in r else str(r.get("feedback") or "")
        if want_credit or want_sdpo:
            row["credit"] = "" if "error" in r else str(r.get("credit") or "")
        if want_sdpo:
            report = r.get("sdpo") if "error" not in r else None
            if not isinstance(report, dict):
                report = {"report": "", "images": []}
            row["sdpo"] = json.dumps(report, ensure_ascii=False)
        scores.append(row)
    return scores
