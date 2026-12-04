"""Non-MLLM visual score for one pair of screenshots.

The page score is IWR-Bench's low-level visual score: the average of the
full-page OCR Levenshtein similarity and the DINOv2 cosine. Model loading
lives in ``metric_worker``.
"""
from __future__ import annotations

import json
import os
import socket
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from PIL import Image


@dataclass(frozen=True)
class Block:
    text: str
    x0: float
    y0: float
    x1: float
    y1: float


def levenshtein_similarity(left: str, right: str, *, limit: int = 4000) -> float:
    """``1 - dist / max(len)`` on case-folded text. Two empty strings score 0."""
    a = " ".join((left or "").casefold().split())[:limit]
    b = " ".join((right or "").casefold().split())[:limit]
    if not a or not b:
        return 0.0
    if a == b:
        return 1.0
    if len(a) < len(b):
        a, b = b, a
    previous = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        current = [i]
        for j, cb in enumerate(b, 1):
            current.append(min(current[j - 1] + 1, previous[j] + 1, previous[j - 1] + (ca != cb)))
        previous = current
    return max(0.0, 1.0 - previous[-1] / max(len(a), len(b)))


def _crop_hist(image: Image.Image, block: Block) -> list[float] | None:
    width, height = image.size
    x0 = max(0, min(width - 1, int(block.x0 * width)))
    x1 = max(x0 + 1, min(width, int(block.x1 * width)))
    y0 = max(0, min(height - 1, int(block.y0 * height)))
    y1 = max(y0 + 1, min(height, int(block.y1 * height)))
    crop = image.crop((x0, y0, x1, y1)).resize((16, 16))
    raw = getattr(crop, "get_flattened_data", crop.getdata)()
    pixels = list(raw)
    if not pixels:
        return None
    bins = [0] * 64
    for red, green, blue in pixels:
        bins[((red // 64) << 4) + ((green // 64) << 2) + (blue // 64)] += 1
    total = float(len(pixels))
    return [value / total for value in bins]


def _hist_intersection(left: list[float] | None, right: list[float] | None) -> float:
    if not left or not right:
        return 0.0
    return float(sum(min(a, b) for a, b in zip(left, right)))


def _position_score(ref: Block, student: Block) -> float:
    rcx, rcy = (ref.x0 + ref.x1) / 2, (ref.y0 + ref.y1) / 2
    scx, scy = (student.x0 + student.x1) / 2, (student.y0 + student.y1) / 2
    dist = ((rcx - scx) ** 2 + (rcy - scy) ** 2) ** 0.5
    return max(0.0, 1.0 - dist / (2 ** 0.5))


def block_score(reference: list[Block], student: list[Block],
                ref_image: Image.Image, student_image: Image.Image, *,
                text_gate: float = 0.5) -> float:
    """Mean over reference blocks. An unmatched reference block scores 0."""
    if not reference:
        return 0.0
    ref_hist = [_crop_hist(ref_image, block) for block in reference]
    stu_hist = [_crop_hist(student_image, block) for block in student]
    used: set[int] = set()
    total = 0.0
    for ref_i, ref in enumerate(reference):
        best_j, best_text = -1, text_gate
        for stu_i, stu in enumerate(student):
            if stu_i in used:
                continue
            text = levenshtein_similarity(ref.text, stu.text, limit=200)
            if text >= best_text:
                best_j, best_text = stu_i, text
        if best_j < 0:
            continue
        used.add(best_j)
        stu = student[best_j]
        colour = _hist_intersection(ref_hist[ref_i], stu_hist[best_j])
        total += 0.5 * best_text + 0.3 * _position_score(ref, stu) + 0.2 * colour
    return total / len(reference)


def page_score(ocr_text: float, dino: float) -> dict[str, float]:
    """IWR-Bench low-level score: ``0.5 * OCR + 0.5 * DINO``."""
    lvs = 0.5 * ocr_text + 0.5 * max(0.0, dino)
    return {
        "score": round(lvs, 4),
        "lvs": round(lvs, 4),
        "ocr": round(ocr_text, 4),
        "dino": round(max(0.0, dino), 4),
    }


def _worker_python() -> str:
    python = os.environ.get("WVRL_METRIC_PY", "").strip()
    if not python:
        raise RuntimeError("set WVRL_METRIC_PY to the interpreter that has easyocr and torch")
    return python


def _worker_env() -> dict[str, str]:
    env = dict(os.environ)
    # The worker picks one GPU itself. An empty mask here would force CPU.
    env.pop("CUDA_VISIBLE_DEVICES", None)
    root = str(Path(__file__).resolve().parents[1])
    env["PYTHONPATH"] = root + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    return env


def _run_worker(payload: str, timeout: int, *, cpu: bool) -> dict:
    env = _worker_env()
    if cpu:
        # A live server holds this GPU's lock; a GPU worker would wait on it.
        env["WVRL_METRIC_DEVICE"] = "cpu"
    proc = subprocess.run(
        [_worker_python(), "-m", "webvibe_rl.metric_worker"],
        input=payload,
        text=True,
        capture_output=True,
        timeout=timeout,
        env=env,
        check=False,
    )
    if proc.returncode != 0:
        detail = (proc.stderr or proc.stdout or "metric worker failed").strip().splitlines()
        raise RuntimeError(detail[-1][:400] if detail else "metric worker failed")
    line = next((item for item in reversed(proc.stdout.splitlines()) if item.startswith("{")), "")
    return json.loads(line)


def _ask_server(path: str, payload: str, timeout: int) -> dict:
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as conn:
        conn.settimeout(timeout)
        conn.connect(path)
        conn.sendall((payload + "\n").encode())
        chunks = []
        while True:
            chunk = conn.recv(65536)
            if not chunk:
                break
            chunks.append(chunk)
    if not chunks:
        raise ConnectionResetError(f"metric server at {path} closed without a reply")
    data = json.loads(b"".join(chunks))
    if "error" in data:
        raise RuntimeError(f"metric server: {data['error']}")
    return data


def score_pairs(pairs: list[tuple[str, str]]) -> list[dict[str, Any]]:
    """Score ``(reference, student)`` screenshot paths.

    Uses a persistent server from WVRL_METRIC_SOCKETS when one is set, and a
    one-off worker process otherwise.
    """
    if not pairs:
        return []
    payload = json.dumps({"pairs": [{"ref": ref, "stu": stu} for ref, stu in pairs]})
    timeout = int(os.environ.get("WVRL_METRIC_TIMEOUT", "300"))
    sockets = [path for path in os.environ.get("WVRL_METRIC_SOCKETS", "").split(os.pathsep) if path]
    if sockets:
        try:
            data = _ask_server(sockets[os.getpid() % len(sockets)], payload, timeout)
        except (ConnectionError, FileNotFoundError, socket.timeout):
            data = _run_worker(payload, timeout, cpu=True)
    else:
        data = _run_worker(payload, timeout, cpu=False)
    pages = data["pages"]
    if len(pages) != len(pairs):
        raise RuntimeError(f"metric worker returned {len(pages)} pages for {len(pairs)} pairs")
    return pages


_SERVERS: dict[str, subprocess.Popen] = {}


def _gpu_count() -> int:
    try:
        output = subprocess.check_output(["nvidia-smi", "-L"], text=True,
                                         stderr=subprocess.DEVNULL, timeout=15)
    except (OSError, subprocess.SubprocessError):
        return 0
    return sum(1 for line in output.splitlines() if line.startswith("GPU "))


def _registry_path() -> Path:
    return Path(os.environ.get("WVRL_METRIC_SOCK_DIR", "/tmp")) / "wvrl_metric_registry.json"


def _live_registry() -> list[str]:
    """Sockets of a server pool whose owner is still running."""
    try:
        data = json.loads(_registry_path().read_text())
        pid = int(data["pid"])
        sockets = [str(path) for path in data["sockets"]]
        os.kill(pid, 0)
    except (OSError, ValueError, KeyError, TypeError):
        return []
    if not sockets or any(not Path(path).exists() for path in sockets):
        return []
    return sockets


def ensure_servers(count: int | None = None) -> list[str]:
    """Return the machine's OCR + DINOv2 servers, starting them if needed.

    The reward actor and the repair hook both call this. They share one pool:
    a second set used to block on the GPU locks held by the first. One server
    per GPU by default (WVRL_METRIC_SERVERS overrides, 0 disables). Servers exit
    when this process dies or after WVRL_METRIC_IDLE_S seconds without a request.
    """
    import fcntl

    if count is None:
        raw = os.environ.get("WVRL_METRIC_SERVERS", "")
        count = int(raw) if raw else _gpu_count()
    if count <= 0:
        return []
    lock_path = _registry_path().with_suffix(".lock")
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with open(lock_path, "a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        found = _live_registry()
        if found:
            return found
        root = Path(os.environ.get("WVRL_METRIC_SOCK_DIR", "/tmp")) / f"wvrl_metric_srv_{os.getpid()}"
        root.mkdir(parents=True, exist_ok=True)
        paths = [str(root / f"{index}.sock") for index in range(count)]
        starting = []
        for index, path in enumerate(paths):
            proc = _SERVERS.get(path)
            if proc is not None and proc.poll() is None:
                continue
            Path(path).unlink(missing_ok=True)
            env = _worker_env()
            env["WVRL_METRIC_GPU"] = str(index)
            with open(root / f"{index}.log", "ab") as log:
                _SERVERS[path] = subprocess.Popen(
                    [_worker_python(), "-m", "webvibe_rl.metric_worker", "--serve", path, str(os.getpid())],
                    stdin=subprocess.DEVNULL, stdout=log, stderr=log, env=env,
                )
            starting.append(path)
        deadline = time.time() + 120
        while time.time() < deadline:
            starting = [path for path in starting if not Path(path).exists() and _SERVERS[path].poll() is None]
            if not starting:
                break
            time.sleep(0.2)
        live = [path for path in paths if Path(path).exists() and _SERVERS[path].poll() is None]
        if live:
            _registry_path().write_text(json.dumps({"pid": os.getpid(), "sockets": live}))
        return live
