"""OCR + DINOv2 worker. One JSON object on stdin, one JSON line on stdout.

``--serve SOCKET PARENT_PID`` keeps the models loaded and answers the same
request over a Unix socket instead; see ``metric_visual.ensure_servers``.

Reference screenshots are cached by path and file identity, so the eight
responses in a group reuse one teacher OCR string and one DINOv2 vector.
Inference uses a free GPU when one has room; otherwise it stays on CPU.
EasyOCR uses WVRL_EASYOCR_DIR when set. DINOv2 loads WVRL_DINO_PATH, or facebook/dinov2-base.
"""
from __future__ import annotations

import fcntl
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

os.environ["TOKENIZERS_PARALLELISM"] = "false"
# OpenCV must not take every core: many score processes run at once.
_THREADS = 4
os.environ["OMP_NUM_THREADS"] = str(_THREADS)
os.environ["MKL_NUM_THREADS"] = str(_THREADS)
os.environ["OPENBLAS_NUM_THREADS"] = str(_THREADS)
_MIN_FREE_BYTES = 8 * 1024 ** 3

from webvibe_rl.metric_visual import Block, levenshtein_similarity, page_score

_READY = False
_USE_GPU = False
_TORCH = None
_READER = None
_DINO = None
_GPU_LOCK = None


def _cache_file(image_path: str) -> Path | None:
    path = Path(image_path)
    try:
        stat = path.stat()
    except OSError:
        return None
    digest = hashlib.sha256(
        f"{path.resolve()}|{stat.st_mtime_ns}|{stat.st_size}".encode()
    ).hexdigest()
    root = Path(os.environ.get("WVRL_METRIC_CACHE", "/tmp/wvrl_metric_cache"))
    return root / digest[:2] / f"{digest}.json"


def cache_get(image_path: str) -> tuple[str, list[float]] | None:
    target = _cache_file(image_path)
    if target is None or not target.is_file():
        return None
    try:
        data = json.loads(target.read_text())
        return str(data["text"]), [float(value) for value in data["vec"]]
    except (OSError, ValueError, KeyError, TypeError):
        return None


def cache_put(image_path: str, text: str, vec: list[float]) -> None:
    target = _cache_file(image_path)
    if target is None:
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_suffix(".tmp")
    temporary.write_text(json.dumps({"text": text, "vec": vec}))
    os.replace(temporary, target)


def _physical_gpu_ids() -> list[str]:
    try:
        output = subprocess.check_output(
            ["nvidia-smi", "-L"], text=True, stderr=subprocess.DEVNULL, timeout=15,
        )
    except (OSError, subprocess.SubprocessError):
        return []
    ids = []
    for line in output.splitlines():
        if line.startswith("GPU "):
            ids.append(line.split(":", 1)[0].replace("GPU", "").strip())
    return ids


def _claim_gpu() -> bool:
    """Take one GPU for this process. A reward batch otherwise piles onto GPU 0."""
    global _GPU_LOCK
    if os.environ.get("WVRL_METRIC_DEVICE", "cuda") == "cpu":
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
        return False
    # A persistent server is already assigned a card. Do not take the flock:
    # the reward actor and the repair hook each start servers, and the second
    # set would block forever on locks held for the life of the first.
    pinned = os.environ.get("WVRL_METRIC_GPU", "")
    if pinned != "":
        os.environ["CUDA_VISIBLE_DEVICES"] = pinned
        return True
    # The reward actor is a CPU Ray task, so it often inherits an empty mask.
    os.environ.pop("CUDA_VISIBLE_DEVICES", None)
    ids = _physical_gpu_ids()
    if not ids:
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
        return False
    root = Path("/tmp/wvrl_metric_gpu")
    root.mkdir(parents=True, exist_ok=True)
    blocked: list[tuple[str, object]] = []
    for gid in ids:
        handle = open(root / f"{gid}.lock", "a")
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            blocked.append((gid, handle))
            continue
        os.environ["CUDA_VISIBLE_DEVICES"] = gid
        _GPU_LOCK = handle
        for _other, leftover in blocked:
            leftover.close()
        return True
    gid, handle = blocked[os.getpid() % len(blocked)]
    for other_gid, other in blocked:
        if other_gid != gid:
            other.close()
    fcntl.flock(handle, fcntl.LOCK_EX)
    os.environ["CUDA_VISIBLE_DEVICES"] = gid
    _GPU_LOCK = handle
    return True


def _release_gpu() -> None:
    global _GPU_LOCK
    if _GPU_LOCK is not None:
        fcntl.flock(_GPU_LOCK, fcntl.LOCK_UN)
        _GPU_LOCK.close()
        _GPU_LOCK = None


def _limit_threads() -> None:
    _TORCH.set_num_threads(_THREADS)
    try:
        import cv2
        cv2.setNumThreads(_THREADS)
    except Exception:
        pass


def _ensure_runtime() -> None:
    global _READY, _USE_GPU, _TORCH
    if _READY:
        return
    _USE_GPU = _claim_gpu()
    import torch
    _TORCH = torch
    _limit_threads()
    if _USE_GPU:
        free, _total = torch.cuda.mem_get_info()
        if free < _MIN_FREE_BYTES:
            _release_gpu()
            _USE_GPU = False
    _READY = True


def _force_cpu() -> None:
    global _USE_GPU, _READER, _DINO
    _USE_GPU = False
    _READER = None
    _DINO = None
    if _TORCH is not None and _TORCH.cuda.is_available():
        _TORCH.cuda.empty_cache()
    _release_gpu()


def _reader():
    global _READER
    if _READER is None:
        import easyocr

        _limit_threads()
        storage = os.environ.get("WVRL_EASYOCR_DIR", "").strip()
        kwargs = {
            "gpu": _USE_GPU,
            "recog_network": "english_g2",
            "verbose": False,
        }
        if storage:
            kwargs["model_storage_directory"] = storage
            kwargs["download_enabled"] = False
        _READER = easyocr.Reader(["en"], **kwargs)
    return _READER


def _dino():
    global _DINO
    if _DINO is None:
        from transformers import AutoImageProcessor, AutoModel

        path = os.environ.get("WVRL_DINO_PATH", "facebook/dinov2-base")
        local_only = os.environ.get("WVRL_DINO_LOCAL_ONLY", "") not in ("", "0", "false", "off")
        processor = AutoImageProcessor.from_pretrained(path, local_files_only=local_only)
        model = AutoModel.from_pretrained(path, local_files_only=local_only)
        model.eval()
        if _USE_GPU:
            model.to("cuda")
        _DINO = (processor, model)
    return _DINO


def read_blocks(path: str) -> tuple[list[Block], str, object]:
    from PIL import Image

    _ensure_runtime()
    image = Image.open(path).convert("RGB")
    width, height = image.size
    _limit_threads()
    found = _reader().readtext(path)
    blocks: list[Block] = []
    for polygon, text, confidence in found:
        cleaned = " ".join(str(text).split())
        if confidence < 0.3 or not cleaned:
            continue
        xs = [point[0] for point in polygon]
        ys = [point[1] for point in polygon]
        blocks.append(Block(
            cleaned,
            max(0.0, min(xs) / width),
            max(0.0, min(ys) / height),
            min(1.0, max(xs) / width),
            min(1.0, max(ys) / height),
        ))
    blocks.sort(key=lambda block: (round(block.y0, 2), block.x0))
    return blocks, " ".join(block.text for block in blocks), image


def dino_cosine(images: list) -> list[list[float]]:
    _ensure_runtime()
    processor, model = _dino()
    torch = _TORCH
    inputs = processor(images=images, return_tensors="pt")
    device = torch.device("cuda" if _USE_GPU else "cpu")
    inputs = {key: value.to(device) if torch.is_tensor(value) else value for key, value in inputs.items()}
    with torch.no_grad():
        tokens = model(**inputs).last_hidden_state[:, 0]
    tokens = torch.nn.functional.normalize(tokens, dim=-1)
    return tokens.float().cpu().tolist()


def load_reference(path: str) -> tuple[str, list[float]]:
    """Teacher OCR text and DINOv2 vector, shared across the group."""
    hit = cache_get(path)
    if hit is not None:
        return hit
    target = _cache_file(path)
    if target is None:
        _blocks, text, image = read_blocks(path)
        return text, dino_cosine([image])[0]
    target.parent.mkdir(parents=True, exist_ok=True)
    with open(target.with_suffix(".lock"), "a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        hit = cache_get(path)
        if hit is not None:
            return hit
        _blocks, text, image = read_blocks(path)
        vector = dino_cosine([image])[0]
        cache_put(path, text, vector)
        return text, vector


def score(pairs: list[dict]) -> list[dict]:
    if not pairs:
        return []
    _ensure_runtime()
    references = [load_reference(pair["ref"]) for pair in pairs]
    student_texts = []
    student_images = []
    for pair in pairs:
        _blocks, text, image = read_blocks(pair["stu"])
        student_texts.append(text)
        student_images.append(image)
    student_vectors = dino_cosine(student_images)
    pages = []
    for (ref_text, ref_vector), stu_text, stu_vector in zip(references, student_texts, student_vectors):
        dino = sum(left * right for left, right in zip(ref_vector, stu_vector))
        pages.append(page_score(levenshtein_similarity(ref_text, stu_text), dino))
    return pages


def handle(payload: dict) -> dict:
    pairs = payload.get("pairs") or []
    try:
        return {"pages": score(pairs)}
    except RuntimeError as exc:
        if "out of memory" not in str(exc).lower():
            raise
        _force_cpu()
        return {"pages": score(pairs)}


def _rearm() -> None:
    """After a CPU fallback, let the next request claim a GPU again."""
    global _READY, _READER, _DINO
    if not _USE_GPU:
        _READY = False
        _READER = None
        _DINO = None


def serve(socket_path: str, parent_pid: int) -> None:
    """Answer one JSON line per connection until the parent exits or the server idles out.

    The socket is bound before the models load so that clients queue instead of
    falling back to a subprocess that would block on this server's GPU lock.
    """
    import socket
    import time

    idle_s = float(os.environ.get("WVRL_METRIC_IDLE_S", "1800"))
    path = Path(socket_path)
    path.unlink(missing_ok=True)
    server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    server.bind(str(path))
    server.listen(256)
    server.settimeout(5.0)
    try:
        _ensure_runtime()
        _reader()
        _dino()
        last = time.time()
        while os.getppid() == parent_pid and time.time() - last < idle_s:
            try:
                conn, _addr = server.accept()
            except socket.timeout:
                continue
            with conn:
                conn.settimeout(None)
                try:
                    with conn.makefile("rb") as stream:
                        request = json.loads(stream.readline() or b"{}")
                    reply = handle(request)
                except Exception as exc:  # noqa: BLE001 - report to the client, keep serving
                    reply = {"error": f"{type(exc).__name__}: {str(exc)[:300]}"}
                _rearm()
                if _USE_GPU:
                    _TORCH.cuda.empty_cache()
                try:
                    conn.sendall((json.dumps(reply) + "\n").encode())
                except OSError:
                    pass
            last = time.time()
    finally:
        server.close()
        path.unlink(missing_ok=True)
        _release_gpu()


def main() -> None:
    if len(sys.argv) == 4 and sys.argv[1] == "--serve":
        serve(sys.argv[2], int(sys.argv[3]))
        return
    payload = json.loads(sys.stdin.read() or "{}")
    print(json.dumps(handle(payload)), flush=True)


if __name__ == "__main__":
    main()
