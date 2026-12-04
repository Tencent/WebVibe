"""Frozen repair writer over the OpenAI chat completions API.

The training hook used to ask the policy rollout engine for SEARCH/REPLACE
text. This client sends the same turn shape as ``scripts/repair.py`` to the
frozen visual model instead:

    user: prompt with image_url parts
    assistant: the page that failed
    user: INSTRUCTION_V2

Endpoints (round-robin):
    WVRL_REPAIR_BASE_URLS   comma-separated .../v1 roots
                            default: the two Qwen3.8-Flash-Next replicas
                            "actor" keeps repair on the training policy
    WVRL_REPAIR_MODEL       default Qwen3.8-Flash-Next
    WVRL_REPAIR_TIMEOUT     seconds per request (default 600)
"""
from __future__ import annotations

import base64
import io
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from .images import smart_resize
from .prompts import INSTRUCTION_V2

DEFAULT_BASE_URLS = (
    "http://127.0.0.1:8300/v1",
    "http://127.0.0.1:8301/v1",
)
DEFAULT_MODEL = "Qwen3.8-Flash-Next"


def repair_base_urls() -> list[str] | None:
    """None means the caller should keep using the training policy."""
    raw = os.environ.get("WVRL_REPAIR_BASE_URLS")
    if raw is None or raw.strip() == "":
        return [url.rstrip("/") for url in DEFAULT_BASE_URLS]
    if raw.strip().lower() in ("actor", "policy", "off", "0"):
        return None
    urls = [part.strip().rstrip("/") for part in raw.split(",") if part.strip()]
    if not urls:
        raise ValueError("WVRL_REPAIR_BASE_URLS is empty")
    return urls


def repair_model() -> str:
    return os.environ.get("WVRL_REPAIR_MODEL") or DEFAULT_MODEL


def _png_data_url(image: Any) -> str:
    from PIL import Image

    if isinstance(image, (str, Path)):
        im = Image.open(image)
    elif isinstance(image, Image.Image):
        im = image
    else:
        im = Image.fromarray(image)
    im = im.convert("RGB")
    height, width = smart_resize(im.height, im.width)
    if (height, width) != (im.height, im.width):
        im = im.resize((width, height), Image.BICUBIC)
    buf = io.BytesIO()
    im.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def openai_messages(prompt: str, images: list[Any], answer: str, feedback: str) -> list[dict]:
    """Match scripts/repair.py: image_url parts, then the failed page, then the edit instruction."""
    pieces = prompt.split("<image>")
    content: list[dict] = []
    if len(pieces) - 1 == len(images):
        for index, piece in enumerate(pieces):
            if piece:
                content.append({"type": "text", "text": piece})
            if index < len(images):
                content.append({"type": "image_url", "image_url": {"url": _png_data_url(images[index])}})
    else:
        content = [{"type": "image_url", "image_url": {"url": _png_data_url(image)}} for image in images]
        content.append({"type": "text", "text": prompt.replace("<image>", "")})
    report = feedback.strip() or "The page scored below the other attempts for this request."
    return [
        {"role": "user", "content": content},
        {"role": "assistant", "content": answer},
        {"role": "user", "content": INSTRUCTION_V2.format(feedback=report)},
    ]


def _complete_one(url: str, messages: list[dict], temperature: float, top_p: float, max_tokens: int) -> str:
    import httpx

    timeout = float(os.environ.get("WVRL_REPAIR_TIMEOUT", "600"))
    body = {
        "model": repair_model(),
        "messages": messages,
        "temperature": temperature,
        "top_p": top_p,
        "max_tokens": max_tokens,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    with httpx.Client(timeout=timeout) as client:
        response = client.post(f"{url}/chat/completions", json=body)
        response.raise_for_status()
        data = response.json()
    message = (data.get("choices") or [{}])[0].get("message") or {}
    text = message.get("content") or ""
    if not text and message.get("reasoning"):
        raise RuntimeError("repair reply has reasoning but empty content; thinking is still on")
    return text


def generate(jobs: list[tuple[Any, list[dict]]], temperature: float, top_p: float, max_tokens: int) -> list[str]:
    """One edit string per job. A failed request becomes an empty string."""
    urls = repair_base_urls()
    if not urls:
        raise RuntimeError("generate() called without repair endpoints")
    if not jobs:
        return []
    workers = min(16, max(len(urls), len(jobs)))

    def run(index: int, messages: list[dict]) -> tuple[int, str]:
        url = urls[index % len(urls)]
        try:
            return index, _complete_one(url, messages, temperature, top_p, max_tokens)
        except Exception as error:  # noqa: BLE001 - one bad repair must not kill the step
            print(f"[webvibe] repair request failed on {url}: {type(error).__name__}: {str(error)[:300]}", flush=True)
            return index, ""

    texts = [""] * len(jobs)
    with ThreadPoolExecutor(workers) as pool:
        futures = [pool.submit(run, index, messages) for index, (_key, messages) in enumerate(jobs)]
        for future in futures:
            index, text = future.result()
            texts[index] = text
    return texts
