"""Prompt image handling shared by rollout and training data (SFT resize rule)."""
from __future__ import annotations

import math
import re
from pathlib import Path

MAX_PIXELS = 921600
MIN_PIXELS = 65536
FACTOR = 32


def localize(path: str, root: Path) -> Path:
    match = re.search(r"/WebVibe/.*$", path)
    return root / match.group(0).lstrip("/") if match else Path(path)


def smart_resize(h: int, w: int) -> tuple[int, int]:
    """Qwen-VL smart_resize with the SFT limits; returns (height, width)."""
    hb, wb = max(FACTOR, round(h / FACTOR) * FACTOR), max(FACTOR, round(w / FACTOR) * FACTOR)
    if hb * wb > MAX_PIXELS:
        beta = math.sqrt(h * w / MAX_PIXELS)
        hb = max(FACTOR, math.floor(h / beta / FACTOR) * FACTOR)
        wb = max(FACTOR, math.floor(w / beta / FACTOR) * FACTOR)
    elif hb * wb < MIN_PIXELS:
        beta = math.sqrt(MIN_PIXELS / (h * w))
        hb, wb = math.ceil(h * beta / FACTOR) * FACTOR, math.ceil(w * beta / FACTOR) * FACTOR
    return hb, wb
