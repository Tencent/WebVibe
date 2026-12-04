"""Cheap, deterministic state similarity between a student and a teacher state.

Image similarity mixes grayscale structure (Pearson correlation on a small
thumbnail) and colour distribution (histogram intersection). Text similarity
is token F1 over the visible text. A learned embedding (DINO) can replace the
image term later without changing the interface.
"""
from __future__ import annotations

import re
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image

_WORD = re.compile(r"[a-z0-9]+")
_THUMB = (160, 90)


def _load(path: Path | str) -> Image.Image | None:
    try:
        return Image.open(path).convert("RGB")
    except (OSError, ValueError):
        return None


def image_similarity(a_path: Path | str, b_path: Path | str) -> float:
    a, b = _load(a_path), _load(b_path)
    if a is None or b is None:
        return 0.0
    ga = np.asarray(a.convert("L").resize(_THUMB), dtype=np.float32).ravel()
    gb = np.asarray(b.convert("L").resize(_THUMB), dtype=np.float32).ravel()
    sa, sb = ga.std(), gb.std()
    if sa < 1e-3 or sb < 1e-3:
        corr = 1.0 if (sa < 1e-3 and sb < 1e-3 and abs(ga.mean() - gb.mean()) < 8) else 0.0
    else:
        corr = float(np.corrcoef(ga, gb)[0, 1])
    ha = np.asarray(a.resize((64, 36)), dtype=np.int32) // 64
    hb = np.asarray(b.resize((64, 36)), dtype=np.int32) // 64
    ka = np.bincount((ha[..., 0] * 16 + ha[..., 1] * 4 + ha[..., 2]).ravel(), minlength=64)
    kb = np.bincount((hb[..., 0] * 16 + hb[..., 1] * 4 + hb[..., 2]).ravel(), minlength=64)
    hist = float(np.minimum(ka, kb).sum() / max(ka.sum(), 1))
    return 0.5 * max(0.0, corr) + 0.5 * hist


def text_similarity(a: str, b: str) -> float:
    ta = Counter(_WORD.findall((a or "").casefold())[:4000])
    tb = Counter(_WORD.findall((b or "").casefold())[:4000])
    if not ta or not tb:
        return 0.0
    overlap = sum((ta & tb).values())
    precision = overlap / sum(tb.values())
    recall = overlap / sum(ta.values())
    return 0.0 if overlap == 0 else 2 * precision * recall / (precision + recall)


def state_similarity(teacher_shot: Path, teacher_text: str, student_shot: str | None,
                     student_text: str) -> dict:
    img = image_similarity(teacher_shot, student_shot) if student_shot else 0.0
    txt = text_similarity(teacher_text, student_text)
    return {"image": round(img, 4), "text": round(txt, 4), "sim": round(0.5 * img + 0.5 * txt, 4)}
