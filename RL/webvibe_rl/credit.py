"""Token credit on negative rows.

``w = 1 + (alpha - 1) * resp``. With a verified repair (e3, e4) it is divided
by its masked mean so a negative row keeps the same total weight as plain
GRPO, and ``resp`` is 1 on changed lines (diff) or the hunk's replay gain
scaled by the best gain (hunk). e1-2 takes ``resp`` from ``blame`` and keeps
the raw weights.
"""
from __future__ import annotations

from difflib import SequenceMatcher


def hunks(source: str, repaired: str) -> list[tuple[set[int], str]]:
    """Each non-equal opcode applied on its own, with the source lines it owns.

    An insertion owns the source line just above it, so the credit has a token
    to land on. Line numbers are 0-based in ``source``.
    """
    old, new = source.splitlines(), repaired.splitlines()
    out: list[tuple[set[int], str]] = []
    for tag, i1, i2, j1, j2 in SequenceMatcher(a=old, b=new).get_opcodes():
        if tag == "equal":
            continue
        owned = set(range(i1, i2))
        if not owned:
            owned = {i1 - 1} if i1 > 0 else {0}
        out.append((owned, "\n".join(old[:i1] + new[j1:j2] + old[i2:])))
    return out


def diff_responsibility(source: str, repaired: str) -> dict[int, float]:
    """Changed source lines, each with responsibility 1."""
    owned: dict[int, float] = {}
    for lines, _ in hunks(source, repaired):
        for line in lines:
            owned[line] = 1.0
    return owned


def hunk_responsibility(gains: list[tuple[set[int], float]]) -> dict[int, float]:
    """Responsibility proportional to positive replay gain, best hunk = 1.

    A line touched by several hunks keeps the largest gain. No positive gain
    means no credit (the caller can fall back to the diff).
    """
    positive = [(lines, gain) for lines, gain in gains if gain > 0]
    if not positive:
        return {}
    best = max(gain for _, gain in positive)
    owned: dict[int, float] = {}
    for lines, gain in positive:
        share = gain / best
        for line in lines:
            owned[line] = max(owned.get(line, 0.0), share)
    return owned


def encode_responsibility(owned: dict[int, float]) -> str:
    return ",".join(f"{line}:{owned[line]:.4f}" for line in sorted(owned))


def decode_responsibility(spec: str) -> dict[int, float]:
    owned: dict[int, float] = {}
    if not spec:
        return owned
    for part in spec.split(","):
        line, gain = part.split(":")
        owned[int(line)] = float(gain)
    return owned


def line_starts(text: str) -> list[int]:
    starts = [0]
    for index, char in enumerate(text):
        if char == "\n":
            starts.append(index + 1)
    return starts


def line_at(starts: list[int], offset: int) -> int:
    lo, hi = 0, len(starts) - 1
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if starts[mid] <= offset:
            lo = mid
        else:
            hi = mid - 1
    return lo


def responsibility_per_token(token_lines: list[int], owned: dict[int, float]) -> list[float]:
    return [owned.get(line, 0.0) for line in token_lines]


def raw_weights(resp: list[float], alpha: float) -> list[float]:
    """``1 + (alpha - 1) * resp`` without rescaling (e1-2): blamed tokens get more push."""
    if alpha < 1:
        raise ValueError("alpha must be >= 1 so changed tokens are not down-weighted")
    return [1.0 + (alpha - 1.0) * value for value in resp]


def normalize_weights(resp: list[float], alpha: float) -> list[float]:
    """``1 + (alpha - 1) * resp``, rescaled to mean 1. Empty input stays empty."""
    if not resp:
        return []
    if alpha < 1:
        raise ValueError("alpha must be >= 1 so changed tokens are not down-weighted")
    raw = [1.0 + (alpha - 1.0) * value for value in resp]
    mean = sum(raw) / len(raw)
    if mean <= 0:
        return [1.0] * len(resp)
    return [value / mean for value in raw]
