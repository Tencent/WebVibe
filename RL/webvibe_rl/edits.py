"""Search/replace edit blocks: parsing and application."""
from __future__ import annotations

import re
from difflib import SequenceMatcher

BLOCK = re.compile(r"<{5,9} ?SEARCH\s*\n(.*?)\n?={5,9}\s*\n(.*?)\n?>{5,9} ?REPLACE", re.S)


def parse(text: str) -> list[tuple[str, str]]:
    if "</think>" in text:
        text = text.split("</think>", 1)[1]
    return [(m.group(1), m.group(2)) for m in BLOCK.finditer(text)]


def _loose(s: str) -> str:
    return "\n".join(line.strip() for line in s.strip("\n").splitlines())


def _fuzzy_hit(flat: list[str], want: list[str], threshold: float) -> int | None:
    """Start of the line window most similar to `want`, if similar enough."""
    n = len(want)
    if n == 0 or n > len(flat):
        return None
    target = "\n".join(want)
    anchors = {w for w in want if len(w) > 12}
    head = SequenceMatcher(None, "", want[0], autojunk=False)
    best, best_i = 0.0, None
    for i in range(len(flat) - n + 1):
        window = flat[i:i + n]
        head.set_seq1(window[0])
        if not anchors.intersection(window) and head.quick_ratio() < 0.6:
            continue
        r = SequenceMatcher(None, "\n".join(window), target, autojunk=False).ratio()
        if r > best:
            best, best_i = r, i
    return best_i if best >= threshold else None


def apply(source: str, edits: list[tuple[str, str]], fuzzy: float = 0.0) -> tuple[str, dict]:
    """Apply edits in order: exact match, then whitespace-insensitive lines, then (if
    `fuzzy` > 0) the most similar line window with similarity >= `fuzzy`."""
    stats = {"edits": len(edits), "applied": 0, "exact": 0, "fuzzy": 0, "missing": 0, "lines_removed": 0,
             "lines_added": 0}
    out = source
    for search, replace in edits:
        if search and search in out:
            out = out.replace(search, replace, 1)
            stats["applied"] += 1
            stats["exact"] += 1
        elif search.strip():
            lines = out.split("\n")
            want = _loose(search).split("\n")
            n = len(want)
            flat = [l.strip() for l in lines]
            hit = next((i for i in range(len(lines) - n + 1) if flat[i:i + n] == want), None)
            if hit is None and fuzzy > 0:
                hit = _fuzzy_hit(flat, want, fuzzy)
                stats["fuzzy"] += hit is not None
            if hit is None:
                stats["missing"] += 1
                continue
            indent = re.match(r"\s*", lines[hit]).group(0)
            rep = replace.strip("\n").split("\n") if replace.strip() else []
            common = min((len(l) - len(l.lstrip()) for l in rep if l.strip()), default=0)
            body = [indent + l[common:] if l.strip() else "" for l in rep]
            out = "\n".join(lines[:hit] + body + lines[hit + n:])
            stats["applied"] += 1
        else:
            stats["missing"] += 1
            continue
        stats["lines_removed"] += search.count("\n") + 1
        stats["lines_added"] += replace.count("\n") + 1 if replace else 0
    return out, stats
