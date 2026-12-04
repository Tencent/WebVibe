"""NegRL: a repetition loop as one extra row per GRPO group.

The row is either a harvested greedy loop (the policy's own text, truncated a
few dozen copies after the loop starts) or a loop synthesized from the gold
page: the gold prefix up to a unit, then fake copies of that unit. Synthetic
rows also carry the gold continuation at the same point as a short positive
window, so the pair only differs where the loop begins.

Neither row is scored. The page is unfinished on purpose and the reward of a
truncated page says nothing new. The hooks keep both rows out of the group
baseline and write their token advantages directly:

    negative  A_t = -a * m_t * [p_t > tau]
    positive  A_t = +a * m_t
    a = min(2 * w, clip(ratio * |most negative policy advantage|, cap_min, cap_max))
    w = (mean p_t over the loop tokens) ** 2

``m_t`` is 0 on the prefix and on loop tokens that are still legitimate (the
first copies of a counter series), 1 on the loop and 2 on the token where the
loop departs from gold. ``p_t`` is the old policy probability, so a loop the
policy no longer produces stops costing anything.

Nothing in this module imports verl.
"""
from __future__ import annotations

import os
import random
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Sequence

NUMBER = re.compile(r"\d+")
QUOTED = re.compile(r'"[^"\n]*"|\'[^\'\n]*\'')
FENCE = "```html\n"

JUNCTION = 2
COUNTER_LIMIT = 12


def negatives_path() -> Path:
    raw = os.environ.get("WVRL_NEGRL_PATH", "")
    if raw:
        return Path(raw)
    from .paths import rl_dir

    return rl_dir() / "work" / "negrl" / "negatives.jsonl"


def skeleton(line: str) -> str:
    """Line with quoted strings and integers masked, outer whitespace dropped."""
    return NUMBER.sub("#", QUOTED.sub('""', line.strip()))


def _lines(text: str) -> list[tuple[int, int]]:
    """``(start, end)`` of every line; ``end`` includes the newline."""
    spans, start = [], 0
    for match in re.finditer("\n", text):
        spans.append((start, match.end()))
        start = match.end()
    if start < len(text):
        spans.append((start, len(text)))
    return spans


@dataclass(frozen=True)
class Loop:
    start: int        # first line of the original period
    period: int
    copies: int       # whole periods, the original included
    verbatim: bool    # every copy equals the original character for character


def find_loop(text: str, max_period: int = 24, min_copies: int = 8) -> Loop | None:
    """Longest periodic run of line skeletons that reaches the end of ``text``.

    A trailing line without a newline is the cut point of a truncated
    generation and is ignored.
    """
    spans = _lines(text)
    if spans and not text.endswith("\n"):
        spans = spans[:-1]
    raw = [text[a:b].rstrip("\n") for a, b in spans]
    sk = [skeleton(line) for line in raw]
    n = len(sk)
    best: tuple[int, int] | None = None
    for period in range(1, max_period + 1):
        j = n - 1
        while j - period >= 0 and sk[j] == sk[j - period]:
            j -= 1
        length = n - max(j + 1 - period, 0)
        if length // period < min_copies:
            continue
        if not any(sk[n - period:n]):
            continue
        if best is None or length > best[1]:
            best = (period, length)
    if best is None:
        return None
    period, length = best
    copies = length // period
    start = n - copies * period
    verbatim = all(raw[j] == raw[j - period] for j in range(start + period, n))
    return Loop(start, period, copies, verbatim)


def harvest_spans(text: str, loop: Loop, keep: int = 30) -> tuple[int, list[tuple[int, int, int]]]:
    """Cut ``text`` after ``keep`` periods and weight each period.

    Returns the cut character and ``(start, end, weight)`` spans. A verbatim
    loop is wrong from its second period on, and its first repeated token is
    the junction. A counter loop stays legitimate until the series reaches
    ``COUNTER_LIMIT`` entries.
    """
    spans = _lines(text)
    periods = min(loop.copies, keep)
    out: list[tuple[int, int, int]] = []
    for k in range(periods):
        first = spans[loop.start + k * loop.period]
        last = spans[loop.start + (k + 1) * loop.period - 1]
        if loop.verbatim:
            weight = 1 if k >= 1 else 0
        else:
            weight = 1 if k + 1 >= COUNTER_LIMIT else 0
        out.append((first[0], last[1], weight))
    cut = out[-1][1] if out else len(text)
    return cut, out


# ---------------------------------------------------------------- synthesis

@dataclass(frozen=True)
class Unit:
    index: int      # line index in the html
    text: str       # line without the newline
    region: str     # "style" or "script"


def _balanced(line: str) -> bool:
    return all(line.count(a) == line.count(b) for a, b in ("()", "[]", "{}"))


def units(html: str) -> list[Unit]:
    """Single-line CSS rules and single-line script statements or data rows."""
    region = ""
    found: list[Unit] = []
    for index, line in enumerate(html.split("\n")):
        low = line.lower()
        if "<style" in low:
            region = "style"
            continue
        if "<script" in low and "babel" in low:
            region = "script"
            continue
        if "</style>" in low or "</script>" in low:
            region = ""
            continue
        body = line.strip()
        if not region or len(body) < 12 or "</" in body:
            continue
        if region == "style":
            if "{" in body and body.endswith("}") and _balanced(body):
                found.append(Unit(index, line, region))
        elif body.endswith((";", ",")) and _balanced(body) and not body.startswith(("//", "/*", "return")):
            found.append(Unit(index, line, region))
    return found


def series(html_lines: Sequence[str], found: Sequence[Unit]) -> list[tuple[int, int]]:
    """Runs of consecutive units with one skeleton and changing integers.

    ``(first, last)`` line indices, at least two lines each.
    """
    runs = []
    by_line = {unit.index: unit for unit in found}
    index = 0
    lines = sorted(by_line)
    while index < len(lines):
        first = lines[index]
        last = first
        while (last + 1 in by_line
               and skeleton(html_lines[last + 1]) == skeleton(html_lines[first])
               and html_lines[last + 1] != html_lines[last]):
            last += 1
        if last > first and NUMBER.search(html_lines[last]):
            runs.append((first, last))
        index = lines.index(last) + 1
    return runs


def bump(line: str, steps: dict[int, int], count: int) -> str:
    """Add ``count * step`` to the integers at the given positions."""
    pieces, cursor = [], 0
    for position, match in enumerate(NUMBER.finditer(line)):
        if position not in steps:
            continue
        pieces.append(line[cursor:match.start()])
        pieces.append(str(int(match.group()) + count * steps[position]))
        cursor = match.end()
    pieces.append(line[cursor:])
    return "".join(pieces)


def counter_steps(previous: str, last: str) -> dict[int, int]:
    """Integer positions that move between two series lines, with their step."""
    a = [int(m.group()) for m in NUMBER.finditer(previous)]
    b = [int(m.group()) for m in NUMBER.finditer(last)]
    if len(a) == len(b):
        moved = {i: y - x for i, (x, y) in enumerate(zip(a, b)) if y != x}
        if moved:
            return moved
    return {0: 1} if b else {}


@dataclass
class Synthetic:
    template: str
    cut: int                                   # character in ``content`` where gold stops
    loop: str                                  # text appended after the cut
    spans: list[tuple[int, int, int]] = field(default_factory=list)   # within ``loop``
    junction: bool = False                     # the first wrong token weighs JUNCTION


def _copies(block: list[str], start: int, target_chars: int) -> int:
    size = sum(len(line) + 1 for line in block)
    want = max(start + 15, 20)
    fit = max(start + 5, target_chars // max(size, 1))
    return max(1, min(60, want, fit))


def synthesize(html: str, template: str, rng: random.Random, *,
               target_chars: int = 12000) -> Synthetic | None:
    """One synthetic loop on ``f"```html\\n{html}\\n```\\n"``, or None.

    verbatim  one unit repeated
    period2   two adjacent units alternating
    counter   a gold series continued far past its length
    block     3 to 8 adjacent script statements repeated with every integer bumped
    """
    lines = html.split("\n")
    found = units(html)
    if not found:
        return None
    starts = [0]
    for line in lines:
        starts.append(starts[-1] + len(line) + 1)
    by_line = {unit.index: unit for unit in found}
    block: list[str]
    steps: list[dict[int, int]]
    if template == "verbatim":
        unit = rng.choice(found)
        last, block, steps, start, junction = unit.index, [unit.text], [{}], 1, True
    elif template == "period2":
        pairs = [u for u in found if u.index - 1 in by_line]
        if not pairs:
            return None
        unit = rng.choice(pairs)
        last = unit.index
        block, steps, start, junction = [lines[last - 1], lines[last]], [{}, {}], 1, True
    elif template == "counter":
        runs = series(lines, found)
        if not runs:
            return None
        first, last = rng.choice(runs)
        run = last - first + 1
        block = [lines[last]]
        steps = [counter_steps(lines[last - 1], lines[last])]
        start, junction = max(1, COUNTER_LIMIT - run), False
    elif template == "block":
        script = [u for u in found if u.region == "script"]
        size = rng.randint(3, 8)
        ends = [u for u in script if all(u.index - k in by_line and by_line[u.index - k].region == "script"
                                         for k in range(1, size))]
        if not ends:
            return None
        last = rng.choice(ends).index
        block = lines[last - size + 1:last + 1]
        steps = [{i: 1 for i in range(len(NUMBER.findall(line)))} for line in block]
        start, junction = 2, False
    else:
        raise ValueError(f"unknown template {template!r}")
    count = _copies(block, start, target_chars)
    pieces, spans, cursor = [], [], 0
    for copy in range(1, count + 1):
        text = "".join(bump(line, step, copy) + "\n" for line, step in zip(block, steps))
        pieces.append(text)
        spans.append((cursor, cursor + len(text), 1 if copy >= start else 0))
        cursor += len(text)
    cut = len(FENCE) + starts[last + 1]
    return Synthetic(template, cut, "".join(pieces), spans, junction)


TEMPLATES = ("verbatim", "period2", "counter", "block")


# ---------------------------------------------------------------- tokens

Tokenize = Callable[[str], tuple[list[int], list[tuple[int, int]]]]


def token_weights(offsets: Sequence[tuple[int, int]], spans: Sequence[tuple[int, int, int]],
                  shift: int = 0) -> list[int]:
    """Weight of the span that holds each token's first character."""
    out = []
    span_index = 0
    ordered = sorted(spans)
    for start, _end in offsets:
        position = start - shift
        while span_index < len(ordered) and ordered[span_index][1] <= position:
            span_index += 1
        weight = 0
        if span_index < len(ordered):
            a, b, w = ordered[span_index]
            if a <= position < b:
                weight = w
        out.append(weight)
    return out


@dataclass
class Row:
    response_ids: list[int]
    weight: list[int]
    junction: int
    positive_ids: list[int] | None = None
    positive_weight: list[int] | None = None


def assemble_synthetic(tokenize: Tokenize, html: str, item: Synthetic, *,
                       window: int = 48) -> Row | None:
    """Token rows for a synthetic loop and its gold window.

    The gold page is tokenized once; the negative shares its tokens up to the
    last whole token before the cut, so both rows see the same prefix. Loop
    tokens before the first token that differs from gold are gold tokens and
    get weight 0.
    """
    content = f"{FENCE}{html}\n```\n"
    gold_ids, gold_offsets = tokenize(content)
    keep = 0
    while keep < len(gold_offsets) and gold_offsets[keep][1] <= item.cut:
        keep += 1
    bridge_start = gold_offsets[keep - 1][1] if keep else 0
    bridge = content[bridge_start:item.cut]
    tail_ids, tail_offsets = tokenize(bridge + item.loop)
    ids = list(gold_ids[:keep]) + list(tail_ids)
    weight = [0] * keep + token_weights(tail_offsets, item.spans, shift=len(bridge))
    junction = next((j for j in range(min(len(ids), len(gold_ids))) if ids[j] != gold_ids[j]), None)
    if junction is None:
        return None
    for j in range(keep, junction):
        weight[j] = 0
    if item.junction and weight[junction] > 0:
        weight[junction] = JUNCTION
    if not any(weight):
        return None
    end_char = content.find("\n", gold_offsets[junction][1])
    end_char = len(content) if end_char < 0 else end_char + 1
    stop = junction + 1
    while stop < len(gold_ids) and stop - junction < window and gold_offsets[stop][0] < end_char:
        stop += 1
    positive_ids = list(gold_ids[:stop])
    positive_weight = [0] * junction + [1] * (stop - junction)
    if item.junction:
        positive_weight[junction] = JUNCTION
    return Row(ids, weight, junction, positive_ids, positive_weight)


def assemble_harvest(tokenize: Tokenize, text: str, *, keep: int = 30,
                     max_period: int = 24, min_copies: int = 8) -> tuple[Row, Loop] | None:
    """Token row for a truncated greedy generation, or None when it is not a loop."""
    loop = find_loop(text, max_period=max_period, min_copies=min_copies)
    if loop is None:
        return None
    cut, spans = harvest_spans(text, loop, keep=keep)
    ids, offsets = tokenize(text[:cut])
    weight = token_weights(offsets, spans)
    first = next((j for j, w in enumerate(weight) if w), None)
    if first is None:
        return None
    if loop.verbatim:
        weight[first] = JUNCTION
    return Row(list(ids), weight, first), loop


# ---------------------------------------------------------------- advantage

def magnitude(loop_probs: Sequence[float], policy_advantages: Sequence[float], *,
              ratio: float = 1.2, cap_min: float = 0.05, cap_max: float = 1.0) -> dict[str, float]:
    """Per-group scale ``a`` shared by the negative and the positive row."""
    p_mean = sum(loop_probs) / len(loop_probs) if loop_probs else 0.0
    w = p_mean ** 2
    worst = max([0.0] + [-float(value) for value in policy_advantages])
    cap = min(max(ratio * worst, cap_min), cap_max)
    return {"p_mean": p_mean, "w": w, "cap": cap, "a": min(2.0 * w, cap)}


def negative_advantage(weight: Sequence[float], probs: Sequence[float], a: float, tau: float) -> list[float]:
    return [-a * m if m > 0 and p > tau else 0.0 for m, p in zip(weight, probs)]


def positive_advantage(weight: Sequence[float], a: float) -> list[float]:
    return [a * m for m in weight]


def as_record(site_id: str, source: str, template: str, row: Row, **extra: Any) -> dict[str, Any]:
    record = {
        "site_id": site_id,
        "source": source,
        "template": template,
        "junction": row.junction,
        "response_ids": row.response_ids,
        "weight": row.weight,
        "positive_ids": row.positive_ids,
        "positive_weight": row.positive_weight,
    }
    record.update(extra)
    return record
