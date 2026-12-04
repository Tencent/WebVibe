"""Which rollouts to repair, and which repair becomes the group's one oracle.

The original rows stay in the group. A repair is kept only when it beats the
row it came from by ``delta`` and is at least the on-policy group mean. At most
one repair is injected per group: the one with the highest new reward.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass


@dataclass(frozen=True)
class Row:
    index: int
    uid: str
    reward: float
    scorer_error: bool = False


@dataclass(frozen=True)
class Trial:
    uid: str
    source: int
    old: float
    new: float
    mean: float
    text: str


def group_means(rows: list[Row]) -> dict[str, float]:
    grouped: dict[str, list[float]] = defaultdict(list)
    for row in rows:
        grouped[row.uid].append(row.reward)
    return {uid: sum(values) / len(values) for uid, values in grouped.items() if values}


def repair_targets(rows: list[Row], *, max_per_group: int, margin: float = 0.0) -> list[Row]:
    """The lowest rows strictly below their group mean, at most ``max_per_group`` each.

    Scorer failures are left alone: their reward was imputed, not measured.
    Groups of one have no mean worth repairing against.
    """
    if max_per_group < 1:
        return []
    grouped: dict[str, list[Row]] = defaultdict(list)
    for row in rows:
        grouped[row.uid].append(row)
    picked: list[Row] = []
    for group in grouped.values():
        if len(group) < 2:
            continue
        mean = sum(row.reward for row in group) / len(group)
        below = [row for row in group if not row.scorer_error and row.reward < mean - margin]
        below.sort(key=lambda row: (row.reward, row.index))
        picked.extend(below[:max_per_group])
    return picked


def accepted(old: float, new: float, mean: float, delta: float) -> bool:
    return new >= old + delta and new >= mean


def choose_oracles(trials: list[Trial], *, delta: float) -> dict[str, Trial]:
    """One accepted repair per group, the highest new reward."""
    best: dict[str, Trial] = {}
    for trial in trials:
        if not accepted(trial.old, trial.new, trial.mean, delta):
            continue
        current = best.get(trial.uid)
        if current is None or trial.new > current.new:
            best[trial.uid] = trial
    return best
