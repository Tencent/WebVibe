#!/usr/bin/env python3
"""Grow the frozen v3 RL 1K split into 2K (+300 reserve) from the current v3_p3 pool.

The 1000 RL rows of v3_20261021 stay first and unchanged. The 1000 new rows are
picked so that old + new follows the margins of today's accepted pool, skipping
anything already in the 5K SFT set or WebVibeArena. The reserve is matched on its
own and is used only when a main row fails the contract floor in build_v3_rl.py.
Prompts over the GRPO prompt cap are dropped up front so they never take a slot.
"""
from __future__ import annotations

import json
import random
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_v3_splits import (  # noqa: E402
    IN_PAGE,
    MARGINS,
    SITES,
    kind_share,
    largest_remainder,
    load_features,
    max_gap,
    read_ok,
    select,
    share,
    write_ids,
    write_manifest,
)

ROOT = Path("/mnt/sn-or-0004/youtu-vl/tencenjiang")
FROZEN = ROOT / "WebVibe/SFT/data/v3_20261021"
OUT = ROOT / "WebVibe/SFT/data/v3_20261022_rl2k"

SEED = 20261022
RL_N, NEW_N, RESERVE_N = 2000, 1000, 300
PROMPT_LIMIT = 20480


def _ids(name: str) -> set[str]:
    return set((FROZEN / name).read_text(encoding="utf-8").split())


def with_prompt_tokens(row: dict) -> dict | None:
    item = load_features(row)
    if item is None:
        return None
    record = json.loads((SITES / row["site_id"] / "sft" / "record.json").read_text(encoding="utf-8"))
    tokens = (record.get("metadata") or {}).get("tokens") or {}
    item["prompt_tokens"] = int(sum(tokens.get(key) or 0 for key in ("images", "user_text", "template")))
    return item


def complete(pool: list[dict], kept: list[dict], candidates: list[dict], n: int, seed: int) -> list[dict]:
    """Greedy pick of n candidates so that kept + picked follows the margins of `pool`."""
    order = list(candidates)
    random.Random(seed).shuffle(order)
    total = len(kept) + n
    targets = {key: largest_remainder(Counter(item[key] for item in pool), len(pool), total) for key in MARGINS}
    kind_counts = Counter(kind for item in pool for kind in item["in_page"])
    kind_target = {kind: round(kind_counts[kind] * total / len(pool)) for kind in IN_PAGE}
    need = {key: dict(values) for key, values in targets.items()}
    kind_need = dict(kind_target)
    for item in kept:
        for key in MARGINS:
            need[key][item[key]] = need[key].get(item[key], 0) - 1
        for kind in item["in_page"]:
            kind_need[kind] -= 1
    seen_domains = {item["domain"] for item in kept}
    selected: list[dict] = []
    left = order
    for _ in range(n):
        best_index, best_score = 0, float("-inf")
        for index, item in enumerate(left):
            score = sum(need[key].get(item[key], 0) / (targets[key].get(item[key]) or 1) for key in MARGINS)
            score += sum(kind_need[k] / max(kind_target[k], 1) for k in item["in_page"])
            score -= sum(1.0 / max(kind_target[k], 1) for k in item["in_page"] if kind_need[k] <= 0)
            if item["domain"] not in seen_domains:
                score += 0.15
            if score > best_score:
                best_index, best_score = index, score
        best = left.pop(best_index)
        selected.append(best)
        seen_domains.add(best["domain"])
        for key in MARGINS:
            need[key][best[key]] = need[key].get(best[key], 0) - 1
        for kind in best["in_page"]:
            kind_need[kind] -= 1
    return selected


def main() -> None:
    rows = read_ok()
    with ThreadPoolExecutor(32) as pool_exec:
        features = [item for item in pool_exec.map(with_prompt_tokens, rows, chunksize=32) if item]
    pool = sorted(features, key=lambda item: (item["counter"], item["site_id"]))
    by_id = {item["site_id"]: item for item in pool}

    old_ids = [json.loads(line)["site_id"] for line in (FROZEN / "rl_manifest.jsonl").open(encoding="utf-8")]
    old_ids = old_ids[:len(_ids("rl_1k_ids.txt"))]
    assert set(old_ids) == _ids("rl_1k_ids.txt")
    missing = [sid for sid in old_ids if sid not in by_id]
    if missing:
        raise SystemExit(f"{len(missing)} frozen RL sites dropped out of the pool, e.g. {missing[:3]}")
    kept = [by_id[sid] for sid in old_ids]

    blocked = _ids("sft_5k_ids.txt") | _ids("wva_ids.txt") | set(old_ids)
    candidates = [item for item in pool
                  if item["site_id"] not in blocked and item["prompt_tokens"] <= PROMPT_LIMIT]
    print(f"ok={len(rows)} eligible={len(pool)} candidates={len(candidates)} kept={len(kept)}", flush=True)

    new = complete(pool, kept, candidates, NEW_N, SEED)
    taken = {item["site_id"] for item in new}
    reserve = select(pool, [item for item in candidates if item["site_id"] not in taken], RESERVE_N, SEED + 1)
    rl = kept + new
    ids = [set(item["site_id"] for item in part) for part in (kept, new, reserve)]
    assert not (ids[0] & ids[1] or ids[0] & ids[2] or ids[1] & ids[2] or (ids[1] | ids[2]) & blocked)

    OUT.mkdir(parents=True, exist_ok=True)
    write_ids(OUT / "rl_2k_ids.txt", rl)
    write_ids(OUT / "rl_new_1k_ids.txt", new)
    write_ids(OUT / "rl_reserve_ids.txt", reserve)
    write_manifest(OUT / "rl_manifest.jsonl", rl + reserve, "RL")
    # Later v3 SFT splits must skip every RL site, reserve included.
    (OUT / "sft_exclude_ids.txt").write_text(
        "".join(sid + "\n" for sid in sorted(ids[0] | ids[1] | ids[2] | _ids("wva_ids.txt"))), encoding="utf-8"
    )

    def prompt_stats(part: list[dict]) -> dict:
        values = sorted(item["prompt_tokens"] for item in part)
        return {"p50": values[len(values) // 2], "p95": values[int(len(values) * 0.95)], "max": values[-1],
                "over_10240": sum(v > 10240 for v in values)}

    sets = {"rl_2k": rl, "old_1k": kept, "new_1k": new, "reserve": reserve}
    balance = {
        "seed": SEED, "prompt_limit": PROMPT_LIMIT, "ok": len(rows), "eligible": len(pool),
        "candidates": len(candidates),
        "sizes": {name: len(part) for name, part in sets.items()},
        "max_margin_gap_vs_pool": {name: max_gap(pool, part) for name, part in sets.items()},
        "margins": {key: {"pool": share(pool, key), **{n: share(p, key) for n, p in sets.items()}}
                    for key in MARGINS},
        "in_page_site_share": {"pool": kind_share(pool), **{n: kind_share(p) for n, p in sets.items()}},
        "prompt_tokens": {n: prompt_stats(p) for n, p in sets.items()},
        "mean_tokens": {n: round(sum(i["tokens"] for i in p) / len(p)) for n, p in sets.items()},
        "domains": {n: len({i["domain"] for i in p}) for n, p in sets.items()},
    }
    (OUT / "balance.json").write_text(json.dumps(balance, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: balance[k] for k in ("eligible", "candidates", "sizes", "max_margin_gap_vs_pool",
                                              "prompt_tokens", "domains")}, ensure_ascii=False, indent=1),
          flush=True)


if __name__ == "__main__":
    main()
