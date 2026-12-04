#!/usr/bin/env python3
"""Freeze a nested 5k/10k/20k/30k v2 training split and a 300-site WebVibeArena.

Samples longer than the 38000-token training length are left out. Arena is
drawn from the frozen pool first, so it is disjoint from training, and its
margins follow that pool. 5k, 10k and 20k are prefixes of the one 30k shuffle.
"""
from __future__ import annotations

import json
import random
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path("/mnt/sn-or-0004/youtu-vl/tencenjiang")
SUMMARY = ROOT / "WebVibe/SFT_Gen/output/v2_local_100k/summary.jsonl"
SITES = ROOT / "WebVibe/SFT_Gen/output/v2_local_100k/sites"
OUT = ROOT / "WebVibe/SFT/data/v2_20261017"

SEED = 20261017
TOKEN_LIMIT = 38000
TRAIN_N = 30000
ARENA_N = 300
GROUP_N = TRAIN_N + ARENA_N
PREFIXES = (5000, 10000, 20000, 30000)
IN_PAGE = ("filter", "tabs", "accordion", "carousel", "search", "form")
NAV = ("nav", "dropdowns", "header_cta", "logo", "footer", "cards", "breadcrumbs", "journeys")
MARGINS = ("size_bin", "page_kind", "style_card_source", "font_mode", "dropdown", "header_cta")
KIND_FLOOR = 40


def read_ok(path: Path) -> dict[str, dict]:
    rows: dict[str, dict] = {}
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            if row.get("status") == "ok" and row.get("site_id"):
                rows[row["site_id"]] = row
    return rows


def _flag(replay: dict, name: str) -> str:
    item = replay.get(name) or {}
    return "yes" if item.get("total") else "no"


def load_features(row: dict) -> tuple[str, dict | None]:
    """Return (keep, row), (skip, None) for a permanent miss, or (retry, None)."""
    site_id = row["site_id"]
    site = SITES / site_id
    pack = row.get("pack") or {}
    tokens = (pack.get("tokens") or {}).get("total")
    if not isinstance(tokens, (int, float)) or tokens > TOKEN_LIMIT:
        return "skip", None
    if not pack.get("style_card_source") or not row.get("size_bin") or not row.get("font_mode"):
        return "skip", None
    if not (site / "sft" / "record.json").is_file() or not (site / "seed.json").is_file() or not (site / "plan.json").is_file():
        return "retry", None
    try:
        seed = json.loads((site / "seed.json").read_text(encoding="utf-8"))
        plan = json.loads((site / "plan.json").read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return "retry", None
    planner = seed.get("planner") or {}
    page_kind = planner.get("page_kind")
    domain = planner.get("domain")
    if not page_kind or not domain:
        return "skip", None
    kinds: list[str] = []
    for entry in plan.get("in_page") or []:
        kind = entry.get("kind")
        if kind in IN_PAGE and kind not in kinds:
            kinds.append(kind)
    replay = row.get("replay") or {}
    return "keep", {
        "site_id": site_id,
        "counter": row.get("counter"),
        "size_bin": row["size_bin"],
        "page_kind": page_kind,
        "domain": domain,
        "style_card_source": pack["style_card_source"],
        "style_card_site": row.get("style_card_site"),
        "font_mode": row["font_mode"],
        "dropdown": _flag(replay, "dropdowns"),
        "header_cta": _flag(replay, "header_cta"),
        "in_page": kinds,
        "nav": [name for name in NAV if (replay.get(name) or {}).get("total")],
        "tokens": int(tokens),
        "screenshots": pack.get("screenshots"),
        "sheets": pack.get("sheets"),
    }


def collect_until(need: int) -> tuple[list[dict], dict]:
    features: dict[str, dict] = {}
    rejected: set[str] = set()
    stats = {"ok": 0, "over_or_incomplete": 0}
    while len(features) < need:
        rows = read_ok(SUMMARY)
        stats["ok"] = len(rows)
        pending = [row for site_id, row in rows.items() if site_id not in features and site_id not in rejected]
        if pending:
            with ThreadPoolExecutor(max_workers=16) as pool:
                for row, (state, item) in zip(pending, pool.map(load_features, pending, chunksize=32)):
                    if state == "keep" and item is not None:
                        features[item["site_id"]] = item
                    elif state == "skip":
                        rejected.add(row["site_id"])
        stats["over_or_incomplete"] = len(rejected)
        print(
            f"{time.strftime('%H:%M:%S')} ok={stats['ok']} eligible={len(features)} "
            f"need={need} skipped={stats['over_or_incomplete']}",
            flush=True,
        )
        if len(features) >= need:
            break
        time.sleep(45)
    frozen = sorted(features.values(), key=lambda item: (item["counter"], item["site_id"]))
    return frozen, stats


def largest_remainder(counts: Counter, total: int, n: int) -> dict[str, int]:
    raw = {key: counts[key] * n / total for key in counts}
    floors = {key: int(raw[key]) for key in raw}
    left = n - sum(floors.values())
    ranked = sorted(raw, key=lambda key: (raw[key] - floors[key], key), reverse=True)
    for key in ranked[:left]:
        floors[key] += 1
    return floors


def margin_targets(pool: list[dict], n: int) -> dict[str, dict[str, int]]:
    return {
        key: largest_remainder(Counter(item[key] for item in pool), len(pool), n)
        for key in MARGINS
    }


def kind_targets(pool: list[dict], n: int) -> dict[str, int]:
    counts = Counter(kind for item in pool for kind in item["in_page"])
    targets = {}
    for kind in IN_PAGE:
        natural = int(round(counts[kind] * n / len(pool)))
        floor = KIND_FLOOR if counts[kind] >= KIND_FLOOR else counts[kind]
        targets[kind] = max(natural, floor)
    return targets


def _score(item: dict, need: dict[str, dict[str, int]], targets: dict[str, dict[str, int]],
           kind_need: dict[str, int], kind_target: dict[str, int], seen_domains: set[str],
           kind_weight: float) -> float:
    score = 0.0
    for key in MARGINS:
        value = item[key]
        target = targets[key].get(value) or 1
        score += need[key].get(value, 0) / target
    for kind in item["in_page"]:
        if kind_need.get(kind, 0) > 0:
            score += kind_weight * kind_need[kind] / max(kind_target[kind], 1)
    if item["domain"] not in seen_domains:
        score += 0.15
    return score


def select_arena(pool: list[dict], kind_weight: float) -> list[dict]:
    rng = random.Random(SEED)
    order = list(pool)
    rng.shuffle(order)
    rank = {item["site_id"]: index for index, item in enumerate(order)}
    targets = margin_targets(pool, ARENA_N)
    kind_target = kind_targets(pool, ARENA_N)
    need = {key: dict(values) for key, values in targets.items()}
    kind_need = dict(kind_target)
    selected: list[dict] = []
    seen_domains: set[str] = set()
    used: set[str] = set()
    for _ in range(ARENA_N):
        best: dict | None = None
        best_key: tuple[float, int] | None = None
        for item in order:
            if item["site_id"] in used:
                continue
            score = _score(item, need, targets, kind_need, kind_target, seen_domains, kind_weight)
            key = (score, -rank[item["site_id"]])
            if best_key is None or key > best_key:
                best, best_key = item, key
        assert best is not None
        selected.append(best)
        used.add(best["site_id"])
        seen_domains.add(best["domain"])
        for key in MARGINS:
            value = best[key]
            need[key][value] = need[key].get(value, 0) - 1
        for kind in best["in_page"]:
            if kind in kind_need:
                kind_need[kind] -= 1
    return selected


def max_margin_gap(train: list[dict], arena: list[dict]) -> float:
    gap = 0.0
    for key in MARGINS:
        train_counts = Counter(item[key] for item in train)
        arena_counts = Counter(item[key] for item in arena)
        values = set(train_counts) | set(arena_counts)
        for value in values:
            gap = max(gap, abs(train_counts[value] / len(train) - arena_counts[value] / len(arena)))
    return gap


def choose_arena(group: list[dict]) -> tuple[list[dict], list[dict], float]:
    arena: list[dict] = []
    train: list[dict] = []
    weight = 0.0
    for kind_weight in (1.5, 0.6, 0.0):
        arena = select_arena(group, kind_weight)
        arena_ids = {item["site_id"] for item in arena}
        remaining = [item for item in group if item["site_id"] not in arena_ids]
        rng = random.Random(SEED + 1)
        rng.shuffle(remaining)
        train = remaining[:TRAIN_N]
        weight = kind_weight
        gap = max_margin_gap(train, arena)
        print(f"arena weight={kind_weight} max_margin_gap={gap:.4f}", flush=True)
        if gap <= 0.03:
            break
    return train, arena, weight


def share(rows: list[dict], key: str) -> dict[str, float]:
    counts = Counter(item[key] for item in rows)
    return {name: round(counts[name] / len(rows), 4) for name in sorted(counts)}


def kind_share(rows: list[dict]) -> dict[str, float]:
    counts = Counter(kind for item in rows for kind in item["in_page"])
    return {kind: round(counts[kind] / len(rows), 4) for kind in IN_PAGE}


def nav_share(rows: list[dict]) -> dict[str, float]:
    counts = Counter(name for item in rows for name in item["nav"])
    return {name: round(counts[name] / len(rows), 4) for name in NAV}


def write_jsonl(path: Path, items: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        for index, item in enumerate(items, start=1):
            record_path = SITES / item["site_id"] / "sft" / "record.json"
            record = json.loads(record_path.read_text(encoding="utf-8"))
            if record.get("metadata", {}).get("site_id") != item["site_id"]:
                raise ValueError(f"{item['site_id']} record site_id mismatch")
            images = record.get("images") or []
            if not images:
                raise ValueError(f"{item['site_id']} has no images")
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            if index % 2000 == 0:
                print(f"wrote {path.name} {index}/{len(items)}", flush=True)
    temporary.replace(path)


def write_ids(path: Path, items: list[dict]) -> None:
    path.write_text("".join(item["site_id"] + "\n" for item in items), encoding="utf-8")


def main() -> None:
    print(f"waiting for {GROUP_N} eligible sites (tokens<={TOKEN_LIMIT})", flush=True)
    frozen, stats = collect_until(GROUP_N)
    rng = random.Random(SEED)
    pool = list(frozen)
    rng.shuffle(pool)
    group = pool[:GROUP_N]
    train, arena, weight = choose_arena(group)
    if len(train) != TRAIN_N or len(arena) != ARENA_N:
        raise SystemExit(f"bad sizes train={len(train)} arena={len(arena)}")
    overlap = {item["site_id"] for item in train} & {item["site_id"] for item in arena}
    if overlap:
        raise SystemExit(f"overlap {len(overlap)}")
    for size in PREFIXES:
        ids = [item["site_id"] for item in train[:size]]
        if ids != [item["site_id"] for item in train][:size]:
            raise SystemExit("prefix mismatch")

    OUT.mkdir(parents=True, exist_ok=True)
    write_ids(OUT / "train_ids.txt", train)
    for size in PREFIXES:
        write_ids(OUT / f"train_{size // 1000}k_ids.txt", train[:size])
    write_ids(OUT / "arena_ids.txt", arena)

    finals = {size: OUT / f"sft_{size // 1000}k.jsonl" for size in PREFIXES}
    temporaries = {size: path.with_suffix(".jsonl.tmp") for size, path in finals.items()}
    handles = {size: path.open("w", encoding="utf-8") for size, path in temporaries.items()}
    try:
        for index, item in enumerate(train):
            record = json.loads((SITES / item["site_id"] / "sft" / "record.json").read_text(encoding="utf-8"))
            line = json.dumps(record, ensure_ascii=False) + "\n"
            for size, handle in handles.items():
                if index < size:
                    handle.write(line)
            if (index + 1) % 2000 == 0:
                print(f"wrote train {index + 1}/{TRAIN_N}", flush=True)
    finally:
        for handle in handles.values():
            handle.close()
    for size, path in finals.items():
        temporaries[size].replace(path)
    write_jsonl(OUT / "arena.jsonl", arena)

    with (OUT / "arena_manifest.jsonl").open("w", encoding="utf-8") as handle:
        for item in arena:
            site = SITES / item["site_id"]
            handle.write(json.dumps({
                "name": "WebVibeArena",
                "site_id": item["site_id"],
                "page_kind": item["page_kind"],
                "domain": item["domain"],
                "size_bin": item["size_bin"],
                "style_card_source": item["style_card_source"],
                "style_card_site": item["style_card_site"],
                "font_mode": item["font_mode"],
                "dropdown": item["dropdown"],
                "header_cta": item["header_cta"],
                "in_page": item["in_page"],
                "nav": item["nav"],
                "tokens": item["tokens"],
                "screenshots": item["screenshots"],
                "sheets": item["sheets"],
                "source_dir": str(site),
                "sft_dir": str(site / "sft"),
                "compiled": str(site / "compiled.json"),
                "target_html": str(site / "sft" / "index.html"),
                "prompt": str(site / "sft" / "prompt.txt"),
            }, ensure_ascii=False) + "\n")

    balance = {
        "seed": SEED,
        "token_limit": TOKEN_LIMIT,
        "train_n": TRAIN_N,
        "arena_n": ARENA_N,
        "prefixes": list(PREFIXES),
        "kind_weight": weight,
        "eligible": len(frozen),
        "ok": stats["ok"],
        "skipped": stats["over_or_incomplete"],
        "held_out_of_group": len(frozen) - GROUP_N,
        "margins": {key: {"train": share(train, key), "arena": share(arena, key)} for key in MARGINS},
        "in_page_site_share": {"train": kind_share(train), "arena": kind_share(arena)},
        "nav_site_share": {"train": nav_share(train), "arena": nav_share(arena)},
        "domains": {
            "train": len({item["domain"] for item in train}),
            "arena": len({item["domain"] for item in arena}),
            "pool": len({item["domain"] for item in group}),
        },
        "page_kinds": {
            "train": sorted({item["page_kind"] for item in train}),
            "arena": sorted({item["page_kind"] for item in arena}),
        },
    }
    (OUT / "balance.json").write_text(json.dumps(balance, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "out": str(OUT),
        "train": TRAIN_N,
        "arena": ARENA_N,
        "eligible": len(frozen),
        "kind_weight": weight,
        "max_margin_gap": round(max_margin_gap(train, arena), 4),
        "in_page_arena": kind_share(arena),
        "domains_arena": balance["domains"]["arena"],
    }, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
