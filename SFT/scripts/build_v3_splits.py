#!/usr/bin/env python3
"""Freeze disjoint v3 splits: 5000 SFT, 1000 RL (+200 reserve) and 200 WebVibeArena.

All three follow the accepted v3 pool. WVA is picked first and RL second, each
greedily matching the pool margins; SFT is a random draw from what is left, which
is most of the pool, so it follows the pool too. RL keeps a reserve, matched on its
own, because the contract floor (three counted steps) drops some sites later.
"""
from __future__ import annotations

import json
import random
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path("/mnt/sn-or-0004/youtu-vl/tencenjiang")
SUMMARY = ROOT / "WebVibe/SFT_Gen/output/v3_p3/summary.jsonl"
SITES = ROOT / "WebVibe/SFT_Gen/output/v3_p3/sites"
OUT = ROOT / "WebVibe/SFT/data/v3_20261021"

SEED = 20261021
TOKEN_LIMIT = 86016
WVA_N, RL_N, RL_RESERVE, SFT_N = 200, 1000, 200, 5000
IN_PAGE = ("filter", "tabs", "accordion", "carousel", "search", "form")
NAV = ("nav", "dropdowns", "header_cta", "logo", "footer", "cards", "breadcrumbs", "journeys")
MARGINS = ("size_bin", "page_kind", "style_card_site", "font_mode", "dropdown", "header_cta",
           "height_bin", "tiles_bin")


def _bin(value: float, edges: tuple[int, ...], names: tuple[str, ...]) -> str:
    for edge, name in zip(edges, names):
        if value < edge:
            return name
    return names[-1]


def read_ok() -> list[dict]:
    rows: dict[str, dict] = {}
    for line in SUMMARY.open(encoding="utf-8"):
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        if row.get("status") == "ok" and row.get("site_id"):
            rows[row["site_id"]] = row
    return list(rows.values())


def load_features(row: dict) -> dict | None:
    site = SITES / row["site_id"]
    pack = row.get("pack") or {}
    tokens = (pack.get("tokens") or {}).get("total")
    if not isinstance(tokens, (int, float)) or tokens > TOKEN_LIMIT:
        return None
    try:
        record = json.loads((site / "sft" / "record.json").read_text(encoding="utf-8"))
        seed = json.loads((site / "seed.json").read_text(encoding="utf-8"))
        plan = json.loads((site / "plan.json").read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    planner = seed.get("planner") or {}
    if not planner.get("page_kind") or not planner.get("domain") or not record.get("images"):
        return None
    kinds: list[str] = []
    for entry in plan.get("in_page") or []:
        kind = entry.get("kind") if isinstance(entry, dict) else None
        if kind in IN_PAGE and kind not in kinds:
            kinds.append(kind)
    replay = row.get("replay") or {}
    heights = list((row.get("page_heights") or {}).values()) or [0]
    tiles = int(pack.get("assets_listed") or 0)
    return {
        "site_id": row["site_id"],
        "counter": row.get("counter"),
        "size_bin": row["size_bin"],
        "page_kind": planner["page_kind"],
        "domain": planner["domain"],
        "style_card_site": row.get("style_card_site") or pack.get("style_card_site"),
        "font_mode": row["font_mode"],
        "dropdown": "yes" if (replay.get("dropdowns") or {}).get("total") else "no",
        "header_cta": "yes" if (replay.get("header_cta") or {}).get("total") else "no",
        "height_bin": _bin(max(heights), (3000, 5000, 8000), ("lt3k", "3k-5k", "5k-8k", "ge8k")),
        "tiles_bin": _bin(tiles, (48, 96, 192), ("lt48", "48-96", "96-192", "ge192")),
        "in_page": kinds,
        "nav": [name for name in NAV if (replay.get(name) or {}).get("total")],
        "tokens": int(tokens),
        "tiles": tiles,
        "tallest": max(heights),
        "screenshots": pack.get("screenshots"),
        "sheets": pack.get("sheets"),
    }


def largest_remainder(counts: Counter, total: int, n: int) -> dict[str, int]:
    raw = {key: counts[key] * n / total for key in counts}
    floors = {key: int(raw[key]) for key in raw}
    for key in sorted(raw, key=lambda key: (raw[key] - floors[key], key), reverse=True)[:n - sum(floors.values())]:
        floors[key] += 1
    return floors


def select(pool: list[dict], candidates: list[dict], n: int, seed: int) -> list[dict]:
    """Greedy pick of n candidates whose margins and in-page kinds follow `pool`."""
    order = list(candidates)
    random.Random(seed).shuffle(order)
    targets = {key: largest_remainder(Counter(item[key] for item in pool), len(pool), n) for key in MARGINS}
    kind_counts = Counter(kind for item in pool for kind in item["in_page"])
    kind_target = {kind: round(kind_counts[kind] * n / len(pool)) for kind in IN_PAGE}
    need = {key: dict(values) for key, values in targets.items()}
    kind_need = dict(kind_target)
    seen_domains: set[str] = set()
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


def share(rows: list[dict], key: str) -> dict[str, float]:
    counts = Counter(item[key] for item in rows)
    return {name: round(counts[name] / len(rows), 4) for name in sorted(counts)}


def kind_share(rows: list[dict]) -> dict[str, float]:
    counts = Counter(kind for item in rows for kind in item["in_page"])
    return {kind: round(counts[kind] / len(rows), 4) for kind in IN_PAGE}


def max_gap(pool: list[dict], rows: list[dict]) -> dict[str, float]:
    gaps = {}
    for key in MARGINS:
        a, b = Counter(item[key] for item in pool), Counter(item[key] for item in rows)
        gaps[key] = round(max(abs(a[v] / len(pool) - b[v] / len(rows)) for v in set(a) | set(b)), 4)
    a, b = kind_share(pool), kind_share(rows)
    gaps["in_page"] = round(max(abs(a[k] - b[k]) for k in IN_PAGE), 4)
    return gaps


def write_records(path: Path, items: list[dict]) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        for item in items:
            record = json.loads((SITES / item["site_id"] / "sft" / "record.json").read_text(encoding="utf-8"))
            if record.get("metadata", {}).get("site_id") != item["site_id"]:
                raise ValueError(f"{item['site_id']} record site_id mismatch")
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    temporary.replace(path)


def write_ids(path: Path, items: list[dict]) -> None:
    path.write_text("".join(item["site_id"] + "\n" for item in items), encoding="utf-8")


def write_manifest(path: Path, items: list[dict], name: str) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for item in items:
            site = SITES / item["site_id"]
            handle.write(json.dumps({
                "name": name, **{k: v for k, v in item.items() if k != "counter"},
                "source_dir": str(site),
                "sft_dir": str(site / "sft"),
                "compiled": str(site / "compiled.json"),
                "target_html": str(site / "sft" / "index.html"),
                "prompt": str(site / "sft" / "prompt.txt"),
            }, ensure_ascii=False) + "\n")


def main() -> None:
    rows = read_ok()
    with ThreadPoolExecutor(32) as pool_exec:
        features = [item for item in pool_exec.map(load_features, rows, chunksize=32) if item]
    pool = sorted(features, key=lambda item: (item["counter"], item["site_id"]))
    need = WVA_N + RL_N + RL_RESERVE + SFT_N
    print(f"ok={len(rows)} eligible={len(pool)} need={need}", flush=True)
    if len(pool) < need:
        raise SystemExit("not enough eligible sites")

    wva = select(pool, pool, WVA_N, SEED)
    taken = {item["site_id"] for item in wva}
    rl = select(pool, [item for item in pool if item["site_id"] not in taken], RL_N, SEED + 1)
    taken |= {item["site_id"] for item in rl}
    rl_reserve = select(pool, [item for item in pool if item["site_id"] not in taken], RL_RESERVE, SEED + 3)
    rl_all = rl + rl_reserve
    taken |= {item["site_id"] for item in rl_reserve}
    rest = [item for item in pool if item["site_id"] not in taken]
    random.Random(SEED + 2).shuffle(rest)
    sft, unused = rest[:SFT_N], rest[SFT_N:]
    sets = {"sft": sft, "rl": rl, "wva": wva}
    ids = [set(item["site_id"] for item in rows_) for rows_ in (sft, rl_all, wva)]
    assert not (ids[0] & ids[1] or ids[0] & ids[2] or ids[1] & ids[2])

    OUT.mkdir(parents=True, exist_ok=True)
    write_ids(OUT / "sft_5k_ids.txt", sft)
    write_ids(OUT / "rl_1k_ids.txt", rl)
    write_ids(OUT / "rl_reserve_ids.txt", rl_reserve)
    write_ids(OUT / "wva_ids.txt", wva)
    write_ids(OUT / "unused_ids.txt", unused)
    write_records(OUT / "sft_5k.jsonl", sft)
    write_records(OUT / "wva.jsonl", wva)
    write_manifest(OUT / "wva_manifest.jsonl", wva, "WebVibeArena")
    write_manifest(OUT / "rl_manifest.jsonl", rl + rl_reserve, "RL")

    gaps = {name: max_gap(pool, rows_) for name, rows_ in sets.items()} | {"rl_reserve": max_gap(pool, rl_reserve)}
    balance = {
        "seed": SEED, "token_limit": TOKEN_LIMIT, "ok": len(rows), "eligible": len(pool),
        "sizes": {name: len(rows_) for name, rows_ in sets.items()} | {"rl_reserve": len(rl_reserve),
                                                                        "unused": len(unused)},
        "max_margin_gap_vs_pool": gaps,
        "margins": {key: {"pool": share(pool, key), **{n: share(r, key) for n, r in sets.items()}}
                    for key in MARGINS},
        "in_page_site_share": {"pool": kind_share(pool), **{n: kind_share(r) for n, r in sets.items()}},
        "mean_tokens": {n: round(sum(i["tokens"] for i in r) / len(r)) for n, r in sets.items()},
        "domains": {n: len({i["domain"] for i in r}) for n, r in sets.items()},
    }
    (OUT / "balance.json").write_text(json.dumps(balance, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: balance[k] for k in ("eligible", "sizes", "max_margin_gap_vs_pool", "mean_tokens",
                                              "domains")}, ensure_ascii=False, indent=1), flush=True)


if __name__ == "__main__":
    main()
