#!/usr/bin/env python3
"""Nested v3 SFT scaling sets: the frozen 5K, then 10K, 20K, 30K or all remaining.

The extra rows are one seeded random order over the v3_p3 sites that are not in
the 5K SFT set, WebVibeArena, or the RL 2K split with its reserve; 10K takes the
first 5000 of that order, 20K the first 15000, and 30K the first 25000, so
5K < 10K < 20K < 30K. ``--all-free`` additionally writes every free eligible
site as ``sft_all.jsonl``.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_v3_splits import MARGINS, SITES, kind_share, load_features, max_gap, read_ok, share  # noqa: E402

ROOT = Path("/mnt/sn-or-0004/youtu-vl/tencenjiang/WebVibe/SFT/data")
SFT5K = ROOT / "v3_20261021/sft_5k_ids.txt"
EXCLUDE = ROOT / "v3_20261022_rl2k/sft_exclude_ids.txt"
OUT = ROOT / "v3_20261022_scaling"

SEED = 20261022
SIZES = (10000, 20000, 30000)


def write_records(path: Path, ids: list[str]) -> None:
    def load(site_id: str) -> str:
        record = json.loads((SITES / site_id / "sft" / "record.json").read_text(encoding="utf-8"))
        if record.get("metadata", {}).get("site_id") != site_id:
            raise ValueError(f"{site_id} record site_id mismatch")
        return json.dumps(record, ensure_ascii=False)

    temporary = path.with_suffix(path.suffix + ".tmp")
    with ThreadPoolExecutor(32) as pool, temporary.open("w", encoding="utf-8") as handle:
        for line in pool.map(load, ids, chunksize=16):
            handle.write(line + "\n")
    temporary.replace(path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    choice = parser.add_mutually_exclusive_group()
    choice.add_argument(
        "--sizes",
        nargs="+",
        type=int,
        choices=SIZES,
        help="training-set sizes to write; defaults to all standard sizes",
    )
    choice.add_argument("--all-free", action="store_true", help="write every eligible non-WVA/non-RL site")
    parser.add_argument("--check-only", action="store_true", help="validate and report without writing datasets")
    args = parser.parse_args()

    rows = read_ok()
    with ThreadPoolExecutor(32) as pool_exec:
        features = [item for item in pool_exec.map(load_features, rows, chunksize=32) if item]
    pool = sorted(features, key=lambda item: (item["counter"], item["site_id"]))
    by_id = {item["site_id"]: item for item in pool}

    base_ids = SFT5K.read_text(encoding="utf-8").split()
    missing = [sid for sid in base_ids if sid not in by_id]
    if missing:
        raise SystemExit(f"{len(missing)} SFT 5K sites dropped out of the pool, e.g. {missing[:3]}")
    held_out = set(EXCLUDE.read_text(encoding="utf-8").split())
    blocked = held_out | set(base_ids)
    free = sorted(item["site_id"] for item in pool if item["site_id"] not in blocked)
    requested_sizes = tuple(args.sizes or SIZES)
    need = len(free) if args.all_free else max(requested_sizes) - len(base_ids)
    requested = "all" if args.all_free else f"{need}"
    print(f"ok={len(rows)} eligible={len(pool)} free={len(free)} need={requested}", flush=True)
    if not args.all_free and len(free) < need:
        raise SystemExit(f"only {len(free)} free sites, {need} needed")
    random.Random(SEED).shuffle(free)

    OUT.mkdir(parents=True, exist_ok=True)
    sets = {"5k": base_ids}
    for size in SIZES:
        if size - len(base_ids) <= len(free):
            sets[f"{size // 1000}k"] = base_ids + free[:size - len(base_ids)]
    if args.all_free:
        sets["all"] = base_ids + free
    for name, ids in sets.items():
        assert len(ids) == len(set(ids)) and not set(ids) & held_out
    ordered = [name for name in ("5k", "10k", "20k", "30k", "all") if name in sets]
    for smaller, larger in zip(ordered, ordered[1:]):
        if smaller != "all" and larger != "all":
            assert set(sets[smaller]) < set(sets[larger])
    if args.check_only:
        print(json.dumps({
            "ok": len(rows),
            "eligible": len(pool),
            "free": len(free),
            "sizes": {name: len(ids) for name, ids in sets.items()},
        }, sort_keys=True), flush=True)
        return

    for name, ids in sets.items():
        size = len(ids) if name == "all" else int(name[:-1]) * 1000
        if name == "5k" or (not args.all_free and size not in requested_sizes) or (
            args.all_free and name != "all"
        ):
            continue
        order = list(ids)
        random.Random(SEED + (len(order) if name == "all" else int(name[:-1]))).shuffle(order)
        (OUT / f"train_{name}_ids.txt").write_text("".join(sid + "\n" for sid in order), encoding="utf-8")
        write_records(OUT / f"sft_{name}.jsonl", order)
        print(f"[scaling] wrote sft_{name}.jsonl rows={len(order)}", flush=True)

    items = {name: [by_id[sid] for sid in ids] for name, ids in sets.items()}
    balance = {
        "seed": SEED, "ok": len(rows), "eligible": len(pool), "free_before": len(free),
        "free_after_requested": len(free) - need,
        "all_free_rows": len(sets.get("all", [])),
        "sizes": {name: len(ids) for name, ids in sets.items()},
        "max_margin_gap_vs_pool": {name: max_gap(pool, part) for name, part in items.items()},
        "margins": {key: {"pool": share(pool, key), **{n: share(p, key) for n, p in items.items()}}
                    for key in MARGINS},
        "in_page_site_share": {"pool": kind_share(pool), **{n: kind_share(p) for n, p in items.items()}},
        "mean_tokens": {n: round(sum(i["tokens"] for i in p) / len(p)) for n, p in items.items()},
        "domains": {n: len({i["domain"] for i in p}) for n, p in items.items()},
    }
    (OUT / "balance.json").write_text(json.dumps(balance, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: balance[k] for k in ("eligible", "free_before", "free_after_requested", "all_free_rows", "sizes",
                                              "max_margin_gap_vs_pool", "mean_tokens")},
                     ensure_ascii=False, indent=1), flush=True)


if __name__ == "__main__":
    main()
