#!/usr/bin/env python3
"""Find v2 sites that satisfy the measurable per-site v3 gates.

These are source candidates, not finished v3 training records: v2 still differs
in prompt style, answer length, asset-sheet layout, and the source discriminator.
The output is deliberately an ID manifest so it cannot be mistaken for a ready
training split.
"""
from __future__ import annotations

import argparse
import json
import re
import statistics
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

WORKSPACE = Path(__file__).resolve().parents[3]
V2_OUT = WORKSPACE / "WebVibe/SFT_Gen/output/v2_local_100k"
V2_SUMMARY = V2_OUT / "summary.jsonl"
V2_TRAIN_IDS = WORKSPACE / "WebVibe/SFT/data/v2_20261017/train_ids.txt"
V3_SUMMARY = WORKSPACE / "WebVibe/SFT_Gen/output/v3_p3/summary.jsonl"
V3_CONFIG = WORKSPACE / "WebVibe/SFT_Gen/configs/v3.json"
V3_TARGETS = WORKSPACE / "WebVibe/SFT_Gen/resources/v3/v2w_l2_targets.json"
V2W_PROMPTS = WORKSPACE / "Eval/Vision2Web/datasets/frontend"
DEFAULT_OUT = WORKSPACE / "WebVibe/SFT/data/v2_20261017/v3_candidates"

COPY_MIN_WORDS = 10
TRAIN_TOKEN_LIMIT = 86016
PAGE_COUNT_RANGE = (5, 7)
SCREENSHOT_RANGE = (5, 7)
LONG_ANSWER = 20000
TYPICAL_KEYS = (
    "page_routes",
    "screenshots",
    "assets_listed",
    "prompt_words",
    "answer_tokens",
    "total_tokens",
    "height_ratio_median",
)
TYPICAL_SCALES = {
    "page_routes": 0.8,
    "screenshots": 0.8,
    "assets_listed": 30.0,
    "prompt_words": 70.0,
    "answer_tokens": 5000.0,
    "total_tokens": 10000.0,
    "height_ratio_median": 0.12,
}


def percentile(values: list[float], p: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, round((len(ordered) - 1) * p))]


def distribution(values: list[float]) -> dict[str, float] | None:
    if not values:
        return None
    return {
        "p10": round(percentile(values, 0.1), 3),
        "p50": round(percentile(values, 0.5), 3),
        "p90": round(percentile(values, 0.9), 3),
        "min": round(min(values), 3),
        "max": round(max(values), 3),
    }


def normalize_label(value: Any) -> str:
    return re.sub(r"[^a-z0-9]+", " ", str(value or "").casefold()).strip()


def normalized_compact(value: Any) -> str:
    return normalize_label(value).replace(" ", "")


def task_sentences(text: str) -> set[str]:
    sentences = {
        " ".join(re.findall(r"[a-z0-9']+", part.casefold()))
        for part in re.split(r"(?<=[.!?])\s+", text)
    }
    return {sentence for sentence in sentences if len(sentence.split()) >= COPY_MIN_WORDS}


def unique_v2w_sentences() -> set[str]:
    counts: Counter[str] = Counter()
    for path in sorted(V2W_PROMPTS.glob("*/prompt.txt")):
        counts.update(task_sentences(path.read_text(encoding="utf-8", errors="replace")))
    return {sentence for sentence, count in counts.items() if count == 1}


def latest_ok_rows() -> list[dict[str, Any]]:
    latest: dict[str, dict[str, Any]] = {}
    with V2_SUMMARY.open(encoding="utf-8") as handle:
        for line in handle:
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            if row.get("site_id"):
                latest[row["site_id"]] = row
    return [row for row in latest.values() if row.get("status") == "ok"]


def v3_reference_means() -> dict[str, float]:
    latest: dict[str, dict[str, Any]] = {}
    with V3_SUMMARY.open(encoding="utf-8") as handle:
        for line in handle:
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            if row.get("site_id"):
                latest[row["site_id"]] = row

    features = []
    for row in latest.values():
        pack = row.get("pack") or {}
        tokens = pack.get("tokens") or {}
        total = tokens.get("total")
        if row.get("status") != "ok" or not isinstance(total, (int, float)) or total > TRAIN_TOKEN_LIMIT:
            continue
        if not row.get("page_heights"):
            continue
        heights = [float(value) for value in (row.get("height_ratios") or {}).values()]
        features.append({
            "page_routes": len(row["page_heights"]),
            "screenshots": int(pack.get("screenshots") or 0),
            "assets_listed": int(pack.get("assets_listed") or 0),
            "prompt_words": int((row.get("prompt") or {}).get("words") or 0),
            "answer_tokens": int(tokens.get("answer") or 0),
            "total_tokens": int(total),
            "height_ratio_median": statistics.median(heights) if heights else 0.0,
        })
    if not features:
        raise SystemExit(f"no eligible v3 rows in {V3_SUMMARY}")
    return {
        key: round(sum(item[key] for item in features) / len(features), 3)
        for key in TYPICAL_KEYS
    }


def typical_distance(item: dict[str, Any], reference: dict[str, float]) -> float:
    return sum(
        ((float(item[key]) - reference[key]) / TYPICAL_SCALES[key]) ** 2
        for key in TYPICAL_KEYS
    )


def height_metrics(row: dict[str, Any]) -> dict[str, float]:
    ratios = [float(value) for value in (row.get("height_ratios") or {}).values()]
    if not ratios:
        return {"sites": 0.0, "median": 0.0, "min": 0.0}
    return {
        "sites": float(len(ratios)),
        "median": statistics.median(ratios),
        "min": min(ratios),
    }


def footer_share(row: dict[str, Any]) -> float:
    footer = (row.get("replay") or {}).get("footer") or {}
    total = int(footer.get("total") or 0)
    return int(footer.get("ok") or 0) / total if total else 0.0


def feature_view(row: dict[str, Any]) -> dict[str, Any]:
    pack = row.get("pack") or {}
    tokens = pack.get("tokens") or {}
    heights = height_metrics(row)
    return {
        "site_id": row["site_id"],
        "brand": row.get("brand"),
        "page_routes": int(heights["sites"]),
        "screenshots": int(pack.get("screenshots") or 0),
        "sheets": int(pack.get("sheets") or 0),
        "assets_listed": int(pack.get("assets_listed") or 0),
        "prompt_words": int((row.get("prompt") or {}).get("words") or 0),
        "answer_tokens": int(tokens.get("answer") or 0),
        "total_tokens": int(tokens.get("total") or 0),
        "height_ratio_median": round(heights["median"], 3),
        "height_ratio_min": round(heights["min"], 3),
        "style_card_source": pack.get("style_card_source"),
        "style_card_site": pack.get("style_card_site") or row.get("style_card_site"),
        "font_mode": row.get("font_mode"),
        "size_bin": row.get("size_bin"),
        "source_dir": str(V2_OUT / "sites" / row["site_id"]),
        "record": str(V2_OUT / "sites" / row["site_id"] / "sft" / "record.json"),
        "prompt": str(V2_OUT / "sites" / row["site_id"] / "prompt.txt"),
    }


def copied_sentence_count(item: dict[str, Any], unique_sentences: set[str]) -> int:
    path = Path(item["prompt"])
    if not path.is_file():
        return 0
    return len(task_sentences(path.read_text(encoding="utf-8", errors="replace")) & unique_sentences)


def write_json(path: Path, payload: Any) -> None:
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def write_ids(path: Path, rows: list[dict[str, Any]]) -> None:
    path.write_text("".join(f"{row['site_id']}\n" for row in rows), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--copy-workers", type=int, default=32)
    parser.add_argument("--typical-n", type=int, default=900)
    args = parser.parse_args()

    cfg = json.loads(V3_CONFIG.read_text(encoding="utf-8"))
    gates = cfg["gates"]
    prompt_range = cfg["size_bins"][0]["prompt_words"]
    targets = json.loads(V3_TARGETS.read_text(encoding="utf-8"))
    blocked_brands = {
        normalized_compact(name)
        for name in targets.get("avoid_names") or []
        if len(normalized_compact(name)) >= 3
    }
    train_ids = {
        line.strip()
        for line in V2_TRAIN_IDS.read_text(encoding="utf-8").splitlines()
        if line.strip()
    }

    rows = latest_ok_rows()
    funnel: Counter[str] = Counter({"v2_ok": len(rows)})

    def keep(feature: dict[str, Any], original: dict[str, Any]) -> bool:
        gate = original.get("gates") or {}
        heights = height_metrics(original)
        pack = original.get("pack") or {}
        tokens = pack.get("tokens") or {}
        if not (
            gate.get("kb", 0) >= gates["min_page_kb"]
            and gate.get("map_calls", 0) >= gates["min_map_calls"]
            and gate.get("top_repeated_line", 10**9) <= gates["max_repeated_line"]
            and gate.get("answer_tokens", 10**9) <= cfg["tokens"]["max_answer"]
        ):
            return False
        funnel["static_gates"] += 1
        if not (
            heights["median"] >= gates["min_height_ratio_median"]
            and heights["min"] >= gates["min_height_ratio_page"]
        ):
            return False
        funnel["height_gates"] += 1
        if footer_share(original) < gates["footer_pass_share"]:
            return False
        funnel["footer_gate"] += 1
        if not (
            PAGE_COUNT_RANGE[0] <= feature["page_routes"] <= PAGE_COUNT_RANGE[1]
            and SCREENSHOT_RANGE[0] <= feature["screenshots"] <= SCREENSHOT_RANGE[1]
        ):
            return False
        funnel["page_and_screenshot_geometry"] += 1
        if not prompt_range[0] <= feature["prompt_words"] <= prompt_range[1]:
            return False
        funnel["prompt_length"] += 1
        if feature["style_card_source"] != "vision2web":
            return False
        funnel["v2w_style_card"] += 1
        brand = normalized_compact(feature["brand"])
        if brand in blocked_brands:
            return False
        funnel["brand_not_v2w"] += 1
        if feature["total_tokens"] > TRAIN_TOKEN_LIMIT:
            return False
        funnel["training_token_limit"] += 1
        return True

    stage_one = []
    for row in rows:
        feature = feature_view(row)
        if keep(feature, row):
            stage_one.append((feature, row))

    unique_sentences = unique_v2w_sentences()
    with ThreadPoolExecutor(max_workers=max(1, args.copy_workers)) as pool:
        copied = list(pool.map(lambda pair: copied_sentence_count(pair[0], unique_sentences), stage_one))
    candidates = [
        feature
        for (feature, _row), count in zip(stage_one, copied)
        if count == 0
    ]
    funnel["no_copied_v2w_sentence"] = len(candidates)
    candidates.sort(key=lambda item: item["site_id"])
    long_answer = [item for item in candidates if item["answer_tokens"] >= LONG_ANSWER]
    v3_means = v3_reference_means()
    typical_n = max(0, args.typical_n)
    ranked_long = sorted(
        long_answer,
        key=lambda item: (typical_distance(item, v3_means), item["site_id"]),
    )
    if typical_n <= len(ranked_long):
        typical = ranked_long[:typical_n]
    else:
        ranked_short = sorted(
            (item for item in candidates if item["answer_tokens"] < LONG_ANSWER),
            key=lambda item: (typical_distance(item, v3_means), item["site_id"]),
        )
        typical = ranked_long + ranked_short[:typical_n - len(ranked_long)]
    typical.sort(key=lambda item: item["site_id"])

    def metric_rows(items: list[dict[str, Any]]) -> dict[str, Any]:
        return {
            "n": len(items),
            "page_routes": distribution([item["page_routes"] for item in items]),
            "screenshots": distribution([item["screenshots"] for item in items]),
            "prompt_words": distribution([item["prompt_words"] for item in items]),
            "assets_listed": distribution([item["assets_listed"] for item in items]),
            "answer_tokens": distribution([item["answer_tokens"] for item in items]),
            "total_tokens": distribution([item["total_tokens"] for item in items]),
            "height_ratio_median": distribution([item["height_ratio_median"] for item in items]),
            "height_ratio_min": distribution([item["height_ratio_min"] for item in items]),
            "in_v2_scaling_30k": sum(item["site_id"] in train_ids for item in items),
            "assets_over_120_share": round(
                sum(item["assets_listed"] > 120 for item in items) / len(items), 4
            ) if items else None,
        }

    summary = {
        "purpose": "v2 source candidates passing the measurable per-site v3 gates",
        "not_ready_as_v3": [
            "raw v2 prompts are source-discriminable from Vision2Web",
            "v2 uses rectangular asset sheets, not v3 square 8x8 sheets",
            "v2 answer-token p90 is below the v3 batch target",
            "v2 assets are capped at 120, so the v3 >120-tile tail cannot be matched",
            "browser console/all-route-image checks still need a v3-environment replay",
        ],
        "criteria": {
            "page_routes": list(PAGE_COUNT_RANGE),
            "screenshots": list(SCREENSHOT_RANGE),
            "prompt_words": prompt_range,
            "style_card_source": "vision2web",
            "answer_budget": cfg["tokens"]["max_answer"],
            "total_token_limit": TRAIN_TOKEN_LIMIT,
            "long_answer_tokens": LONG_ANSWER,
        },
        "funnel": dict(funnel),
        "candidate_pool": metric_rows(candidates),
        "long_answer_shortlist": metric_rows(long_answer),
        "typical_selection": {
            "n": len(typical),
            "method": "all long-answer candidates, then fill with the sites closest to the v3 pool means",
            "reference": v3_means,
            "scales": TYPICAL_SCALES,
            "metrics": metric_rows(typical),
        },
    }

    args.out.mkdir(parents=True, exist_ok=True)
    write_ids(args.out / "ids.txt", candidates)
    write_jsonl(args.out / "manifest.jsonl", candidates)
    write_ids(args.out / "long_answer_ids.txt", long_answer)
    write_jsonl(args.out / "long_answer_manifest.jsonl", long_answer)
    write_ids(args.out / "typical_ids.txt", typical)
    write_jsonl(args.out / "typical_manifest.jsonl", typical)
    write_json(args.out / "summary.json", summary)

    broad = summary["candidate_pool"]
    long = summary["long_answer_shortlist"]
    typical_metrics = summary["typical_selection"]["metrics"]
    report = f"""# v2 to v3 candidate audit

This is a source-candidate manifest, not a ready v3 training split.

- v2 accepted sites: {len(rows)}
- measurable per-site candidates: {len(candidates)}
- candidates already in the v2 30K scaling split: {broad['in_v2_scaling_30k']}
- long-answer shortlist (`answer >= {LONG_ANSWER:,}`): {len(long_answer)}
- typical selection closest to the v3 eligible-pool means: {len(typical)}

| metric p10/p50/p90 | candidates | long-answer shortlist | typical selection |
|---|---:|---:|---:|
| page routes | {fmt_dist(broad['page_routes'])} | {fmt_dist(long['page_routes'])} | {fmt_dist(typical_metrics['page_routes'])} |
| screenshots | {fmt_dist(broad['screenshots'])} | {fmt_dist(long['screenshots'])} | {fmt_dist(typical_metrics['screenshots'])} |
| prompt words | {fmt_dist(broad['prompt_words'])} | {fmt_dist(long['prompt_words'])} | {fmt_dist(typical_metrics['prompt_words'])} |
| asset tiles | {fmt_dist(broad['assets_listed'])} | {fmt_dist(long['assets_listed'])} | {fmt_dist(typical_metrics['assets_listed'])} |
| answer tokens | {fmt_dist(broad['answer_tokens'])} | {fmt_dist(long['answer_tokens'])} | {fmt_dist(typical_metrics['answer_tokens'])} |
| total tokens | {fmt_dist(broad['total_tokens'])} | {fmt_dist(long['total_tokens'])} | {fmt_dist(typical_metrics['total_tokens'])} |

The typical selection uses the v3 eligible-pool means as its reference:

```json
{json.dumps(v3_means, ensure_ascii=False, indent=2)}
```

## Remaining blockers

The raw v2 pool cannot satisfy the full v3 batch contract:

- v2 prompts and homepages are distinguishable from Vision2Web; v3 requires all discriminator AUCs below 0.65.
- v2's asset cap is 120, while the v3 target has about 45% of sites above 120 tiles.
- even the long-answer shortlist has p90 below the v3 `answer >= 32K` target.
- v2 records need repacking into 8x8 square sheets and a standard-environment replay before use.
"""
    (args.out / "README.md").write_text(report, encoding="utf-8")
    print(json.dumps({
        "out": str(args.out),
        "funnel": dict(funnel),
        "candidate_pool": broad,
        "long_answer_shortlist": long,
    }, ensure_ascii=False, indent=2))


def fmt_dist(values: dict[str, float] | None) -> str:
    if not values:
        return "-"
    return f"{values['p10']:g}/{values['p50']:g}/{values['p90']:g}"


if __name__ == "__main__":
    main()
