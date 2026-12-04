"""Region visual score (e1-1).

The page-level V only looks at the first visit of each distinct page, so the
state after an in-page interaction (filter, add to cart, open a dialog) is
never compared visually. Here those states are compared on the part of the
viewport the step's checks point at: the asserted elements, the visible list
items, or the expected text. Each side is cropped around its own elements, so
layout offsets are left to the page-level score.

Teacher boxes come from a separate replay of the teacher page with testids
(``backfill``), stored as ``teacher_regions.json`` plus ``region_<step>.jpg``
crops taken from a fresh screenshot at the same moment as the boxes. They live
in ``$WVRL_REGIONS_ROOT/<contract dir name>`` (default ``work/regions``), not
in the contract directory, which is shared and read-only.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from .judge import page_states

REGIONS_FILE = "teacher_regions.json"
VERSION = 1
PAD = 16
MIN_SIDE = 256
MIN_VISIBLE = 24
FINGERPRINT_KINDS = {"visible", "value", "number", "text_equals", "active", "in_viewport"}
_TEACHER_TESTID_KINDS = {
    "testid_visible", "value_equals", "text_equals", "number_equals",
    "attr_equals", "class_contains", "in_viewport",
}


def enabled() -> bool:
    return os.environ.get("WVRL_VISUAL_REGION", "") not in ("", "0", "false", "off")


def _has_probe(item: dict) -> bool:
    kind = item.get("kind")
    if kind in FINGERPRINT_KINDS:
        return bool(item.get("target"))
    if kind == "count":
        return any(item.get("titles") or [])
    if kind == "text_visible":
        return bool(item.get("text"))
    return False


def region_states(contract: dict) -> list[int]:
    """State indices (step i -> state i) scored on a region instead of the page.

    In-page steps only: not the first visit of a page and no page expectation.
    """
    picked = set(page_states(contract))
    out = []
    for index, step in enumerate(contract["steps"], start=1):
        if index in picked:
            continue
        expect = step.get("expect") or []
        if any(item.get("kind") == "page" for item in expect):
            continue
        if any(_has_probe(item) for item in expect):
            out.append(index)
    return out


def union(rects: list[list[float]], width: int = 1920, height: int = 1080) -> list[float] | None:
    """Union of the on-screen parts of ``rects`` (x0, y0, x1, y1 in CSS px)."""
    kept = []
    for x0, y0, x1, y1 in rects:
        x0, y0 = max(0.0, x0), max(0.0, y0)
        x1, y1 = min(float(width), x1), min(float(height), y1)
        if x1 - x0 >= 1 and y1 - y0 >= 1:
            kept.append((x0, y0, x1, y1))
    if not kept:
        return None
    box = [min(r[0] for r in kept), min(r[1] for r in kept),
           max(r[2] for r in kept), max(r[3] for r in kept)]
    if box[2] - box[0] < MIN_VISIBLE or box[3] - box[1] < MIN_VISIBLE:
        return None
    return box


def finalize(box: list[float], width: int = 1920, height: int = 1080) -> list[int]:
    """Pad, grow to at least MIN_SIDE on each axis around the centre, clip."""
    x0, y0, x1, y1 = box[0] - PAD, box[1] - PAD, box[2] + PAD, box[3] + PAD
    for lo, hi, limit, axis in ((x0, x1, width, 0), (y0, y1, height, 1)):
        side = hi - lo
        if side < MIN_SIDE:
            grow = (MIN_SIDE - side) / 2
            lo, hi = lo - grow, hi + grow
        if lo < 0:
            lo, hi = 0, min(limit, hi - lo)
        if hi > limit:
            lo, hi = max(0, lo - (hi - limit)), limit
        if axis == 0:
            x0, x1 = lo, hi
        else:
            y0, y1 = lo, hi
    return [int(round(x0)), int(round(y0)), int(round(x1)), int(round(y1))]


def crop(source: str | Path, box: list[int], target: str | Path, viewport: tuple[int, int] = (1920, 1080)) -> str:
    from PIL import Image

    with Image.open(source) as image:
        sx, sy = image.width / viewport[0], image.height / viewport[1]
        part = image.convert("RGB").crop((int(box[0] * sx), int(box[1] * sy),
                                           int(box[2] * sx), int(box[3] * sy)))
    target = Path(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(target.name + f".{os.getpid()}.tmp")
    part.save(tmp, format="JPEG", quality=90)
    tmp.replace(target)
    return str(target)


def teacher_probes(assertion: dict) -> list[dict]:
    """Probes for one testid assertion of the original (teacher) contract."""
    kind = assertion.get("kind")
    if kind in _TEACHER_TESTID_KINDS and assertion.get("testid"):
        return [{"testid": assertion["testid"]}]
    if kind == "count_equals" and assertion.get("selector"):
        return [{"selector": assertion["selector"]}]
    if kind == "text_visible" and assertion.get("text"):
        return [{"text": assertion["text"]}]
    return []


def regions_root() -> Path:
    raw = os.environ.get("WVRL_REGIONS_ROOT")
    if raw:
        return Path(raw)
    from .paths import rl_dir

    return rl_dir() / "work" / "regions"


def regions_dir(contract_dir: Path) -> Path:
    return regions_root() / Path(contract_dir).name


def load_teacher(contract_dir: Path) -> dict[str, dict] | None:
    """{step_id: {"box": [...], "shot": absolute crop path}} or None when not backfilled."""
    folder = regions_dir(contract_dir)
    try:
        data = json.loads((folder / REGIONS_FILE).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if data.get("version") != VERSION:
        return None
    states = data.get("states") or {}
    for item in states.values():
        if item.get("shot"):
            item["shot"] = str(folder / item["shot"])
    return states


def backfill(html: str, resources: Path, raw_contract: dict, contract: dict, contract_dir: Path,
             *, browser=None) -> dict[str, Any]:
    """Replay the teacher with testids and store region boxes and crops in ``regions_dir``."""
    from playwright.sync_api import Error as PlaywrightError
    from playwright.sync_api import TimeoutError as PlaywrightTimeout

    from . import dom
    from .browser import BOOT_WAIT_MS, chromium, new_page, serve, settle, site_root, snapshot
    from .compile import _perform_teacher

    folder = regions_dir(contract_dir)
    folder.mkdir(parents=True, exist_ok=True)
    wanted = set(region_states(contract))
    states: dict[str, dict] = {}
    raw_steps = raw_contract["steps"]
    if len(raw_steps) != len(contract["steps"]):
        raise ValueError("teacher contract and semantic contract have different step counts")
    owned = chromium() if browser is None else _Null(browser)
    with owned as br, site_root(html, resources) as root, serve(root) as base:
        context, page, _events = new_page(br)
        try:
            page.goto(f"{base}/index.html{raw_contract.get('initial_hash') or '#/'}", wait_until="load")
            settle(page, BOOT_WAIT_MS)
            for index, (raw, step) in enumerate(zip(raw_steps, contract["steps"]), start=1):
                try:
                    _perform_teacher(page, raw["action"], base)
                    settle(page)
                except (PlaywrightError, PlaywrightTimeout, ValueError):
                    pass
                if index not in wanted:
                    continue
                rects: list[list[float]] = []
                for assertion in raw.get("expect", []):
                    for probe in teacher_probes(assertion):
                        try:
                            rects += page.evaluate(dom.REGION_PROBE, [probe, False])["rects"]
                        except PlaywrightError:
                            pass
                box = union(rects)
                if box is None:
                    states[step["id"]] = {"box": None}
                    continue
                box = finalize(box)
                full = folder / f"full_{step['id']}.jpg"
                snapshot(page, full)
                shot = f"region_{step['id']}.jpg"
                crop(full, box, folder / shot)
                full.unlink(missing_ok=True)
                states[step["id"]] = {"box": box, "shot": shot}
        finally:
            try:
                context.close()
            except PlaywrightError:
                pass
    payload = {"version": VERSION, "states": states}
    tmp = folder / (REGIONS_FILE + ".tmp")
    tmp.write_text(json.dumps(payload, indent=1), encoding="utf-8")
    tmp.replace(folder / REGIONS_FILE)
    return {"region_states": len(wanted), "boxes": sum(1 for s in states.values() if s.get("box"))}


class _Null:
    def __init__(self, value):
        self.value = value

    def __enter__(self):
        return self.value

    def __exit__(self, *exc):
        return False
