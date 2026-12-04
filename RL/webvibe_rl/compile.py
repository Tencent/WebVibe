"""Compile a testid contract into a semantic contract by replaying the teacher page.

On the teacher page testids resolve, so every element the contract touches can
be fingerprinted by what a user sees. The output contains no selector that the
student could not have produced from the prompt and screenshots.
"""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Any

from playwright.sync_api import Error as PlaywrightError
from playwright.sync_api import Page
from playwright.sync_api import TimeoutError as PlaywrightTimeout

from . import dom
from .browser import BOOT_WAIT_MS, chromium, new_page, serve, settle, site_root, snapshot
from .match import fold
from .paths import Site

SCHEMA = "webvibe-semantic-contract-1.0"
TEXT_KEEP = 12000

_TESTID_KINDS = {
    "testid_visible", "testid_absent", "value_equals", "text_equals",
    "number_equals", "attr_equals", "class_contains", "in_viewport",
}


def _fingerprint(page: Page, testid: str) -> dict | None:
    try:
        return page.evaluate(dom.FINGERPRINT_BY_TESTID, testid)
    except PlaywrightError:
        return None


def _state(page: Page) -> dict:
    return page.evaluate(dom.PAGE_STATE)


def _perform_teacher(page: Page, action: dict, base_url: str) -> None:
    kind = action.get("type")
    if kind == "goto_hash":
        page.goto(f"{base_url}/index.html{action['hash']}", wait_until="load")
        return
    if kind == "reload":
        page.reload(wait_until="load")
        return
    if kind == "back":
        page.go_back(wait_until="load")
        return
    if kind == "forward":
        page.go_forward(wait_until="load")
        return
    if kind == "scroll_by":
        page.mouse.wheel(0, int(action.get("pixels") or 0))
        return
    target = page.locator(f'[data-testid="{action["testid"]}"]').first
    if kind == "click":
        target.click()
    elif kind == "fill":
        target.fill(str(action.get("value", "")))
    elif kind == "select":
        target.select_option(str(action.get("value", "")))
    elif kind == "check":
        target.check()
    elif kind == "uncheck":
        target.uncheck()
    elif kind == "press":
        target.press(str(action.get("key")))
    elif kind == "hover":
        target.hover()
    elif kind == "scroll_to":
        target.scroll_into_view_if_needed()
    else:
        raise ValueError(f"unsupported action {kind!r}")


def _semantic_action(page: Page, action: dict) -> dict:
    kind = action.get("type")
    out: dict[str, Any] = {"type": kind}
    for key in ("value", "key", "pixels", "hash"):
        if key in action:
            out[key] = action[key]
    if kind == "goto_hash":
        label = page.evaluate(
            """(h) => { const a = Array.from(document.querySelectorAll(`a[href="${h}"]`))
                 .find((e) => e.offsetParent !== null); return a ? a.innerText.trim().slice(0, 80) : ''; }""",
            action.get("hash", ""),
        )
        out["nav_label"] = label
    if action.get("testid"):
        out["target"] = _fingerprint(page, action["testid"])
    if kind == "select" and action.get("testid"):
        out["option_label"] = page.evaluate(
            """([t, v]) => { const s = document.querySelector(`[data-testid="${t}"]`);
                 if (!s || !s.options) return ''; const o = Array.from(s.options).find((o) => o.value === v);
                 return o ? o.text.trim() : ''; }""",
            [action["testid"], str(action.get("value", ""))],
        )
    return out


def _teacher_check(page: Page, assertion: dict) -> str | None:
    """Original testid check on the teacher page, to flag unreliable steps."""
    import sys

    from .paths import sft_gen_dir

    if str(sft_gen_dir()) not in sys.path:
        sys.path.insert(0, str(sft_gen_dir()))
    from webvibe.replay import check  # noqa: PLC0415

    try:
        return check(page, assertion)
    except (PlaywrightError, PlaywrightTimeout, KeyError, TypeError) as error:
        return str(error).splitlines()[0][:200]


def compile_site(site: Site, out_dir: Path, *, browser=None) -> dict:
    contract = json.loads(site.contract_path.read_text(encoding="utf-8"))
    html = site.teacher_html.read_text(encoding="utf-8")
    out_dir.mkdir(parents=True, exist_ok=True)
    shots = out_dir / "teacher"
    shots.mkdir(exist_ok=True)

    steps_out: list[dict] = []
    titles_by_selector: dict[str, set[str]] = defaultdict(set)
    owned = chromium() if browser is None else _null(browser)
    with owned as br, site_root(html, site.resources_dir) as root, serve(root) as base:
        context, page, events = new_page(br)
        try:
            page.goto(f"{base}/index.html{contract.get('initial_hash') or '#/'}", wait_until="load")
            settle(page, BOOT_WAIT_MS)
            s0 = _state(page)
            snapshot(page, shots / "s0.jpg")
            for step in contract["steps"]:
                action = step["action"]
                pre_fps = {
                    a["testid"]: _fingerprint(page, a["testid"])
                    for a in step.get("expect", [])
                    if a.get("kind") in _TESTID_KINDS and a.get("testid")
                }
                sem_action = _semantic_action(page, action)
                entry: dict[str, Any] = {
                    "id": step["id"],
                    "capability": step.get("capability", ""),
                    "intent": step.get("intent", ""),
                    "action": sem_action,
                    "expect": [],
                    "teacher_ok": True,
                    "teacher_failures": [],
                }
                try:
                    _perform_teacher(page, action, base)
                    settle(page)
                except (PlaywrightError, PlaywrightTimeout, ValueError) as error:
                    entry["teacher_ok"] = False
                    entry["teacher_failures"].append(str(error).splitlines()[0][:200])
                after = _state(page)
                for assertion in step.get("expect", []):
                    kind = assertion.get("kind")
                    item: dict[str, Any] = {"kind": kind}
                    if kind == "url_hash":
                        item = {"kind": "page", "hash": assertion.get("hash"), "heading": after["heading"]}
                    elif kind in {"text_visible", "text_absent"}:
                        item["text"] = assertion.get("text", "")
                    elif kind == "testid_absent":
                        item = {"kind": "absent", "target": pre_fps.get(assertion["testid"])}
                    elif kind == "testid_visible":
                        item = {"kind": "visible", "target": _fingerprint(page, assertion["testid"])}
                    elif kind in {"value_equals", "text_equals", "number_equals"}:
                        item = {
                            "kind": {"value_equals": "value", "text_equals": "text_equals",
                                     "number_equals": "number"}[kind],
                            "target": _fingerprint(page, assertion["testid"]),
                            "value": assertion.get("value"),
                        }
                    elif kind in {"attr_equals", "class_contains"}:
                        item = {"kind": "active", "target": _fingerprint(page, assertion["testid"]),
                                "attr": assertion.get("attr"), "value": assertion.get("value", assertion.get("token"))}
                    elif kind == "in_viewport":
                        item = {"kind": "in_viewport", "target": _fingerprint(page, assertion["testid"])}
                    elif kind == "count_equals":
                        titles = page.evaluate(dom.ITEM_TITLES, assertion["selector"]) or []
                        titles_by_selector[assertion["selector"]].update(t for t in titles if t)
                        item = {"kind": "count", "count": assertion.get("count"),
                                "selector": assertion["selector"], "titles": titles}
                    reason = _teacher_check(page, assertion)
                    if reason:
                        entry["teacher_ok"] = False
                        entry["teacher_failures"].append(f"{kind}: {reason}")
                    entry["expect"].append(item)
                shot = f"{step['id']}.jpg"
                snapshot(page, shots / shot)
                entry["state"] = {
                    "hash": after["hash"], "heading": after["heading"],
                    "headings": after["headings"][:20], "text": after["text"][:TEXT_KEEP],
                }
                entry["shot"] = f"teacher/{shot}"
                steps_out.append(entry)
            console = [e["text"][:300] for e in events]
        finally:
            context.close()

    # Titles that must disappear after filtering: seen in another state of the
    # same collection and genuinely not on screen in this teacher state.
    for entry in steps_out:
        page_text = fold(entry["state"]["text"])
        for item in entry["expect"]:
            if item.get("kind") != "count":
                continue
            shown = {fold(t) for t in item["titles"] if t}
            excluded = [
                t for t in sorted(titles_by_selector[item["selector"]])
                if fold(t) not in shown and fold(t) and fold(t) not in page_text
            ]
            titles_unique = len(shown) == len([t for t in item["titles"] if t])
            item["excluded"] = excluded
            item["titles_usable"] = bool(shown) and titles_unique and all(
                fold(t) in page_text for t in item["titles"] if t
            )

    result = {
        "schema_version": SCHEMA,
        "site_id": site.site_id,
        "initial_hash": contract.get("initial_hash") or "#/",
        "capabilities": contract.get("capabilities", []),
        "s0": {"hash": s0["hash"], "heading": s0["heading"], "text": s0["text"][:TEXT_KEEP],
               "shot": "teacher/s0.jpg"},
        "steps": steps_out,
        "teacher_console_errors": console,
        "teacher_steps_ok": sum(1 for s in steps_out if s["teacher_ok"]),
        "steps_total": len(steps_out),
    }
    (out_dir / "semantic_contract.json").write_text(json.dumps(result, ensure_ascii=False, indent=1),
                                                    encoding="utf-8")
    return result


class _null:
    def __init__(self, value):
        self.value = value

    def __enter__(self):
        return self.value

    def __exit__(self, *exc):
        return False
