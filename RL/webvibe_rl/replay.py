"""Replay a semantic contract on a student page.

Every step is attempted even after an earlier failure: routes are reachable
from global navigation, so later steps usually remain meaningful and the
reward stays dense. Failures are phrased the way a tester would report them,
because they are later shown to the repair model.
"""
from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Any

from playwright.sync_api import Error as PlaywrightError
from playwright.sync_api import Page
from playwright.sync_api import TimeoutError as PlaywrightTimeout

from . import dom
from .browser import BOOT_WAIT_MS, chromium, new_page, serve, settle, site_root, snapshot
from .match import best, first_number, fold, ratio, text_on_page

MIN_VISIBLE_CHARS = 80
PICK = "act"
REGION_PICK = "reg"
MAX_TITLE_PROBES = 12


def hard_default() -> bool:
    """WVB200-HARD step verdicts are the default. WVRL_F_MODE=loose restores the old ones."""
    return os.environ.get("WVRL_F_MODE", "hard").strip().lower() != "loose"


def f_mode() -> str:
    return "hard" if hard_default() else "loose"


def _q(text: Any, n: int = 60) -> str:
    text = str(text or "").strip()
    return f'"{text[:n]}"' if text else "(no label)"


def _describe(fp: dict | None) -> str:
    if not fp:
        return "the control"
    kind = {"a": "link", "button": "button", "input": "field", "select": "dropdown",
            "textarea": "text area"}.get(fp.get("tag", ""), fp.get("tag") or "element")
    label = fp.get("text") or fp.get("aria") or fp.get("placeholder")
    where = {"header": "in the header", "nav": "in the navigation", "footer": "in the footer",
             "content": "in the page content", "dialog": "in the dialog", "aside": "in the sidebar"}.get(
        fp.get("region", ""), "")
    if label:
        return f"{kind} {_q(label)} {where}".strip()
    icon = (fp.get("icls") or "").split()
    icon = next((c for c in icon if c.startswith("fa-") and c not in {"fa-solid", "fa-regular"}), "")
    near = f" near {_q(fp.get('context'), 40)}" if fp.get("context") else ""
    return f"icon {kind}{' (' + icon + ')' if icon else ''}{near} {where}".strip()


def _candidates(page: Page, kind: str) -> list[dict]:
    return page.evaluate(dom.CANDIDATES, kind)


def _mark(page: Page, kind: str, cand: dict, token: str = PICK) -> bool:
    return bool(page.evaluate(dom.MARK, [kind, cand["idx"], token]))


def _locate(page: Page, fp: dict | None, kind: str, *, use_text: bool = True,
            need_number: bool = False, token: str = PICK) -> dict | None:
    if not fp:
        return None
    cands = _candidates(page, kind)
    cand, _ = best(fp, cands, use_text=use_text, need_number=need_number)
    if cand is None or not _mark(page, kind, cand, token):
        return None
    return cand


def _state(page: Page) -> dict:
    return page.evaluate(dom.PAGE_STATE)


def _heading_matches(state: dict, expected: str) -> bool:
    want = fold(expected)
    if not want:
        return True
    if ratio(fold(state.get("heading")), want) >= 0.85:
        return True
    top = [fold(h) for h in (state.get("headings") or [])[:3]]
    return any(ratio(h, want) >= 0.9 for h in top)


def _perform(page: Page, action: dict, base: str, step: dict,
             trace: bool = False, hard: bool = False) -> tuple[str | None, dict | None]:
    """Return (failure reason or None, student element fingerprint).

    With ``trace`` the fingerprint carries the React handler of the element
    under ``"handler"``, read before the action can re-render it away.
    With ``hard`` a navigation that the teacher reached through a visible link
    must click that link; the URL is written directly only when there was none.
    """
    kind = action.get("type")
    try:
        if kind == "goto_hash" and hard and action.get("nav_label"):
            fp = {"text": action["nav_label"], "tag": "a", "region": "nav"}
            if not _locate(page, fp, "click"):
                return f"could not find the {_describe(fp)}", None
            page.locator(f'[data-wvrl-pick="{PICK}"]').first.click()
            return None, None
        if kind == "goto_hash":
            page.goto(f"{base}/index.html{action['hash']}", wait_until="load")
            settle(page)
            want = next((e.get("heading") for e in step["expect"] if e.get("kind") == "page"), "")
            if want and not _heading_matches(_state(page), want) and action.get("nav_label"):
                fp = {"text": action["nav_label"], "tag": "a", "region": "nav"}
                if _locate(page, fp, "click"):
                    page.locator(f'[data-wvrl-pick="{PICK}"]').first.click()
            return None, None
        if kind == "reload":
            page.reload(wait_until="load")
            return None, None
        if kind == "back":
            page.go_back(wait_until="load")
            return None, None
        if kind == "forward":
            page.go_forward(wait_until="load")
            return None, None
        if kind == "scroll_by":
            page.mouse.wheel(0, int(action.get("pixels") or 0))
            return None, None
        fp = action.get("target")
        search = {"click": "click", "hover": "click", "scroll_to": "text", "fill": "fill",
                  "press": "fill", "select": "select", "check": "check", "uncheck": "check"}.get(kind, "click")
        cand = _locate(page, fp, search)
        if cand is None and search != "click" and kind in {"check", "uncheck", "select"}:
            cand = _locate(page, fp, "click")
            search = "click"
        if cand is None:
            return f"could not find the {_describe(fp)}", None
        if trace:
            try:
                cand["handler"] = page.evaluate(dom.REACT_HANDLER, PICK)
            except PlaywrightError:
                cand["handler"] = None
        target = page.locator(f'[data-wvrl-pick="{PICK}"]').first
        if kind == "click":
            target.click()
        elif kind == "hover":
            target.hover()
        elif kind == "scroll_to":
            target.scroll_into_view_if_needed()
        elif kind == "fill":
            target.fill(str(action.get("value", "")))
        elif kind == "press":
            target.press(str(action.get("key")))
        elif kind == "select":
            if search == "click":
                target.click()
            else:
                try:
                    target.select_option(label=action.get("option_label") or str(action.get("value", "")))
                except (PlaywrightError, PlaywrightTimeout):
                    target.select_option(str(action.get("value", "")))
        elif kind in {"check", "uncheck"}:
            if search == "click":
                target.click()
            elif kind == "check":
                target.check()
            else:
                target.uncheck()
        else:
            return f"unsupported action {kind}", cand
        return None, cand
    except (PlaywrightError, PlaywrightTimeout) as error:
        return f"interacting with the {_describe(action.get('target'))} failed: {str(error).splitlines()[0][:120]}", None


def _check(page: Page, item: dict, state: dict) -> str | None:
    kind = item.get("kind")
    text = state.get("text", "")
    if kind == "page":
        if item.get("heading"):
            if _heading_matches(state, item["heading"]):
                return None
        elif item.get("hash") and state.get("hash") == item["hash"]:
            return None
        return (f"expected to reach the page titled {_q(item.get('heading'))}, "
                f"but the page heading is {_q(state.get('heading'))}")
    if kind == "text_visible":
        return None if text_on_page(text, item.get("text")) else f"text {_q(item.get('text'))} is not on screen"
    if kind == "text_absent":
        return f"text {_q(item.get('text'))} is still on screen" if text_on_page(text, item.get("text")) else None
    fp = item.get("target")
    if kind == "visible":
        if not fp:
            return None
        label = fp.get("text") or fp.get("aria")
        if label and text_on_page(text, label):
            return None
        if _locate(page, fp, "text", token="chk") or _locate(page, fp, "click", token="chk"):
            return None
        return f"expected {_describe(fp)} to be visible, but it is not"
    if kind == "absent":
        if not fp:
            return None
        label = fold(fp.get("text"))
        if label:
            same = [c for c in _candidates(page, "text")
                    if fold(c.get("text")) == label and c.get("tag") == fp.get("tag")]
            return f"{_describe(fp)} should have disappeared but is still visible" if same else None
        return None
    if kind == "count":
        want = item.get("count")
        if item.get("titles_usable"):
            shown = [t for t in item["titles"] if t]
            missing = [t for t in shown if not text_on_page(text, t[:48])]
            extra = [t for t in item.get("excluded", []) if text_on_page(text, t[:48])]
            if not missing and not extra:
                return None
            parts = [f"expected exactly {want} items in the list"]
            if missing:
                parts.append("missing " + ", ".join(_q(t, 40) for t in missing[:4]))
            if extra:
                parts.append("should be hidden but shown: " + ", ".join(_q(t, 40) for t in extra[:4]))
            return "; ".join(parts)
        return None
    if kind in {"number", "text_equals", "value"}:
        if not fp:
            return None
        search = "input" if kind == "value" else "text"
        cand = _locate(page, fp, search, use_text=False, need_number=(kind == "number"), token="chk")
        if cand is None:
            return f"could not find the value display {_describe(fp)}"
        if kind == "number":
            got, want = first_number(cand.get("text")), first_number(item.get("value"))
            if got is not None and want is not None and abs(got - want) < 1e-6:
                return None
            ctx = fp.get("context") or fp.get("aria") or ""
            return f"the value near {_q(ctx, 40)} shows {_q(cand.get('text'), 30)}, expected {item.get('value')}"
        got = fold(cand.get("text"))
        if got == fold(item.get("value")):
            return None
        return f"{_describe(fp)} shows {_q(cand.get('text'), 40)}, expected {_q(item.get('value'), 40)}"
    if kind == "active":
        if not fp:
            return None
        cand = _locate(page, fp, "click", token="chk") or _locate(page, fp, "text", token="chk")
        if cand is None:
            return f"could not find the {_describe(fp)} to check its selected state"
        res = page.evaluate(dom.ACTIVE_STATE, "chk")
        return None if res.get("active") else f"{_describe(fp)} does not look selected/active"
    if kind == "in_viewport":
        cand = _locate(page, fp, "text", token="chk") or _locate(page, fp, "click", token="chk")
        if cand is None or not page.evaluate(dom.IN_VIEWPORT, "chk"):
            return f"{_describe(fp)} was not scrolled into view"
        return None
    return None


def _count_ok(text: str, item: dict) -> bool:
    shown = [t for t in item.get("titles") or [] if t]
    if not shown:
        return False
    return (all(text_on_page(text, t[:48]) for t in shown)
            and not any(text_on_page(text, t[:48]) for t in item.get("excluded") or []))


def _label(fp: dict | None) -> str:
    fp = fp or {}
    return fp.get("text") or fp.get("aria") or ""


def _hard_counted(item: dict, teacher_pre: dict, teacher_post: dict) -> bool:
    """WVB200-HARD keeps a check only if its outcome flips on the teacher page."""
    kind = item.get("kind")
    before = teacher_pre.get("text", "")
    if kind == "page":
        want = fold(item.get("heading"))
        if want:
            return ratio(fold(teacher_pre.get("heading")), want) < 0.85
        return bool(item.get("hash")) and teacher_pre.get("hash") != item["hash"]
    if kind == "text_visible":
        return bool(fold(item.get("text"))) and not text_on_page(before, item["text"])
    if kind == "text_absent":
        return (bool(fold(item.get("text"))) and text_on_page(before, item["text"])
                and not text_on_page(teacher_post.get("text", ""), item["text"]))
    if kind == "visible":
        label = _label(item.get("target"))
        return bool(fold(label)) and not text_on_page(before, label)
    if kind == "absent":
        label = (item.get("target") or {}).get("text") or ""
        return (bool(fold(label)) and text_on_page(before, label)
                and not text_on_page(teacher_post.get("text", ""), label))
    if kind == "count":
        return bool(item.get("titles_usable")) and not _count_ok(before, item)
    if kind in {"number", "text_equals", "value", "active", "in_viewport"}:
        return bool(item.get("target"))
    return False


def counted_flags(contract: dict, hard: bool | None = None) -> list[bool]:
    """Which contract steps count toward F, decided from the contract alone."""
    if hard is None:
        hard = hard_default()
    steps = contract["steps"]
    if not hard:
        return [True] * len(steps)
    pre = [contract.get("s0") or {}] + [s.get("state") or {} for s in steps[:-1]]
    return [bool(step.get("teacher_ok", True))
            and any(_hard_counted(item, pre[i], step.get("state") or {}) for item in step["expect"])
            for i, step in enumerate(steps)]


def pass_counts(steps: list[dict]) -> tuple[int, int]:
    """(passed, total) over the steps that count toward F.

    A contract with no counted step falls back to every step's old verdict.
    """
    counted = [s for s in steps if s.get("counted", True)]
    if counted:
        return sum(1 for s in counted if s.get("passed")), len(counted)
    return sum(1 for s in steps if s.get("loose_passed", s.get("passed"))), len(steps)


def _check_hard(page: Page, item: dict, state: dict, pre: dict) -> str | None:
    """The check must go from false before the action to true after it."""
    kind = item.get("kind")
    text, before = state.get("text", ""), pre.get("text", "")
    if kind == "page":
        want = item.get("heading")
        if want:
            if ratio(fold(pre.get("heading")), fold(want)) >= 0.85:
                return f"the page titled {_q(want)} was already showing before the action"
            if ratio(fold(state.get("heading")), fold(want)) >= 0.85:
                return None
            return (f"expected to reach the page titled {_q(want)}, "
                    f"but the main heading is {_q(state.get('heading'))}")
        if pre.get("hash") == item.get("hash"):
            return f"the route {_q(item.get('hash'))} was already open before the action"
        return None if state.get("hash") == item.get("hash") else f"expected the route {_q(item.get('hash'))}"
    if kind == "text_visible":
        if text_on_page(before, item.get("text")):
            return f"text {_q(item.get('text'))} was already on screen before the action"
        return None if text_on_page(text, item.get("text")) else f"text {_q(item.get('text'))} is not on screen"
    if kind == "text_absent":
        if not text_on_page(before, item.get("text")):
            return f"text {_q(item.get('text'))} was not on screen before the action"
        return f"text {_q(item.get('text'))} is still on screen" if text_on_page(text, item.get("text")) else None
    fp = item.get("target")
    if kind == "visible":
        label = _label(fp)
        if label and text_on_page(before, label):
            return f"{_describe(fp)} was already visible before the action"
        if _locate(page, fp, "text", token="chk") or _locate(page, fp, "click", token="chk"):
            return None
        return f"expected {_describe(fp)} to be visible, but it is not"
    if kind == "absent":
        label = fold((fp or {}).get("text"))
        if not text_on_page(before, label):
            return f"{_describe(fp)} was not visible before the action"
        same = [c for c in _candidates(page, "text") if fold(c.get("text")) == label]
        return f"{_describe(fp)} should have disappeared but is still visible" if same else None
    if kind == "count":
        if _count_ok(before, item):
            return f"the list already showed the expected {item.get('count')} items before the action"
        return None if _count_ok(text, item) else _check(page, item, state)
    return _check(page, item, state)


def _region_probes(page: Page, item: dict) -> list[dict]:
    """Probes for one semantic expectation on the student page."""
    from . import region

    kind = item.get("kind")
    fp = item.get("target")
    if kind in region.FINGERPRINT_KINDS and fp:
        if kind in {"number", "text_equals", "value"}:
            search = "input" if kind == "value" else "text"
            found = _locate(page, fp, search, use_text=False, need_number=(kind == "number"),
                            token=REGION_PICK)
        else:
            found = (_locate(page, fp, "text", token=REGION_PICK)
                     or _locate(page, fp, "click", token=REGION_PICK))
        return [{"pick": REGION_PICK}] if found else []
    if kind == "count":
        return [{"text": t[:48]} for t in (item.get("titles") or []) if t][:MAX_TITLE_PROBES]
    if kind == "text_visible" and item.get("text"):
        return [{"text": item["text"]}]
    return []


def _student_region(page: Page, step: dict, trace: bool) -> tuple[list[int] | None, list[str]]:
    """Viewport box around the elements the step's checks point at, and their React owners."""
    from . import region

    rects: list[list[float]] = []
    owners: list[str] = []
    for item in step["expect"]:
        try:
            for probe in _region_probes(page, item):
                got = page.evaluate(dom.REGION_PROBE, [probe, trace])
                rects += got["rects"]
                owners += [name for name in got["owners"] if name not in owners]
        except (PlaywrightError, PlaywrightTimeout):
            continue
    box = region.union(rects)
    return (region.finalize(box) if box else None), owners


def run(html: str, resources: Path, contract: dict, *, shots_dir: Path | None = None,
        browser=None, budget_s: float = 150.0, regions: bool = False, trace: bool = False,
        hard: bool | None = None) -> dict:
    """Replay ``contract`` on ``html``. Returns gate, per-step results and texts.

    ``regions`` records ``entry["region"]`` (viewport box) on in-page steps.
    ``trace`` also records the React handler of the action and the components
    that render the region under ``entry["trace"]``.
    ``hard`` (default: WVRL_F_MODE) makes ``passed`` and ``failures`` the
    WVB200-HARD verdict. A step counts toward F only if one of its checks flips
    on the teacher page (``entry["counted"]``); an uncounted step fails only on
    its action. The old verdict stays under ``loose_passed`` / ``loose_failures``.
    """
    if hard is None:
        hard = hard_default()
    t0 = time.time()
    want_src = os.environ.get("WVRL_BLAME_IOU", "") not in ("", "0", "false")
    if want_src:
        from .srcmap import SRC_PROBE, inject

        html = inject(html)

        def _src(page: Page) -> list[dict]:
            try:
                return list(page.evaluate(SRC_PROBE) or [])
            except (PlaywrightError, PlaywrightTimeout):
                return []
    else:
        def _src(page: Page) -> list[dict]:
            return []

    if regions or trace:
        from . import region
        region_ids = {contract["steps"][i - 1]["id"] for i in region.region_states(contract)}
    else:
        region_ids = set()
    result: dict[str, Any] = {"gate": False, "gate_reasons": [], "steps": [], "console_errors": []}
    if shots_dir is not None:
        shots_dir.mkdir(parents=True, exist_ok=True)
    owned = chromium() if browser is None else _Null(browser)
    with owned as br, site_root(html, resources) as root, serve(root) as base:
        context, page, events = new_page(br)
        try:
            try:
                page.goto(f"{base}/index.html{contract.get('initial_hash') or '#/'}",
                          wait_until="load", timeout=15000)
                settle(page, BOOT_WAIT_MS)
                s0 = _state(page)
            except (PlaywrightError, PlaywrightTimeout) as error:
                result["gate_reasons"].append(f"page failed to load: {str(error).splitlines()[0][:150]}")
                return result
            errors = [e["text"] for e in events]
            if not s0.get("mounted") or s0.get("text_len", 0) < MIN_VISIBLE_CHARS:
                result["gate_reasons"].append(
                    f"the page renders blank or almost empty ({s0.get('text_len', 0)} visible characters)")
            if result["gate_reasons"]:
                result["console_errors"] = [e[:300] for e in errors[:5]]
                if errors:
                    result["gate_reasons"].append("first runtime error: " + errors[0][:600])
                return result
            result["gate"] = True
            result["s0"] = {"hash": s0["hash"], "heading": s0["heading"], "text": s0["text"][:12000]}
            if want_src:
                result["s0"]["src"] = _src(page)
            if shots_dir is not None:
                try:
                    snapshot(page, shots_dir / "s0.jpg")
                    result["s0"]["shot"] = str(shots_dir / "s0.jpg")
                except PlaywrightError:
                    pass
            teacher_pre = [contract.get("s0") or {}] + [s.get("state") or {} for s in contract["steps"][:-1]]
            for index, step in enumerate(contract["steps"]):
                entry: dict[str, Any] = {"id": step["id"], "capability": step.get("capability", ""),
                                         "intent": step.get("intent", ""), "passed": False, "failures": []}
                counted = []
                if hard and step.get("teacher_ok", True):
                    counted = [item for item in step["expect"]
                               if _hard_counted(item, teacher_pre[index], step.get("state") or {})]
                entry["counted"] = bool(counted) if hard else True
                if time.time() - t0 > budget_s:
                    entry["failures"].append("not attempted: replay time budget exhausted")
                    if hard:
                        entry["loose_passed"] = False
                        entry["loose_failures"] = entry["failures"][:]
                    result["steps"].append(entry)
                    continue
                n_err = len(events)
                pre = {}
                if hard:
                    try:
                        pre = _state(page)
                    except (PlaywrightError, PlaywrightTimeout):
                        pre = {}
                reason, cand = _perform(page, step["action"], base, step, trace=trace, hard=hard)
                try:
                    settle(page)
                    state = _state(page)
                except (PlaywrightError, PlaywrightTimeout) as error:
                    state = {"hash": "", "heading": "", "headings": [], "text": ""}
                    reason = reason or f"page stopped responding: {str(error).splitlines()[0][:100]}"
                if cand is not None:
                    entry["student_target"] = {k: cand.get(k) for k in
                                               ("testid", "tag", "text", "aria", "region", "icls")}
                if reason:
                    entry["failures"].append(f"action failed: {reason}")
                else:
                    for item in step["expect"]:
                        try:
                            why = _check(page, item, state)
                        except (PlaywrightError, PlaywrightTimeout) as error:
                            why = f"check errored: {str(error).splitlines()[0][:100]}"
                        if why:
                            entry["failures"].append(why)
                new_errors = [e["text"][:200] for e in events[n_err:]]
                if new_errors:
                    entry["runtime_errors"] = new_errors[:3]
                entry["passed"] = not entry["failures"]
                if hard:
                    hard_failures: list[str] = []
                    if reason:
                        hard_failures.append(f"action failed: {reason}")
                    else:
                        for item in counted:
                            try:
                                why = _check_hard(page, item, state, pre)
                            except (PlaywrightError, PlaywrightTimeout) as error:
                                why = f"check errored: {str(error).splitlines()[0][:100]}"
                            if why:
                                hard_failures.append(why)
                    entry["loose_passed"] = entry["passed"]
                    entry["loose_failures"] = entry["failures"]
                    entry["n_checks"] = len(counted)
                    entry["failures"] = hard_failures
                    entry["passed"] = not hard_failures
                entry["state"] = {"hash": state.get("hash"), "heading": state.get("heading"),
                                  "text": (state.get("text") or "")[:12000]}
                owners: list[str] = []
                if step["id"] in region_ids and not reason:
                    box, owners = _student_region(page, step, trace)
                    entry["region"] = box
                if trace:
                    entry["trace"] = {"handler": (cand or {}).get("handler"), "owners": owners}
                if want_src:
                    entry["src"] = _src(page)
                if shots_dir is not None:
                    try:
                        shot = shots_dir / f"{step['id']}.jpg"
                        snapshot(page, shot)
                        entry["shot"] = str(shot)
                    except PlaywrightError:
                        pass
                result["steps"].append(entry)
            result["console_errors"] = [e["text"][:300] for e in events[:10]]
        finally:
            try:
                context.close()
            except PlaywrightError:
                pass
    result["seconds"] = round(time.time() - t0, 1)
    return result


class _Null:
    def __init__(self, value):
        self.value = value

    def __enter__(self):
        return self.value

    def __exit__(self, *exc):
        return False
