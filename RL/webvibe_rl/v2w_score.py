"""Score one generated page on a Vision2Web task without the agentic tester.

    python -m webvibe_rl.v2w_score TASK RESPONSE_FILE RESPONSE_LENGTH   # training
    python -m webvibe_rl.v2w_score TASK --root PROJECT_DIR              # an existing scored project

Mirrors Vision2Web's evaluation (vision2web/evaluation, vision2web/analyze):
each workflow starts on a fresh page; its test cases run in order in one
session; a prototype with idx N is captured full-page after test case N-1
(idx 0 = initial load). FS is the fraction of test cases with validations
that pass; VS is the mean over prototypes of the mean component score from
Vision2Web's VISUAL_PROMPT. reward = 0.5 FS + 0.5 VS; a response without a
complete html document, or one cut at the length cap, scores 0.

Actions are grounded on the page's clickable elements: an exact match of the
quoted name when it is unique, otherwise the judge model picks from the list.
Validations are judged by the same model from a text snapshot of the page
(URL, title, headings, visible text, image alt text), as the agent judges
from playwright-cli's accessibility snapshot.

Environment: WVRL_JUDGE_BASE_URL (comma-separated), WVRL_JUDGE_MODEL,
WVRL_V2W_DATA (Vision2Web datasets/frontend), WVRL_V2W_SITES (served roots
from scripts/build_v2w_l2.py), WVRL_V2W_MAX_RESPONSE (length cap).
"""
from __future__ import annotations

import json
import os
import re
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from .browser import chromium, serve
from .judge import Judge, JudgeError
from .reward import extract_html

VIEWPORT = {"width": 1920, "height": 1080}
BOOT_TIMEOUT_MS = 10000
SETTLE_MS = 700
MAX_CANDIDATES = 160
MAX_PAGE_TEXT = 7000
FULLPAGE_MAX_HEIGHT = 16000
ALLOW_REMOTE = os.environ.get("WVRL_V2W_ALLOW_REMOTE", "").lower() in {"1", "true", "yes"}

CANDIDATES_JS = """() => {
  const sel = 'a,button,[role=button],[role=link],[role=menuitem],[role=tab],[role=option],input,select,textarea,summary,label,[onclick],[tabindex]';
  const seen = new Set();
  const out = [];
  const all = Array.from(document.querySelectorAll(sel));
  for (const el of document.querySelectorAll('body *')) {
    if (all.length > 4000) break;
    if (!seen.has(el) && getComputedStyle(el).cursor === 'pointer' && !el.closest(sel)) all.push(el);
  }
  const heading = (el) => {
    let node = el;
    while (node && node !== document.body) {
      const tag = node.tagName.toLowerCase();
      if (['nav', 'header', 'footer', 'aside'].includes(tag)) return tag;
      if (tag === 'section' || node.id) {
        const h = node.querySelector('h1,h2,h3,h4');
        if (h && h.innerText.trim()) return h.innerText.trim().slice(0, 60);
      }
      node = node.parentElement;
    }
    return '';
  };
  for (const el of all) {
    if (seen.has(el)) continue;
    seen.add(el);
    const r = el.getBoundingClientRect();
    const st = getComputedStyle(el);
    if (r.width < 2 || r.height < 2 || st.visibility === 'hidden' || st.display === 'none') continue;
    const img = el.querySelector('img');
    const text = (el.innerText || el.value || '').replace(/\\s+/g, ' ').trim().slice(0, 80);
    const label = [el.getAttribute('aria-label'), el.getAttribute('title'), el.getAttribute('alt'),
                   img && img.getAttribute('alt'), el.getAttribute('placeholder')]
                  .filter(Boolean).join(' / ').slice(0, 80);
    const id = out.length;
    el.setAttribute('data-wv-id', String(id));
    out.push({id, tag: el.tagName.toLowerCase(), text, label, section: heading(el),
              href: (el.getAttribute('href') || '').slice(0, 60), y: Math.round(r.top + window.scrollY)});
  }
  return out;
}"""

SNAPSHOT_JS = """() => {
  const heads = Array.from(document.querySelectorAll('h1,h2,h3,h4')).map(h => h.tagName + ': ' + h.innerText.replace(/\\s+/g, ' ').trim()).filter(s => s.length > 4).slice(0, 60);
  const imgs = Array.from(document.querySelectorAll('img,video,iframe,canvas,svg[role=img]')).filter(e => { const r = e.getBoundingClientRect(); return r.width > 20 && r.height > 20; })
    .map(e => e.tagName.toLowerCase() + (e.getAttribute('alt') ? ' alt="' + e.getAttribute('alt') + '"' : '') + (e.getAttribute('src') ? ' src=' + e.getAttribute('src').split('/').pop().slice(0, 40) : '')).slice(0, 60);
  const forms = Array.from(document.querySelectorAll('input,select,textarea,button')).filter(e => e.offsetParent !== null)
    .map(e => e.tagName.toLowerCase() + '[' + (e.type || '') + '] ' + (e.getAttribute('placeholder') || e.getAttribute('aria-label') || e.innerText || e.value || '').replace(/\\s+/g, ' ').trim().slice(0, 40)).slice(0, 40);
  const tables = Array.from(document.querySelectorAll('table')).map(t => Array.from(t.querySelectorAll('th')).map(th => th.innerText.trim()).join(' | ')).slice(0, 8);
  return {url: location.href, title: document.title, headings: heads, media: imgs, controls: forms, tables,
          text: (document.body ? document.body.innerText : '').replace(/[ \\t]+/g, ' ').replace(/\\n{2,}/g, '\\n').trim()};
}"""

GROUND_PROMPT = """You are executing one step of a web UI test with a browser automation tool.

Step: {action}

Clickable elements on the current page (id | tag | visible text | label | section | href):
{candidates}

Which element should the step act on? Reply with only the id number, or -1 if no element fits."""

VALIDATE_PROMPT = """You are a QA test engineer checking a web page after a test step.

Objective: {objective}
Actions performed: {actions}

Current page state:
URL: {url}
Title: {title}
Headings:
{headings}
Media elements:
{media}
Form controls:
{controls}
Table headers:
{tables}
Visible text (truncated):
{text}

Validations (all must hold for the test case to pass):
{validations}

Judge strictly from the page state above. Reply with only this JSON:
{{"result": "Pass" or "Fail", "reason": "<one sentence>"}}"""

_QUOTE = re.compile(r'"([^"]+)"|\u201c([^\u201d]+)\u201d')


def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "")).strip().casefold()


class Grader:
    """Text calls to the judge endpoints (thinking off), shared by grounding and validation."""

    def __init__(self) -> None:
        self.judge = Judge(timeout=180.0)
        self.calls = 0

    def ask(self, prompt: str) -> str:
        last = None
        for attempt in range(3):
            url = self.judge._next_url()
            try:
                self.calls += 1
                return self.judge._complete([{"type": "text", "text": prompt}], url)
            except Exception as error:  # noqa: BLE001 - any transport error retries
                last = error
                time.sleep(2 * (attempt + 1))
        raise JudgeError(f"text call failed: {type(last).__name__}: {str(last)[:200]}")


def _settle(page, ms: int = SETTLE_MS) -> None:
    try:
        page.wait_for_load_state("load", timeout=5000)
    except Exception:  # noqa: BLE001
        pass
    page.wait_for_timeout(ms)


def _boot(page, url: str) -> None:
    page.goto(url, wait_until="load", timeout=30000)
    try:
        page.wait_for_function("document.body && document.body.innerText.trim().length > 0", timeout=BOOT_TIMEOUT_MS)
    except Exception:  # noqa: BLE001
        pass
    page.wait_for_timeout(SETTLE_MS)


def _pick(grader: Grader, action: str, cands: list[dict]) -> int:
    quoted = [a or b for a, b in _QUOTE.findall(action)]
    if quoted:
        target = _norm(quoted[0])
        exact = [c for c in cands if target in (_norm(c["text"]), _norm(c["label"]))]
        if len(exact) == 1:
            return exact[0]["id"]
        if len(exact) > 1 and len(quoted) == 1:
            return exact[0]["id"]
    words = set(re.findall(r"[a-z0-9]{3,}", action.casefold()))
    ranked = sorted(cands, key=lambda c: -len(words & set(re.findall(r"[a-z0-9]{3,}", (c["text"] + " " + c["label"] + " " + c["section"]).casefold()))))
    shown = ranked[:MAX_CANDIDATES]
    lines = "\n".join(f'{c["id"]} | {c["tag"]} | {c["text"]} | {c["label"]} | {c["section"]} | {c["href"]}' for c in shown)
    reply = grader.ask(GROUND_PROMPT.format(action=action, candidates=lines))
    match = re.search(r"-?\d+", reply.split("</think>")[-1])
    if not match:
        return -1
    picked = int(match.group(0))
    return picked if any(c["id"] == picked for c in shown) else -1


def _act(page, grader: Grader, action: str) -> str | None:
    """Run one action; returns a failure reason or None."""
    low = action.strip().casefold()
    if low.startswith("browser:back") or low.startswith("navigate back") or "browser back button" in low:
        try:
            page.go_back(wait_until="load", timeout=8000)
        except Exception:  # noqa: BLE001
            page.evaluate("() => history.back()")
        _settle(page)
        return None
    if low.startswith("browser:refresh"):
        page.reload(wait_until="load")
        _settle(page)
        return None
    if low.startswith("key enter") or (low.startswith("press enter") and "click" not in low):
        page.keyboard.press("Enter")
        _settle(page)
        return None
    if low.startswith("scroll"):
        if "footer" in low or "bottom" in low:
            page.evaluate("() => window.scrollTo(0, document.body.scrollHeight)")
            page.wait_for_timeout(300)
            return None
        if low.startswith("scroll down") and '"' not in action:
            page.keyboard.press("PageDown")
            page.wait_for_timeout(300)
            return None
    cands = page.evaluate(CANDIDATES_JS)
    if not cands:
        return "no interactive elements on the page"
    picked = _pick(grader, action, cands)
    if picked < 0:
        return "target element not found"
    loc = page.locator(f'[data-wv-id="{picked}"]').first
    quoted = [a or b for a, b in _QUOTE.findall(action)]
    try:
        if low.startswith("hover"):
            loc.hover(timeout=3000)
        elif low.startswith("type"):
            loc.fill(quoted[0] if quoted else "", timeout=3000)
        elif low.startswith("scroll"):
            loc.scroll_into_view_if_needed(timeout=3000)
        elif low.startswith("select") and loc.evaluate("e => e.tagName") == "SELECT":
            option = quoted[0] if quoted else re.sub(r"(?i)^select\s+|\s+from .*$", "", action).strip()
            loc.select_option(label=option, timeout=3000)
        elif low.startswith("press enter or click"):
            loc.click(timeout=3000)
        else:
            try:
                loc.click(timeout=3000)
            except Exception:  # noqa: BLE001 - covered or animating elements
                loc.evaluate("e => e.click()")
    except Exception as error:  # noqa: BLE001
        return f"action failed: {type(error).__name__}"
    _settle(page)
    return None


def _shot_full(page, path: Path) -> None:
    height = page.evaluate("() => Math.max(document.documentElement.scrollHeight, document.body ? document.body.scrollHeight : 0)")
    if height > FULLPAGE_MAX_HEIGHT:
        page.screenshot(path=str(path), type="jpeg", quality=88, clip={"x": 0, "y": 0, "width": VIEWPORT["width"], "height": FULLPAGE_MAX_HEIGHT}, full_page=True)
    else:
        page.screenshot(path=str(path), type="jpeg", quality=88, full_page=True)


def _validate(grader: Grader, case: dict, state: dict) -> dict:
    prompt = VALIDATE_PROMPT.format(
        objective=case["objective"], actions="; ".join(case["actions"]) or "(none)",
        url=state["url"], title=state["title"],
        headings="\n".join(state["headings"]) or "(none)", media="\n".join(state["media"]) or "(none)",
        controls="\n".join(state["controls"]) or "(none)", tables="\n".join(state["tables"]) or "(none)",
        text=state["text"][:MAX_PAGE_TEXT],
        validations="\n".join(f"{i + 1}. {v}" for i, v in enumerate(case["validations"])))
    reply = grader.ask(prompt).split("</think>")[-1]
    match = re.search(r"\{.*\}", reply, re.S)
    try:
        verdict = json.loads(match.group(0)) if match else {}
    except json.JSONDecodeError:
        verdict = {}
    result = str(verdict.get("result", "Pass" if re.search(r"\bPass\b", reply) and "Fail" not in reply else "Fail"))
    return {"passed": result.strip().lower().startswith("pass"), "reason": str(verdict.get("reason", reply))[:240]}


def run_site(root: Path, task_dir: Path, shots: Path) -> dict:
    """Judge._complete reads WVRL_JUDGE_MAX_TOKENS per call, so each phase sets its own budget."""
    workflows = json.loads((task_dir / "workflow.json").read_text())
    grader = Grader()
    os.environ["WVRL_JUDGE_MAX_TOKENS"] = "16"
    cases: list[dict] = []
    visuals: list[tuple[str, Path]] = []
    pending: list[tuple[dict, dict]] = []
    blank = False
    with serve(root) as base, chromium() as browser:
        for w_index, workflow in enumerate(workflows):
            context = browser.new_context(viewport=VIEWPORT, device_scale_factor=1, locale="en-US",
                                          timezone_id="UTC", color_scheme="light")
            context.route("**/*", lambda route: route.continue_()
                          if ALLOW_REMOTE or route.request.url.startswith(("http://127.0.0.1", "data:", "blob:"))
                          else route.abort())
            page = context.new_page()
            page.set_default_timeout(4000)
            try:
                _boot(page, f"{base}/index.html")
                if w_index == 0 and not page.evaluate(
                        "() => !!document.body && (document.body.innerText.trim().length > 0 || document.querySelectorAll('img').length > 0)"):
                    blank = True
                    context.close()
                    break
                at: dict[int, list[str]] = {}
                for name, conf in (workflow.get("prototype") or {}).items():
                    at.setdefault(int(conf.get("idx", 0)), []).append(name)

                def capture(position: int) -> None:
                    for name in at.get(position, []):
                        path = shots / f"w{w_index}_{name}.jpg"
                        try:
                            page.evaluate("() => window.scrollTo(0, 0)")
                            _shot_full(page, path)
                            visuals.append((name, path))
                        except Exception:  # noqa: BLE001 - counted as a missing page
                            pass

                capture(0)
                for c_index, case in enumerate(workflow["content"]):
                    failure = None
                    for action in case["actions"]:
                        failure = _act(page, grader, action)
                        if failure:
                            break
                    if case["validations"]:
                        row = {"workflow": w_index, "case": c_index, "passed": False, "reason": failure or ""}
                        cases.append(row)
                        if not failure:
                            pending.append((row, {**case, "_state": page.evaluate(SNAPSHOT_JS)}))
                    capture(c_index + 1)
            except JudgeError:
                raise
            except Exception as error:  # noqa: BLE001 - the rest of this workflow fails
                for case_index, case in enumerate(workflow["content"]):
                    if case["validations"] and not any(r["workflow"] == w_index and r["case"] == case_index for r in cases):
                        cases.append({"workflow": w_index, "case": case_index, "passed": False,
                                      "reason": f"workflow error: {type(error).__name__}"})
            finally:
                try:
                    context.close()
                except Exception:  # noqa: BLE001
                    pass

    total_cases = sum(1 for w in workflows for c in w["content"] if c["validations"])
    # Vision2Web skips a prototype whose image is missing from the dataset.
    protos = [name for w in workflows for name in (w.get("prototype") or {})
              if (task_dir / "prototypes" / f"{name}.jpg").is_file()]
    if blank:
        return {"gate": 1, "blank": 1, "F": 0.0, "V": 0.0, "reward": 0.0, "cases": [], "pages": {}, "calls": grader.calls}

    os.environ["WVRL_JUDGE_MAX_TOKENS"] = "300"
    with ThreadPoolExecutor(8) as pool:
        verdicts = list(pool.map(lambda item: _validate(grader, item[1], item[1]["_state"]), pending))
    for (row, _), verdict in zip(pending, verdicts):
        row.update(verdict)

    # Vision2Web's visual scorer runs with VISUAL_MAX_TOKENS=4096 in our scoring scripts.
    os.environ["WVRL_JUDGE_MAX_TOKENS"] = "4096"
    judge = Judge(timeout=300.0, max_workers=8)
    best: dict[str, Path] = {}
    for name, path in visuals:
        if name in protos:
            best.setdefault(name, path)
    pairs = [(task_dir / "prototypes" / f"{name}.jpg", path) for name, path in best.items()]
    scored = judge.judge_pages(pairs) if pairs else []
    pages = {name: item["score"] for name, item in zip(best, scored)}
    F = sum(1 for r in cases if r["passed"]) / max(total_cases, 1)
    V = sum(pages.get(name, 0.0) for name in protos) / max(len(protos), 1)
    return {"gate": 1, "blank": 0, "F": round(F, 4), "V": round(V, 4), "reward": round(0.5 * F + 0.5 * V, 4),
            "cases": cases, "pages": pages, "calls": grader.calls + len(pairs)}


def score_response(task: str, response: str, response_length: int) -> dict:
    data = Path(os.environ["WVRL_V2W_DATA"])
    sites = Path(os.environ["WVRL_V2W_SITES"])
    cap = int(os.environ.get("WVRL_V2W_MAX_RESPONSE", "0") or 0)
    html = extract_html(response)
    if cap and response_length >= cap:
        return {"gate": 0, "truncated": 1, "F": 0.0, "V": 0.0, "reward": 0.0}
    if html is None or "</html>" not in html.lower():
        return {"gate": 0, "truncated": 0, "F": 0.0, "V": 0.0, "reward": 0.0}
    with tempfile.TemporaryDirectory(prefix="wv2w_") as tmp:
        root = Path(tmp) / "site"
        root.mkdir()
        (root / "index.html").write_text(html, encoding="utf-8")
        os.symlink(sites / task / "resources", root / "resources")
        shots = Path(tmp) / "shots"
        shots.mkdir()
        out = run_site(root, data / task, shots)
    out["truncated"] = 0
    return out


def main(argv: list[str]) -> None:
    t = time.time()
    task = argv[0]
    if argv[1] == "--root":
        data = Path(os.environ["WVRL_V2W_DATA"])
        with tempfile.TemporaryDirectory(prefix="wv2w_") as tmp:
            out = run_site(Path(argv[2]), data / task, Path(tmp))
    else:
        out = score_response(task, Path(argv[1]).read_text(encoding="utf-8"), int(argv[2]))
    out["seconds"] = round(time.time() - t, 1)
    print(json.dumps(out, ensure_ascii=False))


if __name__ == "__main__":
    main(sys.argv[1:])
