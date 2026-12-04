"""Browser, static server and page setup shared by compile and replay.

The frozen viewport, locale and settle time match SFT_Gen's runtime config so
teacher and student pages are rendered under the same conditions.
"""
from __future__ import annotations

import base64
import contextlib
import functools
import os
import random
import tempfile
import threading
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Iterator

from playwright.sync_api import Browser, Page, sync_playwright
from playwright.sync_api import TimeoutError as PlaywrightTimeout

VIEWPORT = {"width": 1920, "height": 1080}
SETTLE_MS = 320
ACTION_TIMEOUT_MS = 4000
BOOT_WAIT_MS = 900
SHOT_TIMEOUT_MS = 8000


class _QuietHandler(SimpleHTTPRequestHandler):
    def log_message(self, *args, **kwargs) -> None:
        return


_PORT_LOCK = threading.Lock()


@contextlib.contextmanager
def serve(directory: Path) -> Iterator[str]:
    handler = functools.partial(_QuietHandler, directory=str(directory))
    last: OSError | None = None
    with _PORT_LOCK:
        for _ in range(100):
            port = random.randint(38000, 46999)
            try:
                httpd = ThreadingHTTPServer(("127.0.0.1", port), handler)
                break
            except OSError as error:
                last = error
        else:
            raise RuntimeError("no free port") from last
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{port}"
    finally:
        httpd.shutdown()
        httpd.server_close()
        thread.join(timeout=5)


@contextlib.contextmanager
def site_root(html: str, resources: Path) -> Iterator[Path]:
    """A throwaway directory with ``index.html`` next to the site's resources."""
    with tempfile.TemporaryDirectory(prefix="wvrl_") as tmp:
        root = Path(tmp)
        (root / "index.html").write_text(html, encoding="utf-8")
        os.symlink(resources, root / "resources")
        yield root


def _chrome_libs() -> None:
    """The headless shell needs nspr/nss, which this image does not ship.

    Eval keeps them next to the bench driver. Prepend that directory so a
    score on this pod can launch Chromium.
    """
    libs = Path(__file__).resolve().parents[2] / "Eval" / "webvibebench300" / "chrome_libs"
    if not libs.is_dir():
        return
    current = os.environ.get("LD_LIBRARY_PATH", "")
    text = str(libs)
    if text in current.split(os.pathsep):
        return
    os.environ["LD_LIBRARY_PATH"] = text + (os.pathsep + current if current else "")


@contextlib.contextmanager
def chromium() -> Iterator[Browser]:
    """WVRL_CHROME and WEBVIBE_CHROME_LIBS pin the binary and libraries the
    contracts were compiled with (RL/scripts/compile_v2_contracts.py), so
    student pages render like the teacher shots."""
    exe = os.environ.get("WVRL_CHROME")
    libs = os.environ.get("WEBVIBE_CHROME_LIBS")
    env = None
    if libs:
        env = {**os.environ, "LD_LIBRARY_PATH": ":".join(p for p in (libs, os.environ.get("LD_LIBRARY_PATH")) if p)}
    else:
        _chrome_libs()
    with sync_playwright() as play:
        browser = play.chromium.launch(
            executable_path=exe or None,
            headless=True,
            args=["--disable-dev-shm-usage", "--no-sandbox", "--disable-gpu"],
            env=env,
        )
        try:
            yield browser
        finally:
            browser.close()


def new_page(browser: Browser) -> tuple[Any, Page, list[dict]]:
    context = browser.new_context(
        viewport=VIEWPORT,
        device_scale_factor=1,
        locale="en-US",
        timezone_id="UTC",
        color_scheme="light",
    )
    # Offline: anything that is not the local server is refused.
    context.route(
        "**/*",
        lambda route: route.continue_()
        if route.request.url.startswith("http://127.0.0.1")
        or route.request.url.startswith("data:")
        or route.request.url.startswith("blob:")
        else route.abort(),
    )
    events: list[dict] = []
    page = context.new_page()
    page.set_default_timeout(ACTION_TIMEOUT_MS)
    page.on(
        "console",
        lambda msg: events.append({"kind": "console", "text": msg.text})
        if msg.type == "error"
        else None,
    )
    page.on("pageerror", lambda err: events.append({"kind": "pageerror", "text": str(err)}))
    return context, page, events


def settle(page: Page, ms: int = SETTLE_MS) -> None:
    page.wait_for_timeout(ms)


def snapshot(page: Page, path: Path | str) -> None:
    """Viewport JPEG.  Playwright waits for web fonts before capturing, which
    times out on busy machines; the raw DevTools capture does not wait."""
    try:
        page.screenshot(path=str(path), type="jpeg", quality=70, timeout=SHOT_TIMEOUT_MS)
    except PlaywrightTimeout:
        session = page.context.new_cdp_session(page)
        try:
            data = session.send("Page.captureScreenshot", {"format": "jpeg", "quality": 70})["data"]
        finally:
            session.detach()
        Path(path).write_bytes(base64.b64decode(data))
