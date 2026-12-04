"""MLLM visual judge: reference-based fidelity plus aesthetics, one call per page.

The judge sees the teacher screenshot and the student screenshot of the same
contract state.  Fidelity follows Vision2Web (functional blocks scored on a
five-level scale); aesthetics rates the student page as a finished product.

With WVRL_JUDGE_STYLE=vision2web the call is Vision2Web's visual scorer
instead: its VISUAL_PROMPT verbatim, prototype image then actual image, and
the page score is the mean of the component scores. No aesthetics term.

Endpoint (OpenAI-compatible) comes from the environment:
    WVRL_JUDGE_BASE_URL   e.g. http://host:8000/v1, comma-separated for several replicas
    WVRL_JUDGE_API_KEY    optional
    WVRL_JUDGE_MODEL
    WVRL_JUDGE_STYLE      default | vision2web
    WVRL_JUDGE_RESOLVE_MODEL=1
                          resolve the served model id from /models per replica
    WVRL_JUDGE_RETRIES    minimum attempts per page (all replicas are swept)

A replica that stops accepting connections is skipped for WVRL_JUDGE_COOLDOWN
seconds (default 600). Score processes share that through WVRL_JUDGE_HEALTH,
so shutting one replica down during training does not keep sending it traffic.
"""
from __future__ import annotations

import base64
import copy
import fcntl
import json
import os
import re
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Lock

import httpx

FIDELITY_WEIGHT = 0.5
_DOWN_STATUS = {429, 500, 502, 503, 504}


def _health_path() -> Path:
    return Path(os.environ.get("WVRL_JUDGE_HEALTH", "/tmp/wvrl_judge_health.json"))


def _cooldown() -> float:
    return float(os.environ.get("WVRL_JUDGE_COOLDOWN", "600"))


def _down_until(now: float) -> dict[str, float]:
    path = _health_path()
    try:
        with path.open() as handle:
            fcntl.flock(handle, fcntl.LOCK_SH)
            data = json.load(handle)
    except (OSError, json.JSONDecodeError):
        return {}
    if not isinstance(data, dict):
        return {}
    return {
        url: until
        for url, until in data.items()
        if isinstance(until, (int, float)) and until > now
    }


def _mark_down(url: str) -> None:
    path = _health_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    until = time.time() + _cooldown()
    with path.open("a+") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        handle.seek(0)
        raw = handle.read()
        try:
            data = json.loads(raw) if raw.strip() else {}
        except json.JSONDecodeError:
            data = {}
        if not isinstance(data, dict):
            data = {}
        now = time.time()
        data = {
            key: value
            for key, value in data.items()
            if isinstance(value, (int, float)) and value > now
        }
        data[url] = until
        handle.seek(0)
        handle.truncate()
        json.dump(data, handle)
        handle.flush()


def _replica_down(error: BaseException) -> bool:
    if isinstance(error, (httpx.ConnectError, httpx.TimeoutException, httpx.ReadError,
                          httpx.RemoteProtocolError)):
        return True
    if isinstance(error, httpx.HTTPStatusError):
        return error.response.status_code in _DOWN_STATUS
    return False


LEVELS = (0.0, 0.25, 0.5, 0.75, 1.0)

PROMPT = """You are a senior UI/UX reviewer. Image 1 is the REFERENCE page. Image 2 is a GENERATED page that should reproduce the same website in the same state. Both are 1920x1080 browser screenshots.

Part A - Fidelity. Divide the reference page into logical functional blocks (for example navigation bar / header, hero or main banner, listing or catalog area, forms, sidebar, footer, other visually distinct sections; not too fine, not too coarse). For each block, score how well the generated page reproduces it:
- 1.0 Perfect match: position, layout, spacing, sizing, text, fonts, colors, icons and images are identical.
- 0.75 Minor imperfections: slight misalignment, very minor text or formatting differences, small colour or scaling variations noticeable only on close inspection.
- 0.5 Partial match: roughly right place but noticeable layout, spacing or sizing problems; several text differences; some media wrong or missing.
- 0.25 Poor match: recognisable but clearly wrong layout, largely different text, media missing or inconsistent.
- 0.0 No match: block missing, completely misplaced or unrecognisable.

Part B - Aesthetics. Judge the GENERATED page on its own as a finished, professional web page: alignment and spacing, visual hierarchy, typography and readability, colour harmony and contrast, consistency of components, and absence of defects (overlapping or clipped elements, overflowing or cut-off text, broken images, unstyled elements, large accidental empty areas).
- 1.0 Polished, no visible defects.
- 0.75 Good, with minor issues.
- 0.5 Acceptable, with noticeable issues.
- 0.25 Poor, with obvious defects.
- 0.0 Broken or unusable.

Reply with only this JSON:
```json
{"components": [{"name": "<block>", "score": <0|0.25|0.5|0.75|1>, "reason": "<short reason>"}],
 "aesthetics": {"score": <0|0.25|0.5|0.75|1>, "reason": "<short reason>"}}
```"""


# Eval/Vision2Web/vision2web/evaluation/prompts.py VISUAL_PROMPT after .format().
V2W_PROMPT = """You are a **senior QA automation engineer**. Your task is to **compare a prototype image with an actual page screenshot** and score the appearance of the page.

> **Important:** Carefully observe **all differences** between the prototype and the actual page. Do not overlook any discrepancies, however small. Score strictly according to the rules below.

---

## Input
1. **Prototype Image** : <|prototype_page|>
2. **Actual Page Image** : <|actual_page|>

> Note: You need to automatically segment the page into meaningful UI components based on visual and functional layout.

---

## Component Segmentation Rules
- Divide the page into **logical functional blocks**, not too granular or too coarse.
- Example functional blocks:
  - Navigation bar / header
  - Hero section / main banner
  - Product listing / catalog area
  - Checkout / payment section
  - Footer
  - Any other visually distinct functional sections
- For each block, treat it as a **single component** for scoring purposes.

---

## Scoring Rules

Each component/block gets an independent score:

| Score | Description |
|-------|-------------|
| 1.0   | **Perfect Match:** Component position exactly matches the prototype. Layout, spacing, alignment, and sizing are identical. Text matches perfectly with no typos. Fonts, colors, icons, images, and other multimedia are fully accurate. No visually discernible differences. Flawless replication. |
| 0.75  | **Minor Imperfections:** Component position mostly accurate, with very slight misalignment (<2px). Layout and spacing largely consistent with the prototype. Text has only very minor typos or formatting differences. Multimedia matches but may have slight scaling or color variations. Differences are only noticeable upon close inspection. |
| 0.5   | **Partial Match:** Component position roughly correct, but noticeable misalignment or spacing issues. Layout design partially consistent; some elements may be offset or resized. Text has several discrepancies (typos, truncation, formatting). Multimedia partially incorrect or inconsistent (wrong size, minor color differences, missing elements). Differences are noticeable at normal viewing. |
| 0.25  | **Poor Match:** Component position recognizable but significantly misaligned. Layout mostly inconsistent; spacing, sizing, or alignment clearly wrong. Text differs significantly from prototype. Multimedia missing, incorrect, or visually inconsistent. Overall appearance deviates strongly from the prototype. |
| 0.0   | **No Match:** Component missing or completely misplaced. Layout unrelated to prototype. Text entirely incorrect or missing. Multimedia absent or completely incorrect. Appearance largely unrecognizable compared to the prototype. |

---

## Output Requirements
- Output **only** a JSON object in the following structure:

```json
[
    {
      "name": "<component name>",
      "score": <0 | 0.25 | 0.5 | 0.75 | 1>,
      "reason": "<brief explanation of why this score was given>"
    }
]
```"""


def _v2w_content(reference_b64: str, generated_b64: str) -> list:
    """Vision2Web's _parse_prompt_with_images: text pieces split at the image placeholders."""
    images = {"prototype_page": reference_b64, "actual_page": generated_b64}
    content, text = [], ""
    for part in re.split(r"(<\|[^|]+\|>)", V2W_PROMPT):
        match = re.match(r"<\|([^|]+)\|>", part)
        if match and match.group(1) in images:
            if text.strip():
                content.append({"type": "text", "text": text})
                text = ""
            content.append({"type": "image_url",
                            "image_url": {"url": "data:image/jpeg;base64," + images[match.group(1)]}})
        else:
            text += part
    if text.strip():
        content.append({"type": "text", "text": text})
    return content


def _parse_v2w(text: str) -> dict:
    """Vision2Web's parse: fenced json, else the outermost list; page score is the component mean."""
    if "</think>" in text:
        text = text.split("</think>", 1)[1]
    fenced = re.search(r"```json\s*(.*?)\s*```", text, re.S)
    if fenced:
        raw = fenced.group(1)
    else:
        bare = re.search(r"\[.*\]", text, re.S)
        raw = bare.group(0) if bare else text
    data = json.loads(raw)
    comps = [{"name": str(c.get("name", ""))[:80], "score": float(c["score"]),
              "reason": str(c.get("reason", ""))[:300]}
             for c in data if isinstance(c, dict) and "score" in c]
    if not comps:
        raise ValueError("no component scores")
    fidelity = sum(c["score"] for c in comps) / len(comps)
    return {"components": comps, "fidelity": round(fidelity, 4), "score": round(fidelity, 4)}


class JudgeError(RuntimeError):
    """The judge could not produce a score; the sample must not be scored as 0."""


class JudgeUnavailable(JudgeError):
    """Every configured judge replica is unavailable."""


def _b64(path: Path) -> str:
    return base64.b64encode(Path(path).read_bytes()).decode()


def _snap(x) -> float:
    v = float(x)
    return min(LEVELS, key=lambda level: abs(level - v))


def _parse(text: str) -> dict:
    if "</think>" in text:
        text = text.split("</think>", 1)[1]
    fenced = re.search(r"```json\s*(.*?)```", text, re.S)
    raw = fenced.group(1) if fenced else re.search(r"\{.*\}", text, re.S).group(0)
    data = json.loads(raw)
    comps = [{"name": str(c.get("name", ""))[:80], "score": _snap(c["score"]),
              "reason": str(c.get("reason", ""))[:300]} for c in data["components"] if "score" in c]
    if not comps:
        raise ValueError("no component scores")
    aes = data["aesthetics"]
    return {"components": comps, "aesthetics": _snap(aes["score"]),
            "aesthetics_reason": str(aes.get("reason", ""))[:300]}


class Judge:
    def __init__(self, base_url: str | None = None, model: str | None = None, api_key: str | None = None,
                 timeout: float = 300.0, retries: int = 3, max_workers: int = 8):
        raw = base_url or os.environ.get("WVRL_JUDGE_BASE_URL", "")
        self.base_urls = [part.strip().rstrip("/") for part in raw.split(",") if part.strip()]
        self.base_url = self.base_urls[0] if self.base_urls else ""
        self.provider = os.environ.get("WVRL_JUDGE_PROVIDER", "local").strip().lower()
        self.service = os.environ.get("WVRL_JUDGE_SERVICE", "").strip()
        self.model = model or os.environ.get("WVRL_JUDGE_MODEL", "")
        self.api_key = api_key or os.environ.get("WVRL_JUDGE_API_KEY", "EMPTY")
        if self.provider not in ("local", "youtu_gateway"):
            raise JudgeError(f"unknown WVRL_JUDGE_PROVIDER {self.provider!r}")
        if self.provider == "local" and (not self.base_url or not self.model):
            raise JudgeError("set WVRL_JUDGE_BASE_URL and WVRL_JUDGE_MODEL")
        if self.provider == "youtu_gateway" and not self.service:
            raise JudgeError("set WVRL_JUDGE_SERVICE for youtu_gateway")
        self.style = os.environ.get("WVRL_JUDGE_STYLE", "default")
        if self.style not in ("default", "vision2web"):
            raise JudgeError(f"unknown WVRL_JUDGE_STYLE {self.style!r}")
        self.resolve_model = os.environ.get("WVRL_JUDGE_RESOLVE_MODEL", "") not in (
            "", "0", "false", "off",
        )
        self.timeout = timeout
        self.retries = max(1, int(os.environ.get("WVRL_JUDGE_RETRIES", retries)))
        self.max_workers = max_workers
        self._models: dict[str, str] = {}
        self._model_lock = Lock()
        self._url_cursor = 0
        self._url_lock = Lock()
        self._inflight = {url: 0 for url in self.base_urls}
        self._url_order = {url: index for index, url in enumerate(self.base_urls)}

    def _model_for(self, base_url: str) -> str:
        """Resolve aliases such as ``vendor/model`` versus ``model`` per replica."""
        if not self.resolve_model:
            return self.model
        with self._model_lock:
            cached = self._models.get(base_url)
        if cached:
            return cached
        timeout = httpx.Timeout(connect=5.0, read=15.0, write=15.0, pool=5.0)
        response = httpx.get(
            f"{base_url}/models",
            headers={"Authorization": f"Bearer {self.api_key}"},
            timeout=timeout,
        )
        response.raise_for_status()
        models = [
            str(item["id"])
            for item in (response.json().get("data") or [])
            if isinstance(item, dict) and item.get("id")
        ]
        if self.model in models:
            model = self.model
        else:
            target = self.model.rsplit("/", 1)[-1].casefold()
            matches = [item for item in models if item.rsplit("/", 1)[-1].casefold() == target]
            if not matches:
                raise JudgeError(
                    f"{base_url} does not serve {self.model}; models={models[:8]}"
                )
            model = matches[0]
        with self._model_lock:
            self._models[base_url] = model
        return model

    def _complete(self, content: list, base_url: str | None = None) -> str:
        """Stream a chat completion and return the answer text, not the reasoning."""
        thinking = os.environ.get("WVRL_JUDGE_THINKING", "1") not in ("0", "false", "off")
        max_tokens = int(os.environ.get("WVRL_JUDGE_MAX_TOKENS", "8192"))
        if self.provider == "youtu_gateway":
            try:
                from webvibe.llm import ChatClient
                from webvibe.util import load_service

                config = copy.deepcopy(load_service(self.service))
                if self.model:
                    config["model"] = self.model
                client = ChatClient(config)
                completion = client._complete_messages(
                    [{"role": "user", "content": content}],
                    temperature=0.0,
                    max_tokens=max_tokens,
                    attempts=max(3, self.retries),
                    enable_thinking=thinking,
                    reasoning_effort="none",
                )
                return completion.content
            except Exception as error:  # noqa: BLE001
                raise JudgeError(
                    f"gateway judge failed: {type(error).__name__}: {error}"
                ) from error
        endpoint = base_url or self.base_url
        body = {
            "model": self._model_for(endpoint),
            "messages": [{"role": "user", "content": content}],
            "temperature": 0.0,
            "max_tokens": max_tokens,
            "stream": True,
            "enable_thinking": thinking,
        }
        # vLLM ignores the top-level flag, so the judge has always been thinking.
        # WVRL_JUDGE_TEMPLATE_KWARGS=1 passes it where vLLM reads it; WVA scoring leaves it unset.
        if os.environ.get("WVRL_JUDGE_TEMPLATE_KWARGS", "") not in ("", "0", "false", "off"):
            body["chat_template_kwargs"] = {"enable_thinking": thinking}
        headers = {"Authorization": f"Bearer {self.api_key}"}
        answer: list[str] = []
        # A killed replica must fail in seconds, not sit on the read timeout.
        timeout = httpx.Timeout(connect=5.0, read=self.timeout, write=60.0, pool=5.0)
        with httpx.Client(timeout=timeout) as client:
            url = f"{endpoint}/chat/completions"
            with client.stream("POST", url, json=body, headers=headers) as resp:
                resp.raise_for_status()
                for line in resp.iter_lines():
                    if not line.startswith("data: ") or line == "data: [DONE]":
                        continue
                    chunk = json.loads(line[6:])
                    choices = chunk.get("choices") or []
                    if not choices:
                        continue
                    delta = choices[0].get("delta") or {}
                    piece = delta.get("content")
                    if piece:
                        answer.append(piece)
        return "".join(answer)

    def judge_page(self, reference: Path, generated: Path) -> dict:
        if self.style == "vision2web":
            content = _v2w_content(_b64(reference), _b64(generated))
        else:
            content = [
                {"type": "text", "text": PROMPT},
                {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + _b64(reference)}},
                {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + _b64(generated)}},
            ]
        last = ""
        attempt = 0
        # Temporary: Arena scoring sets WVRL_JUDGE_RETRY_TIMEOUT=forever so a
        # timed-out judge call keeps trying instead of failing the page.
        retry_timeout = os.environ.get("WVRL_JUDGE_RETRY_TIMEOUT") == "forever"
        attempts = max(self.retries, len(self.base_urls))
        failures: list[str] = []
        while attempt < attempts:
            base_url = self._next_url()
            try:
                text = self._complete(content, base_url)
                if self.style == "vision2web":
                    return _parse_v2w(text)
                out = _parse(text)
                fidelity = sum(c["score"] for c in out["components"]) / len(out["components"])
                out["fidelity"] = round(fidelity, 4)
                out["score"] = round(FIDELITY_WEIGHT * fidelity + (1 - FIDELITY_WEIGHT) * out["aesthetics"], 4)
                return out
            except (
                httpx.HTTPError,
                JudgeError,
                KeyError,
                ValueError,
                TypeError,
                AttributeError,
                json.JSONDecodeError,
            ) as error:
                last = f"{base_url}: {type(error).__name__}: {str(error)[:200]}"
                failures.append(last)
                if retry_timeout and isinstance(error, httpx.TimeoutException):
                    if _replica_down(error):
                        _mark_down(base_url)
                    print(f"judge timeout retry {type(error).__name__}", flush=True)
                    time.sleep(2)
                    continue
                if _replica_down(error):
                    _mark_down(base_url)
                else:
                    time.sleep(2 * (attempt + 1))
                attempt += 1
            finally:
                self._release_url(base_url)
        down = _down_until(time.time())
        if self.base_urls and all(url in down for url in self.base_urls):
            raise JudgeUnavailable(
                f"all {len(self.base_urls)} judge replicas are unavailable; "
                f"failures={failures[-len(self.base_urls):]}"
            )
        raise JudgeError(f"judge request failed; failures={failures}")

    def _next_url(self) -> str:
        """Acquire the live replica with the fewest in-flight judge requests."""
        urls = list(dict.fromkeys(self.base_urls))
        down = _down_until(time.time())
        live = [url for url in urls if url not in down]
        if not live:
            live = urls
        with self._url_lock:
            count = len(urls)
            url = min(
                live,
                key=lambda item: (
                    self._inflight.get(item, 0),
                    (self._url_order[item] - self._url_cursor) % count,
                ),
            )
            self._inflight[url] = self._inflight.get(url, 0) + 1
            self._url_cursor = (self._url_order[url] + 1) % count
        return url

    def _release_url(self, url: str) -> None:
        with self._url_lock:
            self._inflight[url] = max(0, self._inflight.get(url, 0) - 1)

    def judge_pages(self, pairs: list[tuple[Path, Path]]) -> list[dict]:
        with ThreadPoolExecutor(min(self.max_workers, max(1, len(pairs)))) as pool:
            return list(pool.map(lambda p: self.judge_page(*p), pairs))


def page_states(contract: dict) -> list[int]:
    """Indices of states to judge: 0 is the initial state, i >= 1 is step i-1.

    One state per distinct page of the teacher run (first time it is reached),
    so every response of a group is judged on the same states.
    """
    def key(state: dict) -> str:
        return state.get("hash") or state.get("heading") or ""

    seen = [key(contract["s0"])]
    picked = [0]
    for i, step in enumerate(contract["steps"], start=1):
        k = key(step["state"])
        if k not in seen:
            seen.append(k)
            picked.append(i)
    return picked
