"""Text normalisation and fingerprint-to-candidate matching."""
from __future__ import annotations

import math
import re
import unicodedata
from difflib import SequenceMatcher
from typing import Any

_NUMBER = re.compile(r"-?[0-9]+(?:[.,][0-9]+)*")
CLICK_TAGS = {"a", "button", "summary", "label"}


def fold(text: Any) -> str:
    swapped = (
        unicodedata.normalize("NFKC", str(text or ""))
        .replace("\u201c", '"')
        .replace("\u201d", '"')
        .replace("\u2018", "'")
        .replace("\u2019", "'")
        .replace("\u00a0", " ")
        .replace("\u2212", "-")
    )
    return re.sub(r"\s+", " ", swapped).strip().casefold()


def ratio(a: str, b: str) -> float:
    if not a or not b:
        return 0.0
    if a == b:
        return 1.0
    return SequenceMatcher(None, a[:200], b[:200], autojunk=False).ratio()


def first_number(text: str) -> float | None:
    found = _NUMBER.findall(str(text or ""))
    if not found:
        return None
    try:
        return float(found[0].replace(",", ""))
    except ValueError:
        return None


def text_on_page(page_text: str, snippet: str) -> bool:
    needle = fold(snippet)
    return bool(needle) and needle in fold(page_text)


def score(fp: dict, cand: dict, *, use_text: bool = True) -> float:
    s = 0.0
    if fp.get("testid") and cand.get("testid") == fp["testid"]:
        s += 10.0
    ft = fold(fp.get("text") or fp.get("own"))
    ct = fold(cand.get("text"))
    if use_text and ft:
        if ct == ft:
            s += 6.0
        else:
            r = ratio(ft, ct)
            if r >= 0.75:
                s += 5.0 * r
            elif ct and ft in ct and len(ct) <= 3 * len(ft) + 10:
                s += 2.5
            elif ct and len(ct) >= 3 and ct in ft:
                s += 1.5
    fa = fold(fp.get("aria"))
    ca = fold(cand.get("aria"))
    if fa:
        if ca == fa:
            s += 5.0
        elif ca and ratio(fa, ca) >= 0.8:
            s += 3.0
        elif use_text and fa == ct:
            s += 3.0
    elif use_text and ft and ca == ft:
        s += 3.0
    if fp.get("placeholder") and fold(cand.get("placeholder")) == fold(fp["placeholder"]):
        s += 4.0
    if fp.get("name") and cand.get("name") == fp["name"]:
        s += 2.0
    if fp.get("href") and len(fp["href"]) > 1 and cand.get("href") == fp["href"]:
        s += 3.0
    if fp.get("tag") == cand.get("tag"):
        s += 1.0
    elif fp.get("tag") in CLICK_TAGS and cand.get("tag") in CLICK_TAGS:
        s += 0.5
    if fp.get("type") and fp.get("type") == cand.get("type"):
        s += 0.5
    if fp.get("region") == cand.get("region"):
        s += 1.0
    elif {fp.get("region"), cand.get("region")} <= {"header", "nav"}:
        s += 0.8
    fx, cx = fold(fp.get("context")), fold(cand.get("context"))
    if fx and cx:
        r = ratio(fx, cx)
        if r > 0.3:
            s += 3.0 * r
    icls = fold(fp.get("icls"))
    if icls and icls == fold(cand.get("icls")):
        s += 3.0
    if not ft and not fa and fp.get("icon") and cand.get("icon"):
        s += 1.0
    try:
        d = math.hypot(float(fp["x"]) - float(cand["x"]), float(fp["y"]) - float(cand["y"]))
        s += 2.0 * max(0.0, 1.0 - 4.0 * d)
    except (KeyError, TypeError, ValueError):
        pass
    return s


def best(fp: dict, cands: list[dict], *, use_text: bool = True, need_number: bool = False,
         threshold: float | None = None) -> tuple[dict | None, float]:
    if threshold is None:
        has_words = bool(fold(fp.get("text") or fp.get("own")) or fold(fp.get("aria")))
        threshold = 4.0 if (use_text and has_words) else 3.0
    top, top_score = None, -1.0
    for cand in cands:
        if need_number and first_number(cand.get("text")) is None:
            continue
        sc = score(fp, cand, use_text=use_text)
        if sc > top_score:
            top, top_score = cand, sc
    if top is None or top_score < threshold:
        return None, top_score
    return top, top_score
