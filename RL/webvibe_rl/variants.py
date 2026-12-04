"""Controlled edits of a teacher page used to validate the reward.

``strip_ids`` keeps behaviour and removes every hook the private contract used.
``break_clicks`` and ``break_routes`` keep the look and remove behaviour.
"""
from __future__ import annotations

import re

_ATTR_STRING = re.compile(r"""\s(?:data-testid|data-bind)\s*=\s*(?:"[^"]*"|'[^']*')""")
_ATTR_EXPR = re.compile(r"""\s(?:data-testid|data-bind)\s*=\s*\{(?:[^{}]|\{[^{}]*\})*\}""")
_OBJ_PROP = re.compile(r"""["']data-(?:testid|bind)["']\s*:\s*(?:"[^"]*"|'[^']*'|`[^`]*`|[\w.]+)\s*,?""")


def strip_ids(html: str) -> tuple[str, int]:
    out = _ATTR_EXPR.sub("", _ATTR_STRING.sub("", html))
    out = _OBJ_PROP.sub("", out)
    remaining = len(re.findall(r"data-(?:testid|bind)", out))
    return out, remaining


def break_clicks(html: str) -> str:
    """Every onClick becomes a no-op; the original handler is parked in a data attribute."""
    return re.sub(r"onClick=\{", "onClick={() => {}} data-wvrl-off={", html)


def break_routes(html: str) -> str:
    """The URL still changes on navigation but the rendered view never follows it."""
    return re.sub(r"""(["'])(hashchange|popstate)\1""", r"\1wvrl-never\1", html)


def blank(html: str) -> str:
    return "<!doctype html><html><body><div id=\"root\"></div></body></html>"
