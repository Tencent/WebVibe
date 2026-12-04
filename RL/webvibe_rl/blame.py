"""Map failing steps back to the student's source lines (e1-2).

For a step that failed, or an in-page state whose region looks off, the
replay recorded (with ``trace``) the React handler that received the action
and the components that render the checked region. Their declarations are
found in the html by name; an anonymous handler is matched to the
``on<Event>=`` attribute whose surrounding lines share the most identifiers
with its source. Functions the handler calls are included too.

Line numbers are 0-based in the full response text, the same coordinates
``hooks._token_lines`` uses.

    WVRL_BLAME_VIS          region score under which a passed step is blamed (default 0.6)
    WVRL_BLAME_OWNER_LINES  longest component block that still gets credit (default 150)
"""
from __future__ import annotations

import os
import re

HANDLER = 1.0
OWNER = 0.5
MAX_BLOCK_LINES = 400
_IDENT = re.compile(r"[A-Za-z_$][\w$]{2,}")
_STRING = re.compile(r"'([^'\n]{2,60})'|\"([^\"\n]{2,60})\"")
_DECL = re.compile(
    r"(?:\bfunction\s+([A-Za-z_$][\w$]*)\s*\()"
    r"|(?:\b(?:const|let|var)\s+([A-Za-z_$][\w$]*)\s*=\s*"
    r"(?:React\.)?(?:memo\(|forwardRef\(|useCallback\(|useMemo\()?\s*"
    r"(?:async\s+)?(?:function\b[^(]*\(|\([^()]*\)\s*=>|[A-Za-z_$][\w$]*\s*=>))"
)
_SKIP = {
    "function", "return", "const", "let", "var", "true", "false", "null", "undefined", "this",
    "new", "event", "target", "value", "preventDefault", "stopPropagation", "prev", "current",
    "length", "map", "filter", "includes", "push", "concat", "slice", "async", "await", "void",
    "typeof", "else", "Math", "Number", "String", "Object", "Array", "window", "document",
}


def _env_float(name: str, default: float) -> float:
    raw = os.environ.get(name)
    return default if raw is None or raw == "" else float(raw)


def _close(text: str, start: int) -> int:
    """Index just past the bracket matching ``text[start]`` (approximate JS lexing)."""
    pairs = {"{": "}", "(": ")", "[": "]"}
    stack = [pairs[text[start]]]
    i = start + 1
    quote = ""
    while i < len(text) and stack:
        ch = text[i]
        if quote:
            if ch == "\\":
                i += 2
                continue
            if ch == quote or (ch == "\n" and quote != "`"):
                quote = ""
        elif ch in "'\"`":
            quote = ch
        elif ch == "/" and text[i:i + 2] == "//":
            end = text.find("\n", i)
            i = len(text) if end < 0 else end
            continue
        elif ch in pairs:
            stack.append(pairs[ch])
        elif ch == stack[-1]:
            stack.pop()
        i += 1
    return i


def _block_end(text: str, match: re.Match) -> int:
    """End offset of the declaration that ``match`` starts."""
    pos = match.end()
    if text[pos - 1] == "(":
        pos = _close(text, pos - 1)
    while pos < len(text) and text[pos] in " \t\r\n":
        pos += 1
    if pos < len(text) and text[pos] in "{(":
        return _close(text, pos)
    end = text.find("\n", pos)
    return len(text) if end < 0 else end


class Source:
    """The html with a declaration index and line lookup."""

    def __init__(self, html: str):
        self.text = html
        self.lines = html.splitlines()
        self._starts = [0]
        for index, char in enumerate(html):
            if char == "\n":
                self._starts.append(index + 1)
        self.decls: dict[str, tuple[int, int]] = {}
        for match in _DECL.finditer(html):
            name = match.group(1) or match.group(2)
            if name and name not in self.decls:
                end = _block_end(html, match)
                first, last = self.line_of(match.start()), self.line_of(max(match.start(), end - 1))
                if last - first < MAX_BLOCK_LINES:
                    self.decls[name] = (first, last)

    def line_of(self, offset: int) -> int:
        lo, hi = 0, len(self._starts) - 1
        while lo < hi:
            mid = (lo + hi + 1) // 2
            if self._starts[mid] <= offset:
                lo = mid
            else:
                hi = mid - 1
        return lo

    def block(self, name: str) -> range:
        first, last = self.decls.get(name, (0, -1))
        return range(first, last + 1)

    def attribute(self, event: str, src: str) -> range:
        """Lines of the ``event=`` attribute that best matches an anonymous handler."""
        if not event:
            return range(0)
        idents = {w for w in _IDENT.findall(src) if w not in _SKIP}
        literals = {a or b for a, b in _STRING.findall(src)}
        if not idents and not literals:
            return range(0)
        needle = event + "="
        scored = []
        for match in re.finditer(rf"(?<![\w$]){re.escape(needle)}", self.text):
            start = match.end()
            if start < len(self.text) and self.text[start] == "{":
                end = _close(self.text, start)
            else:
                end = self.text.find("\n", start)
                end = len(self.text) if end < 0 else end
            expr = self.text[start:end]
            hits = sum(1 for w in idents if re.search(rf"(?<![\w$]){re.escape(w)}(?![\w$])", expr))
            hits += 2 * sum(1 for s in literals if s in expr)
            if hits:
                scored.append((hits, match.start(), end))
        if not scored:
            return range(0)
        best = max(hits for hits, _, _ in scored)
        tops = [(start, end) for hits, start, end in scored if hits == best]
        if len(tops) > 1:
            return range(0)
        first, last = self.line_of(tops[0][0]), self.line_of(max(tops[0][0], tops[0][1] - 1))
        return range(first, min(last, first + 30) + 1)


def _handler_lines(source: Source, handler: dict | None) -> set[int]:
    if not handler or not (handler.get("event") or handler.get("name")):
        return set()
    lines: set[int] = set()
    name = handler.get("name") or ""
    if name in source.decls:
        lines.update(source.block(name))
    src = handler.get("src") or ""
    if not lines:
        lines.update(source.attribute(handler.get("event") or "", src))
    for word in set(_IDENT.findall(src)):
        if word != name and word in source.decls and not word[:1].isupper():
            lines.update(source.block(word))
    return lines


def blamed_steps(result: dict, threshold: float) -> list[dict]:
    """Steps whose code is blamed: failed ones and passed in-page states that look off."""
    low = {row["id"] for row in result.get("regions") or [] if row.get("reached") and row["score"] < threshold}
    return [step for step in result.get("steps") or [] if not step.get("passed") or step["id"] in low]


def responsibility(response: str, html: str | None, result: dict) -> dict[int, float]:
    """{response line: responsibility}. Empty when nothing can be located."""
    if not html or not result.get("gate"):
        return {}
    at = response.find(html)
    if at < 0:
        return {}
    base = response.count("\n", 0, at)
    source = Source(html)
    max_owner = int(_env_float("WVRL_BLAME_OWNER_LINES", 150))
    owned: dict[int, float] = {}

    def give(lines, value: float) -> None:
        for line in lines:
            owned[base + line] = max(owned.get(base + line, 0.0), value)

    for step in blamed_steps(result, _env_float("WVRL_BLAME_VIS", 0.6)):
        trace = step.get("trace") or {}
        handler = trace.get("handler")
        give(_handler_lines(source, handler), HANDLER)
        names = list(trace.get("owners") or []) + list((handler or {}).get("owners") or [])
        for name in dict.fromkeys(names):
            block = source.block(name)
            if 0 < len(block) <= max_owner:
                give(block, OWNER)
    if os.environ.get("WVRL_BLAME_IOU", "") not in ("", "0", "false"):
        from .srcmap import responsibility as iou_responsibility

        for line, value in iou_responsibility(result).items():
            owned[base + line] = max(owned.get(base + line, 0.0), value)
    return owned
