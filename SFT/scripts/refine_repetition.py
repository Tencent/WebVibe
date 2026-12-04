#!/usr/bin/env python3
"""Write a refined copy of an SFT JSONL without touching the source file.

Drops a page when the assistant HTML has either:
- eight or more consecutive lines of at least 40 characters that differ only
  by digits, including CSS utilities, nth-child staggers, testid rows, and
  catalog rows; or
- the same named function defined more than once.

On the pages that stay, a repeated vendor <script src> line is removed after
its first occurrence.
"""
from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from pathlib import Path

NUM = re.compile(r"\d+")
FUNC = re.compile(r"\bfunction\s+([A-Za-z_$][\w$]*)")
TITLE = re.compile(r"<title>(.*?)</title>", re.I | re.S)
SCRIPT_LINE = re.compile(
    r"""^<script\b[^>]*\bsrc=(['"])([^'"]+)\1[^>]*>(?:\s*</script>)?\s*$""",
    re.I,
)
DECL = re.compile(r"(const|let|var|function|class)\b")


def assistant_body(content: str) -> str:
    body = content.strip()
    body = re.sub(r"^```(?:html)?\s*", "", body, flags=re.I)
    body = re.sub(r"\s*```\s*$", "", body)
    return body


def title_of(body: str) -> str:
    match = TITLE.search(body)
    if not match:
        return ""
    return re.sub(r"\s+", " ", match.group(1)).strip()[:120]


def run_kind(line: str) -> str | None:
    text = line.strip()
    lowered = text.lower()
    if "testid" in lowered:
        return "testid"
    if text.startswith((".", "#", "@")):
        return "css"
    if DECL.match(text):
        return "decl"
    if (
        not text.startswith("{")
        and "{" in text
        and text.rstrip().endswith("}")
        and re.match(r"[A-Za-z-]{2,}\s*\{", text)
    ):
        return "css"
    return None


def bad_runs(body: str) -> list[tuple[str, list[str]]]:
    lines = [line.strip() for line in body.splitlines() if line.strip()]
    found: list[tuple[str, list[str]]] = []
    current: list[str] = []
    previous = ""

    def flush() -> None:
        nonlocal current
        if len(current) >= 8:
            found.append((run_kind(current[0]) or "numbered", current))
        current = []

    for line in lines:
        if len(line) < 40:
            flush()
            previous = ""
            continue
        skeleton = NUM.sub("#", line)
        if current and skeleton == previous:
            current.append(line)
        else:
            flush()
            current = [line]
        previous = skeleton
    flush()
    return found


def kept_numbered_run(body: str) -> list[str] | None:
    """Longest digit-only run that the bad-run rule deliberately leaves in."""
    lines = [line.strip() for line in body.splitlines() if line.strip()]
    best: list[str] = []
    current: list[str] = []
    previous = ""

    def consider() -> None:
        nonlocal best, current
        if len(current) >= 8 and run_kind(current[0]) is None and len(current) > len(best):
            best = current
        current = []

    for line in lines:
        if len(line) < 40:
            consider()
            previous = ""
            continue
        skeleton = NUM.sub("#", line)
        if current and skeleton == previous:
            current.append(line)
        else:
            consider()
            current = [line]
        previous = skeleton
    consider()
    return best or None


def duplicate_functions(body: str) -> list[tuple[str, int]]:
    counts = Counter(FUNC.findall(body))
    return sorted(((name, count) for name, count in counts.items() if count >= 2), key=lambda item: -item[1])


def strip_duplicate_scripts(content: str) -> tuple[str, int, list[str]]:
    seen: set[str] = set()
    removed: list[str] = []
    kept_lines: list[str] = []
    for line in content.splitlines(keepends=True):
        newline = ""
        text = line
        if text.endswith("\r\n"):
            text = text[:-2]
            newline = "\r\n"
        elif text.endswith("\n"):
            text = text[:-1]
            newline = "\n"
        match = SCRIPT_LINE.match(text.strip())
        if match and match.group(2) in seen:
            removed.append(match.group(2))
            continue
        if match:
            seen.add(match.group(2))
        kept_lines.append(text + newline)
    return "".join(kept_lines), len(removed), removed


def snippet(lines: list[str]) -> list[str]:
    if len(lines) <= 6:
        return [line[:220] for line in lines]
    return [line[:220] for line in lines[:3]] + ["..."] + [line[:220] for line in lines[-2:]]


def refine(source: Path, destination: Path, report_prefix: str, dropped_handle, kept_handle) -> dict:
    counts: Counter[str] = Counter()
    script_files: Counter[str] = Counter()
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    with source.open() as incoming, temporary.open("w") as outgoing:
        for index, raw in enumerate(incoming, 1):
            record = json.loads(raw)
            messages = record["messages"]
            assistant_index = next(i for i, message in enumerate(messages) if message.get("role") == "assistant")
            content = messages[assistant_index]["content"]
            body = assistant_body(content)
            title = title_of(body)
            runs = bad_runs(body)
            functions = duplicate_functions(body)
            reasons = []
            if runs:
                reasons.append("numbered_run:" + ",".join(sorted({kind for kind, _lines in runs})))
                counts["drop_numbered_run"] += 1
                for kind, _lines in runs:
                    counts[f"run_{kind}"] += 1
            if functions:
                reasons.append("duplicate_function")
                counts["drop_duplicate_function"] += 1
            if reasons:
                longest = max(runs, key=lambda item: len(item[1]))[1] if runs else []
                dropped_handle.write(json.dumps({
                    "split": report_prefix,
                    "line": index,
                    "title": title,
                    "reasons": reasons,
                    "functions": [f"{name}x{count}" for name, count in functions[:6]],
                    "run_lines": len(longest),
                    "run_preview": snippet(longest),
                }, ensure_ascii=False) + "\n")
                counts["dropped"] += 1
                continue
            numbered = kept_numbered_run(body)
            if numbered:
                counts["kept_numbered_catalog"] += 1
                kept_handle.write(json.dumps({
                    "split": report_prefix,
                    "line": index,
                    "title": title,
                    "run_lines": len(numbered),
                    "run_preview": snippet(numbered),
                }, ensure_ascii=False) + "\n")
            edited, removed_count, removed_srcs = strip_duplicate_scripts(content)
            if removed_count:
                counts["pages_script_deduped"] += 1
                counts["script_lines_removed"] += removed_count
                for src in removed_srcs:
                    script_files[src.rsplit("/", 1)[-1]] += 1
                messages[assistant_index]["content"] = edited
                outgoing.write(json.dumps(record, ensure_ascii=False) + "\n")
            else:
                counts["unchanged"] += 1
                outgoing.write(raw if raw.endswith("\n") else raw + "\n")
            counts["kept"] += 1
    temporary.replace(destination)
    return {
        "source": str(source),
        "destination": str(destination),
        "counts": dict(counts),
        "script_files": script_files.most_common(12),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--val", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    out = args.out_dir
    out.mkdir(parents=True, exist_ok=True)
    summary = {"rules": {
        "drop_numbered_run": ">=8 consecutive lines of >=40 chars that differ only by digits, whatever the line is",
        "drop_duplicate_function": "the same function name is defined at least twice",
        "script_dedupe": "keep the first standalone <script src> line for each src",
        "kept": "a digit-only run shorter than 8 lines stays; layout repetition such as repeated divs stays",
    }}
    with (out / "dropped.jsonl").open("w") as dropped, (out / "kept_numbered_runs.jsonl").open("w") as kept:
        summary["train"] = refine(
            args.train, out / args.train.name, "train", dropped, kept
        )
        summary["val"] = refine(
            args.val, out / args.val.name, "val", dropped, kept
        )
    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
