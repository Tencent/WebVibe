"""Deterministic gates for runaway, truncated, blank and invalid-asset pages.

The detector is intentionally feature based. It runs before expensive browser
or VLM scoring and emits stable labels that can drive DPO pair selection.
"""
from __future__ import annotations

import argparse
import html as html_lib
import json
import re
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Iterable


FENCE_RE = re.compile(r"```(?:html)?\s*(.*?)```", re.DOTALL | re.IGNORECASE)
HTML_START_RE = re.compile(r"<!doctype\s+html|<html\b", re.IGNORECASE)
ASSET_LINE_RE = re.compile(r"^([A-Z][\w ]*), in (resources/[^:]+): (.*)$")
ASSET_REF_RE = re.compile(r"resources/(?:images|fonts|videos|audios)/[^\"'<>\s)}]+")
RECORD_RE = re.compile(
    r"\{\s*(?:(?:slug|href|name|title|image|category|price|id)\s*:)",
    re.IGNORECASE,
)
SLUG_RE = re.compile(r"\bslug\s*:", re.IGNORECASE)
MAP_RE = re.compile(r"\.map\s*\(")
SECTION_RE = re.compile(r"<section\b", re.IGNORECASE)
WORD_RE = re.compile(r"\S+")


@dataclass(frozen=True)
class Thresholds:
    record_limit: int = 100
    records_without_map: int = 50
    late_closure_tokens: int = 60_000
    late_closure_records: int = 100


@dataclass
class Detection:
    category: str
    pathological: bool
    reasons: list[str] = field(default_factory=list)
    features: dict[str, Any] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


def extract_document(text: str) -> str:
    """Extract the longest plausible HTML document from a model response."""
    text = (text or "").strip()
    fenced = [item.strip() for item in FENCE_RE.findall(text) if item.strip()]
    candidates = fenced or [text]
    documents = []
    for candidate in candidates:
        candidate = re.sub(r"<!html>", "<html>", candidate, count=1, flags=re.IGNORECASE)
        start = HTML_START_RE.search(candidate)
        documents.append(candidate[start.start():].strip() if start else candidate.strip())
    return max(documents, key=len) if documents else ""


def parse_allowed_assets(prompt: str | None) -> set[str]:
    """Read the exact asset paths listed in a WebVibe user prompt."""
    allowed: set[str] = set()
    for line in (prompt or "").splitlines():
        match = ASSET_LINE_RE.match(line)
        if not match:
            continue
        folder = match.group(2).rstrip("/")
        for name in match.group(3).split(", "):
            name = name.strip()
            if name:
                allowed.add(f"{folder}/{name}")
    return allowed


def _asset_refs(document: str) -> set[str]:
    refs = set()
    for ref in ASSET_REF_RE.findall(document):
        ref = html_lib.unescape(ref).rstrip(".,;:")
        refs.add(ref)
    return refs


def _repeated_12gram_ratio(text: str) -> float:
    words = WORD_RE.findall(text)
    if len(words) < 24:
        return 0.0
    grams = [
        " ".join(words[index : index + 12])
        for index in range(0, len(words) - 11, 12)
    ]
    return round(1.0 - len(set(grams)) / max(len(grams), 1), 4)


def _first_offset(document: str, pattern: re.Pattern[str]) -> int | None:
    match = pattern.search(document)
    return match.start() if match else None


def detect_blank_evidence(workspace: Path) -> bool:
    """Use completed functional-test reasons as a cheap blank-page signal."""
    phrases = (
        "blank",
        "empty element tree",
        "empty accessibility",
        "no elements",
        "never rendered",
    )
    for path in workspace.glob("test_results/workflow_*/test_case_*/result.json"):
        try:
            record = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        reasoning = str(record.get("reasoning") or "").lower()
        if any(phrase in reasoning for phrase in phrases):
            return True
    return False


def detect(
    response: str,
    *,
    prompt: str | None = None,
    finish_reason: str | None = None,
    completion_tokens: int | None = None,
    workspace: Path | None = None,
    blank_evidence: bool = False,
    thresholds: Thresholds | None = None,
) -> Detection:
    """Classify one response into a DPO-oriented error category."""
    limits = thresholds or Thresholds()
    document = extract_document(response)
    lower = document.lower()
    complete = "</html>" in lower
    slugs = len(SLUG_RE.findall(document))
    object_records = len(RECORD_RE.findall(document))
    # Slug records are a high-precision signal for generated catalogs. The
    # broader object count is retained as context, but nested config objects
    # make it too noisy for a hard gate.
    records = slugs
    maps = len(MAP_RE.findall(document))
    sections = len(SECTION_RE.findall(document))
    first_map = _first_offset(document, MAP_RE)
    first_section = _first_offset(document, SECTION_RE)
    render_starts = [offset for offset in (first_map, first_section) if offset is not None]
    first_render = min(render_starts) if render_starts else None

    allowed = parse_allowed_assets(prompt)
    refs = _asset_refs(document)
    invalid_refs = sorted(refs - allowed) if allowed else []
    missing_refs = []
    if workspace is not None:
        missing_refs = sorted(
            ref for ref in refs if ref in allowed and not (workspace / ref).is_file()
        )

    lines = [line.strip() for line in response.splitlines() if line.strip()]
    unique_ratio = round(len(set(lines)) / max(len(lines), 1), 4)
    features = {
        "response_chars": len(response),
        "html_chars": len(document),
        "complete_html": complete,
        "finish_reason": finish_reason,
        "completion_tokens": completion_tokens,
        "record_count": records,
        "slug_count": slugs,
        "object_record_count": object_records,
        "map_count": maps,
        "section_count": sections,
        "first_map_char": first_map,
        "first_section_char": first_section,
        "first_render_char": first_render,
        "line_count": len(lines),
        "line_unique_ratio": unique_ratio,
        "repeated_12gram_ratio": _repeated_12gram_ratio(response),
        "asset_ref_count": len(refs),
        "invalid_asset_refs": invalid_refs[:20],
        "invalid_asset_count": len(invalid_refs),
        "missing_asset_refs": missing_refs[:20],
        "missing_asset_count": len(missing_refs),
        "blank_evidence": bool(blank_evidence),
    }

    reasons: list[str] = []
    if finish_reason == "length":
        reasons.append("finish_reason_length")
    if not complete:
        reasons.append("incomplete_html")
    if records >= limits.record_limit:
        reasons.append("record_limit_exceeded")
    if records >= limits.records_without_map and maps == 0:
        reasons.append("records_without_map")
    if records >= limits.records_without_map and first_render is None:
        reasons.append("records_before_rendering")
    if (
        complete
        and (completion_tokens or 0) >= limits.late_closure_tokens
        and records >= limits.late_closure_records
    ):
        reasons.append("late_closure_with_large_array")
    if invalid_refs:
        reasons.append("invalid_asset_refs")
    if missing_refs:
        reasons.append("missing_asset_files")
    if blank_evidence:
        reasons.append("blank_runtime")

    truncated = finish_reason == "length" or not complete
    runaway = records >= limits.record_limit or (
        records >= limits.records_without_map and (maps == 0 or first_render is None)
    )
    if blank_evidence:
        category = "blank_runtime"
    elif truncated and runaway:
        category = "truncated_runaway_array"
    elif truncated:
        category = "truncated_other"
    elif "late_closure_with_large_array" in reasons or runaway:
        category = "complete_runaway_array"
    elif invalid_refs or missing_refs:
        category = "invalid_asset"
    else:
        category = "ok"

    return Detection(
        category=category,
        pathological=category != "ok",
        reasons=reasons,
        features=features,
    )


def iter_generation_results(root: Path) -> Iterable[tuple[str, Path, dict[str, Any]]]:
    for path in sorted(root.glob("*/generation.json")):
        try:
            record = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        yield path.parent.name, path.parent, record


def scan_generation_root(
    generation_root: Path,
    dataset_root: Path,
    *,
    input_variant: str = "webvibe_input_trainnames_sq8",
    thresholds: Thresholds | None = None,
) -> list[dict[str, Any]]:
    output = []
    for task, directory, generation in iter_generation_results(generation_root):
        response_path = directory / ".direct_raw_response.txt"
        if not response_path.is_file():
            response_path = directory / "index.html"
        if not response_path.is_file():
            continue
        input_path = dataset_root / task / input_variant / "input.json"
        prompt = None
        if input_path.is_file():
            try:
                prompt = json.loads(input_path.read_text(encoding="utf-8")).get("text")
            except (OSError, json.JSONDecodeError):
                pass
        usage = generation.get("usage") or {}
        result = detect(
            response_path.read_text(encoding="utf-8", errors="replace"),
            prompt=prompt,
            finish_reason=generation.get("finish_reason"),
            completion_tokens=usage.get("completion_tokens"),
            workspace=directory,
            blank_evidence=detect_blank_evidence(directory),
            thresholds=thresholds,
        )
        output.append({
            "task": task,
            "response": str(response_path),
            "generation_ok": generation.get("ok") is True,
            **result.as_dict(),
        })
    return output


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--generation-root", type=Path, required=True)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--input-variant", default="webvibe_input_trainnames_sq8")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--record-limit", type=int, default=100)
    parser.add_argument("--records-without-map", type=int, default=50)
    parser.add_argument("--late-closure-tokens", type=int, default=60_000)
    args = parser.parse_args(argv)

    thresholds = Thresholds(
        record_limit=args.record_limit,
        records_without_map=args.records_without_map,
        late_closure_tokens=args.late_closure_tokens,
    )
    rows = scan_generation_root(
        args.generation_root,
        args.dataset_root,
        input_variant=args.input_variant,
        thresholds=thresholds,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as sink:
        for row in rows:
            sink.write(json.dumps(row, ensure_ascii=False) + "\n")

    categories = Counter(row["category"] for row in rows)
    reasons = Counter(reason for row in rows for reason in row["reasons"])
    summary = {
        "rows": len(rows),
        "pathological": sum(bool(row["pathological"]) for row in rows),
        "categories": dict(sorted(categories.items())),
        "reasons": dict(sorted(reasons.items())),
    }
    summary_path = args.out.with_suffix(".summary.json")
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
