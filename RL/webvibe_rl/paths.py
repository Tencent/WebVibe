"""Locate the workspace and the two directories that describe one site.

A site lives twice on disk. The original synthesis directory
(``curriculum_batch_100k/site_x``) holds the private contract, replay report
and public facts. The hashed directory (``curriculum_batch_100k_hashed/site_x``)
holds what the SFT student saw: prompt, prototypes, renamed assets and the
target HTML that refers to those renamed assets.
"""
from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass
from pathlib import Path

_CANDIDATE_ROOTS = (
    os.environ.get("WEBVIBE_WORKSPACE", ""),
    "/workspace/tencenjiang",
    "/mnt/sn-or-0004/youtu-vl/tencenjiang",
)


def workspace() -> Path:
    for candidate in _CANDIDATE_ROOTS:
        if candidate and Path(candidate, "WebVibe").is_dir():
            return Path(candidate)
    raise FileNotFoundError("cannot find the tencenjiang workspace")


def sft_gen_dir() -> Path:
    return workspace() / "WebVibe" / "SFT_Gen"


def rl_dir() -> Path:
    return workspace() / "WebVibe" / "RL"


def localize(path: str) -> Path:
    """Rewrite a path recorded on another machine onto this workspace."""
    match = re.search(r"/WebVibe/.*$", path)
    if not match:
        return Path(path)
    return workspace() / match.group(0).lstrip("/")


_BATCH_MAP: dict[str, str] | None = None
_BATCH_MAP_PATH = ""


def repair_batch(site_id: str) -> str | None:
    """Batch named in ``WVRL_BATCH_MAP`` (a JSON object of site id to directory).

    Unset, the site keeps its default hashed directory. 1K-1010 sets this so
    the teacher page and resources follow the websearch-repair output.
    """
    global _BATCH_MAP, _BATCH_MAP_PATH
    path = os.environ.get("WVRL_BATCH_MAP", "").strip()
    if not path:
        return None
    if _BATCH_MAP is None or _BATCH_MAP_PATH != path:
        _BATCH_MAP = json.loads(Path(path).read_text(encoding="utf-8"))
        _BATCH_MAP_PATH = path
    value = _BATCH_MAP.get(site_id)
    return str(value) if value else None


@dataclass(frozen=True)
class Site:
    site_id: str
    source_batch: str = "curriculum_batch_100k"
    hashed_batch: str = "curriculum_batch_100k_hashed"

    @property
    def source_dir(self) -> Path:
        return sft_gen_dir() / "output" / self.source_batch / self.site_id

    @property
    def hashed_dir(self) -> Path:
        batch = repair_batch(self.site_id) or self.hashed_batch
        return sft_gen_dir() / "output" / batch / self.site_id

    @property
    def contract_path(self) -> Path:
        return self.source_dir / "contract.json"

    @property
    def teacher_html(self) -> Path:
        return self.hashed_dir / "target" / "index.html"

    @property
    def resources_dir(self) -> Path:
        return self.hashed_dir / "resources"
