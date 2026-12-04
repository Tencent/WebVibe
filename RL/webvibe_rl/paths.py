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

def repo_root() -> Path:
    env = os.environ.get("WEBVIBE_ROOT", "").strip()
    if env:
        return Path(env).expanduser().resolve()
    return Path(__file__).resolve().parents[2]


def workspace() -> Path:
    """Repository root. Kept under the old name for callers."""
    return repo_root()


def data_root() -> Path:
    env = os.environ.get("WEBVIBE_DATA_ROOT", "").strip()
    if not env:
        raise FileNotFoundError("set WEBVIBE_DATA_ROOT to the directory that contains site batches")
    return Path(env).expanduser().resolve()


def sft_gen_dir() -> Path:
    """Historical name for the on-disk site-batch root."""
    return data_root()


def rl_dir() -> Path:
    return repo_root() / "RL"


def localize(path: str) -> Path:
    """Map a path from another checkout onto this one when it points at WebVibe/."""
    text = str(path)
    candidate = Path(text)
    if candidate.exists():
        return candidate
    match = re.search(r"/WebVibe/(.*)$", text)
    if match:
        return repo_root() / match.group(1)
    return candidate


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
        return data_root() / self.source_batch / self.site_id

    @property
    def hashed_dir(self) -> Path:
        batch = repair_batch(self.site_id) or self.hashed_batch
        return data_root() / batch / self.site_id

    @property
    def contract_path(self) -> Path:
        return self.source_dir / "contract.json"

    @property
    def teacher_html(self) -> Path:
        return self.hashed_dir / "target" / "index.html"

    @property
    def resources_dir(self) -> Path:
        return self.hashed_dir / "resources"
