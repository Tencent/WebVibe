"""Build one trainer JSONL record from a packed sft/ directory."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def training_record(sample_dir: Path) -> dict[str, Any]:
    """Read meta.json plus the files it names. Does not render or call a model.

    Raises FileNotFoundError when the HTML target or a listed image/video is missing.
    """
    sample_dir = Path(sample_dir)
    meta_path = sample_dir / "meta.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    prompt = (sample_dir / "prompt.txt").read_text(encoding="utf-8").rstrip()
    html_path = sample_dir / "target" / "index.html"
    if not html_path.is_file():
        raise FileNotFoundError(html_path)
    html = html_path.read_text(encoding="utf-8").rstrip()

    images: list[str] = []
    screenshot_count = 0
    collage_count = 0
    for item in (meta.get("input") or {}).get("multimodal_images") or []:
        rel = str(item.get("file") or "")
        path = (sample_dir / rel).resolve()
        if not rel or not path.is_file():
            raise FileNotFoundError(sample_dir / rel)
        images.append(str(path))
        if item.get("role") == "asset_contact_sheet":
            collage_count += 1
        else:
            screenshot_count += 1
    if collage_count > 1:
        raise ValueError(f"{sample_dir} has {collage_count} asset sheets")
    roles = [item.get("role") for item in (meta.get("input") or {}).get("multimodal_images") or []]
    if collage_count and roles[-1] != "asset_contact_sheet":
        raise ValueError(f"{sample_dir} asset sheet is not the last image")

    videos: list[str] = []
    video_rel = (meta.get("input") or {}).get("video")
    if video_rel:
        video_path = (sample_dir / str(video_rel)).resolve()
        if not video_path.is_file():
            raise FileNotFoundError(video_path)
        videos.append(str(video_path))

    shots = "image 1 is a page screenshot" if screenshot_count == 1 else (
        f"images 1-{screenshot_count} are page screenshots"
    )
    if collage_count:
        order = (
            f"The following {len(images)} images are provided in this exact order: "
            f"{shots}, and image {len(images)} is the asset contact sheet. "
            "Each tile in the asset contact sheet is labeled with the exact relative path "
            "to use for that asset in the HTML."
        )
    else:
        order = (
            f"The following {len(images)} images are provided in this exact order: "
            f"{shots}. No asset contact sheet is provided."
        )
    visual = [
        prompt,
        "",
        "## Visual inputs",
        "",
        order,
        *["<image>" for _ in images],
    ]
    if videos:
        visual.append("<video>")
    user = "\n".join(visual).rstrip() + "\n"
    if user.count("<image>") != len(images) or user.count("<video>") != len(videos):
        raise ValueError(f"{sample_dir} placeholder count does not match media files")

    site_id = str(meta.get("site_id") or sample_dir.parent.name)
    return {
        "id": site_id,
        "messages": [
            {"role": "user", "content": user},
            {"role": "assistant", "content": f"```html\n{html}\n```\n"},
        ],
        "images": images,
        "videos": videos,
        "metadata": {
            "site_id": site_id,
            "screenshot_count": screenshot_count,
            "collage_count": collage_count,
        },
    }
