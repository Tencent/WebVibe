"""Interactive self-distillation context (e1-3).

The reward stays the e1 page score. What this adds is a privileged trace the
same actor rereads while scoring the student's own response tokens: every
step's expected text change against the change that actually happened, the
code-blame weights, and (when ``WVRL_SDPO_IMAGES`` > 0) a transition picture
of the worst steps. The picture is one 2×2 shot — teacher before/after on
top, student before/after below — so the teacher forward gains one image,
not four.

The response tokens themselves are never re-encoded. e1-3 splices an extra
user turn in front of the assistant header. e1-4 appends the student renders
and the trace to that same user turn, before its closing marker.
"""
from __future__ import annotations

import os
import re
import time
import uuid
from pathlib import Path
from typing import Any, Callable

ASSISTANT_HEADER = "<|im_start|>assistant\n"
USER_OPEN = "<|im_start|>user\n"
USER_CLOSE = "<|im_end|>\n"
_CELL = (480, 270)


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name)
    return default if raw is None or raw == "" else int(raw)


def cache_dir() -> Path:
    raw = os.environ.get("WVRL_SDPO_CACHE")
    if raw:
        return Path(raw)
    from .paths import rl_dir

    return rl_dir() / "work" / "sdpo_cache"


def cleanup(max_age_s: float = 86400) -> None:
    """Drop transition shots left behind by an interrupted run."""
    root = cache_dir()
    if not root.is_dir():
        return
    cutoff = time.time() - max_age_s
    for path in root.glob("*.jpg"):
        try:
            if path.stat().st_mtime < cutoff:
                path.unlink()
        except OSError:
            pass


def _clip(text: str, limit: int = 80) -> str:
    text = " ".join((text or "").split())
    if len(text) <= limit:
        return text
    return text[: limit - 1] + "…"


def _body(text: str | None) -> list[str]:
    return [line.strip() for line in (text or "").splitlines() if line.strip()]


def _delta(before: str | None, after: str | None, limit: int = 3) -> tuple[list[str], list[str]]:
    old, new = _body(before), _body(after)
    kept = set(old)
    added = [_clip(line) for line in new if line not in kept][:limit]
    gone = set(new)
    removed = [_clip(line) for line in old if line not in gone][:limit]
    return added, removed


def _state_text(item: dict | None) -> str:
    if not item:
        return ""
    state = item.get("state")
    if isinstance(state, dict):
        return state.get("text") or ""
    return item.get("text") or ""


def render(contract: dict, result: dict, regions: list[dict] | None = None) -> str:
    """Privileged text for one rollout. Empty when there is nothing to say."""
    if not result.get("gate"):
        lines = ["The student's page did not render."]
        lines += [f"- {reason}" for reason in result.get("gate_reasons") or []]
        return "\n".join(lines)
    by_region = {row.get("id"): row for row in regions or []}
    steps = result.get("steps") or []
    teacher_steps = contract.get("steps") or []
    lines = [
        "Privileged interaction trace. The student did not see this.",
        "For each step: what the reference page changed, then what the student's page changed.",
    ]
    previous_teacher = _state_text(contract.get("s0"))
    previous_student = _state_text(result.get("s0"))
    for index, step in enumerate(steps):
        teacher = teacher_steps[index] if index < len(teacher_steps) else {}
        intent = step.get("intent") or teacher.get("intent") or step.get("id") or f"step {index + 1}"
        lines.append("")
        status = "passed" if step.get("passed") else "failed"
        lines.append(f"Step {index + 1}: {intent} ({status})")
        for failure in (step.get("failures") or [])[:2]:
            lines.append(f"failure: {_clip(failure, 180)}")
        for error in (step.get("runtime_errors") or [])[:1]:
            lines.append(f"runtime: {_clip(error, 180)}")
        region = by_region.get(step.get("id")) or {}
        if region.get("reached"):
            lines.append(f"region visual: {float(region['score']):.2f}")
        elif region.get("skip"):
            lines.append(f"region: {region['skip']}")
        expected_add, expected_del = _delta(previous_teacher, _state_text(teacher))
        observed_add, observed_del = _delta(previous_student, _state_text(step))
        lines.append("expected added: " + ("; ".join(expected_add) or "(nothing)"))
        lines.append("observed added: " + ("; ".join(observed_add) or "(nothing)"))
        if expected_del or observed_del:
            lines.append("expected removed: " + ("; ".join(expected_del) or "(nothing)"))
            lines.append("observed removed: " + ("; ".join(observed_del) or "(nothing)"))
        previous_teacher = _state_text(teacher)
        previous_student = _state_text(step)
    text = "\n".join(lines)
    limit = _env_int("WVRL_SDPO_CHARS", 8000)
    if limit > 0 and len(text) > limit:
        text = text[:limit] + "\n…"
    return text


def _enabled(name: str) -> bool:
    return os.environ.get(name, "") not in ("", "0", "false")


def focus_responsibility(token_lines: list[int], owned: dict[int, float], window: int) -> list[float]:
    """1 on a blamed line, a small weight on the surrounding lines, 0 elsewhere.

    The small weight keeps the window inside the KL and leaves its multiplier
    near 1, so only the blamed lines get the ``alpha`` upweight.
    """
    if window < 0:
        raise ValueError("window must be >= 0")
    blamed = {line for line, value in owned.items() if value > 0}
    near: set[int] = set()
    for line in blamed:
        near.update(range(line - window, line + window + 1))
    values = []
    for line in token_lines:
        if line in blamed:
            values.append(1.0)
        elif line in near:
            values.append(1e-3)
        else:
            values.append(0.0)
    return values


def failed_steps(report: str) -> str:
    """The rendered trace with passed steps dropped. Empty when every step passed.

    A gate failure has no step blocks and is returned unchanged.
    """
    if not report.startswith("Privileged interaction trace."):
        return report
    blocks = report.split("\n\n")
    header, rest = blocks[0], blocks[1:]
    kept = [block for block in rest if block.startswith("Step ") and block.split("\n", 1)[0].endswith("(failed)")]
    if not kept:
        return ""
    notes = [block for block in rest if block.startswith("Transition images follow")]
    return "\n\n".join([header, *kept, *notes])


# Babel prints the broken source after ">". The line number in that message is
# the script's own line, not a line of the response, so only the source text is used.
_SYNTAX_SNIPPET = re.compile(r"^>\s*\d+\s*\|[ \t]?(.*)$", re.M)
# The first user frame of a blank-page TypeError. react-dom frames are URLs, not <anonymous>.
_ANON_FRAME = re.compile(r"\bat\s+([A-Za-z_$][\w$]*)\s+\(<anonymous>:")


def runtime_blame(text: str, report: str) -> dict[int, float]:
    """0-based response lines a gate-failure error actually names.

    A syntax error contributes the single source line quoted by Babel, and only
    when that line occurs once. A TypeError contributes the component named in
    ``at Name (<anonymous>:...)``, the same block the step-blame path would
    credit. Empty for interaction traces and for blank pages that name nothing:
    those must not be distilled, or their ~20k tokens drown the located rows.
    """
    if not text or not report or report.startswith("Privileged interaction trace."):
        return {}
    owned: dict[int, float] = {}
    lines = text.splitlines()
    for snippet in _SYNTAX_SNIPPET.findall(report):
        snippet = snippet.strip()
        if len(snippet) < 8:
            continue
        hits = [index for index, line in enumerate(lines) if snippet in line]
        if len(hits) == 1:
            owned[hits[0]] = 1.0
    names = list(dict.fromkeys(_ANON_FRAME.findall(report)))
    if names:
        from .blame import Source

        source = Source(text)
        cap = _env_int("WVRL_BLAME_OWNER_LINES", 150)
        for name in names:
            block = source.block(name)
            if not block or len(block) > cap:
                continue
            for line in block:
                owned[line] = max(owned.get(line, 0.0), 1.0)
    return owned


def row_is_distilled(report: str, response_text: str, credit_spec: str, *,
                     fail_only: bool, focus: bool) -> bool:
    """Whether this rollout gets a teacher forward under the current flags."""
    body = failed_steps(report) if fail_only else report
    if not body:
        return False
    if not focus:
        return True
    from .credit import decode_responsibility

    if decode_responsibility(credit_spec or ""):
        return True
    return bool(runtime_blame(response_text, report))


def _existing(path: str | Path | None) -> Path | None:
    if not path:
        return None
    file = Path(path)
    return file if file.is_file() else None


def _teacher_shot(contract_dir: Path, contract: dict, index: int) -> Path | None:
    ref = contract["s0"]["shot"] if index == 0 else contract["steps"][index - 1].get("shot")
    direct = _existing(ref)
    if direct is not None:
        return direct
    return _existing(contract_dir / ref) if ref else None


def _student_shot(result: dict, index: int) -> Path | None:
    item = result.get("s0") if index == 0 else (result.get("steps") or [None])[index - 1]
    if not isinstance(item, dict):
        return None
    return _existing(item.get("shot"))


def _cell(path: Path | None, label: str):
    from PIL import Image, ImageDraw

    if path is None:
        image = Image.new("RGB", _CELL, (32, 32, 32))
    else:
        with Image.open(path) as source:
            image = source.convert("RGB").resize(_CELL)
    draw = ImageDraw.Draw(image)
    draw.rectangle((0, 0, _CELL[0], 18), fill=(0, 0, 0))
    draw.text((4, 2), label, fill=(255, 255, 255))
    return image


def _montage(paths: list[Path | None], labels: list[str], dest: Path) -> None:
    from PIL import Image

    cells = [_cell(path, label) for path, label in zip(paths, labels)]
    width, height = _CELL
    canvas = Image.new("RGB", (width * 2, height * 2), (0, 0, 0))
    for index, cell in enumerate(cells):
        canvas.paste(cell, ((index % 2) * width, (index // 2) * height))
    dest.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(dest, format="JPEG", quality=85)


def _worst(steps: list[dict], regions: list[dict]) -> list[int]:
    score = {row.get("id"): float(row["score"]) for row in regions if row.get("reached")}
    order = sorted(
        range(len(steps)),
        key=lambda index: (bool(steps[index].get("passed")), score.get(steps[index].get("id"), 1.0)),
    )
    return order


def transition_images(contract: dict, contract_dir: Path, result: dict, regions: list[dict],
                      budget: int, cache: Path) -> list[str]:
    """One montage per selected step, worst first. Missing shots are skipped."""
    if budget <= 0 or not result.get("gate"):
        return []
    labels = ["teacher before", "teacher after", "student before", "student after"]
    saved = []
    for index in _worst(result.get("steps") or [], regions):
        if len(saved) >= budget:
            break
        after = index + 1
        shots = [
            _teacher_shot(contract_dir, contract, index),
            _teacher_shot(contract_dir, contract, after),
            _student_shot(result, index),
            _student_shot(result, after),
        ]
        if shots[1] is None or shots[3] is None:
            continue
        dest = cache / f"{uuid.uuid4().hex}.jpg"
        try:
            _montage(shots, labels, dest)
        except (OSError, ValueError):
            continue
        saved.append(str(dest))
    return saved


def reference_pages(contract_dir: Path) -> list[str]:
    """Page names in reference-screenshot order. The contact sheet is not a page."""
    from .paths import Site

    proto = Site(contract_dir.name).hashed_dir / "prototypes"
    names = []
    if not proto.is_dir():
        return names
    for path in sorted(proto.iterdir()):
        if path.suffix.lower() not in {".png", ".jpg", ".jpeg", ".webp"}:
            continue
        if "contact" in path.stem:
            continue
        names.append(path.stem.split("_", 1)[1] if "_" in path.stem else path.stem)
    return names


def blank_jpeg(cache: Path | None = None) -> str:
    dest = (cache or cache_dir()) / "_blank.jpg"
    if not dest.is_file():
        from PIL import Image

        dest.parent.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (32, 32), (255, 255, 255)).save(dest, format="JPEG", quality=80)
    return str(dest)


def aligned_student_shots(contract_dir: Path, result: dict, cache: Path) -> tuple[list[str], list[str]]:
    """Student renders in reference-page order. An unreached page is a white image."""
    import shutil

    names = reference_pages(contract_dir)
    if not names or not result.get("gate"):
        return names, []
    by_route: dict[str, str] = {}
    s0 = result.get("s0") or {}
    if s0.get("shot"):
        by_route["home"] = str(s0["shot"])
    for step in result.get("steps") or []:
        route = str((step.get("state") or {}).get("hash") or "")
        name = route.rstrip("/").split("/")[-1] or "home"
        shot = step.get("shot")
        if name not in by_route and shot:
            by_route[name] = str(shot)
    blank = blank_jpeg(cache)
    saved = []
    for name in names:
        src = by_route.get(name)
        if not src or not Path(src).is_file():
            saved.append(blank)
            continue
        dest = cache / f"{uuid.uuid4().hex}.jpg"
        shutil.copyfile(src, dest)
        saved.append(str(dest))
    return names, saved


def payload(contract: dict, contract_dir: Path, result: dict, regions: list[dict] | None = None, *,
            budget: int | None = None, cache: Path | None = None) -> dict[str, Any]:
    regions = list(regions or [])
    store = cache or cache_dir()
    report = render(contract, result, regions)
    if _enabled("WVRL_SDPO_SHOTS"):
        pages, images = aligned_student_shots(contract_dir, result, store) if report else ([], [])
        return {"report": report, "images": images, "pages": pages}
    if budget is None:
        budget = _env_int("WVRL_SDPO_IMAGES", 1)
    images = transition_images(
        contract, contract_dir, result, regions, budget, store,
    ) if report else []
    if images:
        note = [
            "",
            "Transition images follow, one per step, worst first.",
            "Each image is a 2×2: teacher before | teacher after / student before | student after.",
        ]
        for index in _worst(result.get("steps") or [], regions)[: len(images)]:
            step = result["steps"][index]
            note.append(f"Image: {step.get('intent') or step.get('id')}")
        report = report + "\n" + "\n".join(note)
    return {"report": report, "images": images, "pages": []}


def rfind_suffix(prompt_ids: list[int], suffix_ids: list[int]) -> int:
    """Start index of the last ``suffix_ids`` match, or -1."""
    width = len(suffix_ids)
    if width == 0 or width > len(prompt_ids):
        return -1
    last = -1
    for start in range(len(prompt_ids) - width + 1):
        if prompt_ids[start:start + width] == suffix_ids:
            last = start
    return last


def build_prefix(prompt_ids: list[int], suffix_ids: list[int], turn_ids: list[int]) -> tuple[list[int], int] | None:
    """Insert ``turn_ids`` immediately before the assistant header.

    Returns ``(prefix, head_len)``. ``head_len`` is the number of original
    prompt tokens whose positions are copied; everything after that is new
    text and gets fresh positions. None when the header is missing or the
    turn is empty.
    """
    if not turn_ids:
        return None
    head = rfind_suffix(prompt_ids, suffix_ids)
    if head < 0:
        return None
    return prompt_ids[:head] + list(turn_ids) + prompt_ids[head:], head


def _fit_text(tokenizer, text: str, max_tokens: int) -> list[int]:
    turn = USER_OPEN + text + USER_CLOSE
    ids = list(tokenizer.encode(turn, add_special_tokens=False))
    if len(ids) <= max_tokens:
        return ids
    keep = max(0, int(len(text) * max_tokens / max(len(ids), 1)) - 16)
    ids = list(tokenizer.encode(USER_OPEN + text[:keep] + USER_CLOSE, add_special_tokens=False))
    return ids[:max_tokens]


def encode_turn(tokenizer, processor, text: str, images: list[str], max_tokens: int,
                min_pixels: int | None, max_pixels: int | None) -> tuple[list[int], dict | None]:
    """Token ids of one extra user turn, plus pixel tensors when images fit."""
    for token in ("<|image_pad|>", "<|vision_start|>", "<|vision_end|>"):
        text = text.replace(token, "")
    paths = [path for path in images if path and Path(path).is_file()]
    if paths and processor is not None:
        try:
            ids, extra = _encode_images(processor, text, paths, min_pixels, max_pixels)
        except (OSError, ValueError, RuntimeError):
            ids, extra = [], None
        if ids and len(ids) <= max_tokens:
            return ids, extra
    return _fit_text(tokenizer, text, max_tokens), None


def _encode_images(processor, text: str, paths: list[str], min_pixels, max_pixels):
    from verl.utils.dataset import process_image

    lines = [text, ""]
    for index in range(len(paths)):
        lines.append(
            f"Transition image {index + 1}: top teacher before/after, bottom student before/after."
        )
        lines.append("<|vision_start|><|image_pad|><|vision_end|>")
    turn = USER_OPEN + "\n".join(lines) + USER_CLOSE
    pictures = [process_image(path, min_pixels, max_pixels) for path in paths]
    output = processor(pictures, [turn], add_special_tokens=False, return_tensors="pt")
    ids = output["input_ids"][0].tolist()
    extra = {key: output[key] for key in ("pixel_values", "image_grid_thw") if key in output}
    return ids, extra or None


def encode_aligned(processor, report: str, pages: list[str], paths: list[str],
                   min_pixels, max_pixels) -> tuple[list[int], dict | None]:
    """Student page screenshots, in reference order, then the interaction trace.

    The ids are the privileged text only. They are inserted before the original
    user turn closes, so they are not a second user message.
    """
    from verl.utils.dataset import process_image

    for token in ("<|image_pad|>", "<|vision_start|>", "<|vision_end|>"):
        report = report.replace(token, "")
    lines = ["Student renders of the reference page screenshots, in the same order."]
    for index, name in enumerate(pages):
        lines.append(
            f"Image {index + 1} is the student's render of reference page screenshot {index + 1} ({name}). "
            "A white image means that page was not reached."
        )
        lines.append("<|vision_start|><|image_pad|><|vision_end|>")
    lines.extend(["", report])
    pictures = [process_image(path, min_pixels, max_pixels) for path in paths]
    output = processor(pictures, ["\n" + "\n".join(lines) + "\n"], add_special_tokens=False, return_tensors="pt")
    ids = output["input_ids"][0].tolist()
    extra = {key: output[key] for key in ("pixel_values", "image_grid_thw") if key in output}
    return ids, extra or None


def _fit_plain(tokenizer, text: str, max_tokens: int) -> list[int]:
    ids = list(tokenizer.encode(text, add_special_tokens=False))
    if max_tokens and len(ids) > max_tokens:
        return ids[:max_tokens]
    return ids


def make_filler(processor, min_pixels, max_pixels) -> dict | None:
    """One image-bearing sequence every rank can forward when a row has no teacher.

    The result is discarded. It exists so a padding forward still enters the
    vision tower, matching ranks that really do have a teacher image.
    """
    import torch

    try:
        ids, extra = _encode_images(processor, "Blank.", [blank_jpeg()], min_pixels, max_pixels)
    except (OSError, ValueError, RuntimeError):
        return None
    if not ids or not extra:
        return None
    ids_t = torch.tensor([ids], dtype=torch.long)
    return {
        "input_ids": ids_t,
        "attention_mask": torch.ones_like(ids_t),
        "position_ids": torch.arange(ids_t.size(1)).view(1, -1),
        "responses": ids_t[:, -1:],
        "multi_modal_inputs": [extra],
    }


def _real_prompt(input_ids, attention_mask, prompt_len: int, row: int) -> list[int]:
    mask = attention_mask[row, :prompt_len].bool()
    return input_ids[row, :prompt_len][mask].detach().cpu().tolist()


def attach_batch(data, tokenizer, processor) -> None:
    """Add teacher-turn tokens and per-token blame to the local actor batch.

    No-op without ``wv_sdpo``, so a batch that never asked for distillation
    keeps the original update path.
    """
    import torch

    from . import credit
    from .hooks import _token_lines

    reports = data.non_tensor_batch.get("wv_sdpo")
    if reports is None:
        return
    import numpy as np

    count = len(data)
    images = data.non_tensor_batch.get("wv_sdpo_images")
    specs = data.non_tensor_batch.get("wv_credit")
    responses = data.batch["responses"]
    mask = data.batch["response_mask"]
    input_ids = data.batch["input_ids"]
    attention = data.batch["attention_mask"]
    prompt_len = input_ids.size(1) - responses.size(1)
    suffix = list(tokenizer.encode(ASSISTANT_HEADER, add_special_tokens=False))
    raw_cap = os.environ.get("WVRL_SDPO_MAX_TOKENS")
    max_len = _env_int("WVRL_SDPO_MAX_LEN", 48000)
    min_pixels = data.meta_info.get("image_min_pixels")
    max_pixels = data.meta_info.get("image_max_pixels")
    fail_only = _enabled("WVRL_SDPO_FAIL_ONLY")
    focus = _enabled("WVRL_SDPO_FOCUS")
    shots = _enabled("WVRL_SDPO_SHOTS")
    window = _env_int("WVRL_SDPO_WINDOW", 2)
    page_rows = data.non_tensor_batch.get("wv_sdpo_pages")
    resp = torch.zeros(count, responses.size(1), dtype=torch.float32)
    prefixes: list[list[int] | None] = []
    heads: list[int] = []
    extras: list[dict | None] = []
    for row in range(count):
        report = str(reports[row] or "")
        body = failed_steps(report) if fail_only else report
        valid = int(mask[row].sum().item())
        prompt = _real_prompt(input_ids, attention, prompt_len, row)
        room = max_len - len(prompt) - valid
        prefix = None
        head = -1
        extra = None
        if raw_cap in (None, ""):
            max_tokens = 2048
        elif int(raw_cap) <= 0:
            max_tokens = room
        else:
            max_tokens = min(int(raw_cap), room)
        if body and room >= 32 and suffix:
            raw_images = []
            if images is not None and images[row] and (shots or _env_int("WVRL_SDPO_IMAGES", 1) > 0):
                import json
                try:
                    raw_images = list(json.loads(str(images[row])))
                except (TypeError, ValueError):
                    raw_images = []
            if shots and raw_images and processor is not None:
                import json
                try:
                    page_names = json.loads(str(page_rows[row])) if page_rows is not None else []
                except (TypeError, ValueError):
                    page_names = []
                if len(page_names) != len(raw_images):
                    page_names = [str(index + 1) for index in range(len(raw_images))]
                try:
                    turn, extra = encode_aligned(
                        processor, body, list(page_names), raw_images, min_pixels, max_pixels,
                    )
                except (OSError, ValueError, RuntimeError):
                    turn, extra = _fit_plain(tokenizer, "\n" + body, max_tokens), None
                if max_tokens and len(turn) > max_tokens:
                    turn, extra = _fit_plain(tokenizer, "\n" + body, max_tokens), None
            elif shots:
                turn, extra = _fit_plain(tokenizer, "\n" + body, max_tokens), None
            else:
                turn, extra = encode_turn(
                    tokenizer, processor, body, raw_images, max_tokens, min_pixels, max_pixels,
                )
            splice = suffix
            if shots:
                # Stay inside the original user turn, in front of its close.
                splice = list(tokenizer.encode(USER_CLOSE + ASSISTANT_HEADER, add_special_tokens=False))
            built = build_prefix(prompt, splice, turn)
            if built is not None and len(built[0]) + valid <= max_len:
                prefix, head = built
            else:
                extra = None
        prefixes.append(prefix)
        heads.append(head)
        extras.append(extra)
        if prefix is None or valid < 1:
            continue
        ids = responses[row, :valid].detach().cpu().tolist()
        text = tokenizer.decode(ids, skip_special_tokens=True)
        owned = credit.decode_responsibility(str(specs[row] if specs is not None else ""))
        if focus and not owned:
            # Gate failures carry no step blame. Use the runtime error's own
            # line when it names one; otherwise drop the row. A full-response
            # KL is ~20k tokens and drowns the rows that do have a location.
            owned = runtime_blame(text, report)
        if focus and not owned:
            prefixes[-1] = None
            heads[-1] = -1
            extras[-1] = None
            continue
        lines = _token_lines(tokenizer, text, ids)
        if lines is None:
            if focus:
                prefixes[-1] = None
                heads[-1] = -1
                extras[-1] = None
            continue
        if focus:
            values = focus_responsibility(lines, owned, window)
        else:
            values = credit.responsibility_per_token(lines, owned)
        if len(values) != valid:
            if focus:
                prefixes[-1] = None
                heads[-1] = -1
                extras[-1] = None
            continue
        if focus and not any(value > 0 for value in values):
            prefixes[-1] = None
            heads[-1] = -1
            extras[-1] = None
            continue
        resp[row, :valid] = torch.tensor(values, dtype=torch.float32)
    data.batch["sdpo_resp"] = resp
    data.non_tensor_batch["sdpo_prefix"] = np.array(prefixes, dtype=object)
    data.non_tensor_batch["sdpo_head"] = np.array(heads, dtype=object)
    data.non_tensor_batch["sdpo_extra"] = np.array(extras, dtype=object)
    if processor is not None and shots:
        filler = make_filler(processor, min_pixels, max_pixels)
        if filler is not None:
            data.non_tensor_batch["sdpo_filler"] = np.array([filler] * count, dtype=object)


def _label_chunk(linear: Callable, hidden, labels, temperature: float):
    from verl.utils.torch_functional import log_probs_from_logits

    return log_probs_from_logits(linear(hidden) / temperature, labels)


def _kl_chunk(linear: Callable, sample, teacher, temperature: float, labels=None, old=None, is_clip: float = 0.0):
    import torch

    logits = linear(sample).float() / temperature
    with torch.no_grad():
        teacher_log = torch.log_softmax(linear(teacher).float() / temperature, dim=-1)
    student_log = torch.log_softmax(logits, dim=-1)
    kl = (student_log.exp() * (student_log - teacher_log)).sum(dim=-1)
    if labels is not None and old is not None and is_clip > 0:
        token_lp = student_log.gather(-1, labels.long().view(-1, 1))[:, 0]
        ratio = (token_lp - old.float()).exp().detach().clamp(max=float(is_clip))
        kl = kl * ratio.to(kl.dtype)
    return kl


def _recomputed(fn: Callable, *args):
    """Run ``fn`` without keeping its vocab-sized intermediates for backward.

    A 28k-token response times a 248k vocab is ~28 GB per saved float32
    tensor, so the chunks must be recomputed in backward rather than stored.
    """
    import torch
    from torch.utils.checkpoint import checkpoint

    if not torch.is_grad_enabled():
        return fn(*args)
    return checkpoint(fn, *args, use_reentrant=False)


def _sync_call_budget(local_calls: int) -> int:
    """Return one collective-call count for every active data-parallel rank.

    The SDPO branch is selected per row on the driver and then distributed to
    ranks. Without padding, a rank with no selected teacher performs fewer LM
    head gathers than its peers. ZeRO then sees different collective sequences
    in backward and can deadlock in reduce-scatter.
    """
    import os

    if os.environ.get("WVRL_SDPO_SYNC_COLLECTIVES", "1") in ("", "0", "false", "off"):
        return int(local_calls)
    try:
        import torch
        import torch.distributed as dist
    except ImportError:
        return int(local_calls)
    if not dist.is_available() or not dist.is_initialized() or dist.get_world_size() <= 1:
        return int(local_calls)
    backend = str(dist.get_backend()).lower()
    if "nccl" in backend:
        device = torch.device("cuda", torch.cuda.current_device())
    else:
        device = torch.device("cpu")
    total = torch.tensor([int(local_calls)], dtype=torch.long, device=device)
    dist.all_reduce(total, op=dist.ReduceOp.MAX)
    return max(int(local_calls), int(total.item()))


def _dummy_chunk(sample, chunk: int):
    """A local tensor used only to keep a zero-weight LM-head call in the graph."""
    import torch

    size = min(int(chunk), int(sample.shape[0]))
    if size > 0:
        return sample[:size]
    return sample.new_zeros((1, *sample.shape[1:]), requires_grad=True)


def chunked_log_probs(linear: Callable, hidden, labels, temperature: float, chunk: int, mask):
    """Label log-probs of ``hidden``, one chunk of rows at a time. ``(bs, R)``."""
    import torch

    if chunk <= 0:
        raise ValueError("chunk must be positive")
    batch, length, _hidden = hidden.shape
    flat_hidden = hidden.reshape(batch * length, -1)
    flat_labels = labels.reshape(batch * length)
    valid = mask.reshape(batch * length).bool()
    index = valid.nonzero(as_tuple=False).squeeze(-1)
    local_calls = (int(index.numel()) + chunk - 1) // chunk
    call_budget = _sync_call_budget(local_calls)
    parts = []
    for start in range(0, int(index.numel()), chunk):
        chosen = index[start:start + chunk]
        parts.append(_recomputed(_label_chunk, linear, flat_hidden[chosen], flat_labels[chosen], temperature))
    dummy_anchor = flat_hidden.new_zeros(())
    dummy_hidden = _dummy_chunk(flat_hidden.detach(), chunk)
    dummy_labels = _dummy_chunk(flat_labels.detach(), chunk)
    for _ in range(call_budget - local_calls):
        dummy_anchor = dummy_anchor + _recomputed(
            _label_chunk, linear, dummy_hidden, dummy_labels, temperature
        ).sum()
    if local_calls:
        values = torch.cat(parts)
        out = values.new_zeros(batch * length)
        out = out.scatter(0, index, values)
    else:
        out = flat_hidden.new_zeros(batch * length)
    return (out + dummy_anchor * 0.0).view(batch, length)


def chunked_kl(linear: Callable, student, teachers: list, resp, mask, temperature: float,
               chunk: int, alpha: float, focus: bool = False, old_log_probs=None, token_ids=None):
    """Weighted ``KL(p_student || stopgrad p_teacher)`` over response tokens.

    ``teachers[row]`` is ``(n, hidden)`` aligned with the valid tokens of that
    row, or None to skip the row. Weights are ``1 + (alpha - 1) * resp``,
    normalized by their sum over the tokens that were actually scored.
    With ``focus``, tokens whose responsibility is 0 stay out of both sums, so
    a long correct span cannot dilute a few blamed lines. Responsibility of at
    least 0.5 counts as blamed; the small window weight counts as other.
    """
    import torch

    if chunk <= 0:
        raise ValueError("chunk must be positive")
    numerator = None
    denominator = torch.zeros((), device=student.device, dtype=torch.float32)
    blamed_sum = torch.zeros((), device=student.device, dtype=torch.float32)
    blamed_n = torch.zeros((), device=student.device, dtype=torch.float32)
    other_sum = torch.zeros((), device=student.device, dtype=torch.float32)
    other_n = torch.zeros((), device=student.device, dtype=torch.float32)
    valid_tokens = 0.0
    kept_tokens = 0.0
    row_kl: list[float | None] = [None] * len(teachers)
    row_losses = []
    used = 0
    rho_raw = os.environ.get("WVRL_SDPO_RHO", "")
    use_rho = rho_raw not in ("",)
    rho = float(rho_raw) if use_rho else 0.0
    is_clip = float(os.environ.get("WVRL_SDPO_IS_CLIP", "") or "0")
    jobs = []
    row_state = {}
    for row, teacher in enumerate(teachers):
        if teacher is None:
            continue
        valid = mask[row].bool()
        sample = student[row][valid]
        if sample.shape[0] == 0 or sample.shape[0] != teacher.shape[0]:
            continue
        teacher = teacher.to(device=sample.device, dtype=sample.dtype)
        responsibility = resp[row][valid].to(dtype=torch.float32)
        ids = None if token_ids is None else token_ids[row][valid]
        old = None if old_log_probs is None else old_log_probs[row][valid]
        valid_tokens += float(sample.shape[0])
        if focus and not use_rho:
            keep = responsibility > 0
            if int(keep.sum()) == 0:
                continue
            sample = sample[keep]
            teacher = teacher[keep]
            responsibility = responsibility[keep]
            if ids is not None:
                ids = ids[keep]
            if old is not None:
                old = old[keep]
        kept_tokens += float(sample.shape[0])
        row_state[row] = {
            "parts": [],
            "numerator": torch.zeros((), device=sample.device, dtype=torch.float32),
            "denominator": torch.zeros((), device=sample.device, dtype=torch.float32),
            "responsibility": responsibility,
        }
        for start in range(0, int(sample.shape[0]), chunk):
            stop = start + chunk
            labels = None if ids is None or is_clip <= 0 else ids[start:stop]
            old_chunk = None if old is None or is_clip <= 0 else old[start:stop]
            jobs.append((
                row, sample[start:stop], teacher[start:stop], labels, old_chunk,
                responsibility[start:stop],
            ))

    call_budget = _sync_call_budget(len(jobs))
    for row, sample_chunk, teacher_chunk, labels, old_chunk, responsibility_chunk in jobs:
        kl = _recomputed(
            _kl_chunk, linear, sample_chunk, teacher_chunk, temperature,
            labels, old_chunk, is_clip if labels is not None else 0.0,
        )
        state = row_state[row]
        if use_rho:
            state["parts"].append(kl)
        else:
            weight = 1.0 + (alpha - 1.0) * responsibility_chunk.to(kl.dtype)
            weighted = (weight * kl).sum()
            numerator = weighted if numerator is None else numerator + weighted
            denominator = denominator + weight.sum()
            state["numerator"] = state["numerator"] + weighted.detach()
            state["denominator"] = state["denominator"] + weight.detach().sum()
        blamed = (
            responsibility_chunk >= 0.5
            if focus and not use_rho
            else responsibility_chunk > 0
        )
        blamed_sum = blamed_sum + kl.detach()[blamed].sum()
        blamed_n = blamed_n + blamed.sum()
        other_sum = other_sum + kl.detach()[~blamed].sum()
        other_n = other_n + (~blamed).sum()

    for row, state in row_state.items():
        responsibility = state["responsibility"]
        if use_rho and state["parts"]:
            kl = torch.cat(state["parts"])
            named = responsibility > 0
            uniform = kl.mean()
            if bool(named.any()):
                weight = responsibility[named].to(kl.dtype)
                named_mean = (weight * kl[named]).sum() / weight.sum().clamp(min=1e-6)
                row_loss = float(rho) * named_mean + (1.0 - float(rho)) * uniform
            else:
                row_loss = uniform
            row_losses.append(row_loss)
            row_kl[row] = float(uniform.detach())
        elif float(state["denominator"].item()) > 0:
            row_kl[row] = float(
                (state["numerator"] / state["denominator"]).item()
            )
        used += 1

    flat_student = student.reshape(-1, student.shape[-1])
    flat_mask = mask.reshape(-1).bool()
    valid_index = flat_mask.nonzero(as_tuple=False).squeeze(-1)
    dummy_source = flat_student[valid_index] if valid_index.numel() else flat_student
    dummy_sample = _dummy_chunk(dummy_source, chunk)
    dummy_teacher = dummy_sample.detach()
    dummy_anchor = torch.zeros((), device=student.device, dtype=torch.float32)
    for _ in range(call_budget - len(jobs)):
        dummy_anchor = dummy_anchor + _recomputed(
            _kl_chunk, linear, dummy_sample, dummy_teacher, temperature
        ).sum()

    empty = {"rows": 0.0, "kl": 0.0, "kl_blamed": 0.0, "kl_other": 0.0, "kept": 0.0, "row_kl": row_kl}
    if use_rho:
        if not row_losses:
            loss = dummy_anchor * 0.0 if call_budget > len(jobs) else None
            if loss is None:
                return None, empty
        else:
            loss = torch.stack(row_losses).mean()
    elif numerator is None:
        loss = dummy_anchor * 0.0 if call_budget > len(jobs) else None
        if loss is None:
            return None, empty
    else:
        loss = numerator / denominator.clamp(min=1e-6)
    loss = loss + dummy_anchor * 0.0

    def _mean(total, count) -> float:
        if float(count.item()) <= 0:
            return 0.0
        return float((total / count).item())

    if use_rho:
        logged_kl = float(loss.detach())
    elif numerator is None:
        logged_kl = 0.0
    else:
        logged_kl = _mean(numerator.detach(), denominator.detach())
    return loss, {
        "rows": float(used),
        "kl": logged_kl,
        "kl_blamed": _mean(blamed_sum, blamed_n),
        "kl_other": _mean(other_sum, other_n),
        "kept": kept_tokens / max(valid_tokens, 1.0),
        "row_kl": row_kl,
    }


def _trace_path(name: str) -> Path:
    from .paths import rl_dir

    return rl_dir() / "work" / "sdpo_trace" / name


def _append_jsonl(path: Path, rows: list[dict]) -> None:
    import fcntl
    import json

    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def append_report_trace(step: int, batch, reward_tensor, reports: list[str], specs: list[str]) -> None:
    """One row per rollout: the text the teacher will actually see, and the reward."""
    if not _enabled("WVRL_SDPO_TRACE"):
        return
    import json

    fail_only = _enabled("WVRL_SDPO_FAIL_ONLY")
    uids = batch.non_tensor_batch.get("uid")
    grounds = batch.non_tensor_batch.get("ground_truth")
    images = batch.non_tensor_batch.get("wv_sdpo_images")
    rows = []
    for index, report in enumerate(reports):
        body = failed_steps(report) if fail_only else report
        ground = grounds[index] if grounds is not None else ""
        if not isinstance(ground, dict):
            try:
                ground = json.loads(ground) if ground else {}
            except (TypeError, ValueError):
                ground = {}
        picture = []
        if images is not None and images[index]:
            try:
                picture = list(json.loads(str(images[index])))
            except (TypeError, ValueError):
                picture = []
        reward = None
        if hasattr(reward_tensor, "detach"):
            reward = float(reward_tensor[index].detach().max().item())
        rows.append({
            "step": step,
            "uid": "" if uids is None else str(uids[index]),
            "site_id": ground.get("site_id", "") if isinstance(ground, dict) else "",
            "reward": reward,
            "kept": bool(body),
            "credit": specs[index] if index < len(specs) else "",
            "images": len(picture),
            "report": body,
        })
    _append_jsonl(_trace_path("reports.jsonl"), rows)


def append_kl_trace(step: int, uids, row_kl: list[float | None], rank: int) -> None:
    """Per-row KL from the actor update. Skipped rows are omitted."""
    if not _enabled("WVRL_SDPO_TRACE") or uids is None or not row_kl:
        return
    rows = []
    for index, kl in enumerate(row_kl):
        if kl is None or index >= len(uids):
            continue
        rows.append({"step": step, "rank": rank, "uid": str(uids[index]), "kl": kl})
    _append_jsonl(_trace_path(f"kl_rank{rank}.jsonl"), rows)
