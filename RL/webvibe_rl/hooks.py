"""Trainer hooks selected by ``WVRL_MODE``.

``after_reward`` appends at most one verified repair per group and flags it
``is_oracle_row``. The repaired page is trained under the original prompt; the
repair dialogue itself is not a training row. ``after_reward_blame`` (e1-2)
adds no rows and only carries the scorer's blamed lines. ``after_advantage``
multiplies token advantages on the negative source row when the mode asks for
credit. ``after_reward_negrl`` / ``after_advantage_negrl`` (negrl, negrl-neg)
append one repetition-loop row per group, and in negrl its gold window, with
token advantages written from ``webvibe_rl.negrl``.

Knobs (all optional):
    WVRL_REPAIR_MAX_PER_GROUP   lowest rows repaired in a group (default 2)
    WVRL_REPAIR_DELTA           minimum reward gain (default 0.1)
    WVRL_REPAIR_MARGIN          must sit this far under the mean (default 0)
    WVRL_REPAIR_MAX_TOKENS      edit-generation budget (default 3000)
    WVRL_REPAIR_TEMPERATURE     default 0.7
    WVRL_REPAIR_TOP_P           default 0.95
    WVRL_REPAIR_FUZZY           search/replace similarity (default 0.85)
    WVRL_CREDIT_ALPHA           credited-token weight (default 5 with normalization, 3 without)
    WVRL_CREDIT_NORMALIZE       0 keeps raw weights instead of mean 1 (e1-2 sets 0)
    WVRL_HUNK_K                 hunks re-scored in e4 (default 4)
    WVRL_REPAIR_DUMP            directory for one JSONL of repair attempts per step
                                (default work/repairs/<experiment_name>, "0" disables)
    WVRL_REPAIR_BASE_URLS       frozen repair writer (.../v1, comma-separated).
                                Default is the two Qwen3.8-Flash-Next replicas.
                                "actor" asks the training policy instead.
    WVRL_REPAIR_MODEL           served model name (default Qwen3.8-Flash-Next)
    WVRL_NEGRL_PATH             negatives from scripts/build_negrl.py
                                (default work/negrl/negatives.jsonl)
    WVRL_NEGRL_TAU              loop tokens below this old probability are skipped (default 0.3)
    WVRL_NEGRL_CAP_RATIO        cap = ratio * |most negative policy advantage| (default 1.2)
    WVRL_NEGRL_CAP_MIN          default 0.05
    WVRL_NEGRL_CAP_MAX          default 1.0
    WVRL_NEGRL_MASK_ACTIVE      0 keeps the NegRL prefix in the token-mean denominator
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import numpy as np

from . import credit, edits, select
from .paths import rl_dir
from .prompts import INSTRUCTION_V2
from .repair_client import generate as generate_repairs
from .repair_client import openai_messages, repair_base_urls


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name)
    return default if raw is None or raw == "" else int(raw)


def _env_float(name: str, default: float) -> float:
    raw = os.environ.get(name)
    return default if raw is None or raw == "" else float(raw)


def _site_id(ground_truth: Any) -> str:
    if isinstance(ground_truth, dict):
        return ground_truth["site_id"]
    return json.loads(ground_truth)["site_id"]


def _load_pool() -> dict[str, dict]:
    cached = getattr(_load_pool, "rows", None)
    if cached is not None:
        return cached
    rows: dict[str, dict] = {}
    pool = rl_dir() / "work" / "pool"
    for name in ("rl", "calib", "eval"):
        path = pool / f"{name}.jsonl"
        if not path.exists():
            continue
        for line in path.read_text(encoding="utf-8").splitlines():
            if line:
                row = json.loads(line)
                rows[row["site_id"]] = row
    _load_pool.rows = rows
    return rows


def _decode(batch, tokenizer) -> list[str]:
    responses = batch.batch["responses"]
    mask = batch.batch["response_mask"]
    texts = []
    for index in range(len(batch)):
        length = int(mask[index].sum().item())
        ids = responses[index, :length]
        texts.append(tokenizer.decode(ids, skip_special_tokens=True))
    return texts


def _repair_messages(prompt: str, n_images: int, answer: str, feedback: str) -> list[dict]:
    pieces = prompt.split("<image>")
    content: list[dict] = []
    if len(pieces) - 1 == n_images:
        for index, piece in enumerate(pieces):
            if piece:
                content.append({"type": "text", "text": piece})
            if index < n_images:
                content.append({"type": "image"})
    else:
        content = [{"type": "image"} for _ in range(n_images)]
        content.append({"type": "text", "text": prompt.replace("<image>", "")})
    report = feedback.strip() or "The page scored below the other attempts for this request."
    return [
        {"role": "user", "content": content},
        {"role": "assistant", "content": answer},
        {"role": "user", "content": INSTRUCTION_V2.format(feedback=report)},
    ]


def _render(tokenizer, processor, messages: list[dict]) -> str:
    template = processor.apply_chat_template if processor is not None else tokenizer.apply_chat_template
    return template(messages, add_generation_prompt=True, tokenize=False, enable_thinking=False)


def _left_pad(ids: list[list[int]], pad_id: int):
    import torch

    width = max(len(row) for row in ids)
    tokens, mask, position = [], [], []
    for row in ids:
        gap = width - len(row)
        tokens.append([pad_id] * gap + row)
        mask.append([0] * gap + [1] * len(row))
        position.append([0] * gap + list(range(len(row))))
    return (
        torch.tensor(tokens, dtype=torch.long),
        torch.tensor(mask, dtype=torch.long),
        torch.tensor(position, dtype=torch.long),
    )


def _generate_edits(trainer, batch, targets: list[select.Row], texts: list[str],
                    feedbacks: list[str], metrics: dict[str, float]) -> list[str]:
    """One edit string per target, aligned. Empty when that target was skipped."""
    tokenizer = trainer.tokenizer
    processor = trainer.processor
    pool = _load_pool()
    max_tokens = _env_int("WVRL_REPAIR_MAX_TOKENS", 3000)
    data = trainer.config.data
    budget = int(data.max_prompt_length) + int(data.max_response_length) - max_tokens - 8
    remote = repair_base_urls() is not None
    prompts, kept = [], []
    for target in targets:
        ground = batch.non_tensor_batch["ground_truth"][target.index]
        try:
            sid = _site_id(ground)
            record = pool[sid]
        except (KeyError, TypeError, json.JSONDecodeError):
            metrics["wv/skipped_pool"] += 1
            continue
        media = batch.non_tensor_batch.get("multi_modal_data")
        images = []
        if media is not None:
            images = list((media[target.index] or {}).get("images") or [])
        answer = texts[target.index]
        feedback = feedbacks[target.index]
        try:
            if remote:
                messages = openai_messages(record["prompt"], images, answer, feedback)
                prompts.append((target, messages))
                continue
            rendered = _render(
                tokenizer, processor,
                _repair_messages(record["prompt"], len(images), answer, feedback),
            )
            ids = tokenizer.encode(rendered, add_special_tokens=False)
        except Exception as error:  # noqa: BLE001 - one bad prompt should not kill the step
            print(f"[webvibe] repair prompt failed for {sid}: {error}", flush=True)
            metrics["wv/skipped_prompt"] += 1
            continue
        if len(ids) > budget:
            metrics["wv/skipped_long"] += 1
            continue
        prompts.append((target, ids, images))
        kept.append(target.index)
    if remote:
        edits_out = {target.index: "" for target in targets}
        produced = generate_repairs(
            prompts,
            temperature=_env_float("WVRL_REPAIR_TEMPERATURE", 0.7),
            top_p=_env_float("WVRL_REPAIR_TOP_P", 0.95),
            max_tokens=max_tokens,
        ) if prompts else []
        for (target, _messages), text in zip(prompts, produced):
            edits_out[target.index] = text
        return [edits_out[target.index] for target in targets]
    edits_out = {target.index: "" for target in targets}
    if not prompts:
        return [""] * len(targets)
    from verl.protocol import DataProto, pad_dataproto_to_divisor, unpad_dataproto

    input_ids, attention, position = _left_pad(
        [ids for _, ids, _ in prompts], tokenizer.pad_token_id or 0
    )
    meta = {
        "n": 1,
        "temperature": _env_float("WVRL_REPAIR_TEMPERATURE", 0.7),
        "top_p": _env_float("WVRL_REPAIR_TOP_P", 0.95),
        "max_tokens": max_tokens,
        "image_min_pixels": data.image_min_pixels,
        "image_max_pixels": data.image_max_pixels,
        "video_min_pixels": data.video_min_pixels,
        "video_max_pixels": data.video_max_pixels,
        "video_fps": data.video_fps,
        "video_max_frames": data.video_max_frames,
        "video_total_pixels": data.video_total_pixels,
    }
    gen = DataProto.from_dict(
        tensors={"input_ids": input_ids, "attention_mask": attention, "position_ids": position},
        non_tensors={
            "raw_prompt_ids": np.array([ids for _, ids, _ in prompts], dtype=object),
            "multi_modal_data": np.array([{"images": images} for _, _, images in prompts], dtype=object),
        },
        meta_info=meta,
    )
    world = trainer.actor_rollout_ref_wg.world_size
    gen, pad_size = pad_dataproto_to_divisor(gen, world)
    trainer.actor_rollout_ref_wg.prepare_rollout_engine()
    try:
        output = trainer.actor_rollout_ref_wg.generate_sequences(gen)
    finally:
        trainer.actor_rollout_ref_wg.release_rollout_engine()
    output = unpad_dataproto(output, pad_size)
    produced = _decode(output, tokenizer)
    for target, text in zip((item[0] for item in prompts), produced):
        edits_out[target.index] = text
    return [edits_out[target.index] for target in targets]


def _dump_attempts(trainer, records: list[dict]) -> None:
    raw = os.environ.get("WVRL_REPAIR_DUMP", "")
    if raw == "0" or not records:
        return
    try:
        name = str(trainer.config.trainer.experiment_name)
        root = Path(raw) if raw else rl_dir() / "work" / "repairs" / name
        root.mkdir(parents=True, exist_ok=True)
        step = int(getattr(trainer, "global_step", 0))
        with open(root / f"step_{step:04d}.jsonl", "w", encoding="utf-8") as sink:
            for record in records:
                sink.write(json.dumps(record, ensure_ascii=False) + "\n")
    except OSError as error:
        print(f"[webvibe] repair dump failed: {error}", flush=True)


def _clone_row(batch, index: int):
    row = batch.index_select([index])
    if row.batch is not None:
        row.batch = row.batch.clone()
    row.non_tensor_batch = {key: value.copy() for key, value in row.non_tensor_batch.items()}
    return row


def replace_response(row, text: str, tokenizer) -> int | None:
    """Overwrite one row's response with ``text``. None when it does not fit."""
    import torch
    from verl.utils import torch_functional as VF

    responses = row.batch["responses"]
    response_length = responses.size(1)
    device = responses.device
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0
    eos_id = tokenizer.eos_token_id
    ids = tokenizer.encode(text, add_special_tokens=False)
    if eos_id is not None and (not ids or ids[-1] != eos_id):
        ids = ids + [eos_id]
    if not ids or len(ids) > response_length:
        return None
    padded = VF.pad_2d_list_to_length([ids], pad_id, max_length=response_length).to(device)
    prompts = row.batch["prompts"]
    prompt_length = prompts.size(-1)
    attention = row.batch["attention_mask"]
    position = row.batch["position_ids"]
    prompt_attention = attention[..., :prompt_length]
    prompt_position = position[..., :prompt_length]
    response_mask = VF.get_response_mask(padded, eos_token_id=eos_id, dtype=prompt_attention.dtype)
    delta = torch.arange(1, response_length + 1, device=device).view(1, -1)
    if prompt_position.ndim == 3:
        delta = delta.view(1, 1, -1).expand(1, prompt_position.size(1), -1)
    row.batch["responses"] = padded
    row.batch["input_ids"] = torch.cat([prompts, padded], dim=-1)
    row.batch["response_mask"] = response_mask
    row.batch["position_ids"] = torch.cat([prompt_position, prompt_position[..., -1:] + delta], dim=-1)
    row.batch["attention_mask"] = torch.cat([prompt_attention, response_mask], dim=-1)
    length = int(response_mask.sum().item())
    return length or None


def write_response_ids(row, ids: list[int], pad_id: int) -> int | None:
    """Overwrite one row's response with ``ids`` as given, no EOS appended.

    ``get_response_mask`` only stops at an EOS, so the mask is written here.
    """
    import torch
    from verl.utils import torch_functional as VF

    responses = row.batch["responses"]
    response_length = responses.size(1)
    if not ids or len(ids) > response_length:
        return None
    device = responses.device
    padded = VF.pad_2d_list_to_length([ids], pad_id, max_length=response_length).to(device)
    prompts = row.batch["prompts"]
    prompt_length = prompts.size(-1)
    attention = row.batch["attention_mask"]
    position = row.batch["position_ids"]
    prompt_attention = attention[..., :prompt_length]
    prompt_position = position[..., :prompt_length]
    response_mask = torch.zeros(1, response_length, dtype=prompt_attention.dtype, device=device)
    response_mask[0, :len(ids)] = 1
    delta = torch.arange(1, response_length + 1, device=device).view(1, -1)
    if prompt_position.ndim == 3:
        delta = delta.view(1, 1, -1).expand(1, prompt_position.size(1), -1)
    row.batch["responses"] = padded
    row.batch["input_ids"] = torch.cat([prompts, padded], dim=-1)
    row.batch["response_mask"] = response_mask
    row.batch["position_ids"] = torch.cat([prompt_position, prompt_position[..., -1:] + delta], dim=-1)
    row.batch["attention_mask"] = torch.cat([prompt_attention, response_mask], dim=-1)
    return len(ids)


def _responsibility(mode: str, source: str, repaired: str, old: float, ground_truth: Any) -> dict[int, float]:
    if mode == "diff":
        return credit.diff_responsibility(source, repaired)
    if mode != "hunk":
        return {}
    pieces = credit.hunks(source, repaired)[: _env_int("WVRL_HUNK_K", 4)]
    if not pieces:
        return {}
    from .verl_reward import compute_score

    scores = compute_score([
        {"response": text, "ground_truth": ground_truth} for _, text in pieces
    ])
    gains = []
    for (lines, _), score in zip(pieces, scores):
        if score.get("scorer_error"):
            continue
        gains.append((lines, float(score["overall"]) - old))
    return credit.hunk_responsibility(gains) or credit.diff_responsibility(source, repaired)


def _pad(batch, reward, world: int):
    """Append masked rows so the batch divides the actor world size."""
    import torch
    from verl.protocol import DataProto

    extra = (world - (len(batch) % world)) % world
    if extra == 0:
        return batch, reward
    pads = []
    for index in range(extra):
        row = _clone_row(batch, 0)
        row.batch["response_mask"] = torch.zeros_like(row.batch["response_mask"])
        row.non_tensor_batch["uid"] = np.array([f"wvrl-pad-{index}"], dtype=object)
        row.non_tensor_batch["is_oracle_row"] = np.array([False])
        row.non_tensor_batch["wv_credit"] = np.array([""], dtype=object)
        pads.append(row)
    zeros = torch.zeros(extra, reward.size(1), dtype=reward.dtype, device=reward.device)
    return DataProto.concat([batch, *pads]), torch.cat([reward, zeros], dim=0)


def after_reward(trainer, batch, reward_tensor, reward_metrics: dict) -> tuple[Any, Any, dict[str, float]]:
    """Append at most one accepted repair per group. No-op when nothing qualifies."""
    import torch
    from verl.protocol import DataProto

    metrics = {
        "wv/candidates": 0.0,
        "wv/applied": 0.0,
        "wv/accepted": 0.0,
        "wv/groups_injected": 0.0,
        "wv/skipped_pool": 0.0,
        "wv/skipped_prompt": 0.0,
        "wv/skipped_long": 0.0,
        "wv/oracle_too_long": 0.0,
    }
    count = len(batch)
    rewards = reward_tensor.sum(dim=-1).detach().float().cpu().tolist()
    errors = list(reward_metrics.get("scorer_error") or [0.0] * count)
    feedbacks = list(reward_metrics.get("feedback") or [""] * count)
    if len(errors) != count:
        errors = [0.0] * count
    if len(feedbacks) != count:
        feedbacks = [""] * count
    uids = [str(uid) for uid in batch.non_tensor_batch["uid"]]
    rows = [
        select.Row(index, uids[index], float(rewards[index]), bool(errors[index]))
        for index in range(count)
    ]
    batch.non_tensor_batch["is_oracle_row"] = np.zeros(count, dtype=bool)
    batch.non_tensor_batch["wv_credit"] = np.array([""] * count, dtype=object)
    targets = select.repair_targets(
        rows,
        max_per_group=_env_int("WVRL_REPAIR_MAX_PER_GROUP", 2),
        margin=_env_float("WVRL_REPAIR_MARGIN", 0.0),
    )
    metrics["wv/candidates"] = float(len(targets))
    means = select.group_means(rows)
    texts = _decode(batch, trainer.tokenizer) if targets else []
    raw_edits = _generate_edits(trainer, batch, targets, texts, feedbacks, metrics) if targets else []
    fuzzy = _env_float("WVRL_REPAIR_FUZZY", 0.85)
    delta = _env_float("WVRL_REPAIR_DELTA", 0.1)
    credit_mode = os.environ.get("WVRL_CREDIT", "none")
    max_tokens = _env_int("WVRL_REPAIR_MAX_TOKENS", 3000)
    metrics["wv/truncated"] = 0.0
    attempts: dict[int, dict] = {}
    applied: list[tuple[select.Row, str]] = []
    for target, raw in zip(targets, raw_edits):
        out_tokens = len(trainer.tokenizer.encode(raw, add_special_tokens=False)) if raw else 0
        truncated = out_tokens >= max_tokens - 2
        metrics["wv/truncated"] += float(truncated)
        repaired, stats = edits.apply(texts[target.index], edits.parse(raw), fuzzy)
        attempts[target.index] = {
            "site_id": _site_id(batch.non_tensor_batch["ground_truth"][target.index]),
            "uid": target.uid, "index": target.index, "old": target.reward, "mean": means[target.uid],
            "source_chars": len(texts[target.index]), "out_tokens": out_tokens, "truncated": truncated,
            "stats": stats, "changed": repaired != texts[target.index],
            "feedback": feedbacks[target.index][:3000], "raw": raw,
        }
        if stats["applied"] < 1 or repaired == texts[target.index]:
            continue
        metrics["wv/applied"] += 1
        applied.append((target, repaired))
    from .verl_reward import compute_score

    scored = compute_score([
        {"response": repaired, "ground_truth": batch.non_tensor_batch["ground_truth"][target.index]}
        for target, repaired in applied
    ]) if applied else []
    for (target, _repaired), score in zip(applied, scored):
        attempts[target.index]["new"] = None if score.get("scorer_error") else float(score["overall"])
    _dump_attempts(trainer, list(attempts.values()))
    trials: list[select.Trial] = []
    for (target, repaired), score in zip(applied, scored):
        if score.get("scorer_error"):
            continue
        trial = select.Trial(
            target.uid, target.index, target.reward, float(score["overall"]),
            means[target.uid], repaired,
        )
        if select.accepted(trial.old, trial.new, trial.mean, delta):
            metrics["wv/accepted"] += 1
            trials.append(trial)
    chosen = select.choose_oracles(trials, delta=delta)
    extras, extra_rewards = [], []
    for trial in chosen.values():
        row = _clone_row(batch, trial.source)
        length = replace_response(row, trial.text, trainer.tokenizer)
        if length is None:
            metrics["wv/oracle_too_long"] += 1
            continue
        row.non_tensor_batch["is_oracle_row"] = np.array([True])
        row.non_tensor_batch["wv_credit"] = np.array([""], dtype=object)
        score_row = torch.zeros(1, reward_tensor.size(1), dtype=reward_tensor.dtype, device=reward_tensor.device)
        score_row[0, length - 1] = trial.new
        extras.append(row)
        extra_rewards.append(score_row)
        ground = batch.non_tensor_batch["ground_truth"][trial.source]
        owned = _responsibility(credit_mode, texts[trial.source], trial.text, trial.old, ground)
        batch.non_tensor_batch["wv_credit"][trial.source] = credit.encode_responsibility(owned)
        metrics["wv/groups_injected"] += 1
    if extras:
        batch = DataProto.concat([batch, *extras])
        reward_tensor = torch.cat([reward_tensor, *extra_rewards], dim=0)
    batch, reward_tensor = _pad(batch, reward_tensor, trainer.actor_rollout_ref_wg.world_size)
    return batch, reward_tensor, metrics


def _token_lines(tokenizer, text: str, response_ids: list[int]) -> list[int] | None:
    try:
        encoded = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
    except Exception:  # noqa: BLE001 - a tokenizer without offsets just skips credit
        return None
    ids = encoded["input_ids"]
    offsets = encoded["offset_mapping"]
    ids = ids.tolist() if hasattr(ids, "tolist") else list(ids)
    offsets = offsets.tolist() if hasattr(offsets, "tolist") else list(offsets)
    body = response_ids
    if body and body[-1] == tokenizer.eos_token_id:
        body = body[:-1]
    if ids != body and ids != response_ids:
        return None
    starts = credit.line_starts(text)
    lines = [credit.line_at(starts, int(start)) for start, _ in offsets]
    if len(response_ids) == len(lines) + 1:
        lines.append(-1)
    return lines if len(lines) == len(response_ids) else None


def after_reward_blame(trainer, batch, reward_tensor, reward_metrics: dict) -> tuple[Any, Any, dict[str, float]]:
    """e1-2: move the scorer's per-line blame into ``wv_credit``. No rows are added."""
    count = len(batch)
    specs = list(reward_metrics.get("credit") or [])
    if len(specs) != count:
        specs = [""] * count
    batch.non_tensor_batch["wv_credit"] = np.array([str(spec or "") for spec in specs], dtype=object)
    blamed = [credit.decode_responsibility(str(spec)) for spec in specs if spec]
    return batch, reward_tensor, {
        "wv/blame_rows": float(len(blamed)) / max(count, 1),
        "wv/blame_lines": float(sum(len(item) for item in blamed)) / max(len(blamed), 1),
    }


def after_reward_sdpo(trainer, batch, reward_tensor, reward_metrics: dict) -> tuple[Any, Any, dict[str, float]]:
    """e1-3: keep the interaction trace and the blamed lines. No rows are added.

    The GRPO advantages stay uniform. The trace is reread by the actor as the
    teacher prompt; the blamed lines weight that distillation, not the advantage.
    """
    count = len(batch)
    raw_reports = list(reward_metrics.get("sdpo") or [])
    specs = list(reward_metrics.get("credit") or [])
    if len(raw_reports) != count:
        raw_reports = [""] * count
    if len(specs) != count:
        specs = [""] * count
    reports, images, pages = [], [], []
    for raw in raw_reports:
        try:
            item = json.loads(raw) if raw else {}
        except (TypeError, ValueError):
            item = {}
        if not isinstance(item, dict):
            item = {}
        reports.append(str(item.get("report") or ""))
        images.append(json.dumps(item.get("images") or []))
        pages.append(json.dumps(item.get("pages") or []))
    batch.non_tensor_batch["wv_sdpo"] = np.array(reports, dtype=object)
    batch.non_tensor_batch["wv_sdpo_images"] = np.array(images, dtype=object)
    batch.non_tensor_batch["wv_sdpo_pages"] = np.array(pages, dtype=object)
    batch.non_tensor_batch["wv_credit"] = np.array([str(spec or "") for spec in specs], dtype=object)
    used = sum(1 for report in reports if report)
    from .sdpo import _enabled, append_report_trace, failed_steps, row_is_distilled

    fail_only = _enabled("WVRL_SDPO_FAIL_ONLY")
    focus = _enabled("WVRL_SDPO_FOCUS")
    try:
        kept = _sdpo_kept(trainer, batch, reports, specs, fail_only=fail_only, focus=focus)
    except Exception:
        kept = sum(1 for report in reports if (failed_steps(report) if fail_only else report))
    try:
        append_report_trace(int(getattr(trainer, "global_step", 0) or 0), batch, reward_tensor, reports, specs)
    except Exception:
        pass
    return batch, reward_tensor, {
        "wv/sdpo_rows": float(used) / max(count, 1),
        "wv/sdpo_kept_rows": float(kept) / max(count, 1),
    }


def _sdpo_kept(trainer, batch, reports: list[str], specs: list[str], *,
               fail_only: bool, focus: bool) -> int:
    """Rollouts that will actually get a teacher forward.

    With focus on, a gate failure counts only when its runtime error names a
    line. Counting every non-empty report made a blank page look distilled.
    """
    from .sdpo import row_is_distilled

    if not focus:
        return sum(1 for report in reports if row_is_distilled(report, "", "", fail_only=fail_only, focus=False))
    responses = batch.batch["responses"]
    mask = batch.batch["response_mask"]
    tokenizer = trainer.tokenizer
    kept = 0
    for index, report in enumerate(reports):
        spec = specs[index] if index < len(specs) else ""
        valid = int(mask[index].sum().item())
        ids = responses[index, :valid].detach().cpu().tolist()
        text = tokenizer.decode(ids, skip_special_tokens=True)
        if row_is_distilled(report, text, spec, fail_only=fail_only, focus=True):
            kept += 1
    return kept


def after_advantage(trainer, batch) -> dict[str, float]:
    """Reweight negative source rows. Positive rows and the oracle stay uniform."""
    import torch

    specs = batch.non_tensor_batch.get("wv_credit")
    if specs is None:
        return {}
    normalize = os.environ.get("WVRL_CREDIT_NORMALIZE", "1") not in ("0", "false")
    alpha = _env_float("WVRL_CREDIT_ALPHA", 5.0 if normalize else 3.0)
    advantages = batch.batch["advantages"]
    mask = batch.batch["response_mask"]
    responses = batch.batch["responses"]
    tokenizer = trainer.tokenizer
    applied = 0
    mismatched = 0
    for index, spec in enumerate(specs):
        if not spec:
            continue
        valid = int(mask[index].sum().item())
        if valid < 1:
            continue
        sequence = float((advantages[index, :valid]).mean().item())
        if sequence >= 0:
            continue
        ids = responses[index, :valid].detach().cpu().tolist()
        text = tokenizer.decode(responses[index, :valid], skip_special_tokens=True)
        lines = _token_lines(tokenizer, text, ids)
        if lines is None:
            mismatched += 1
            continue
        owned = credit.decode_responsibility(str(spec))
        resp = credit.responsibility_per_token(lines, owned)
        weights = credit.normalize_weights(resp, alpha) if normalize else credit.raw_weights(resp, alpha)
        factor = torch.ones(advantages.size(1), dtype=advantages.dtype, device=advantages.device)
        factor[:valid] = torch.tensor(weights, dtype=advantages.dtype, device=advantages.device)
        advantages[index] = advantages[index] * factor
        applied += 1
    batch.batch["advantages"] = advantages
    return {"wv/credit_rows": float(applied), "wv/credit_mismatch": float(mismatched)}


def negrl_path() -> Path:
    from .negrl import negatives_path

    return negatives_path()


def _negrl_index() -> dict[str, list[int]]:
    """Byte offset of every candidate, by site. The token lists are read per step."""
    cached = getattr(_negrl_index, "rows", None)
    if cached is not None:
        return cached
    path = negrl_path()
    if not path.is_file():
        raise FileNotFoundError(f"NegRL negatives not found: {path} (run scripts/build_negrl.py)")
    index: dict[str, list[int]] = {}
    with open(path, "rb") as source:
        offset = source.tell()
        line = source.readline()
        while line:
            if line.strip():
                head = json.loads(line)
                index.setdefault(str(head["site_id"]), []).append(offset)
            offset = source.tell()
            line = source.readline()
    _negrl_index.rows = index
    return index


def _negrl_record(offset: int) -> dict:
    with open(negrl_path(), "rb") as source:
        source.seek(offset)
        return json.loads(source.readline())


def _object(value: Any):
    out = np.empty(1, dtype=object)
    out[0] = value
    return out


def after_reward_negrl(trainer, batch, reward_tensor, reward_metrics: dict) -> tuple[Any, Any, dict[str, float]]:
    """Append one loop row per group, plus its gold window when paired.

    Both rows are flagged ``is_oracle_row`` so the group mean and std come from
    the policy rows only. Their reward is the group mean, which keeps a
    degenerate group's fallback std unchanged; ``after_advantage_negrl``
    overwrites their advantages anyway.
    """
    import random

    import torch
    from verl.protocol import DataProto

    if "rollout_log_probs" in batch.batch:
        raise RuntimeError("NegRL rows have no rollout log-probs; set calculate_log_probs=false.")
    paired = os.environ.get("WVRL_NEGRL_PAIRED", "1") not in ("0", "false")
    count = len(batch)
    lengths = batch.batch["response_mask"].sum(dim=-1).float()
    limit = int(trainer.config.data.max_response_length)
    metrics = {
        "wv/onpolicy_clip_ratio": float((lengths >= limit).float().mean().item()),
        "wv/onpolicy_response_length_mean": float(lengths.mean().item()),
        "wv/negrl_groups": 0.0,
        "wv/negrl_positive_rows": 0.0,
        "wv/negrl_missing_site": 0.0,
        "wv/negrl_too_long": 0.0,
        "wv/negrl_harvest": 0.0,
    }
    batch.non_tensor_batch["is_oracle_row"] = np.zeros(count, dtype=bool)
    batch.non_tensor_batch["wv_credit"] = np.array([""] * count, dtype=object)
    batch.non_tensor_batch["wv_negrl"] = np.array([""] * count, dtype=object)
    batch.non_tensor_batch["wv_negrl_weight"] = np.array([None] * count, dtype=object)
    index = _negrl_index()
    rewards = reward_tensor.sum(dim=-1).detach().float().cpu().tolist()
    groups: dict[str, list[int]] = {}
    for row_index, uid in enumerate(batch.non_tensor_batch["uid"]):
        groups.setdefault(str(uid), []).append(row_index)
    pad_id = trainer.tokenizer.pad_token_id if trainer.tokenizer.pad_token_id is not None else 0
    step = int(getattr(trainer, "global_step", 0) or 0)
    extras, extra_rewards = [], []
    for uid, members in groups.items():
        source = members[0]
        try:
            sid = _site_id(batch.non_tensor_batch["ground_truth"][source])
        except (KeyError, TypeError, json.JSONDecodeError):
            metrics["wv/negrl_missing_site"] += 1
            continue
        offsets = index.get(sid)
        if not offsets:
            metrics["wv/negrl_missing_site"] += 1
            continue
        record = _negrl_record(random.Random(f"{step}:{sid}").choice(offsets))
        mean = sum(rewards[i] for i in members) / len(members)
        rows = [("neg", record["response_ids"], record["weight"])]
        if paired and record.get("positive_ids"):
            rows.append(("pos", record["positive_ids"], record["positive_weight"]))
        built = []
        for kind, ids, weight in rows:
            row = _clone_row(batch, source)
            length = write_response_ids(row, list(ids), pad_id)
            if length is None:
                break
            row.non_tensor_batch["is_oracle_row"] = np.array([True])
            row.non_tensor_batch["wv_credit"] = np.array([""], dtype=object)
            row.non_tensor_batch["wv_negrl"] = np.array([kind], dtype=object)
            row.non_tensor_batch["wv_negrl_weight"] = _object(list(weight))
            score_row = torch.zeros(1, reward_tensor.size(1), dtype=reward_tensor.dtype, device=reward_tensor.device)
            score_row[0, length - 1] = mean
            built.append((row, score_row))
        if len(built) != len(rows):
            metrics["wv/negrl_too_long"] += 1
            continue
        for row, score_row in built:
            extras.append(row)
            extra_rewards.append(score_row)
        metrics["wv/negrl_groups"] += 1
        metrics["wv/negrl_positive_rows"] += float(len(built) - 1)
        metrics["wv/negrl_harvest"] += float(record.get("source") == "harvest")
    if extras:
        batch = DataProto.concat([batch, *extras])
        reward_tensor = torch.cat([reward_tensor, *extra_rewards], dim=0)
    batch, reward_tensor = _pad(batch, reward_tensor, trainer.actor_rollout_ref_wg.world_size)
    return batch, reward_tensor, metrics


def after_advantage_negrl(trainer, batch) -> dict[str, float]:
    """Write the NegRL token advantages. Policy rows are left as GRPO made them.

    With ``WVRL_NEGRL_MASK_ACTIVE`` (default on) the NegRL rows keep only their
    nonzero tokens in ``response_mask``, so the long shared prefix does not
    dilute the token-mean loss of the policy rows.
    """
    import torch

    from . import negrl

    kinds = batch.non_tensor_batch.get("wv_negrl")
    if kinds is None:
        return {}
    tau = _env_float("WVRL_NEGRL_TAU", 0.3)
    ratio = _env_float("WVRL_NEGRL_CAP_RATIO", 1.2)
    cap_min = _env_float("WVRL_NEGRL_CAP_MIN", 0.05)
    cap_max = _env_float("WVRL_NEGRL_CAP_MAX", 1.0)
    mask_active = os.environ.get("WVRL_NEGRL_MASK_ACTIVE", "1") not in ("0", "false")
    weights = batch.non_tensor_batch["wv_negrl_weight"]
    oracle = batch.non_tensor_batch["is_oracle_row"]
    uids = [str(uid) for uid in batch.non_tensor_batch["uid"]]
    advantages = batch.batch["advantages"]
    mask = batch.batch["response_mask"]
    old = batch.batch["old_log_probs"] if "old_log_probs" in batch.batch.keys() else None
    policy: dict[str, list[float]] = {}
    negatives: dict[str, int] = {}
    positives: dict[str, list[int]] = {}
    for index, uid in enumerate(uids):
        kind = str(kinds[index] or "")
        if kind == "neg":
            negatives[uid] = index
        elif kind == "pos":
            positives.setdefault(uid, []).append(index)
        elif not bool(oracle[index]):
            valid = int(mask[index].sum().item())
            if valid > 0:
                policy.setdefault(uid, []).append(float(advantages[index, :valid].mean().item()))
    stats = {"p_mean": [], "w": [], "a": [], "cap": [], "active": []}
    width = advantages.size(1)
    for uid, index in negatives.items():
        weight = [float(value) for value in weights[index]]
        valid = len(weight)
        if old is None:
            probs = [1.0] * valid
        else:
            probs = old[index, :valid].float().exp().cpu().tolist()
        loop_probs = [p for p, m in zip(probs, weight) if m > 0]
        scale = negrl.magnitude(loop_probs, policy.get(uid, []), ratio=ratio, cap_min=cap_min, cap_max=cap_max)
        row = torch.zeros(width, dtype=advantages.dtype, device=advantages.device)
        row[:valid] = torch.tensor(negrl.negative_advantage(weight, probs, scale["a"], tau),
                                   dtype=advantages.dtype, device=advantages.device)
        advantages[index] = row
        for key in ("p_mean", "w", "a", "cap"):
            stats[key].append(scale[key])
        stats["active"].append(float((row != 0).sum().item()))
        for pos in positives.get(uid, []):
            pos_weight = [float(value) for value in weights[pos]]
            pos_row = torch.zeros(width, dtype=advantages.dtype, device=advantages.device)
            pos_row[:len(pos_weight)] = torch.tensor(negrl.positive_advantage(pos_weight, scale["a"]),
                                                     dtype=advantages.dtype, device=advantages.device)
            advantages[pos] = pos_row
    for uid, members in positives.items():
        if uid not in negatives:
            for pos in members:
                advantages[pos] = 0
    if mask_active:
        for index in [*negatives.values(), *(i for members in positives.values() for i in members)]:
            mask[index] = (advantages[index] != 0).to(mask.dtype)
        batch.batch["response_mask"] = mask
    batch.batch["advantages"] = advantages
    out = {f"wv/negrl_{key}": float(sum(values) / len(values)) for key, values in stats.items() if values}
    out["wv/negrl_rows"] = float(len(negatives))
    out["wv/negrl_old_log_probs_missing"] = float(old is None)
    return out
