"""Execution reward r = g * (0.5 F + 0.5 V) and the feedback shown to repair.

g: the page loads, mounts and shows text.  F: fraction of counted contract
steps whose action and semantic checks pass; WVB200-HARD by default, see
``replay.run`` (WVRL_F_MODE=loose for the old verdicts).  V: IWR-Bench low-level score (page OCR
Levenshtein and DINOv2 cosine) over distinct pages the student actually
reached.  With WVRL_VISUAL_REGION=1 (e1-1) passed in-page steps are also
scored on the region their checks point at (see ``region``).  Pass a Judge to
use the MLLM instead.
"""
from __future__ import annotations

import os
import random
import re
from pathlib import Path
from typing import Any

from . import region, replay
from .judge import Judge, page_states
from .visual import state_similarity

W_FUNC = 0.5
W_VIS = 0.5
_FENCE = re.compile(r"```(?:html)?\s*\n(.*?)(?:\n```|\Z)", re.S)


def extract_html(response: str) -> str | None:
    """The html document from a model response, or None if it is not one."""
    text = response or ""
    if "</think>" in text:
        text = text.split("</think>", 1)[1]
    match = _FENCE.search(text)
    body = match.group(1) if match else text
    if "<html" not in body.lower() and "<!doctype" not in body.lower():
        return None
    return body.strip()


def _region_pairs(contract: dict, contract_dir: Path, res: dict) -> tuple[list[dict], list[tuple[str, str]]]:
    """In-page states whose step passed, as (teacher crop, student crop) pairs."""
    teacher = region.load_teacher(contract_dir)
    rows, pairs = [], []
    for index in region.region_states(contract):
        step_id = contract["steps"][index - 1]["id"]
        student = res["steps"][index - 1]
        row = {"state": index, "id": step_id, "reached": False, "score": 0.0}
        ref = (teacher or {}).get(step_id) or {}
        if teacher is None:
            row["skip"] = "no teacher regions"
        elif not ref.get("box"):
            row["skip"] = "teacher region off screen"
        elif not student.get("passed"):
            row["skip"] = "step failed"
        elif not student.get("region") or not student.get("shot"):
            row["skip"] = "student region not found"
        else:
            shot = Path(student["shot"])
            mine = region.crop(shot, student["region"], shot.with_name(f"region_{step_id}.jpg"))
            row["reached"] = True
            pairs.append((ref["shot"], mine))
        rows.append(row)
    return rows, pairs


def _reached_pages(contract: dict, contract_dir: Path, res: dict, *,
                   with_regions: bool = False) -> dict[str, Any]:
    """Visual score of distinct pages whose step passed. The initial page counts.

    With ``with_regions`` the passed in-page states are scored on their region
    crops too, and V is the mean over page and region states together.
    """
    from .metric_visual import score_pairs

    shots = [res["s0"].get("shot")] + [step.get("shot") for step in res["steps"]]
    refs = [contract["s0"]["shot"]] + [step["shot"] for step in contract["steps"]]
    reached = [True] + [bool(step["passed"]) for step in res["steps"]]
    picked = page_states(contract)
    todo = [index for index in picked if reached[index] and shots[index]]
    page_pairs = [(str(contract_dir / refs[index]), shots[index]) for index in todo]
    rows, extra = _region_pairs(contract, contract_dir, res) if with_regions else ([], [])
    scored = score_pairs(page_pairs + extra)
    by_index = dict(zip(todo, scored[:len(todo)]))
    pages = []
    for index in picked:
        item = by_index.get(index)
        if item is None:
            pages.append({"state": index, "score": 0.0, "reached": False})
        else:
            pages.append({"state": index, "reached": True, **item})
    region_scores = iter(scored[len(todo):])
    for row in rows:
        if row["reached"]:
            row.update(next(region_scores))
    used_pages = [page["score"] for page in pages if page["reached"]]
    used_regions = [row["score"] for row in rows if row["reached"]]
    v_page = sum(used_pages) / len(used_pages) if used_pages else 0.0
    out: dict[str, Any] = {"V_page": v_page, "pages": pages, "V": v_page}
    if with_regions:
        used = used_pages + used_regions
        out["regions"] = rows
        out["V_region"] = sum(used_regions) / len(used_regions) if used_regions else None
        out["V"] = sum(used) / len(used) if used else 0.0
    return out


def _sdpo_regions(contract: dict, contract_dir: Path, res: dict) -> list[dict]:
    """Region rows for the distillation report. They do not enter V."""
    rows, pairs = _region_pairs(contract, contract_dir, res)
    if pairs:
        from .metric_visual import score_pairs

        scored = iter(score_pairs(pairs))
        for row in rows:
            if row["reached"]:
                row.update(next(scored))
    return rows


def score(html: str | None, contract: dict, contract_dir: Path, resources: Path, *,
          shots_dir: Path | None = None, browser=None, judge: Judge | None = None,
          regions: bool = False, trace: bool = False, sdpo: bool = False) -> dict[str, Any]:
    """V is the MLLM judge when `judge` is given (a JudgeError aborts the sample).
    Otherwise V is the IWR-Bench low-level score and does not call a model service.

    ``regions`` and ``trace`` default off, so this is the original e1 score.
    e1-1 / e1-2 opt in from the CLI; a stray WVRL_VISUAL_REGION does not.
    ``sdpo`` records the interaction trace and, when teacher regions exist,
    region scores for the teacher prompt. It does not change F or V."""
    if html is None:
        out = {"reward": 0.0, "gate": 0, "F": 0.0, "V": 0.0,
               "gate_reasons": ["the response does not contain a single ```html document"],
               "steps": [], "states": []}
        if sdpo:
            out["sdpo"] = {"report": out["gate_reasons"][0], "images": []}
        return out
    res = replay.run(html, resources, contract, shots_dir=shots_dir, browser=browser,
                     regions=(regions or sdpo) and judge is None, trace=trace or sdpo)
    out: dict[str, Any] = {"gate": int(res["gate"]), "gate_reasons": res["gate_reasons"],
                           "f_mode": replay.f_mode(),
                           "console_errors": res.get("console_errors", []),
                           "steps": res["steps"], "seconds": res.get("seconds")}
    if not res["gate"]:
        out.update(reward=0.0, F=0.0, V=0.0, states=[])
        if sdpo:
            from .sdpo import payload

            out["sdpo"] = payload(contract, contract_dir, res, budget=0)
        return out
    passed, total = replay.pass_counts(res["steps"])
    total = max(total, 1)
    states = [state_similarity(contract_dir / contract["s0"]["shot"], contract["s0"]["text"],
                               res["s0"].get("shot"), res["s0"]["text"])]
    for teacher, student in zip(contract["steps"], res["steps"]):
        states.append(state_similarity(contract_dir / teacher["shot"], teacher["state"]["text"],
                                       student.get("shot"), (student.get("state") or {}).get("text", "")))
    F = passed / total
    V_proxy = sum(s["sim"] for s in states) / len(states)
    # Smoke switch: skip OCR, DINOv2 and the MLLM judge. Gate and F stay real.
    if os.environ.get("WVRL_VISUAL_RANDOM", "").strip().lower() not in ("", "0", "false", "off"):
        V, pages = random.random(), []
    elif judge is None:
        visual = _reached_pages(contract, contract_dir, res, with_regions=regions)
        V, pages = visual["V"], visual["pages"]
        if regions:
            out["V_page"] = round(visual["V_page"], 4)
            out["regions"] = visual["regions"]
            out["V_region"] = None if visual["V_region"] is None else round(visual["V_region"], 4)
    else:
        shots = [res["s0"].get("shot")] + [s.get("shot") for s in res["steps"]]
        refs = [contract["s0"]["shot"]] + [s["shot"] for s in contract["steps"]]
        picked = page_states(contract)
        todo = [i for i in picked if shots[i]]
        verdicts = dict(zip(todo, judge.judge_pages([(contract_dir / refs[i], Path(shots[i])) for i in todo])))
        pages = [{"state": i, **(verdicts[i] if i in verdicts else {"score": 0.0, "missing_shot": True})}
                 for i in picked]
        V = sum(p["score"] for p in pages) / len(pages)
    out.update(F=round(F, 4), V=round(V, 4), V_proxy=round(V_proxy, 4),
               reward=round(W_FUNC * F + W_VIS * V, 4), states=states, pages=pages,
               passed=passed, total=total)
    if sdpo:
        region_rows = [] if judge is not None else _sdpo_regions(contract, contract_dir, res)
        if judge is None:
            out["regions"] = region_rows
        from .sdpo import payload

        out["sdpo"] = payload(contract, contract_dir, {**res, "gate": True}, region_rows)
    return out


def feedback_text(result: dict, contract: dict, *, max_steps: int = 8) -> str:
    """Tester-style report of what went wrong, without private selectors."""
    lines: list[str] = []
    if not result.get("gate"):
        lines.append("The page did not render usable content:")
        lines += [f"- {r}" for r in result.get("gate_reasons", [])]
        return "\n".join(lines)
    failed = [s for s in result["steps"] if not s["passed"]]
    lines.append(f"{result.get('passed', 0)} of {result.get('total', 0)} interaction checks passed.")
    by_id = {s["id"]: s for s in contract["steps"]}
    for s in failed[:max_steps]:
        intent = s.get("intent") or by_id.get(s["id"], {}).get("intent", "")
        lines.append(f"- Step \"{intent}\": " + "; ".join(s["failures"])[:400])
        for err in (s.get("runtime_errors") or [])[:1]:
            lines.append(f"  runtime error: {err[:200]}")
    if len(failed) > max_steps:
        lines.append(f"- ... and {len(failed) - max_steps} more failing steps")
    if result.get("pages"):
        shown = 0
        for page in result["pages"]:
            if page.get("missing_shot") or not page.get("reached", True) or shown >= 4:
                continue
            where = "On the initial page" if page["state"] == 0 else \
                f"After \"{result['steps'][page['state'] - 1].get('intent')}\""
            if "block" in page and page.get("score", 1.0) <= 0.5:
                lines.append(
                    f"- {where} does not match the reference page "
                    f"(block {page['block']:.2f}, low-level visual {page['lvs']:.2f})."
                )
                shown += 1
                continue
            weak = [c for c in page.get("components", []) if c["score"] <= 0.5]
            for c in weak[:2]:
                lines.append(f"- {where}, the {c['name']} differs from the design: {c['reason']}")
                shown += 1
            if page.get("aesthetics", 1.0) <= 0.5:
                lines.append(f"- {where}, visual quality issue: {page.get('aesthetics_reason', '')}")
                shown += 1
    else:
        low = [(st, s) for st, s in zip(result.get("states", [])[1:], result["steps"]) if st["sim"] < 0.45]
        for st, s in low[:3]:
            lines.append(f"- After \"{s.get('intent')}\" the page looks different from the expected design "
                         f"(visual match {st['image']:.2f}, text match {st['text']:.2f}).")
    if result.get("console_errors"):
        lines.append(f"- Console error: {result['console_errors'][0][:200]}")
    return "\n".join(lines)
