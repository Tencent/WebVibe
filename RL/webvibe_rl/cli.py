"""Single-site entry points run in their own process (see scripts/parallel.py).

    python -m webvibe_rl.cli compile SITE OUT_DIR
    python -m webvibe_rl.cli sanity SITE CONTRACT_DIR OTHER_SITE
    python -m webvibe_rl.cli score SITE CONTRACT_DIR HTML_FILE SHOTS_DIR
    python -m webvibe_rl.cli regions SITE CONTRACT_DIR

Each prints one JSON line on stdout.  `score` computes V with OCR and DINOv2.
`regions` stores the teacher region crops that WVRL_VISUAL_REGION needs
under work/regions/SITE (WVRL_REGIONS_ROOT overrides).
WVRL_JUDGE=on uses the MLLM judge instead; a judge failure exits non-zero
so the sample is recorded as a scorer error, not as reward 0.
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

from .browser import chromium
from .paths import Site


def _compile(site_id: str, out_dir: str) -> dict:
    t = time.time()
    res = __import__("webvibe_rl.compile", fromlist=["compile_site"]).compile_site(Site(site_id), Path(out_dir))
    bad = [s["id"] for s in res["steps"] if not s["teacher_ok"]]
    return {"site_id": site_id, "steps": res["steps_total"], "teacher_ok": res["teacher_steps_ok"],
            "teacher_bad": bad, "seconds": round(time.time() - t, 1)}


def _summary(r: dict) -> dict:
    return {"reward": r["reward"], "F": r["F"], "V": r["V"], "gate": r["gate"],
            "fails": [s["id"] for s in r["steps"] if not s["passed"]]}


def _sanity(site_id: str, contract_dir: str, other_id: str) -> dict:
    from . import reward, variants
    site, cdir = Site(site_id), Path(contract_dir)
    contract = json.loads((cdir / "semantic_contract.json").read_text())
    html = site.teacher_html.read_text()
    stripped, remaining = variants.strip_ids(html)
    cases = {
        "teacher": html,
        "stripped": stripped,
        "no_clicks": variants.break_clicks(stripped),
        "no_routes": variants.break_routes(stripped),
        "cross_site": variants.strip_ids(Site(other_id).teacher_html.read_text())[0],
        "blank": variants.blank(html),
    }
    out = {"site_id": site_id, "steps": len(contract["steps"]), "remaining_ids": remaining,
           "teacher_ok": sum(1 for s in contract["steps"] if s["teacher_ok"])}
    t = time.time()
    with chromium() as browser:
        for name, variant in cases.items():
            # Cross-site pages use their own asset names, so they load the other site's resources.
            resources = Site(other_id).resources_dir if name == "cross_site" else site.resources_dir
            shots = cdir / "sanity" / name
            try:
                out[name] = _summary(reward.score(variant, contract, cdir, resources,
                                                  shots_dir=shots, browser=browser))
            except Exception as error:  # noqa: BLE001 - report and keep the other variants
                out[name] = {"error": f"{type(error).__name__}: {str(error)[:200]}"}
    out["seconds"] = round(time.time() - t, 1)
    return out


def _score(site_id: str, contract_dir: str, html_file: str, shots_dir: str) -> dict:
    from . import blame, credit, region, reward
    from .judge import Judge
    site, cdir = Site(site_id), Path(contract_dir)
    contract = json.loads((cdir / "semantic_contract.json").read_text())
    response = Path(html_file).read_text()
    html = reward.extract_html(response)
    use_judge = os.environ.get("WVRL_JUDGE", "off") not in ("0", "false", "off") and os.environ.get("WVRL_JUDGE_BASE_URL")
    judge = Judge() if use_judge else None
    want_blame = os.environ.get("WVRL_BLAME", "") not in ("", "0", "false")
    want_sdpo = os.environ.get("WVRL_SDPO", "") not in ("", "0", "false")
    res = reward.score(html, contract, cdir, site.resources_dir,
                       shots_dir=Path(shots_dir) if shots_dir != "-" else None, judge=judge,
                       regions=region.enabled(), trace=want_blame, sdpo=want_sdpo)
    res["feedback"] = reward.feedback_text(res, contract)
    if want_blame or want_sdpo:
        res["credit"] = credit.encode_responsibility(blame.responsibility(response, html, res))
    return res


def _regions(site_id: str, contract_dir: str) -> dict:
    """Teacher region boxes and crops for e1-1."""
    from . import region
    site, cdir = Site(site_id), Path(contract_dir)
    t = time.time()
    contract = json.loads((cdir / "semantic_contract.json").read_text())
    raw = json.loads(site.contract_path.read_text(encoding="utf-8"))
    out = region.backfill(site.teacher_html.read_text(encoding="utf-8"), site.resources_dir,
                          raw, contract, cdir)
    return {"site_id": site_id, **out, "seconds": round(time.time() - t, 1)}


def main() -> None:
    cmd, *args = sys.argv[1:]
    fn = {"compile": _compile, "sanity": _sanity, "score": _score, "regions": _regions}[cmd]
    print(json.dumps(fn(*args), ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
