"""Training modes. ``scripts/train.sh <mode>`` is the only switch.

e1  GRPO
e2  e1 + one verified self-repair per group, detached from the baseline
e3  e2 + diff token credit on the repaired (negative) row
e4  e3's credit, but only on hunks a fresh replay says actually helped
e5  e4 + self-distillation. Refused at launch: the actor loss is not wired.
e6  e2 with the oracle anchor divided by the group's on-policy reward std,
    so it is on the same z-score scale as the policy rows
e7  e2 with OraRL's own scale: raw r - mean advantages and the directional gain
e1-1  e1 with in-page states also scored visually on the region their checks point at
e1-2  e1-1 + token credit on the code behind failed or off-looking steps
      (React handler and rendering components), weights not renormalized
e1-3  e1 + the actor rereads each rollout with the interaction trace
      (expected change vs observed change, blamed lines). Reward is unchanged.
      WVRL_SDPO_IMAGES (default 1) adds that many worst-step transition shots.
e1-4  e1-3, but the teacher also sees this rollout's page screenshots in
      the same order as the reference screenshots, then the interaction trace.
      A page that did not render gets the error text and no student image.
      Every rollout is distilled. Named tokens take half of each row's KL.
      The interaction trace is not clipped.
negrl      e1 + one offline repetition loop per group with negative token
           advantages on the loop, paired with the gold continuation at the
           same point (positive window). Both rows stay out of the baseline.
           Needs work/negrl/negatives.jsonl from scripts/build_negrl.py.
negrl-neg  negrl without the gold window
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Mode:
    name: str
    repair: bool
    credit: str
    distill: bool
    summary: str
    sigma_anchor: bool = False
    raw_advantage: bool = False
    region_visual: bool = False
    blame: bool = False
    sdpo: bool = False
    sdpo_focus: bool = False
    negrl: str = ""


MODES: dict[str, Mode] = {
    "e1": Mode("e1", False, "none", False, "GRPO"),
    "e1-1": Mode("e1-1", False, "none", False, "e1 + region visual score on in-page states",
                 region_visual=True),
    "e1-2": Mode("e1-2", False, "blame", False, "e1-1 + unnormalized credit on blamed code lines",
                 region_visual=True, blame=True),
    "e1-3": Mode("e1-3", False, "none", False,
                 "e1 + self-distillation on the interaction trace",
                 sdpo=True, blame=True),
    "e1-4": Mode("e1-4", False, "none", False,
                 "e1-3 + student page screenshots aligned with the reference screenshots",
                 sdpo=True, blame=True, sdpo_focus=True),
    "e2": Mode("e2", True, "none", False, "GRPO + verified repair oracle"),
    "e3": Mode("e3", True, "diff", False, "e2 + diff token credit"),
    "e4": Mode("e4", True, "hunk", False, "e3 with hunk replay verification"),
    "e5": Mode("e5", True, "hunk", True, "e4 + self-distillation (not wired)"),
    "e6": Mode("e6", True, "none", False, "e2 + oracle anchor on the z-score scale",
               sigma_anchor=True),
    "e7": Mode("e7", True, "none", False, "e2 + raw advantages and directional gain (OraRL scale)",
               raw_advantage=True),
    "negrl": Mode("negrl", False, "none", False,
                  "e1 + offline loop row (negative) paired with the gold window (positive)",
                  negrl="paired"),
    "negrl-neg": Mode("negrl-neg", False, "none", False, "e1 + offline loop row only",
                      negrl="negative"),
}

_HOOK_KEYS = (
    "WVRL_MODE",
    "WVRL_EXPERIMENT",
    "WVRL_CREDIT",
    "WVRL_POST_REWARD_HOOK",
    "WVRL_POST_ADVANTAGE_HOOK",
    "WVRL_DETACHED_ORACLE",
    "WVRL_RETURN_FEEDBACK",
    "WVRL_SCALE_REWARDS",
    "WVRL_DIRECTIONAL_GAIN",
    "WVRL_ORACLE_SIGMA_NORM",
    "WVRL_VISUAL_REGION",
    "WVRL_BLAME",
    "WVRL_CREDIT_NORMALIZE",
    "WVRL_SDPO",
    "WVRL_SDPO_COEF",
    "WVRL_SDPO_MAX_TOKENS",
    "WVRL_SDPO_FAIL_ONLY",
    "WVRL_SDPO_FOCUS",
    "WVRL_SDPO_WINDOW",
    "WVRL_SDPO_TRACE",
    "WVRL_SDPO_IMAGES",
    "WVRL_SDPO_SHOTS",
    "WVRL_SDPO_RHO",
    "WVRL_SDPO_IS_CLIP",
    "WVRL_SDPO_SYNC_COLLECTIVES",
    "WVRL_SDPO_MAX_LEN",
    "WVRL_SDPO_CHARS",
    "WVRL_BLAME_IOU",
    "WVRL_NEGRL_PAIRED",
)


class ModeError(SystemExit):
    """Raised for an unknown mode or one that cannot be launched yet."""


def get(name: str) -> Mode:
    try:
        return MODES[name]
    except KeyError as error:
        known = ", ".join(MODES)
        raise ModeError(f"unknown mode {name!r}; choose one of: {known}") from error


def environment(mode: Mode) -> dict[str, str]:
    """Environment the training config interpolates. e1 clears the hooks."""
    if mode.distill:
        raise ModeError(
            "e5（自蒸馏）的损失还没有接到 actor 上，所以不能启动。"
            "可选模式：e1、e2、e3、e4、e6、e7。"
        )
    env = {
        "WVRL_MODE": mode.name,
        "WVRL_EXPERIMENT": f"webvibe-{mode.name}",
        "WVRL_CREDIT": mode.credit,
        "WVRL_POST_REWARD_HOOK": "none",
        "WVRL_POST_ADVANTAGE_HOOK": "none",
        "WVRL_DETACHED_ORACLE": "false",
        "WVRL_RETURN_FEEDBACK": "",
        "WVRL_SCALE_REWARDS": "false" if mode.raw_advantage else "true",
        "WVRL_DIRECTIONAL_GAIN": "true" if mode.raw_advantage else "false",
        "WVRL_ORACLE_SIGMA_NORM": "true" if mode.sigma_anchor else "false",
        "WVRL_VISUAL_REGION": "1" if mode.region_visual else "0",
        "WVRL_BLAME": "1" if mode.blame else "0",
        "WVRL_CREDIT_NORMALIZE": "0" if mode.blame and not mode.sdpo else "1",
        "WVRL_SDPO": "1" if mode.sdpo else "0",
    }
    if mode.repair:
        env.update({
            "WVRL_POST_REWARD_HOOK": "webvibe_rl.hooks:after_reward",
            "WVRL_POST_ADVANTAGE_HOOK": "webvibe_rl.hooks:after_advantage",
            "WVRL_DETACHED_ORACLE": "true",
            "WVRL_RETURN_FEEDBACK": "1",
        })
    if mode.sdpo:
        env.update({
            "WVRL_POST_REWARD_HOOK": "webvibe_rl.hooks:after_reward_sdpo",
            "WVRL_POST_ADVANTAGE_HOOK": "none",
            "WVRL_SDPO_SYNC_COLLECTIVES": "1",
        })
    elif mode.blame:
        env.update({
            "WVRL_POST_REWARD_HOOK": "webvibe_rl.hooks:after_reward_blame",
            "WVRL_POST_ADVANTAGE_HOOK": "webvibe_rl.hooks:after_advantage",
        })
    if mode.sdpo_focus:
        env.update({
            "WVRL_SDPO_TRACE": "1",
            "WVRL_SDPO_IMAGES": "0",
            "WVRL_SDPO_SHOTS": "1",
            "WVRL_SDPO_MAX_TOKENS": "0",
            "WVRL_SDPO_RHO": "0.5",
            "WVRL_SDPO_IS_CLIP": "2",
            "WVRL_SDPO_MAX_LEN": "65536",
            "WVRL_SDPO_CHARS": "0",
            "WVRL_BLAME_IOU": "1",
        })
    if mode.negrl:
        env.update({
            "WVRL_POST_REWARD_HOOK": "webvibe_rl.hooks:after_reward_negrl",
            "WVRL_POST_ADVANTAGE_HOOK": "webvibe_rl.hooks:after_advantage_negrl",
            "WVRL_NEGRL_PAIRED": "1" if mode.negrl == "paired" else "0",
        })
    return env


def hook_keys() -> tuple[str, ...]:
    return _HOOK_KEYS
