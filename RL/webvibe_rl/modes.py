"""Interactive-SDPO settings applied by ``scripts/train.sh``.

The actor rereads each rollout with that rollout's page screenshots, in the
same order as the reference screenshots, then the interaction trace. A page
that did not render gets the error text and no student image. Every rollout
is distilled. Named tokens take half of each row's KL. The interaction trace
is not clipped. The reward stays the replay score.
"""
from __future__ import annotations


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


def environment() -> dict[str, str]:
    """Environment the training config interpolates."""
    return {
        "WVRL_MODE": "interactive-sdpo",
        "WVRL_EXPERIMENT": "webvibe-interactive-sdpo",
        "WVRL_CREDIT": "none",
        "WVRL_POST_REWARD_HOOK": "webvibe_rl.hooks:after_reward_sdpo",
        "WVRL_POST_ADVANTAGE_HOOK": "none",
        "WVRL_DETACHED_ORACLE": "false",
        "WVRL_RETURN_FEEDBACK": "",
        "WVRL_SCALE_REWARDS": "true",
        "WVRL_DIRECTIONAL_GAIN": "false",
        "WVRL_ORACLE_SIGMA_NORM": "false",
        "WVRL_VISUAL_REGION": "0",
        "WVRL_BLAME": "1",
        "WVRL_CREDIT_NORMALIZE": "1",
        "WVRL_SDPO": "1",
        "WVRL_SDPO_SYNC_COLLECTIVES": "1",
        "WVRL_SDPO_TRACE": "1",
        "WVRL_SDPO_IMAGES": "0",
        "WVRL_SDPO_SHOTS": "1",
        "WVRL_SDPO_MAX_TOKENS": "0",
        "WVRL_SDPO_RHO": "0.5",
        "WVRL_SDPO_IS_CLIP": "2",
        "WVRL_SDPO_MAX_LEN": "65536",
        "WVRL_SDPO_CHARS": "0",
        "WVRL_BLAME_IOU": "1",
    }


def hook_keys() -> tuple[str, ...]:
    return _HOOK_KEYS
