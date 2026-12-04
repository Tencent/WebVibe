"""Launch Interactive-SDPO.

    python -m webvibe_rl.launch -- --config ... --model ... --run

The training environment is applied in this process, then execution switches
to ``verl.trainer.main``. ``scripts/train.sh`` is the normal way to call this.
"""
from __future__ import annotations

import argparse
import os
import shlex
import sys
from pathlib import Path

import yaml

from .modes import environment, hook_keys

_PROTECTED_OVERRIDES = {
    "config",
    "data.train_files",
    "data.val_files",
    "trainer.n_gpus_per_node",
    "trainer.nnodes",
    "trainer.save_checkpoint_path",
    "worker.actor.model.model_path",
    "worker.actor.model.tokenizer_path",
}


def _help() -> str:
    return "\n".join([
        "Usage: python -m webvibe_rl.launch -- [verl arguments]",
        "",
        "Trains Interactive-SDPO. Prints the command unless you pass --run.",
    ])


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="webvibe-train")
    parser.add_argument("--config", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--train-data", required=True)
    parser.add_argument("--val-data", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--nodes", type=int, default=1)
    parser.add_argument("--gpus", "--gpus-per-node", dest="gpus_per_node", type=int, default=8)
    parser.add_argument("--set", dest="overrides", action="append", default=[])
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", dest="dry_run", action="store_true")
    mode.add_argument("--run", dest="dry_run", action="store_false")
    parser.set_defaults(dry_run=True)
    return parser


def _existing(value: str, label: str, *, kind: str) -> Path:
    path = Path(value).expanduser().resolve()
    if not path.exists():
        raise SystemExit(f"{label} does not exist: {path}")
    if kind == "file" and not path.is_file():
        raise SystemExit(f"{label} must be a file: {path}")
    if kind == "directory" and not path.is_dir():
        raise SystemExit(f"{label} must be a directory: {path}")
    return path


def _method(config: Path) -> str:
    payload = yaml.safe_load(config.read_text(encoding="utf-8"))
    algorithm = payload.get("algorithm") if isinstance(payload, dict) else None
    name = ""
    if isinstance(algorithm, dict):
        name = str(algorithm.get("name", "")).strip()
    if not name:
        raise SystemExit(f"config must define algorithm.name: {config}")
    return name


def _overrides(values: list[str]) -> list[str]:
    overrides = []
    for value in values:
        key, separator, raw_value = value.partition("=")
        key = key.strip()
        if not separator or not key or not raw_value.strip():
            raise SystemExit(f"--set expects KEY=VALUE, got: {value!r}")
        if key in _PROTECTED_OVERRIDES:
            raise SystemExit(f"use the dedicated option instead of --set for {key}")
        overrides.append(f"{key}={raw_value}")
    return overrides


def build_command(argv: list[str]) -> tuple[list[str], str, bool]:
    namespace = _parser().parse_args(argv)
    config = _existing(namespace.config, "config", kind="file")
    model = _existing(namespace.model, "model", kind="directory")
    train_data = _existing(namespace.train_data, "training data", kind="file")
    val_data = _existing(namespace.val_data, "validation data", kind="file")
    if namespace.nodes <= 0 or namespace.gpus_per_node <= 0:
        raise SystemExit("--nodes and --gpus must be positive")
    command = [
        sys.executable,
        "-m",
        "verl.trainer.main",
        f"config={config}",
        *_overrides(namespace.overrides),
        f"worker.actor.model.model_path={model}",
        f"worker.actor.model.tokenizer_path={model}",
        f"data.train_files={train_data}",
        f"data.val_files={val_data}",
        f"trainer.save_checkpoint_path={namespace.output}",
        f"trainer.nnodes={namespace.nodes}",
        f"trainer.n_gpus_per_node={namespace.gpus_per_node}",
    ]
    return command, _method(config), namespace.dry_run


def main(argv: list[str] | None = None) -> None:
    argv = list(sys.argv if argv is None else argv)
    if len(argv) < 2 or argv[1] in {"-h", "--help"}:
        print(_help())
        raise SystemExit(0 if len(argv) >= 2 else 2)
    rest = argv[1:]
    if rest[:1] == ["--"]:
        rest = rest[1:]
    for key in hook_keys():
        os.environ.pop(key, None)
    os.environ.update(environment())
    command, method, dry_run = build_command(rest)
    print(f"method={method} mode={'dry-run' if dry_run else 'run'}")
    print(shlex.join(command))
    if dry_run:
        return
    os.execv(sys.executable, command)


if __name__ == "__main__":
    main()
