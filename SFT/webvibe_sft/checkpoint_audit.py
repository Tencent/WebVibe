"""Validate full ZeRO checkpoints and exercise exact optimizer restoration."""

import hashlib
import json
import os
from pathlib import Path


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


def digest(value):
    import numpy as np
    import torch

    result = hashlib.sha256()

    def add(item):
        if torch.is_tensor(item):
            array = item.detach().cpu().contiguous().numpy()
            result.update(str((str(item.dtype), tuple(item.shape))).encode())
            result.update(memoryview(array).cast("B"))
        elif isinstance(item, np.ndarray):
            result.update(str((str(item.dtype), item.shape)).encode())
            result.update(memoryview(np.ascontiguousarray(item)).cast("B"))
        elif isinstance(item, dict):
            for key in sorted(item, key=lambda key: (type(key).__name__, str(key))):
                add(key)
                add(item[key])
        elif isinstance(item, (tuple, list)):
            result.update(type(item).__name__.encode())
            for element in item:
                add(element)
        else:
            result.update(repr(item).encode())
        result.update(b"\0")

    add(value)
    return result.hexdigest()


def optimizer_payload(state):
    return {key: state[key] for key in ("optimizer_state_dict", "fp32_flat_groups")}


def validate_files(checkpoint, world_size):
    checkpoint = Path(checkpoint)
    step = int(checkpoint.name.removeprefix("checkpoint-"))
    trainer = json.loads((checkpoint / "trainer_state.json").read_text())
    assert trainer["global_step"] == step
    index = checkpoint / "model.safetensors.index.json"
    weights = set(json.loads(index.read_text())["weight_map"].values()) if index.exists() else {"model.safetensors"}
    required = ["config.json", "args.json", "scheduler.pt", "latest", *weights]
    for rank in range(world_size):
        required.extend([
            f"rng_state_{rank}.pth",
            f"global_step{step}/zero_pp_rank_{rank}_mp_rank_00_model_states.pt",
            f"global_step{step}/bf16_zero_pp_rank_{rank}_mp_rank_00_optim_states.pt",
        ])
    missing = [name for name in required if not (checkpoint / name).is_file()
               or (checkpoint / name).stat().st_size == 0]
    assert not missing, f"Incomplete checkpoint: {missing}"
    assert (checkpoint / "latest").read_text().strip() == f"global_step{step}"
    return {"step": step, "world_size": world_size, "complete": True,
            "files": {name: (checkpoint / name).stat().st_size for name in required}}


def install_on(module):
    from functools import wraps

    cls = module.SwiftSft
    if getattr(cls, "_webvibe_checkpoint_audit", False):
        return
    original_train = cls.train

    @wraps(original_train)
    def train(self, trainer):
        import torch
        import torch.distributed as dist
        from transformers import TrainerCallback

        mode = os.environ.get("WEBVIBE_CHECKPOINT_SMOKE_MODE", "")
        evidence = Path(os.environ.get("WEBVIBE_CHECKPOINT_EVIDENCE", trainer.args.output_dir))
        rank = dist.get_rank() if dist.is_initialized() else 0
        world_size = dist.get_world_size() if dist.is_initialized() else 1
        resume = getattr(self.args, "resume_from_checkpoint", None)

        if resume:
            validate_files(resume, world_size)

        class Audit(TrainerCallback):
            def on_train_begin(self, args, state, control, **kwargs):
                if mode != "resume":
                    return
                expected = json.loads((evidence / f"saved_rank_{rank}.json").read_text())
                actual = optimizer_payload(trainer.deepspeed.optimizer.state_dict())
                actual_digest = digest(actual)
                assert actual_digest == expected["optimizer_sha256"], f"Rank {rank}: optimizer differs after restore"
                assert state.global_step == expected["step"] == 1
                scheduler = trainer.lr_scheduler.state_dict()
                assert digest(scheduler) == expected["scheduler_sha256"], f"Rank {rank}: scheduler differs"
                write(evidence / f"restored_rank_{rank}.json", {
                    "rank": rank, "step": state.global_step, "optimizer_sha256": actual_digest,
                    "scheduler_sha256": digest(scheduler), "exact_optimizer_match": True,
                })

            def on_step_end(self, args, state, control, **kwargs):
                if state.global_step == 1:
                    control.should_save = True
                return control

            def on_save(self, args, state, control, **kwargs):
                checkpoint = Path(args.output_dir) / f"checkpoint-{state.global_step}"
                for relative in [
                    f"rng_state_{rank}.pth",
                    f"global_step{state.global_step}/zero_pp_rank_{rank}_mp_rank_00_model_states.pt",
                    f"global_step{state.global_step}/bf16_zero_pp_rank_{rank}_mp_rank_00_optim_states.pt",
                ]:
                    with (checkpoint / relative).open("rb") as file:
                        os.fsync(file.fileno())
                if dist.is_initialized():
                    dist.barrier()
                if rank == 0:
                    write(checkpoint / "full_state_audit.json", validate_files(checkpoint, world_size))
                if mode == "interrupt" and state.global_step == 1:
                    path = checkpoint / f"global_step1/bf16_zero_pp_rank_{rank}_mp_rank_00_optim_states.pt"
                    saved = torch.load(path, map_location="cpu", weights_only=False)["optimizer_state_dict"]
                    payload = optimizer_payload(saved)
                    moments = payload["optimizer_state_dict"]["state"]
                    assert moments, "Adam state is empty"
                    assert all("exp_avg" in item and "exp_avg_sq" in item for item in moments.values())
                    write(evidence / f"saved_rank_{rank}.json", {
                        "rank": rank, "step": 1, "optimizer_sha256": digest(payload),
                        "scheduler_sha256": digest(trainer.lr_scheduler.state_dict()),
                        "adam_state_entries": len(moments),
                    })
                    del saved, payload
                    if dist.is_initialized():
                        dist.barrier()
                    raise RuntimeError("WEBVIBE_EXPECTED_CHECKPOINT_INTERRUPT")

        trainer.add_callback(Audit())
        if mode == "resume":
            original_rng = trainer._load_rng_state

            def load_rng(checkpoint):
                import numpy as np
                import random

                original_rng(checkpoint)
                saved = torch.load(Path(checkpoint) / f"rng_state_{rank}.pth",
                                   map_location="cpu", weights_only=False)
                actual_cpu = torch.random.get_rng_state()
                assert torch.equal(actual_cpu, saved["cpu"])
                assert random.getstate() == saved["python"]
                assert digest(np.random.get_state()) == digest(saved["numpy"])
                if isinstance(saved["cuda"], list):
                    actual_cuda = torch.cuda.random.get_rng_state_all()
                    assert all(torch.equal(a, b) for a, b in zip(actual_cuda, saved["cuda"]))
                else:
                    assert torch.equal(torch.cuda.random.get_rng_state(), saved["cuda"])
                write(evidence / f"rng_restored_rank_{rank}.json",
                      {"rank": rank, "cpu_rng_match": True, "cuda_rng_match": True,
                       "python_rng_match": True, "numpy_rng_match": True})

            trainer._load_rng_state = load_rng
        return original_train(self, trainer)

    cls.train = train
    cls._webvibe_checkpoint_audit = True
