# Copyright 2024 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import os
from typing import Optional, Union

import torch
import torch.distributed as dist
from deepspeed.runtime.engine import DeepSpeedEngine
from transformers import PreTrainedModel, PreTrainedTokenizer, ProcessorMixin

from .checkpoint_manager import BaseCheckpointManager


DEEPSPEED_CHECKPOINT_TAG = "deepspeed"


class DeepSpeedCheckpointManager(BaseCheckpointManager):
    """
    A checkpoint manager for a DeepSpeed ZeRO-3 engine. Under ``path`` we save
    - ``deepspeed/``: partitioned model and optimizer states written by ``engine.save_checkpoint``
    - ``extra_state_world_size_{W}_rank_{R}.pt``: lr_scheduler and rng states
    - ``huggingface/``: consolidated bf16 weights, config and processor, loadable by ``from_pretrained``
    """

    def __init__(
        self,
        model: DeepSpeedEngine,
        optimizer: torch.optim.Optimizer,
        lr_scheduler: torch.optim.lr_scheduler.LRScheduler,
        processing_class: Union[PreTrainedTokenizer, ProcessorMixin],
    ):
        if not isinstance(model, DeepSpeedEngine):
            raise TypeError(f"DeepSpeedCheckpointManager expects a DeepSpeedEngine, got {type(model).__name__}.")

        super().__init__(model, optimizer, lr_scheduler, processing_class)

    def _extra_state_path(self, path: str) -> str:
        return os.path.join(path, f"extra_state_world_size_{self.world_size}_rank_{self.rank}.pt")

    def load_checkpoint(self, path: Optional[str] = None):
        if path is None:
            return

        print(f"[rank-{self.rank}]: Loading DeepSpeed states from {os.path.abspath(path)}.")
        load_path, _ = self.model.load_checkpoint(
            path,
            tag=DEEPSPEED_CHECKPOINT_TAG,
            load_module_strict=True,
            load_optimizer_states=True,
            load_lr_scheduler_states=False,
        )
        if load_path is None:
            raise FileNotFoundError(
                f"No DeepSpeed states under {os.path.join(path, DEEPSPEED_CHECKPOINT_TAG)}. Only the newest "
                "checkpoint keeps them when trainer.keep_optim_only_latest=true."
            )

        extra_path = self._extra_state_path(path)
        print(f"[rank-{self.rank}]: Loading extra_state from {os.path.abspath(extra_path)}.")
        extra_state_dict = torch.load(extra_path, weights_only=False)
        self.lr_scheduler.load_state_dict(extra_state_dict["lr_scheduler"])
        if "rng" in extra_state_dict:
            self.load_rng_state(extra_state_dict["rng"])

    def save_checkpoint(self, path: str, save_model_only: bool = False):
        path = self.local_mkdir(path)
        dist.barrier()

        if not save_model_only:
            print(f"[rank-{self.rank}]: Saving DeepSpeed states to {os.path.abspath(path)}.")
            self.model.save_checkpoint(path, tag=DEEPSPEED_CHECKPOINT_TAG, save_latest=False)
            extra_path = self._extra_state_path(path)
            extra_state_dict = {
                "lr_scheduler": self.lr_scheduler.state_dict(),
                "rng": self.get_rng_state(),
            }
            temporary = f"{extra_path}.tmp"
            torch.save(extra_state_dict, temporary)
            os.replace(temporary, extra_path)

        # Collective: every rank contributes its partitions, only rank 0 receives the full state dict.
        state_dict = self.model._zero3_consolidated_16bit_state_dict()
        if self.rank == 0:
            hf_path = os.path.join(path, "huggingface")
            os.makedirs(hf_path, exist_ok=True)
            hf_model = self.model.module
            assert isinstance(hf_model, PreTrainedModel)
            print(f"[rank-{self.rank}]: Saving huggingface weights to {os.path.abspath(hf_path)}.")
            # Module names already match the original checkpoint. Reverting the load-time renaming would apply the
            # qwen3_5_text rule to the whole VLM and rename model.visual.* to model.language_model.visual.*.
            hf_model.save_pretrained(hf_path, state_dict=state_dict, save_original_format=False)
            hf_model.generation_config.save_pretrained(hf_path)
            self.processing_class.save_pretrained(hf_path)

        del state_dict
        dist.barrier()
