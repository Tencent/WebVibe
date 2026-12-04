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

from typing import Iterable

import deepspeed
import torch
from deepspeed.runtime.engine import DeepSpeedEngine
from torch.distributed.device_mesh import DeviceMesh
from vllm import LLM

from ...utils.model_utils import print_gpu_memory_usage
from .fsdp_vllm import FSDPVLLMShardingManager


class DeepSpeedVLLMShardingManager(FSDPVLLMShardingManager):
    """Colocated vLLM sharding manager for a DeepSpeed ZeRO-3 actor."""

    def __init__(
        self,
        module: DeepSpeedEngine,
        inference_engine: LLM,
        device_mesh: DeviceMesh,
        rollout_seed: int = 1,
    ):
        super().__init__(
            module=module,
            inference_engine=inference_engine,
            device_mesh=device_mesh,
            use_param_offload=False,
            rollout_seed=rollout_seed,
        )

    def _make_weight_iterator(self, actor_weights: dict[str, torch.Tensor]) -> Iterable[tuple[str, torch.Tensor]]:
        # Gathering is collective, so every rank must walk the same keys in the same order.
        for name, tensor in actor_weights.items():
            with torch.no_grad(), deepspeed.zero.GatheredParameters([tensor]):
                full_tensor = tensor.detach().clone()

            yield name, full_tensor

    def _sync_weight_to_vllm(self):
        hf_model = self.module.module
        actor_weights = self._rename_weight_keys(hf_model.state_dict(keep_vars=True), hf_model)
        model = self.inference_engine.llm_engine.model_executor.driver_worker.worker.model_runner.model
        weight_iterator = self._make_weight_iterator(actor_weights)
        model.load_weights(weight_iterator)
        for _ in weight_iterator:
            pass

        del actor_weights
        torch.cuda.empty_cache()
        print_gpu_memory_usage("After sync model weights in sharding manager")
