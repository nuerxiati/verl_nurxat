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
import logging
import os

from verl.trainer.ppo.v1.trainer_base import PPOTrainer, register_trainer
from verl.utils.profiler import marked_timer

logger = logging.getLogger(__name__)
logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "INFO"))


@register_trainer("sync")
class PPOTrainerSync(PPOTrainer):
    """Synchronous PPO trainer
    1. Trainer and rollout are colocated
    2. Partial rollout is disabled
    """

    def on_init_end(self):
        # update weights after loading checkpoint
        # [MY_ENV_DSV41_GATE_BIAS_DEBUG] 记录 init 同步阶段：证明首次 rollout 前是否会覆盖本地权重。
        _gbd = None
        if os.environ.get("MY_ENV_DSV41_GATE_BIAS_DEBUG") == "1":
            try:
                import gate_bias_debug as _gbd
                _gbd.sync_phase("init_begin", self.global_steps)
            except ImportError:
                _gbd = None
        self.checkpoint_manager.update_weights(self.global_steps)
        if _gbd is not None:
            _gbd.sync_phase("init_end", self.global_steps)

    def on_step_end(self):
        with marked_timer("update_weights", self.timing_raw, color="red"):
            # [MY_ENV_DSV41_GATE_BIAS_DEBUG] 记录每个 step 的同步阶段。
            _gbd = None
            if os.environ.get("MY_ENV_DSV41_GATE_BIAS_DEBUG") == "1":
                try:
                    import gate_bias_debug as _gbd
                    _gbd.sync_phase("step_end_begin", self.global_steps)
                except ImportError:
                    _gbd = None
            # wake up all replicas to update weights
            self.checkpoint_manager.update_weights(self.global_steps)
            if _gbd is not None:
                _gbd.sync_phase("step_end_end", self.global_steps)

    def on_sample_end(self):
        # sleep all replicas to discard weights and kv cache
        # [sleep-debug] temporary instrumentation, see wiki/worklog_dsv41_direct_shard_load.md
        logger.warning(
            "[sleep-debug] on_sample_end: entering, %d replica(s) in checkpoint_manager",
            len(self.checkpoint_manager.replicas),
        )
        self.checkpoint_manager.sleep_replicas()
        logger.warning("[sleep-debug] on_sample_end: sleep_replicas returned")
        if self.curr_step_profile:
            self._stop_rollout_profiling()
