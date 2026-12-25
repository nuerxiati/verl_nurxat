# Copyright 2025 Bytedance Ltd. and/or its affiliates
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

"""DSV41 end-to-end memory snapshot helpers.

Recording is driven by VERL_DSV41_MEM_SNAPSHOT_STEP / VERL_DSV41_MEM_SNAPSHOT_DIR.
The sampler itself lives in verl.utils.profiler.memory_utils.
"""

import logging
import os
from pathlib import Path

from verl.utils.distributed.device import get_torch_device
from verl.utils.profiler.memory_utils import MemorySnapshotSampler, enable_memory_visualize

logger = logging.getLogger(__file__)
logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "WARN"))

_mem_snapshot_recording = False


def start_mem_snapshot_recording(
    context: str = "all",
    stacks: str = "python",
    trace_alloc_max_entries: int = 200_000,
    stack_depth: int = 32,
) -> bool:
    """Idempotently enable allocator memory-history recording in this process."""
    global _mem_snapshot_recording
    if _mem_snapshot_recording:
        return True
    try:
        enable_memory_visualize(
            context=context,
            stacks=stacks,
            trace_alloc_max_entries=trace_alloc_max_entries,
            stack_depth=stack_depth,
        )
        _mem_snapshot_recording = True
    except Exception as e:
        logger.warning(f"[mem_snapshot] failed to start memory history recording: {e}")
    return _mem_snapshot_recording


def stop_mem_snapshot_recording() -> None:
    """Stop allocator memory-history recording in this process."""
    global _mem_snapshot_recording
    if not _mem_snapshot_recording:
        return
    try:
        device = get_torch_device()
        if device.is_available():
            device.memory._record_memory_history(enabled=None)
    except Exception as e:
        logger.warning(f"[mem_snapshot] failed to stop memory history recording: {e}")
    _mem_snapshot_recording = False


def dump_mem_snapshot(tag: str, out_dir: str | None = None, sub_dir: str | None = None) -> Path | None:
    """Dump recorded allocator history to ``<out_dir>/<sub_dir>/<tag>_rank*_pid*.pickle``."""
    out_dir = out_dir or os.environ.get("VERL_DSV41_MEM_SNAPSHOT_DIR") or "./mem_snapshots"
    try:
        return MemorySnapshotSampler().dump_memory_snapshot(out_dir=out_dir, tag=tag, sub_dir=sub_dir)
    except Exception as e:
        logger.warning(f"[mem_snapshot] dump failed (tag={tag}): {e}")
        return None
