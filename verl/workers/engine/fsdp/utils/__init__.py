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

def split_fused_expert_tensor(name: str, tensor, first_expert_id: int = 0):
    """Expand one packed expert tensor into vLLM's per-expert checkpoint keys.

    ``name`` ends with the packed parameter name (``...experts.gate_up_proj`` or
    ``...experts.down_proj``) and ``tensor`` carries ``[num_experts, ...]`` rows.
    ``first_expert_id`` is the global id of ``tensor[0]`` so blocked exports keep
    the checkpoint's global expert numbering.
    """
    if tensor.dim() != 3:
        return None

    if name.endswith(".mlp.experts.gate_up_proj"):
        gate, up = tensor.chunk(2, dim=1)
        base = name.removesuffix(".gate_up_proj")
        return [
            entry
            for expert_id in range(tensor.size(0))
            for entry in (
                (f"{base}.{first_expert_id + expert_id}.gate_proj.weight", gate[expert_id].contiguous()),
                (f"{base}.{first_expert_id + expert_id}.up_proj.weight", up[expert_id].contiguous()),
            )
        ]

    if name.endswith(".mlp.experts.down_proj"):
        base = name.removesuffix(".down_proj")
        return [
            (f"{base}.{first_expert_id + expert_id}.down_proj.weight", tensor[expert_id].contiguous())
            for expert_id in range(tensor.size(0))
        ]

    if name.endswith(".ffn.experts.gate_up_proj"):
        gate, up = tensor.chunk(2, dim=1)
        base = name.removesuffix(".gate_up_proj")
        return [
            entry
            for expert_id in range(tensor.size(0))
            for entry in (
                (f"{base}.{first_expert_id + expert_id}.w1.weight", gate[expert_id].contiguous()),
                (f"{base}.{first_expert_id + expert_id}.w3.weight", up[expert_id].contiguous()),
            )
        ]

    if name.endswith(".ffn.experts.down_proj"):
        base = name.removesuffix(".down_proj")
        return [
            (f"{base}.{first_expert_id + expert_id}.w2.weight", tensor[expert_id].contiguous())
            for expert_id in range(tensor.size(0))
        ]

    return None
