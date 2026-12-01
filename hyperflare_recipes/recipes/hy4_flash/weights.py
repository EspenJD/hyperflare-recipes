# SPDX-License-Identifier: Apache-2.0
"""Direct TP2 weight loader for Hy4-flash EXL3 Q1 into HyperFlare CoreStorage."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any

from safetensors import safe_open
import torch

from hyperflare_recipes.components.parallel import TensorParallelShard
from ignition.preparation.persistent import (
    allocated_tensor_bytes,
    persistent_copy,
    persistent_empty,
    persistent_zeros,
)
from ignition.preparation.tensor_metadata import record_numeric_tensor

from .config import ModelConfig

def hadamard_32(device=None, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    """Normalized 32x32 symmetric orthogonal Walsh-Hadamard matrix (H32^T = H32, H32^2 = I)."""
    h = torch.tensor([[1.0]], dtype=torch.float32, device=device)
    for _ in range(5):
        h = torch.cat((torch.cat((h, h), dim=1), torch.cat((h, -h), dim=1)), dim=0)
    return (h * (32.0 ** -0.5)).to(dtype).contiguous()


def _rotate_mla_weights_h32(w_uk: torch.Tensor, w_uv: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Fold block-diagonal H32 into absorbed MLA weights: w_uk @ H32 and H32 @ w_uv."""
    h32 = hadamard_32(device=w_uk.device, dtype=torch.float32)
    lh, nope, kv_rank = w_uk.shape
    vd = w_uv.shape[-1]
    nb = kv_rank // 32
    w_uk_rot = torch.matmul(w_uk.float().view(lh, nope, nb, 32), h32).view(lh, nope, kv_rank)
    w_uv_rot = torch.einsum("ij,lgjd->lgid", h32, w_uv.float().view(lh, nb, 32, vd)).reshape(lh, kv_rank, vd)
    return w_uk_rot.contiguous(), w_uv_rot.contiguous()



@dataclass(frozen=True)
class EXL3ExpertsWeight:
    """Contiguous TP2-channel-sharded EXL3 routed experts for one MoE layer."""
    K: int
    num_experts: int
    in_features: int
    local_inter: int
    out_features: int
    # Backing persistent buffers (keep alive so CoreStorage preserves them)
    g_trellis: torch.Tensor
    g_suh: torch.Tensor
    g_svh: torch.Tensor
    u_trellis: torch.Tensor
    u_suh: torch.Tensor
    u_svh: torch.Tensor
    d_trellis: torch.Tensor
    d_suh: torch.Tensor
    d_svh: torch.Tensor
    # Device int64[num_experts] pointer tables (stable virtual addresses in CoreStorage)
    ptrs_g_trellis: torch.Tensor
    ptrs_g_suh: torch.Tensor
    ptrs_g_svh: torch.Tensor
    ptrs_u_trellis: torch.Tensor
    ptrs_u_suh: torch.Tensor
    ptrs_u_svh: torch.Tensor
    ptrs_d_trellis: torch.Tensor
    ptrs_d_suh: torch.Tensor
    ptrs_d_svh: torch.Tensor


@dataclass(frozen=True)
class EngramLayerWeight:
    layer_idx: int
    in_host_ram: bool
    table_mem: torch.Tensor          # (local_rows, 98) uint8 (CUDA VRAM or UVA mapped host)
    host_region: Any                 # HostRegion handle when in_host_ram else None
    lookup_table: torch.Tensor       # (vocab_map,) int64 CUDA
    multipliers: torch.Tensor        # (3,) int64 CUDA
    local_primes: torch.Tensor       # (local_heads,) int64 CUDA
    local_offsets: torch.Tensor      # (local_heads,) int64 CUDA
    local_head_start: int
    local_head_count: int
    head_norm: torch.Tensor          # (local_heads, 96) BF16 CUDA
    vk_w: torch.Tensor               # (5 * 3072, 1536) BF16 CUDA [value; key_0..3]
    vk_b: torch.Tensor               # (5 * 3072,) BF16 CUDA [value_b; key_b_0..3]
    pre_gamma: torch.Tensor          # (3072,) BF16 CUDA
    norm_key: torch.Tensor           # (4, 3072) BF16 CUDA
    norm_query: torch.Tensor         # (4, 3072) BF16 CUDA
    hc_scale: torch.Tensor           # (4, ...) BF16 CUDA



@dataclass(frozen=True)
class VisionWeights:
    patch_weight: torch.Tensor       # (1152, 768) BF16
    patch_bias: torch.Tensor         # (1152,) BF16
    pos_embed: torch.Tensor          # (16384, 1152) BF16 (table[1:16385])
    layers: tuple[dict[str, torch.Tensor], ...]
    perceive_norm: torch.Tensor      # (1152,) BF16
    perceive_fc1_w: torch.Tensor     # (4608, 4608) BF16 (permuted from [4608, 1152, 2, 2])
    perceive_fc1_b: torch.Tensor     # (4608,) BF16
    perceive_fc2_w: torch.Tensor     # (3072, 4608) BF16
    perceive_fc2_b: torch.Tensor     # (3072,) BF16
    image_newline: torch.Tensor      # (3072,) BF16

@dataclass(frozen=True)
class DFlyWeights:
    enorm: torch.Tensor
    hnorm: torch.Tensor
    eh_proj: torch.Tensor
    fusion_gate: torch.Tensor
    layers: tuple[dict[str, Any], ...]
    final_norm: torch.Tensor
    corr_hidden_norm: torch.Tensor
    corr_embed_norm: torch.Tensor
    corr_h_gu: torch.Tensor          # (6144, 3072) FP16 [corr_gate_h; corr_up_h]
    corr_e_gu: torch.Tensor          # (6144, 3072) FP16 [corr_gate_e; corr_up_e]
    corr_down: torch.Tensor


@dataclass(frozen=True)
class ModelWeights:
    config: ModelConfig
    shard: TensorParallelShard
    embedding: torch.Tensor          # (vocab, 3072) BF16
    hc_head_fn: torch.Tensor         # (4, 12288) FP32
    hc_head_base: torch.Tensor       # (4,) FP32
    hc_head_scale: torch.Tensor      # (1,) FP32
    norm: torch.Tensor               # (3072,) BF16
    head: torch.Tensor               # (local_vocab, 3072) FP16
    layers: tuple[dict[str, Any], ...]
    engrams: dict[int, EngramLayerWeight]
    allocated_bytes: int
    mapped_host_bytes: int
    draft: Any = None
    dfly: DFlyWeights | None = None
    vision: VisionWeights | None = None

    @classmethod
    def load(
        cls,
        snapshot: str | Path,
        device: torch.device,
        *,
        shard: TensorParallelShard = TensorParallelShard(0, 1),
        core_storage=None,
        layer_subset: tuple[int, ...] | None = None,
        host_engram_layers: tuple[int, ...] = (31,),
        progress=None,
        load_dfly: bool = False,
        load_vision: bool = False,
    ) -> "ModelWeights":
        root = Path(snapshot).resolve()
        config = ModelConfig.load(root)
        index = json.loads((root / "model.safetensors.index.json").read_text())
        weight_map: dict[str, str] = index["weight_map"]
        handles: dict[str, Any] = {}

        def get_handle(filename: str):
            h = handles.get(filename)
            if h is None:
                h = safe_open(str(root / filename), framework="pt", device="cpu")
                handles[filename] = h
            return h

        def read_cpu(key: str, slc=None) -> torch.Tensor:
            h = get_handle(weight_map[key])
            if slc is None:
                return h.get_tensor(key)
            return h.get_slice(key)[slc]

        def alloc_weight(shape: tuple[int, ...], dtype: torch.dtype) -> torch.Tensor:
            t = torch.empty(shape, dtype=dtype, device=device)
            record_numeric_tensor(t)
            return t

        def to_dev(t: torch.Tensor, dtype: torch.dtype | None = None) -> torch.Tensor:
            if dtype is not None and t.dtype != dtype:
                t = t.to(dtype)
            t = t.contiguous()
            out = persistent_copy(t.to(device=device))
            record_numeric_tensor(out)
            return out

        def ptr_table(tensor: torch.Tensor) -> torch.Tensor:
            n = tensor.shape[0]
            stride_bytes = tensor.stride(0) * tensor.element_size()
            base = tensor.data_ptr()
            ptrs = torch.tensor(
                [base + i * stride_bytes for i in range(n)],
                dtype=torch.int64,
                device=device,
            )
            return persistent_copy(ptrs)

        before = allocated_tensor_bytes(device)
        mapped_host_bytes = 0

        try:
            embedding = to_dev(read_cpu("model.embed_tokens.weight"), torch.bfloat16)
            hc_head_fn = to_dev(read_cpu("model.hc_head.hc_head_fn"), torch.float32)
            hc_head_base = to_dev(read_cpu("model.hc_head.hc_head_base"), torch.float32)
            hc_head_scale = to_dev(read_cpu("model.hc_head.hc_head_scale"), torch.float32)
            norm = to_dev(read_cpu("model.norm.weight"), torch.bfloat16)
            v0, v1, _ = config.vocabulary_partition(shard)
            head = to_dev(read_cpu("lm_head.weight", (slice(v0, v1), slice(None))), torch.float16)

            target_layers = range(config.num_layers) if layer_subset is None else layer_subset
            layers_list: list[dict[str, Any]] = []
            engrams: dict[int, EngramLayerWeight] = {}

            for i in target_layers:
                p = f"model.layers.{i}"
                a = f"{p}.self_attn"
                m = f"{p}.mlp"
                is_idx = config.is_indexed(i)
                h0, h1 = config.head_range(i, shard)
                lh = h1 - h0
                nope = config.qk_nope_head_dim
                rope = config.qk_rope_head_dim
                vd = config.v_head_dim
                kv_rank = config.kv_lora_rank

                layer: dict[str, Any] = {
                    "index": i,
                    "is_indexed": is_idx,
                    "is_dense_mlp": config.is_dense_mlp(i),
                    "hc_attn_fn": to_dev(read_cpu(f"{p}.hc_attn_layer.hc_pre.hc_fn"), torch.float32),
                    "hc_attn_base": to_dev(read_cpu(f"{p}.hc_attn_layer.hc_pre.hc_base"), torch.float32),
                    "hc_attn_scale": to_dev(read_cpu(f"{p}.hc_attn_layer.hc_pre.hc_scale"), torch.float32),
                    "hc_mlp_fn": to_dev(read_cpu(f"{p}.hc_mlp_layer.hc_pre.hc_fn"), torch.float32),
                    "hc_mlp_base": to_dev(read_cpu(f"{p}.hc_mlp_layer.hc_pre.hc_base"), torch.float32),
                    "hc_mlp_scale": to_dev(read_cpu(f"{p}.hc_mlp_layer.hc_pre.hc_scale"), torch.float32),
                    "input_layernorm": to_dev(read_cpu(f"{p}.input_layernorm.weight"), torch.bfloat16),
                    "post_attention_layernorm": to_dev(read_cpu(f"{p}.post_attention_layernorm.weight"), torch.bfloat16),
                    # Attention (packed qkvg_proj = [q_a, kv_a, linear_gate (, ix_tk, ix_hw)])
                    "q_a_layernorm": to_dev(read_cpu(f"{a}.q_a_layernorm.weight"), torch.bfloat16),
                    "q_b_proj": to_dev(
                        read_cpu(f"{a}.q_b_proj.weight", (slice(h0 * (nope + rope), h1 * (nope + rope)), slice(None))),
                        torch.float16,
                    ),
                    "kv_a_layernorm": to_dev(read_cpu(f"{a}.kv_a_layernorm.weight"), torch.bfloat16),
                    "o_proj": to_dev(
                        read_cpu(f"{a}.o_proj.weight", (slice(None), slice(h0 * vd, h1 * vd))),
                        torch.float16,
                    ),
                    "post_proj_norm": to_dev(read_cpu(f"{a}.post_proj_norm.weight"), torch.bfloat16),
                    "sinks": to_dev(read_cpu(f"{a}.learnable_sink_param", slice(h0, h1)), torch.float32),
                }
                qkvg_parts = [
                    read_cpu(f"{a}.q_a_proj.weight"),
                    read_cpu(f"{a}.kv_a_proj_with_mqa.weight", (slice(0, kv_rank + rope), slice(None))),
                    read_cpu(f"{a}.linear_gate.weight", (slice(h0 * vd, h1 * vd), slice(None))),
                ]
                if is_idx:
                    c = f"{a}.compressed_indexer"
                    qkvg_parts.append(read_cpu(f"{c}.token_key_projection.weight"))
                    qkvg_parts.append(read_cpu(f"{c}.head_weight_projection.weight"))
                layer["qkvg_proj"] = to_dev(torch.cat(qkvg_parts, dim=0), torch.float16)

                # Split kv_b_proj into absorbed w_uk (lh, nope, kv_rank) and w_uv (lh, kv_rank, vd)
                kv_b = read_cpu(
                    f"{a}.kv_b_proj.weight",
                    (slice(h0 * (nope + vd), h1 * (nope + vd)), slice(None)),
                ).view(lh, nope + vd, kv_rank)
                w_uk_cpu = kv_b[:, :nope, :]
                w_uv_cpu = kv_b[:, nope:, :].transpose(1, 2)
                if is_idx:
                    w_uk_cpu, w_uv_cpu = _rotate_mla_weights_h32(w_uk_cpu, w_uv_cpu)
                layer["w_uk"] = to_dev(w_uk_cpu.transpose(1, 2), torch.float16)
                layer["w_uv"] = to_dev(w_uv_cpu.transpose(1, 2), torch.float16)

                if is_idx:
                    c = f"{a}.compressed_indexer"
                    layer["ix_q"] = to_dev(read_cpu(f"{c}.query_projection.weight"), torch.float16)
                    layer["ix_tk_norm"] = to_dev(read_cpu(f"{c}.token_key_norm.weight"), torch.bfloat16)
                    layer["ix_kv"] = to_dev(read_cpu(f"{c}.key_value_projection.weight"), torch.float32)
                    layer["ix_kg"] = to_dev(read_cpu(f"{c}.key_gate_projection.weight"), torch.float32)
                    layer["ix_ape"] = to_dev(read_cpu(f"{c}.intra_group_ape"), torch.float32)
                    layer["ix_k_norm"] = to_dev(read_cpu(f"{c}.key_norm.weight"), torch.float32)

                if config.is_dense_mlp(i):
                    d0, d1 = config.dense_intermediate_range(shard)
                    layer["mlp_gu"] = to_dev(
                        torch.cat(
                            (
                                read_cpu(f"{m}.gate_proj.weight", (slice(d0, d1), slice(None))),
                                read_cpu(f"{m}.up_proj.weight", (slice(d0, d1), slice(None))),
                            ),
                            dim=0,
                        ),
                        torch.float16,
                    )
                    layer["mlp_down"] = to_dev(read_cpu(f"{m}.down_proj.weight", (slice(None), slice(d0, d1))), torch.float16)
                    layer["mlp_post_norm"] = to_dev(read_cpu(f"{m}.post_fc2_norm.weight"), torch.bfloat16)
                else:
                    layer["router_w"] = to_dev(read_cpu(f"{m}.gate.weight"), torch.float16)
                    layer["router_bias"] = to_dev(read_cpu(f"{m}.gate.e_score_correction_bias"), torch.float32)
                    layer["latent_out"] = to_dev(read_cpu(f"{m}.routed_expert_up_proj.weight"), torch.float16)
                    # Replicate tiny shared_experts (1536 inter) on TP2 with local shard packed first:
                    # - Decode/verify (t <= max_bsz) slices [:local] zero-copy (zero extra HBM reads!).
                    # - Prefill (t > max_bsz) runs full shared_experts and all-reduces 1536-dim routed_lat (2x less PCIe!).
                    total_sh = config.moe_intermediate * config.num_shared_experts
                    ls0, ls1 = config.shared_intermediate_range(shard) if hasattr(config, "shared_intermediate_range") else config.moe_intermediate_range(shard)
                    if shard.world_size == 2 and (ls1 - ls0) * 2 == total_sh:
                        ps0, ps1 = (ls1, total_sh) if ls0 == 0 else (0, ls0)
                        layer["sh_local_inter"] = ls1 - ls0
                        layer["sh_inter"] = total_sh
                        layer["sh_gu_lat"] = to_dev(
                            torch.cat(
                                (
                                    read_cpu(f"{m}.shared_experts.gate_proj.weight", (slice(ls0, ls1), slice(None))),
                                    read_cpu(f"{m}.shared_experts.up_proj.weight", (slice(ls0, ls1), slice(None))),
                                    read_cpu(f"{m}.routed_expert_down_proj.weight"),
                                    read_cpu(f"{m}.shared_experts.gate_proj.weight", (slice(ps0, ps1), slice(None))),
                                    read_cpu(f"{m}.shared_experts.up_proj.weight", (slice(ps0, ps1), slice(None))),
                                ),
                                dim=0,
                            ),
                            torch.float16,
                        )
                        layer["sh_down"] = to_dev(
                            torch.cat(
                                (
                                    read_cpu(f"{m}.shared_experts.down_proj.weight", (slice(None), slice(ls0, ls1))),
                                    read_cpu(f"{m}.shared_experts.down_proj.weight", (slice(None), slice(ps0, ps1))),
                                ),
                                dim=1,
                            ),
                            torch.float16,
                        )
                    else:
                        layer["sh_local_inter"] = total_sh
                        layer["sh_inter"] = total_sh
                        layer["sh_gu_lat"] = to_dev(
                            torch.cat(
                                (
                                    read_cpu(f"{m}.shared_experts.gate_proj.weight", (slice(0, total_sh), slice(None))),
                                    read_cpu(f"{m}.shared_experts.up_proj.weight", (slice(0, total_sh), slice(None))),
                                    read_cpu(f"{m}.routed_expert_down_proj.weight"),
                                ),
                                dim=0,
                            ),
                            torch.float16,
                        )
                        layer["sh_down"] = to_dev(read_cpu(f"{m}.shared_experts.down_proj.weight", (slice(None), slice(0, total_sh))), torch.float16)
                    layer["mlp_post_norm"] = to_dev(read_cpu(f"{m}.combine_output_norm.weight"), torch.bfloat16)

                    # EXL3 routed experts: channel-split on 128-wide Hadamard boundary
                    i0, i1 = config.moe_intermediate_range(shard)
                    li = i1 - i0
                    t0, t1 = i0 // 16, i1 // 16
                    lt = t1 - t0
                    ne = config.num_experts
                    hi = config.routed_hidden
                    ht = hi // 16
                    sample_tr = read_cpu(f"{m}.experts.0.gate_proj.trellis")
                    K = int(sample_tr.shape[2]) // 16
                    k16 = 16 * K

                    g_tr = alloc_weight((ne, ht, lt, k16), torch.int16)
                    g_suh = alloc_weight((ne, hi), torch.float16)
                    g_svh = alloc_weight((ne, li), torch.float16)
                    u_tr = alloc_weight((ne, ht, lt, k16), torch.int16)
                    u_suh = alloc_weight((ne, hi), torch.float16)
                    u_svh = alloc_weight((ne, li), torch.float16)
                    d_tr = alloc_weight((ne, lt, ht, k16), torch.int16)
                    d_suh = alloc_weight((ne, li), torch.float16)
                    d_svh = alloc_weight((ne, hi), torch.float16)

                    # Batch-copy per expert in CPU staging -> GPU for speed
                    for e in range(ne):
                        ep = f"{m}.experts.{e}"
                        g_tr[e].copy_(read_cpu(f"{ep}.gate_proj.trellis", (slice(None), slice(t0, t1), slice(None))), non_blocking=True)
                        g_suh[e].copy_(read_cpu(f"{ep}.gate_proj.suh"), non_blocking=True)
                        g_svh[e].copy_(read_cpu(f"{ep}.gate_proj.svh", slice(i0, i1)), non_blocking=True)
                        u_tr[e].copy_(read_cpu(f"{ep}.up_proj.trellis", (slice(None), slice(t0, t1), slice(None))), non_blocking=True)
                        u_suh[e].copy_(read_cpu(f"{ep}.up_proj.suh"), non_blocking=True)
                        u_svh[e].copy_(read_cpu(f"{ep}.up_proj.svh", slice(i0, i1)), non_blocking=True)
                        d_tr[e].copy_(read_cpu(f"{ep}.down_proj.trellis", (slice(t0, t1), slice(None), slice(None))), non_blocking=True)
                        d_suh[e].copy_(read_cpu(f"{ep}.down_proj.suh", slice(i0, i1)), non_blocking=True)
                        d_svh[e].copy_(read_cpu(f"{ep}.down_proj.svh"), non_blocking=True)
                    torch.cuda.synchronize(device)

                    layer["experts"] = EXL3ExpertsWeight(
                        K=K,
                        num_experts=ne,
                        in_features=hi,
                        local_inter=li,
                        out_features=hi,
                        g_trellis=g_tr,
                        g_suh=g_suh,
                        g_svh=g_svh,
                        u_trellis=u_tr,
                        u_suh=u_suh,
                        u_svh=u_svh,
                        d_trellis=d_tr,
                        d_suh=d_suh,
                        d_svh=d_svh,
                        ptrs_g_trellis=ptr_table(g_tr),
                        ptrs_g_suh=ptr_table(g_suh),
                        ptrs_g_svh=ptr_table(g_svh),
                        ptrs_u_trellis=ptr_table(u_tr),
                        ptrs_u_suh=ptr_table(u_suh),
                        ptrs_u_svh=ptr_table(u_svh),
                        ptrs_d_trellis=ptr_table(d_tr),
                        ptrs_d_suh=ptr_table(d_suh),
                        ptrs_d_svh=ptr_table(d_svh),
                    )

                if i in config.engram_layers:
                    ek = f"{p}.engram_layer"
                    eh0, eh1 = config.engram_head_range(shard)
                    elh = eh1 - eh0
                    hvs = config.engram_head_vocab_sizes[i]
                    offsets = config.engram_head_offsets(i)
                    row_start = offsets[eh0]
                    row_end = offsets[eh1 - 1] + hvs[eh1 - 1]
                    local_rows = row_end - row_start
                    local_offsets = [offsets[h] - row_start for h in range(eh0, eh1)]
                    local_primes = [hvs[h] for h in range(eh0, eh1)]

                    lookup_cpu = read_cpu(f"{ek}.lookup_table").long()
                    mults_cpu = config.engram_multipliers(i, lookup_cpu)

                    # Load FP8 Engram table slice directly from engram_L{i}.safetensors
                    engram_file = root / f"engram_L{i}.safetensors"
                    engram_key = f"{ek}.multi_head_embedding.embedding.fp8_rows"
                    in_host = i in host_engram_layers
                    host_region = None
                    with safe_open(str(engram_file), framework="pt", device="cpu") as ef:
                        ef_slice = ef.get_slice(engram_key)
                        row_bytes = config.engram_head_dim + 2
                        if in_host:
                            if core_storage is not None:
                                host_region = core_storage.host_allocate(
                                    f"engram_L{i}_r{shard.rank}", (local_rows, row_bytes), torch.uint8
                                )
                                dst_cpu = host_region.host_view
                                table_mem = host_region.device_view
                                mapped_host_bytes += host_region.extent
                            else:
                                dst_cpu = torch.empty((local_rows, row_bytes), dtype=torch.uint8, pin_memory=True)
                                table_mem = dst_cpu
                            step = max(1, (256 << 20) // row_bytes)
                            for r in range(0, local_rows, step):
                                e = min(local_rows, r + step)
                                dst_cpu[r:e].copy_(ef_slice[row_start + r : row_start + e])
                        else:
                            table_mem = alloc_weight((local_rows, row_bytes), torch.uint8)
                            step = max(1, (256 << 20) // row_bytes)
                            for r in range(0, local_rows, step):
                                e = min(local_rows, r + step)
                                table_mem[r:e].copy_(ef_slice[row_start + r : row_start + e])
                            torch.cuda.synchronize(device)

                    head_norm = to_dev(
                        torch.stack([read_cpu(f"{ek}.lookup_per_head_norms.{h}.weight") for h in range(eh0, eh1)], dim=0),
                        torch.bfloat16,
                    )
                    vk_w = to_dev(
                        torch.cat(
                            [read_cpu(f"{ek}.value_proj.weight")]
                            + [read_cpu(f"{ek}.key_projs.{h}.weight") for h in range(config.hc_mult)],
                            dim=0,
                        ),
                        torch.bfloat16,
                    )
                    vk_b = to_dev(
                        torch.cat(
                            [read_cpu(f"{ek}.value_proj.bias")]
                            + [read_cpu(f"{ek}.key_projs.{h}.bias") for h in range(config.hc_mult)],
                            dim=0,
                        ),
                        torch.bfloat16,
                    )
                    norm_key = to_dev(
                        torch.stack([read_cpu(f"{ek}.norm_key.{h}.weight") for h in range(config.hc_mult)], dim=0),
                        torch.bfloat16,
                    )
                    norm_query = to_dev(
                        torch.stack([read_cpu(f"{ek}.norm_query.{h}.weight") for h in range(config.hc_mult)], dim=0),
                        torch.bfloat16,
                    )
                    hc_scale = to_dev(
                        torch.stack([read_cpu(f"{ek}.unified_per_hc_scales.{h}") for h in range(config.hc_mult)], dim=0),
                        torch.bfloat16,
                    )
                    engrams[i] = EngramLayerWeight(
                        layer_idx=i,
                        in_host_ram=in_host,
                        table_mem=table_mem,
                        host_region=host_region,
                        lookup_table=to_dev(lookup_cpu, torch.int64),
                        multipliers=to_dev(mults_cpu, torch.int64),
                        local_primes=to_dev(torch.tensor(local_primes, dtype=torch.int64), torch.int64),
                        local_offsets=to_dev(torch.tensor(local_offsets, dtype=torch.int64), torch.int64),
                        local_head_start=eh0,
                        local_head_count=elh,
                        head_norm=head_norm,
                        vk_w=vk_w,
                        vk_b=vk_b,
                        pre_gamma=to_dev(read_cpu(f"{ek}.unified_pre_gamma"), torch.bfloat16),
                        norm_key=norm_key,
                        norm_query=norm_query,
                        hc_scale=hc_scale,
                    )

                layers_list.append(layer)
                if progress is not None:
                    progress.update(advance=1)
            dfly_weights: DFlyWeights | None = None
            if load_dfly and config.has_dfly:
                dp = "model.dfly_layers"
                dh0, dh1 = config.dfly_head_range(shard)
                di0, di1 = config.dfly_intermediate_range(shard)
                d_local_heads = dh1 - dh0
                dfly_layers_list: list[dict[str, Any]] = []
                for di, target_l in enumerate(config.dfly_target_layers):
                    lp = f"{dp}.{di}"
                    ap = f"{lp}.self_attn"
                    mp = f"{lp}.mlp"
                    d_q_b = read_cpu(f"{ap}.q_b_proj.weight").view(config.num_heads(target_l), config.qk_head_dim, config.q_lora_rank)[dh0:dh1]
                    d_kv_b = read_cpu(f"{ap}.kv_b_proj.weight").view(config.num_heads(target_l), config.qk_nope_head_dim + config.v_head_dim, config.kv_lora_rank)[dh0:dh1]
                    d_w_uk = d_kv_b[:, : config.qk_nope_head_dim, :].contiguous()
                    d_w_uv = d_kv_b[:, config.qk_nope_head_dim :, :].transpose(1, 2).contiguous()
                    d_w_uk, d_w_uv = _rotate_mla_weights_h32(d_w_uk, d_w_uv)
                    d_gate_w = read_cpu(f"{ap}.linear_gate.weight").view(config.num_heads(target_l), config.v_head_dim, config.hidden)[dh0:dh1]
                    d_o_w = read_cpu(f"{ap}.o_proj.weight").view(config.hidden, config.num_heads(target_l), config.v_head_dim)[:, dh0:dh1, :]
                    d_sinks = read_cpu(f"{ap}.learnable_sink_param").reshape(-1)[dh0:dh1]
                    dfly_layers_list.append({
                        "draft_idx": di,
                        "target_layer_idx": target_l,
                        "local_heads": d_local_heads,
                        "input_layernorm": to_dev(read_cpu(f"{lp}.input_layernorm.weight"), torch.float32),
                        "post_attention_layernorm": to_dev(read_cpu(f"{lp}.post_attention_layernorm.weight"), torch.float32),
                        "qkvg_proj": to_dev(
                            torch.cat(
                                (
                                    read_cpu(f"{ap}.q_a_proj.weight"),
                                    read_cpu(f"{ap}.kv_a_proj_with_mqa.weight")[: config.kv_lora_rank + config.qk_rope_head_dim],
                                    d_gate_w.reshape(d_local_heads * config.v_head_dim, config.hidden),
                                ),
                                dim=0,
                            ),
                            torch.float16,
                        ),
                        "q_a_layernorm": to_dev(read_cpu(f"{ap}.q_a_layernorm.weight"), torch.float32),
                        "q_b_proj": to_dev(d_q_b.reshape(d_local_heads * config.qk_head_dim, config.q_lora_rank), torch.float16),
                        "kv_a_layernorm": to_dev(read_cpu(f"{ap}.kv_a_layernorm.weight"), torch.float32),
                        "w_uk": to_dev(d_w_uk.transpose(1, 2), torch.float16),
                        "w_uv": to_dev(d_w_uv.transpose(1, 2), torch.float16),
                        "o_proj": to_dev(d_o_w.reshape(config.hidden, d_local_heads * config.v_head_dim), torch.float16),
                        "post_proj_norm": to_dev(read_cpu(f"{ap}.post_proj_norm.weight"), torch.float32),
                        "sinks": to_dev(d_sinks, torch.float32),
                        "mlp_gu": to_dev(
                            torch.cat(
                                (
                                    read_cpu(f"{mp}.gate_proj.weight")[di0:di1],
                                    read_cpu(f"{mp}.up_proj.weight")[di0:di1],
                                ),
                                dim=0,
                            ),
                            torch.float16,
                        ),
                        "mlp_down": to_dev(read_cpu(f"{mp}.down_proj.weight")[:, di0:di1].contiguous(), torch.float16),
                    })
                cg = read_cpu(f"{dp}.hidden_correction.gate_proj.weight")
                cu = read_cpu(f"{dp}.hidden_correction.up_proj.weight")
                hd = config.hidden
                dfly_weights = DFlyWeights(
                    enorm=to_dev(read_cpu(f"{dp}.mtp_fusion.enorm.weight"), torch.float32),
                    hnorm=to_dev(read_cpu(f"{dp}.mtp_fusion.hnorm.weight"), torch.float32),
                    eh_proj=to_dev(read_cpu(f"{dp}.mtp_fusion.eh_proj.weight"), torch.float16),
                    fusion_gate=to_dev(read_cpu(f"{dp}.mtp_fusion.gate"), torch.float32),
                    layers=tuple(dfly_layers_list),
                    final_norm=to_dev(read_cpu(f"{dp}.final_norm.weight"), torch.float32),
                    corr_hidden_norm=to_dev(read_cpu(f"{dp}.hidden_correction.hidden_norm.weight"), torch.float32),
                    corr_embed_norm=to_dev(read_cpu(f"{dp}.hidden_correction.embed_norm.weight"), torch.float32),
                    corr_h_gu=to_dev(torch.cat((cg[:, :hd], cu[:, :hd]), dim=0), torch.float16),
                    corr_e_gu=to_dev(torch.cat((cg[:, hd:], cu[:, hd:]), dim=0), torch.float16),
                    corr_down=to_dev(read_cpu(f"{dp}.hidden_correction.down_proj.weight"), torch.float16),
                )
            vision_weights: VisionWeights | None = None
            if load_vision and config.vision is not None and "vit.embeddings.patch_embedding.weight" in weight_map:
                vc = config.vision
                vit_layers = []
                for vi in range(vc.num_layers):
                    vp = f"vit.layers.{vi}"
                    qw = read_cpu(f"{vp}.self_attn.q_proj.weight")
                    kw = read_cpu(f"{vp}.self_attn.k_proj.weight")
                    vw = read_cpu(f"{vp}.self_attn.v_proj.weight")
                    qb = read_cpu(f"{vp}.self_attn.q_proj.bias")
                    kb = read_cpu(f"{vp}.self_attn.k_proj.bias")
                    vb = read_cpu(f"{vp}.self_attn.v_proj.bias")
                    vit_layers.append({
                        "ln1_w": to_dev(read_cpu(f"{vp}.input_layernorm.weight"), torch.bfloat16),
                        "ln1_b": to_dev(read_cpu(f"{vp}.input_layernorm.bias"), torch.bfloat16),
                        "qkv_w": to_dev(torch.cat((qw, kw, vw), dim=0), torch.bfloat16),
                        "qkv_b": to_dev(torch.cat((qb, kb, vb), dim=0), torch.bfloat16),
                        "o_w": to_dev(read_cpu(f"{vp}.self_attn.o_proj.weight"), torch.bfloat16),
                        "o_b": to_dev(read_cpu(f"{vp}.self_attn.o_proj.bias"), torch.bfloat16),
                        "ln2_w": to_dev(read_cpu(f"{vp}.post_attention_layernorm.weight"), torch.bfloat16),
                        "ln2_b": to_dev(read_cpu(f"{vp}.post_attention_layernorm.bias"), torch.bfloat16),
                        "fc1_w": to_dev(read_cpu(f"{vp}.mlp.dense_h_to_4h.weight"), torch.bfloat16),
                        "fc1_b": to_dev(read_cpu(f"{vp}.mlp.dense_h_to_4h.bias"), torch.bfloat16),
                        "fc2_w": to_dev(read_cpu(f"{vp}.mlp.dense_4h_to_h.weight"), torch.bfloat16),
                        "fc2_b": to_dev(read_cpu(f"{vp}.mlp.dense_4h_to_h.bias"), torch.bfloat16),
                    })
                pe_w = read_cpu("vit.embeddings.patch_embedding.weight").reshape(vc.hidden_size, -1)
                pos_full = read_cpu("vit.embeddings.position_embedding.weight")
                edge = vc.position_side
                p0_w = read_cpu("vit.perceive.proj.0.weight").permute(0, 2, 3, 1).reshape(vc.hidden_size * 4, vc.hidden_size * 4)
                p2_w = read_cpu("vit.perceive.proj.2.weight").reshape(vc.out_hidden_size, vc.hidden_size * 4)
                vision_weights = VisionWeights(
                    patch_weight=to_dev(pe_w, torch.bfloat16),
                    patch_bias=to_dev(read_cpu("vit.embeddings.patch_embedding.bias"), torch.bfloat16),
                    pos_embed=to_dev(pos_full[1 : edge * edge + 1], torch.bfloat16),
                    layers=tuple(vit_layers),
                    perceive_norm=to_dev(read_cpu("vit.perceive.norm.weight"), torch.bfloat16),
                    perceive_fc1_w=to_dev(p0_w, torch.bfloat16),
                    perceive_fc1_b=to_dev(read_cpu("vit.perceive.proj.0.bias"), torch.bfloat16),
                    perceive_fc2_w=to_dev(p2_w, torch.bfloat16),
                    perceive_fc2_b=to_dev(read_cpu("vit.perceive.proj.2.bias"), torch.bfloat16),
                    image_newline=to_dev(read_cpu("vit.perceive.image_newline"), torch.bfloat16),
                )
        finally:
            handles.clear()

        after = allocated_tensor_bytes(device)
        return cls(
            config=config,
            shard=shard,
            embedding=embedding,
            hc_head_fn=hc_head_fn,
            hc_head_base=hc_head_base,
            hc_head_scale=hc_head_scale,
            norm=norm,
            head=head,
            layers=tuple(layers_list),
            engrams=engrams,
            allocated_bytes=after - before,
            mapped_host_bytes=mapped_host_bytes,
            dfly=dfly_weights,
            vision=vision_weights,
        )
