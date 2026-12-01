# SPDX-License-Identifier: Apache-2.0
"""Dense L0 MLP and EXL3 Q1 MoE (SM120a exl3_moe_coop decode + grouped exl3_moe prefill)."""

from __future__ import annotations

import os
import sys
import torch
import torch.nn.functional as F

from hyperflare_recipes.components.collectives import PreparedAllReduce
from ignition.preparation.persistent import persistent_zeros

from .config import ModelConfig
from .triton_ops import rms_norm_fp16, rms_norm_fp32, silu_mul_packed_fp16, silu_mul_packed_split_fp16, silu_mul_packed_split_replicated_fp16, silu_mul_replicated_pair_fp16
from .weights import EXL3ExpertsWeight

_MOE_TILE = 48  # Decode/spec threshold for exl3_moe_coop (48 * 16 = 768 <= 1024 MAX_SLOTS)


def _ext():
    try:
        import exllamav3_ext as ext
        return ext
    except ImportError:
        ext_path = os.environ.get("EXL3_EXT_PATH")
        if ext_path and ext_path not in sys.path:
            sys.path.insert(0, ext_path)
        import exllamav3_ext as ext
        return ext


def rms_norm_fp32_out(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    return rms_norm_fp32(x, weight, eps)


def rms_norm_fp16_out(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    return rms_norm_fp16(x, weight, eps)


class EXL3CoopScratch:
    """Reusable per-rank scratch buffers for SM120a exl3_moe_coop + grouped exl3_moe prefill."""

    def __init__(
        self,
        max_bsz: int,
        topk: int,
        hi: int,
        local_inter: int,
        device: torch.device,
        *,
        prefill_max_tokens: int = 512,
        num_experts: int = 512,
    ):
        self.max_bsz = max_bsz
        self.topk = topk
        slots = max_bsz * topk
        self.had_g = persistent_zeros((slots, hi), dtype=torch.float16, device=device)
        self.had_u = persistent_zeros((slots, hi), dtype=torch.float16, device=device)
        self.gu_g = persistent_zeros((slots, local_inter), dtype=torch.float16, device=device)
        self.gu_u = persistent_zeros((slots, local_inter), dtype=torch.float16, device=device)
        self.act_out = persistent_zeros((slots, local_inter), dtype=torch.float16, device=device)
        self.d_out = persistent_zeros((slots, hi), dtype=torch.float32, device=device)
        ctr_len = (
            slots * (local_inter // 128)
            + max_bsz * (hi // 128)
            + 2
            + (slots + 1)
            + slots
            + 2 * slots
        )
        # Self-resetting counter buffer (zeroed once; every launch resets to 0 on exit)
        self.ctr = persistent_zeros((ctr_len,), dtype=torch.int32, device=device)
        self.out = persistent_zeros((max_bsz, hi), dtype=torch.float32, device=device)
        # Wave 7 decode iHC split12_2pass scratch buffer (20 KB, shared across all CUDA graphs, disposable)
        self.ihc_part_buf = persistent_zeros((48, 12, 9), dtype=torch.float32, device=device)

        # Grouped prefill scratch (CoreStorage-owned, zero host sync inside CUDA graphs!)
        ext = _ext()
        self.prefill_max_tokens = prefill_max_tokens
        self.has_otf = prefill_max_tokens > 0 and hasattr(ext, "exl3_moe_otf")
        self.has_otf_direct = self.has_otf and hasattr(ext, "exl3_moe_otf_direct")
        self.pf_otf_out_f32 = None
        if self.has_otf:
            self.has_heavy = False
            self.pf_mte = 0
            self.pf_temp_g = self.pf_temp_u = self.pf_inter_g = self.pf_inter_u = None
            self.pf_ov_c = 0
            self.pf_ov_temp_g = self.pf_ov_temp_u = self.pf_ov_inter_g = self.pf_ov_inter_u = self.pf_ov_w = None
            self.pf_locks = None
            a_max = prefill_max_tokens * topk
            self.pf_out_scratch = persistent_zeros((a_max, hi), dtype=torch.float32, device=device)
            self.pf_otf_inter_g = persistent_zeros((a_max, local_inter), dtype=torch.float16, device=device)
            ws_ints = (
                int(ext.exl3_moe_otf_direct_ws_ints(num_experts, a_max))
                if self.has_otf_direct
                else int(ext.exl3_moe_otf_ws_ints(num_experts, a_max))
            )
            self.pf_otf_tile_ws = persistent_zeros((ws_ints,), dtype=torch.int32, device=device)
            if self.has_otf_direct:
                self.pf_otf_out_f32 = persistent_zeros((prefill_max_tokens, hi), dtype=torch.float32, device=device)
            self.has_grouped_prefill = True
        elif prefill_max_tokens > 0 and hasattr(ext, "exl3_moe_locks_ints"):
            self.pf_otf_inter_g = self.pf_otf_tile_ws = None
            max_c = int(ext.exl3_moe_max_concurrency(device.index))
            self.has_heavy = hasattr(ext, "exl3_moe_heavy")
            self.pf_mte = min(prefill_max_tokens, 384 if self.has_heavy else 1024)
            self.pf_temp_g = persistent_zeros((max_c, self.pf_mte, hi), dtype=torch.float16, device=device)
            self.pf_temp_u = persistent_zeros((max_c, self.pf_mte, hi), dtype=torch.float16, device=device)
            self.pf_inter_g = persistent_zeros((max_c, self.pf_mte, local_inter), dtype=torch.float16, device=device)
            self.pf_inter_u = persistent_zeros((max_c, self.pf_mte, local_inter), dtype=torch.float16, device=device)
            if prefill_max_tokens > self.pf_mte:
                self.pf_ov_c = 3 if self.has_heavy else min(max_c, 8)
                self.pf_ov_temp_g = persistent_zeros((self.pf_ov_c, prefill_max_tokens, hi), dtype=torch.float16, device=device)
                self.pf_ov_temp_u = persistent_zeros((self.pf_ov_c, prefill_max_tokens, hi), dtype=torch.float16, device=device)
                self.pf_ov_inter_g = persistent_zeros((self.pf_ov_c, prefill_max_tokens, local_inter), dtype=torch.float16, device=device)
                self.pf_ov_inter_u = persistent_zeros((self.pf_ov_c, prefill_max_tokens, local_inter), dtype=torch.float16, device=device)
                self.pf_ov_w = (
                    persistent_zeros((self.pf_ov_c, hi * local_inter), dtype=torch.float16, device=device)
                    if self.has_heavy else None
                )
            else:
                self.pf_ov_c = 0
                self.pf_ov_temp_g = self.pf_ov_temp_u = self.pf_ov_inter_g = self.pf_ov_inter_u = self.pf_ov_w = None
            self.pf_out_scratch = persistent_zeros((prefill_max_tokens * topk, hi), dtype=torch.float32, device=device)
            self.pf_locks = persistent_zeros((int(ext.exl3_moe_locks_ints()),), dtype=torch.int32, device=device)
            self.has_grouped_prefill = True
        else:
            self.has_heavy = False
            self.pf_mte = 0
            self.pf_temp_g = self.pf_temp_u = self.pf_inter_g = self.pf_inter_u = None
            self.pf_ov_temp_g = self.pf_ov_temp_u = self.pf_ov_inter_g = self.pf_ov_inter_u = self.pf_ov_w = None
            self.pf_otf_inter_g = self.pf_otf_tile_ws = None
            self.pf_out_scratch = self.pf_locks = None
            self.has_grouped_prefill = False

    def disposable_tensors(self) -> list[torch.Tensor]:
        out = [
            self.ctr, self.had_g, self.had_u, self.gu_g, self.gu_u, self.act_out, self.d_out, self.out,
            self.ihc_part_buf,
        ]
        if self.has_otf:
            out.extend([self.pf_out_scratch, self.pf_otf_inter_g, self.pf_otf_tile_ws])
            if self.pf_otf_out_f32 is not None:
                out.append(self.pf_otf_out_f32)
        elif self.has_grouped_prefill:
            out.extend([self.pf_temp_g, self.pf_temp_u, self.pf_inter_g, self.pf_inter_u, self.pf_out_scratch, self.pf_locks])
            if self.pf_ov_temp_g is not None:
                out.extend([self.pf_ov_temp_g, self.pf_ov_temp_u, self.pf_ov_inter_g, self.pf_ov_inter_u])
                if self.pf_ov_w is not None:
                    out.append(self.pf_ov_w)
        return out


class PreparedDenseMLP:
    """Layer 0 dense SwiGLU MLP with TP2 all-reduce and post_fc2_norm."""

    def __init__(
        self,
        layer: dict,
        config: ModelConfig,
        tokens: int,
        *,
        runtime=None,
        shared_reduce=None,
        coordinator=None,
        session=None,
        name: str,
    ):
        self.mlp_gu = layer["mlp_gu"]
        self.down = layer["mlp_down"]
        self.post_norm = layer["mlp_post_norm"]
        self.eps = config.rms_norm_eps
        self.sharded = runtime is not None and runtime.world_size > 1
        if self.sharded:
            if shared_reduce is not None:
                self.reduce = shared_reduce
            else:
                device = self.mlp_gu.device
                src = torch.zeros((tokens, config.hidden), dtype=torch.bfloat16, device=device)
                dst = torch.zeros((tokens, config.hidden), dtype=torch.bfloat16, device=device)
                self.reduce = PreparedAllReduce(
                    src, dst, runtime=runtime, coordinator=coordinator, session=session, name=f"{name}.reduce"
                )
                self.reduce.functional(session=session)
        else:
            self.reduce = None

    def __call__(self, x: torch.Tensor, *, live: torch.Tensor | None = None, apply_post_norm: bool = True) -> torch.Tensor:
        act = silu_mul_packed_fp16(F.linear(x, self.mlp_gu))
        partial = F.linear(act, self.down)
        if self.sharded:
            combined = self.reduce(partial.to(torch.bfloat16))
        else:
            combined = partial
        return rms_norm_fp32(combined, self.post_norm, self.eps) if apply_post_norm else combined


class PreparedEXL3MoE:
    """EXL3 Q1 MoE (SM120a exl3_moe_coop for decode/verify + grouped exl3_moe for prefill)."""

    def __init__(
        self,
        layer: dict,
        config: ModelConfig,
        tokens: int,
        coop_scratch: EXL3CoopScratch,
        *,
        runtime=None,
        shared_reduce=None,
        shared_full_reduce=None,
        concurrent_reduce=None,
        coordinator=None,
        session=None,
        name: str,
    ):
        self.config = config
        self.coop = coop_scratch
        self.eps = config.rms_norm_eps
        self.topk = config.num_experts_per_tok
        self.scale = config.routed_scaling_factor
        self.act_limit = config.swiglu_limit
        self.router_w = layer["router_w"]
        self.router_bias = layer["router_bias"]
        self.sh_inter = layer["sh_inter"]
        self.sh_local_inter = layer.get("sh_local_inter", layer["sh_inter"])
        self.sh_gu_lat = layer["sh_gu_lat"]
        self.sh_down = layer["sh_down"]
        self.latent_out = layer["latent_out"]
        self.post_norm = layer["mlp_post_norm"]
        self.experts: EXL3ExpertsWeight = layer["experts"]
        self.concurrent_reduce = concurrent_reduce

        self.sharded = runtime is not None and runtime.world_size > 1
        self.full_reduce = shared_full_reduce if self.sharded else None
        if self.sharded:
            if shared_reduce is not None:
                self.reduce = shared_reduce
            elif tokens > coop_scratch.max_bsz:
                device = self.router_w.device
                src = torch.zeros((tokens, config.routed_hidden), dtype=torch.bfloat16, device=device)
                dst = torch.zeros((tokens, config.routed_hidden), dtype=torch.bfloat16, device=device)
                self.reduce = PreparedAllReduce(
                    src, dst, runtime=runtime, coordinator=coordinator, session=session, name=f"{name}.lat_reduce"
                )
                self.reduce.functional(session=session)
            else:
                self.reduce = None
        else:
            self.reduce = None

    def _route(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        ext = _ext()
        t_len = x.shape[0]
        ne = self.config.num_experts
        if t_len <= 2:
            logits = torch.empty((t_len, ne), dtype=torch.float32, device=x.device)
            ext.routing_gemv_f32(x, self.router_w, logits)
        else:
            # SM120 Tensor Core FP16->FP32 accumulation: 1.4-2.3x faster than routing_gemv_f32, 0 flips
            logits = torch.mm(x, self.router_w.t(), out_dtype=torch.float32)
        sel = torch.empty((t_len, self.topk), dtype=torch.int64, device=x.device)
        rw = torch.empty((t_len, self.topk), dtype=torch.float16, device=x.device)
        ext.routing_ds3_group(logits, self.router_bias, sel, rw, self.scale, 0, 1, 1)
        return sel, rw

    def _run_grouped_prefill(
        self,
        lat_in: torch.Tensor,
        sel: torch.Tensor,
        rw: torch.Tensor,
        *,
        out_dtype: torch.dtype = torch.float16,
    ) -> torch.Tensor:
        """Zero-host-sync grouped EXL3 MoE prefill (1 pass over weights instead of 16 tiled passes)."""
        ext = _ext()
        cs = self.coop
        ex = self.experts
        t_len = lat_in.shape[0]
        ne = self.config.num_experts
        a_total = t_len * self.topk
        dev = lat_in.device

        if cs.has_otf_direct:
            kf = float(ex.K)
            out_cast = torch.empty((t_len, ex.in_features), dtype=out_dtype, device=dev)
            ext.exl3_moe_otf_direct(
                lat_in,
                sel,
                rw,
                cs.pf_otf_inter_g[:a_total],
                cs.pf_out_scratch[:a_total],
                cs.pf_otf_out_f32[:t_len],
                out_cast,
                cs.pf_otf_tile_ws,
                0,  # MOE_ACT_SILU
                kf, kf, kf,
                ex.ptrs_g_trellis, ex.ptrs_g_suh, ex.ptrs_g_svh,
                ex.ptrs_u_trellis, ex.ptrs_u_suh, ex.ptrs_u_svh,
                ex.ptrs_d_trellis, ex.ptrs_d_suh, ex.ptrs_d_svh,
                False, True, False, True, False, True,
                self.act_limit,
            )
            return out_cast

        flat_e = sel.reshape(-1)
        order = torch.argsort(flat_e)
        inv_order = torch.empty_like(order).scatter_(0, order, torch.arange(a_total, device=dev, dtype=torch.int64))
        expert_count = torch.zeros((ne + 1,), dtype=torch.int64, device=dev)
        expert_count.scatter_add_(0, flat_e, torch.ones((a_total,), dtype=torch.int64, device=dev))
        expert_start = torch.cumsum(expert_count, dim=0) - expert_count
        expert_order = torch.argsort(expert_count[:ne], descending=True).contiguous()
        slot_kind = (expert_count > 0).to(torch.int64)
        token_sorted = order // self.topk
        weight_sorted = rw.reshape(-1).index_select(0, order)

        out_f32 = torch.zeros((t_len, ex.in_features), dtype=torch.float32, device=dev)
        out_scratch = cs.pf_out_scratch[:a_total]
        kf = float(ex.K)

        if cs.has_otf:
            ext.exl3_moe_otf(
                lat_in,
                expert_count,
                expert_order,
                expert_start,
                token_sorted,
                weight_sorted,
                cs.pf_otf_inter_g[:a_total],
                out_scratch,
                cs.pf_otf_tile_ws,
                0,  # MOE_ACT_SILU
                kf, kf, kf,
                ex.ptrs_g_trellis, ex.ptrs_g_suh, ex.ptrs_g_svh,
                ex.ptrs_u_trellis, ex.ptrs_u_suh, ex.ptrs_u_svh,
                ex.ptrs_d_trellis, ex.ptrs_d_suh, ex.ptrs_d_svh,
                False, True, False, True, False, True,
                self.act_limit,
            )
            ext.exl3_moe_gather(
                out_f32,
                out_scratch,
                flat_e,
                inv_order,
                expert_start[:ne],
                expert_start[:ne],
                slot_kind[:ne],
                weight_sorted,
            )
            return out_f32.to(out_dtype)

        pf_mte = cs.pf_mte
        hi_fast = min(t_len, pf_mte)
        if t_len >= 1024:
            tiers = ((1, hi_fast, 64, False),)
        elif t_len >= 64:
            tiers = ((1, 20, 16, False), (21, 48, 32, False), (49, hi_fast, 64, False))
        else:
            tiers = ((1, hi_fast, 16, False),)
        if t_len > pf_mte and cs.pf_ov_temp_g is not None:
            tiers = (*tiers, (pf_mte + 1, t_len, 64, True))
        for lo, hi, mt, use_ov in tiers:
            if lo > t_len or lo > hi:
                continue
            if use_ov and cs.has_heavy and cs.pf_ov_w is not None:
                ext.exl3_moe_heavy(
                    lat_in,
                    out_f32,
                    expert_count,
                    expert_order,
                    expert_start,
                    token_sorted,
                    weight_sorted,
                    cs.pf_ov_temp_g, cs.pf_ov_temp_u, cs.pf_ov_inter_g, cs.pf_ov_inter_u, cs.pf_ov_w,
                    0,  # MOE_ACT_SILU
                    kf, kf, kf,
                    ex.ptrs_g_trellis, ex.ptrs_g_suh, ex.ptrs_g_svh,
                    ex.ptrs_u_trellis, ex.ptrs_u_suh, ex.ptrs_u_svh,
                    ex.ptrs_d_trellis, ex.ptrs_d_suh, ex.ptrs_d_svh,
                    False, True, False, True, False, True,
                    self.act_limit,
                    cs.pf_ov_c,
                    out_scratch,
                    expert_start,
                    lo,
                    min(hi, t_len),
                    cs.pf_locks,
                    0,
                )
            else:
                tg, tu, ig, iu = (
                    (cs.pf_ov_temp_g, cs.pf_ov_temp_u, cs.pf_ov_inter_g, cs.pf_ov_inter_u)
                    if use_ov else
                    (cs.pf_temp_g, cs.pf_temp_u, cs.pf_inter_g, cs.pf_inter_u)
                )
                ext.exl3_moe(
                    lat_in,
                    out_f32,
                    expert_count,
                    token_sorted,
                    weight_sorted,
                    tg, tu, ig, iu,
                    0,  # MOE_ACT_SILU
                    kf, kf, kf,
                    ex.ptrs_g_trellis, ex.ptrs_g_suh, ex.ptrs_g_svh,
                    ex.ptrs_u_trellis, ex.ptrs_u_suh, ex.ptrs_u_svh,
                    ex.ptrs_d_trellis, ex.ptrs_d_suh, ex.ptrs_d_svh,
                    False, True, False, True, False, True,
                    self.act_limit,
                    cs.pf_ov_c if use_ov else -1,
                    out_scratch,
                    expert_start,
                    lo,
                    min(hi, t_len),
                    mt,
                    cs.pf_locks,
                    expert_order,
                    0,
                )

        ext.exl3_moe_gather(
            out_f32,
            out_scratch,
            flat_e,
            inv_order,
            expert_start[:ne],
            expert_start[:ne],
            slot_kind[:ne],
            weight_sorted,
        )
        return out_f32.to(torch.float16)

    def __call__(self, x: torch.Tensor, *, live: torch.Tensor | None = None, apply_post_norm: bool = True) -> torch.Tensor:
        ext = _ext()
        t_len = x.shape[0]
        ex = self.experts
        cs = self.coop
        kf = float(ex.K)

        # Wave 7 fused decode/verify MoE dense path (zero extra VRAM, 2 fused BN=32 TC kernels!)
        if (
            1 <= t_len <= 48
            and t_len <= cs.max_bsz
            and self.sharded
            and self.full_reduce is not None
            and self.sh_local_inter < self.sh_inter
            and x.dtype == torch.float16
            and hasattr(ext, "hy4_moe_pre_proj_decode")
            and hasattr(ext, "hy4_moe_post_proj_decode")
        ):
            li_sh = self.sh_local_inter
            lat_dim = self.config.routed_hidden
            logits = torch.empty((t_len, self.config.num_experts), dtype=torch.float32, device=x.device)
            s_act = torch.empty((t_len, li_sh), dtype=torch.float16, device=x.device)
            lat_in = torch.empty((t_len, lat_dim), dtype=torch.float16, device=x.device)
            ext.hy4_moe_pre_proj_decode(x, self.router_w, self.sh_gu_lat, logits, s_act, lat_in, li_sh)
            sel = torch.empty((t_len, self.topk), dtype=torch.int64, device=x.device)
            rw = torch.empty((t_len, self.topk), dtype=torch.float16, device=x.device)
            ext.routing_ds3_group(logits, self.router_bias, sel, rw, self.scale, 0, 1, 1)
            rw_coop = (rw * live[:, None].to(rw.dtype)) if live is not None else rw
            if t_len >= 2 and cs.has_otf_direct and hasattr(ext, "exl3_moe_otf_decode"):
                # Wave 8 grouped-expert BM=16 SM120 OTF decode (skips padded/dead slots, zero extra VRAM)
                sel_dec = torch.where(live[:, None], sel, self.config.num_experts) if live is not None else sel
                a_dec = t_len * self.topk
                ext.exl3_moe_otf_decode(
                    lat_in, sel_dec, rw_coop,
                    cs.pf_otf_inter_g[:a_dec],
                    cs.pf_out_scratch[:a_dec],
                    cs.out[:t_len],
                    cs.pf_otf_tile_ws,
                    0,  # MOE_ACT_SILU
                    kf, kf, kf,
                    ex.ptrs_g_trellis, ex.ptrs_g_suh, ex.ptrs_g_svh,
                    ex.ptrs_u_trellis, ex.ptrs_u_suh, ex.ptrs_u_svh,
                    ex.ptrs_d_trellis, ex.ptrs_d_suh, ex.ptrs_d_svh,
                    False, True, False, True, False, True,
                    self.act_limit,
                )
            else:
                ext.exl3_moe_coop(
                    lat_in, sel, rw_coop,
                    -1, -1, ex.in_features,
                    ex.ptrs_g_trellis, ex.ptrs_g_suh, ex.ptrs_g_svh,
                    ex.ptrs_u_trellis, ex.ptrs_u_suh, ex.ptrs_u_svh,
                    ex.ptrs_d_trellis, ex.ptrs_d_suh, ex.ptrs_d_svh,
                    None, None, None,
                    kf, kf, kf,
                    False, True,
                    0, self.act_limit, True,
                    cs.had_g, cs.had_u, cs.gu_g, cs.gu_u, cs.act_out, cs.d_out, cs.ctr,
                    cs.out,
                    None, None,
                )
            combined_partial_bf16 = torch.empty((t_len, self.config.hidden), dtype=torch.bfloat16, device=x.device)
            ext.hy4_moe_post_proj_decode(s_act, cs.out[:t_len], self.sh_down, self.latent_out, combined_partial_bf16, li_sh)
            combined = self.full_reduce(combined_partial_bf16)
            return rms_norm_fp32(combined, self.post_norm, self.eps) if apply_post_norm else combined

        sel, rw = self._route(x)
        overlap_prefill = (
            self.concurrent_reduce is not None
            and self.sharded
            and self.sh_local_inter < self.sh_inter
            and cs.has_grouped_prefill
            and cs.max_bsz < t_len <= cs.prefill_max_tokens
        )
        if overlap_prefill:
            # Overlap routed_lat PCIe DMA all-reduce (auxiliary stream) with local replicated shared_experts!
            li_sh = self.sh_local_inter
            lat_dim = self.config.routed_hidden
            lat_in = F.linear(x, self.sh_gu_lat[2 * li_sh : 2 * li_sh + lat_dim])
            sel_pf = torch.where(live[:, None], sel, self.config.num_experts) if live is not None else sel
            routed_lat_bf16 = self._run_grouped_prefill(lat_in, sel_pf, rw, out_dtype=torch.bfloat16)
            pending = self.concurrent_reduce.start(routed_lat_bf16)
            sh_gu_loc = F.linear(x, self.sh_gu_lat[: 2 * li_sh])
            sh_gu_peer = F.linear(x, self.sh_gu_lat[2 * li_sh + lat_dim :])
            s_act = silu_mul_replicated_pair_fp16(sh_gu_loc, sh_gu_peer)
            sh_out = F.linear(s_act, self.sh_down)
            routed_lat = self.concurrent_reduce.finish(pending, sh_out).to(torch.float16)
            combined = torch.addmm(sh_out, routed_lat, self.latent_out.t())
            return rms_norm_fp32(combined, self.post_norm, self.eps) if apply_post_norm else combined

        decode_sharded_shared = (
            t_len <= cs.max_bsz
            and self.sharded
            and self.full_reduce is not None
            and self.sh_local_inter < self.sh_inter
        )
        if decode_sharded_shared:
            # Decode/verify: read ONLY local half of shared_experts (zero extra HBM reads vs baseline!)
            li_sh = self.sh_local_inter
            proj = F.linear(x, self.sh_gu_lat[: 2 * li_sh + self.config.routed_hidden])
            s_act, lat_in = silu_mul_packed_split_fp16(proj, li_sh)
            sh_out = F.linear(s_act, self.sh_down[:, :li_sh])
        elif self.sh_local_inter < self.sh_inter:
            # Prefill with replicated [g_loc, u_loc, lat, g_peer, u_peer] layout
            proj = F.linear(x, self.sh_gu_lat)
            s_act, lat_in = silu_mul_packed_split_replicated_fp16(proj, self.sh_local_inter, self.config.routed_hidden)
            sh_out = F.linear(s_act, self.sh_down)
        else:
            proj = F.linear(x, self.sh_gu_lat)
            s_act, lat_in = silu_mul_packed_split_fp16(proj, self.sh_inter)
            sh_out = F.linear(s_act, self.sh_down)

        if t_len <= cs.max_bsz:
            rw_coop = (rw * live[:, None].to(rw.dtype)) if live is not None else rw
            ext.exl3_moe_coop(
                lat_in, sel, rw_coop,
                -1, -1, ex.in_features,
                ex.ptrs_g_trellis, ex.ptrs_g_suh, ex.ptrs_g_svh,
                ex.ptrs_u_trellis, ex.ptrs_u_suh, ex.ptrs_u_svh,
                ex.ptrs_d_trellis, ex.ptrs_d_suh, ex.ptrs_d_svh,
                None, None, None,
                kf, kf, kf,
                False, True,
                0, self.act_limit, True,
                cs.had_g, cs.had_u, cs.gu_g, cs.gu_u, cs.act_out, cs.d_out, cs.ctr,
                cs.out,
                None, None,
            )
            routed_lat = cs.out[:t_len].to(torch.float16)
        elif cs.has_grouped_prefill and t_len <= cs.prefill_max_tokens:
            sel_pf = torch.where(live[:, None], sel, self.config.num_experts) if live is not None else sel
            req_dtype = torch.bfloat16 if (self.sharded and not decode_sharded_shared) else torch.float16
            routed_lat = self._run_grouped_prefill(lat_in, sel_pf, rw, out_dtype=req_dtype)
        else:
            chunks = []
            for start in range(0, t_len, cs.max_bsz):
                end = min(t_len, start + cs.max_bsz)
                n = end - start
                ext.exl3_moe_coop(
                    lat_in[start:end].contiguous(),
                    sel[start:end].contiguous(),
                    rw[start:end].contiguous(),
                    -1, -1, ex.in_features,
                    ex.ptrs_g_trellis, ex.ptrs_g_suh, ex.ptrs_g_svh,
                    ex.ptrs_u_trellis, ex.ptrs_u_suh, ex.ptrs_u_svh,
                    ex.ptrs_d_trellis, ex.ptrs_d_suh, ex.ptrs_d_svh,
                    None, None, None,
                    kf, kf, kf,
                    False, True,
                    0, self.act_limit, True,
                    cs.had_g, cs.had_u, cs.gu_g, cs.gu_u, cs.act_out, cs.d_out, cs.ctr,
                    cs.out,
                    None, None,
                )
                chunks.append(cs.out[:n].to(torch.float16).clone())
            routed_lat = torch.cat(chunks, dim=0)

        if decode_sharded_shared:
            combined_partial = torch.addmm(sh_out, routed_lat, self.latent_out.t())
            combined = self.full_reduce(combined_partial.to(torch.bfloat16))
        else:
            if self.sharded:
                routed_lat = self.reduce(
                    routed_lat if routed_lat.dtype == torch.bfloat16 else routed_lat.to(torch.bfloat16)
                ).to(torch.float16)
            combined = torch.addmm(sh_out, routed_lat, self.latent_out.t())
        return rms_norm_fp32(combined, self.post_norm, self.eps) if apply_post_norm else combined
