# SPDX-License-Identifier: Apache-2.0
"""Dense L0 MLP and EXL3 Q1 MoE (SM120a exl3_moe_coop + DS3 router + TP2 all-reduce)."""

from __future__ import annotations

import sys
import torch
import torch.nn.functional as F

from ignition.components.collectives import PreparedAllReduce
from ignition.preparation.persistent import persistent_zeros

from .config import ModelConfig
from .weights import EXL3ExpertsWeight

_EXL3_EXT_PATH = "/work/exl3_ext_venv"
_MOE_TILE = 32  # Fixed tile width for exl3_moe_coop so prefill chunks share tiny scratch


def _ext():
    if _EXL3_EXT_PATH not in sys.path:
        sys.path.insert(0, _EXL3_EXT_PATH)
    import exllamav3_ext as ext
    return ext


def rms_norm_fp32_out(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    """Exact RMSNorm: FP32 variance, BF16 weight -> FP32 output."""
    xf = x.float()
    y = xf * torch.rsqrt(xf.square().mean(dim=-1, keepdim=True) + eps)
    return y * weight.float()


def rms_norm_fp16_out(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    """Exact RMSNorm: FP32 variance, BF16 weight -> FP16 output."""
    return rms_norm_fp32_out(x, weight, eps).to(torch.float16)


class EXL3CoopScratch:
    """Reusable per-rank scratch buffers for SM120a exl3_moe_coop (zeroed ctr persists)."""

    def __init__(self, max_bsz: int, topk: int, hi: int, local_inter: int, device: torch.device):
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
        # Must stay zero between launches (exl3_moe_coop resets every counter on last consumer)
        self.ctr = persistent_zeros((ctr_len,), dtype=torch.int32, device=device)
        self.out = persistent_zeros((max_bsz, hi), dtype=torch.float32, device=device)


class PreparedDenseMLP:
    """Layer 0 dense SwiGLU MLP with TP2 all-reduce and post_fc2_norm."""

    def __init__(
        self,
        layer: dict,
        config: ModelConfig,
        tokens: int,
        *,
        runtime=None,
        coordinator=None,
        session=None,
        name: str,
    ):
        self.gate = layer["mlp_gate"]
        self.up = layer["mlp_up"]
        self.down = layer["mlp_down"]
        self.post_norm = layer["mlp_post_norm"]
        self.eps = config.rms_norm_eps
        self.sharded = runtime is not None and runtime.world_size > 1
        if self.sharded:
            device = self.gate.device
            src = torch.zeros((tokens, config.hidden), dtype=torch.bfloat16, device=device)
            dst = torch.zeros((tokens, config.hidden), dtype=torch.bfloat16, device=device)
            self.reduce = PreparedAllReduce(
                src, dst, runtime=runtime, coordinator=coordinator, session=session, name=f"{name}.reduce"
            )
            self.reduce.functional(session=session)
        else:
            self.reduce = None

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        # x: (T, 3072) FP16
        g = F.linear(x, self.gate)
        u = F.linear(x, self.up)
        act = F.silu(g.float()).to(torch.float16) * u
        y = F.linear(act, self.down)  # (T, 3072) FP16
        if self.sharded:
            y = self.reduce(y.to(torch.bfloat16))
        return rms_norm_fp32_out(y, self.post_norm, self.eps)


class PreparedEXL3MoE:
    """Layers 1..41 latent EXL3 MoE (SM120a exl3_moe_coop + shared expert + TP2 reduce + combine norm)."""

    def __init__(
        self,
        layer: dict,
        config: ModelConfig,
        tokens: int,
        coop_scratch: EXL3CoopScratch,
        *,
        runtime=None,
        coordinator=None,
        session=None,
        name: str,
    ):
        self.experts: EXL3ExpertsWeight = layer["experts"]
        self.router_w = layer["router_w"]
        self.router_w_t = layer["router_w_t"]
        self.router_bias = layer["router_bias"]
        self.latent_in = layer["latent_in"]
        self.latent_out = layer["latent_out"]
        self.sh_gate = layer["sh_gate"]
        self.sh_up = layer["sh_up"]
        self.sh_down = layer["sh_down"]
        self.post_norm = layer["mlp_post_norm"]
        self.config = config
        self.eps = config.rms_norm_eps
        self.topk = config.num_experts_per_tok
        self.scale = config.routed_scaling_factor
        self.act_limit = config.swiglu_limit
        self.coop = coop_scratch
        self.sharded = runtime is not None and runtime.world_size > 1
        if self.sharded:
            device = self.router_w.device
            src = torch.zeros((tokens, config.hidden), dtype=torch.bfloat16, device=device)
            dst = torch.zeros((tokens, config.hidden), dtype=torch.bfloat16, device=device)
            self.reduce = PreparedAllReduce(
                src, dst, runtime=runtime, coordinator=coordinator, session=session, name=f"{name}.reduce"
            )
            self.reduce.functional(session=session)
        else:
            self.reduce = None

    def _route(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        ext = _ext()
        t_len = x.shape[0]
        ne = self.config.num_experts
        if t_len <= 16:
            logits = torch.empty((t_len, ne), dtype=torch.float32, device=x.device)
            ext.routing_gemv_f32(x, self.router_w, logits)
        else:
            logits = F.linear(x, self.router_w).float()
        sel = torch.empty((t_len, self.topk), dtype=torch.int64, device=x.device)
        rw = torch.empty((t_len, self.topk), dtype=torch.float16, device=x.device)
        # act_fn=1 = sigmoid (DS3 routing: sigmoid + e_score_correction_bias + norm_topk_prob * scale)
        ext.routing_ds3_group(logits, self.router_bias, sel, rw, self.scale, 0, 1, 1)
        return sel, rw

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        # x: (T, 3072) FP16
        ext = _ext()
        t_len = x.shape[0]
        sel, rw = self._route(x)

        # Shared expert (TP2 channel-sharded 768/768)
        sg = F.linear(x, self.sh_gate)
        su = F.linear(x, self.sh_up)
        s_act = F.silu(sg.float()).to(torch.float16) * su
        sh_out = F.linear(s_act, self.sh_down)  # (T, 3072) FP16

        # Latent in (3072 -> 1536)
        lat_in = F.linear(x, self.latent_in)  # (T, 1536) FP16

        # Routed EXL3 experts via SM120a exl3_moe_coop (channel-sharded 768/768, tiled <= 32 tokens)
        ex = self.experts
        cs = self.coop
        kf = float(ex.K)
        if t_len <= cs.max_bsz:
            lat_out_f32 = cs.out[:t_len]
            ext.exl3_moe_coop(
                lat_in, sel, rw,
                -1, -1, ex.in_features,
                ex.ptrs_g_trellis, ex.ptrs_g_suh, ex.ptrs_g_svh,
                ex.ptrs_u_trellis, ex.ptrs_u_suh, ex.ptrs_u_svh,
                ex.ptrs_d_trellis, ex.ptrs_d_suh, ex.ptrs_d_svh,
                None, None, None,
                kf, kf, kf,
                False, True,          # mcg=False, mul1=True (cb=2)
                0, self.act_limit, True,
                cs.had_g, cs.had_u, cs.gu_g, cs.gu_u, cs.act_out, cs.d_out, cs.ctr,
                lat_out_f32,
                None, None,
            )
            routed_lat = lat_out_f32.to(torch.float16)
        else:
            chunks = []
            for start in range(0, t_len, cs.max_bsz):
                end = min(t_len, start + cs.max_bsz)
                n = end - start
                out_slice = cs.out[:n]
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
                    out_slice,
                    None, None,
                )
                chunks.append(out_slice.to(torch.float16).clone())
            routed_lat = torch.cat(chunks, dim=0)

        # Latent out (1536 -> 3072) + shared expert partial -> single TP2 all-reduce!
        partial = F.linear(routed_lat, self.latent_out) + sh_out  # (T, 3072) FP16
        if self.sharded:
            combined = self.reduce(partial.to(torch.bfloat16))
        else:
            combined = partial
        return rms_norm_fp32_out(combined, self.post_norm, self.eps)
