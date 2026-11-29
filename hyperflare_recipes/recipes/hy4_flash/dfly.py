# SPDX-License-Identifier: Apache-2.0
"""DFly2 5-layer parallel block drafter for Hy4-flash in pure-Rust HyperFlare (TP2)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
import torch.nn.functional as F

from ignition.components.collectives import PreparedAllReduce
from ignition.preparation.persistent import persistent_copy

from .attention import _rope_inv_freq
from .config import ModelConfig
from .decoder import FP32VocabularyHead
from .triton_ops import (
    dfly_paged_mla_flash_attn,
    gate_mul_fp16,
    rms_norm_fp16,
    rms_norm_fp32,
    rope_interleaved_fp16,
)


from .weights import DFlyWeights


class PreparedDFlyBlock:
    """One DFly2 pre-norm draft layer reading target layer L's paged KV cache (read-only)."""

    def __init__(
        self,
        layer: dict[str, Any],
        config: ModelConfig,
        tokens: int,
        pool,
        inv_freq: torch.Tensor,
        *,
        runtime=None,
        coordinator=None,
        session=None,
        name: str,
    ):
        self.draft_idx = layer["draft_idx"]
        self.target_layer_idx = layer["target_layer_idx"]
        self.pool = pool
        self.inv_freq = inv_freq
        self.eps = config.rms_norm_eps
        self.kv_rank = config.kv_lora_rank
        self.nope = config.qk_nope_head_dim
        self.rope = config.qk_rope_head_dim
        self.qk_dim = config.qk_head_dim
        self.vd = config.v_head_dim
        self.sm_scale = self.qk_dim ** -0.5

        self.input_layernorm = layer["input_layernorm"]
        self.q_a_proj = layer["q_a_proj"]
        self.q_a_layernorm = layer["q_a_layernorm"]
        self.q_b_proj = layer["q_b_proj"]
        self.kv_a_proj = layer["kv_a_proj"]
        self.kv_a_layernorm = layer["kv_a_layernorm"]
        self.w_uk = layer["w_uk"]
        self.w_uv = layer["w_uv"]
        self.linear_gate = layer["linear_gate"]
        self.o_proj = layer["o_proj"]
        self.post_proj_norm = layer["post_proj_norm"]
        self.sinks = layer["sinks"]
        self.local_heads = self.sinks.shape[0]

        self.post_attention_layernorm = layer["post_attention_layernorm"]
        self.mlp_gate = layer["mlp_gate"]
        self.mlp_up = layer["mlp_up"]
        self.mlp_down = layer["mlp_down"]

        self.sharded = runtime is not None and runtime.world_size > 1
        if self.sharded:
            dev = self.q_a_proj.device
            s1 = torch.zeros((tokens, config.hidden), dtype=torch.bfloat16, device=dev)
            d1 = torch.zeros((tokens, config.hidden), dtype=torch.bfloat16, device=dev)
            self.attn_reduce = PreparedAllReduce(
                s1, d1, runtime=runtime, coordinator=coordinator, session=session, name=f"{name}.attn_reduce"
            )
            self.attn_reduce.functional(session=session)
            s2 = torch.zeros((tokens, config.hidden), dtype=torch.bfloat16, device=dev)
            d2 = torch.zeros((tokens, config.hidden), dtype=torch.bfloat16, device=dev)
            self.mlp_reduce = PreparedAllReduce(
                s2, d2, runtime=runtime, coordinator=coordinator, session=session, name=f"{name}.mlp_reduce"
            )
            self.mlp_reduce.functional(session=session)
        else:
            self.attn_reduce = self.mlp_reduce = None

    def __call__(
        self,
        h: torch.Tensor,
        rpos: torch.Tensor,
        page_tables: torch.Tensor,
        snap: torch.Tensor,
        starts: torch.Tensor,
        active: torch.Tensor,
        width: int,
    ) -> torch.Tensor:
        # h: (B * W, 3072) FP32
        t_len = h.shape[0]
        u = rms_norm_fp16(h, self.input_layernorm, self.eps)

        q_resid = rms_norm_fp16(F.linear(u, self.q_a_proj), self.q_a_layernorm, self.eps)
        q = F.linear(q_resid, self.q_b_proj).view(t_len, self.local_heads, self.qk_dim)
        q_nope = q[:, :, : self.nope]
        q_pe = rope_interleaved_fp16(q[:, :, self.nope :].contiguous(), rpos, self.inv_freq)
        q_lat = torch.bmm(q_nope.transpose(0, 1).contiguous(), self.w_uk).transpose(0, 1).contiguous()

        kv_a = F.linear(u, self.kv_a_proj)
        b_ckv = rms_norm_fp16(kv_a[:, : self.kv_rank].contiguous(), self.kv_a_layernorm, self.eps)
        b_kpe = rope_interleaved_fp16(kv_a[:, self.kv_rank :].contiguous(), rpos, self.inv_freq)

        ckv_pages, kpe_pages, _, _ = self.pool.indexed_planes(self.target_layer_idx)
        o_lat = dfly_paged_mla_flash_attn(
            q_lat, q_pe, b_ckv, b_kpe, ckv_pages, kpe_pages, self.sinks,
            page_tables, snap, starts, active, self.sm_scale, width,
        )
        o_unfolded = torch.bmm(o_lat.transpose(0, 1).contiguous(), self.w_uv).transpose(0, 1).reshape(t_len, self.local_heads * self.vd)
        o_gated = gate_mul_fp16(o_unfolded, F.linear(u, self.linear_gate))
        partial_a = F.linear(o_gated, self.o_proj)
        reduced_a = self.attn_reduce(partial_a.to(torch.bfloat16)) if self.sharded else partial_a
        h = h + rms_norm_fp32(reduced_a, self.post_proj_norm, self.eps)

        # Dense SwiGLU MLP (no clamp, no post_norm)
        u_m = rms_norm_fp16(h, self.post_attention_layernorm, self.eps)
        g = F.linear(u_m, self.mlp_gate)
        up = F.linear(u_m, self.mlp_up)
        act = F.silu(g.float()).to(torch.float16) * up
        partial_m = F.linear(act, self.mlp_down)
        reduced_m = self.mlp_reduce(partial_m.to(torch.bfloat16)) if self.sharded else partial_m
        return h + reduced_m.float()


class PreparedDFly2:
    """Full DFly2 parallel block drafter + autoregressive hidden-correction head."""

    def __init__(
        self,
        weights,
        pool,
        batch: int,
        width: int,
        *,
        runtime=None,
        vocabulary_runtime=None,
        coordinator=None,
        session=None,
        name: str,
    ):
        self.weights = weights
        self.dfly: DFlyWeights = weights.dfly
        self.config: ModelConfig = weights.config
        self.pool = pool
        self.batch = batch
        self.width = width
        self.eps = self.config.rms_norm_eps
        self.mask_id = self.config.dfly_mask_token_id
        dev = weights.embedding.device

        self.inv_freq = persistent_copy(_rope_inv_freq(self.config.rope_theta_indexed, self.config.qk_rope_head_dim, dev))
        self.blocks = tuple(
            PreparedDFlyBlock(
                layer,
                self.config,
                batch * width,
                pool,
                self.inv_freq,
                runtime=runtime,
                coordinator=coordinator,
                session=session,
                name=f"{name}.b{layer['draft_idx']}",
            )
            for layer in self.dfly.layers
        )

        local_vocab = weights.head.shape[0]
        self.local_logits = torch.zeros((batch, local_vocab), dtype=torch.float32, device=dev)
        self.logits = torch.zeros((batch, self.config.vocab_size), dtype=torch.float32, device=dev)
        self.head = FP32VocabularyHead(
            weights.head,
            self.local_logits,
            self.logits,
            runtime=vocabulary_runtime,
            coordinator=coordinator,
            session=session,
            name=f"{name}.head",
        )

    def block_forward(
        self,
        pending: torch.Tensor,
        last_hidden: torch.Tensor,
        snaps: torch.Tensor,
        starts: torch.Tensor,
        page_tables: torch.Tensor,
        active: torch.Tensor,
    ) -> torch.Tensor:
        """Run 5-layer DFly2 block over [pending, M, ..., M] -> z (B, W, 3072) FP16."""
        B, W = self.batch, self.width
        dev = pending.device
        ids = torch.full((B, W), self.mask_id, dtype=torch.int64, device=dev)
        ids[:, 0].copy_(pending.clamp(0, self.config.vocab_size - 1))

        x = self.weights.embedding.index_select(0, ids.reshape(-1)).view(B, W, self.config.hidden).float()

        # Slot-0 MTP fusion: x0 + gate * eh_proj(cat(enorm(x0), hnorm(h_t)))
        x0 = x[:, 0].contiguous()
        v_fus = torch.cat(
            (
                rms_norm_fp16(x0, self.dfly.enorm, self.eps),
                rms_norm_fp16(last_hidden, self.dfly.hnorm, self.eps),
            ),
            dim=-1,
        )
        x0_fused = x0 + self.dfly.fusion_gate * F.linear(v_fus, self.dfly.eh_proj).float()
        x = torch.cat((x0_fused.unsqueeze(1), x[:, 1:]), dim=1)

        rpos = (starts.clamp_min(0).to(torch.int64).view(B, 1) + torch.arange(W, device=dev, dtype=torch.int64).view(1, W)).reshape(-1)
        h = x.reshape(B * W, self.config.hidden)
        for idx, blk in enumerate(self.blocks):
            h = blk(h, rpos, page_tables, snaps[:, idx].contiguous(), starts, active, W)

        return rms_norm_fp16(h, self.dfly.final_norm, self.eps).view(B, W, self.config.hidden)

    def correction_logits(self, z_col: torch.Tensor, prev_tokens: torch.Tensor) -> torch.Tensor:
        """One autoregressive correction + shared FP32 lm_head step -> logits (B, V) FP32."""
        prev_safe = prev_tokens.clamp(0, self.config.vocab_size - 1).to(torch.int64)
        prev_emb = self.weights.embedding.index_select(0, prev_safe).to(torch.float16)
        v = torch.cat(
            (
                rms_norm_fp16(z_col.contiguous(), self.dfly.corr_hidden_norm, self.eps),
                rms_norm_fp16(prev_emb, self.dfly.corr_embed_norm, self.eps),
            ),
            dim=-1,
        )
        g = F.linear(v, self.dfly.corr_gate)
        u = F.linear(v, self.dfly.corr_up)
        act = F.silu(g.float()).to(torch.float16) * u
        c = z_col.float() + F.linear(act, self.dfly.corr_down).float()
        return self.head(c)
