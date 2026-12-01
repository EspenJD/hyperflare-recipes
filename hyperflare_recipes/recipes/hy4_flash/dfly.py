# SPDX-License-Identifier: Apache-2.0
"""DFly2 5-layer parallel block drafter for Hy4-flash in pure-Rust HyperFlare (TP2)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
import torch.nn.functional as F

from hyperflare_recipes.components.collectives import PreparedAllReduce
from ignition.preparation.persistent import persistent_copy

from .attention import _rope_inv_freq
from .config import ModelConfig
from .decoder import FP32VocabularyHead
from .moe import _ext
from .triton_ops import (
    dfly_corr_act_fp16,
    dfly_paged_mla_flash_attn,
    gate_mul_ht_fp16,
    q_split_rope_transpose_fp16,
    qkvg_post_proj_fp16,
    rms_norm_fp16,
    rms_norm_fp32,
    silu_mul_packed_fp16,
)


from .weights import DFlyWeights, hadamard_32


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
        shared_reduce=None,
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
        self.qkvg_proj = layer["qkvg_proj"]
        self.q_a_layernorm = layer["q_a_layernorm"]
        self.q_b_proj = layer["q_b_proj"]
        self.kv_a_layernorm = layer["kv_a_layernorm"]
        self.w_uk = layer["w_uk"]
        self.w_uv = layer["w_uv"]
        self.o_proj = layer["o_proj"]
        self.post_proj_norm = layer["post_proj_norm"]
        self.sinks = layer["sinks"]
        self.local_heads = self.sinks.shape[0]
        self.q_rank = config.q_lora_rank
        self.gate_dim = self.local_heads * self.vd
        self.h32_fp16 = persistent_copy(hadamard_32(device=self.qkvg_proj.device, dtype=torch.float16))

        self.post_attention_layernorm = layer["post_attention_layernorm"]
        self.mlp_gu = layer["mlp_gu"]
        self.mlp_down = layer["mlp_down"]

        self.sharded = runtime is not None and runtime.world_size > 1
        if self.sharded:
            if shared_reduce is not None:
                self.attn_reduce = shared_reduce
                self.mlp_reduce = shared_reduce
            else:
                dev = self.qkvg_proj.device
                s1 = torch.zeros((tokens, config.hidden), dtype=torch.bfloat16, device=dev)
                d1 = torch.zeros((tokens, config.hidden), dtype=torch.bfloat16, device=dev)
                r = PreparedAllReduce(
                    s1, d1, runtime=runtime, coordinator=coordinator, session=session, name=f"{name}.reduce"
                )
                r.functional(session=session)
                self.attn_reduce = self.mlp_reduce = r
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
        *,
        u_in: torch.Tensor | None = None,
        next_norm_w: torch.Tensor | None = None,
    ):
        # h: (B * W, 3072) FP32
        t_len = h.shape[0]
        u = u_in if u_in is not None else rms_norm_fp16(h, self.input_layernorm, self.eps)

        ext = _ext()
        if (
            1 <= t_len <= 48
            and (u.shape[1] % 128 == 0)
            and (self.qkvg_proj.shape[0] % 16 == 0)
            and hasattr(ext, "hy4_linear_decode_fp16")
        ):
            qkvg = torch.empty((t_len, self.qkvg_proj.shape[0]), dtype=torch.float16, device=u.device)
            ext.hy4_linear_decode_fp16(u, self.qkvg_proj, qkvg, 32)
        else:
            qkvg = F.linear(u, self.qkvg_proj)
        o1 = self.q_rank
        o2 = o1 + self.kv_rank
        o3 = o2 + self.rope
        o4 = o3 + self.gate_dim

        q_resid, b_ckv, b_kpe, _ = qkvg_post_proj_fp16(
            qkvg, self.q_a_layernorm, self.kv_a_layernorm, rpos, self.inv_freq,
            self.eps, o1, o2, o3,
        )
        q = F.linear(q_resid, self.q_b_proj).view(t_len, self.local_heads, self.qk_dim)
        q_nope_ht, q_pe = q_split_rope_transpose_fp16(q, rpos, self.inv_freq, self.nope)
        q_lat = torch.bmm(q_nope_ht, self.w_uk.transpose(1, 2)).transpose(0, 1)
        gate = qkvg[:, o3:o4]

        b_ckv_rot = torch.matmul(b_ckv.view(-1, self.kv_rank // 32, 32), self.h32_fp16).view(-1, self.kv_rank)
        ckv_q_pages, ckv_s_pages, kpe_q_pages, kpe_s_pages, _ = self.pool.indexed_planes(self.target_layer_idx)
        o_lat = dfly_paged_mla_flash_attn(
            q_lat, q_pe, b_ckv_rot, b_kpe,
            ckv_q_pages, ckv_s_pages, kpe_q_pages, kpe_s_pages,
            self.sinks, page_tables, snap, starts, active, self.sm_scale, width,
        )
        o_lat_ht = o_lat.transpose(0, 1)
        if (
            1 <= t_len <= 16
            and self.vd == 256
            and self.kv_rank == 512
            and hasattr(ext, "hy4_mla_uv_gate_decode")
        ):
            o_lat_ht_c = o_lat_ht if o_lat_ht.is_contiguous() else o_lat_ht.contiguous()
            o_gated = torch.empty((t_len, self.local_heads * self.vd), dtype=torch.float16, device=h.device)
            ext.hy4_mla_uv_gate_decode(o_lat_ht_c, self.w_uv, gate, o_gated)
        else:
            o_unfolded_ht = torch.bmm(o_lat_ht, self.w_uv.transpose(1, 2))
            o_gated = gate_mul_ht_fp16(o_unfolded_ht, gate)
        partial_a = F.linear(o_gated, self.o_proj)
        reduced_a = self.attn_reduce(partial_a.to(torch.bfloat16)) if self.sharded else partial_a
        if (
            reduced_a.dtype == torch.bfloat16
            and h.shape[1] == 3072
            and hasattr(ext, "hy4_dfly_res_postnorm_prenorm")
        ):
            h_next = torch.empty_like(h)
            u_m = torch.empty((t_len, h.shape[1]), dtype=torch.float16, device=h.device)
            ext.hy4_dfly_res_postnorm_prenorm(
                h, reduced_a, self.post_proj_norm, self.post_attention_layernorm, h_next, u_m, self.eps
            )
            h = h_next
        else:
            h = h + rms_norm_fp32(reduced_a, self.post_proj_norm, self.eps)
            u_m = rms_norm_fp16(h, self.post_attention_layernorm, self.eps)

        # Dense SwiGLU MLP (packed [gate, up] + fused Triton SwiGLU)
        act = silu_mul_packed_fp16(F.linear(u_m, self.mlp_gu))
        partial_m = F.linear(act, self.mlp_down)
        reduced_m = self.mlp_reduce(partial_m.to(torch.bfloat16)) if self.sharded else partial_m
        if next_norm_w is not None:
            if (
                reduced_m.dtype == torch.bfloat16
                and h.shape[1] == 3072
                and hasattr(ext, "hy4_dfly_res_add_prenorm")
            ):
                h_out = torch.empty_like(h)
                u_next = torch.empty((t_len, h.shape[1]), dtype=torch.float16, device=h.device)
                ext.hy4_dfly_res_add_prenorm(h, reduced_m, next_norm_w, h_out, u_next, self.eps)
                return h_out, u_next
            h_out = h + reduced_m.float()
            return h_out, rms_norm_fp16(h_out, next_norm_w, self.eps)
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
        shared_dfly_reduce = None
        if runtime is not None and runtime.world_size > 1:
            s_buf = torch.zeros((batch * width, self.config.hidden), dtype=torch.bfloat16, device=dev)
            d_buf = torch.zeros((batch * width, self.config.hidden), dtype=torch.bfloat16, device=dev)
            shared_dfly_reduce = PreparedAllReduce(
                s_buf, d_buf, runtime=runtime, coordinator=coordinator, session=session, name=f"{name}.reduce"
            )
            shared_dfly_reduce.functional(session=session)
        self.blocks = tuple(
            PreparedDFlyBlock(
                layer,
                self.config,
                batch * width,
                pool,
                self.inv_freq,
                runtime=runtime,
                shared_reduce=shared_dfly_reduce,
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
        rope_starts: torch.Tensor | None = None,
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

        r_base = starts if rope_starts is None else rope_starts
        rpos = (r_base.clamp_min(0).to(torch.int64).view(B, 1) + torch.arange(W, device=dev, dtype=torch.int64).view(1, W)).reshape(-1)
        h = x.reshape(B * W, self.config.hidden)
        n_blk = len(self.blocks)
        u = rms_norm_fp16(h, self.blocks[0].input_layernorm, self.eps)
        for idx, blk in enumerate(self.blocks):
            nxt_w = self.blocks[idx + 1].input_layernorm if (idx + 1 < n_blk) else self.dfly.final_norm
            h, u = blk(
                h, rpos, page_tables, snaps[:, idx].contiguous(), starts, active, W,
                u_in=u, next_norm_w=nxt_w,
            )

        return u.view(B, W, self.config.hidden)

    def prepare_correction(self, z: torch.Tensor) -> torch.Tensor:
        """Batched pre-projection of z[:, 1:] for all w-1 autoregressive correction steps -> (B, W-1, 2*H) FP16."""
        B, W, D = z.shape
        z_tail = z[:, 1:].reshape(B * (W - 1), D)
        h_norm = rms_norm_fp16(z_tail, self.dfly.corr_hidden_norm, self.eps)
        return F.linear(h_norm, self.dfly.corr_h_gu).view(B, W - 1, -1)

    def correction_logits_fast(self, z_col: torch.Tensor, h_gu: torch.Tensor, prev_tokens: torch.Tensor) -> torch.Tensor:
        """One pre-split autoregressive correction + shared FP32 lm_head step -> logits (B, V) FP32."""
        prev_safe = prev_tokens.clamp(0, self.config.vocab_size - 1).to(torch.int64)
        prev_emb = self.weights.embedding.index_select(0, prev_safe).to(torch.float16)
        e_norm = rms_norm_fp16(prev_emb, self.dfly.corr_embed_norm, self.eps)
        ext = _ext()
        b_len = e_norm.shape[0]
        if (
            1 <= b_len <= 48
            and hasattr(ext, "hy4_dfly_corr_act_decode_fp16")
            and hasattr(ext, "hy4_linear_add_f32_decode")
        ):
            act = torch.empty((b_len, self.dfly.corr_e_gu.shape[0] // 2), dtype=torch.float16, device=e_norm.device)
            ext.hy4_dfly_corr_act_decode_fp16(e_norm, self.dfly.corr_e_gu, h_gu, act)
            z_c = z_col if z_col.is_contiguous() else z_col.contiguous()
            c = torch.empty((b_len, z_c.shape[1]), dtype=torch.float32, device=e_norm.device)
            ext.hy4_linear_add_f32_decode(act, self.dfly.corr_down, z_c, c)
        else:
            e_gu = F.linear(e_norm, self.dfly.corr_e_gu)
            act = dfly_corr_act_fp16(h_gu, e_gu)
            c = z_col.float() + F.linear(act, self.dfly.corr_down).float()
        return self.head(c)

    def correction_logits(self, z_col: torch.Tensor, prev_tokens: torch.Tensor) -> torch.Tensor:
        """Compatibility wrapper for standalone correction step -> logits (B, V) FP32."""
        h_norm = rms_norm_fp16(z_col.contiguous(), self.dfly.corr_hidden_norm, self.eps)
        h_gu = F.linear(h_norm, self.dfly.corr_h_gu)
        return self.correction_logits_fast(z_col, h_gu, prev_tokens)
