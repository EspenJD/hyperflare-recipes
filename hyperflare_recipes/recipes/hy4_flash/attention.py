# SPDX-License-Identifier: Apache-2.0
"""Fused SM120 Triton MLA with learnable sinks, sliding-window rings, and compressed DSA indexer."""

from __future__ import annotations

import math
import os
import sys
import torch
import torch.nn.functional as F

from hyperflare_recipes.components.collectives import PreparedAllReduce
from ignition.preparation.persistent import persistent_copy

from .config import ModelConfig, PAGE_TOKENS
from .pool import IDX_TAIL_SLOTS
from .weights import hadamard_32
from .triton_ops import (
    expand_cand_pos,
    gate_mul_fp16,
    gate_mul_ht_fp16,
    indexed_write_kpool,
    indexed_idx_tail_members_and_update,
    indexed_write_planes_q8,
    paged_dsa_mla_flash_attn,
    paged_indexer_scores,
    q_split_rope_transpose_fp16,
    qkvg_post_proj_fp16,
    ring_write_ckv_kpe,
    rms_norm_fp16,
    rms_norm_fp32,
    rope_interleaved_fp16,
    rope_tail_fp16,
    sliding_mla_flash_attn,
)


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


def _rope_inv_freq(theta: float, rope_dim: int, device: torch.device) -> torch.Tensor:
    return 1.0 / (theta ** (torch.arange(0, rope_dim, 2, dtype=torch.float32, device=device) / rope_dim))


class PreparedAttention:
    """CUDA-graph-safe fused Hy4 attention (30 sliding-ring MLA + 12 paged indexed DSA-MLA)."""

    def __init__(
        self,
        layer: dict,
        config: ModelConfig,
        tokens: int,
        pool,
        *,
        mode: str,
        verify_width: int = 1,
        capture_snap: bool = False,
        runtime=None,
        shared_reduce=None,
        coordinator=None,
        session=None,
        name: str,
    ):
        self.layer_idx = layer["index"]
        self.is_indexed = layer["is_indexed"]
        self.mode = mode  # "decode", "prefill", or "verify"
        self.verify_width = verify_width
        self.capture_snap = capture_snap and self.is_indexed
        self.config = config
        self.pool = pool
        self.eps = config.rms_norm_eps
        self.kv_rank = config.kv_lora_rank
        self.nope = config.qk_nope_head_dim
        self.rope = config.qk_rope_head_dim
        self.qk_dim = config.qk_head_dim
        self.vd = config.v_head_dim
        self.sm_scale = self.qk_dim ** -0.5
        self.window = config.sliding_window
        self.index_ratio = config.index_ratio
        self.index_head_dim = config.index_head_dim
        self.index_n_heads = config.index_n_heads
        self.index_group_topk = config.index_group_topk
        self.index_candidate_topk = config.index_candidate_topk
        self.index_scale = (self.index_head_dim ** -0.5) * (self.index_n_heads ** -0.5)

        self.qkvg_proj = layer["qkvg_proj"]
        self.q_a_norm = layer["q_a_layernorm"]
        self.q_b_proj = layer["q_b_proj"]
        self.kv_a_norm = layer["kv_a_layernorm"]
        self.w_uk = layer["w_uk"]
        self.w_uv = layer["w_uv"]
        self.o_proj = layer["o_proj"]
        self.post_proj_norm = layer["post_proj_norm"]
        self.sinks = layer["sinks"]
        self.local_heads = self.sinks.shape[0]
        self.q_rank = config.q_lora_rank
        self.gate_dim = self.local_heads * self.vd

        device = self.qkvg_proj.device
        theta = config.rope_theta_indexed if self.is_indexed else config.rope_theta_sliding
        self.inv_freq = persistent_copy(_rope_inv_freq(theta, self.rope, device))

        if self.is_indexed:
            self.ix_q = layer["ix_q"]
            self.ix_tk_norm = layer["ix_tk_norm"]
            self.ix_kv = layer["ix_kv"]
            self.ix_kg = layer["ix_kg"]
            self.ix_ape = layer["ix_ape"]
            self.ix_k_norm = layer["ix_k_norm"]
            self.h32_fp32 = persistent_copy(hadamard_32(device=device, dtype=torch.float32))

        # Buffers populated during forward when mode == "verify" or capture_snap == True
        self.last_snap: torch.Tensor | None = None
        self.last_verify_kv: tuple[torch.Tensor, torch.Tensor] | None = None

        self.sharded = runtime is not None and runtime.world_size > 1
        if self.sharded:
            if shared_reduce is not None:
                self.reduce = shared_reduce
            else:
                src = torch.zeros((tokens, config.hidden), dtype=torch.bfloat16, device=device)
                dst = torch.zeros((tokens, config.hidden), dtype=torch.bfloat16, device=device)
                self.reduce = PreparedAllReduce(
                    src, dst, runtime=runtime, coordinator=coordinator, session=session, name=f"{name}.reduce"
                )
                self.reduce.functional(session=session)
        else:
            self.reduce = None

    def _project_qkvg(self, x: torch.Tensor, pos: torch.Tensor):
        t_len = x.shape[0]
        ext = _ext()
        max_qkvg_t = 32 if self.is_indexed else 48
        if (
            1 <= t_len <= max_qkvg_t
            and x.dtype == torch.float16
            and (x.shape[1] % 128 == 0)
            and (self.qkvg_proj.shape[0] % 16 == 0)
            and hasattr(ext, "hy4_linear_decode_fp16")
        ):
            qkvg = torch.empty((t_len, self.qkvg_proj.shape[0]), dtype=torch.float16, device=x.device)
            ext.hy4_linear_decode_fp16(x, self.qkvg_proj, qkvg, 32)
        else:
            qkvg = F.linear(x, self.qkvg_proj)
        o1 = self.q_rank
        o2 = o1 + self.kv_rank
        o3 = o2 + self.rope
        o4 = o3 + self.gate_dim
        o5 = o4 + self.index_head_dim if self.is_indexed else 0

        q_resid, ckv, k_pe, tk = qkvg_post_proj_fp16(
            qkvg,
            self.q_a_norm,
            self.kv_a_norm,
            pos,
            self.inv_freq,
            self.eps,
            o1, o2, o3, o4, o5,
            self.ix_tk_norm if self.is_indexed else None,
        )
        qi_pre = None
        if (
            self.is_indexed
            and 1 <= t_len <= 48
            and (q_resid.shape[1] % 128 == 0)
            and (self.q_b_proj.shape[0] % 32 == 0)
            and (self.ix_q.shape[0] % 32 == 0)
            and hasattr(ext, "hy4_linear_dual_decode_fp16")
        ):
            q_flat = torch.empty((t_len, self.q_b_proj.shape[0]), dtype=torch.float16, device=x.device)
            qi_flat = torch.empty((t_len, self.ix_q.shape[0]), dtype=torch.float16, device=x.device)
            ext.hy4_linear_dual_decode_fp16(q_resid, self.q_b_proj, self.ix_q, q_flat, qi_flat)
            q = q_flat.view(t_len, self.local_heads, self.qk_dim)
            qi_pre = qi_flat.view(t_len, self.index_n_heads, self.index_head_dim)
        else:
            q = F.linear(q_resid, self.q_b_proj).view(t_len, self.local_heads, self.qk_dim)

        q_nope_ht, q_pe = q_split_rope_transpose_fp16(q, pos, self.inv_freq, self.nope)
        q_lat = torch.bmm(q_nope_ht, self.w_uk.transpose(1, 2)).transpose(0, 1)

        gate = qkvg[:, o3:o4]
        hw_raw = qkvg[:, o5 : o5 + self.index_n_heads] if self.is_indexed else None
        return q_lat, q_pe, q_resid, ckv, k_pe, gate, tk, hw_raw, qi_pre

    def _group_keys(self, members: torch.Tensor, start_pos: torch.Tensor) -> torch.Tensor:
        grouped = members.float()
        values = F.linear(grouped, self.ix_kv)
        gates = F.linear(grouped, self.ix_kg) + self.ix_ape.unsqueeze(0)
        pooled = (values * torch.softmax(gates, dim=1)).sum(dim=1)
        pooled = rms_norm_fp16(pooled, self.ix_k_norm, self.eps)
        return rope_tail_fp16(pooled, start_pos, self.inv_freq, self.rope)

    def _attend_sliding(self, q_lat, q_pe, ckv, k_pe, metadata, sm=None) -> torch.Tensor:
        win_ckv, win_kpe = self.pool.sliding_ring(self.layer_idx)
        if sm is not None:
            pos, live, live_i8, safe_row, safe_pos = sm.pos, sm.live, sm.live_i8, sm.safe_row, sm.safe_pos
        else:
            pos = metadata.positions.to(torch.int64)
            live = pos >= 0
            live_i8 = live.to(torch.int8)
            req_state = metadata.state_rows.to(torch.int64).index_select(0, metadata.requests.to(torch.int64))
            safe_row = torch.where(live, req_state, 0)
            safe_pos = torch.where(live, pos, 0)

        if self.mode == "decode":
            ring_write_ckv_kpe(win_ckv, win_kpe, ckv, k_pe, safe_row, safe_pos, live)
            return sliding_mla_flash_attn(
                q_lat, q_pe, ckv, k_pe, win_ckv, win_kpe, self.sinks,
                metadata.state_rows, metadata.starts, metadata.query_start_loc, metadata.requests, pos, live, self.sm_scale,
                has_chunk_keys=False, live_i8=live_i8,
            )

        if self.mode == "verify":
            self.last_verify_kv = (ckv, k_pe)
            return sliding_mla_flash_attn(
                q_lat, q_pe, ckv, k_pe, win_ckv, win_kpe, self.sinks,
                metadata.state_rows, metadata.starts, metadata.query_start_loc, metadata.requests, pos, live, self.sm_scale,
                has_chunk_keys=True, live_i8=live_i8,
            )

        o_lat = sliding_mla_flash_attn(
            q_lat, q_pe, ckv, k_pe, win_ckv, win_kpe, self.sinks,
            metadata.state_rows, metadata.starts, metadata.query_start_loc, metadata.requests, pos, live, self.sm_scale,
            has_chunk_keys=True, live_i8=live_i8,
        )
        write_live = sm.pf_write_live if (sm is not None and sm.pf_write_live is not None) else (
            live & (pos >= (metadata.starts[0].to(torch.int64) + metadata.lengths[0].to(torch.int64) - self.window))
        )
        ring_write_ckv_kpe(win_ckv, win_kpe, ckv, k_pe, safe_row, safe_pos, write_live)
        return o_lat

    def _attend_indexed(self, q_lat, q_pe, q_resid, ckv, k_pe, tk, hw_raw, metadata, sm=None, qi_pre=None) -> torch.Tensor:
        ext = _ext()
        ckv_q_pages, ckv_s_pages, kpe_q_pages, kpe_s_pages, kpool_pages = self.pool.indexed_planes(self.layer_idx)
        idx_tail = self.pool.idx_tail(self.layer_idx)
        r = self.index_ratio
        gpp = PAGE_TOKENS // r
        t_len = q_lat.shape[0]
        tok_bt = metadata.token_page_table
        max_pages = tok_bt.shape[1]
        if sm is not None:
            pos, live, live_i8, safe_pos = sm.pos, sm.live, sm.live_i8, sm.safe_pos
            safe_row, idx_write_live_i8 = sm.safe_row, sm.idx_write_live_i8
            valid_kpool, safe_page, g_in_page = sm.valid_kpool, sm.safe_page, sm.g_in_page
            g_start_pos, own_g = sm.g_start_rope_pos, sm.own_g
            own_g_i32, req_i32 = sm.own_g_i32, sm.req_i32
            rope_pos = sm.rope_pos
        else:
            pos = metadata.positions.to(torch.int64)
            live = pos >= 0
            live_i8 = live.to(torch.int8)
            safe_pos = torch.where(live, pos, 0)
            req_idx = metadata.requests.to(torch.int64)
            req_i32 = metadata.requests.to(torch.int32)
            req_state = metadata.state_rows.to(torch.int64).index_select(0, req_idx)
            safe_row = torch.where(live, req_state, 0)
            req_end = metadata.starts.to(torch.int64).index_select(0, req_idx) + metadata.lengths.to(torch.int64).index_select(0, req_idx)
            idx_write_live_i8 = (live & (pos >= (req_end - IDX_TAIL_SLOTS))).to(torch.int8)
            p_idx = (safe_pos // PAGE_TOKENS).clamp(0, max_pages - 1)
            phys_page = tok_bt.gather(1, p_idx.view(-1, 1)).squeeze(1).to(torch.int64)
            valid_page = live & (phys_page >= 0)
            valid_kpool = valid_page & ((safe_pos % r) == (r - 1))
            safe_page = torch.where(valid_page, phys_page, 0)
            off_in_page = torch.where(valid_page, safe_pos % PAGE_TOKENS, 0)
            g_in_page = off_in_page // r
            g_start_pos = (safe_pos // r) * r
            own_g = safe_pos // r
            own_g_i32 = torch.where(live, own_g, 0).clamp(0, max_pages * gpp).to(torch.int32)
            rope_pos = safe_pos

        indexed_write_planes_q8(
            ckv_q_pages, ckv_s_pages, kpe_q_pages, kpe_s_pages,
            ckv, k_pe, self.h32_fp32, tok_bt, safe_pos, live, live_i8=live_i8,
        )

        members = indexed_idx_tail_members_and_update(
            idx_tail, tk, safe_row, safe_pos, live_i8, idx_write_live_i8, r,
        )
        if (
            self.index_ratio == 4
            and self.index_head_dim == 128
            and self.rope == 64
            and hasattr(ext, "hy4_group_keys_write_kpool")
        ):
            g_start_i64 = (
                g_start_pos
                if (g_start_pos.dtype == torch.int64 and g_start_pos.is_contiguous())
                else g_start_pos.to(torch.int64).contiguous()
            )
            ext.hy4_group_keys_write_kpool(
                members, self.ix_kv, self.ix_kg, self.ix_ape, self.ix_k_norm,
                g_start_i64, self.inv_freq, safe_page, g_in_page, valid_kpool,
                kpool_pages, self.eps,
            )
        else:
            pooled = self._group_keys(members, g_start_pos)
            indexed_write_kpool(kpool_pages, pooled, safe_page, g_in_page, valid_kpool)

        qi = qi_pre if qi_pre is not None else F.linear(q_resid, self.ix_q).view(t_len, self.index_n_heads, self.index_head_dim)
        qi = rope_tail_fp16(qi, rope_pos, self.inv_freq, self.rope)
        hw = hw_raw.float()

        g_total = max_pages * gpp
        k_sel = min(self.index_group_topk - 1, g_total)
        k_sel_pad = ((k_sel + 31) // 32) * 32

        sc = paged_indexer_scores(
            qi, hw, kpool_pages, tok_bt, own_g, live, self.index_scale, g_total,
            req_i32=req_i32, own_g_i32=own_g_i32, live_i8=live_i8, no_backfill=True,
        )
        gi = torch.empty((t_len, k_sel_pad), dtype=torch.int32, device=pos.device)
        ext.dsa_topk(sc, gi, k_sel, own_g_i32, 1)
        cand_pos = expand_cand_pos(gi, own_g, safe_pos, live, k_sel, r)

        if self.capture_snap:
            if cand_pos.shape[1] < self.index_candidate_topk:
                pad_cols = self.index_candidate_topk - cand_pos.shape[1]
                self.last_snap = torch.cat(
                    (cand_pos, torch.full((t_len, pad_cols), -1, dtype=torch.int32, device=pos.device)),
                    dim=1,
                )
            else:
                self.last_snap = cand_pos[:, : self.index_candidate_topk]

        return paged_dsa_mla_flash_attn(
            q_lat, q_pe,
            ckv_q_pages, ckv_s_pages, kpe_q_pages, kpe_s_pages,
            self.sinks, tok_bt, cand_pos, live, self.sm_scale, live_i8=live_i8,
        )

    def forward_to_ogated(self, x: torch.Tensor, metadata, step_meta=None) -> torch.Tensor:
        rope_pos = step_meta.rope_pos if step_meta is not None else metadata.positions.clamp(min=0).to(torch.int64)
        q_lat, q_pe, q_resid, ckv, k_pe, gate, tk, hw_raw, qi_pre = self._project_qkvg(x, rope_pos)
        if self.is_indexed:
            o_lat = self._attend_indexed(q_lat, q_pe, q_resid, ckv, k_pe, tk, hw_raw, metadata, step_meta, qi_pre=qi_pre)
        else:
            o_lat = self._attend_sliding(q_lat, q_pe, ckv, k_pe, metadata, step_meta)

        # o_lat is already backed by (H, T, 512) contiguous -> o_lat.transpose(0, 1) is zero-copy!
        o_lat_ht = o_lat.transpose(0, 1)
        t_len = x.shape[0]
        ext = _ext()
        if (
            1 <= t_len <= 16
            and self.vd == 256
            and self.kv_rank == 512
            and o_lat_ht.is_contiguous()
            and hasattr(ext, "hy4_mla_uv_gate_decode")
        ):
            o_gated = torch.empty((t_len, self.local_heads * self.vd), dtype=torch.float16, device=x.device)
            ext.hy4_mla_uv_gate_decode(o_lat_ht, self.w_uv, gate, o_gated)
            return o_gated
        o_ht = torch.bmm(o_lat_ht, self.w_uv.transpose(1, 2))  # (H, T, VD) contiguous
        return gate_mul_ht_fp16(o_ht, gate)

    def __call__(self, x: torch.Tensor, metadata, step_meta=None, *, apply_post_norm: bool = True) -> torch.Tensor:
        o_gated = self.forward_to_ogated(x, metadata, step_meta)
        partial = F.linear(o_gated, self.o_proj)
        if self.sharded:
            reduced = self.reduce(partial.to(torch.bfloat16))
        else:
            reduced = partial
        return rms_norm_fp32(reduced, self.post_proj_norm, self.eps) if apply_post_norm else reduced
