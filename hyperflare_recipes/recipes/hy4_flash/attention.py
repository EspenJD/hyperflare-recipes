# SPDX-License-Identifier: Apache-2.0
"""Absorbed MLA with learnable sinks, sliding-window rings, and compressed DSA indexer."""

from __future__ import annotations

import math
import sys
import torch
import torch.nn.functional as F

from ignition.components.collectives import PreparedAllReduce
from ignition.preparation.persistent import persistent_copy

from .config import ModelConfig, PAGE_TOKENS
from .moe import rms_norm_fp16_out, rms_norm_fp32_out

_EXL3_EXT_PATH = "/work/exl3_ext_venv"


def _ext():
    if _EXL3_EXT_PATH not in sys.path:
        sys.path.insert(0, _EXL3_EXT_PATH)
    import exllamav3_ext as ext
    return ext


def _rope_inv_freq(theta: float, rope_dim: int, device: torch.device) -> torch.Tensor:
    return 1.0 / (theta ** (torch.arange(0, rope_dim, 2, dtype=torch.float32, device=device) / rope_dim))


def _rope_interleaved(x: torch.Tensor, pos: torch.Tensor, inv_freq: torch.Tensor) -> torch.Tensor:
    """Interleaved RoPE matching Hy4 reference (cos/sin rounded to BF16, FP32 math, FP16 out)."""
    f = pos.float().unsqueeze(-1) * inv_freq
    cos = f.cos().to(torch.bfloat16).float()
    sin = f.sin().to(torch.bfloat16).float()
    while cos.ndim < x.ndim:
        cos = cos.unsqueeze(-2)
        sin = sin.unsqueeze(-2)
    xf = x.float().unflatten(-1, (-1, 2))
    x0, x1 = xf[..., 0], xf[..., 1]
    out = torch.stack((x0 * cos - x1 * sin, x1 * cos + x0 * sin), dim=-1).flatten(-2)
    return out.to(torch.float16)


def _rope_tail(x: torch.Tensor, pos: torch.Tensor, inv_freq: torch.Tensor, rope_dim: int) -> torch.Tensor:
    head = x[..., :-rope_dim]
    tail = _rope_interleaved(x[..., -rope_dim:], pos, inv_freq)
    return torch.cat((head, tail), dim=-1)


def _mla_with_sinks(
    q_lat: torch.Tensor,
    q_pe: torch.Tensor,
    k_ckv: torch.Tensor,
    k_pe: torch.Tensor,
    valid_mask: torch.Tensor,
    sinks: torch.Tensor,
    sm_scale: float,
) -> torch.Tensor:
    scores = (
        torch.bmm(q_lat, k_ckv.transpose(1, 2)).float()
        + torch.bmm(q_pe, k_pe.transpose(1, 2)).float()
    ) * sm_scale
    scores = scores.masked_fill(~valid_mask.unsqueeze(1), float("-inf"))
    sink_col = sinks.view(1, -1, 1).expand(scores.shape[0], -1, 1)
    probs = torch.softmax(torch.cat((scores, sink_col), dim=-1), dim=-1)[..., :-1].to(torch.float16)
    return torch.bmm(probs, k_ckv)



def _ring_write_rows(ring: torch.Tensor, rows: torch.Tensor, slots: torch.Tensor, values: torch.Tensor) -> None:
    """CUDA-graph-safe in-place scatter into strided state_pool ring (S, W, D) using 64-elem (128B) slices."""
    d = ring.shape[-1]
    s0 = ring.stride(0)
    assert s0 % 64 == 0 and d % 64 == 0, f"ring stride {s0} / dim {d} must be 64-elem aligned"
    blocks_per_row = s0 // 64
    chunks = d // 64
    total_blocks = (ring.shape[0] - 1) * blocks_per_row + ring.shape[1] * chunks
    flat64 = ring.as_strided((total_blocks, 64), (64, 1))
    base = rows * blocks_per_row + slots * chunks
    if chunks == 1:
        flat64.index_copy_(0, base, values.reshape(-1, 64))
    else:
        ar = torch.arange(chunks, device=rows.device, dtype=torch.int64).view(1, chunks)
        idx = (base.view(-1, 1) + ar).reshape(-1)
        flat64.index_copy_(0, idx, values.reshape(-1, 64))


def _ring_read_single_row(ring: torch.Tensor, row0: torch.Tensor, slots: torch.Tensor) -> torch.Tensor:
    """CUDA-graph-safe gather of slots from one state row of strided ring (S, W, D)."""
    return ring.index_select(0, row0).squeeze(0).index_select(0, slots)


class PreparedAttention:
    """CUDA-graph-safe Hy4 attention (30 sliding-ring MLA + 12 paged indexed DSA-MLA)."""

    def __init__(
        self,
        layer: dict,
        config: ModelConfig,
        tokens: int,
        pool,
        *,
        mode: str,
        runtime=None,
        coordinator=None,
        session=None,
        name: str,
    ):
        self.layer_idx = layer["index"]
        self.is_indexed = layer["is_indexed"]
        self.config = config
        self.mode = mode
        self.tokens = tokens
        self.pool = pool
        self.eps = config.rms_norm_eps
        self.nope = config.qk_nope_head_dim
        self.rope = config.qk_rope_head_dim
        self.vd = config.v_head_dim
        self.kv_rank = config.kv_lora_rank
        self.qk_dim = self.nope + self.rope
        self.sm_scale = 1.0 / math.sqrt(self.qk_dim)
        self.window = config.sliding_window
        self.index_ratio = config.index_ratio
        self.index_n_heads = config.index_n_heads
        self.index_head_dim = config.index_head_dim
        self.index_group_topk = config.index_group_topk
        self.index_scale = (self.index_head_dim ** -0.5) * (self.index_n_heads ** -0.5)

        self.q_a_proj = layer["q_a_proj"]
        self.q_a_norm = layer["q_a_layernorm"]
        self.q_b_proj = layer["q_b_proj"]
        self.kv_a_proj = layer["kv_a_proj"]
        self.kv_a_norm = layer["kv_a_layernorm"]
        self.w_uk = layer["w_uk"]
        self.w_uv = layer["w_uv"]
        self.linear_gate = layer["linear_gate"]
        self.o_proj = layer["o_proj"]
        self.post_proj_norm = layer["post_proj_norm"]
        self.sinks = layer["sinks"]
        self.local_heads = self.sinks.shape[0]

        device = self.q_a_proj.device
        theta = config.rope_theta_indexed if self.is_indexed else config.rope_theta_sliding
        self.inv_freq = persistent_copy(_rope_inv_freq(theta, self.rope, device))

        if self.is_indexed:
            self.ix_q = layer["ix_q"]
            self.ix_hw = layer["ix_hw"]
            self.ix_tk = layer["ix_tk"]
            self.ix_tk_norm = layer["ix_tk_norm"]
            self.ix_kv = layer["ix_kv"]
            self.ix_kg = layer["ix_kg"]
            self.ix_ape = layer["ix_ape"]
            self.ix_k_norm = layer["ix_k_norm"]

        self.sharded = runtime is not None and runtime.world_size > 1
        if self.sharded:
            src = torch.zeros((tokens, config.hidden), dtype=torch.bfloat16, device=device)
            dst = torch.zeros((tokens, config.hidden), dtype=torch.bfloat16, device=device)
            self.reduce = PreparedAllReduce(
                src, dst, runtime=runtime, coordinator=coordinator, session=session, name=f"{name}.reduce"
            )
            self.reduce.functional(session=session)
        else:
            self.reduce = None

    def _project_qkv(self, x: torch.Tensor, pos: torch.Tensor):
        t_len = x.shape[0]
        q_resid = rms_norm_fp16_out(F.linear(x, self.q_a_proj), self.q_a_norm, self.eps)
        q = F.linear(q_resid, self.q_b_proj).view(t_len, self.local_heads, self.qk_dim)
        q_nope = q[:, :, : self.nope]
        q_pe = _rope_interleaved(q[:, :, self.nope :], pos, self.inv_freq)
        q_lat = torch.bmm(q_nope.transpose(0, 1), self.w_uk).transpose(0, 1).contiguous()

        kv_a = F.linear(x, self.kv_a_proj)
        ckv = rms_norm_fp16_out(kv_a[:, : self.kv_rank], self.kv_a_norm, self.eps)
        k_pe = _rope_interleaved(kv_a[:, self.kv_rank :], pos, self.inv_freq)
        return q_lat, q_pe, q_resid, ckv, k_pe

    def _group_keys(self, members: torch.Tensor, start_pos: torch.Tensor) -> torch.Tensor:
        grouped = members.float()
        values = F.linear(grouped, self.ix_kv)
        gates = F.linear(grouped, self.ix_kg) + self.ix_ape.unsqueeze(0)
        pooled = (values * torch.softmax(gates, dim=1)).sum(dim=1)
        pooled = pooled * torch.rsqrt(pooled.square().mean(dim=-1, keepdim=True) + self.eps)
        pooled = (pooled * self.ix_k_norm).to(torch.float16)
        return _rope_tail(pooled, start_pos, self.inv_freq, self.rope)

    def _attend_sliding(self, q_lat, q_pe, ckv, k_pe, metadata) -> torch.Tensor:
        win_ckv, win_kpe = self.pool.sliding_ring(self.layer_idx)
        w = self.window
        t_len = q_lat.shape[0]
        pos = metadata.positions.to(torch.int64)
        live = pos >= 0
        req_state = metadata.state_rows.to(torch.int64).index_select(0, metadata.requests.to(torch.int64))
        safe_row = torch.where(live, req_state, 0)
        safe_pos = torch.where(live, pos, 0)

        if self.mode == "decode":
            slot = safe_pos % w
            _ring_write_rows(win_ckv, safe_row, slot, ckv)
            _ring_write_rows(win_kpe, safe_row, slot, k_pe)
            k_c = win_ckv.index_select(0, safe_row)
            k_r = win_kpe.index_select(0, safe_row)
            slots = torch.arange(w, device=pos.device, dtype=torch.int64).view(1, w)
            age = torch.remainder(safe_pos.view(t_len, 1) - slots, w)
            slot_pos = safe_pos.view(t_len, 1) - age
            valid = live.view(t_len, 1) & (slot_pos >= 0)
            return _mla_with_sinks(q_lat, q_pe, k_c, k_r, valid, self.sinks, self.sm_scale)

        r0 = metadata.state_rows[0:1].to(torch.int64)
        p0 = metadata.starts[0:1].to(torch.int64)
        pre_pos = p0 - w + torch.arange(w, device=pos.device, dtype=torch.int64)
        pre_slot = torch.remainder(pre_pos.clamp(min=0), w)
        pre_ckv = _ring_read_single_row(win_ckv, r0, pre_slot)
        pre_kpe = _ring_read_single_row(win_kpe, r0, pre_slot)

        all_ckv = torch.cat((pre_ckv, ckv), dim=0)
        all_kpe = torch.cat((pre_kpe, k_pe), dim=0)
        all_pos = torch.cat((pre_pos, pos), dim=0)
        all_valid_key = torch.cat((pre_pos >= 0, live), dim=0)

        outs = []
        for s0 in range(0, t_len, 32):
            s1 = min(t_len, s0 + 32)
            n = s1 - s0
            ql = q_lat[s0:s1]
            qp = q_pe[s0:s1]
            pq = pos[s0:s1].view(n, 1)
            lq = live[s0:s1].view(n, 1)
            sc = (
                torch.einsum("nhd,sd->nhs", ql, all_ckv).float()
                + torch.einsum("nhr,sr->nhs", qp, all_kpe).float()
            ) * self.sm_scale
            causal = (
                lq
                & all_valid_key.view(1, -1)
                & (all_pos.view(1, -1) <= pq)
                & (all_pos.view(1, -1) >= pq - (w - 1))
            )
            sc = sc.masked_fill(~causal.unsqueeze(1), float("-inf"))
            sink_col = self.sinks.view(1, -1, 1).expand(n, -1, 1)
            pr = torch.softmax(torch.cat((sc, sink_col), dim=-1), dim=-1)[..., :-1].to(torch.float16)
            outs.append(torch.einsum("nhs,sd->nhd", pr, all_ckv))
        o_lat = torch.cat(outs, dim=0)

        if t_len <= w:
            slot = safe_pos % w
            _ring_write_rows(win_ckv, safe_row, slot, ckv)
            _ring_write_rows(win_kpe, safe_row, slot, k_pe)
        else:
            length = metadata.lengths[0:1].to(torch.int64)
            tail_raw = length - w + torch.arange(w, device=pos.device, dtype=torch.int64)
            tail_idx = tail_raw.clamp(0, t_len - 1)
            tail_pos = pos.index_select(0, tail_idx)
            tail_live = (tail_raw >= 0) & (tail_pos >= 0)
            tail_row = torch.where(tail_live, r0.expand(w), 0)
            tail_slot = torch.where(tail_live, tail_pos % w, 0)
            _ring_write_rows(win_ckv, tail_row, tail_slot, ckv.index_select(0, tail_idx))
            _ring_write_rows(win_kpe, tail_row, tail_slot, k_pe.index_select(0, tail_idx))
        return o_lat

    def _attend_indexed(self, x, q_lat, q_pe, q_resid, ckv, k_pe, metadata) -> torch.Tensor:
        ext = _ext()
        ckv_pages, kpe_pages, kidx_pages, kpool_pages = self.pool.indexed_planes(self.layer_idx)
        r = self.index_ratio
        gpp = PAGE_TOKENS // r
        t_len = q_lat.shape[0]
        pos = metadata.positions.to(torch.int64)
        live = pos >= 0
        safe_pos = torch.where(live, pos, 0)
        tok_bt = metadata.token_page_table
        max_pages = tok_bt.shape[1]
        p_idx = (safe_pos // PAGE_TOKENS).clamp(0, max_pages - 1)
        phys_page = tok_bt.gather(1, p_idx.view(-1, 1)).squeeze(1).to(torch.int64)
        valid_page = live & (phys_page >= 0)
        safe_page = torch.where(valid_page, phys_page, 0)
        off_in_page = torch.where(valid_page, safe_pos % PAGE_TOKENS, 0)
        flat_tok = safe_page * PAGE_TOKENS + off_in_page

        tk = rms_norm_fp16_out(F.linear(x, self.ix_tk), self.ix_tk_norm, self.eps)
        ckv_pages.view(-1, self.kv_rank).index_copy_(0, flat_tok, ckv)
        kpe_pages.view(-1, self.rope).index_copy_(0, flat_tok, k_pe)
        kidx_pages.view(-1, self.index_head_dim).index_copy_(0, flat_tok, tk)

        g_in_page = off_in_page // r
        base_off = g_in_page * r
        ar4 = torch.arange(r, device=pos.device, dtype=torch.int64).view(1, r)
        member_flat = (safe_page.view(-1, 1) * PAGE_TOKENS + base_off.view(-1, 1) + ar4).reshape(-1)
        members = kidx_pages.view(-1, self.index_head_dim).index_select(0, member_flat).view(t_len, r, self.index_head_dim)
        g_start_pos = (safe_pos // r) * r
        pooled = self._group_keys(members, g_start_pos)
        kpool_pages.view(-1, self.index_head_dim).index_copy_(0, safe_page * gpp + g_in_page, pooled)

        qi = F.linear(q_resid, self.ix_q).view(t_len, self.index_n_heads, self.index_head_dim)
        qi = _rope_tail(qi, safe_pos, self.inv_freq, self.rope)
        hw = F.linear(x, self.ix_hw).float()

        g_total = max_pages * gpp
        k_sel = min(self.index_group_topk - 1, g_total)
        k_sel_pad = ((k_sel + 31) // 32) * 32
        own_g = safe_pos // r
        g_ids = torch.arange(g_total, device=pos.device, dtype=torch.int64)
        ar_r = torch.arange(r, device=pos.device, dtype=torch.int64)
        ckv_flat = ckv_pages.view(-1, self.kv_rank)
        kpe_flat = kpe_pages.view(-1, self.rope)

        if self.mode == "decode":
            bt_safe = metadata.page_table.to(torch.int64).clamp(min=0)
            kp_all = kpool_pages.index_select(0, bt_safe.reshape(-1)).view(t_len, g_total, self.index_head_dim)
            dots = torch.einsum("bhd,bgd->bhg", qi, kp_all).float() * self.index_scale
            sc = (torch.relu(dots) * hw.unsqueeze(-1)).sum(dim=1)
            sc = sc.masked_fill(~(live.view(t_len, 1) & (g_ids.view(1, g_total) < own_g.view(t_len, 1))), float("-inf"))
            gi = torch.empty((t_len, k_sel_pad), dtype=torch.int32, device=pos.device)
            ext.dsa_topk(sc.contiguous(), gi, k_sel, None, 0)
            top_g = gi[:, :k_sel].to(torch.int64)
            rec_pos = torch.where(
                top_g.unsqueeze(-1) >= 0,
                top_g.unsqueeze(-1) * r + ar_r.view(1, 1, r),
                -1,
            ).reshape(t_len, k_sel * r)
            own_pos = own_g.view(t_len, 1) * r + ar_r.view(1, r)
            own_pos = torch.where(live.view(t_len, 1) & (own_pos <= safe_pos.view(t_len, 1)), own_pos, -1)
            cand_pos = torch.cat((rec_pos, own_pos), dim=1)
            cand_valid = live.view(t_len, 1) & (cand_pos >= 0)
            c_safe = torch.where(cand_valid, cand_pos, 0)
            c_pidx = (c_safe // PAGE_TOKENS).clamp(0, max_pages - 1)
            c_page = bt_safe.gather(1, c_pidx)
            c_flat = (c_page * PAGE_TOKENS + (c_safe % PAGE_TOKENS)).reshape(-1)
            n_cand = cand_pos.shape[1]
            k_c = ckv_flat.index_select(0, c_flat).view(t_len, n_cand, self.kv_rank)
            k_r = kpe_flat.index_select(0, c_flat).view(t_len, n_cand, self.rope)
            return _mla_with_sinks(q_lat, q_pe, k_c, k_r, cand_valid, self.sinks, self.sm_scale)

        bt0 = metadata.page_table[0].to(torch.int64).clamp(min=0)
        kp_seq = kpool_pages.index_select(0, bt0).view(g_total, self.index_head_dim)
        outs = []
        for s0 in range(0, t_len, 32):
            s1 = min(t_len, s0 + 32)
            n = s1 - s0
            qi_s = qi[s0:s1]
            hw_s = hw[s0:s1]
            og_s = own_g[s0:s1]
            sp_s = safe_pos[s0:s1]
            lv_s = live[s0:s1]
            dots = torch.einsum("nhd,gd->nhg", qi_s, kp_seq).float() * self.index_scale
            sc = (torch.relu(dots) * hw_s.unsqueeze(-1)).sum(dim=1)
            sc = sc.masked_fill(~(lv_s.view(n, 1) & (g_ids.view(1, g_total) < og_s.view(n, 1))), float("-inf"))
            gi = torch.empty((n, k_sel_pad), dtype=torch.int32, device=pos.device)
            ext.dsa_topk(sc.contiguous(), gi, k_sel, None, 0)
            top_g = gi[:, :k_sel].to(torch.int64)
            rec_pos = torch.where(
                top_g.unsqueeze(-1) >= 0,
                top_g.unsqueeze(-1) * r + ar_r.view(1, 1, r),
                -1,
            ).reshape(n, k_sel * r)
            own_pos = og_s.view(n, 1) * r + ar_r.view(1, r)
            own_pos = torch.where(lv_s.view(n, 1) & (own_pos <= sp_s.view(n, 1)), own_pos, -1)
            cand_pos = torch.cat((rec_pos, own_pos), dim=1)
            cand_valid = lv_s.view(n, 1) & (cand_pos >= 0)
            c_safe = torch.where(cand_valid, cand_pos, 0)
            c_pidx = (c_safe // PAGE_TOKENS).clamp(0, max_pages - 1)
            c_page = bt0.index_select(0, c_pidx.reshape(-1)).view_as(c_pidx)
            c_flat = (c_page * PAGE_TOKENS + (c_safe % PAGE_TOKENS)).reshape(-1)
            n_cand = cand_pos.shape[1]
            k_c = ckv_flat.index_select(0, c_flat).view(n, n_cand, self.kv_rank)
            k_r = kpe_flat.index_select(0, c_flat).view(n, n_cand, self.rope)
            outs.append(_mla_with_sinks(q_lat[s0:s1], q_pe[s0:s1], k_c, k_r, cand_valid, self.sinks, self.sm_scale))
        return torch.cat(outs, dim=0)

    def __call__(self, x: torch.Tensor, metadata) -> torch.Tensor:
        t_len = x.shape[0]
        safe_pos = metadata.positions.clamp(min=0)
        q_lat, q_pe, q_resid, ckv, k_pe = self._project_qkv(x, safe_pos)
        if self.is_indexed:
            o_lat = self._attend_indexed(x, q_lat, q_pe, q_resid, ckv, k_pe, metadata)
        else:
            o_lat = self._attend_sliding(q_lat, q_pe, ckv, k_pe, metadata)

        o_unfolded = torch.bmm(o_lat.transpose(0, 1), self.w_uv).transpose(0, 1).reshape(t_len, self.local_heads * self.vd)
        gate = F.linear(x, self.linear_gate)
        o_gated = o_unfolded * torch.sigmoid(gate.float()).to(torch.float16)
        partial = F.linear(o_gated, self.o_proj)
        if self.sharded:
            reduced = self.reduce(partial.to(torch.bfloat16))
        else:
            reduced = partial
        return rms_norm_fp32_out(reduced, self.post_proj_norm, self.eps)
