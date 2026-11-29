# SPDX-License-Identifier: Apache-2.0
"""GPU-resident Hy4-flash Engram layer (VRAM for L1/11/21, UVA host RAM for L31)."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from ignition.components.collectives import PreparedAllGather
from ignition.preparation.persistent import persistent_copy

from .config import ENGRAM_MASKED_IDS, ModelConfig
from .weights import EngramLayerWeight


def _rms_norm_bf16(x: torch.Tensor, weight: torch.Tensor | None) -> torch.Tensor:
    """Exact torch.nn.RMSNorm default behavior matching transformers Hy4."""
    return F.rms_norm(x, (x.shape[-1],), weight, None)


def build_ngram_windows(
    token_ids: torch.Tensor,
    metadata,
    engram_history: torch.Tensor,
    *,
    mode: str,
    pad_id: int,
    verify_width: int = 1,
) -> torch.Tensor:
    """Return (T, 3) int64 [tok[t], tok[t-1], tok[t-2]] on GPU without host sync."""
    device = token_ids.device
    t_len = token_ids.shape[0]
    ids = token_ids.to(torch.int64)
    prev = engram_history.index_select(0, metadata.state_rows.to(torch.int64))  # (rows, 2): [prev_2, prev_1]

    if mode == "decode":
        pos = metadata.positions
        p1 = torch.where(pos >= 1, prev[:, 1], pad_id)
        p2 = torch.where(pos >= 2, prev[:, 0], pad_id)
        return torch.stack((ids, p1, p2), dim=1)

    if mode == "verify":
        # Packed variable-length verification batch using metadata.query_start_loc
        t_idx = torch.arange(t_len, device=device, dtype=torch.int64)
        req = metadata.requests.to(torch.int64)
        beg = metadata.query_start_loc.to(torch.int64).index_select(0, req)
        col = t_idx - beg
        p_req = prev.index_select(0, req)  # (T, 2): [prev_2, prev_1]
        t0 = ids
        t1_chunk = ids.index_select(0, (t_idx - 1).clamp_min(0))
        t2_chunk = ids.index_select(0, (t_idx - 2).clamp_min(0))
        t1 = torch.where(col >= 1, t1_chunk, p_req[:, 1])
        t2 = torch.where(col >= 2, t2_chunk, torch.where(col == 1, p_req[:, 1], p_req[:, 0]))
        pos = metadata.positions
        t1 = torch.where(pos >= 1, t1, pad_id)
        t2 = torch.where(pos >= 2, t2, pad_id)
        return torch.stack((t0, t1, t2), dim=1)

    # Prefill (rows == 1, packed chunk of length T starting at starts[0])
    # prev[0] holds [tok[p0-2], tok[p0-1]] from prior chunks (or pad_id before doc start)
    p0 = metadata.starts[0]
    h_m1 = torch.where(p0 >= 1, prev[0, 1], pad_id)
    h_m2 = torch.where(p0 >= 2, prev[0, 0], pad_id)
    padded = torch.cat((h_m2.view(1), h_m1.view(1), ids), dim=0)  # (T + 2,)
    t0 = padded[2 : t_len + 2]
    t1 = padded[1 : t_len + 1]
    t2 = padded[0 : t_len]
    pos = metadata.positions
    t1 = torch.where(pos >= 1, t1, pad_id)
    t2 = torch.where(pos >= 2, t2, pad_id)
    return torch.stack((t0, t1, t2), dim=1)


def commit_engram_history(
    token_ids: torch.Tensor,
    metadata,
    engram_history: torch.Tensor,
    *,
    mode: str,
    pad_id: int,
) -> None:
    """Persist the last 2 live token IDs per request into pool.engram_history."""
    ids = token_ids.to(torch.int64)
    prev = engram_history.index_select(0, metadata.state_rows.to(torch.int64))  # (rows, 2)
    live_req = metadata.lengths > 0

    if mode == "decode":
        new_prev = torch.stack((prev[:, 1], ids), dim=1)
        safe_r = torch.where(live_req, metadata.state_rows.to(torch.int64), 0); engram_history.index_copy_(0, safe_r, new_prev)
        return

    # Prefill (rows == 1): new [prev_2, prev_1] are last two tokens of [prev[0,1], ids[:L]]
    length = metadata.lengths[0].to(torch.int64)  # 0..T
    t_len = ids.shape[0]
    p0 = metadata.starts[0]
    h_m1 = torch.where(p0 >= 1, prev[0, 1], pad_id)
    h_m2 = torch.where(p0 >= 2, prev[0, 0], pad_id)
    padded = torch.cat((h_m2.view(1), h_m1.view(1), ids), dim=0)  # (T + 2,)
    idx_last = (length + 1).clamp(1, t_len + 1)
    idx_prev = (length).clamp(0, t_len)
    new_pair = padded.index_select(0, torch.stack((idx_prev, idx_last), dim=0)).view(1, 2)
    safe_r = torch.where(live_req, metadata.state_rows.to(torch.int64), 0); engram_history.index_copy_(0, safe_r, new_pair)


class PreparedEngram:
    """CUDA-graph-safe Hy4 Engram layer with 8/8 head sharding across TP2."""

    def __init__(
        self,
        weight: EngramLayerWeight,
        config: ModelConfig,
        tokens: int,
        *,
        gather_runtime=None,
        coordinator=None,
        session=None,
        name: str,
    ):
        self.w = weight
        self.config = config
        self.tokens = tokens
        self.head_dim = config.engram_head_dim
        self.num_heads = config.engram_num_heads
        self.heads_per_ngram = config.engram_heads_per_ngram
        self.local_heads = weight.local_head_count
        self.local_start = weight.local_head_start
        self.hc_mult = config.hc_mult
        self.hidden = config.hidden
        self.pad_id = config.engram_pad_id
        self.sharded = gather_runtime is not None and gather_runtime.world_size > 1
        device = weight.lookup_table.device
        self.masked_ids = persistent_copy(torch.tensor(ENGRAM_MASKED_IDS, dtype=torch.int64, device=device))

        if self.sharded:
            local_cols = self.local_heads * self.head_dim
            full_cols = self.num_heads * self.head_dim
            self._local_buf = torch.zeros((tokens, local_cols), dtype=torch.bfloat16, device=device)
            self._full_buf = torch.zeros((tokens, full_cols), dtype=torch.bfloat16, device=device)
            self.gather = PreparedAllGather(
                self._local_buf,
                self._full_buf,
                runtime=gather_runtime,
                coordinator=coordinator,
                session=session,
                name=f"{name}.gather",
            )
            self.gather.functional(session=session)
            self._local_buf = None
            self._full_buf = None
        else:
            self.gather = None

    def _hash_local_rows(self, ngram_ids: torch.Tensor) -> torch.Tensor:
        """ngram_ids: (T, 3) int64 -> (T, local_heads) int64 flat local row indices."""
        lt = self.w.lookup_table
        vlen = lt.shape[0]
        safe = torch.where((ngram_ids >= 0) & (ngram_ids < vlen), ngram_ids, self.pad_id)
        comp = lt.index_select(0, safe.reshape(-1)).view_as(safe)
        mixed = comp * self.w.multipliers.view(1, 3)
        h2 = torch.bitwise_xor(mixed[:, 0], mixed[:, 1])  # (T,) int64
        h3 = torch.bitwise_xor(h2, mixed[:, 2])           # (T,) int64

        # Heads 0..7 use 2-gram hash h2; heads 8..15 use 3-gram hash h3
        h_ids = torch.arange(
            self.local_start,
            self.local_start + self.local_heads,
            device=ngram_ids.device,
        )
        # Select h2 vs h3 per local head without Python branching
        use_h3 = (h_ids >= self.heads_per_ngram).view(1, -1)  # (1, local_heads)
        hashes = torch.where(use_h3, h3.view(-1, 1), h2.view(-1, 1))
        # Exact Python/NumPy modulo (non-negative in [0, prime))
        rem = torch.remainder(hashes, self.w.local_primes.view(1, -1))
        return rem + self.w.local_offsets.view(1, -1)

    def __call__(self, streams: torch.Tensor, ngram_ids: torch.Tensor) -> torch.Tensor:
        """streams: (T, 4, 3072) FP32, ngram_ids: (T, 3) int64 -> streams + delta (FP32)."""
        t_len = streams.shape[0]
        rows = self._hash_local_rows(ngram_ids)  # (T, local_heads)
        flat = rows.reshape(-1)
        # Gather packed FP8 E4M3 + BF16 scale (98 bytes/row) from VRAM or UVA pinned host RAM
        packed = self.w.table_mem.index_select(0, flat)  # (T * local_heads, 98) uint8
        d = self.head_dim
        codes = packed[:, :d].contiguous().view(torch.float8_e4m3fn).to(torch.bfloat16)
        scales = packed[:, d:].contiguous().view(torch.bfloat16)
        e_local = (codes * scales).view(t_len, self.local_heads, d)

        # Per-head RMSNorm independently per head BEFORE TP2 all-gather!
        e_norm = torch.stack(
            [F.rms_norm(e_local[:, h, :], (d,), self.w.head_norm[h], None) for h in range(self.local_heads)],
            dim=1,
        ).reshape(t_len, self.local_heads * d)

        if self.sharded:
            e = self.gather(e_norm)  # (T, 1536) BF16
        else:
            e = e_norm  # (T, 1536) BF16

        # Exact Hy4 Engram delta (BF16 math matching hy_v4_engram.py)
        val = F.linear(e, self.w.value_w, self.w.value_b)
        main = self.w.pre_gamma * _rms_norm_bf16(val, None)  # (T, 3072) BF16
        hs = streams.to(torch.bfloat16)  # (T, 4, 3072)
        inv_sqrt_d = self.hidden ** -0.5

        outs = []
        for h in range(self.hc_mult):
            key = _rms_norm_bf16(F.linear(e, self.w.key_w[h], self.w.key_b[h]), self.w.norm_key[h])
            q = _rms_norm_bf16(hs[:, h, :], self.w.norm_query[h])
            g = (key * q).sum(dim=-1) * inv_sqrt_d
            g = torch.sigmoid(g.abs().clamp_min(1e-6).sqrt() * g.sign())
            outs.append(g.unsqueeze(-1) * main + self.w.hc_scale[h] * main)
        delta = torch.stack(outs, dim=1)  # (T, 4, 3072) BF16

        own = ~(ngram_ids[:, 0:1] == self.masked_ids.view(1, -1)).any(dim=1)  # (T,) bool
        delta = delta.masked_fill(~own.view(t_len, 1, 1), 0.0)
        return streams + delta.to(streams.dtype)


def commit_engram_history_speculative(
    candidates: torch.Tensor,
    emitted_count: torch.Tensor,
    state_rows: torch.Tensor,
    starts: torch.Tensor,
    engram_history: torch.Tensor,
    *,
    pad_id: int,
) -> None:
    """Commit last 2 accepted tokens per request after speculative verification."""
    B, W = candidates.shape
    dev = candidates.device
    sr = state_rows.to(torch.int64)
    prev = engram_history.index_select(0, sr)  # (B, 2)
    h_m1 = torch.where(starts >= 1, prev[:, 1], pad_id).view(B, 1)
    h_m2 = torch.where(starts >= 2, prev[:, 0], pad_id).view(B, 1)
    padded = torch.cat((h_m2, h_m1, candidates.to(torch.int64)), dim=1)  # (B, W + 2)
    cnt = emitted_count.to(torch.int64).clamp(0, W)
    idx0 = cnt.view(B, 1)
    idx1 = (cnt + 1).view(B, 1)
    new_pair = torch.cat((padded.gather(1, idx0), padded.gather(1, idx1)), dim=1)
    live = emitted_count > 0
    safe_r = torch.where(live, sr, 0)
    cur = engram_history.index_select(0, safe_r)
    engram_history.index_copy_(0, safe_r, torch.where(live.view(B, 1), new_pair, cur))
