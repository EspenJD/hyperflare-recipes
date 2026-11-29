# SPDX-License-Identifier: Apache-2.0
"""Fused SM120 Triton kernels for Hy4-flash (iHC, RMSNorm, RoPE, Sliding/DSA FlashMLA)."""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice

_MATH = dict(enable_fp_fusion=False)


# ---------------------------------------------------------------------------
# 1. RMSNorm (FP32 variance, BF16/FP32 weight -> FP16 or FP32 output)
# ---------------------------------------------------------------------------

@triton.jit
def _rms_norm_kernel(
    x_ptr, w_ptr, out_ptr,
    sx, sw, so,
    D: tl.constexpr, BLOCK: tl.constexpr, eps,
    OUT_FP16: tl.constexpr,
):
    r = tl.program_id(0).to(tl.int64)
    offs = tl.arange(0, BLOCK)
    m = offs < D
    x = tl.load(x_ptr + r * sx + offs, mask=m, other=0.0).to(tl.float32)
    ms = tl.sum(x * x, axis=0) / D
    inv = libdevice.rsqrt(ms + eps)
    w = tl.load(w_ptr + offs * sw, mask=m, other=0.0).to(tl.float32)
    y = x * inv * w
    if OUT_FP16:
        tl.store(out_ptr + r * so + offs, y.to(tl.float16), mask=m)
    else:
        tl.store(out_ptr + r * so + offs, y, mask=m)


def rms_norm_fp16(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    orig_shape = x.shape
    x2 = x.reshape(-1, orig_shape[-1]).contiguous()
    R, D = x2.shape
    out = torch.empty((R, D), dtype=torch.float16, device=x.device)
    BLOCK = triton.next_power_of_2(D)
    nw = 8 if BLOCK >= 2048 else 4
    with torch.cuda.device(x.device):
        _rms_norm_kernel[(R,)](
            x2, weight, out, x2.stride(0), weight.stride(0), out.stride(0),
            D=D, BLOCK=BLOCK, eps=eps, OUT_FP16=True, num_warps=nw, **_MATH,
        )
    return out.view(*orig_shape)


def rms_norm_fp32(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    orig_shape = x.shape
    x2 = x.reshape(-1, orig_shape[-1]).contiguous()
    R, D = x2.shape
    out = torch.empty((R, D), dtype=torch.float32, device=x.device)
    BLOCK = triton.next_power_of_2(D)
    nw = 8 if BLOCK >= 2048 else 4
    with torch.cuda.device(x.device):
        _rms_norm_kernel[(R,)](
            x2, weight, out, x2.stride(0), weight.stride(0), out.stride(0),
            D=D, BLOCK=BLOCK, eps=eps, OUT_FP16=False, num_warps=nw, **_MATH,
        )
    return out.view(*orig_shape)


# ---------------------------------------------------------------------------
# 2. Fused 4-stream iHC pre-mix + RMSNorm, iHC post-apply, and HyperHead
# ---------------------------------------------------------------------------

@triton.jit
def _sigmoid(x):
    return libdevice.div_rn(1.0, 1.0 + libdevice.exp(-x))


@triton.jit
def _ihc_ms_linear_kernel(x_ptr, fn_ptr, ms_ptr, raw_ptr, L: tl.constexpr, SL: tl.constexpr, NO: tl.constexpr):
    r = tl.program_id(0).to(tl.int64)
    j = tl.arange(0, NO)
    ss = 0.0
    dots = tl.zeros((NO,), tl.float32)
    for k in range(0, L, SL):
        offs = k + tl.arange(0, SL)
        x = tl.load(x_ptr + r * L + offs)
        w = tl.load(fn_ptr + j[:, None] * L + offs[None, :])
        ss += tl.sum(x * x, axis=0)
        dots += tl.sum(w * x[None, :], axis=1)
    tl.store(ms_ptr + r, ss / L)
    tl.store(raw_ptr + r * NO + j, dots)


@triton.jit
def _ihc_mix_norm_kernel(
    ms_ptr, raw_ptr, s_ptr, scale_ptr, base_ptr, ln_w_ptr, post_ptr, out_ptr,
    rms_eps, hc_eps, mag,
    D: tl.constexpr, H: tl.constexpr, BLOCK: tl.constexpr,
):
    r = tl.program_id(0).to(tl.int64)
    inv = libdevice.rsqrt(tl.load(ms_ptr + r) + rms_eps)
    s0 = tl.load(scale_ptr)
    s1 = tl.load(scale_ptr + 1)
    hh = tl.arange(0, H)
    t_post = tl.load(raw_ptr + r * (2 * H) + H + hh) * inv * s1 + tl.load(base_ptr + H + hh)
    tl.store(post_ptr + r * H + hh, mag * _sigmoid(t_post) + hc_eps)

    offs = tl.arange(0, BLOCK)
    m = offs < D
    acc = tl.zeros((BLOCK,), tl.float32)
    for h in tl.static_range(H):
        t_pre = tl.load(raw_ptr + r * (2 * H) + h) * inv * s0 + tl.load(base_ptr + h)
        pre = _sigmoid(t_pre) + hc_eps
        v = pre * tl.load(s_ptr + (r * H + h) * D + offs, mask=m, other=0.0)
        acc = v if h == 0 else acc + v

    # Fused RMSNorm(acc, ln_w, rms_eps) -> FP16
    ms_y = tl.sum(acc * acc, axis=0) / D
    inv_y = libdevice.rsqrt(ms_y + rms_eps)
    w = tl.load(ln_w_ptr + offs, mask=m, other=0.0).to(tl.float32)
    tl.store(out_ptr + r * D + offs, (acc * inv_y * w).to(tl.float16), mask=m)


def ihc_pre_norm(
    streams: torch.Tensor,
    fn: torch.Tensor,
    base: torch.Tensor,
    scale: torch.Tensor,
    ln_weight: torch.Tensor,
    rms_eps: float,
    hc_eps: float,
    magnitude: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused 4-stream FP32 iHC mix + RMSNorm -> (post (R, 4) FP32, x_norm (R, D) FP16)."""
    R, H, D = streams.shape
    L = H * D
    NO = 2 * H
    flat = streams.contiguous().view(R, L)
    ms = torch.empty((R,), dtype=torch.float32, device=streams.device)
    raw = torch.empty((R, NO), dtype=torch.float32, device=streams.device)
    post = torch.empty((R, H), dtype=torch.float32, device=streams.device)
    out = torch.empty((R, D), dtype=torch.float16, device=streams.device)
    BLOCK = triton.next_power_of_2(D)
    with torch.cuda.device(streams.device):
        _ihc_ms_linear_kernel[(R,)](flat, fn, ms, raw, L=L, SL=256, NO=NO, num_warps=4, **_MATH)
        _ihc_mix_norm_kernel[(R,)](
            ms, raw, flat, scale, base, ln_weight, post, out,
            rms_eps, hc_eps, magnitude,
            D=D, H=H, BLOCK=BLOCK, num_warps=8, **_MATH,
        )
    return post, out


@triton.jit
def _ihc_apply_kernel(
    s_ptr, y_ptr, post_ptr, out_ptr,
    D: tl.constexpr, H: tl.constexpr, BD: tl.constexpr,
):
    r = tl.program_id(0).to(tl.int64)
    db = tl.program_id(1)
    d = db * BD + tl.arange(0, BD)
    m = d < D
    yv = tl.load(y_ptr + r * D + d, mask=m, other=0.0).to(tl.float32)
    for h in tl.static_range(H):
        p = tl.load(post_ptr + r * H + h)
        sv = tl.load(s_ptr + (r * H + h) * D + d, mask=m, other=0.0)
        tl.store(out_ptr + (r * H + h) * D + d, sv + p * yv, mask=m)


def ihc_apply_add(streams: torch.Tensor, y: torch.Tensor, post: torch.Tensor) -> torch.Tensor:
    R, H, D = streams.shape
    out = torch.empty_like(streams)
    BD = 1024
    with torch.cuda.device(streams.device):
        _ihc_apply_kernel[(R, triton.cdiv(D, BD))](
            streams, y, post, out, D=D, H=H, BD=BD, num_warps=4, **_MATH,
        )
    return out


@triton.jit
def _hyper_head_norm_kernel(
    ms_ptr, raw_ptr, s_ptr, scale_ptr, base_ptr, norm_w_ptr, out_ptr,
    rms_eps, hc_eps,
    D: tl.constexpr, H: tl.constexpr, BLOCK: tl.constexpr,
):
    r = tl.program_id(0).to(tl.int64)
    inv = libdevice.rsqrt(tl.load(ms_ptr + r) + rms_eps)
    sc = tl.load(scale_ptr)
    offs = tl.arange(0, BLOCK)
    m = offs < D
    acc = tl.zeros((BLOCK,), tl.float32)
    for h in tl.static_range(H):
        t = tl.load(raw_ptr + r * H + h) * inv * sc + tl.load(base_ptr + h)
        pre = _sigmoid(t) + hc_eps
        v = pre * tl.load(s_ptr + (r * H + h) * D + offs, mask=m, other=0.0)
        acc = v if h == 0 else acc + v
    ms_y = tl.sum(acc * acc, axis=0) / D
    inv_y = libdevice.rsqrt(ms_y + rms_eps)
    w = tl.load(norm_w_ptr + offs, mask=m, other=0.0).to(tl.float32)
    tl.store(out_ptr + r * D + offs, (acc * inv_y * w).to(tl.bfloat16), mask=m)


def hyper_head_collapse_norm(
    streams: torch.Tensor,
    fn: torch.Tensor,
    base: torch.Tensor,
    scale: torch.Tensor,
    norm_weight: torch.Tensor,
    rms_eps: float,
    hc_eps: float,
) -> torch.Tensor:
    """Fused 4-stream HyperHead collapse + model.norm -> (R, D) BF16."""
    R, H, D = streams.shape
    L = H * D
    flat = streams.contiguous().view(R, L)
    ms = torch.empty((R,), dtype=torch.float32, device=streams.device)
    raw = torch.empty((R, H), dtype=torch.float32, device=streams.device)
    out = torch.empty((R, D), dtype=torch.bfloat16, device=streams.device)
    BLOCK = triton.next_power_of_2(D)
    with torch.cuda.device(streams.device):
        _ihc_ms_linear_kernel[(R,)](flat, fn, ms, raw, L=L, SL=256, NO=H, num_warps=4, **_MATH)
        _hyper_head_norm_kernel[(R,)](
            ms, raw, flat, scale, base, norm_weight, out,
            rms_eps, hc_eps, D=D, H=H, BLOCK=BLOCK, num_warps=8, **_MATH,
        )
    return out


# ---------------------------------------------------------------------------
# 3. RoPE (interleaved, BF16-rounded cos/sin) and GateMul
# ---------------------------------------------------------------------------

@triton.jit
def _rope_kernel(
    x_ptr, out_ptr, pos_ptr, inv_ptr,
    sxn, sxh, H,
    PASS: tl.constexpr, PB: tl.constexpr, HALF: tl.constexpr, BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    n = pid // H
    h = pid % H
    base = x_ptr + n * sxn + h * sxh
    ob = out_ptr + (n * H + h) * (PASS + 2 * HALF)
    if PASS > 0:
        k = tl.arange(0, PB)
        tl.store(ob + k, tl.load(base + k, mask=k < PASS), mask=k < PASS)
    j = tl.arange(0, BLOCK)
    m = j < HALF
    p = tl.load(pos_ptr + n).to(tl.float32)
    f = p * tl.load(inv_ptr + j, mask=m, other=0.0)
    c = libdevice.cos(f).to(tl.bfloat16).to(tl.float32)
    s = libdevice.sin(f).to(tl.bfloat16).to(tl.float32)
    x0 = tl.load(base + PASS + 2 * j, mask=m, other=0.0).to(tl.float32)
    x1 = tl.load(base + PASS + 2 * j + 1, mask=m, other=0.0).to(tl.float32)
    tl.store(ob + PASS + 2 * j, (x0 * c - x1 * s).to(tl.float16), mask=m)
    tl.store(ob + PASS + 2 * j + 1, (x1 * c + x0 * s).to(tl.float16), mask=m)


def rope_interleaved_fp16(x: torch.Tensor, pos: torch.Tensor, inv_freq: torch.Tensor) -> torch.Tensor:
    squeeze = x.ndim == 2
    x3 = x.unsqueeze(1) if squeeze else x
    N, H, d = x3.shape
    out = torch.empty((N, H, d), dtype=torch.float16, device=x.device)
    with torch.cuda.device(x.device):
        _rope_kernel[(N * H,)](
            x3, out, pos, inv_freq, x3.stride(0), x3.stride(1), H,
            PASS=0, PB=1, HALF=d // 2, BLOCK=triton.next_power_of_2(d // 2),
            num_warps=2, **_MATH,
        )
    return out.squeeze(1) if squeeze else out


def rope_tail_fp16(x: torch.Tensor, pos: torch.Tensor, inv_freq: torch.Tensor, rope_dim: int) -> torch.Tensor:
    squeeze = x.ndim == 2
    x3 = x.unsqueeze(1) if squeeze else x
    N, H, d = x3.shape
    pass_d = d - rope_dim
    out = torch.empty((N, H, d), dtype=torch.float16, device=x.device)
    with torch.cuda.device(x.device):
        _rope_kernel[(N * H,)](
            x3, out, pos, inv_freq, x3.stride(0), x3.stride(1), H,
            PASS=pass_d, PB=triton.next_power_of_2(max(pass_d, 1)),
            HALF=rope_dim // 2, BLOCK=triton.next_power_of_2(rope_dim // 2),
            num_warps=2, **_MATH,
        )
    return out.squeeze(1) if squeeze else out


@triton.jit
def _gate_mul_kernel(o_ptr, g_ptr, out_ptr, n, BLOCK: tl.constexpr):
    i = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    m = i < n
    g = tl.load(g_ptr + i, mask=m, other=0.0).to(tl.float32)
    sg = libdevice.div_rn(1.0, 1.0 + libdevice.exp(-g))
    o = tl.load(o_ptr + i, mask=m, other=0.0).to(tl.float32)
    tl.store(out_ptr + i, (o * sg).to(tl.float16), mask=m)


def gate_mul_fp16(o: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(o)
    n = o.numel()
    with torch.cuda.device(o.device):
        _gate_mul_kernel[(triton.cdiv(n, 1024),)](o, gate, out, n, BLOCK=1024, **_MATH)
    return out


# ---------------------------------------------------------------------------
# 4. Sliding-Window Ring Write + Fused FlashMLA with Sinks (Zero-Copy)
# ---------------------------------------------------------------------------

@triton.jit
def _ring_write_ckv_kpe_kernel(
    win_ckv_ptr, win_kpe_ptr, ckv_ptr, kpe_ptr,
    rows_ptr, pos_ptr, live_ptr,
    wc_s0, wc_s1, wp_s0, wp_s1,
    W: tl.constexpr, D_C: tl.constexpr, D_R: tl.constexpr,
):
    t = tl.program_id(0).to(tl.int64)
    if tl.load(live_ptr + t) == 0:
        return
    r = tl.load(rows_ptr + t).to(tl.int64)
    p = tl.load(pos_ptr + t).to(tl.int64)
    slot = p % W
    dc = tl.arange(0, D_C)
    tl.store(win_ckv_ptr + r * wc_s0 + slot * wc_s1 + dc, tl.load(ckv_ptr + t * D_C + dc))
    dr = tl.arange(0, D_R)
    tl.store(win_kpe_ptr + r * wp_s0 + slot * wp_s1 + dr, tl.load(kpe_ptr + t * D_R + dr))


def ring_write_ckv_kpe(
    win_ckv: torch.Tensor,
    win_kpe: torch.Tensor,
    ckv: torch.Tensor,
    k_pe: torch.Tensor,
    rows: torch.Tensor,
    pos: torch.Tensor,
    live: torch.Tensor,
) -> None:
    T = ckv.shape[0]
    W = win_ckv.shape[1]
    with torch.cuda.device(ckv.device):
        _ring_write_ckv_kpe_kernel[(T,)](
            win_ckv, win_kpe, ckv, k_pe,
            rows, pos, live.to(torch.int8),
            win_ckv.stride(0), win_ckv.stride(1),
            win_kpe.stride(0), win_kpe.stride(1),
            W=W, D_C=ckv.shape[-1], D_R=k_pe.shape[-1],
            num_warps=4,
        )


@triton.jit
def _sliding_mla_split_kernel(
    ql_ptr, qp_ptr, ckv_ptr, kpe_ptr,
    win_ckv_ptr, win_kpe_ptr, sinks_ptr,
    rows_ptr, starts_ptr, qstart_ptr, req_ptr, pos_ptr, live_ptr,
    acc_ptr, lse_ptr,
    sql_t, sql_h, sqp_t, sqp_h,
    wc_s0, wc_s1, wp_s0, wp_s1,
    sm_scale,
    H: tl.constexpr, W: tl.constexpr,
    D_C: tl.constexpr, D_R: tl.constexpr,
    BH: tl.constexpr, BK: tl.constexpr,
    SPLIT_K: tl.constexpr,
    HAS_CHUNK_KEYS: tl.constexpr,
):
    """Fused FlashMLA over sliding window [max(0, pos-(W-1)), pos].
    Keys < req_start are read from win_ckv/win_kpe (zero copy!).
    Keys >= req_start (when HAS_CHUNK_KEYS=True) are read from current ckv/kpe tensor!
    """
    t = tl.program_id(0).to(tl.int64)
    hb = tl.program_id(1)
    sp = tl.program_id(2)

    h_offs = hb * BH + tl.arange(0, BH)
    hm = h_offs < H
    dc = tl.arange(0, D_C)
    dr = tl.arange(0, D_R)

    out_base = ((t * H + h_offs) * SPLIT_K + sp)
    if tl.load(live_ptr + t) == 0:
        tl.store(lse_ptr + out_base, tl.full((BH,), float("-inf"), tl.float32), mask=hm)
        tl.store(acc_ptr + out_base[:, None] * D_C + dc[None, :], tl.zeros((BH, D_C), tl.float32), mask=hm[:, None])
        return

    req = tl.load(req_ptr + t).to(tl.int64)
    row = tl.load(rows_ptr + req).to(tl.int64)
    pos = tl.load(pos_ptr + t).to(tl.int64)
    req_start = tl.load(starts_ptr + req).to(tl.int64)

    win_lo = tl.maximum(pos - (W - 1), 0)
    win_len = pos - win_lo + 1  # 1..W

    # Partition [0, win_len) across SPLIT_K splits in BK-aligned tiles
    total_tiles = tl.cdiv(win_len, BK)
    tiles_per_sp = tl.cdiv(total_tiles, SPLIT_K)
    tile_lo = sp * tiles_per_sp
    tile_hi = tl.minimum(tile_lo + tiles_per_sp, total_tiles)

    if tile_lo >= tile_hi:
        tl.store(lse_ptr + out_base, tl.full((BH,), float("-inf"), tl.float32), mask=hm)
        tl.store(acc_ptr + out_base[:, None] * D_C + dc[None, :], tl.zeros((BH, D_C), tl.float32), mask=hm[:, None])
        return

    q_lat = tl.load(ql_ptr + t * sql_t + h_offs[:, None] * sql_h + dc[None, :], mask=hm[:, None], other=0.0)
    q_pe = tl.load(qp_ptr + t * sqp_t + h_offs[:, None] * sqp_h + dr[None, :], mask=hm[:, None], other=0.0)

    m_i = tl.full((BH,), float("-inf"), tl.float32)
    l_i = tl.zeros((BH,), tl.float32)
    acc = tl.zeros((BH, D_C), tl.float32)

    req_base = tl.load(qstart_ptr + req).to(tl.int64)

    for tile in range(tile_lo, tile_hi):
        k_rel = tile * BK + tl.arange(0, BK)
        km = k_rel < win_len
        kp = win_lo + k_rel
        safe_kp = tl.where(km, kp, 0)
        slot = safe_kp % W

        if HAS_CHUNK_KEYS:
            in_chunk = km & (kp >= req_start)
            c_idx = tl.where(in_chunk, req_base + (kp - req_start), 0)
            kc_ring = tl.load(win_ckv_ptr + row * wc_s0 + slot[:, None] * wc_s1 + dc[None, :], mask=km[:, None] & (~in_chunk[:, None]), other=0.0)
            kc_cur = tl.load(ckv_ptr + c_idx[:, None] * D_C + dc[None, :], mask=in_chunk[:, None], other=0.0)
            kc = tl.where(in_chunk[:, None], kc_cur, kc_ring)

            kr_ring = tl.load(win_kpe_ptr + row * wp_s0 + slot[:, None] * wp_s1 + dr[None, :], mask=km[:, None] & (~in_chunk[:, None]), other=0.0)
            kr_cur = tl.load(kpe_ptr + c_idx[:, None] * D_R + dr[None, :], mask=in_chunk[:, None], other=0.0)
            kr = tl.where(in_chunk[:, None], kr_cur, kr_ring)
        else:
            kc = tl.load(win_ckv_ptr + row * wc_s0 + slot[:, None] * wc_s1 + dc[None, :], mask=km[:, None], other=0.0)
            kr = tl.load(win_kpe_ptr + row * wp_s0 + slot[:, None] * wp_s1 + dr[None, :], mask=km[:, None], other=0.0)

        sc = (tl.dot(q_lat, tl.trans(kc), out_dtype=tl.float32) + tl.dot(q_pe, tl.trans(kr), out_dtype=tl.float32)) * sm_scale
        sc = tl.where(km[None, :], sc, float("-inf"))

        m_blk = tl.max(sc, axis=1)
        m_new = tl.maximum(m_i, m_blk)
        alpha = tl.exp(m_i - m_new)
        p = tl.exp(sc - m_new[:, None])
        l_i = l_i * alpha + tl.sum(p, axis=1)
        acc = acc * alpha[:, None] + tl.dot(p.to(tl.float16), kc, out_dtype=tl.float32)
        m_i = m_new

    lse = m_i + tl.log(l_i)
    acc = acc / l_i[:, None]
    tl.store(lse_ptr + out_base, lse, mask=hm)
    tl.store(acc_ptr + out_base[:, None] * D_C + dc[None, :], acc, mask=hm[:, None])


@triton.jit
def _mla_combine_sinks_kernel(
    acc_ptr, lse_ptr, sinks_ptr, live_ptr, out_ptr,
    H: tl.constexpr, D_C: tl.constexpr, SPLIT_K: tl.constexpr,
):
    """Combine SPLIT_K partials + learnable attention sink into FP16 output (T, H, D_C)."""
    t = tl.program_id(0).to(tl.int64)
    h = tl.program_id(1).to(tl.int64)
    dc = tl.arange(0, D_C)
    if tl.load(live_ptr + t) == 0:
        tl.store(out_ptr + (t * H + h) * D_C + dc, tl.zeros((D_C,), tl.float16))
        return

    sink = tl.load(sinks_ptr + h).to(tl.float32)
    m_all = sink
    base = (t * H + h) * SPLIT_K
    for sp in tl.static_range(SPLIT_K):
        lse = tl.load(lse_ptr + base + sp)
        m_all = tl.maximum(m_all, lse)

    denom = tl.exp(sink - m_all)
    acc = tl.zeros((D_C,), tl.float32)
    for sp in tl.static_range(SPLIT_K):
        lse = tl.load(lse_ptr + base + sp)
        w = tl.where(lse > float("-inf"), tl.exp(lse - m_all), 0.0)
        v = tl.load(acc_ptr + (base + sp) * D_C + dc)
        acc += w * v
        denom += w
    tl.store(out_ptr + (t * H + h) * D_C + dc, (acc / denom).to(tl.float16))


def sliding_mla_flash_attn(
    q_lat: torch.Tensor,
    q_pe: torch.Tensor,
    ckv: torch.Tensor,
    k_pe: torch.Tensor,
    win_ckv: torch.Tensor,
    win_kpe: torch.Tensor,
    sinks: torch.Tensor,
    state_rows: torch.Tensor,
    starts: torch.Tensor,
    query_start_loc: torch.Tensor,
    requests: torch.Tensor,
    pos: torch.Tensor,
    live: torch.Tensor,
    sm_scale: float,
    *,
    has_chunk_keys: bool,
) -> torch.Tensor:
    """Zero-copy FlashMLA over sliding window [max(0, pos-(W-1)), pos] with sinks."""
    T, H, D_C = q_lat.shape
    D_R = q_pe.shape[-1]
    W = win_ckv.shape[1]
    BH = 16
    BK = 32
    SPLIT_K = 8 if T <= 16 else (4 if T <= 64 else 1)
    live_i8 = live.to(torch.int8)
    acc = torch.empty((T, H, SPLIT_K, D_C), dtype=torch.float32, device=q_lat.device)
    lse = torch.empty((T, H, SPLIT_K), dtype=torch.float32, device=q_lat.device)
    out = torch.empty((T, H, D_C), dtype=torch.float16, device=q_lat.device)
    with torch.cuda.device(q_lat.device):
        _sliding_mla_split_kernel[(T, triton.cdiv(H, BH), SPLIT_K)](
            q_lat, q_pe, ckv, k_pe,
            win_ckv, win_kpe, sinks,
            state_rows, starts, query_start_loc, requests, pos, live_i8,
            acc, lse,
            q_lat.stride(0), q_lat.stride(1),
            q_pe.stride(0), q_pe.stride(1),
            win_ckv.stride(0), win_ckv.stride(1),
            win_kpe.stride(0), win_kpe.stride(1),
            sm_scale,
            H=H, W=W, D_C=D_C, D_R=D_R,
            BH=BH, BK=BK, SPLIT_K=SPLIT_K,
            HAS_CHUNK_KEYS=has_chunk_keys,
            num_warps=4, num_stages=1,
        )
        _mla_combine_sinks_kernel[(T, H)](
            acc, lse, sinks, live_i8, out,
            H=H, D_C=D_C, SPLIT_K=SPLIT_K, num_warps=4,
        )
    return out


# ---------------------------------------------------------------------------
# 5. Indexed DSA-MLA: Paged Write, Paged Indexer Scorer, Cand Builder, FlashDSA
# ---------------------------------------------------------------------------

@triton.jit
def _indexed_write_planes_kernel(
    ckv_pages_ptr, kpe_pages_ptr, kidx_pages_ptr,
    ckv_ptr, kpe_ptr, tk_ptr,
    bt_ptr, pos_ptr, live_ptr,
    bt_s0, max_pages,
    PAGE_TOKENS: tl.constexpr, D_C: tl.constexpr, D_R: tl.constexpr, D_I: tl.constexpr,
):
    t = tl.program_id(0).to(tl.int64)
    if tl.load(live_ptr + t) == 0:
        return
    p = tl.load(pos_ptr + t).to(tl.int64)
    pidx = tl.minimum(p // PAGE_TOKENS, max_pages - 1)
    page = tl.load(bt_ptr + t * bt_s0 + pidx).to(tl.int64)
    if page < 0:
        return
    off = p % PAGE_TOKENS
    flat = page * PAGE_TOKENS + off
    dc = tl.arange(0, D_C)
    tl.store(ckv_pages_ptr + flat * D_C + dc, tl.load(ckv_ptr + t * D_C + dc))
    dr = tl.arange(0, D_R)
    tl.store(kpe_pages_ptr + flat * D_R + dr, tl.load(kpe_ptr + t * D_R + dr))
    di = tl.arange(0, D_I)
    tl.store(kidx_pages_ptr + flat * D_I + di, tl.load(tk_ptr + t * D_I + di))


@triton.jit
def _indexed_write_kpool_kernel(
    KPOOL_PTR, POOLED_PTR, PAGE_PTR, GRP_PTR, LIVE_PTR,
    STRIDE_KP_P, STRIDE_KP_G,
    STRIDE_SRC_T,
    HD: tl.constexpr,
):
    t = tl.program_id(0)
    if tl.load(LIVE_PTR + t) == 0:
        return
    pg = tl.load(PAGE_PTR + t).to(tl.int64)
    g = tl.load(GRP_PTR + t).to(tl.int64)
    offs = tl.arange(0, HD)
    val = tl.load(POOLED_PTR + t * STRIDE_SRC_T + offs)
    tl.store(KPOOL_PTR + pg * STRIDE_KP_P + g * STRIDE_KP_G + offs, val)


def indexed_write_kpool(
    kpool_pages: torch.Tensor,
    pooled: torch.Tensor,
    safe_page: torch.Tensor,
    g_in_page: torch.Tensor,
    valid_page: torch.Tensor,
) -> None:
    T, HD = pooled.shape
    _indexed_write_kpool_kernel[(T,)](
        kpool_pages, pooled, safe_page, g_in_page, valid_page,
        kpool_pages.stride(0), kpool_pages.stride(1),
        pooled.stride(0),
        HD=HD, num_warps=4,
    )


def indexed_write_planes(
    ckv_pages: torch.Tensor,
    kpe_pages: torch.Tensor,
    kidx_pages: torch.Tensor,
    ckv: torch.Tensor,
    k_pe: torch.Tensor,
    tk: torch.Tensor,
    tok_bt: torch.Tensor,
    pos: torch.Tensor,
    live: torch.Tensor,
) -> None:
    T = ckv.shape[0]
    with torch.cuda.device(ckv.device):
        _indexed_write_planes_kernel[(T,)](
            ckv_pages, kpe_pages, kidx_pages,
            ckv, k_pe, tk,
            tok_bt, pos, live.to(torch.int8),
            tok_bt.stride(0), tok_bt.shape[1],
            PAGE_TOKENS=ckv_pages.shape[1],
            D_C=ckv.shape[-1], D_R=k_pe.shape[-1], D_I=tk.shape[-1],
            num_warps=4,
        )


@triton.jit
def _paged_indexer_scores_kernel(
    qi_ptr, hw_ptr, kpool_ptr, bt_ptr, own_g_ptr, live_ptr, out_ptr,
    sqi_t, sqi_h, shw_t, sbt_t, sout_t,
    index_scale, max_pages, g_total,
    H_I: tl.constexpr, D_I: tl.constexpr, GPP: tl.constexpr, BG: tl.constexpr,
):
    """Score groups [gb*BG .. gb*BG+BG) directly from kpool_pages via page_table.
    Blocks beyond own_g write -inf immediately without touching kpool_pages!
    """
    t = tl.program_id(0).to(tl.int64)
    gb = tl.program_id(1)
    g_offs = gb * BG + tl.arange(0, BG)
    gm = g_offs < g_total

    if tl.load(live_ptr + t) == 0:
        tl.store(out_ptr + t * sout_t + g_offs, tl.full((BG,), float("-inf"), tl.float32), mask=gm)
        return

    own_g = tl.load(own_g_ptr + t).to(tl.int64)
    if gb * BG >= own_g:
        tl.store(out_ptr + t * sout_t + g_offs, tl.full((BG,), float("-inf"), tl.float32), mask=gm)
        return

    active_g = gm & (g_offs < own_g)
    safe_g = tl.where(active_g, g_offs, 0)
    pidx = tl.minimum(safe_g // GPP, max_pages - 1)
    page = tl.load(bt_ptr + t * sbt_t + pidx, mask=active_g, other=0).to(tl.int64)
    page = tl.maximum(page, 0)
    g_in = safe_g % GPP
    flat_g = page * GPP + g_in

    di = tl.arange(0, D_I)
    hi = tl.arange(0, H_I)
    kp = tl.load(kpool_ptr + flat_g[:, None] * D_I + di[None, :], mask=active_g[:, None], other=0.0)  # (BG, D_I) FP16
    qi = tl.load(qi_ptr + t * sqi_t + hi[:, None] * sqi_h + di[None, :])  # (H_I, D_I) FP16
    hw = tl.load(hw_ptr + t * shw_t + hi).to(tl.float32)  # (H_I,)

    # dots: (H_I, BG) FP32
    dots = tl.dot(qi, tl.trans(kp), out_dtype=tl.float32) * index_scale
    dots = tl.maximum(dots, 0.0) * hw[:, None]
    sc = tl.sum(dots, axis=0)
    sc = tl.where(active_g, sc, float("-inf"))
    tl.store(out_ptr + t * sout_t + g_offs, sc, mask=gm)


def paged_indexer_scores(
    qi: torch.Tensor,
    hw: torch.Tensor,
    kpool_pages: torch.Tensor,
    tok_bt: torch.Tensor,
    own_g: torch.Tensor,
    live: torch.Tensor,
    index_scale: float,
    g_total: int,
) -> torch.Tensor:
    T, H_I, D_I = qi.shape
    GPP = kpool_pages.shape[1]
    BG = 64
    out = torch.empty((T, g_total), dtype=torch.float32, device=qi.device)
    with torch.cuda.device(qi.device):
        _paged_indexer_scores_kernel[(T, triton.cdiv(g_total, BG))](
            qi, hw, kpool_pages, tok_bt, own_g, live.to(torch.int8), out,
            qi.stride(0), qi.stride(1), hw.stride(0), tok_bt.stride(0), out.stride(0),
            index_scale, tok_bt.shape[1], g_total,
            H_I=H_I, D_I=D_I, GPP=GPP, BG=BG,
            num_warps=4,
        )
    return out


@triton.jit
def _expand_cand_pos_kernel(
    gi_ptr, own_g_ptr, pos_ptr, live_ptr, out_ptr,
    sgi_t, sout_t,
    K_SEL: tl.constexpr, R: tl.constexpr, BLOCK: tl.constexpr,
):
    """Expand top_g (T, K_SEL) + own group -> cand_pos (T, (K_SEL + 1) * R) int32 (-1 invalid)."""
    t = tl.program_id(0).to(tl.int64)
    blk = tl.program_id(1)
    idx = blk * BLOCK + tl.arange(0, BLOCK)
    total = (K_SEL + 1) * R
    m = idx < total
    if tl.load(live_ptr + t) == 0:
        tl.store(out_ptr + t * sout_t + idx, tl.full((BLOCK,), -1, tl.int32), mask=m)
        return
    g_idx = idx // R
    sub = idx % R
    is_own = g_idx == K_SEL
    sel_g = tl.load(gi_ptr + t * sgi_t + tl.minimum(g_idx, K_SEL - 1), mask=m & (~is_own), other=-1).to(tl.int32)
    own_g = tl.load(own_g_ptr + t).to(tl.int32)
    pos = tl.load(pos_ptr + t).to(tl.int32)
    p_rec = tl.where(sel_g >= 0, sel_g * R + sub, -1)
    p_own_raw = own_g * R + sub
    p_own = tl.where(p_own_raw <= pos, p_own_raw, -1)
    out_p = tl.where(is_own, p_own, p_rec)
    tl.store(out_ptr + t * sout_t + idx, out_p, mask=m)


def expand_cand_pos(
    gi: torch.Tensor,
    own_g: torch.Tensor,
    pos: torch.Tensor,
    live: torch.Tensor,
    k_sel: int,
    ratio: int,
) -> torch.Tensor:
    T = gi.shape[0]
    n_cand = (k_sel + 1) * ratio
    out = torch.empty((T, n_cand), dtype=torch.int32, device=gi.device)
    BLOCK = 256
    with torch.cuda.device(gi.device):
        _expand_cand_pos_kernel[(T, triton.cdiv(n_cand, BLOCK))](
            gi, own_g, pos, live.to(torch.int8), out,
            gi.stride(0), out.stride(0),
            K_SEL=k_sel, R=ratio, BLOCK=BLOCK, num_warps=4,
        )
    return out


@triton.jit
def _paged_dsa_mla_split_kernel(
    ql_ptr, qp_ptr, ckv_pages_ptr, kpe_pages_ptr,
    bt_ptr, cand_ptr, live_ptr,
    acc_ptr, lse_ptr,
    sql_t, sql_h, sqp_t, sqp_h, sbt_t, scand_t,
    sm_scale, max_pages,
    H: tl.constexpr, PAGE_TOKENS: tl.constexpr,
    D_C: tl.constexpr, D_R: tl.constexpr,
    N_CAND: tl.constexpr, BH: tl.constexpr, BK: tl.constexpr, SPLIT_K: tl.constexpr,
):
    """Zero-copy FlashDSA-MLA directly over paged ckv/kpe using cand_pos (T, N_CAND)."""
    t = tl.program_id(0).to(tl.int64)
    hb = tl.program_id(1)
    sp = tl.program_id(2)

    h_offs = hb * BH + tl.arange(0, BH)
    hm = h_offs < H
    dc = tl.arange(0, D_C)
    dr = tl.arange(0, D_R)
    out_base = (t * H + h_offs) * SPLIT_K + sp

    if tl.load(live_ptr + t) == 0:
        tl.store(lse_ptr + out_base, tl.full((BH,), float("-inf"), tl.float32), mask=hm)
        tl.store(acc_ptr + out_base[:, None] * D_C + dc[None, :], tl.zeros((BH, D_C), tl.float32), mask=hm[:, None])
        return

    total_tiles = tl.cdiv(N_CAND, BK)
    tiles_per_sp = tl.cdiv(total_tiles, SPLIT_K)
    tile_lo = sp * tiles_per_sp
    tile_hi = tl.minimum(tile_lo + tiles_per_sp, total_tiles)

    q_lat = tl.load(ql_ptr + t * sql_t + h_offs[:, None] * sql_h + dc[None, :], mask=hm[:, None], other=0.0)
    q_pe = tl.load(qp_ptr + t * sqp_t + h_offs[:, None] * sqp_h + dr[None, :], mask=hm[:, None], other=0.0)

    m_i = tl.full((BH,), float("-inf"), tl.float32)
    l_i = tl.zeros((BH,), tl.float32)
    acc = tl.zeros((BH, D_C), tl.float32)

    for tile in range(tile_lo, tile_hi):
        c_idx = tile * BK + tl.arange(0, BK)
        cm = c_idx < N_CAND
        cp = tl.load(cand_ptr + t * scand_t + c_idx, mask=cm, other=-1).to(tl.int64)
        valid = cm & (cp >= 0)
        # Fast-skip completely empty candidate tiles (common for short sequences!)
        if tl.max(valid.to(tl.int32), axis=0) != 0:
            safe_cp = tl.where(valid, cp, 0)
            pidx = tl.minimum(safe_cp // PAGE_TOKENS, max_pages - 1)
            page = tl.load(bt_ptr + t * sbt_t + pidx, mask=valid, other=0).to(tl.int64)
            page = tl.maximum(page, 0)
            flat = page * PAGE_TOKENS + (safe_cp % PAGE_TOKENS)

            kc = tl.load(ckv_pages_ptr + flat[:, None] * D_C + dc[None, :], mask=valid[:, None], other=0.0)
            kr = tl.load(kpe_pages_ptr + flat[:, None] * D_R + dr[None, :], mask=valid[:, None], other=0.0)

            sc = (tl.dot(q_lat, tl.trans(kc), out_dtype=tl.float32) + tl.dot(q_pe, tl.trans(kr), out_dtype=tl.float32)) * sm_scale
            sc = tl.where(valid[None, :], sc, float("-inf"))

            m_blk = tl.max(sc, axis=1)
            m_new = tl.maximum(m_i, m_blk)
            alpha = tl.where(m_i > float("-inf"), tl.exp(m_i - m_new), 0.0)
            p = tl.where(valid[None, :], tl.exp(sc - m_new[:, None]), 0.0)
            l_i = l_i * alpha + tl.sum(p, axis=1)
            acc = acc * alpha[:, None] + tl.dot(p.to(tl.float16), kc, out_dtype=tl.float32)
            m_i = m_new

    has_any = l_i > 0.0
    lse = tl.where(has_any, m_i + tl.log(tl.where(has_any, l_i, 1.0)), float("-inf"))
    acc = tl.where(has_any[:, None], acc / tl.where(has_any[:, None], l_i[:, None], 1.0), 0.0)
    tl.store(lse_ptr + out_base, lse, mask=hm)
    tl.store(acc_ptr + out_base[:, None] * D_C + dc[None, :], acc, mask=hm[:, None])


def paged_dsa_mla_flash_attn(
    q_lat: torch.Tensor,
    q_pe: torch.Tensor,
    ckv_pages: torch.Tensor,
    kpe_pages: torch.Tensor,
    sinks: torch.Tensor,
    tok_bt: torch.Tensor,
    cand_pos: torch.Tensor,
    live: torch.Tensor,
    sm_scale: float,
) -> torch.Tensor:
    T, H, D_C = q_lat.shape
    D_R = q_pe.shape[-1]
    N_CAND = cand_pos.shape[1]
    BH = 16
    BK = 32
    SPLIT_K = 16 if T <= 16 else (4 if T <= 64 else 1)
    live_i8 = live.to(torch.int8)
    acc = torch.empty((T, H, SPLIT_K, D_C), dtype=torch.float32, device=q_lat.device)
    lse = torch.empty((T, H, SPLIT_K), dtype=torch.float32, device=q_lat.device)
    out = torch.empty((T, H, D_C), dtype=torch.float16, device=q_lat.device)
    with torch.cuda.device(q_lat.device):
        _paged_dsa_mla_split_kernel[(T, triton.cdiv(H, BH), SPLIT_K)](
            q_lat, q_pe, ckv_pages, kpe_pages,
            tok_bt, cand_pos, live_i8,
            acc, lse,
            q_lat.stride(0), q_lat.stride(1),
            q_pe.stride(0), q_pe.stride(1),
            tok_bt.stride(0), cand_pos.stride(0),
            sm_scale, tok_bt.shape[1],
            H=H, PAGE_TOKENS=ckv_pages.shape[1],
            D_C=D_C, D_R=D_R, N_CAND=N_CAND,
            BH=BH, BK=BK, SPLIT_K=SPLIT_K,
            num_warps=4, num_stages=1,
        )
        _mla_combine_sinks_kernel[(T, H)](
            acc, lse, sinks, live_i8, out,
            H=H, D_C=D_C, SPLIT_K=SPLIT_K, num_warps=4,
        )
    return out


# ---------------------------------------------------------------------------
# 6. DFly2 Read-Only Paged + Private Causal Block FlashMLA with Sinks
# ---------------------------------------------------------------------------

@triton.jit
def _dfly_paged_mla_split_kernel(
    ql_ptr, qp_ptr,
    b_ckv_ptr, b_kpe_ptr,
    ckv_pages_ptr, kpe_pages_ptr,
    bt_ptr, snaps_ptr, starts_ptr, active_ptr,
    acc_ptr, lse_ptr,
    sql_t, sql_h, sqp_t, sqp_h,
    sbt_b, ssnap_b,
    sm_scale, max_pages,
    W: tl.constexpr, H: tl.constexpr, PAGE_TOKENS: tl.constexpr,
    D_C: tl.constexpr, D_R: tl.constexpr,
    K_SNAP: tl.constexpr, BH: tl.constexpr, BK: tl.constexpr, SPLIT_K: tl.constexpr,
):
    """Read-only FlashMLA for DFly2 block row (b, j):
    - Splits 0..SPLIT_K-1 cover target paged KV at snaps[b, k] filtered to 0 <= pos < starts[b].
    - Split 0 ALSO attends causally to private block_ckv[b, 0..j] / block_kpe[b, 0..j].
    Zero writes to target KV cache!
    """
    t = tl.program_id(0).to(tl.int64)  # b * W + j
    hb = tl.program_id(1)
    sp = tl.program_id(2)
    b = t // W
    j = t % W

    h_offs = hb * BH + tl.arange(0, BH)
    hm = h_offs < H
    dc = tl.arange(0, D_C)
    dr = tl.arange(0, D_R)
    out_base = (t * H + h_offs) * SPLIT_K + sp

    if tl.load(active_ptr + b) == 0:
        tl.store(lse_ptr + out_base, tl.full((BH,), float("-inf"), tl.float32), mask=hm)
        tl.store(acc_ptr + out_base[:, None] * D_C + dc[None, :], tl.zeros((BH, D_C), tl.float32), mask=hm[:, None])
        return

    start_pos = tl.load(starts_ptr + b).to(tl.int64)
    q_lat = tl.load(ql_ptr + t * sql_t + h_offs[:, None] * sql_h + dc[None, :], mask=hm[:, None], other=0.0)
    q_pe = tl.load(qp_ptr + t * sqp_t + h_offs[:, None] * sqp_h + dr[None, :], mask=hm[:, None], other=0.0)

    m_i = tl.full((BH,), float("-inf"), tl.float32)
    l_i = tl.zeros((BH,), tl.float32)
    acc = tl.zeros((BH, D_C), tl.float32)

    total_tiles = tl.cdiv(K_SNAP, BK)
    tiles_per_sp = tl.cdiv(total_tiles, SPLIT_K)
    tile_lo = sp * tiles_per_sp
    tile_hi = tl.minimum(tile_lo + tiles_per_sp, total_tiles)

    for tile in range(tile_lo, tile_hi):
        c_idx = tile * BK + tl.arange(0, BK)
        cm = c_idx < K_SNAP
        cp = tl.load(snaps_ptr + b * ssnap_b + c_idx, mask=cm, other=-1).to(tl.int64)
        valid = cm & (cp >= 0) & (cp < start_pos)
        if tl.max(valid.to(tl.int32), axis=0) != 0:
            safe_cp = tl.where(valid, cp, 0)
            pidx = tl.minimum(safe_cp // PAGE_TOKENS, max_pages - 1)
            page = tl.load(bt_ptr + b * sbt_b + pidx, mask=valid, other=0).to(tl.int64)
            page = tl.maximum(page, 0)
            flat = page * PAGE_TOKENS + (safe_cp % PAGE_TOKENS)

            kc = tl.load(ckv_pages_ptr + flat[:, None] * D_C + dc[None, :], mask=valid[:, None], other=0.0)
            kr = tl.load(kpe_pages_ptr + flat[:, None] * D_R + dr[None, :], mask=valid[:, None], other=0.0)

            sc = (tl.dot(q_lat, tl.trans(kc), out_dtype=tl.float32) + tl.dot(q_pe, tl.trans(kr), out_dtype=tl.float32)) * sm_scale
            sc = tl.where(valid[None, :], sc, float("-inf"))

            m_blk = tl.max(sc, axis=1)
            m_new = tl.maximum(m_i, m_blk)
            alpha = tl.where(m_i > float("-inf"), tl.exp(m_i - m_new), 0.0)
            p = tl.where(valid[None, :], tl.exp(sc - m_new[:, None]), 0.0)
            l_i = l_i * alpha + tl.sum(p, axis=1)
            acc = acc * alpha[:, None] + tl.dot(p.to(tl.float16), kc, out_dtype=tl.float32)
            m_i = m_new

    # Split 0 adds causal self-attention over the private W block rows [0..j] (W <= 16 <= BK)
    if sp == 0:
        bj = tl.arange(0, BK)
        bm = bj <= j
        b_row = tl.where(bm, b * W + bj, 0)
        kc = tl.load(b_ckv_ptr + b_row[:, None] * D_C + dc[None, :], mask=bm[:, None], other=0.0)
        kr = tl.load(b_kpe_ptr + b_row[:, None] * D_R + dr[None, :], mask=bm[:, None], other=0.0)
        sc = (tl.dot(q_lat, tl.trans(kc), out_dtype=tl.float32) + tl.dot(q_pe, tl.trans(kr), out_dtype=tl.float32)) * sm_scale
        sc = tl.where(bm[None, :], sc, float("-inf"))
        m_blk = tl.max(sc, axis=1)
        m_new = tl.maximum(m_i, m_blk)
        alpha = tl.where(m_i > float("-inf"), tl.exp(m_i - m_new), 0.0)
        p = tl.where(bm[None, :], tl.exp(sc - m_new[:, None]), 0.0)
        l_i = l_i * alpha + tl.sum(p, axis=1)
        acc = acc * alpha[:, None] + tl.dot(p.to(tl.float16), kc, out_dtype=tl.float32)
        m_i = m_new

    has_any = l_i > 0.0
    lse = tl.where(has_any, m_i + tl.log(tl.where(has_any, l_i, 1.0)), float("-inf"))
    acc = tl.where(has_any[:, None], acc / tl.where(has_any[:, None], l_i[:, None], 1.0), 0.0)
    tl.store(lse_ptr + out_base, lse, mask=hm)
    tl.store(acc_ptr + out_base[:, None] * D_C + dc[None, :], acc, mask=hm[:, None])


def dfly_paged_mla_flash_attn(
    q_lat: torch.Tensor,
    q_pe: torch.Tensor,
    block_ckv: torch.Tensor,
    block_kpe: torch.Tensor,
    ckv_pages: torch.Tensor,
    kpe_pages: torch.Tensor,
    sinks: torch.Tensor,
    page_tables: torch.Tensor,
    snaps: torch.Tensor,
    starts: torch.Tensor,
    active: torch.Tensor,
    sm_scale: float,
    width: int,
) -> torch.Tensor:
    """Read-only DFly2 FlashMLA over target paged KV + private causal block rows."""
    T, H, D_C = q_lat.shape
    D_R = q_pe.shape[-1]
    K_SNAP = snaps.shape[1]
    BH = 16
    BK = 32
    SPLIT_K = 8 if T <= 24 else 4
    act_i8 = active.to(torch.int8)
    live_tok = active.unsqueeze(1).expand(-1, width).reshape(-1).to(torch.int8)
    acc = torch.empty((T, H, SPLIT_K, D_C), dtype=torch.float32, device=q_lat.device)
    lse = torch.empty((T, H, SPLIT_K), dtype=torch.float32, device=q_lat.device)
    out = torch.empty((T, H, D_C), dtype=torch.float16, device=q_lat.device)
    with torch.cuda.device(q_lat.device):
        _dfly_paged_mla_split_kernel[(T, triton.cdiv(H, BH), SPLIT_K)](
            q_lat, q_pe, block_ckv, block_kpe,
            ckv_pages, kpe_pages,
            page_tables, snaps, starts, act_i8,
            acc, lse,
            q_lat.stride(0), q_lat.stride(1),
            q_pe.stride(0), q_pe.stride(1),
            page_tables.stride(0), snaps.stride(0),
            sm_scale, page_tables.shape[1],
            W=width, H=H, PAGE_TOKENS=ckv_pages.shape[1],
            D_C=D_C, D_R=D_R, K_SNAP=K_SNAP,
            BH=BH, BK=BK, SPLIT_K=SPLIT_K,
            num_warps=4, num_stages=1,
        )
        _mla_combine_sinks_kernel[(T, H)](
            acc, lse, sinks, live_tok, out,
            H=H, D_C=D_C, SPLIT_K=SPLIT_K, num_warps=4,
        )
    return out
