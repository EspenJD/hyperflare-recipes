# SPDX-License-Identifier: Apache-2.0
"""Fused SM120 Triton kernels for Hy4-flash (iHC, RMSNorm, RoPE, Engram, SwiGLU, Sliding/DSA FlashMLA)."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

def _mla_ext():
    try:
        import exllamav3_ext as ext
        return ext
    except ImportError:
        import os, sys
        ext_path = os.environ.get("EXL3_EXT_PATH")
        if ext_path and ext_path not in sys.path:
            sys.path.insert(0, ext_path)
        try:
            import exllamav3_ext as ext
            return ext
        except ImportError:
            return None
from triton.language.extra.cuda import libdevice

_MATH = dict(enable_fp_fusion=False)
_BF16_EPS = float(torch.finfo(torch.float32).eps)  # 1.192e-7 — exact PyTorch F.rms_norm(bf16, eps=None)


# ---------------------------------------------------------------------------
# 1. RMSNorm (FP32 variance, BF16/FP32 weight -> FP16 or FP32 output, strided-row safe)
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


def _as_2d_row_strided(x: torch.Tensor) -> tuple[torch.Tensor, tuple[int, ...]]:
    orig_shape = x.shape
    D = orig_shape[-1]
    if x.ndim == 2 and x.stride(-1) == 1:
        return x, orig_shape
    return x.reshape(-1, D).contiguous(), orig_shape


def rms_norm_fp16(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    x2, orig_shape = _as_2d_row_strided(x)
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
    x2, orig_shape = _as_2d_row_strided(x)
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
# 2. Fused 4-stream iHC pre-mix + RMSNorm (Split-L for decode/verify!), iHC apply, HyperHead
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
def _ihc_ms_linear_split_kernel(
    x_ptr, fn_ptr, ss_part_ptr, dots_part_ptr,
    L: tl.constexpr, CHUNK: tl.constexpr, SPLIT_L: tl.constexpr, NO: tl.constexpr,
):
    """Deterministic split-L partial sum of x^2 and fn @ x (zero atomics, 24x SM parallelism for R=1..32)."""
    r = tl.program_id(0).to(tl.int64)
    s = tl.program_id(1).to(tl.int64)
    j = tl.arange(0, NO)
    offs = s * CHUNK + tl.arange(0, CHUNK)
    x = tl.load(x_ptr + r * L + offs)
    w = tl.load(fn_ptr + j[:, None] * L + offs[None, :])
    ss = tl.sum(x * x, axis=0)
    dots = tl.sum(w * x[None, :], axis=1)
    tl.store(ss_part_ptr + r * SPLIT_L + s, ss)
    tl.store(dots_part_ptr + (r * SPLIT_L + s) * NO + j, dots)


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

    ms_y = tl.sum(acc * acc, axis=0) / D
    inv_y = libdevice.rsqrt(ms_y + rms_eps)
    w = tl.load(ln_w_ptr + offs, mask=m, other=0.0).to(tl.float32)
    tl.store(out_ptr + r * D + offs, (acc * inv_y * w).to(tl.float16), mask=m)


@triton.jit
def _ihc_mix_norm_split_kernel(
    ss_part_ptr, dots_part_ptr, s_ptr, scale_ptr, base_ptr, ln_w_ptr, post_ptr, out_ptr,
    rms_eps, hc_eps, mag,
    L: tl.constexpr, D: tl.constexpr, H: tl.constexpr, SPLIT_L: tl.constexpr, BLOCK: tl.constexpr,
):
    r = tl.program_id(0).to(tl.int64)
    ss = 0.0
    for s in tl.static_range(SPLIT_L):
        ss += tl.load(ss_part_ptr + r * SPLIT_L + s)
    inv = libdevice.rsqrt(ss / L + rms_eps)
    s0 = tl.load(scale_ptr)
    s1 = tl.load(scale_ptr + 1)

    hh = tl.arange(0, H)
    raw_post = tl.zeros((H,), tl.float32)
    for s in tl.static_range(SPLIT_L):
        raw_post += tl.load(dots_part_ptr + (r * SPLIT_L + s) * (2 * H) + H + hh)
    t_post = raw_post * inv * s1 + tl.load(base_ptr + H + hh)
    tl.store(post_ptr + r * H + hh, mag * _sigmoid(t_post) + hc_eps)

    offs = tl.arange(0, BLOCK)
    m = offs < D
    acc = tl.zeros((BLOCK,), tl.float32)
    for h in tl.static_range(H):
        raw_h = 0.0
        for s in tl.static_range(SPLIT_L):
            raw_h += tl.load(dots_part_ptr + (r * SPLIT_L + s) * (2 * H) + h)
        t_pre = raw_h * inv * s0 + tl.load(base_ptr + h)
        pre = _sigmoid(t_pre) + hc_eps
        v = pre * tl.load(s_ptr + (r * H + h) * D + offs, mask=m, other=0.0)
        acc = v if h == 0 else acc + v

    ms_y = tl.sum(acc * acc, axis=0) / D
    inv_y = libdevice.rsqrt(ms_y + rms_eps)
    w = tl.load(ln_w_ptr + offs, mask=m, other=0.0).to(tl.float32)
    tl.store(out_ptr + r * D + offs, (acc * inv_y * w).to(tl.float16), mask=m)



@triton.jit
def _ihc_ss_mix_norm_kernel(
    raw_ptr, s_ptr, scale_ptr, base_ptr, ln_w_ptr, post_ptr, out_ptr,
    rms_eps, hc_eps, mag,
    D: tl.constexpr, H: tl.constexpr, BLOCK: tl.constexpr,
):
    """Single-pass FP32 sum-of-squares + 4-stream iHC mix + RMSNorm for prefill (R > 64)."""
    r = tl.program_id(0).to(tl.int64)
    offs = tl.arange(0, BLOCK)
    m = offs < D
    s0 = tl.load(s_ptr + (r * H + 0) * D + offs, mask=m, other=0.0)
    s1 = tl.load(s_ptr + (r * H + 1) * D + offs, mask=m, other=0.0)
    s2 = tl.load(s_ptr + (r * H + 2) * D + offs, mask=m, other=0.0)
    s3 = tl.load(s_ptr + (r * H + 3) * D + offs, mask=m, other=0.0)
    ss = tl.sum(s0 * s0 + s1 * s1 + s2 * s2 + s3 * s3, axis=0)
    inv = libdevice.rsqrt(ss / (H * D) + rms_eps)
    sc0 = tl.load(scale_ptr)
    sc1 = tl.load(scale_ptr + 1)
    hh = tl.arange(0, H)
    t_post = tl.load(raw_ptr + r * (2 * H) + H + hh) * inv * sc1 + tl.load(base_ptr + H + hh)
    tl.store(post_ptr + r * H + hh, mag * _sigmoid(t_post) + hc_eps)
    p0 = _sigmoid(tl.load(raw_ptr + r * (2 * H) + 0) * inv * sc0 + tl.load(base_ptr + 0)) + hc_eps
    p1 = _sigmoid(tl.load(raw_ptr + r * (2 * H) + 1) * inv * sc0 + tl.load(base_ptr + 1)) + hc_eps
    p2 = _sigmoid(tl.load(raw_ptr + r * (2 * H) + 2) * inv * sc0 + tl.load(base_ptr + 2)) + hc_eps
    p3 = _sigmoid(tl.load(raw_ptr + r * (2 * H) + 3) * inv * sc0 + tl.load(base_ptr + 3)) + hc_eps
    acc = p0 * s0 + p1 * s1 + p2 * s2 + p3 * s3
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
    post = torch.empty((R, H), dtype=torch.float32, device=streams.device)
    out = torch.empty((R, D), dtype=torch.float16, device=streams.device)
    BLOCK = triton.next_power_of_2(D)
    with torch.cuda.device(streams.device):
        if R <= 64 and L % 12 == 0:
            SPLIT_L = 12
            CHUNK = L // SPLIT_L  # 1024 for L=12288
            ss_part = torch.empty((R, SPLIT_L), dtype=torch.float32, device=streams.device)
            dots_part = torch.empty((R, SPLIT_L, NO), dtype=torch.float32, device=streams.device)
            _ihc_ms_linear_split_kernel[(R, SPLIT_L)](
                flat, fn, ss_part, dots_part,
                L=L, CHUNK=CHUNK, SPLIT_L=SPLIT_L, NO=NO, num_warps=8 if R >= 12 else 4, **_MATH,
            )
            _ihc_mix_norm_split_kernel[(R,)](
                ss_part, dots_part, flat, scale, base, ln_weight, post, out,
                rms_eps, hc_eps, magnitude,
                L=L, D=D, H=H, SPLIT_L=SPLIT_L, BLOCK=BLOCK, num_warps=8 if R >= 32 else 4, **_MATH,
            )
        elif H == 4:
            prev_tf32 = torch.backends.cuda.matmul.allow_tf32
            torch.backends.cuda.matmul.allow_tf32 = True
            try:
                raw = torch.mm(flat, fn.t())
            finally:
                torch.backends.cuda.matmul.allow_tf32 = prev_tf32
            _ihc_ss_mix_norm_kernel[(R,)](
                raw, flat, scale, base, ln_weight, post, out,
                rms_eps, hc_eps, magnitude,
                D=D, H=H, BLOCK=BLOCK, num_warps=8, **_MATH,
            )
        else:
            ms = torch.empty((R,), dtype=torch.float32, device=streams.device)
            raw = torch.empty((R, NO), dtype=torch.float32, device=streams.device)
            _ihc_ms_linear_kernel[(R,)](flat, fn, ms, raw, L=L, SL=1024, NO=NO, num_warps=4, **_MATH)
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
    BD = 256 if R <= 32 else 1024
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


@triton.jit
def _hyper_head_norm_split_kernel(
    ss_part_ptr, dots_part_ptr, s_ptr, scale_ptr, base_ptr, norm_w_ptr, out_ptr,
    rms_eps, hc_eps,
    L: tl.constexpr, D: tl.constexpr, H: tl.constexpr, SPLIT_L: tl.constexpr, BLOCK: tl.constexpr,
):
    r = tl.program_id(0).to(tl.int64)
    ss = 0.0
    for s in tl.static_range(SPLIT_L):
        ss += tl.load(ss_part_ptr + r * SPLIT_L + s)
    inv = libdevice.rsqrt(ss / L + rms_eps)
    sc = tl.load(scale_ptr)
    offs = tl.arange(0, BLOCK)
    m = offs < D
    acc = tl.zeros((BLOCK,), tl.float32)
    for h in tl.static_range(H):
        raw_h = 0.0
        for s in tl.static_range(SPLIT_L):
            raw_h += tl.load(dots_part_ptr + (r * SPLIT_L + s) * H + h)
        t = raw_h * inv * sc + tl.load(base_ptr + h)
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
    out = torch.empty((R, D), dtype=torch.bfloat16, device=streams.device)
    BLOCK = triton.next_power_of_2(D)
    with torch.cuda.device(streams.device):
        if R <= 32 and L % 24 == 0:
            SPLIT_L = 24
            CHUNK = L // SPLIT_L
            ss_part = torch.empty((R, SPLIT_L), dtype=torch.float32, device=streams.device)
            dots_part = torch.empty((R, SPLIT_L, H), dtype=torch.float32, device=streams.device)
            _ihc_ms_linear_split_kernel[(R, SPLIT_L)](
                flat, fn, ss_part, dots_part,
                L=L, CHUNK=CHUNK, SPLIT_L=SPLIT_L, NO=H, num_warps=4, **_MATH,
            )
            _hyper_head_norm_split_kernel[(R,)](
                ss_part, dots_part, flat, scale, base, norm_weight, out,
                rms_eps, hc_eps, L=L, D=D, H=H, SPLIT_L=SPLIT_L, BLOCK=BLOCK, num_warps=8, **_MATH,
            )
        else:
            ms = torch.empty((R,), dtype=torch.float32, device=streams.device)
            raw = torch.empty((R, H), dtype=torch.float32, device=streams.device)
            _ihc_ms_linear_kernel[(R,)](flat, fn, ms, raw, L=L, SL=256, NO=H, num_warps=4, **_MATH)
            _hyper_head_norm_kernel[(R,)](
                ms, raw, flat, scale, base, norm_weight, out,
                rms_eps, hc_eps, D=D, H=H, BLOCK=BLOCK, num_warps=8, **_MATH,
            )
    return out


# ---------------------------------------------------------------------------
# 3. RoPE (interleaved, BF16-rounded cos/sin), GateMul, Fused SwiGLU & DFly2 Corr
# ---------------------------------------------------------------------------

@triton.jit
def _rope_kernel(
    x_ptr, out_ptr, pos_ptr, inv_ptr,
    sxn, sxh, H,
    PASS: tl.constexpr, PB: tl.constexpr, HALF: tl.constexpr, BLOCK: tl.constexpr,
    IS_MROPE: tl.constexpr = False,
):
    pid = tl.program_id(0).to(tl.int64)
    n = pid // H
    h = pid % H
    base = x_ptr + n * sxn + h * sxh
    ob = out_ptr + (n * H + h) * (PASS + 2 * HALF)
    if PASS > 0:
        k = tl.arange(0, PB)
        tl.store(ob + k, tl.load(base + k, mask=k < PASS), mask=k < PASS)
    j = tl.arange(0, BLOCK)
    m = j < HALF
    if IS_MROPE:
        plane = tl.where((j < 30) & ((j % 3) == 1), 1, tl.where((j < 30) & ((j % 3) == 2), 2, 0))
        p = tl.load(pos_ptr + n * 3 + plane, mask=m, other=0).to(tl.float32)
    else:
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
            IS_MROPE=(pos.ndim == 2),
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
            IS_MROPE=(pos.ndim == 2),
            num_warps=2, **_MATH,
        )
    return out.squeeze(1) if squeeze else out


@triton.jit
def _gate_mul_2d_kernel(o_ptr, g_ptr, out_ptr, so, sg, N, BLOCK: tl.constexpr):
    r = tl.program_id(0).to(tl.int64)
    c = tl.program_id(1).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    m = c < N
    g = tl.load(g_ptr + r * sg + c, mask=m, other=0.0).to(tl.float32)
    sg_v = libdevice.div_rn(1.0, 1.0 + libdevice.exp(-g))
    o = tl.load(o_ptr + r * so + c, mask=m, other=0.0).to(tl.float32)
    tl.store(out_ptr + r * N + c, (o * sg_v).to(tl.float16), mask=m)


def gate_mul_fp16(o: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
    """Strided-row safe o * sigmoid(gate) in FP32 -> FP16."""
    R, N = o.shape
    out = torch.empty((R, N), dtype=torch.float16, device=o.device)
    BLOCK = 512 if R <= 32 else 1024
    with torch.cuda.device(o.device):
        _gate_mul_2d_kernel[(R, triton.cdiv(N, BLOCK))](
            o, gate, out, o.stride(0), gate.stride(0), N, BLOCK=BLOCK, num_warps=4, **_MATH,
        )
    return out


@triton.jit
def _silu_mul_packed_kernel(gu_ptr, out_ptr, sgu, I, BLOCK: tl.constexpr):
    r = tl.program_id(0).to(tl.int64)
    c = tl.program_id(1).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    m = c < I
    g = tl.load(gu_ptr + r * sgu + c, mask=m, other=0.0).to(tl.float32)
    u = tl.load(gu_ptr + r * sgu + I + c, mask=m, other=0.0)
    sg = (g * libdevice.div_rn(1.0, 1.0 + libdevice.exp(-g))).to(tl.float16)
    tl.store(out_ptr + r * I + c, (sg.to(tl.float32) * u.to(tl.float32)).to(tl.float16), mask=m)


def silu_mul_packed_fp16(gu: torch.Tensor) -> torch.Tensor:
    """Fused SwiGLU on packed [gate, up] (R, 2*I) FP16 (strided-row safe) -> (R, I) FP16."""
    R, two_I = gu.shape
    I = two_I // 2
    out = torch.empty((R, I), dtype=torch.float16, device=gu.device)
    BLOCK = 256 if R <= 32 else 512
    with torch.cuda.device(gu.device):
        _silu_mul_packed_kernel[(R, triton.cdiv(I, BLOCK))](
            gu, out, gu.stride(0), I, BLOCK=BLOCK, num_warps=4, **_MATH,
        )
    return out


@triton.jit
def _dfly_corr_act_kernel(h_ptr, e_ptr, out_ptr, sh, se, I, BLOCK: tl.constexpr):
    r = tl.program_id(0).to(tl.int64)
    c = tl.program_id(1).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    m = c < I
    hg = tl.load(h_ptr + r * sh + c, mask=m, other=0.0).to(tl.float32)
    eg = tl.load(e_ptr + r * se + c, mask=m, other=0.0).to(tl.float32)
    hu = tl.load(h_ptr + r * sh + I + c, mask=m, other=0.0).to(tl.float32)
    eu = tl.load(e_ptr + r * se + I + c, mask=m, other=0.0).to(tl.float32)
    g = (hg + eg).to(tl.float16).to(tl.float32)
    u = (hu + eu).to(tl.float16)
    sg = (g * libdevice.div_rn(1.0, 1.0 + libdevice.exp(-g))).to(tl.float16)
    tl.store(out_ptr + r * I + c, (sg.to(tl.float32) * u.to(tl.float32)).to(tl.float16), mask=m)


def dfly_corr_act_fp16(h_gu: torch.Tensor, e_gu: torch.Tensor) -> torch.Tensor:
    """Fused DFly2 pre-split correction SwiGLU: silu(h_g + e_g) * (h_u + e_u) -> (B, I) FP16."""
    R, two_I = h_gu.shape
    I = two_I // 2
    out = torch.empty((R, I), dtype=torch.float16, device=h_gu.device)
    BLOCK = 256
    with torch.cuda.device(h_gu.device):
        _dfly_corr_act_kernel[(R, triton.cdiv(I, BLOCK))](
            h_gu, e_gu, out, h_gu.stride(0), e_gu.stride(0), I, BLOCK=BLOCK, num_warps=4, **_MATH,
        )
    return out


# ---------------------------------------------------------------------------
# 3b. Fused Engram FP8 Unpack+RMSNorm & 4-Stream Gated Residual Add (exact BF16 eps)
# ---------------------------------------------------------------------------

@triton.jit
def _engram_unpack_rms_norm_kernel(
    codes_ptr, scales_ptr, w_ptr, out_ptr,
    sc_row, ss_row, sw_h,
    H_L: tl.constexpr, D: tl.constexpr, BLOCK: tl.constexpr, eps,
):
    row = tl.program_id(0).to(tl.int64)  # t * H_L + h
    h = row % H_L
    offs = tl.arange(0, BLOCK)
    m = offs < D
    c = tl.load(codes_ptr + row * sc_row + offs, mask=m, other=0.0).to(tl.bfloat16)
    sc = tl.load(scales_ptr + row * ss_row).to(tl.bfloat16)
    x = (c.to(tl.float32) * sc.to(tl.float32)).to(tl.bfloat16).to(tl.float32)
    ms = tl.sum(x * x, axis=0) / D
    inv = libdevice.rsqrt(ms + eps)
    w = tl.load(w_ptr + h * sw_h + offs, mask=m, other=0.0).to(tl.float32)
    tl.store(out_ptr + row * D + offs, (x * inv * w).to(tl.bfloat16), mask=m)


def engram_unpack_rms_norm_bf16(
    packed: torch.Tensor,
    head_norm: torch.Tensor,
    t_len: int,
    local_heads: int,
) -> torch.Tensor:
    """Single-kernel FP8+BF16 dequant + per-head RMSNorm (exact BF16 eps) -> (T, local_heads*D) BF16."""
    d = head_norm.shape[-1]
    codes = packed[:, :d].view(torch.float8_e4m3fn)
    scales = packed.view(torch.bfloat16)[:, d // 2]
    out = torch.empty((t_len * local_heads, d), dtype=torch.bfloat16, device=packed.device)
    BLOCK = triton.next_power_of_2(d)
    with torch.cuda.device(packed.device):
        _engram_unpack_rms_norm_kernel[(t_len * local_heads,)](
            codes, scales, head_norm, out,
            codes.stride(0), scales.stride(0), head_norm.stride(0),
            H_L=local_heads, D=d, BLOCK=BLOCK, eps=_BF16_EPS,
            num_warps=2, **_MATH,
        )
    return out.view(t_len, local_heads * d)


@triton.jit
def _engram_gate_add_kernel(
    streams_ptr, vk_ptr, pre_gamma_ptr, nk_ptr, nq_ptr, hc_scale_ptr,
    tok0_ptr, out_ptr,
    m0: tl.constexpr, m1: tl.constexpr, m2: tl.constexpr,
    H: tl.constexpr, D: tl.constexpr, BLOCK: tl.constexpr,
    inv_sqrt_d, eps,
):
    """Fused Engram value norm + 4-stream key/query RMSNorm + gated residual add -> FP32."""
    t = tl.program_id(0).to(tl.int64)
    offs = tl.arange(0, BLOCK)
    m = offs < D

    tok = tl.load(tok0_ptr + t).to(tl.int64)
    masked = (tok == m0) | (tok == m1) | (tok == m2)
    if masked:
        for h in tl.static_range(H):
            sv = tl.load(streams_ptr + (t * H + h) * D + offs, mask=m, other=0.0)
            tl.store(out_ptr + (t * H + h) * D + offs, sv, mask=m)
        return

    # main = (pre_gamma * rms_norm_bf16(val, None)).to(bf16)
    val = tl.load(vk_ptr + (t * (H + 1) + 0) * D + offs, mask=m, other=0.0).to(tl.float32)
    inv_v = libdevice.rsqrt(tl.sum(val * val, axis=0) / D + eps)
    pg = tl.load(pre_gamma_ptr + offs, mask=m, other=0.0).to(tl.float32)
    main = ((val * inv_v).to(tl.bfloat16).to(tl.float32) * pg).to(tl.bfloat16).to(tl.float32)

    for h in tl.static_range(H):
        k_raw = tl.load(vk_ptr + (t * (H + 1) + 1 + h) * D + offs, mask=m, other=0.0).to(tl.float32)
        inv_k = libdevice.rsqrt(tl.sum(k_raw * k_raw, axis=0) / D + eps)
        wk = tl.load(nk_ptr + h * D + offs, mask=m, other=0.0).to(tl.float32)
        key = (k_raw * inv_k * wk).to(tl.bfloat16).to(tl.float32)

        sv = tl.load(streams_ptr + (t * H + h) * D + offs, mask=m, other=0.0)
        q_raw = sv.to(tl.bfloat16).to(tl.float32)
        inv_q = libdevice.rsqrt(tl.sum(q_raw * q_raw, axis=0) / D + eps)
        wq = tl.load(nq_ptr + h * D + offs, mask=m, other=0.0).to(tl.float32)
        q = (q_raw * inv_q * wq).to(tl.bfloat16).to(tl.float32)

        # Exact BF16 product sum -> scalar gate
        g = tl.sum((key * q).to(tl.bfloat16).to(tl.float32), axis=0) * inv_sqrt_d
        g_bf = g.to(tl.bfloat16).to(tl.float32)
        sgn = tl.where(g_bf > 0.0, 1.0, tl.where(g_bf < 0.0, -1.0, 0.0))
        g_act = _sigmoid(tl.sqrt(tl.maximum(tl.abs(g_bf), 1e-6)) * sgn).to(tl.bfloat16).to(tl.float32)

        hcs = tl.load(hc_scale_ptr + h * D + offs, mask=m, other=0.0).to(tl.float32)
        term1 = (g_act * main).to(tl.bfloat16).to(tl.float32)
        term2 = (hcs * main).to(tl.bfloat16).to(tl.float32)
        delta = (term1 + term2).to(tl.bfloat16).to(tl.float32)
        tl.store(out_ptr + (t * H + h) * D + offs, sv + delta, mask=m)


def engram_gate_add_fp32(
    streams: torch.Tensor,
    vk: torch.Tensor,
    pre_gamma: torch.Tensor,
    norm_key: torch.Tensor,
    norm_query: torch.Tensor,
    hc_scale: torch.Tensor,
    tok0: torch.Tensor,
    masked_ids: tuple[int, int, int],
) -> torch.Tensor:
    """Single-kernel Engram value norm + 4-stream key/query gate + FP32 stream residual add."""
    T, H, D = streams.shape
    out = torch.empty_like(streams)
    BLOCK = triton.next_power_of_2(D)
    with torch.cuda.device(streams.device):
        _engram_gate_add_kernel[(T,)](
            streams, vk.contiguous(), pre_gamma, norm_key, norm_query, hc_scale,
            tok0.contiguous(), out,
            m0=int(masked_ids[0]), m1=int(masked_ids[1]), m2=int(masked_ids[2]),
            H=H, D=D, BLOCK=BLOCK, inv_sqrt_d=D ** -0.5, eps=_BF16_EPS,
            num_warps=8, **_MATH,
        )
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
    """Fused FlashMLA over sliding window [max(0, pos-(W-1)), pos] (decode & verify)."""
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
    win_len = pos - win_lo + 1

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
def _sliding_mla_prefill_direct_kernel(
    ql_ptr, qp_ptr, ckv_ptr, kpe_ptr,
    win_ckv_ptr, win_kpe_ptr, sinks_ptr,
    rows_ptr, starts_ptr, qstart_ptr, req_ptr, pos_ptr, live_ptr,
    out_ptr,
    sql_t, sql_h, sqp_t, sqp_h,
    sout_t, sout_h,
    wc_s0, wc_s1, wp_s0, wp_s1,
    sm_scale,
    H: tl.constexpr, W: tl.constexpr,
    D_C: tl.constexpr, D_R: tl.constexpr,
    BH: tl.constexpr, BK: tl.constexpr,
    HAS_CHUNK_KEYS: tl.constexpr,
):
    """Direct-sink BH=32 prefill FlashMLA: zero acc/lse buffer, zero combine kernel, branch-split ring/chunk."""
    t = tl.program_id(0).to(tl.int64)
    hb = tl.program_id(1)

    h_offs = hb * BH + tl.arange(0, BH)
    hm = h_offs < H
    dc = tl.arange(0, D_C)
    dr = tl.arange(0, D_R)

    if tl.load(live_ptr + t) == 0:
        tl.store(out_ptr + t * sout_t + h_offs[:, None] * sout_h + dc[None, :], tl.zeros((BH, D_C), tl.float16), mask=hm[:, None])
        return

    req = tl.load(req_ptr + t).to(tl.int64)
    row = tl.load(rows_ptr + req).to(tl.int64)
    pos = tl.load(pos_ptr + t).to(tl.int64)
    req_start = tl.load(starts_ptr + req).to(tl.int64)
    req_base = tl.load(qstart_ptr + req).to(tl.int64)

    win_lo = tl.maximum(pos - (W - 1), 0)
    win_len = pos - win_lo + 1
    total_tiles = tl.cdiv(win_len, BK)

    q_lat = tl.load(ql_ptr + t * sql_t + h_offs[:, None] * sql_h + dc[None, :], mask=hm[:, None], other=0.0)
    q_pe = tl.load(qp_ptr + t * sqp_t + h_offs[:, None] * sqp_h + dr[None, :], mask=hm[:, None], other=0.0)

    # Exact online-softmax sink folding: initialize m_i = sink, l_i = 1.0, acc = 0.0
    m_i = tl.load(sinks_ptr + h_offs, mask=hm, other=0.0).to(tl.float32)
    l_i = tl.full((BH,), 1.0, tl.float32)
    acc = tl.zeros((BH, D_C), tl.float32)

    for tile in range(0, total_tiles):
        k_rel = tile * BK + tl.arange(0, BK)
        km = k_rel < win_len
        kp_tile_lo = win_lo + tile * BK
        kp_tile_hi = kp_tile_lo + BK - 1
        kp = win_lo + k_rel

        if HAS_CHUNK_KEYS:
            if kp_tile_lo >= req_start:
                c_idx = tl.where(km, req_base + (kp - req_start), 0)
                kc = tl.load(ckv_ptr + c_idx[:, None] * D_C + dc[None, :], mask=km[:, None], other=0.0)
                kr = tl.load(kpe_ptr + c_idx[:, None] * D_R + dr[None, :], mask=km[:, None], other=0.0)
            elif kp_tile_hi < req_start:
                safe_kp = tl.where(km, kp, 0)
                slot = safe_kp % W
                kc = tl.load(win_ckv_ptr + row * wc_s0 + slot[:, None] * wc_s1 + dc[None, :], mask=km[:, None], other=0.0)
                kr = tl.load(win_kpe_ptr + row * wp_s0 + slot[:, None] * wp_s1 + dr[None, :], mask=km[:, None], other=0.0)
            else:
                safe_kp = tl.where(km, kp, 0)
                slot = safe_kp % W
                in_chunk = km & (kp >= req_start)
                c_idx = tl.where(in_chunk, req_base + (kp - req_start), 0)
                kc_ring = tl.load(win_ckv_ptr + row * wc_s0 + slot[:, None] * wc_s1 + dc[None, :], mask=km[:, None] & (~in_chunk[:, None]), other=0.0)
                kc_cur = tl.load(ckv_ptr + c_idx[:, None] * D_C + dc[None, :], mask=in_chunk[:, None], other=0.0)
                kc = tl.where(in_chunk[:, None], kc_cur, kc_ring)
                kr_ring = tl.load(win_kpe_ptr + row * wp_s0 + slot[:, None] * wp_s1 + dr[None, :], mask=km[:, None] & (~in_chunk[:, None]), other=0.0)
                kr_cur = tl.load(kpe_ptr + c_idx[:, None] * D_R + dr[None, :], mask=in_chunk[:, None], other=0.0)
                kr = tl.where(in_chunk[:, None], kr_cur, kr_ring)
        else:
            safe_kp = tl.where(km, kp, 0)
            slot = safe_kp % W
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

    out = (acc / l_i[:, None]).to(tl.float16)
    tl.store(out_ptr + t * sout_t + h_offs[:, None] * sout_h + dc[None, :], out, mask=hm[:, None])


@triton.jit
def _mla_combine_sinks_kernel(
    acc_ptr, lse_ptr, sinks_ptr, live_ptr, out_ptr,
    sout_t, sout_h,
    H: tl.constexpr, D_C: tl.constexpr, SPLIT_K: tl.constexpr,
):
    """Combine SPLIT_K partials + learnable attention sink into strided FP16 output."""
    t = tl.program_id(0).to(tl.int64)
    h = tl.program_id(1).to(tl.int64)
    dc = tl.arange(0, D_C)
    if tl.load(live_ptr + t) == 0:
        tl.store(out_ptr + t * sout_t + h * sout_h + dc, tl.zeros((D_C,), tl.float16))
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
    tl.store(out_ptr + t * sout_t + h * sout_h + dc, (acc / denom).to(tl.float16))



@triton.jit
def _sliding_mla_prefill_bh32_split256_kernel(
    ql_ptr, qp_ptr, ckv_ptr, kpe_ptr,
    win_ckv_ptr, win_kpe_ptr, sinks_ptr,
    rows_ptr, starts_ptr, qstart_ptr, req_ptr, pos_ptr, live_ptr,
    out_ptr,
    sql_t, sql_h, sqp_t, sqp_h,
    sout_t, sout_h,
    wc_s0, wc_s1, wp_s0, wp_s1,
    sm_scale,
    H: tl.constexpr, W: tl.constexpr,
    D_C: tl.constexpr, D_R: tl.constexpr,
    BH: tl.constexpr, BK: tl.constexpr,
    HAS_CHUNK_KEYS: tl.constexpr,
):
    """Bit-exact BH=32 split-256 prefill FlashMLA: halves KV traffic across all 32 TP2 heads."""
    t = tl.program_id(0).to(tl.int64)
    hb = tl.program_id(1)
    h_offs = hb * BH + tl.arange(0, BH)
    hm = h_offs < H
    HALF_C: tl.constexpr = D_C // 2
    dc0 = tl.arange(0, HALF_C)
    dc1 = HALF_C + dc0
    dr = tl.arange(0, D_R)

    if tl.load(live_ptr + t) == 0:
        tl.store(out_ptr + t * sout_t + h_offs[:, None] * sout_h + dc0[None, :], tl.zeros((BH, HALF_C), tl.float16), mask=hm[:, None])
        tl.store(out_ptr + t * sout_t + h_offs[:, None] * sout_h + dc1[None, :], tl.zeros((BH, HALF_C), tl.float16), mask=hm[:, None])
        return

    req = tl.load(req_ptr + t).to(tl.int64)
    row = tl.load(rows_ptr + req).to(tl.int64)
    pos = tl.load(pos_ptr + t).to(tl.int64)
    req_start = tl.load(starts_ptr + req).to(tl.int64)
    req_base = tl.load(qstart_ptr + req).to(tl.int64)

    win_lo = tl.maximum(pos - (W - 1), 0)
    win_len = pos - win_lo + 1
    total_tiles = tl.cdiv(win_len, BK)

    ql0 = tl.load(ql_ptr + t * sql_t + h_offs[:, None] * sql_h + dc0[None, :], mask=hm[:, None], other=0.0)
    ql1 = tl.load(ql_ptr + t * sql_t + h_offs[:, None] * sql_h + dc1[None, :], mask=hm[:, None], other=0.0)
    q_pe = tl.load(qp_ptr + t * sqp_t + h_offs[:, None] * sqp_h + dr[None, :], mask=hm[:, None], other=0.0)

    m_i = tl.load(sinks_ptr + h_offs, mask=hm, other=0.0).to(tl.float32)
    l_i = tl.full((BH,), 1.0, tl.float32)
    acc0 = tl.zeros((BH, HALF_C), tl.float32)
    acc1 = tl.zeros((BH, HALF_C), tl.float32)

    for tile in range(0, total_tiles):
        kp = win_lo + tile * BK + tl.arange(0, BK).to(tl.int64)
        km = kp <= pos
        if HAS_CHUNK_KEYS:
            in_chunk = km & (kp >= req_start)
            in_ring = km & (kp < req_start)
            c_idx = tl.where(in_chunk, req_base + (kp - req_start), 0)
            r_slot = tl.where(in_ring, kp % W, 0)
            kc0 = tl.where(
                in_chunk[:, None],
                tl.load(ckv_ptr + c_idx[:, None] * D_C + dc0[None, :], mask=in_chunk[:, None], other=0.0),
                tl.load(win_ckv_ptr + row * wc_s0 + r_slot[:, None] * wc_s1 + dc0[None, :], mask=in_ring[:, None], other=0.0),
            )
            kc1 = tl.where(
                in_chunk[:, None],
                tl.load(ckv_ptr + c_idx[:, None] * D_C + dc1[None, :], mask=in_chunk[:, None], other=0.0),
                tl.load(win_ckv_ptr + row * wc_s0 + r_slot[:, None] * wc_s1 + dc1[None, :], mask=in_ring[:, None], other=0.0),
            )
            kp_v = tl.where(
                in_chunk[:, None],
                tl.load(kpe_ptr + c_idx[:, None] * D_R + dr[None, :], mask=in_chunk[:, None], other=0.0),
                tl.load(win_kpe_ptr + row * wp_s0 + r_slot[:, None] * wp_s1 + dr[None, :], mask=in_ring[:, None], other=0.0),
            )
        else:
            r_slot = tl.where(km, kp % W, 0)
            kc0 = tl.load(win_ckv_ptr + row * wc_s0 + r_slot[:, None] * wc_s1 + dc0[None, :], mask=km[:, None], other=0.0)
            kc1 = tl.load(win_ckv_ptr + row * wc_s0 + r_slot[:, None] * wc_s1 + dc1[None, :], mask=km[:, None], other=0.0)
            kp_v = tl.load(win_kpe_ptr + row * wp_s0 + r_slot[:, None] * wp_s1 + dr[None, :], mask=km[:, None], other=0.0)

        sc = tl.dot(ql0, tl.trans(kc0), out_dtype=tl.float32)
        sc = tl.dot(ql1, tl.trans(kc1), acc=sc, out_dtype=tl.float32)
        sc = tl.dot(q_pe, tl.trans(kp_v), acc=sc, out_dtype=tl.float32) * sm_scale
        sc = tl.where(km[None, :], sc, float("-inf"))

        m_blk = tl.max(sc, axis=1)
        m_new = tl.maximum(m_i, m_blk)
        alpha = tl.exp(m_i - m_new)
        p = tl.where(km[None, :], tl.exp(sc - m_new[:, None]), 0.0)
        l_i = l_i * alpha + tl.sum(p, axis=1)
        pf16 = p.to(tl.float16)
        acc0 = acc0 * alpha[:, None] + tl.dot(pf16, kc0, out_dtype=tl.float32)
        acc1 = acc1 * alpha[:, None] + tl.dot(pf16, kc1, out_dtype=tl.float32)
        m_i = m_new

    inv_l = 1.0 / l_i[:, None]
    tl.store(out_ptr + t * sout_t + h_offs[:, None] * sout_h + dc0[None, :], (acc0 * inv_l).to(tl.float16), mask=hm[:, None])
    tl.store(out_ptr + t * sout_t + h_offs[:, None] * sout_h + dc1[None, :], (acc1 * inv_l).to(tl.float16), mask=hm[:, None])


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
    live_i8: torch.Tensor | None = None,
) -> torch.Tensor:
    """Zero-copy FlashMLA over sliding window [max(0, pos-(W-1)), pos] with sinks."""
    T, H, D_C = q_lat.shape
    D_R = q_pe.shape[-1]
    W = win_ckv.shape[1]
    if live_i8 is None:
        live_i8 = live.to(torch.int8)
    out_ht = torch.empty((H, T, D_C), dtype=torch.float16, device=q_lat.device)
    out = out_ht.transpose(0, 1)
    if T >= 128:
        ext = _mla_ext()
        if ext is not None and H == 32 and D_C == 512 and D_R == 64 and hasattr(ext, "hy4_sliding_mla_prefill"):
            rows_i32 = state_rows if state_rows.dtype == torch.int32 else state_rows.to(torch.int32)
            starts_i32 = starts if starts.dtype == torch.int32 else starts.to(torch.int32)
            qstart_i32 = query_start_loc if query_start_loc.dtype == torch.int32 else query_start_loc.to(torch.int32)
            req_i32 = requests if requests.dtype == torch.int32 else requests.to(torch.int32)
            pos_i32 = pos if pos.dtype == torch.int32 else pos.to(torch.int32)
            ext.hy4_sliding_mla_prefill(
                q_lat, q_pe, ckv, k_pe, win_ckv, win_kpe, sinks,
                rows_i32, starts_i32, qstart_i32, req_i32, pos_i32, live_i8,
                out, float(sm_scale), int(W), bool(has_chunk_keys),
            )
            return out
        BH = 32 if H >= 32 else 16
        BK = 32
        with torch.cuda.device(q_lat.device):
            if BH == 32:
                _sliding_mla_prefill_bh32_split256_kernel[(T, triton.cdiv(H, BH))](
                    q_lat, q_pe, ckv, k_pe,
                    win_ckv, win_kpe, sinks,
                    state_rows, starts, query_start_loc, requests, pos, live_i8,
                    out,
                    q_lat.stride(0), q_lat.stride(1),
                    q_pe.stride(0), q_pe.stride(1),
                    out.stride(0), out.stride(1),
                    win_ckv.stride(0), win_ckv.stride(1),
                    win_kpe.stride(0), win_kpe.stride(1),
                    sm_scale,
                    H=H, W=W, D_C=D_C, D_R=D_R,
                    BH=BH, BK=BK,
                    HAS_CHUNK_KEYS=has_chunk_keys,
                    num_warps=8, num_stages=1,
                )
            else:
                _sliding_mla_prefill_direct_kernel[(T, triton.cdiv(H, BH))](
                    q_lat, q_pe, ckv, k_pe,
                    win_ckv, win_kpe, sinks,
                    state_rows, starts, query_start_loc, requests, pos, live_i8,
                    out,
                    q_lat.stride(0), q_lat.stride(1),
                    q_pe.stride(0), q_pe.stride(1),
                    out.stride(0), out.stride(1),
                    win_ckv.stride(0), win_ckv.stride(1),
                    win_kpe.stride(0), win_kpe.stride(1),
                    sm_scale,
                    H=H, W=W, D_C=D_C, D_R=D_R,
                    BH=BH, BK=BK,
                    HAS_CHUNK_KEYS=has_chunk_keys,
                    num_warps=8, num_stages=1,
                )
        return out
    ext = _mla_ext()
    if ext is not None and H == 32 and D_C == 512 and D_R == 64 and hasattr(ext, "hy4_sliding_mla_decode"):
        sk = 8 if T <= 24 else 4
        acc = torch.empty((T, H, sk, D_C), dtype=torch.float32, device=q_lat.device)
        lse = torch.empty((T, H, sk), dtype=torch.float32, device=q_lat.device)
        rows_i32 = state_rows if state_rows.dtype == torch.int32 else state_rows.to(torch.int32)
        starts_i32 = starts if starts.dtype == torch.int32 else starts.to(torch.int32)
        qstart_i32 = query_start_loc if query_start_loc.dtype == torch.int32 else query_start_loc.to(torch.int32)
        req_i32 = requests if requests.dtype == torch.int32 else requests.to(torch.int32)
        pos_i32 = pos if pos.dtype == torch.int32 else pos.to(torch.int32)
        ext.hy4_sliding_mla_decode(
            q_lat, q_pe, ckv, k_pe, win_ckv, win_kpe, sinks,
            rows_i32, starts_i32, qstart_i32, req_i32, pos_i32, live_i8,
            acc, lse, out, float(sm_scale), int(W), bool(has_chunk_keys), int(sk),
        )
        return out
    if T > 32 and not has_chunk_keys:
        BH = 16
        BK = 32
        with torch.cuda.device(q_lat.device):
            _sliding_mla_prefill_direct_kernel[(T, triton.cdiv(H, BH))](
                q_lat, q_pe, ckv, k_pe,
                win_ckv, win_kpe, sinks,
                state_rows, starts, query_start_loc, requests, pos, live_i8,
                out,
                q_lat.stride(0), q_lat.stride(1),
                q_pe.stride(0), q_pe.stride(1),
                out.stride(0), out.stride(1),
                win_ckv.stride(0), win_ckv.stride(1),
                win_kpe.stride(0), win_kpe.stride(1),
                sm_scale,
                H=H, W=W, D_C=D_C, D_R=D_R,
                BH=BH, BK=BK,
                HAS_CHUNK_KEYS=False,
                num_warps=4, num_stages=3,
            )
        return out

    BH = 16
    BK = 32
    SPLIT_K = 8 if T <= 16 else 4
    acc = torch.empty((T, H, SPLIT_K, D_C), dtype=torch.float32, device=q_lat.device)
    lse = torch.empty((T, H, SPLIT_K), dtype=torch.float32, device=q_lat.device)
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
            out.stride(0), out.stride(1),
            H=H, D_C=D_C, SPLIT_K=SPLIT_K, num_warps=4,
        )
    return out


# ---------------------------------------------------------------------------
# 5. Indexed DSA-MLA: Paged Q8-H32/INT8 Write, idx_tail Ring, Indexer, FlashDSA
# ---------------------------------------------------------------------------

@triton.jit
def _indexed_write_planes_q8_kernel(
    ckv_q_ptr, ckv_s_ptr, kpe_q_ptr, kpe_s_ptr,
    ckv_ptr, kpe_ptr, h32_ptr,
    bt_ptr, pos_ptr, live_ptr,
    bt_s0, max_pages,
    PAGE_TOKENS: tl.constexpr, D_C: tl.constexpr, D_R: tl.constexpr,
    G_C: tl.constexpr, G_R: tl.constexpr,
):
    """Quantize and scatter indexed KV: ckv -> Q8-H32 (int8 + fp16/32), kpe -> INT8-32 (int8 + fp16/32)."""
    t = tl.program_id(0).to(tl.int64)
    if tl.load(live_ptr + t) == 0:
        return
    p = tl.load(pos_ptr + t).to(tl.int64)
    pidx = tl.minimum(p // PAGE_TOKENS, max_pages - 1)
    page = tl.load(bt_ptr + t * bt_s0 + pidx).to(tl.int64)
    if page < 0:
        return
    flat = page * PAGE_TOKENS + (p % PAGE_TOKENS)

    # ckv: (16, 32) @ H32 (32, 32) -> symmetric INT8 with per-32 FP16 absmax
    gc = tl.arange(0, G_C)
    d32 = tl.arange(0, 32)
    ckv_2d = tl.load(ckv_ptr + t * D_C + gc[:, None] * 32 + d32[None, :]).to(tl.float32)
    h32 = tl.load(h32_ptr + d32[:, None] * 32 + d32[None, :]).to(tl.float32)
    ckv_rot = tl.dot(ckv_2d, h32, out_dtype=tl.float32, input_precision="ieee")
    sc_f16 = tl.maximum(tl.max(tl.abs(ckv_rot), axis=1) / 127.0, 1e-8).to(tl.float16)
    sc_f32 = sc_f16.to(tl.float32)
    q_c = tl.extra.cuda.libdevice.rint(ckv_rot / sc_f32[:, None])
    q_c = tl.minimum(tl.maximum(q_c, -127.0), 127.0).to(tl.int8)
    tl.store(ckv_q_ptr + flat * D_C + gc[:, None] * 32 + d32[None, :], q_c)
    tl.store(ckv_s_ptr + flat * G_C + gc, sc_f16)

    # kpe: (2, 32) unrotated INT8 with per-32 FP16 absmax
    gr = tl.arange(0, G_R)
    kpe_2d = tl.load(kpe_ptr + t * D_R + gr[:, None] * 32 + d32[None, :]).to(tl.float32)
    sr_f16 = tl.maximum(tl.max(tl.abs(kpe_2d), axis=1) / 127.0, 1e-8).to(tl.float16)
    sr_f32 = sr_f16.to(tl.float32)
    q_r = tl.extra.cuda.libdevice.rint(kpe_2d / sr_f32[:, None])
    q_r = tl.minimum(tl.maximum(q_r, -127.0), 127.0).to(tl.int8)
    tl.store(kpe_q_ptr + flat * D_R + gr[:, None] * 32 + d32[None, :], q_r)
    tl.store(kpe_s_ptr + flat * G_R + gr, sr_f16)


@triton.jit
def _idx_tail_gather_members_kernel(
    tail_ptr, tk_ptr,
    row_ptr, pos_ptr, live_ptr,
    out_ptr,
    st_r, st_s,
    T,
    TAIL_SLOTS: tl.constexpr, R: tl.constexpr, D_I: tl.constexpr,
):
    """Gather 4-token group members from current tk + prior-step idx_tail ring (read-only, zero race)."""
    t = tl.program_id(0).to(tl.int64)
    di = tl.arange(0, D_I)
    if tl.load(live_ptr + t) == 0:
        for m in tl.static_range(0, R):
            tl.store(out_ptr + (t * R + m) * D_I + di, tl.zeros((D_I,), tl.float16))
        return
    p = tl.load(pos_ptr + t).to(tl.int64)
    rem = p % R
    if rem != (R - 1):
        # Only rem == R-1 commits k_pool; zero-fill non-completing rows deterministically.
        for m in tl.static_range(0, R):
            tl.store(out_ptr + (t * R + m) * D_I + di, tl.zeros((D_I,), tl.float16))
        return
    row = tl.load(row_ptr + t).to(tl.int64)
    g_start = p - rem
    for m in tl.static_range(0, R):
        delta = (R - 1) - m
        t_prev = t - delta
        in_step = False
        if t_prev >= 0:
            if tl.load(live_ptr + t_prev) != 0:
                if tl.load(row_ptr + t_prev).to(tl.int64) == row:
                    if tl.load(pos_ptr + t_prev).to(tl.int64) == (g_start + m):
                        in_step = True
        if in_step:
            val = tl.load(tk_ptr + t_prev * D_I + di)
        else:
            slot = (g_start + m) % TAIL_SLOTS
            val = tl.load(tail_ptr + row * st_r + slot * st_s + di)
        tl.store(out_ptr + (t * R + m) * D_I + di, val)


@triton.jit
def _idx_tail_update_kernel(
    tail_ptr, tk_ptr,
    row_ptr, pos_ptr, write_live_ptr,
    st_r, st_s,
    TAIL_SLOTS: tl.constexpr, D_I: tl.constexpr,
):
    """Scatter last <= TAIL_SLOTS token keys per request into idx_tail[row, pos % TAIL_SLOTS]."""
    t = tl.program_id(0).to(tl.int64)
    if tl.load(write_live_ptr + t) == 0:
        return
    row = tl.load(row_ptr + t).to(tl.int64)
    p = tl.load(pos_ptr + t).to(tl.int64)
    slot = p % TAIL_SLOTS
    di = tl.arange(0, D_I)
    val = tl.load(tk_ptr + t * D_I + di)
    tl.store(tail_ptr + row * st_r + slot * st_s + di, val)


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
    valid_kpool: torch.Tensor,
) -> None:
    T, HD = pooled.shape
    _indexed_write_kpool_kernel[(T,)](
        kpool_pages, pooled, safe_page, g_in_page, valid_kpool,
        kpool_pages.stride(0), kpool_pages.stride(1),
        pooled.stride(0),
        HD=HD, num_warps=4,
    )


def indexed_write_planes_q8(
    ckv_q_pages: torch.Tensor,
    ckv_s_pages: torch.Tensor,
    kpe_q_pages: torch.Tensor,
    kpe_s_pages: torch.Tensor,
    ckv: torch.Tensor,
    k_pe: torch.Tensor,
    h32_fp32: torch.Tensor,
    tok_bt: torch.Tensor,
    pos: torch.Tensor,
    live: torch.Tensor,
    *,
    live_i8: torch.Tensor | None = None,
) -> None:
    T = ckv.shape[0]
    if live_i8 is None:
        live_i8 = live.to(torch.int8)
    with torch.cuda.device(ckv.device):
        _indexed_write_planes_q8_kernel[(T,)](
            ckv_q_pages, ckv_s_pages, kpe_q_pages, kpe_s_pages,
            ckv, k_pe, h32_fp32,
            tok_bt, pos, live_i8,
            tok_bt.stride(0), tok_bt.shape[1],
            PAGE_TOKENS=ckv_q_pages.shape[1],
            D_C=ckv.shape[-1], D_R=k_pe.shape[-1],
            G_C=ckv.shape[-1] // 32, G_R=k_pe.shape[-1] // 32,
            num_warps=4,
        )


def indexed_idx_tail_members_and_update(
    idx_tail: torch.Tensor,
    tk: torch.Tensor,
    safe_row: torch.Tensor,
    safe_pos: torch.Tensor,
    live_i8: torch.Tensor,
    idx_write_live_i8: torch.Tensor,
    r: int,
) -> torch.Tensor:
    T, D_I = tk.shape
    members = torch.empty((T, r, D_I), dtype=tk.dtype, device=tk.device)
    with torch.cuda.device(tk.device):
        _idx_tail_gather_members_kernel[(T,)](
            idx_tail, tk,
            safe_row, safe_pos, live_i8,
            members,
            idx_tail.stride(0), idx_tail.stride(1),
            T,
            TAIL_SLOTS=idx_tail.shape[1], R=r, D_I=D_I,
            num_warps=4,
        )
        _idx_tail_update_kernel[(T,)](
            idx_tail, tk,
            safe_row, safe_pos, idx_write_live_i8,
            idx_tail.stride(0), idx_tail.stride(1),
            TAIL_SLOTS=idx_tail.shape[1], D_I=D_I,
            num_warps=4,
        )
    return members


@triton.jit
def _paged_indexer_scores_kernel(
    qi_ptr, hw_ptr, kpool_ptr, bt_ptr, own_g_ptr, live_ptr, out_ptr,
    sqi_t, sqi_h, shw_t, sbt_t, sout_t,
    index_scale, max_pages, g_total,
    H_I: tl.constexpr, D_I: tl.constexpr, GPP: tl.constexpr, BG: tl.constexpr,
    NO_BACKFILL: tl.constexpr,
):
    """Score groups [gb*BG .. gb*BG+BG) directly from kpool_pages via page_table."""
    t = tl.program_id(0).to(tl.int64)
    gb = tl.program_id(1)
    g_offs = gb * BG + tl.arange(0, BG)
    gm = g_offs < g_total

    if tl.load(live_ptr + t) == 0:
        if not NO_BACKFILL:
            tl.store(out_ptr + t * sout_t + g_offs, tl.full((BG,), float("-inf"), tl.float32), mask=gm)
        return

    own_g = tl.load(own_g_ptr + t).to(tl.int64)
    if gb * BG >= own_g:
        if not NO_BACKFILL:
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
    kp = tl.load(kpool_ptr + flat_g[:, None] * D_I + di[None, :], mask=active_g[:, None], other=0.0)
    qi = tl.load(qi_ptr + t * sqi_t + hi[:, None] * sqi_h + di[None, :])
    hw = tl.load(hw_ptr + t * shw_t + hi).to(tl.float32)

    dots = tl.dot(qi, tl.trans(kp), out_dtype=tl.float32) * index_scale
    dots = tl.maximum(dots, 0.0) * hw[:, None]
    sc = tl.sum(dots, axis=0)
    if NO_BACKFILL:
        tl.store(out_ptr + t * sout_t + g_offs, sc, mask=active_g)
    else:
        sc = tl.where(active_g, sc, float("-inf"))
        tl.store(out_ptr + t * sout_t + g_offs, sc, mask=gm)


@triton.jit
def _paged_indexer_scores_tiled_kernel(
    qi_ptr, hw_ptr, kpool_ptr, bt_ptr, req_ptr, own_g_ptr, live_ptr, out_ptr,
    sqi_t, sqi_h, shw_t, sbt_t, sout_t,
    index_scale, max_pages, g_total, T_total,
    H_I: tl.constexpr, D_I: tl.constexpr, GPP: tl.constexpr,
    BT: tl.constexpr, BG: tl.constexpr,
):
    """Tiled SM120 Tensor Core DSA indexer scoring (BTxBG) with zero -inf backfill past own_g."""
    tb = tl.program_id(0)
    gb = tl.program_id(1)
    t_base = tb * BT
    g_base = gb * BG

    t_offs = t_base + tl.arange(0, BT)
    tm = t_offs < T_total
    live = tl.load(live_ptr + t_offs, mask=tm, other=0) != 0
    own_g = tl.load(own_g_ptr + t_offs, mask=tm & live, other=0).to(tl.int32)
    max_own_g = tl.max(own_g, axis=0)

    if g_base >= max_own_g:
        return

    g_offs = g_base + tl.arange(0, BG)
    gm = g_offs < g_total
    active_g = gm & (g_offs < max_own_g)

    reqs = tl.load(req_ptr + t_offs, mask=tm & live, other=-1)
    first_req = tl.max(reqs, axis=0)
    min_req = tl.min(tl.where(tm & live, reqs, first_req), axis=0)
    same_req = (first_req == min_req) & (first_req >= 0)

    di = tl.arange(0, D_I)
    if same_req:
        any_t = tl.min(tl.where(tm & live, t_offs, T_total), axis=0).to(tl.int64)
        safe_g = tl.where(active_g, g_offs, 0)
        pidx = tl.minimum(safe_g // GPP, max_pages - 1)
        page = tl.load(bt_ptr + any_t * sbt_t + pidx, mask=active_g, other=0).to(tl.int64)
        page = tl.maximum(page, 0)
        flat_g = page * GPP + (safe_g % GPP)
        kp_t = tl.trans(tl.load(kpool_ptr + flat_g[:, None] * D_I + di[None, :], mask=active_g[:, None], other=0.0))

        acc = tl.zeros((BT, BG), dtype=tl.float32)
        for h in range(H_I):
            q_h = tl.load(qi_ptr + t_offs[:, None] * sqi_t + h * sqi_h + di[None, :], mask=(tm & live)[:, None], other=0.0)
            hw_h = tl.load(hw_ptr + t_offs * shw_t + h, mask=tm & live, other=0.0).to(tl.float32)
            dot = tl.dot(q_h, kp_t, out_dtype=tl.float32) * index_scale
            acc += tl.maximum(dot, 0.0) * hw_h[:, None]

        out_m = (tm & live)[:, None] & (g_offs[None, :] < own_g[:, None]) & gm[None, :]
        tl.store(out_ptr + t_offs[:, None] * sout_t + g_offs[None, :], acc, mask=out_m)
    else:
        hi = tl.arange(0, H_I)
        for i in range(BT):
            t_i = t_base + i
            if t_i < T_total:
                if tl.load(live_ptr + t_i) != 0:
                    og = tl.load(own_g_ptr + t_i).to(tl.int64)
                    if g_base < og:
                        ag = gm & (g_offs < og)
                        sg = tl.where(ag, g_offs, 0)
                        pi = tl.minimum(sg // GPP, max_pages - 1)
                        pg = tl.maximum(tl.load(bt_ptr + t_i * sbt_t + pi, mask=ag, other=0).to(tl.int64), 0)
                        fg = pg * GPP + (sg % GPP)
                        kp = tl.load(kpool_ptr + fg[:, None] * D_I + di[None, :], mask=ag[:, None], other=0.0)
                        q_i = tl.load(qi_ptr + t_i * sqi_t + hi[:, None] * sqi_h + di[None, :])
                        hw_i = tl.load(hw_ptr + t_i * shw_t + hi).to(tl.float32)
                        dots = tl.dot(q_i, tl.trans(kp), out_dtype=tl.float32) * index_scale
                        dots = tl.maximum(dots, 0.0) * hw_i[:, None]
                        sc = tl.sum(dots, axis=0)
                        tl.store(out_ptr + t_i * sout_t + g_offs, sc, mask=ag)


def paged_indexer_scores(
    qi: torch.Tensor,
    hw: torch.Tensor,
    kpool_pages: torch.Tensor,
    tok_bt: torch.Tensor,
    own_g: torch.Tensor,
    live: torch.Tensor,
    index_scale: float,
    g_total: int,
    *,
    req_i32: torch.Tensor | None = None,
    own_g_i32: torch.Tensor | None = None,
    live_i8: torch.Tensor | None = None,
    no_backfill: bool = False,
) -> torch.Tensor:
    T, H_I, D_I = qi.shape
    GPP = kpool_pages.shape[1]
    li8 = live_i8 if live_i8 is not None else live.to(torch.int8)
    out = torch.empty((T, g_total), dtype=torch.float32, device=qi.device)
    with torch.cuda.device(qi.device):
        if T >= 64 and no_backfill and req_i32 is not None and own_g_i32 is not None:
            ext = _mla_ext()
            if (
                ext is not None
                and hasattr(ext, "hy4_paged_indexer_scores")
                and H_I == 32
                and D_I == 64
                and qi.dtype == torch.float16
                and hw.dtype == torch.float32
                and kpool_pages.dtype == torch.float16
            ):
                ext.hy4_paged_indexer_scores(
                    qi, hw, kpool_pages, tok_bt, req_i32, own_g_i32, li8, out, float(index_scale)
                )
                return out
            BT, BG = 64, 128
            _paged_indexer_scores_tiled_kernel[(triton.cdiv(T, BT), triton.cdiv(g_total, BG))](
                qi, hw, kpool_pages, tok_bt, req_i32, own_g_i32, li8, out,
                qi.stride(0), qi.stride(1), hw.stride(0), tok_bt.stride(0), out.stride(0),
                index_scale, tok_bt.shape[1], g_total, T,
                H_I=H_I, D_I=D_I, GPP=GPP, BT=BT, BG=BG,
                num_warps=4, num_stages=3,
            )
        else:
            BG = 64
            _paged_indexer_scores_kernel[(T, triton.cdiv(g_total, BG))](
                qi, hw, kpool_pages, tok_bt, own_g, li8, out,
                qi.stride(0), qi.stride(1), hw.stride(0), tok_bt.stride(0), out.stride(0),
                index_scale, tok_bt.shape[1], g_total,
                H_I=H_I, D_I=D_I, GPP=GPP, BG=BG,
                NO_BACKFILL=no_backfill,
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
    ql_ptr, qp_ptr,
    ckv_q_ptr, ckv_s_ptr, kpe_q_ptr, kpe_s_ptr,
    bt_ptr, cand_ptr, live_ptr,
    acc_ptr, lse_ptr,
    sql_t, sql_h, sqp_t, sqp_h, sbt_t, scand_t,
    sm_scale, max_pages,
    H: tl.constexpr, PAGE_TOKENS: tl.constexpr,
    D_C: tl.constexpr, D_R: tl.constexpr,
    G_C: tl.constexpr, G_R: tl.constexpr,
    N_CAND: tl.constexpr, BH: tl.constexpr, BK: tl.constexpr, SPLIT_K: tl.constexpr,
):
    """Zero-copy FlashDSA-MLA directly over Q8-H32 ckv + INT8-32 kpe paged KV (decode & verify)."""
    t = tl.program_id(0).to(tl.int64)
    hb = tl.program_id(1)
    sp = tl.program_id(2)

    h_offs = hb * BH + tl.arange(0, BH)
    hm = h_offs < H
    dc = tl.arange(0, D_C)
    dr = tl.arange(0, D_R)
    dgc = tl.arange(0, G_C)
    dgr = tl.arange(0, G_R)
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
        if tl.max(valid.to(tl.int32), axis=0) != 0:
            safe_cp = tl.where(valid, cp, 0)
            pidx = tl.minimum(safe_cp // PAGE_TOKENS, max_pages - 1)
            page = tl.load(bt_ptr + t * sbt_t + pidx, mask=valid, other=0).to(tl.int64)
            page = tl.maximum(page, 0)
            flat = page * PAGE_TOKENS + (safe_cp % PAGE_TOKENS)

            kc_q = tl.load(ckv_q_ptr + flat[:, None] * D_C + dc[None, :], mask=valid[:, None], other=0).to(tl.float16)
            kc_s = tl.load(ckv_s_ptr + flat[:, None] * G_C + dgc[None, :], mask=valid[:, None], other=0.0)
            kc = tl.reshape(tl.reshape(kc_q, (BK, G_C, 32)) * kc_s[:, :, None], (BK, D_C))

            kr_q = tl.load(kpe_q_ptr + flat[:, None] * D_R + dr[None, :], mask=valid[:, None], other=0).to(tl.float16)
            kr_s = tl.load(kpe_s_ptr + flat[:, None] * G_R + dgr[None, :], mask=valid[:, None], other=0.0)
            kr = tl.reshape(tl.reshape(kr_q, (BK, G_R, 32)) * kr_s[:, :, None], (BK, D_R))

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


@triton.jit
def _paged_dsa_mla_prefill_direct_kernel(
    ql_ptr, qp_ptr,
    ckv_q_ptr, ckv_s_ptr, kpe_q_ptr, kpe_s_ptr,
    sinks_ptr,
    bt_ptr, cand_ptr, live_ptr, out_ptr,
    sql_t, sql_h, sqp_t, sqp_h, sout_t, sout_h, sbt_t, scand_t,
    sm_scale, max_pages,
    H: tl.constexpr, PAGE_TOKENS: tl.constexpr,
    D_C: tl.constexpr, D_R: tl.constexpr,
    G_C: tl.constexpr, G_R: tl.constexpr,
    N_CAND: tl.constexpr, BH: tl.constexpr, BK: tl.constexpr,
):
    """Direct-sink prefill FlashDSA-MLA over Q8-H32 ckv + INT8-32 kpe paged KV."""
    t = tl.program_id(0).to(tl.int64)
    hb = tl.program_id(1)

    h_offs = hb * BH + tl.arange(0, BH)
    hm = h_offs < H
    dc = tl.arange(0, D_C)
    dr = tl.arange(0, D_R)
    dgc = tl.arange(0, G_C)
    dgr = tl.arange(0, G_R)

    if tl.load(live_ptr + t) == 0:
        tl.store(out_ptr + t * sout_t + h_offs[:, None] * sout_h + dc[None, :], tl.zeros((BH, D_C), tl.float16), mask=hm[:, None])
        return

    q_lat = tl.load(ql_ptr + t * sql_t + h_offs[:, None] * sql_h + dc[None, :], mask=hm[:, None], other=0.0)
    q_pe = tl.load(qp_ptr + t * sqp_t + h_offs[:, None] * sqp_h + dr[None, :], mask=hm[:, None], other=0.0)

    m_i = tl.load(sinks_ptr + h_offs, mask=hm, other=0.0).to(tl.float32)
    l_i = tl.full((BH,), 1.0, tl.float32)
    acc = tl.zeros((BH, D_C), tl.float32)

    total_tiles = tl.cdiv(N_CAND, BK)
    for tile in range(0, total_tiles):
        c_idx = tile * BK + tl.arange(0, BK)
        cm = c_idx < N_CAND
        cp = tl.load(cand_ptr + t * scand_t + c_idx, mask=cm, other=-1).to(tl.int64)
        valid = cm & (cp >= 0)
        if tl.max(valid.to(tl.int32), axis=0) != 0:
            safe_cp = tl.where(valid, cp, 0)
            pidx = tl.minimum(safe_cp // PAGE_TOKENS, max_pages - 1)
            page = tl.load(bt_ptr + t * sbt_t + pidx, mask=valid, other=0).to(tl.int64)
            page = tl.maximum(page, 0)
            flat = page * PAGE_TOKENS + (safe_cp % PAGE_TOKENS)

            kc_q = tl.load(ckv_q_ptr + flat[:, None] * D_C + dc[None, :], mask=valid[:, None], other=0).to(tl.float16)
            kc_s = tl.load(ckv_s_ptr + flat[:, None] * G_C + dgc[None, :], mask=valid[:, None], other=0.0)
            kc = tl.reshape(tl.reshape(kc_q, (BK, G_C, 32)) * kc_s[:, :, None], (BK, D_C))

            kr_q = tl.load(kpe_q_ptr + flat[:, None] * D_R + dr[None, :], mask=valid[:, None], other=0).to(tl.float16)
            kr_s = tl.load(kpe_s_ptr + flat[:, None] * G_R + dgr[None, :], mask=valid[:, None], other=0.0)
            kr = tl.reshape(tl.reshape(kr_q, (BK, G_R, 32)) * kr_s[:, :, None], (BK, D_R))

            sc = (tl.dot(q_lat, tl.trans(kc), out_dtype=tl.float32) + tl.dot(q_pe, tl.trans(kr), out_dtype=tl.float32)) * sm_scale
            sc = tl.where(valid[None, :], sc, float("-inf"))

            m_blk = tl.max(sc, axis=1)
            m_new = tl.maximum(m_i, m_blk)
            alpha = tl.exp(m_i - m_new)
            p = tl.where(valid[None, :], tl.exp(sc - m_new[:, None]), 0.0)
            l_i = l_i * alpha + tl.sum(p, axis=1)
            acc = acc * alpha[:, None] + tl.dot(p.to(tl.float16), kc, out_dtype=tl.float32)
            m_i = m_new

    out = (acc / l_i[:, None]).to(tl.float16)
    tl.store(out_ptr + t * sout_t + h_offs[:, None] * sout_h + dc[None, :], out, mask=hm[:, None])



@triton.jit
def _paged_dsa_mla_prefill_bh32_split256_kernel(
    ql_ptr, qp_ptr,
    ckv_q_ptr, ckv_s_ptr, kpe_q_ptr, kpe_s_ptr,
    sinks_ptr,
    bt_ptr, cand_ptr, live_ptr,
    out_ptr,
    sql_t, sql_h, sqp_t, sqp_h,
    sout_t, sout_h, sbt_t, scand_t,
    sm_scale, max_pages,
    H: tl.constexpr, PAGE_TOKENS: tl.constexpr,
    D_C: tl.constexpr, D_R: tl.constexpr,
    G_C: tl.constexpr, G_R: tl.constexpr,
    N_CAND: tl.constexpr, BH: tl.constexpr, BK: tl.constexpr,
):
    """Bit-exact BH=32 split-256 prefill FlashDSA-MLA: halves paged Q8 KV reads across 32 TP2 heads."""
    t = tl.program_id(0).to(tl.int64)
    hb = tl.program_id(1)
    h_offs = hb * BH + tl.arange(0, BH)
    hm = h_offs < H
    HALF_C: tl.constexpr = D_C // 2
    HALF_G: tl.constexpr = G_C // 2
    dc0 = tl.arange(0, HALF_C)
    dc1 = HALF_C + dc0
    dr = tl.arange(0, D_R)
    dg0 = tl.arange(0, HALF_G)
    dg1 = HALF_G + dg0
    dgr = tl.arange(0, G_R)

    if tl.load(live_ptr + t) == 0:
        tl.store(out_ptr + t * sout_t + h_offs[:, None] * sout_h + dc0[None, :], tl.zeros((BH, HALF_C), tl.float16), mask=hm[:, None])
        tl.store(out_ptr + t * sout_t + h_offs[:, None] * sout_h + dc1[None, :], tl.zeros((BH, HALF_C), tl.float16), mask=hm[:, None])
        return

    ql0 = tl.load(ql_ptr + t * sql_t + h_offs[:, None] * sql_h + dc0[None, :], mask=hm[:, None], other=0.0)
    ql1 = tl.load(ql_ptr + t * sql_t + h_offs[:, None] * sql_h + dc1[None, :], mask=hm[:, None], other=0.0)
    q_pe = tl.load(qp_ptr + t * sqp_t + h_offs[:, None] * sqp_h + dr[None, :], mask=hm[:, None], other=0.0)

    LOG2E: tl.constexpr = 1.4426950408889634
    qk_scale = sm_scale * LOG2E
    m_i = tl.load(sinks_ptr + h_offs, mask=hm, other=0.0).to(tl.float32) * LOG2E
    l_i = tl.full((BH,), 1.0, tl.float32)
    acc0 = tl.zeros((BH, HALF_C), tl.float32)
    acc1 = tl.zeros((BH, HALF_C), tl.float32)

    total_tiles = tl.cdiv(N_CAND, BK)
    for tile in range(0, total_tiles):
        c_idx = tile * BK + tl.arange(0, BK)
        cm = c_idx < N_CAND
        cp = tl.load(cand_ptr + t * scand_t + c_idx, mask=cm, other=-1).to(tl.int64)
        valid = cm & (cp >= 0)
        if tl.max(valid.to(tl.int32), axis=0) != 0:
            safe_cp = tl.where(valid, cp, 0)
            pidx = tl.minimum(safe_cp // PAGE_TOKENS, max_pages - 1)
            page = tl.load(bt_ptr + t * sbt_t + pidx, mask=valid, other=0).to(tl.int64)
            page = tl.maximum(page, 0)
            flat = page * PAGE_TOKENS + (safe_cp % PAGE_TOKENS)

            kc0_q = tl.load(ckv_q_ptr + flat[:, None] * D_C + dc0[None, :], mask=valid[:, None], other=0)
            kc0_s = tl.load(ckv_s_ptr + flat[:, None] * G_C + dg0[None, :], mask=valid[:, None], other=0.0).to(tl.float16)
            kc0 = (kc0_q.to(tl.float16).reshape(BK, HALF_G, 32) * kc0_s[:, :, None]).reshape(BK, HALF_C)

            kc1_q = tl.load(ckv_q_ptr + flat[:, None] * D_C + dc1[None, :], mask=valid[:, None], other=0)
            kc1_s = tl.load(ckv_s_ptr + flat[:, None] * G_C + dg1[None, :], mask=valid[:, None], other=0.0).to(tl.float16)
            kc1 = (kc1_q.to(tl.float16).reshape(BK, HALF_G, 32) * kc1_s[:, :, None]).reshape(BK, HALF_C)

            kp_q = tl.load(kpe_q_ptr + flat[:, None] * D_R + dr[None, :], mask=valid[:, None], other=0)
            kp_s = tl.load(kpe_s_ptr + flat[:, None] * G_R + dgr[None, :], mask=valid[:, None], other=0.0).to(tl.float16)
            kp_v = (kp_q.to(tl.float16).reshape(BK, G_R, 32) * kp_s[:, :, None]).reshape(BK, D_R)

            sc = tl.dot(ql0, tl.trans(kc0), out_dtype=tl.float32)
            sc = tl.dot(ql1, tl.trans(kc1), acc=sc, out_dtype=tl.float32)
            sc = tl.dot(q_pe, tl.trans(kp_v), acc=sc, out_dtype=tl.float32) * qk_scale
            sc = tl.where(valid[None, :], sc, float("-inf"))

            m_blk = tl.max(sc, axis=1)
            m_new = tl.maximum(m_i, m_blk)
            alpha = tl.math.exp2(m_i - m_new)
            p = tl.where(valid[None, :], tl.math.exp2(sc - m_new[:, None]), 0.0)
            l_i = l_i * alpha + tl.sum(p, axis=1)
            pf16 = p.to(tl.float16)
            acc0 = acc0 * alpha[:, None] + tl.dot(pf16, kc0, out_dtype=tl.float32)
            acc1 = acc1 * alpha[:, None] + tl.dot(pf16, kc1, out_dtype=tl.float32)
            m_i = m_new

    inv_l = 1.0 / l_i[:, None]
    tl.store(out_ptr + t * sout_t + h_offs[:, None] * sout_h + dc0[None, :], (acc0 * inv_l).to(tl.float16), mask=hm[:, None])
    tl.store(out_ptr + t * sout_t + h_offs[:, None] * sout_h + dc1[None, :], (acc1 * inv_l).to(tl.float16), mask=hm[:, None])


def paged_dsa_mla_flash_attn(
    q_lat: torch.Tensor,
    q_pe: torch.Tensor,
    ckv_q_pages: torch.Tensor,
    ckv_s_pages: torch.Tensor,
    kpe_q_pages: torch.Tensor,
    kpe_s_pages: torch.Tensor,
    sinks: torch.Tensor,
    tok_bt: torch.Tensor,
    cand_pos: torch.Tensor,
    live: torch.Tensor,
    sm_scale: float,
    *,
    live_i8: torch.Tensor | None = None,
) -> torch.Tensor:
    T, H, D_C = q_lat.shape
    D_R = q_pe.shape[-1]
    N_CAND = cand_pos.shape[1]
    if live_i8 is None:
        live_i8 = live.to(torch.int8)
    out_ht = torch.empty((H, T, D_C), dtype=torch.float16, device=q_lat.device)
    out = out_ht.transpose(0, 1)
    if T >= 128:
        ext = _mla_ext()
        if ext is not None and H in (16, 32) and D_C == 512 and D_R == 64 and hasattr(ext, "hy4_paged_dsa_mla_prefill"):
            bt_i32 = tok_bt if tok_bt.dtype == torch.int32 else tok_bt.to(torch.int32)
            cp_i32 = cand_pos if cand_pos.dtype == torch.int32 else cand_pos.to(torch.int32)
            ext.hy4_paged_dsa_mla_prefill(
                q_lat, q_pe,
                ckv_q_pages.view(-1, D_C), ckv_s_pages.view(-1, D_C // 32),
                kpe_q_pages.view(-1, D_R), kpe_s_pages.view(-1, D_R // 32),
                sinks, bt_i32, cp_i32, live_i8, out,
                float(sm_scale), int(ckv_q_pages.shape[1]),
            )
            return out
        BH = 32 if H >= 32 else 16
        BK = 64 if BH == 32 else 32
        with torch.cuda.device(q_lat.device):
            if BH == 32:
                _paged_dsa_mla_prefill_bh32_split256_kernel[(T, triton.cdiv(H, BH))](
                    q_lat, q_pe,
                    ckv_q_pages, ckv_s_pages, kpe_q_pages, kpe_s_pages,
                    sinks,
                    tok_bt, cand_pos, live_i8, out,
                    q_lat.stride(0), q_lat.stride(1),
                    q_pe.stride(0), q_pe.stride(1),
                    out.stride(0), out.stride(1),
                    tok_bt.stride(0), cand_pos.stride(0),
                    sm_scale, tok_bt.shape[1],
                    H=H, PAGE_TOKENS=ckv_q_pages.shape[1],
                    D_C=D_C, D_R=D_R, G_C=D_C // 32, G_R=D_R // 32,
                    N_CAND=N_CAND, BH=BH, BK=BK,
                    num_warps=8, num_stages=1,
                )
            else:
                _paged_dsa_mla_prefill_direct_kernel[(T, triton.cdiv(H, BH))](
                    q_lat, q_pe,
                    ckv_q_pages, ckv_s_pages, kpe_q_pages, kpe_s_pages,
                    sinks,
                    tok_bt, cand_pos, live_i8, out,
                    q_lat.stride(0), q_lat.stride(1),
                    q_pe.stride(0), q_pe.stride(1),
                    out.stride(0), out.stride(1),
                    tok_bt.stride(0), cand_pos.stride(0),
                    sm_scale, tok_bt.shape[1],
                    H=H, PAGE_TOKENS=ckv_q_pages.shape[1],
                    D_C=D_C, D_R=D_R, G_C=D_C // 32, G_R=D_R // 32,
                    N_CAND=N_CAND, BH=BH, BK=BK,
                    num_warps=8, num_stages=3,
                )
        return out

    ext = _mla_ext()
    if ext is not None and H == 16 and D_C == 512 and D_R == 64 and hasattr(ext, "hy4_paged_dsa_mla_decode"):
        sk = 32 if T <= 12 else (16 if T <= 24 else 8)
        acc = torch.empty((T, H, sk, D_C), dtype=torch.float32, device=q_lat.device)
        lse = torch.empty((T, H, sk), dtype=torch.float32, device=q_lat.device)
        bt_i32 = tok_bt if tok_bt.dtype == torch.int32 else tok_bt.to(torch.int32)
        cp_i32 = cand_pos if cand_pos.dtype == torch.int32 else cand_pos.to(torch.int32)
        ext.hy4_paged_dsa_mla_decode(
            q_lat, q_pe,
            ckv_q_pages.view(-1, D_C), ckv_s_pages.view(-1, D_C // 32),
            kpe_q_pages.view(-1, D_R), kpe_s_pages.view(-1, D_R // 32),
            sinks, bt_i32, cp_i32, live_i8,
            acc, lse, out, float(sm_scale), int(ckv_q_pages.shape[1]), int(sk),
        )
        return out
    BH = 16
    BK = 64
    if T <= 4:
        SPLIT_K, NS = 32, 1
    elif T <= 12:
        SPLIT_K, NS = 8, 1
    elif T <= 24:
        SPLIT_K, NS = 16, 2
    else:
        SPLIT_K, NS = 8, 1
    acc = torch.empty((T, H, SPLIT_K, D_C), dtype=torch.float32, device=q_lat.device)
    lse = torch.empty((T, H, SPLIT_K), dtype=torch.float32, device=q_lat.device)
    with torch.cuda.device(q_lat.device):
        _paged_dsa_mla_split_kernel[(T, triton.cdiv(H, BH), SPLIT_K)](
            q_lat, q_pe,
            ckv_q_pages, ckv_s_pages, kpe_q_pages, kpe_s_pages,
            tok_bt, cand_pos, live_i8,
            acc, lse,
            q_lat.stride(0), q_lat.stride(1),
            q_pe.stride(0), q_pe.stride(1),
            tok_bt.stride(0), cand_pos.stride(0),
            sm_scale, tok_bt.shape[1],
            H=H, PAGE_TOKENS=ckv_q_pages.shape[1],
            D_C=D_C, D_R=D_R, G_C=D_C // 32, G_R=D_R // 32,
            N_CAND=N_CAND, BH=BH, BK=BK, SPLIT_K=SPLIT_K,
            num_warps=8, num_stages=NS,
        )
        _mla_combine_sinks_kernel[(T, H)](
            acc, lse, sinks, live_i8, out,
            out.stride(0), out.stride(1),
            H=H, D_C=D_C, SPLIT_K=SPLIT_K, num_warps=4,
        )
    return out


# ---------------------------------------------------------------------------
# 6. DFly2 Read-Only Paged (Q8-H32/INT8-32) + Private Causal Block FlashMLA
# ---------------------------------------------------------------------------

@triton.jit
def _dfly_paged_mla_split_kernel(
    ql_ptr, qp_ptr,
    b_ckv_ptr, b_kpe_ptr,
    ckv_q_ptr, ckv_s_ptr, kpe_q_ptr, kpe_s_ptr,
    bt_ptr, snaps_ptr, starts_ptr, active_ptr,
    acc_ptr, lse_ptr,
    sql_t, sql_h, sqp_t, sqp_h,
    sbt_b, ssnap_b,
    sm_scale, max_pages,
    W: tl.constexpr, H: tl.constexpr, PAGE_TOKENS: tl.constexpr,
    D_C: tl.constexpr, D_R: tl.constexpr,
    G_C: tl.constexpr, G_R: tl.constexpr,
    K_SNAP: tl.constexpr, BH: tl.constexpr, BK: tl.constexpr, SPLIT_K: tl.constexpr,
):
    """Read-only FlashMLA for DFly2 block row (b, j): Q8-H32/INT8 target KV + H32-rotated causal block."""
    t = tl.program_id(0).to(tl.int64)
    hb = tl.program_id(1)
    sp = tl.program_id(2)
    b = t // W
    j = t % W

    h_offs = hb * BH + tl.arange(0, BH)
    hm = h_offs < H
    dc = tl.arange(0, D_C)
    dr = tl.arange(0, D_R)
    dgc = tl.arange(0, G_C)
    dgr = tl.arange(0, G_R)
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

            kc_q = tl.load(ckv_q_ptr + flat[:, None] * D_C + dc[None, :], mask=valid[:, None], other=0).to(tl.float16)
            kc_s = tl.load(ckv_s_ptr + flat[:, None] * G_C + dgc[None, :], mask=valid[:, None], other=0.0)
            kc = tl.reshape(tl.reshape(kc_q, (BK, G_C, 32)) * kc_s[:, :, None], (BK, D_C))

            kr_q = tl.load(kpe_q_ptr + flat[:, None] * D_R + dr[None, :], mask=valid[:, None], other=0).to(tl.float16)
            kr_s = tl.load(kpe_s_ptr + flat[:, None] * G_R + dgr[None, :], mask=valid[:, None], other=0.0)
            kr = tl.reshape(tl.reshape(kr_q, (BK, G_R, 32)) * kr_s[:, :, None], (BK, D_R))

            sc = (tl.dot(q_lat, tl.trans(kc), out_dtype=tl.float32) + tl.dot(q_pe, tl.trans(kr), out_dtype=tl.float32)) * sm_scale
            sc = tl.where(valid[None, :], sc, float("-inf"))

            m_blk = tl.max(sc, axis=1)
            m_new = tl.maximum(m_i, m_blk)
            alpha = tl.where(m_i > float("-inf"), tl.exp(m_i - m_new), 0.0)
            p = tl.where(valid[None, :], tl.exp(sc - m_new[:, None]), 0.0)
            l_i = l_i * alpha + tl.sum(p, axis=1)
            acc = acc * alpha[:, None] + tl.dot(p.to(tl.float16), kc, out_dtype=tl.float32)
            m_i = m_new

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
    block_ckv_rot: torch.Tensor,
    block_kpe: torch.Tensor,
    ckv_q_pages: torch.Tensor,
    ckv_s_pages: torch.Tensor,
    kpe_q_pages: torch.Tensor,
    kpe_s_pages: torch.Tensor,
    sinks: torch.Tensor,
    page_tables: torch.Tensor,
    snaps: torch.Tensor,
    starts: torch.Tensor,
    active: torch.Tensor,
    sm_scale: float,
    width: int,
) -> torch.Tensor:
    """Read-only DFly2 FlashMLA over Q8-H32/INT8 target paged KV + H32-rotated causal block rows."""
    T, H, D_C = q_lat.shape
    D_R = q_pe.shape[-1]
    K_SNAP = snaps.shape[1]
    BH = 16
    BK = 32
    SPLIT_K = 32 if T <= 12 else 16
    NS = 1 if T <= 12 else (3 if T <= 24 else 2)
    act_i8 = active.to(torch.int8)
    live_tok = active.unsqueeze(1).expand(-1, width).reshape(-1).to(torch.int8)
    acc = torch.empty((T, H, SPLIT_K, D_C), dtype=torch.float32, device=q_lat.device)
    lse = torch.empty((T, H, SPLIT_K), dtype=torch.float32, device=q_lat.device)
    out_ht = torch.empty((H, T, D_C), dtype=torch.float16, device=q_lat.device)
    out = out_ht.transpose(0, 1)
    ext = _mla_ext()
    if ext is not None and H == 16 and D_C == 512 and D_R == 64 and width <= 32 and hasattr(ext, "hy4_dfly_paged_mla_decode"):
        sk = 32 if T <= 24 else 16
        acc_cu = torch.empty((T, H, sk, D_C), dtype=torch.float32, device=q_lat.device)
        lse_cu = torch.empty((T, H, sk), dtype=torch.float32, device=q_lat.device)
        pt_i32 = page_tables if page_tables.dtype == torch.int32 else page_tables.to(torch.int32)
        sn_i32 = snaps if snaps.dtype == torch.int32 else snaps.to(torch.int32)
        st_i32 = starts if starts.dtype == torch.int32 else starts.to(torch.int32)
        ext.hy4_dfly_paged_mla_decode(
            q_lat, q_pe, block_ckv_rot, block_kpe,
            ckv_q_pages.view(-1, D_C), ckv_s_pages.view(-1, D_C // 32),
            kpe_q_pages.view(-1, D_R), kpe_s_pages.view(-1, D_R // 32),
            sinks, pt_i32, sn_i32, st_i32, act_i8, live_tok,
            acc_cu, lse_cu, out, float(sm_scale), int(ckv_q_pages.shape[1]), int(width), int(sk),
        )
        return out
    with torch.cuda.device(q_lat.device):
        _dfly_paged_mla_split_kernel[(T, triton.cdiv(H, BH), SPLIT_K)](
            q_lat, q_pe, block_ckv_rot, block_kpe,
            ckv_q_pages, ckv_s_pages, kpe_q_pages, kpe_s_pages,
            page_tables, snaps, starts, act_i8,
            acc, lse,
            q_lat.stride(0), q_lat.stride(1),
            q_pe.stride(0), q_pe.stride(1),
            page_tables.stride(0), snaps.stride(0),
            sm_scale, page_tables.shape[1],
            W=width, H=H, PAGE_TOKENS=ckv_q_pages.shape[1],
            D_C=D_C, D_R=D_R, G_C=D_C // 32, G_R=D_R // 32,
            K_SNAP=K_SNAP, BH=BH, BK=BK, SPLIT_K=SPLIT_K,
            num_warps=4, num_stages=NS,
        )
        _mla_combine_sinks_kernel[(T, H)](
            acc, lse, sinks, live_tok, out,
            out.stride(0), out.stride(1),
            H=H, D_C=D_C, SPLIT_K=SPLIT_K, num_warps=4,
        )
    return out


# ---------------------------------------------------------------------------
# 7. High-ROI Fusions (v0.4.1 Speed Sprint):
#    - ihc_norm_apply_add_fp32 (84x/step: rms_norm_fp32 + ihc_apply_add)
#    - qkvg_post_proj_fp16 (42x/step: q_a_norm + kv_a_norm + k_pe rope + ix_tk_norm)
#    - q_split_rope_transpose_fp16 (42x/step: q_nope -> (H,T,128) + q_pe interleaved rope)
#    - gate_mul_ht_fp16 (42x/step: (H,T,128) * sigmoid(gate) -> (T, H*128))
#    - silu_mul_packed_split_fp16 (41x/step: SwiGLU + contiguous lat_in split)
#    - engram_hash_unpack_norm_bf16 (4x/step: hash + table gather + FP8 unpack + RMSNorm)
# ---------------------------------------------------------------------------

@triton.jit
def _ihc_norm_apply_add_kernel(
    x_ptr, w_ptr, s_ptr, post_ptr, out_ptr,
    sx, eps,
    D: tl.constexpr, H: tl.constexpr, BLOCK: tl.constexpr,
):
    r = tl.program_id(0).to(tl.int64)
    offs = tl.arange(0, BLOCK)
    m = offs < D
    xv = tl.load(x_ptr + r * sx + offs, mask=m, other=0.0).to(tl.float32)
    wv = tl.load(w_ptr + offs, mask=m, other=0.0).to(tl.float32)
    ms = tl.sum(xv * xv, axis=0) / D
    yv = xv * libdevice.rsqrt(ms + eps) * wv
    for h in tl.static_range(H):
        p = tl.load(post_ptr + r * H + h)
        sv = tl.load(s_ptr + (r * H + h) * D + offs, mask=m, other=0.0)
        tl.store(out_ptr + (r * H + h) * D + offs, sv + p * yv, mask=m)


def ihc_norm_apply_add_fp32(
    x: torch.Tensor,
    weight: torch.Tensor,
    streams: torch.Tensor,
    post: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    """Fused post-sublayer FP32 RMSNorm + 4-stream iHC residual add (84x/step)."""
    R, H, D = streams.shape
    out = torch.empty_like(streams)
    BLOCK = triton.next_power_of_2(D)
    with torch.cuda.device(streams.device):
        _ihc_norm_apply_add_kernel[(R,)](
            x, weight, streams, post, out,
            x.stride(0), eps,
            D=D, H=H, BLOCK=BLOCK, num_warps=8, **_MATH,
        )
    return out


@triton.jit
def _qkvg_post_proj_kernel(
    qkvg_ptr, qnw_ptr, kvnw_ptr, tknw_ptr, pos_ptr, inv_ptr,
    qres_ptr, ckv_ptr, kpe_ptr, tk_ptr,
    sq, eps,
    O1: tl.constexpr, O2: tl.constexpr, O3: tl.constexpr, O4: tl.constexpr, O5: tl.constexpr,
    HAS_TK: tl.constexpr,
    BLOCK: tl.constexpr,
    IS_MROPE: tl.constexpr = False,
):
    r = tl.program_id(0).to(tl.int64)
    part = tl.program_id(1)
    offs = tl.arange(0, BLOCK)
    if part == 0:
        # q_a_norm: [0..O1)
        m = offs < O1
        xv = tl.load(qkvg_ptr + r * sq + offs, mask=m, other=0.0).to(tl.float32)
        wv = tl.load(qnw_ptr + offs, mask=m, other=0.0).to(tl.float32)
        ms = tl.sum(xv * xv, axis=0) / O1
        yv = (xv * libdevice.rsqrt(ms + eps) * wv).to(tl.float16)
        tl.store(qres_ptr + r * O1 + offs, yv, mask=m)
    elif part == 1:
        # kv_a_norm: [O1..O2)
        D_KV: tl.constexpr = O2 - O1
        m = offs < D_KV
        xv = tl.load(qkvg_ptr + r * sq + O1 + offs, mask=m, other=0.0).to(tl.float32)
        wv = tl.load(kvnw_ptr + offs, mask=m, other=0.0).to(tl.float32)
        ms = tl.sum(xv * xv, axis=0) / D_KV
        yv = (xv * libdevice.rsqrt(ms + eps) * wv).to(tl.float16)
        tl.store(ckv_ptr + r * D_KV + offs, yv, mask=m)
    elif part == 2:
        # k_pe interleaved RoPE: [O2..O3)
        HALF: tl.constexpr = (O3 - O2) // 2
        m = offs < HALF
        if IS_MROPE:
            plane = tl.where((offs < 30) & ((offs % 3) == 1), 1, tl.where((offs < 30) & ((offs % 3) == 2), 2, 0))
            p = tl.load(pos_ptr + r * 3 + plane, mask=m, other=0).to(tl.float32)
        else:
            p = tl.load(pos_ptr + r).to(tl.float32)
        inv = tl.load(inv_ptr + offs, mask=m, other=0.0).to(tl.float32)
        ang = p * inv
        c = libdevice.cos(ang).to(tl.bfloat16).to(tl.float32)
        s = libdevice.sin(ang).to(tl.bfloat16).to(tl.float32)
        base = qkvg_ptr + r * sq + O2
        x0 = tl.load(base + 2 * offs, mask=m, other=0.0).to(tl.float32)
        x1 = tl.load(base + 2 * offs + 1, mask=m, other=0.0).to(tl.float32)
        out_base = kpe_ptr + r * (2 * HALF)
        tl.store(out_base + 2 * offs, (x0 * c - x1 * s).to(tl.float16), mask=m)
        tl.store(out_base + 2 * offs + 1, (x1 * c + x0 * s).to(tl.float16), mask=m)
    else:
        if HAS_TK:
            D_TK: tl.constexpr = O5 - O4
            m = offs < D_TK
            xv = tl.load(qkvg_ptr + r * sq + O4 + offs, mask=m, other=0.0).to(tl.float32)
            wv = tl.load(tknw_ptr + offs, mask=m, other=0.0).to(tl.float32)
            ms = tl.sum(xv * xv, axis=0) / D_TK
            yv = (xv * libdevice.rsqrt(ms + eps) * wv).to(tl.float16)
            tl.store(tk_ptr + r * D_TK + offs, yv, mask=m)


def qkvg_post_proj_fp16(
    qkvg: torch.Tensor,
    q_a_norm: torch.Tensor,
    kv_a_norm: torch.Tensor,
    pos: torch.Tensor,
    inv_freq: torch.Tensor,
    eps: float,
    o1: int,
    o2: int,
    o3: int,
    o4: int = 0,
    o5: int = 0,
    ix_tk_norm: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Fused q_a_norm + kv_a_norm + k_pe interleaved RoPE (+ optional ix_tk_norm) in 1 launch."""
    T = qkvg.shape[0]
    dev = qkvg.device
    q_resid = torch.empty((T, o1), dtype=torch.float16, device=dev)
    ckv = torch.empty((T, o2 - o1), dtype=torch.float16, device=dev)
    k_pe = torch.empty((T, o3 - o2), dtype=torch.float16, device=dev)
    has_tk = ix_tk_norm is not None
    tk = torch.empty((T, o5 - o4), dtype=torch.float16, device=dev) if has_tk else k_pe
    tknw = ix_tk_norm if has_tk else kv_a_norm
    BLOCK = triton.next_power_of_2(o1)
    with torch.cuda.device(dev):
        _qkvg_post_proj_kernel[(T, 4 if has_tk else 3)](
            qkvg, q_a_norm, kv_a_norm, tknw, pos, inv_freq,
            q_resid, ckv, k_pe, tk,
            qkvg.stride(0), eps,
            O1=o1, O2=o2, O3=o3, O4=o4, O5=o5,
            HAS_TK=has_tk, BLOCK=BLOCK, IS_MROPE=(pos.ndim == 2), num_warps=4, **_MATH,
        )
    return q_resid, ckv, k_pe, (tk if has_tk else None)


@triton.jit
def _q_split_rope_transpose_kernel(
    q_ptr, pos_ptr, inv_ptr, nope_ht_ptr, pe_ptr,
    T, H: tl.constexpr, NOPE: tl.constexpr, NOPE_B: tl.constexpr,
    ROPE: tl.constexpr, HALF_B: tl.constexpr, IS_MROPE: tl.constexpr = False,
):
    t = tl.program_id(0).to(tl.int64)
    h = tl.program_id(1).to(tl.int64)
    QDIM: tl.constexpr = NOPE + ROPE
    base = q_ptr + (t * H + h) * QDIM

    # 1. Copy q_nope -> (H, T, NOPE) contiguous directly for torch.bmm
    d_offs = tl.arange(0, NOPE_B)
    dm = d_offs < NOPE
    nv = tl.load(base + d_offs, mask=dm, other=0.0)
    tl.store(nope_ht_ptr + (h * T + t) * NOPE + d_offs, nv, mask=dm)

    # 2. Interleaved RoPE on q_pe -> (T, H, ROPE)
    HALF: tl.constexpr = ROPE // 2
    r_offs = tl.arange(0, HALF_B)
    rm = r_offs < HALF
    if IS_MROPE:
        plane = tl.where((r_offs < 30) & ((r_offs % 3) == 1), 1, tl.where((r_offs < 30) & ((r_offs % 3) == 2), 2, 0))
        p = tl.load(pos_ptr + t * 3 + plane, mask=rm, other=0).to(tl.float32)
    else:
        p = tl.load(pos_ptr + t).to(tl.float32)
    inv = tl.load(inv_ptr + r_offs, mask=rm, other=0.0).to(tl.float32)
    ang = p * inv
    c = libdevice.cos(ang).to(tl.bfloat16).to(tl.float32)
    s = libdevice.sin(ang).to(tl.bfloat16).to(tl.float32)
    x0 = tl.load(base + NOPE + 2 * r_offs, mask=rm, other=0.0).to(tl.float32)
    x1 = tl.load(base + NOPE + 2 * r_offs + 1, mask=rm, other=0.0).to(tl.float32)
    out_pe = pe_ptr + (t * H + h) * ROPE
    tl.store(out_pe + 2 * r_offs, (x0 * c - x1 * s).to(tl.float16), mask=rm)
    tl.store(out_pe + 2 * r_offs + 1, (x1 * c + x0 * s).to(tl.float16), mask=rm)


def q_split_rope_transpose_fp16(
    q: torch.Tensor,
    pos: torch.Tensor,
    inv_freq: torch.Tensor,
    nope: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused split + (H,T,nope) transpose + q_pe interleaved RoPE in 1 launch (42x/step)."""
    T, H, qdim = q.shape
    rope = qdim - nope
    dev = q.device
    q_nope_ht = torch.empty((H, T, nope), dtype=torch.float16, device=dev)
    q_pe = torch.empty((T, H, rope), dtype=torch.float16, device=dev)
    with torch.cuda.device(dev):
        _q_split_rope_transpose_kernel[(T, H)](
            q, pos, inv_freq, q_nope_ht, q_pe,
            T, H=H, NOPE=nope, NOPE_B=triton.next_power_of_2(nope),
            ROPE=rope, HALF_B=triton.next_power_of_2(rope // 2),
            IS_MROPE=(pos.ndim == 2),
            num_warps=4, **_MATH,
        )
    return q_nope_ht, q_pe


@triton.jit
def _gate_mul_ht_kernel(
    o_ht_ptr, g_ptr, out_ptr,
    T, sg, H: tl.constexpr, VD: tl.constexpr, VD_B: tl.constexpr,
):
    t = tl.program_id(0).to(tl.int64)
    h = tl.program_id(1).to(tl.int64)
    d = tl.arange(0, VD_B)
    m = d < VD
    ov = tl.load(o_ht_ptr + (h * T + t) * VD + d, mask=m, other=0.0).to(tl.float32)
    gv = tl.load(g_ptr + t * sg + h * VD + d, mask=m, other=0.0).to(tl.float32)
    sgv = libdevice.div_rn(1.0, 1.0 + libdevice.exp(-gv))
    tl.store(out_ptr + t * (H * VD) + h * VD + d, (ov * sgv).to(tl.float16), mask=m)


def gate_mul_ht_fp16(o_ht: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
    """Fused (H, T, VD) transpose + sigmoid(gate) multiply -> (T, H*VD) FP16 (42x/step)."""
    H, T, VD = o_ht.shape
    out = torch.empty((T, H * VD), dtype=torch.float16, device=o_ht.device)
    with torch.cuda.device(o_ht.device):
        _gate_mul_ht_kernel[(T, H)](
            o_ht, gate, out, T, gate.stride(0), H=H, VD=VD, VD_B=triton.next_power_of_2(VD),
            num_warps=2 if VD > 128 else 1, **_MATH,
        )
    return out


@triton.jit
def _silu_mul_packed_split_kernel(
    proj_ptr, sact_ptr, lat_ptr,
    sproj, I: tl.constexpr, LAT: tl.constexpr, BLOCK: tl.constexpr,
):
    r = tl.program_id(0).to(tl.int64)
    blk = tl.program_id(1).to(tl.int64)
    n_i: tl.constexpr = (I + BLOCK - 1) // BLOCK
    if blk < n_i:
        c = blk * BLOCK + tl.arange(0, BLOCK)
        m = c < I
        g = tl.load(proj_ptr + r * sproj + c, mask=m, other=0.0).to(tl.float32)
        u = tl.load(proj_ptr + r * sproj + I + c, mask=m, other=0.0)
        sg = (g * libdevice.div_rn(1.0, 1.0 + libdevice.exp(-g))).to(tl.float16)
        tl.store(sact_ptr + r * I + c, (sg.to(tl.float32) * u.to(tl.float32)).to(tl.float16), mask=m)
    else:
        c = (blk - n_i) * BLOCK + tl.arange(0, BLOCK)
        m = c < LAT
        lv = tl.load(proj_ptr + r * sproj + 2 * I + c, mask=m, other=0.0)
        tl.store(lat_ptr + r * LAT + c, lv, mask=m)


def silu_mul_packed_split_fp16(proj: torch.Tensor, sh_inter: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused SwiGLU on [0:2*sh_inter] + contiguous copy of [2*sh_inter:] in 1 launch (41x/step)."""
    R, total = proj.shape
    lat_dim = total - 2 * sh_inter
    dev = proj.device
    s_act = torch.empty((R, sh_inter), dtype=torch.float16, device=dev)
    lat_in = torch.empty((R, lat_dim), dtype=torch.float16, device=dev)
    BLOCK = 256 if R <= 48 else 512
    grid_x = triton.cdiv(sh_inter, BLOCK) + triton.cdiv(lat_dim, BLOCK)
    with torch.cuda.device(dev):
        _silu_mul_packed_split_kernel[(R, grid_x)](
            proj, s_act, lat_in, proj.stride(0),
            I=sh_inter, LAT=lat_dim, BLOCK=BLOCK, num_warps=4, **_MATH,
        )
    return s_act, lat_in


@triton.jit
def _silu_mul_packed_split_replicated_kernel(
    proj_ptr, sact_ptr, lat_ptr,
    sproj, LI: tl.constexpr, LAT: tl.constexpr, BLOCK: tl.constexpr,
):
    # proj layout: [g_loc (LI), u_loc (LI), lat (LAT), g_peer (LI), u_peer (LI)]
    # sact layout: [act_loc (LI), act_peer (LI)]
    r = tl.program_id(0).to(tl.int64)
    blk = tl.program_id(1).to(tl.int64)
    n_li: tl.constexpr = (LI + BLOCK - 1) // BLOCK
    if blk < n_li:
        c = blk * BLOCK + tl.arange(0, BLOCK)
        m = c < LI
        g = tl.load(proj_ptr + r * sproj + c, mask=m, other=0.0).to(tl.float32)
        u = tl.load(proj_ptr + r * sproj + LI + c, mask=m, other=0.0)
        sg = (g * libdevice.div_rn(1.0, 1.0 + libdevice.exp(-g))).to(tl.float16)
        tl.store(sact_ptr + r * (2 * LI) + c, (sg.to(tl.float32) * u.to(tl.float32)).to(tl.float16), mask=m)
    elif blk < 2 * n_li:
        c = (blk - n_li) * BLOCK + tl.arange(0, BLOCK)
        m = c < LI
        base = 2 * LI + LAT
        g = tl.load(proj_ptr + r * sproj + base + c, mask=m, other=0.0).to(tl.float32)
        u = tl.load(proj_ptr + r * sproj + base + LI + c, mask=m, other=0.0)
        sg = (g * libdevice.div_rn(1.0, 1.0 + libdevice.exp(-g))).to(tl.float16)
        tl.store(sact_ptr + r * (2 * LI) + LI + c, (sg.to(tl.float32) * u.to(tl.float32)).to(tl.float16), mask=m)
    else:
        c = (blk - 2 * n_li) * BLOCK + tl.arange(0, BLOCK)
        m = c < LAT
        lv = tl.load(proj_ptr + r * sproj + 2 * LI + c, mask=m, other=0.0)
        tl.store(lat_ptr + r * LAT + c, lv, mask=m)


def silu_mul_packed_split_replicated_fp16(
    proj: torch.Tensor, sh_local_inter: int, lat_dim: int
) -> tuple[torch.Tensor, torch.Tensor]:
    R = proj.shape[0]
    dev = proj.device
    s_act = torch.empty((R, 2 * sh_local_inter), dtype=torch.float16, device=dev)
    lat_in = torch.empty((R, lat_dim), dtype=torch.float16, device=dev)
    BLOCK = 256 if R <= 48 else 512
    grid_x = 2 * triton.cdiv(sh_local_inter, BLOCK) + triton.cdiv(lat_dim, BLOCK)
    with torch.cuda.device(dev):
        _silu_mul_packed_split_replicated_kernel[(R, grid_x)](
            proj, s_act, lat_in, proj.stride(0),
            LI=sh_local_inter, LAT=lat_dim, BLOCK=BLOCK, num_warps=4, **_MATH,
        )
    return s_act, lat_in


@triton.jit
def _silu_mul_replicated_pair_kernel(
    loc_ptr, peer_ptr, sact_ptr,
    sloc, speer, LI: tl.constexpr, BLOCK: tl.constexpr,
):
    r = tl.program_id(0).to(tl.int64)
    blk = tl.program_id(1).to(tl.int64)
    n_li: tl.constexpr = (LI + BLOCK - 1) // BLOCK
    if blk < n_li:
        c = blk * BLOCK + tl.arange(0, BLOCK)
        m = c < LI
        g = tl.load(loc_ptr + r * sloc + c, mask=m, other=0.0).to(tl.float32)
        u = tl.load(loc_ptr + r * sloc + LI + c, mask=m, other=0.0)
        sg = (g * libdevice.div_rn(1.0, 1.0 + libdevice.exp(-g))).to(tl.float16)
        tl.store(sact_ptr + r * (2 * LI) + c, (sg.to(tl.float32) * u.to(tl.float32)).to(tl.float16), mask=m)
    else:
        c = (blk - n_li) * BLOCK + tl.arange(0, BLOCK)
        m = c < LI
        g = tl.load(peer_ptr + r * speer + c, mask=m, other=0.0).to(tl.float32)
        u = tl.load(peer_ptr + r * speer + LI + c, mask=m, other=0.0)
        sg = (g * libdevice.div_rn(1.0, 1.0 + libdevice.exp(-g))).to(tl.float16)
        tl.store(sact_ptr + r * (2 * LI) + LI + c, (sg.to(tl.float32) * u.to(tl.float32)).to(tl.float16), mask=m)


def silu_mul_replicated_pair_fp16(gu_loc: torch.Tensor, gu_peer: torch.Tensor) -> torch.Tensor:
    """Fused SwiGLU for disjoint [g_loc, u_loc] and [g_peer, u_peer] -> [act_loc, act_peer]."""
    R = gu_loc.shape[0]
    li = gu_loc.shape[1] // 2
    dev = gu_loc.device
    s_act = torch.empty((R, 2 * li), dtype=torch.float16, device=dev)
    BLOCK = 256 if R <= 48 else 512
    grid_x = 2 * triton.cdiv(li, BLOCK)
    with torch.cuda.device(dev):
        _silu_mul_replicated_pair_kernel[(R, grid_x)](
            gu_loc, gu_peer, s_act, gu_loc.stride(0), gu_peer.stride(0),
            LI=li, BLOCK=BLOCK, num_warps=4, **_MATH,
        )
    return s_act


def ihc_fused_step(
    sub_x: torch.Tensor,
    w_post: torch.Tensor,
    streams_in: torch.Tensor,
    post_prev: torch.Tensor,
    next_fn: torch.Tensor,
    next_base: torch.Tensor,
    next_scale: torch.Tensor,
    w_next_pre: torch.Tensor,
    rms_eps: float,
    hc_eps: float,
    magnitude: float,
    *,
    out: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
    part_buf: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Single-pass FP32 post-sublayer RMSNorm + iHC add + next iHC pre-mix + RMSNorm -> (streams_out, post_next, x_next_fp16)."""
    R, H, D = streams_in.shape
    ext = _mla_ext()
    if (
        ext is not None
        and hasattr(ext, "hy4_ihc_fused_step")
        and H == 4
        and D == 3072
        and sub_x.dtype in (torch.bfloat16, torch.float16)
        and w_post.dtype == w_next_pre.dtype
        and w_post.dtype in (torch.bfloat16, torch.float32)
    ):
        if out is None:
            streams_out = torch.empty_like(streams_in)
            post_next = torch.empty_like(post_prev)
            x_next = torch.empty((R, D), dtype=torch.float16, device=streams_in.device)
        else:
            streams_out, post_next, x_next = out
        if 1 <= R <= 48 and part_buf is not None and hasattr(ext, "hy4_ihc_fused_step_decode"):
            ext.hy4_ihc_fused_step_decode(
                sub_x, w_post, streams_in, post_prev,
                next_fn, next_base, next_scale, w_next_pre,
                streams_out, post_next, x_next, part_buf,
                float(rms_eps), float(hc_eps), float(magnitude),
            )
        else:
            ext.hy4_ihc_fused_step(
                sub_x, w_post, streams_in, post_prev,
                next_fn, next_base, next_scale, w_next_pre,
                streams_out, post_next, x_next,
                float(rms_eps), float(hc_eps), float(magnitude),
            )
        return streams_out, post_next, x_next

    s_next = ihc_norm_apply_add_fp32(sub_x, w_post, streams_in, post_prev, rms_eps)
    p_next, x_next = ihc_pre_norm(s_next, next_fn, next_base, next_scale, w_next_pre, rms_eps, hc_eps, magnitude)
    if out is not None:
        out[0].copy_(s_next)
        out[1].copy_(p_next)
        out[2].copy_(x_next)
        return out
    return s_next, p_next, x_next


@triton.jit
def _engram_hash_unpack_norm_kernel(
    ng_ptr, lt_ptr, mult_ptr, primes_ptr, offsets_ptr,
    codes_ptr, scales_ptr, w_ptr, out_ptr,
    sc_row, ss_row, sw_h,
    VLEN: tl.constexpr, PAD_ID: tl.constexpr,
    LOCAL_START: tl.constexpr, HEADS_PER_NG: tl.constexpr,
    H_L: tl.constexpr, D: tl.constexpr, BLOCK: tl.constexpr, eps,
):
    idx = tl.program_id(0).to(tl.int64)  # t * H_L + h
    t = idx // H_L
    h = idx % H_L
    id0 = tl.load(ng_ptr + t * 3 + 0)
    id1 = tl.load(ng_ptr + t * 3 + 1)
    id2 = tl.load(ng_ptr + t * 3 + 2)
    s0 = tl.where((id0 >= 0) & (id0 < VLEN), id0, PAD_ID)
    s1 = tl.where((id1 >= 0) & (id1 < VLEN), id1, PAD_ID)
    s2 = tl.where((id2 >= 0) & (id2 < VLEN), id2, PAD_ID)
    c0 = tl.load(lt_ptr + s0) * tl.load(mult_ptr + 0)
    c1 = tl.load(lt_ptr + s1) * tl.load(mult_ptr + 1)
    c2 = tl.load(lt_ptr + s2) * tl.load(mult_ptr + 2)
    h2 = c0 ^ c1
    h3 = h2 ^ c2
    gh = LOCAL_START + h
    hv = tl.where(gh >= HEADS_PER_NG, h3, h2)
    prime = tl.load(primes_ptr + h)
    rem = hv % prime
    rem = tl.where(rem < 0, rem + prime, rem)
    row = rem + tl.load(offsets_ptr + h)

    offs = tl.arange(0, BLOCK)
    m = offs < D
    c = tl.load(codes_ptr + row * sc_row + offs, mask=m, other=0.0).to(tl.bfloat16)
    sc = tl.load(scales_ptr + row * ss_row).to(tl.bfloat16)
    x = (c.to(tl.float32) * sc.to(tl.float32)).to(tl.bfloat16).to(tl.float32)
    ms = tl.sum(x * x, axis=0) / D
    inv = libdevice.rsqrt(ms + eps)
    w = tl.load(w_ptr + h * sw_h + offs, mask=m, other=0.0).to(tl.float32)
    tl.store(out_ptr + idx * D + offs, (x * inv * w).to(tl.bfloat16), mask=m)


def engram_hash_unpack_norm_bf16(
    ngram_ids: torch.Tensor,
    lookup_table: torch.Tensor,
    multipliers: torch.Tensor,
    local_primes: torch.Tensor,
    local_offsets: torch.Tensor,
    table_mem: torch.Tensor,
    head_norm: torch.Tensor,
    *,
    local_start: int,
    heads_per_ngram: int,
    pad_id: int,
) -> torch.Tensor:
    """Single-kernel Engram hash + direct VRAM/UVA table gather + FP8 unpack + RMSNorm -> (T, H_L*D) BF16."""
    t_len = ngram_ids.shape[0]
    local_heads, d = head_norm.shape
    codes = table_mem[:, :d].view(torch.float8_e4m3fn)
    scales = table_mem.view(torch.bfloat16)[:, d // 2]
    out = torch.empty((t_len * local_heads, d), dtype=torch.bfloat16, device=ngram_ids.device)
    BLOCK = triton.next_power_of_2(d)
    with torch.cuda.device(ngram_ids.device):
        _engram_hash_unpack_norm_kernel[(t_len * local_heads,)](
            ngram_ids, lookup_table, multipliers, local_primes, local_offsets,
            codes, scales, head_norm, out,
            codes.stride(0), scales.stride(0), head_norm.stride(0),
            VLEN=int(lookup_table.shape[0]), PAD_ID=int(pad_id),
            LOCAL_START=int(local_start), HEADS_PER_NG=int(heads_per_ngram),
            H_L=local_heads, D=d, BLOCK=BLOCK, eps=_BF16_EPS,
            num_warps=2, **_MATH,
        )
    return out.view(t_len, local_heads * d)


@triton.jit
def _update_idx_tail_rope_kernel(
    tail_ptr, rope_ptr, row_ptr, pos_ptr, wmask_ptr,
    T, IS_3D: tl.constexpr, TAIL_SLOTS: tl.constexpr,
):
    t = tl.program_id(0).to(tl.int64)
    if t < T:
        if tl.load(wmask_ptr + t) != 0:
            row = tl.load(row_ptr + t).to(tl.int64)
            slot = tl.load(pos_ptr + t).to(tl.int64) % TAIL_SLOTS
            dst = tail_ptr + (row * TAIL_SLOTS + slot) * 3
            if IS_3D:
                tl.store(dst + 0, tl.load(rope_ptr + t * 3 + 0))
                tl.store(dst + 1, tl.load(rope_ptr + t * 3 + 1))
                tl.store(dst + 2, tl.load(rope_ptr + t * 3 + 2))
            else:
                v = tl.load(rope_ptr + t)
                tl.store(dst + 0, v)
                tl.store(dst + 1, v)
                tl.store(dst + 2, v)


def update_idx_tail_rope(
    idx_tail_rope: torch.Tensor,
    rope_pos: torch.Tensor,
    safe_row: torch.Tensor,
    safe_pos: torch.Tensor,
    write_mask_i8: torch.Tensor,
) -> None:
    """Race-free masked write of 3D or 1D rotary positions into per-request idx_tail_rope ring."""
    T = safe_pos.shape[0]
    tail_slots = idx_tail_rope.shape[1]
    with torch.cuda.device(idx_tail_rope.device):
        _update_idx_tail_rope_kernel[(T,)](
            idx_tail_rope, rope_pos, safe_row, safe_pos, write_mask_i8,
            T, IS_3D=(rope_pos.ndim == 2), TAIL_SLOTS=tail_slots, num_warps=1,
        )
