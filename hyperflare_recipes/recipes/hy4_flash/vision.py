# SPDX-License-Identifier: Apache-2.0
"""Lossless BF16 Hy4-flash vision tower (27-layer ViT + RMSNorm/MLP perceive merger)."""

from __future__ import annotations

from dataclasses import dataclass
import torch
import torch.nn.functional as F

from .config import VisionConfig


@dataclass(frozen=True)
class VisionMetadata:
    interpolation_indices: torch.Tensor
    interpolation_weights: torch.Tensor
    position_ids: torch.Tensor
    cu_seqlens: torch.Tensor
    num_patches: torch.Tensor


class _TorchFlashVarlenAttention:
    """CUDA-graph-safe PyTorch FlashAttention varlen for 16 x 72 ViT heads on SM120."""

    def __init__(self, capacity: int):
        self.capacity = capacity

    def __call__(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        cu_seqlens: torch.Tensor,
    ) -> torch.Tensor:
        from torch.nn.attention.varlen import varlen_attn_out

        output = torch.zeros_like(query)
        varlen_attn_out(
            output,
            query,
            key,
            value,
            cu_seqlens,
            cu_seqlens,
            self.capacity,
            self.capacity,
        )
        return output


class PreparedHy4Vision:
    """Static-shape captured Hy4 ViT + perceive merger (outputs capacity // 4 merged features)."""

    def __init__(self, weights, config: VisionConfig, capacity: int):
        if capacity <= 0 or capacity % 4:
            raise ValueError("Hy4 vision patch capacity must be positive and divisible by 4")
        self.weights = weights
        self.config = config
        self.capacity = capacity
        self.attention = _TorchFlashVarlenAttention(capacity)

    def __call__(self, pixels: torch.Tensor, metadata: VisionMetadata) -> torch.Tensor:
        w = self.weights
        c = self.config
        cap = self.capacity
        nh, hd = c.num_heads, c.head_dim

        # 1. Patch embedding (Conv2d k=16, s=16 == Linear(768 -> 1152)) + bilinear 128x128 pos embed
        hidden = F.linear(pixels.to(torch.bfloat16), w.patch_weight, w.patch_bias)
        pos = (
            w.pos_embed.index_select(0, metadata.interpolation_indices.reshape(-1))
            .view(cap, 4, c.hidden_size)
            .float()
            * metadata.interpolation_weights.unsqueeze(-1)
        ).sum(dim=1)
        hidden = hidden + pos.to(torch.bfloat16)

        # 2. 27 pre-LN bidirectional ViT blocks (LayerNorm eps=1e-5, fused QKV, FlashVarlen, exact GELU)
        cu = metadata.cu_seqlens
        for layer in w.layers:
            x = F.layer_norm(hidden, (c.hidden_size,), layer["ln1_w"], layer["ln1_b"], c.eps)
            qkv = F.linear(x, layer["qkv_w"], layer["qkv_b"]).view(cap, 3, nh, hd)
            q = qkv[:, 0].contiguous()
            k = qkv[:, 1].contiguous()
            v = qkv[:, 2].contiguous()
            o = self.attention(q, k, v, cu).reshape(cap, c.hidden_size)
            hidden = hidden + F.linear(o, layer["o_w"], layer["o_b"])

            x = F.layer_norm(hidden, (c.hidden_size,), layer["ln2_w"], layer["ln2_b"], c.eps)
            x = F.gelu(F.linear(x, layer["fc1_w"], layer["fc1_b"]))
            hidden = hidden + F.linear(x, layer["fc2_w"], layer["fc2_b"])

        # 3. Perceive merger: HYV4FlashRMSNorm -> 2x2 Linear(4608->4608) -> exact GELU -> Linear(4608->3072)
        # Patches arrive in 2x2 merge-block order so Conv2d(k=2, s=2) is exact static Linear(4608, 4608).
        xf = hidden.float()
        x = w.perceive_norm * (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + c.eps)).to(torch.bfloat16)
        x = F.gelu(F.linear(x.view(cap // 4, c.hidden_size * 4), w.perceive_fc1_w, w.perceive_fc1_b))
        out = F.linear(x, w.perceive_fc2_w, w.perceive_fc2_b)

        output_rows = torch.arange(cap // 4, device=pixels.device)
        out = torch.where((output_rows < metadata.num_patches // 4)[:, None], out, 0)
        return out
