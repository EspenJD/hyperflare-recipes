# SPDX-License-Identifier: Apache-2.0
"""Configuration and TP2 sharding geometry for Hy4-flash EXL3 Q1."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np
import torch

from hyperflare_recipes.components.parallel import TensorParallelShard

PAGE_TOKENS = 128
EOS_TOKEN_ID = 120025
BOS_TOKEN_ID = 120000
ENGRAM_MASKED_IDS = (120002, 120120, 120124)
IMAGE_START_TOKEN_ID = 120118
IMAGE_END_TOKEN_ID = 120119
IMAGE_TOKEN_ID = 120120
IMAGE_NEWLINE_TOKEN_ID = 120121



@dataclass(frozen=True)
class VisionConfig:
    hidden_size: int = 1152
    num_layers: int = 27
    num_heads: int = 16
    intermediate_size: int = 4304
    eps: float = 1e-5
    patch_size: int = 16
    merge_size: int = 2
    max_image_size: int = 2048
    out_hidden_size: int = 3072
    image_token_id: int = IMAGE_TOKEN_ID
    image_newline_token_id: int = IMAGE_NEWLINE_TOKEN_ID
    image_start_token_id: int = IMAGE_START_TOKEN_ID
    image_end_token_id: int = IMAGE_END_TOKEN_ID

    @property
    def head_dim(self) -> int:
        return self.hidden_size // self.num_heads

    @property
    def position_side(self) -> int:
        return self.max_image_size // self.patch_size

@dataclass(frozen=True)
class ModelConfig:
    text: dict
    vocab_size: int
    hidden: int
    num_layers: int
    rms_norm_eps: float
    hc_mult: int
    hc_eps: float
    hc_magnitude: float
    dense_intermediate: int
    moe_intermediate: int
    routed_hidden: int
    num_experts: int
    num_experts_per_tok: int
    num_shared_experts: int
    routed_scaling_factor: float
    swiglu_limit: float
    q_lora_rank: int
    kv_lora_rank: int
    qk_nope_head_dim: int
    qk_rope_head_dim: int
    v_head_dim: int
    indexed_num_heads: int
    sliding_num_heads: int
    sliding_window: int
    layer_types: tuple[str, ...]
    mlp_layer_types: tuple[str, ...]
    rope_theta_indexed: float
    rope_theta_sliding: float
    index_ratio: int
    index_n_heads: int
    index_head_dim: int
    index_group_topk: int
    index_candidate_topk: int
    engram_layers: tuple[int, ...]
    engram_max_ngram: int
    engram_heads_per_ngram: int
    engram_head_dim: int
    engram_pad_id: int
    engram_seed: int
    engram_head_vocab_sizes: dict[int, tuple[int, ...]]
    max_position_embeddings: int
    dfly_num_layers: int = 0
    dfly_target_layers: tuple[int, ...] = ()
    dfly_mask_token_id: int = 120009
    dfly_intermediate_size: int = 9216
    vision: VisionConfig | None = None

    @classmethod
    def load(cls, snapshot: str | Path) -> "ModelConfig":
        raw = json.loads((Path(snapshot) / "config.json").read_text())
        t = raw.get("text_config", raw)
        num_layers = int(t["num_hidden_layers"])
        layer_types = tuple(t["layer_types"][:num_layers])
        mlp_types = tuple(t["mlp_layer_types"][:num_layers])
        engram_ids_1based = [int(x) for x in t.get("engram_layer_ids", ())]
        engram_layers = tuple(x - 1 for x in engram_ids_1based)
        max_ngram = int(t.get("engram_max_ngram_size", 3))
        heads_per_ngram = int(t.get("engram_n_head_per_ngram", 8))
        embed_per_ngram = int(t.get("engram_n_embed_per_ngram", 768))
        head_dim = embed_per_ngram // heads_per_ngram
        raw_hvs = t.get("engram_layer_head_vocab_sizes", {})
        hvs: dict[int, tuple[int, ...]] = {}
        for lid_1 in engram_ids_1based:
            nested = raw_hvs[str(lid_1)]
            flat = [int(p) for group in nested for p in group]
            hvs[lid_1 - 1] = tuple(flat)
        rope = t["rope_parameters"]
        return cls(
            text=t,
            vocab_size=int(t["vocab_size"]),
            hidden=int(t["hidden_size"]),
            num_layers=num_layers,
            rms_norm_eps=float(t["rms_norm_eps"]),
            hc_mult=int(t.get("hc_mult", 4)),
            hc_eps=float(t.get("hc_eps", 1e-6)),
            hc_magnitude=float(t.get("hc_magnitude", 2.0)),
            dense_intermediate=int(t["intermediate_size"]),
            moe_intermediate=int(t["moe_intermediate_size"]),
            routed_hidden=int(t.get("routed_expert_hidden_size", t["moe_intermediate_size"])),
            num_experts=int(t["n_routed_experts"]),
            num_experts_per_tok=int(t["num_experts_per_tok"]),
            num_shared_experts=int(t.get("n_shared_experts", 1)),
            routed_scaling_factor=float(t.get("routed_scaling_factor", 1.0)),
            swiglu_limit=float(t.get("swiglu_limit", 10.0)),
            q_lora_rank=int(t["q_lora_rank"]),
            kv_lora_rank=int(t["kv_lora_rank"]),
            qk_nope_head_dim=int(t["qk_nope_head_dim"]),
            qk_rope_head_dim=int(t["qk_rope_head_dim"]),
            v_head_dim=int(t["v_head_dim"]),
            indexed_num_heads=int(t["num_attention_heads"]),
            sliding_num_heads=int(t["swa_num_attention_heads"]),
            sliding_window=int(t["sliding_window"]),
            layer_types=layer_types,
            mlp_layer_types=mlp_types,
            rope_theta_indexed=float(rope["deepseek_sparse_attention"]["rope_theta"]),
            rope_theta_sliding=float(rope["sliding_attention"]["rope_theta"]),
            index_ratio=int(t["compressed_indexer_compress_ratio"]),
            index_n_heads=int(t["compressed_indexer_num_attention_heads"]),
            index_head_dim=int(t["compressed_indexer_head_dim"]),
            index_group_topk=int(t["compressed_indexer_group_topk"]),
            index_candidate_topk=int(t["compressed_indexer_candidate_topk"]),
            engram_layers=engram_layers,
            engram_max_ngram=max_ngram,
            engram_heads_per_ngram=heads_per_ngram,
            engram_head_dim=head_dim,
            engram_pad_id=int(t.get("engram_pad_id", 120002)),
            engram_seed=int(t.get("engram_seed", 0)),
            engram_head_vocab_sizes=hvs,
            max_position_embeddings=int(t.get("max_position_embeddings", 1048576)),
            dfly_num_layers=int(raw.get("dfly_num_hidden_layers", 0)),
            dfly_target_layers=tuple(int(x) for x in raw.get("dfly_target_kv_layers", ())),
            dfly_mask_token_id=int(raw.get("dfly_mask_token_id", 120009)),
            dfly_intermediate_size=9216,
            vision=(
                VisionConfig(
                    hidden_size=int(vc["hidden_size"]),
                    num_layers=int(vc["num_hidden_layers"]),
                    num_heads=int(vc["num_attention_heads"]),
                    intermediate_size=int(vc["intermediate_size"]),
                    eps=float(vc.get("rms_norm_eps", 1e-5)),
                    patch_size=int(vc["patch_size"]),
                    merge_size=int(vc["spatial_merge_size"]),
                    max_image_size=int(vc["max_image_size"]),
                    out_hidden_size=int(vc["out_hidden_size"]),
                    image_token_id=int(raw.get("image_token_id", IMAGE_TOKEN_ID)),
                    image_newline_token_id=int(raw.get("image_newline_token_id", IMAGE_NEWLINE_TOKEN_ID)),
                    image_start_token_id=int(raw.get("image_start_token_id", IMAGE_START_TOKEN_ID)),
                    image_end_token_id=int(raw.get("image_end_token_id", IMAGE_END_TOKEN_ID)),
                )
                if (vc := raw.get("vision_config")) is not None
                else None
            ),
        )

    @property
    def qk_head_dim(self) -> int:
        return self.qk_nope_head_dim + self.qk_rope_head_dim

    @property
    def engram_num_heads(self) -> int:
        return (self.engram_max_ngram - 1) * self.engram_heads_per_ngram

    def is_indexed(self, layer: int) -> bool:
        return self.layer_types[layer] == "deepseek_sparse_attention"

    def is_sliding(self, layer: int) -> bool:
        return self.layer_types[layer] == "sliding_attention"

    def is_dense_mlp(self, layer: int) -> bool:
        return self.mlp_layer_types[layer] == "dense"

    @property
    def indexed_layers(self) -> tuple[int, ...]:
        return tuple(i for i in range(self.num_layers) if self.is_indexed(i))

    @property
    def sliding_layers(self) -> tuple[int, ...]:
        return tuple(i for i in range(self.num_layers) if self.is_sliding(i))

    def num_heads(self, layer: int) -> int:
        return self.indexed_num_heads if self.is_indexed(layer) else self.sliding_num_heads

    def head_range(self, layer: int, shard: TensorParallelShard) -> tuple[int, int]:
        return shard.partition(self.num_heads(layer))

    def dense_intermediate_range(self, shard: TensorParallelShard) -> tuple[int, int]:
        return shard.partition(self.dense_intermediate, alignment=128)

    def moe_intermediate_range(self, shard: TensorParallelShard) -> tuple[int, int]:
        # EXL3 Hadamard rotation block is 128; 1536 / 2 = 768 = 6 * 128.
        return shard.partition(self.moe_intermediate, alignment=128)

    def shared_intermediate_range(self, shard: TensorParallelShard) -> tuple[int, int]:
        return shard.partition(self.moe_intermediate * self.num_shared_experts, alignment=128)

    def engram_head_range(self, shard: TensorParallelShard) -> tuple[int, int]:
        return shard.partition(self.engram_num_heads)

    def vocabulary_partition(self, shard: TensorParallelShard) -> tuple[int, int, int]:
        start, end = shard.partition(self.vocab_size, alignment=64)
        return start, end, end - start

    def engram_multipliers(self, layer: int, lookup_table: torch.Tensor) -> torch.Tensor:
        """Exact Hy4-flash odd multipliers (np default_rng(seed + 10007 * (layer + 1)))."""
        compressed_vocab = int(lookup_table.max().item()) + 1
        half_bound = max(1, np.iinfo(np.int64).max // compressed_vocab // 2)
        rng = np.random.default_rng(self.engram_seed + 10007 * (layer + 1))
        drawn = rng.integers(0, half_bound, size=self.engram_max_ngram, dtype=np.int64)
        return torch.tensor((drawn * 2 + 1).tolist(), dtype=torch.int64)

    def engram_head_offsets(self, layer: int) -> tuple[int, ...]:
        sizes = self.engram_head_vocab_sizes[layer]
        offsets = []
        acc = 0
        for s in sizes:
            offsets.append(acc)
            acc += s
        return tuple(offsets)

    @property
    def has_dfly(self) -> bool:
        return self.dfly_num_layers > 0 and len(self.dfly_target_layers) == self.dfly_num_layers

    def dfly_head_range(self, shard: TensorParallelShard) -> tuple[int, int]:
        return shard.partition(self.indexed_num_heads)

    def dfly_intermediate_range(self, shard: TensorParallelShard) -> tuple[int, int]:
        return shard.partition(self.dfly_intermediate_size, alignment=128)
