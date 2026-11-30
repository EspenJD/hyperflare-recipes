# SPDX-License-Identifier: Apache-2.0
"""Paged Q8-H32/INT8 indexed-MLA KV cache (~1.1-1.2M tokens) and continuation state for Hy4-flash."""

from __future__ import annotations

from dataclasses import dataclass
import torch

from hyperflare_recipes.components.paged_batch import ROTARY_OFFSET
from hyperflare_recipes.components.paged_state import PagedStateStorage
from ignition.components.state import StateLayout

from .config import ModelConfig, PAGE_TOKENS

IDX_TAIL_SLOTS = 16  # > (index_ratio - 1) + max_verify_width (3 + 6 = 9) => rollback-safe


def page_specs(config: ModelConfig):
    """Per-page buffers for the 12 indexed DSA-MLA layers (~0.99 MiB/page, 676 B/tok/layer)."""
    group_records = PAGE_TOKENS // config.index_ratio
    ckv_groups = config.kv_lora_rank // 32
    kpe_groups = config.qk_rope_head_dim // 32
    for i in config.indexed_layers:
        yield f"layer{i}.ckv_q", (PAGE_TOKENS * config.kv_lora_rank,)
        yield f"layer{i}.ckv_s", (PAGE_TOKENS * ckv_groups * 2,)
        yield f"layer{i}.kpe_q", (PAGE_TOKENS * config.qk_rope_head_dim,)
        yield f"layer{i}.kpe_s", (PAGE_TOKENS * kpe_groups * 2,)
        yield f"layer{i}.k_pool", (group_records * config.index_head_dim * 2,)


def page_bytes(config: ModelConfig) -> int:
    return sum(shape[0] for _, shape in page_specs(config))


def continuation_layout(config: ModelConfig, *, vision: bool = False) -> StateLayout:
    """Per-request state: 30 sliding rings + 12 idx_tail rings + 12 indexed partial pages + Engram history."""
    regions = []
    w = config.sliding_window
    for i in config.sliding_layers:
        regions.append((f"layer{i}.win_ckv", (w, config.kv_lora_rank), torch.float16))
        regions.append((f"layer{i}.win_kpe", (w, config.qk_rope_head_dim), torch.float16))
    for i in config.indexed_layers:
        regions.append((f"layer{i}.idx_tail", (IDX_TAIL_SLOTS, config.index_head_dim), torch.float16))
    for name, shape in page_specs(config):
        regions.append((name, shape, torch.uint8))
    regions.extend((
        ("last_hidden", (config.hidden,), torch.bfloat16),
        ("consumed_tokens", (1,), torch.int64),
        ("engram_history", (config.engram_max_ngram - 1,), torch.int64),
    ))
    if vision:
        regions.extend((
            ("idx_tail_rope", (IDX_TAIL_SLOTS, 3), torch.int64),
            (ROTARY_OFFSET, (1,), torch.int64),
        ))
    if config.has_dfly:
        regions.extend((
            ("dfly_snaps", (config.dfly_num_layers, config.index_candidate_topk), torch.int32),
            ("dfly_valid", (1,), torch.int32),
        ))
    return StateLayout.from_specs(regions, rotary_region=ROTARY_OFFSET if vision else None)


@dataclass(frozen=True)
class ContinuationPool(PagedStateStorage):
    config: ModelConfig

    @classmethod
    def for_model(
        cls,
        config: ModelConfig,
        slots: int,
        pages: int,
        device,
        *,
        vision: bool = False,
        **kwargs,
    ) -> "ContinuationPool":
        backing = PagedStateStorage.allocate(
            continuation_layout(config, vision=vision),
            page_specs(config),
            slots,
            pages,
            device,
            **kwargs,
        )
        return cls(
            backing.backing,
            backing.layout,
            backing.memory_capacity,
            backing.pages,
            backing.reserved_backing,
            config,
        )

    def indexed_planes(
        self, layer: int
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return (ckv_q, ckv_s, kpe_q, kpe_s, k_pool) paged tensors for an indexed layer."""
        c = self.config
        g = PAGE_TOKENS // c.index_ratio
        ckv_q = self.pages[f"layer{layer}.ckv_q"].view(torch.int8).view(-1, PAGE_TOKENS, c.kv_lora_rank)
        ckv_s = self.pages[f"layer{layer}.ckv_s"].view(torch.float16).view(-1, PAGE_TOKENS, c.kv_lora_rank // 32)
        kpe_q = self.pages[f"layer{layer}.kpe_q"].view(torch.int8).view(-1, PAGE_TOKENS, c.qk_rope_head_dim)
        kpe_s = self.pages[f"layer{layer}.kpe_s"].view(torch.float16).view(-1, PAGE_TOKENS, c.qk_rope_head_dim // 32)
        k_pool = self.pages[f"layer{layer}.k_pool"].view(torch.float16).view(-1, g, c.index_head_dim)
        return ckv_q, ckv_s, kpe_q, kpe_s, k_pool

    def idx_tail(self, layer: int) -> torch.Tensor:
        """Return per-state-row (IDX_TAIL_SLOTS, index_head_dim) FP16 token-key ring."""
        return self.reserved_region(f"layer{layer}.idx_tail")

    @property
    def idx_tail_rope(self) -> torch.Tensor | None:
        if not any(r.name == "idx_tail_rope" for r in self.layout.regions):
            return None
        return self.reserved_region("idx_tail_rope")

    def sliding_ring(self, layer: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Return per-state-row (win_ckv, win_kpe) ring tensors for a sliding layer."""
        return (
            self.reserved_region(f"layer{layer}.win_ckv"),
            self.reserved_region(f"layer{layer}.win_kpe"),
        )

    @property
    def engram_history(self) -> torch.Tensor:
        return self.reserved_region("engram_history")

    @property
    def dfly_snaps(self) -> torch.Tensor:
        return self.reserved_region("dfly_snaps")

    @property
    def dfly_valid(self) -> torch.Tensor:
        return self.reserved_region("dfly_valid")
