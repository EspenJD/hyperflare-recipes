# SPDX-License-Identifier: Apache-2.0
"""Paged indexed-MLA KV cache and continuation state for Hy4-flash."""

from __future__ import annotations

from dataclasses import dataclass
import torch

from hyperflare_recipes.components.paged_state import PagedStateStorage
from ignition.components.state import StateLayout

from .config import ModelConfig, PAGE_TOKENS


def page_specs(config: ModelConfig):
    """Per-page buffers for the 12 indexed DSA-MLA layers (~2.16 MiB/page)."""
    group_records = PAGE_TOKENS // config.index_ratio
    for i in config.indexed_layers:
        yield f"layer{i}.ckv", (PAGE_TOKENS * config.kv_lora_rank * 2,)
        yield f"layer{i}.kpe", (PAGE_TOKENS * config.qk_rope_head_dim * 2,)
        yield f"layer{i}.k_idx", (PAGE_TOKENS * config.index_head_dim * 2,)
        yield f"layer{i}.k_pool", (group_records * config.index_head_dim * 2,)


def page_bytes(config: ModelConfig) -> int:
    return sum(shape[0] for _, shape in page_specs(config))


def continuation_layout(config: ModelConfig) -> StateLayout:
    """Per-request state: 30 sliding rings + 12 indexed partial pages + Engram 2-token history."""
    regions = []
    w = config.sliding_window
    for i in config.sliding_layers:
        regions.append((f"layer{i}.win_ckv", (w, config.kv_lora_rank), torch.float16))
        regions.append((f"layer{i}.win_kpe", (w, config.qk_rope_head_dim), torch.float16))
    for name, shape in page_specs(config):
        regions.append((name, shape, torch.uint8))
    regions.extend((
        ("last_hidden", (config.hidden,), torch.bfloat16),
        ("consumed_tokens", (1,), torch.int64),
        ("engram_history", (config.engram_max_ngram - 1,), torch.int64),
    ))
    if config.has_dfly:
        regions.extend((
            ("dfly_snaps", (config.dfly_num_layers, config.index_candidate_topk), torch.int32),
            ("dfly_valid", (1,), torch.int32),
        ))
    return StateLayout.from_specs(regions)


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
        **kwargs,
    ) -> "ContinuationPool":
        backing = PagedStateStorage.allocate(
            continuation_layout(config),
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

    def indexed_planes(self, layer: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return (ckv, kpe, k_idx, k_pool) paged tensors for an indexed layer."""
        c = self.config
        g = PAGE_TOKENS // c.index_ratio
        ckv = self.pages[f"layer{layer}.ckv"].view(torch.float16).view(-1, PAGE_TOKENS, c.kv_lora_rank)
        kpe = self.pages[f"layer{layer}.kpe"].view(torch.float16).view(-1, PAGE_TOKENS, c.qk_rope_head_dim)
        k_idx = self.pages[f"layer{layer}.k_idx"].view(torch.float16).view(-1, PAGE_TOKENS, c.index_head_dim)
        k_pool = self.pages[f"layer{layer}.k_pool"].view(torch.float16).view(-1, g, c.index_head_dim)
        return ckv, kpe, k_idx, k_pool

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
