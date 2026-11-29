# SPDX-License-Identifier: Apache-2.0
"""Full 42-layer Hy4-flash EXL3 decoder with 4-stream iHC, Engram, and FP32 lm_head."""

from __future__ import annotations

from dataclasses import dataclass
import torch
import torch.nn.functional as F

from ignition.components.collectives import PreparedAllGather, PreparedAllReduce
from ignition.components.sampling import PreparedSampling
from ignition.components.state import gather_rows
from hyperflare_recipes.components.embedding import PreparedEmbedding
from hyperflare_recipes.components.resume import PreparedResumeState

from .attention import PreparedAttention
from .config import ModelConfig
from .engram import PreparedEngram, build_ngram_windows, commit_engram_history
from .moe import (
    EXL3CoopScratch,
    PreparedDenseMLP,
    PreparedEXL3MoE,
    rms_norm_fp16_out,
    rms_norm_fp32_out,
)
from .weights import ModelWeights


def ihc_mix(
    streams: torch.Tensor,
    fn: torch.Tensor,
    base: torch.Tensor,
    scale: torch.Tensor,
    rms_eps: float,
    hc_eps: float,
    magnitude: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """4-stream iHC pre/post mix (FP32 exact).
    streams: (T, H, D) FP32 -> (post (T, H) FP32, collapsed (T, D) FP32).
    """
    h = streams.shape[1]
    flat = streams.flatten(1)  # (T, H * D) FP32
    inv = torch.rsqrt(flat.square().mean(dim=-1, keepdim=True) + rms_eps)
    mixes = F.linear(flat, fn) * inv  # (T, 2H) FP32
    pre_l, post_l = mixes.split(h, dim=-1)
    pre = torch.sigmoid(pre_l * scale[0] + base[:h]) + hc_eps
    post = magnitude * torch.sigmoid(post_l * scale[1] + base[h:]) + hc_eps
    collapsed = (pre.unsqueeze(-1) * streams).sum(dim=1)
    return post, collapsed


def ihc_apply(streams: torch.Tensor, y: torch.Tensor, post: torch.Tensor) -> torch.Tensor:
    """streams += post (x) y (FP32)."""
    return streams + post.unsqueeze(-1) * y.float().unsqueeze(1)


def hyper_head_collapse(
    streams: torch.Tensor,
    fn: torch.Tensor,
    base: torch.Tensor,
    scale: torch.Tensor,
    rms_eps: float,
    hc_eps: float,
) -> torch.Tensor:
    """Final learned 4-stream collapse before model.norm (FP32)."""
    flat = streams.flatten(1)
    inv = torch.rsqrt(flat.square().mean(dim=-1, keepdim=True) + rms_eps)
    mixes = F.linear(flat * inv, fn)
    pre = torch.sigmoid(mixes * scale + base) + hc_eps
    return (pre.unsqueeze(-1) * streams).sum(dim=1)


@dataclass(frozen=True)
class Scratch:
    activations: torch.Tensor
    hidden: torch.Tensor
    local_logits: torch.Tensor
    logits: torch.Tensor

    @classmethod
    def allocate(cls, tokens: int, rows: int, config: ModelConfig, *, shard, device):
        local_vocab = config.vocabulary_partition(shard)[2]
        return cls(
            activations=torch.zeros((tokens, config.hidden), dtype=torch.bfloat16, device=device),
            hidden=torch.zeros((rows, config.hidden), dtype=torch.bfloat16, device=device),
            local_logits=torch.zeros((rows, local_vocab), dtype=torch.float32, device=device),
            logits=torch.zeros((rows, config.vocab_size), dtype=torch.float32, device=device),
        )


class FP32VocabularyHead:
    """Exact FP32 lm_head projection (enable_lm_head_fp32=true) with TP2 FP32 all-gather."""

    def __init__(
        self,
        weight_fp16: torch.Tensor,
        local_logits: torch.Tensor,
        logits: torch.Tensor,
        *,
        runtime=None,
        coordinator=None,
        session=None,
        name: str,
    ):
        self.weight = weight_fp16  # (local_vocab, hidden) FP16
        self.local_logits = local_logits
        self.logits = logits
        self.sharded = runtime is not None and runtime.world_size > 1
        self.gather = PreparedAllGather(
            local_logits,
            logits,
            runtime=runtime,
            coordinator=coordinator,
            session=session,
            name=f"{name}.gather",
        )
        self.gather.functional(session=session)

    def __call__(self, hidden: torch.Tensor) -> torch.Tensor:
        local = F.linear(hidden.float(), self.weight.float())
        if self.sharded:
            gathered = self.gather(local)
            self.logits.copy_(gathered[:, : self.logits.shape[1]])
            return self.logits
        self.logits.copy_(local)
        return self.logits


class PreparedLayer:
    """One Hy4-flash transformer layer (optional Engram + iHC + MLA + iHC + Dense/EXL3-MoE)."""

    def __init__(
        self,
        layer: dict,
        weights: ModelWeights,
        tokens: int,
        pool,
        coop_scratch: EXL3CoopScratch,
        *,
        mode: str,
        runtime=None,
        engram_gather_runtime=None,
        coordinator=None,
        session=None,
        name: str,
    ):
        c = weights.config
        i = layer["index"]
        self.index = i
        self.rms_eps = c.rms_norm_eps
        self.hc_eps = c.hc_eps
        self.hc_mag = c.hc_magnitude
        self.hc_attn_fn = layer["hc_attn_fn"]
        self.hc_attn_base = layer["hc_attn_base"]
        self.hc_attn_scale = layer["hc_attn_scale"]
        self.hc_mlp_fn = layer["hc_mlp_fn"]
        self.hc_mlp_base = layer["hc_mlp_base"]
        self.hc_mlp_scale = layer["hc_mlp_scale"]
        self.input_layernorm = layer["input_layernorm"]
        self.post_attention_layernorm = layer["post_attention_layernorm"]

        self.engram = None
        if i in weights.engrams:
            self.engram = PreparedEngram(
                weights.engrams[i],
                c,
                tokens,
                gather_runtime=engram_gather_runtime,
                coordinator=coordinator,
                session=session,
                name=f"{name}.engram",
            )

        self.self_attn = PreparedAttention(
            layer,
            c,
            tokens,
            pool,
            mode=mode,
            runtime=runtime,
            coordinator=coordinator,
            session=session,
            name=f"{name}.attn",
        )

        if layer["is_dense_mlp"]:
            self.mlp = PreparedDenseMLP(
                layer,
                c,
                tokens,
                runtime=runtime,
                coordinator=coordinator,
                session=session,
                name=f"{name}.mlp",
            )
        else:
            self.mlp = PreparedEXL3MoE(
                layer,
                c,
                tokens,
                coop_scratch,
                runtime=runtime,
                coordinator=coordinator,
                session=session,
                name=f"{name}.mlp",
            )

    def __call__(self, streams: torch.Tensor, metadata, ngram_ids: torch.Tensor) -> torch.Tensor:
        if self.engram is not None:
            streams = self.engram(streams, ngram_ids)

        # Attention site
        post_a, coll_a = ihc_mix(
            streams, self.hc_attn_fn, self.hc_attn_base, self.hc_attn_scale,
            self.rms_eps, self.hc_eps, self.hc_mag,
        )
        x_a = rms_norm_fp16_out(coll_a, self.input_layernorm, self.rms_eps)
        y_a = self.self_attn(x_a, metadata)
        streams = ihc_apply(streams, y_a, post_a)

        # MLP site
        post_m, coll_m = ihc_mix(
            streams, self.hc_mlp_fn, self.hc_mlp_base, self.hc_mlp_scale,
            self.rms_eps, self.hc_eps, self.hc_mag,
        )
        x_m = rms_norm_fp16_out(coll_m, self.post_attention_layernorm, self.rms_eps)
        y_m = self.mlp(x_m)
        streams = ihc_apply(streams, y_m, post_m)
        return streams


class PreparedDecoder:
    """Full Hy4-flash decoder matching PreparedGeneration contract."""

    def __init__(
        self,
        weights: ModelWeights,
        scratch: Scratch,
        metadata,
        pool,
        coop_scratch: EXL3CoopScratch,
        *,
        mode: str,
        runtime=None,
        vocabulary_runtime=None,
        engram_gather_runtime=None,
        coordinator=None,
        session=None,
        name: str,
    ):
        self.weights = weights
        self.config = weights.config
        self.scratch = scratch
        self.pool = pool
        self.mode = mode
        self.auxiliary = None
        tokens = scratch.activations.shape[0]

        self.embedding = PreparedEmbedding(
            weights.embedding,
            metadata.token_ids,
            scratch.activations,
            session=session,
            name=f"{name}.embed",
            num_rows=metadata.live_counts[:1],
        ).functional(session=session, dynamic_inputs=True)

        self.layers = tuple(
            PreparedLayer(
                layer,
                weights,
                tokens,
                pool,
                coop_scratch,
                mode=mode,
                runtime=runtime,
                engram_gather_runtime=engram_gather_runtime,
                coordinator=coordinator,
                session=session,
                name=f"{name}.layer{layer['index']}",
            )
            for layer in weights.layers
        )

        self.head = FP32VocabularyHead(
            weights.head,
            scratch.local_logits,
            scratch.logits,
            runtime=vocabulary_runtime,
            coordinator=coordinator,
            session=session,
            name=f"{name}.head",
        )

    def release_outputs(self) -> None:
        pass

    def __call__(self, metadata):
        c = self.config
        # Build (T, 3) n-gram history windows BEFORE updating engram_history
        ngram_ids = build_ngram_windows(
            metadata.token_ids,
            metadata,
            self.pool.engram_history,
            mode=self.mode,
            pad_id=c.engram_pad_id,
        )

        emb = self.embedding(token_ids=metadata.token_ids, num_rows=metadata.live_counts[:1])
        # Expand to 4 FP32 streams: (T, 4, 3072)
        streams = emb.float().unsqueeze(1).expand(-1, c.hc_mult, -1).contiguous()

        for layer in self.layers:
            streams = layer(streams, metadata, ngram_ids)

        # Persist Engram 2-token history for next step
        commit_engram_history(
            metadata.token_ids,
            metadata,
            self.pool.engram_history,
            mode=self.mode,
            pad_id=c.engram_pad_id,
        )

        # Collapse streams -> model.norm -> sample rows -> FP32 lm_head
        collapsed = hyper_head_collapse(
            streams,
            self.weights.hc_head_fn,
            self.weights.hc_head_base,
            self.weights.hc_head_scale,
            c.rms_norm_eps,
            c.hc_eps,
        )
        normed = rms_norm_fp32_out(collapsed, self.weights.norm, c.rms_norm_eps)
        sampled_f32 = normed.index_select(0, metadata.sample_indices.to(torch.int64))
        hidden_bf16 = sampled_f32.to(torch.bfloat16)
        self.scratch.hidden.copy_(hidden_bf16)
        logits = self.head(sampled_f32)
        return self.scratch.hidden, logits, None, None


class Hy4Resume:
    """Sample from cached normalized hidden state using FP32 lm_head."""

    def __init__(
        self,
        weights: ModelWeights,
        requests,
        pool,
        inputs,
        records,
        frame,
        sequence,
        *,
        rows: int,
        runtime=None,
        vocabulary_runtime=None,
        coordinator=None,
        session=None,
        name: str,
    ):
        device = pool.backing.device
        self.state = PreparedResumeState(
            requests,
            pool.last_hidden,
            inputs.row_slot_ids[:rows],
            inputs.row_generations[:rows],
            inputs.live_rows,
            world_size=weights.shard.world_size,
            state_rows=inputs.request_state_rows,
        )
        self.validation = PreparedAllReduce(
            self.state.validation_input,
            self.state.validation_sum,
            runtime=runtime,
            coordinator=coordinator,
            session=session,
            name=f"{name}.validation",
        )
        local_vocab = weights.head.shape[0]
        self.local_logits = torch.zeros((rows, local_vocab), dtype=torch.float32, device=device)
        self.logits = torch.zeros((rows, requests.vocab_size), dtype=torch.float32, device=device)
        self.head = FP32VocabularyHead(
            weights.head,
            self.local_logits,
            self.logits,
            runtime=vocabulary_runtime,
            coordinator=coordinator,
            session=session,
            name=f"{name}.head",
        )
        args = (
            requests,
            inputs.row_slot_ids[:rows],
            inputs.row_generations[:rows],
            inputs.live_rows,
            records,
            frame,
            sequence,
        )
        self.completion = PreparedSampling(self.logits, *args)
        self.completion.prepare()
        self.completion.prepare_broadcast(
            runtime=vocabulary_runtime,
            session=session,
            coordinator=coordinator,
            name=f"{name}.sampling",
        )
        self.completion.functional(session=session)
        self.validation.functional(session=session)
        self.state.functional()

    def __call__(self):
        validation, present = self.state.validate()
        totals = self.validation(validation)
        hidden = self.state.gather(totals, present=present)
        logits = self.head(hidden)
        self.completion.run(logits)
