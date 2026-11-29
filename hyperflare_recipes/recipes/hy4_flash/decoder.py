# SPDX-License-Identifier: Apache-2.0
"""Full 42-layer Hy4-flash EXL3 decoder with fused Triton iHC, Engram, and FP32 lm_head."""

from __future__ import annotations

from dataclasses import dataclass
import torch
import torch.nn.functional as F

from hyperflare_recipes.components.collectives import PreparedAllGather, PreparedAllReduce, prepare_sampling_broadcast
from ignition.components.sampling import PreparedSampling
from hyperflare_recipes.components.embedding import PreparedEmbedding
from hyperflare_recipes.components.resume import PreparedResumeState

from .attention import PreparedAttention
from .config import ModelConfig
from .engram import PreparedEngram, build_ngram_windows, commit_engram_history
from .moe import (
    EXL3CoopScratch,
    PreparedDenseMLP,
    PreparedEXL3MoE,
)
from .triton_ops import (
    hyper_head_collapse_norm,
    ihc_apply_add,
    ihc_pre_norm,
)
from .weights import ModelWeights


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
        local = torch.mm(hidden.to(torch.float16), self.weight.t(), out_dtype=torch.float32)
        if self.sharded:
            return self.gather(local)
        return local


class PreparedLayer:
    """One Hy4-flash decoder layer: optional Engram -> fused iHC+Attention -> fused iHC+MLP."""

    def __init__(
        self,
        layer: dict,
        weights: ModelWeights,
        tokens: int,
        pool,
        coop_scratch: EXL3CoopScratch,
        *,
        mode: str,
        verify_width: int = 1,
        capture_snap: bool = False,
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
            verify_width=verify_width,
            capture_snap=capture_snap,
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

        # Fused iHC pre-mix + RMSNorm -> Attention -> Fused iHC apply
        post_a, x_a = ihc_pre_norm(
            streams, self.hc_attn_fn, self.hc_attn_base, self.hc_attn_scale,
            self.input_layernorm, self.rms_eps, self.hc_eps, self.hc_mag,
        )
        y_a = self.self_attn(x_a, metadata)
        streams = ihc_apply_add(streams, y_a, post_a)

        # Fused iHC pre-mix + RMSNorm -> MLP -> Fused iHC apply
        post_m, x_m = ihc_pre_norm(
            streams, self.hc_mlp_fn, self.hc_mlp_base, self.hc_mlp_scale,
            self.post_attention_layernorm, self.rms_eps, self.hc_eps, self.hc_mag,
        )
        y_m = self.mlp(x_m)
        streams = ihc_apply_add(streams, y_m, post_m)
        return streams


class PreparedDecoder:
    """Full Hy4-flash decoder matching PreparedGeneration & speculative verify contracts."""

    def __init__(
        self,
        weights: ModelWeights,
        scratch: Scratch,
        metadata,
        pool,
        coop_scratch: EXL3CoopScratch,
        *,
        mode: str,
        verify_width: int = 1,
        snap_layers: tuple[int, ...] = (),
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
        self.verify_width = verify_width
        self.snap_layers = tuple(snap_layers)
        self.auxiliary = None
        tokens = scratch.activations.shape[0]
        snap_set = set(self.snap_layers)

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
                verify_width=verify_width,
                capture_snap=(layer["index"] in snap_set),
                runtime=runtime,
                engram_gather_runtime=engram_gather_runtime,
                coordinator=coordinator,
                session=session,
                name=f"{name}.layer{layer['index']}",
            )
            for layer in weights.layers
        )
        self.layer_by_idx = {l.index: l for l in self.layers}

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
        ngram_ids = build_ngram_windows(
            metadata.token_ids,
            metadata,
            self.pool.engram_history,
            mode=self.mode,
            pad_id=c.engram_pad_id,
            verify_width=self.verify_width,
        )

        emb = self.embedding(token_ids=metadata.token_ids, num_rows=metadata.live_counts[:1])
        streams = emb.float().unsqueeze(1).expand(-1, c.hc_mult, -1).contiguous()

        for layer in self.layers:
            streams = layer(streams, metadata, ngram_ids)

        if self.mode != "verify":
            commit_engram_history(
                metadata.token_ids,
                metadata,
                self.pool.engram_history,
                mode=self.mode,
                pad_id=c.engram_pad_id,
            )

        # Fused HyperHead collapse + model.norm -> BF16
        normed_bf16 = hyper_head_collapse_norm(
            streams,
            self.weights.hc_head_fn,
            self.weights.hc_head_base,
            self.weights.hc_head_scale,
            self.weights.norm,
            c.rms_norm_eps,
            c.hc_eps,
        )
        sampled_bf16 = normed_bf16.index_select(0, metadata.sample_indices.to(torch.int64))
        self.scratch.hidden.copy_(sampled_bf16)
        logits = self.head(sampled_bf16)

        if self.snap_layers:
            # Persist accepted/endpoint DFly2 snapshots on decode & prefill so next speculative round starts warm
            if self.mode != "verify":
                snaps = torch.stack(
                    [self.layer_by_idx[i].self_attn.last_snap.index_select(0, metadata.sample_indices.to(torch.int64))
                     for i in self.snap_layers],
                    dim=1,
                )  # (rows, 5, 2048) int32
                live_req = metadata.lengths > 0
                safe_r = torch.where(live_req, metadata.state_rows.to(torch.int64), 0)
                cur_snaps = self.pool.dfly_snaps.index_select(0, safe_r)
                self.pool.dfly_snaps.index_copy_(
                    0, safe_r, torch.where(live_req.view(-1, 1, 1), snaps, cur_snaps)
                )
                cur_val = self.pool.dfly_valid.index_select(0, safe_r)
                self.pool.dfly_valid.index_copy_(
                    0, safe_r, torch.where(live_req.view(-1, 1), torch.ones_like(cur_val), cur_val)
                )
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
        prepare_sampling_broadcast(
            self.completion,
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
