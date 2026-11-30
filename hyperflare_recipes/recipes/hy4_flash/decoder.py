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
from .config import IMAGE_NEWLINE_TOKEN_ID, IMAGE_TOKEN_ID, ModelConfig, PAGE_TOKENS
from .engram import PreparedEngram, build_ngram_windows, commit_engram_history
from .moe import (
    EXL3CoopScratch,
    PreparedDenseMLP,
    PreparedEXL3MoE,
)
from .triton_ops import (
    hyper_head_collapse_norm,
    ihc_apply_add,
    ihc_norm_apply_add_fp32,
    ihc_pre_norm,
    update_idx_tail_rope,
)
from .weights import ModelWeights


@dataclass(frozen=True)
class StepMeta:
    """Hoisted per-step attention indexing computed once per forward pass (saves ~450 tiny ops/step)."""
    pos: torch.Tensor
    live: torch.Tensor
    live_i8: torch.Tensor
    safe_pos: torch.Tensor
    safe_row: torch.Tensor
    pf_write_live: torch.Tensor | None
    idx_write_live_i8: torch.Tensor
    valid_page: torch.Tensor
    valid_kpool: torch.Tensor
    safe_page: torch.Tensor
    g_in_page: torch.Tensor
    g_start_pos: torch.Tensor
    own_g: torch.Tensor
    own_g_i32: torch.Tensor
    req_i32: torch.Tensor
    rope_pos: torch.Tensor
    g_start_rope_pos: torch.Tensor

    @classmethod
    def build(cls, metadata, config: ModelConfig, mode: str, pool=None) -> "StepMeta":
        from .pool import IDX_TAIL_SLOTS

        pos = metadata.positions.to(torch.int64)
        live = pos >= 0
        live_i8 = live.to(torch.int8)
        safe_pos = torch.where(live, pos, 0)
        req_idx = metadata.requests.to(torch.int64)
        req_state = metadata.state_rows.to(torch.int64).index_select(0, req_idx)
        safe_row = torch.where(live, req_state, 0)
        req_end = metadata.starts.to(torch.int64).index_select(0, req_idx) + metadata.lengths.to(torch.int64).index_select(0, req_idx)
        pf_write_live = None
        if mode == "prefill":
            pf_write_live = live & (pos >= (req_end - config.sliding_window))
        idx_write_live_i8 = (live & (pos >= (req_end - IDX_TAIL_SLOTS))).to(torch.int8)

        r = config.index_ratio
        tok_bt = metadata.token_page_table
        max_pages = tok_bt.shape[1]
        p_idx = (safe_pos // PAGE_TOKENS).clamp(0, max_pages - 1)
        phys_page = tok_bt.gather(1, p_idx.view(-1, 1)).squeeze(1).to(torch.int64)
        valid_page = live & (phys_page >= 0)
        valid_kpool = valid_page & ((safe_pos % r) == (r - 1))
        safe_page = torch.where(valid_page, phys_page, 0)
        off_in_page = torch.where(valid_page, safe_pos % PAGE_TOKENS, 0)
        g_in_page = off_in_page // r
        own_g = safe_pos // r
        own_g_i32 = torch.where(live, own_g, 0).clamp(0, max_pages * (PAGE_TOKENS // r)).to(torch.int32)
        req_i32 = metadata.requests.to(torch.int32)
        g_start_pos = own_g * r

        rp = getattr(metadata, "rotary_positions", None)
        tail_rope = pool.idx_tail_rope if pool is not None else None
        if rp is not None and rp.ndim == 2 and rp.shape[1] == 3:
            rope_pos = torch.where(live[:, None], rp.to(torch.int64), 0).contiguous()
            if tail_rope is not None:
                prev_slot = (safe_pos - (r - 1)).clamp_min(0) % IDX_TAIL_SLOTS
                prev_g = tail_rope[safe_row, prev_slot]
                t_ar = torch.arange(pos.shape[0], device=pos.device)
                in_chunk = t_ar >= (r - 1)
                g_start_rope_pos = torch.where(
                    in_chunk[:, None],
                    rope_pos[(t_ar - (r - 1)).clamp_min(0)],
                    prev_g,
                ).contiguous()
                update_idx_tail_rope(tail_rope, rope_pos, safe_row, safe_pos, idx_write_live_i8)
            else:
                g_start_rope_pos = g_start_pos
        elif rp is not None:
            rp1 = rp.view(-1).to(torch.int64)
            rope_pos = torch.where(live, rp1, 0).contiguous()
            if tail_rope is not None:
                prev_slot = (safe_pos - (r - 1)).clamp_min(0) % IDX_TAIL_SLOTS
                prev_g = tail_rope[safe_row, prev_slot]
                if mode == "verify":
                    t_ar = torch.arange(pos.shape[0], device=pos.device)
                    beg = metadata.query_start_loc.to(torch.int64).index_select(0, req_idx)
                    in_chunk = (t_ar - beg) >= (r - 1)
                    in_val = rope_pos[(t_ar - (r - 1)).clamp_min(0)][:, None].expand(-1, 3)
                    g_start_rope_pos = torch.where(in_chunk[:, None], in_val, prev_g).contiguous()
                else:
                    g_start_rope_pos = prev_g.contiguous()
                    update_idx_tail_rope(tail_rope, rope_pos, safe_row, safe_pos, idx_write_live_i8)
            else:
                delta = rope_pos - safe_pos
                g_start_rope_pos = (g_start_pos + delta).clamp_min(0)
        else:
            rope_pos = safe_pos
            g_start_rope_pos = g_start_pos

        return cls(
            pos=pos, live=live, live_i8=live_i8, safe_pos=safe_pos, safe_row=safe_row,
            pf_write_live=pf_write_live, idx_write_live_i8=idx_write_live_i8,
            valid_page=valid_page, valid_kpool=valid_kpool, safe_page=safe_page, g_in_page=g_in_page,
            g_start_pos=g_start_pos, own_g=own_g, own_g_i32=own_g_i32, req_i32=req_i32,
            rope_pos=rope_pos, g_start_rope_pos=g_start_rope_pos,
        )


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
        shared_reduce=None,
        shared_lat_reduce=None,
        shared_engram_gather=None,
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
                shared_gather=shared_engram_gather,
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
            shared_reduce=shared_reduce,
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
                shared_reduce=shared_reduce,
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
                shared_reduce=shared_lat_reduce,
                shared_full_reduce=shared_reduce,
                coordinator=coordinator,
                session=session,
                name=f"{name}.mlp",
            )

    def __call__(self, streams: torch.Tensor, metadata, ngram_ids: torch.Tensor, step_meta: StepMeta | None = None) -> torch.Tensor:
        if self.engram is not None:
            streams = self.engram(streams, ngram_ids)

        # Fused iHC pre-mix + RMSNorm -> Attention -> Fused post_proj_norm + iHC apply
        post_a, x_a = ihc_pre_norm(
            streams, self.hc_attn_fn, self.hc_attn_base, self.hc_attn_scale,
            self.input_layernorm, self.rms_eps, self.hc_eps, self.hc_mag,
        )
        raw_a = self.self_attn(x_a, metadata, step_meta, apply_post_norm=False)
        streams = ihc_norm_apply_add_fp32(raw_a, self.self_attn.post_proj_norm, streams, post_a, self.rms_eps)

        # Fused iHC pre-mix + RMSNorm -> MLP -> Fused post_norm + iHC apply
        post_m, x_m = ihc_pre_norm(
            streams, self.hc_mlp_fn, self.hc_mlp_base, self.hc_mlp_scale,
            self.post_attention_layernorm, self.rms_eps, self.hc_eps, self.hc_mag,
        )
        raw_m = self.mlp(x_m, live=(step_meta.live if step_meta is not None else None), apply_post_norm=False)
        streams = ihc_norm_apply_add_fp32(raw_m, self.mlp.post_norm, streams, post_m, self.rms_eps)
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
        vision_state=None,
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
        self.vision_state = vision_state if mode == "prefill" else None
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

        dev = weights.embedding.device
        shared_reduce = None
        shared_lat_reduce = None
        if runtime is not None and runtime.world_size > 1:
            r_src = torch.zeros((tokens, self.config.hidden), dtype=torch.bfloat16, device=dev)
            r_dst = torch.zeros((tokens, self.config.hidden), dtype=torch.bfloat16, device=dev)
            shared_reduce = PreparedAllReduce(
                r_src, r_dst, runtime=runtime, coordinator=coordinator, session=session, name=f"{name}.reduce"
            )
            shared_reduce.functional(session=session)
            if tokens > coop_scratch.max_bsz:
                l_src = torch.zeros((tokens, self.config.routed_hidden), dtype=torch.bfloat16, device=dev)
                l_dst = torch.zeros((tokens, self.config.routed_hidden), dtype=torch.bfloat16, device=dev)
                shared_lat_reduce = PreparedAllReduce(
                    l_src, l_dst, runtime=runtime, coordinator=coordinator, session=session, name=f"{name}.lat_reduce"
                )
                shared_lat_reduce.functional(session=session)
        shared_engram_gather = None
        if engram_gather_runtime is not None and engram_gather_runtime.world_size > 1 and weights.engrams:
            first_eng = next(iter(weights.engrams.values()))
            l_cols = first_eng.local_head_count * self.config.engram_head_dim
            f_cols = self.config.engram_num_heads * self.config.engram_head_dim
            e_src = torch.zeros((tokens, l_cols), dtype=torch.bfloat16, device=dev)
            e_dst = torch.zeros((tokens, f_cols), dtype=torch.bfloat16, device=dev)
            shared_engram_gather = PreparedAllGather(
                e_src, e_dst, runtime=engram_gather_runtime, coordinator=coordinator, session=session, name=f"{name}.engram_gather"
            )
            shared_engram_gather.functional(session=session)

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
                shared_reduce=shared_reduce,
                shared_lat_reduce=shared_lat_reduce,
                shared_engram_gather=shared_engram_gather,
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
        engram_tokens = (
            torch.where(metadata.token_ids == IMAGE_NEWLINE_TOKEN_ID, IMAGE_TOKEN_ID, metadata.token_ids)
            if self.vision_state is not None
            else metadata.token_ids
        )
        ngram_ids = build_ngram_windows(
            engram_tokens,
            metadata,
            self.pool.engram_history,
            mode=self.mode,
            pad_id=c.engram_pad_id,
            verify_width=self.verify_width,
        )

        emb = self.embedding(token_ids=metadata.token_ids, num_rows=metadata.live_counts[:1])
        if self.vision_state is not None:
            self.vision_state.inject(metadata, emb)
        streams = emb.float().unsqueeze(1).expand(-1, c.hc_mult, -1).contiguous()

        step_meta = StepMeta.build(metadata, c, self.mode, self.pool)
        for layer in self.layers:
            streams = layer(streams, metadata, ngram_ids, step_meta)

        if self.mode != "verify":
            commit_engram_history(
                engram_tokens,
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
