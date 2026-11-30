# SPDX-License-Identifier: Apache-2.0
"""Captured Hy4-flash DFly2 speculative proposal, packed verification, and accepted state commit."""

from __future__ import annotations

from dataclasses import replace
import torch

from hyperflare_recipes.components.collectives import PreparedAllReduce
from ignition.components.state import gather_rows, save_hidden
from hyperflare_recipes.components.draft_sampling import PreparedDraftDistribution
from hyperflare_recipes.components.paged_batch import Metadata, prepare_batch, row_rotary_offsets
from hyperflare_recipes.components.parallel_draft import prepare_sampling_broadcasts
from hyperflare_recipes.components.speculation import (
    DRAFT_RNG_DOMAIN,
    PreparedSpeculativeCommit,
    PreparedSpeculativeDistributions,
    PreparedStochasticVerification,
    SpeculativeRngState,
)

from .decoder import PreparedDecoder, Scratch
from .dfly import PreparedDFly2
from .engram import commit_engram_history_speculative
from .triton_ops import ring_write_ckv_kpe, update_idx_tail_rope


class SpeculativeOwner:
    """Shared persistent speculative state across all (batch, width) captured rounds."""

    def __init__(
        self,
        *,
        weights,
        pool,
        coop_scratch,
        requests,
        inputs,
        completion,
        frame,
        sequence,
        blocks: int,
        runtime=None,
        vocabulary_runtime=None,
        engram_gather_runtime=None,
        coordinator=None,
        session=None,
    ):
        self.weights = weights
        self.pool = pool
        self.coop_scratch = coop_scratch
        self.requests = requests
        self.inputs = inputs
        self.completion = completion
        self.frame = frame
        self.sequence = sequence
        self.blocks = blocks
        self.runtime = runtime
        self.vocabulary_runtime = vocabulary_runtime
        self.engram_gather_runtime = engram_gather_runtime
        self.coordinator = coordinator
        self.session = session
        self.collectives = dict(
            runtime=runtime,
            vocabulary_runtime=vocabulary_runtime,
            coordinator=coordinator,
        )
        device = pool.backing.device
        cap = requests.capacity
        self.rng = SpeculativeRngState.allocate(device, capacity=cap)
        self.draft_generation = torch.zeros(cap, dtype=torch.int64, device=device)
        self.draft_offset = torch.zeros(cap, dtype=torch.int64, device=device)


class PreparedHy4SpeculativeRound:
    """One captured speculative decode round: DFly2 draft -> Target verify -> Lossless commit."""

    def __init__(self, owner: SpeculativeOwner, batch: int, width: int, name: str):
        self.owner = owner
        self.batch = batch
        self.width = width
        self.name = name
        o, b, w = owner, batch, width
        c = o.weights.config
        device = o.pool.backing.device

        self.validator = prepare_batch(
            o.inputs,
            o.requests,
            Metadata.allocate(b, b, o.blocks, device),
            mode="decode",
            shard=o.weights.shard,
            pool=o.pool,
            verification_width=w,
        )
        self.validation = PreparedAllReduce(
            self.validator.validation_input,
            self.validator.validation_sum,
            runtime=o.runtime,
            coordinator=o.coordinator,
            session=o.session,
            name=f"{name}.validation",
        )

        self.draft = (
            PreparedDFly2(
                o.weights,
                o.pool,
                b,
                w,
                runtime=o.runtime,
                vocabulary_runtime=o.vocabulary_runtime,
                coordinator=o.coordinator,
                session=o.session,
                name=f"{name}.dfly",
            )
            if w > 1
            else None
        )

        self.verify_meta = Metadata.allocate(b * w, b, o.blocks, device, samples=b * w)
        self.verify_scratch = Scratch.allocate(b * w, b * w, c, shard=o.weights.shard, device=device)
        self.decoder = PreparedDecoder(
            o.weights,
            self.verify_scratch,
            self.verify_meta,
            o.pool,
            o.coop_scratch,
            mode="verify",
            verify_width=w,
            snap_layers=c.dfly_target_layers,
            runtime=o.runtime,
            vocabulary_runtime=o.vocabulary_runtime,
            engram_gather_runtime=o.engram_gather_runtime,
            coordinator=o.coordinator,
            session=o.session,
            name=f"{name}.target",
        )
        self.sliding_layers = tuple(l for l in self.decoder.layers if not l.self_attn.is_indexed)
        self.snap_target_layers = tuple(self.decoder.layer_by_idx[i] for i in c.dfly_target_layers)

        # Placeholders only for Prepared* initialization
        self._candidates = torch.zeros((b, w), dtype=torch.int64, device=device)
        self._drafts = torch.zeros((b, max(1, w - 1)), dtype=torch.int64, device=device)[:, : w - 1]
        self._probabilities = torch.zeros((b, w - 1, o.requests.vocab_size), dtype=torch.float32, device=device)
        self._valid = torch.zeros((b, w - 1), dtype=torch.bool, device=device)
        self._seed = torch.zeros(b, dtype=torch.int64, device=device)
        self._offset = torch.zeros(b, dtype=torch.int64, device=device)
        self._sampled = torch.zeros(b, dtype=torch.int64, device=device)
        self.operations = None

    def prepare(self):
        if self.operations is not None:
            return
        o, b, w = self.owner, self.batch, self.width
        args = (o.requests, o.inputs.row_slot_ids[:b], o.inputs.row_generations[:b], o.inputs.live_rows)

        target = PreparedSpeculativeDistributions(
            self.decoder.scratch.logits.view(b, w, -1),
            *args,
            self._drafts,
        )
        proposals = tuple(
            PreparedDraftDistribution(
                self.draft.logits.view(b, 1, -1),
                *args,
                self._drafts,
                prefix_offset=i,
                seed=self._seed,
                offset=self._offset,
                sampled=self._sampled,
            )
            for i in range(w - 1)
        )
        target.prepare()
        for prop in proposals:
            prop.prepare()

        verify = PreparedStochasticVerification(
            self._probabilities,
            self._drafts,
            target.probabilities,
            *args,
            rng=o.rng,
            draft_valid=self._valid,
            target_valid=target.valid,
            token_limits=o.inputs.query_lengths[:b],
        )
        verify.prepare()
        prepare_sampling_broadcasts(
            proposals,
            verify,
            collectives=o.collectives,
            session=o.session,
            name=self.name,
        )
        commit = PreparedSpeculativeCommit(
            o.requests,
            verify.output,
            self._candidates,
            o.inputs.row_slot_ids[:b],
            o.inputs.row_generations[:b],
            o.inputs.live_rows,
            o.completion,
            o.frame,
            o.sequence,
            logits=self.decoder.scratch.logits.view(b, w, -1),
            rng=o.rng,
            token_limits=o.inputs.query_lengths[:b],
            draft_context_lag=0,
        )
        commit.prepare()
        self.operations = (target, proposals, verify, commit)
        self.validation.functional(session=o.session)
        self.validator.functional()
        for op in (target, *proposals, verify, commit):
            op.functional(session=o.session)
        self._candidates = self._drafts = self._probabilities = self._valid = None
        self._seed = self._offset = self._sampled = None

    def __call__(self):
        o, b, w = self.owner, self.batch, self.width
        c = o.weights.config
        target, proposals, verify, commit = self.operations
        device = o.inputs.token_ids.device

        validation, present = self.validator.validate()
        validated = self.validator.begin(self.validation(validation), present=present)
        slots = o.inputs.row_slot_ids[:b].long()
        safe = slots.clamp(0, o.requests.capacity - 1)
        active = validated.lengths > 0
        before = o.requests.consumed_tokens[safe]
        rotary_delta = row_rotary_offsets(validated)
        limits = torch.where(active, o.inputs.query_lengths[:b].clamp(1, w), 0)
        states = o.inputs.request_state_rows[safe, 0]
        pages = o.inputs.page_tables[safe]

        candidates = torch.zeros((b, w), dtype=torch.int64, device=device)
        drafts = torch.zeros((b, w - 1), dtype=torch.int64, device=device)
        probabilities = torch.zeros((b, w - 1, o.requests.vocab_size), dtype=torch.float32, device=device)
        valid = torch.zeros((b, w - 1), dtype=torch.bool, device=device)
        candidates[:, 0].copy_(o.requests.pending_token[safe])

        base_offset = torch.where(o.draft_generation[safe] == o.requests.generation[safe], o.draft_offset[safe], 0)
        seed = o.requests.seed.view(torch.int64)[safe] ^ DRAFT_RNG_DOMAIN

        if w > 1:
            safe_states = torch.where(active, states.to(torch.int64), 0)
            previous = torch.empty((b, c.hidden), dtype=torch.bfloat16, device=device)
            gather_rows(o.pool.last_hidden, safe_states, previous)
            snaps = o.pool.dfly_snaps.index_select(0, safe_states)  # (B, 5, 2048) int32
            dfly_ok = active & (o.pool.dfly_valid.index_select(0, safe_states).squeeze(-1) > 0) & (before > 0)

            rope_starts = before if rotary_delta is None else (before + rotary_delta)
            z = self.draft.block_forward(candidates[:, 0], previous, snaps, before, pages, dfly_ok, rope_starts=rope_starts)
            h_gu_all = self.draft.prepare_correction(z)
            for i, prop in enumerate(proposals):
                prev_tok = candidates[:, 0] if i == 0 else drafts[:, i - 1]
                proposing = dfly_ok & (i < limits - 1)
                d_logits = self.draft.correction_logits_fast(z[:, i + 1], h_gu_all[:, i], prev_tok)
                p_scratch = {
                    k: torch.empty(shape, dtype=dtype, device=device)
                    for k, (shape, dtype) in prop.layout.items()
                }
                sampled = torch.empty((b,), dtype=torch.int64, device=device)
                prop.run(
                    p_scratch,
                    d_logits.view(b, 1, -1),
                    candidates=drafts,
                    seed=seed,
                    offset=base_offset + 4 * i,
                    sampled=sampled,
                )
                drafts[:, i].copy_(sampled)
                probabilities[:, i].copy_(p_scratch["probabilities"][:, 0])
                valid[:, i].copy_(p_scratch["valid"][:, 0] & proposing)

            matches = active[None] & (slots[None] == torch.arange(o.requests.capacity, device=device)[:, None])
            base = torch.where(matches, base_offset[None], 0).sum(1)
            o.draft_offset.copy_(torch.where(matches.any(1), base + 4 * (w - 1), o.draft_offset))
            o.draft_generation.copy_(torch.where(matches.any(1), o.requests.generation, o.draft_generation))

        candidates[:, 1:].copy_(drafts)

        # Target verification over all B * W packed rows
        metadata = Metadata.pack(
            before,
            limits,
            states,
            pages,
            candidates,
            o.inputs.live_rows,
            token_capacity=b * w,
            sample_count=b * w,
            max_query_tokens=w,
        )
        if rotary_delta is not None:
            v_pos = metadata.positions.to(torch.int64)
            v_rope = torch.where(v_pos >= 0, v_pos + rotary_delta[metadata.requests.to(torch.int64)], -1)[:, None]
            metadata = replace(metadata, rotary_positions=v_rope)
        hidden, logits, _, _ = self.decoder(metadata)
        logits_bw = logits.view(b, w, -1)

        t_scratch = {k: torch.empty(shape, dtype=dtype, device=device) for k, (shape, dtype) in target.layout.items()}
        target.run(t_scratch, logits_bw, candidates=drafts)
        v_scratch = {k: torch.empty(shape, dtype=dtype, device=device) for k, (shape, dtype) in verify.layout.items()}
        acceptance = verify.run(
            v_scratch,
            probabilities,
            t_scratch["probabilities"],
            t_scratch["valid"],
            disjoint=True,
            drafts=drafts,
            draft_valid=valid,
        )
        committed = commit(logits_bw, acceptance=acceptance, inputs=candidates)
        counts = committed.emitted_count  # (B,) int32 in 0..W

        # 1. Commit ONLY accepted rows into all 30 sliding-window rings
        t_idx = torch.arange(b * w, device=device, dtype=torch.int64)
        req = metadata.requests.to(torch.int64)
        beg = metadata.query_start_loc.to(torch.int64).index_select(0, req)
        col = t_idx - beg
        pos = metadata.positions.to(torch.int64)
        live_acc = (pos >= 0) & (col < counts.to(torch.int64).index_select(0, req))
        req_state = metadata.state_rows.to(torch.int64).index_select(0, req)
        safe_row = torch.where(live_acc, req_state, 0)
        safe_pos = torch.where(live_acc, pos, 0)
        for sl_layer in self.sliding_layers:
            ckv, k_pe = sl_layer.self_attn.last_verify_kv
            win_ckv, win_kpe = o.pool.sliding_ring(sl_layer.index)
            ring_write_ckv_kpe(win_ckv, win_kpe, ckv, k_pe, safe_row, safe_pos, live_acc)
        if o.pool.idx_tail_rope is not None:
            v_rp = metadata.rotary_positions[:, 0].to(torch.int64) if metadata.rotary_positions is not None else safe_pos
            update_idx_tail_rope(o.pool.idx_tail_rope, torch.where(live_acc, v_rp, 0).contiguous(), safe_row, safe_pos, live_acc.to(torch.int8))

        # 2. Commit accepted Engram 2-token history
        commit_engram_history_speculative(
            candidates,
            counts,
            metadata.state_rows,
            before,
            o.pool.engram_history,
            pad_id=c.engram_pad_id,
        )

        # 3. Save accepted endpoint last_hidden & DFly2 snaps for next round
        rows_ar = torch.arange(b, device=device, dtype=torch.int64)
        acc_col = (counts - 1).clamp_min(0).to(torch.int64)
        selected_h = hidden.view(b, w, c.hidden)[rows_ar, acc_col]
        save_hidden(selected_h, o.pool.last_hidden, metadata.state_rows, counts > 0)

        acc_flat = metadata.sample_indices.view(b, w)[rows_ar, acc_col].to(torch.int64)
        acc_snaps = torch.stack(
            [tl.self_attn.last_snap.index_select(0, acc_flat) for tl in self.snap_target_layers],
            dim=1,
        )  # (B, 5, 2048) int32
        live_b = counts > 0
        safe_sb = torch.where(live_b, metadata.state_rows.to(torch.int64), 0)
        cur_snaps = o.pool.dfly_snaps.index_select(0, safe_sb)
        o.pool.dfly_snaps.index_copy_(0, safe_sb, torch.where(live_b.view(b, 1, 1), acc_snaps, cur_snaps))
        cur_val = o.pool.dfly_valid.index_select(0, safe_sb)
        o.pool.dfly_valid.index_copy_(0, safe_sb, torch.where(live_b.view(b, 1), torch.ones_like(cur_val), cur_val))
