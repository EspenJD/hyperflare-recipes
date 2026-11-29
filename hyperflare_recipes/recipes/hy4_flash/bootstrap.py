# SPDX-License-Identifier: Apache-2.0
"""Prepare a single- or multi-rank Hy4-flash EXL3 Q1 graph catalog for pure-Rust Helios."""

from __future__ import annotations

import contextlib
from dataclasses import dataclass, field
import hashlib
import json
from pathlib import Path

import torch

from ignition.components.capacity import (
    batch_capacities,
    prefill_capacities,
    request_capacity,
)
from ignition.components.completion import CompletionOutputs, VECTOR_TOKENS_FIELD
from ignition.components.sampling import AdmissionBuffers, DeviceRequestState
from ignition.components.state_transfer import StateCommands
from ignition.preparation.bootstrap import BasePreparationConfig
from ignition.preparation.capture import capture_forwards
from ignition.preparation.checkpoint import inspect_indexed_checkpoint
from ignition.preparation.collectives import (
    CollectivePreparation,
    create_all_gather_runtime,
    create_all_reduce_runtime,
    create_dma_all_reduce_runtime,
)
from ignition.preparation.disposable import storage_ranges
from ignition.preparation.execution import GraphSignature
from ignition.preparation.frontend import prepare_frontend
from ignition.preparation.host_memory import release_unused
from ignition.preparation.model import PreparedModel
from ignition.preparation.rank_group import minimum_across_ranks
from ignition.progress import phase
from ignition.preparation.scratch import ScratchArena
from ignition.preparation.tuning import RecordedPreparationSession, with_autotune_effort
from ignition.parameters import RecipeParameters

from hyperflare_recipes.components.paged_batch import BatchInputs, Metadata, PreparedBatch
from hyperflare_recipes.components.paged_generation import PreparedGeneration
from hyperflare_recipes.components.paged_maintenance import PreparedMaintenance
from hyperflare_recipes.components.parallel import TensorParallelShard
from hyperflare_recipes.fixtures.recurrent import register_benchmark_state

from .config import EOS_TOKEN_ID, ModelConfig, PAGE_TOKENS
from .contract import prepare as prepare_contract
from .decoder import Hy4Resume, PreparedDecoder, Scratch
from .moe import EXL3CoopScratch, _MOE_TILE
from .pool import ContinuationPool, continuation_layout, page_bytes
from .weights import ModelWeights


@dataclass(frozen=True)
class Hy4FlashParameters(RecipeParameters):
    """Preparation parameters for Hy4-flash EXL3 Q1."""


def _default_parameters() -> Hy4FlashParameters:
    return Hy4FlashParameters()


def annotated_hy4_chat_template(snapshot: Path) -> dict[str, str]:
    """Annotate Hy4 chat_template.jinja with Helios message-boundary marks."""
    raw = (snapshot / "chat_template.jinja").read_text(encoding="utf-8")
    if "{%- mark -%}" in raw or "{% mark %}" in raw:
        annotated = raw
    else:
        anchor = "{%- endfor %}\n{%- if add_generation_prompt %}"
        if anchor in raw:
            annotated = raw.replace(
                anchor,
                "{%- mark -%}{%- endfor %}\n{%- mark -%}{%- if add_generation_prompt %}",
                1,
            )
        else:
            annotated = raw.replace(
                "{%- if add_generation_prompt %}",
                "{%- mark -%}{%- if add_generation_prompt %}",
                1,
            )
    digest = hashlib.sha256(annotated.encode("utf-8")).hexdigest()
    return {"text": annotated, "sha256": digest}


@dataclass(frozen=True)
class PreparationConfig(BasePreparationConfig):
    parameters: Hy4FlashParameters = field(default_factory=_default_parameters)
    device: int = 0
    devices: tuple[int, ...] | None = None
    hosts: tuple[str, ...] | None = None
    minimum_pages: int = 8
    hub_cache: Path | None = None
    compile_decoder: bool = False
    host_engram_layers: tuple[int, ...] = (31,)

    def __post_init__(self):
        if not isinstance(self.parameters, Hy4FlashParameters):
            raise TypeError("Hy4-flash PreparationConfig requires Hy4FlashParameters")
        if self.devices is not None:
            if not isinstance(self.devices, tuple) or len(self.devices) not in (1, 2):
                raise ValueError("Hy4-flash EXL3 Q1 supports TP1 or TP2")
        request_capacity(self.max_active)
        if not PAGE_TOKENS <= self.context <= 262144 or self.context % PAGE_TOKENS:
            raise ValueError("Hy4-flash context must be 128-aligned in [128, 262144]")
        if not 128 <= self.prefill_chunk_size <= self.context or self.prefill_chunk_size % 128:
            raise ValueError("Hy4-flash prefill chunk must be 128-aligned and fit context")


@with_autotune_effort
@torch.no_grad()
def prepare_rank(snapshot, config, *, rank=0, group=None, progress=None, core_storage=None):
    from .recipe import RECIPE

    snapshot = Path(snapshot).resolve()
    shard = TensorParallelShard(rank, 1 if config.devices is None else len(config.devices))
    if (shard.world_size > 1) != (group is not None):
        raise ValueError("Hy4-flash TP2 preparation requires an established control group")
    device_id = config.device if config.devices is None else config.devices[rank]
    device = torch.device("cuda", device_id)
    torch.cuda.set_device(device)

    with phase(progress, "Inspect checkpoint"):
        manifest = inspect_indexed_checkpoint(snapshot)
        model_cfg = ModelConfig.load(snapshot)

    transient = contextlib.ExitStack()
    if core_storage is not None:
        transient.enter_context(core_storage.transient())

    with phase(progress, "Load Hy4-flash EXL3 weights", total=model_cfg.num_layers) as stage:
        weights = ModelWeights.load(
            snapshot,
            device,
            shard=shard,
            core_storage=core_storage,
            host_engram_layers=config.host_engram_layers,
            progress=stage,
        )

    effective_context = config.context
    layout = continuation_layout(model_cfg)
    snapshots = max(1, config.snapshot_budget_bytes // layout.row_bytes)
    slots = request_capacity(config.max_active)
    blocks = effective_context // PAGE_TOKENS
    tokens = max(config.prefill_chunk_size, slots)
    state_rows = slots + snapshots
    prep_pages = config.prefill_chunk_size // PAGE_TOKENS + 2 * slots
    pages = max(prep_pages, config.minimum_pages)
    initial_pages = prep_pages if core_storage is not None else pages
    bytes_per_page = page_bytes(model_cfg)
    total_memory = minimum_across_ranks(torch.cuda.mem_get_info(device)[1], group)

    with phase(progress, "Allocate model state"):
        pool = ContinuationPool.for_model(
            model_cfg,
            state_rows + 1,
            initial_pages,
            device,
            storage=core_storage,
            maximum_pages=max(pages, total_memory // bytes_per_page),
            maximum_rows=max(state_rows + 1, total_memory // layout.row_bytes),
            backed_slots=min(state_rows + 1, 1 + 2 * slots) if core_storage is not None else None,
        )
        vocabulary = model_cfg.vocab_size
        requests = DeviceRequestState.allocate(device, vocab_size=vocabulary, capacity=slots)
        inputs = BatchInputs.allocate(tokens, blocks, device, capacity=slots)
        admission = AdmissionBuffers.allocate(device, vocab_size=vocabulary, capacity=slots)
        commands = StateCommands.allocate(device, capacity=slots)
        frame = torch.zeros(1, dtype=torch.int32, device=device)
        sequence = torch.zeros(1, dtype=torch.int64, device=device)
        completion = CompletionOutputs.allocate(
            (2, slots, VECTOR_TOKENS_FIELD + 1), device=device
        )

        i0, i1 = model_cfg.moe_intermediate_range(shard)
        coop_scratch = EXL3CoopScratch(
            max_bsz=max(_MOE_TILE, slots),
            topk=model_cfg.num_experts_per_tok,
            hi=model_cfg.routed_hidden,
            local_inter=i1 - i0,
            device=device,
        )

        coordinator = CollectivePreparation(group) if group is not None else None
        ipc = None if core_storage is None else core_storage.peer_storage
        collective = prefill_collective = vocabulary_collective = engram_collective = None
        local_vocab = model_cfg.vocabulary_partition(shard)[2]

        if group is not None:
            collective = create_all_reduce_runtime(
                group, device, max_tokens=tokens, hidden_size=model_cfg.hidden, ipc=ipc
            )
            prefill_collective = create_dma_all_reduce_runtime(
                group,
                device,
                max_tokens=config.prefill_chunk_size,
                hidden_size=model_cfg.hidden,
                ipc=ipc,
            )
            vocabulary_collective = create_all_gather_runtime(
                group,
                device,
                max_rows=slots,
                columns=local_vocab * shard.world_size * 2,
                ipc=ipc,
            )
            engram_collective = create_all_gather_runtime(
                group,
                device,
                max_rows=tokens,
                columns=model_cfg.engram_num_heads * model_cfg.engram_head_dim,
                ipc=ipc,
            )

        identity = hashlib.sha256(
            json.dumps(
                {
                    "architecture": "HYV4FlashForConditionalGeneration",
                    "config": model_cfg.text,
                    "headers": [s.header_sha256 for s in manifest.shards],
                    "world_size": shard.world_size,
                    "contract": "hy4_flash.exl3.v1",
                },
                sort_keys=True,
            ).encode()
        ).hexdigest()

        session = RecordedPreparationSession(
            compile_workers=config.compile_workers,
            autotune_effort=config.autotune_effort,
            lock_gpu_clocks=config.lock_gpu_clocks,
            tuning_replica=config.tuning_replica,
            device=device,
            checkpoint=identity,
            workload_schema="hy4_flash",
            numerical_policy="default",
            coordinator=coordinator,
            headroom_bytes=config.headroom_bytes,
            benchmark_storage=core_storage,
        )
        session.__enter__()
        register_benchmark_state(
            session,
            pool.reserved_backing,
            storage=pool.reserved_backing,
            restore=pool.clear_for_preparation,
        )
        arena = ScratchArena(device)
        session.register_scratch(arena)
        buffers = dict(
            inputs.buffers(),
            **commands.buffers(),
            **{name: getattr(admission, name) for name in admission.__dataclass_fields__},
            state_pool=pool.backing,
            memory_capacity=pool.memory_capacity,
            request_pending_token=requests.pending_token,
            sampling_grammar_mask=requests.grammar_mask,
            frame_index=frame,
            submission_sequence=sequence,
            **completion.buffers(),
        )

    forwards, signatures = {}, {}
    prefill_sizes = prefill_capacities(config.prefill_chunk_size)
    batch_sizes = batch_capacities(config.max_active)
    total_graphs = len(prefill_sizes) + 5 * len(batch_sizes)

    with phase(progress, "Construct graph catalog", total=total_graphs) as stage:
        def add(name, forward, kind, rows, tokens_count, fields):
            forwards[name] = forward
            signatures[name] = GraphSignature(kind, rows, tokens_count, tuple(fields), speculation_enabled=False)
            stage.update(advance=1)

        forward_inputs = (*inputs.buffers(), "sampling_grammar_mask")
        for kind, mode, sizes in (("prefill", "prefill", prefill_sizes), ("decode", "decode", tuple(reversed(batch_sizes)))):
            for capacity in sizes:
                rows = 1 if mode == "prefill" else capacity
                name = f"{kind}{capacity}"
                m = Metadata.allocate(capacity, rows, blocks, device)
                scratch = Scratch.allocate(capacity, rows, model_cfg, shard=shard, device=device)
                decoder = PreparedDecoder(
                    weights,
                    scratch,
                    m,
                    pool,
                    coop_scratch,
                    mode=mode,
                    runtime=prefill_collective if mode == "prefill" and capacity >= 1024 else collective,
                    vocabulary_runtime=vocabulary_collective,
                    engram_gather_runtime=engram_collective,
                    coordinator=coordinator,
                    session=session,
                    name=name,
                )
                batch = PreparedBatch(inputs, requests, m, mode=mode, shard=weights.shard, pool=pool)
                forward = PreparedGeneration(
                    decoder,
                    batch,
                    completion,
                    frame,
                    sequence,
                    runtime=collective,
                    coordinator=coordinator,
                    session=session,
                    name=f"{name}.generation",
                    workspace=arena,
                )
                add(name, forward, kind, rows, capacity if mode == "prefill" else 1, forward_inputs)

        row_inputs = ("request_state_rows", "row_slot_ids", "row_generations", "live_rows")
        for capacity in reversed(batch_sizes):
            name = f"resume{capacity}"
            forward = Hy4Resume(
                weights,
                requests,
                pool,
                inputs,
                completion,
                frame,
                sequence,
                rows=capacity,
                runtime=collective,
                vocabulary_runtime=vocabulary_collective,
                coordinator=coordinator,
                session=session,
                name=name,
            )
            add(name, forward, "resume", capacity, 1, (*row_inputs, "sampling_grammar_mask"))
            for mode in ("init", "restore", "snapshot"):
                mname = f"{mode}{capacity}"
                mforward = PreparedMaintenance(
                    mode,
                    requests,
                    pool,
                    commands,
                    inputs,
                    completion,
                    frame,
                    sequence,
                    runtime=collective,
                    coordinator=coordinator,
                    session=session,
                    name=mname,
                    capacity=capacity,
                    admission_buffers=admission,
                    draft_state=False,
                )
                fields = row_inputs if mode == "snapshot" else ("request_state_rows", *admission.__dataclass_fields__)
                add(mname, mforward, mode, capacity, 1, (*fields, "page_tables", *commands.buffers()))

    with phase(progress, "Prepare and tune kernels") as stage, transient:
        tuning = session.tune(show_progress=progress is not None and rank == 0, console=stage.console)

    arena.release_preparation()
    stream = torch.cuda.Stream(device=device)
    graph_pool = torch.cuda.graph_pool_handle() if core_storage is None else core_storage.graph_pool.id

    def materialize():
        if core_storage is not None:
            if pages > initial_pages:
                core_storage.grow("KV_PAGES", pages)
                pool.memory_capacity[1] = pages
        pool.clear_for_preparation()

    graphs, compiled = capture_forwards(
        forwards,
        signatures,
        session=session,
        device=device,
        stream=stream,
        pool=graph_pool,
        collective=collective,
        coordinator=coordinator,
        compile_decoder=False,
        progress=progress,
        cache_root=config.kernel_cache,
        retain_graphs=config.retain_graphs,
        materialize=materialize,
        warmup_storage=core_storage,
        compile_kinds=(),
    )
    session.freeze()
    pool.clear_for_preparation()
    coop_scratch.ctr.zero_()
    torch.cuda.synchronize(device)
    release_unused()
    if group is not None:
        torch.distributed.barrier(group=group)

    assets = {
        "tokenizer": {
            "path": str(snapshot / "tokenizer.json"),
            "sha256": hashlib.sha256((snapshot / "tokenizer.json").read_bytes()).hexdigest(),
        },
        "chat_template": annotated_hy4_chat_template(snapshot),
    }
    eos_ids = [EOS_TOKEN_ID]
    server_config = dict(
        identity=identity,
        model_id=snapshot.name,
        max_sequence_tokens=effective_context,
        prefill_chunk_size=config.prefill_chunk_size,
        pages=pages,
        state_rows=state_rows,
        snapshots=snapshots,
        page_tokens=PAGE_TOKENS,
        frontend=prepare_frontend(snapshot, eos_token_ids=eos_ids),
        sampling_defaults=RECIPE.sampling_defaults.as_dict(),
        assets=assets,
        model_contract=prepare_contract(signatures, buffers, pool, config=model_cfg),
    )

    free, total = torch.cuda.mem_get_info(device)
    memory = dict(
        rank=rank,
        world_size=shard.world_size,
        device=device_id,
        weights_bytes=weights.allocated_bytes,
        mapped_host_bytes=weights.mapped_host_bytes,
        offloaded_bytes=0,
        continuation_bytes=pool.backing.nbytes,
        state_rows=state_rows,
        preparation_state_rows=int(pool.memory_capacity[0].item()),
        preparation_state_bytes=int(pool.memory_capacity[0].item()) * layout.row_bytes,
        pages=pages,
        page_bytes=bytes_per_page,
        page_tokens=PAGE_TOKENS,
        kv_bytes=pages * bytes_per_page,
        completion_output_bytes=completion.nbytes,
        operator_scratch_bytes=arena.nbytes,
        graphs=len(graphs),
        prefill_capacities=prefill_sizes,
        free_device_bytes=free,
        total_device_bytes=total,
        headroom_bytes=config.headroom_bytes,
        tuning=tuning,
        compiled_decoder=False,
    )
    seen = set()
    close_resources = []
    for res in (engram_collective, vocabulary_collective, prefill_collective, collective):
        if res is not None and id(res) not in seen:
            seen.add(id(res))
            close_resources.append(res)

    return PreparedModel(
        rebuild_weights={},
        device=device_id,
        graphs=graphs,
        buffers=buffers,
        signatures=signatures,
        max_active=config.max_active,
        session=session,
        server_config=server_config,
        memory_report=memory,
        close_resources=tuple(close_resources),
        export_zero_ranges=(
            *storage_ranges([arena.tensor, coop_scratch.ctr, coop_scratch.had_g, coop_scratch.had_u,
                             coop_scratch.gu_g, coop_scratch.gu_u, coop_scratch.act_out,
                             coop_scratch.d_out, coop_scratch.out]),
            *completion.zero_ranges(),
        ),
        resources=(
            weights,
            pool,
            coop_scratch,
            requests,
            inputs,
            admission,
            commands,
            arena,
            forwards,
            compiled,
            stream,
            graph_pool,
            session,
            coordinator,
            collective,
            prefill_collective,
            vocabulary_collective,
            engram_collective,
        ),
    )


def prepare(snapshot, config, *, progress=None, core_storage):
    return prepare_rank(snapshot, config, rank=0, group=None, progress=progress, core_storage=core_storage)
