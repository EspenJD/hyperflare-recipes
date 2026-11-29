# SPDX-License-Identifier: Apache-2.0
"""Serving contract and Hy4 frontend syntax declaration."""

from __future__ import annotations

from ignition.preparation import contract as c
from ignition.preparation import runtime_core_pb2 as p

from .config import ModelConfig, PAGE_TOKENS

ASSISTANT_MARKER = "<｜hy_start:opensource｜>assistant<｜hy_middle:opensource｜>"
MESSAGE_END_MARKER = "<｜hy_end:opensource｜>"

FRONTEND = dict(
    tools=dict(kind=p.HY_ARGUMENT_TAGS, wrapping_newlines=0, tag_separator=""),
    reasoning=dict(
        kind=p.HY_THINK,
        open="<think:opensource>",
        close="</think:opensource>",
        wrapping_newlines=0,
        terminal_markers=["<tool_calls:opensource>"],
    ),
    image_preparation=None,
    image_layout=None,
    position_dimensions=0,
    rejected_tokens=[],
    assistant_marker=ASSISTANT_MARKER,
    message_end_markers=[MESSAGE_END_MARKER],
    prefix_boundary=c.prefix_boundary(["system"]),
    image_tokens=None,
)


def prepare(signatures, buffers, pool, *, config: ModelConfig, drafting: bool = False):
    regions = []
    for name, tensor in pool.pages.items():
        tokens_per_record = config.index_ratio if name.endswith(".k_pool") else 1
        regions.append(
            c.history_region(
                buffers,
                f"cache.{name}",
                tensor,
                p.PAGED_LATENT,
                tokens_per_record=tokens_per_record,
            )
        )
    inputs = {kind: c.text_inputs(kind) for kind in {s.kind for s in signatures.values()}}
    continuation = c.state_view("state_pool", pool.layout.row_bytes)
    consumed = pool.layout.region("consumed_tokens")
    cursor = (
        dict(
            state=c.state_view("state_pool", pool.layout.row_bytes, offset=consumed.offset, nbytes=consumed.nbytes),
            lag_tokens=0,
        )
        if drafting
        else None
    )
    pending = c.state_view("request_pending_token", 8)
    graphs = c.graph_contracts(
        signatures,
        inputs,
        continuation=continuation,
        pending=pending,
        cursor=cursor,
    )
    return c.model_contract(
        vocabulary=config.vocab_size,
        input_vocabulary=config.vocab_size,
        page_tokens=PAGE_TOKENS,
        page_tables=[dict(buffer="page_tables", page_offset=0)],
        regions=[
            dict(
                kind=p.CONTINUATION_STATE,
                storage=continuation,
                tokens_per_record=1,
                window_tokens=0,
            ),
            *regions,
        ],
        graphs=graphs,
        frontend=FRONTEND,
    )
