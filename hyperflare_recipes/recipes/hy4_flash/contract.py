# SPDX-License-Identifier: Apache-2.0
"""Serving contract and Hy4 frontend syntax declaration."""

from __future__ import annotations

from ignition.preparation import contract as c
from ignition.preparation import runtime_core_pb2 as p

from .config import IMAGE_TOKEN_ID, ModelConfig, PAGE_TOKENS
from .vision_state import FEATURES_PER_REQUEST, MAX_IMAGES, PATCH_CAPACITIES

ASSISTANT_MARKER = "<｜hy_start:opensource｜>assistant<｜hy_middle:opensource｜>"
MESSAGE_END_MARKER = "<｜hy_end:opensource｜>"


def frontend(*, vision: bool = False) -> dict:
    return dict(
        tools=dict(kind=p.HY_ARGUMENT_TAGS, wrapping_newlines=0, tag_separator=""),
        reasoning=dict(
            kind=p.HY_THINK,
            open="<think:opensource>",
            close="</think:opensource>",
            wrapping_newlines=0,
            terminal_markers=["<tool_calls:opensource>"],
        ),
        image_preparation=p.HY4_IMAGE_PREPARATION if vision else None,
        image_layout=p.HY4_IMAGE_LAYOUT if vision else None,
        position_dimensions=3 if vision else 0,
        rejected_tokens=[],
        assistant_marker=ASSISTANT_MARKER,
        message_end_markers=[MESSAGE_END_MARKER],
        prefix_boundary=c.prefix_boundary(["system"]),
        image_tokens=dict(feature_token=IMAGE_TOKEN_ID, span=None) if vision else None,
    )


FRONTEND = frontend(vision=False)


def prepare(
    signatures,
    buffers,
    pool,
    *,
    config: ModelConfig,
    drafting: bool = False,
    vision: bool = False,
    image_slots: int = 0,
):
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
    inputs = {
        kind: c.text_inputs(kind)
        for kind in {s.kind for s in signatures.values()}
        if kind != "vision"
    }
    if vision:
        inputs["vision"] = c.vision_inputs(
            {field for s in signatures.values() if s.kind == "vision" for field in s.inputs}
        )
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
    vision_caps = (
        dict(
            features_per_request=FEATURES_PER_REQUEST,
            max_images=MAX_IMAGES,
            patches_per_feature=4,
            patch_capacities=list(PATCH_CAPACITIES),
            feature_slots=image_slots,
        )
        if vision
        else None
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
        vision=vision_caps,
        frontend=frontend(vision=vision),
    )
