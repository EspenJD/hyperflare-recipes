# SPDX-License-Identifier: Apache-2.0
"""Hy4-flash EXL3 Q1 HyperFlare recipe registration."""

from __future__ import annotations

from ignition.declaration import (
    Checkpoint,
    RankCosts,
    RankUsage,
    Recipe,
    SamplingDefaults,
    SamplingRange,
)
from ignition.parameters import SpeculationParameters, VisionParameters
from ignition.preparation.bootstrap import common_preparation_kwargs

from .bootstrap import Hy4FlashParameters

# ~0.99 MiB per 128-token Q8-H32/INT8 indexed page, ~20 MiB per continuation row, ~4 GiB graph overhead
_HY4_RANKS = {
    2: RankCosts(1_038_336, 20_971_520, 4 << 30),
}


def prepare(
    snapshot,
    plan,
    *,
    compile_forwards,
    kernel_cache,
    progress,
    retain_graphs=False,
    core_storage=None,
    ranks=None,
):
    from ignition.preparation.rank_group import prepare_group

    from .bootstrap import PreparationConfig, prepare as prepare_model, prepare_rank

    kwargs = common_preparation_kwargs(
        plan,
        compile_forwards=compile_forwards,
        kernel_cache=kernel_cache,
        retain_graphs=retain_graphs,
    )
    kwargs["compile_decoder"] = False
    config = PreparationConfig(
        **kwargs,
        devices=tuple(range(plan.world_size)) if ranks is None else (0,) * plan.world_size,
        hosts=None if ranks is None else ranks.hosts,
        minimum_pages=plan.minimum_pages,
        hub_cache=plan.hub_cache,
    )
    if plan.world_size == 1:
        return prepare_model(snapshot, config, progress=progress, core_storage=core_storage)
    return prepare_group(
        snapshot,
        config,
        prepare_rank,
        progress=progress,
        core_storage=core_storage,
        ranks=ranks,
        checkpoint=plan.checkpoint,
    )


def usage(prepared):
    report = prepared.memory_report
    return tuple(RankUsage(rank["pages"], rank["free_device_bytes"]) for rank in report.get("ranks", (report,)))


RECIPE = Recipe(
    name="hy4_flash",
    served_model_name="Hy4-flash-EXL3-5.66bpw",
    prepare=prepare,
    usage=usage,
    sampling_defaults=SamplingDefaults(
        temperature=0.6,
        top_p=0.95,
        top_k=20,
        min_p=0.0,
        presence_penalty=0.0,
        repetition_penalty=1.0,
        frequency_penalty=0.0,
        ranges={
            "temperature": SamplingRange(1e-6, 2.0),
            "top_p": SamplingRange(1e-4, 1.0),
            "top_k": SamplingRange(-1, 1000),
            "min_p": SamplingRange(0.0, 1.0),
            "repetition_penalty": SamplingRange(1.0, 2.0),
            "presence_penalty": SamplingRange(0.0, 2.0),
            "frequency_penalty": SamplingRange(0.0, 2.0),
        },
    ),
    checkpoints=(
        Checkpoint(
            alias="hy4-flash-exl3-q1",
            repository="EspenJD/Hy4-flash-EXL3-5.66bpw",
            revision="adb765eefb737fccc5a6ba0256424ca13e163aca",
            architecture="HYV4FlashForConditionalGeneration",
            stored_bytes=186_180_000_000,
            device_bytes=86_000_000_000,
            draft_bytes=1_700_000_000,
            ranks=_HY4_RANKS,
            plain_ranks=_HY4_RANKS,
        ),
    ),
    context=131072,
    page_tokens=128,
    ranks=_HY4_RANKS,
    plain_ranks=_HY4_RANKS,
    parameters=Hy4FlashParameters(
        max_concurrency=8,
        max_concurrency_limit=16,
        prefill_chunk=4096,
        speculation=SpeculationParameters(draft_tokens=5, max_draft_tokens=5, token_capacity=48),
        vision=VisionParameters(image_concurrency=2, separable_encoder=True),
    ),
    max_images=8,
    image_bytes=96 << 20,
)
