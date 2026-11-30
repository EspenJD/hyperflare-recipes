# SPDX-License-Identifier: Apache-2.0
"""Hy4-flash patch uploads, image feature arena, newline injection, and feature publication."""

from __future__ import annotations

from dataclasses import dataclass
import torch

from ignition.components.vision_delivery import PreparedFeaturePublication
from ignition.components.vision_state import VisionState

from .config import IMAGE_NEWLINE_TOKEN_ID, IMAGE_TOKEN_ID
from .vision import VisionMetadata

PATCH_CAPACITIES = (256, 1024, 4096, 16384)
MAX_PATCHES = max(PATCH_CAPACITIES)
FEATURES_PER_REQUEST = 16384
MAX_IMAGES = 8
PATCH_DIM = 768  # 3 * 16 * 16
POS_TABLE_SIZE = 16384  # 128 * 128


@dataclass(frozen=True)
class VisionInputs:
    vision_pixel_values: torch.Tensor
    vision_interpolation_indices: torch.Tensor
    vision_interpolation_weights: torch.Tensor
    vision_position_ids: torch.Tensor
    vision_cu_seqlens: torch.Tensor
    vision_num_patches: torch.Tensor
    vision_slot: torch.Tensor
    vision_generation: torch.Tensor
    vision_feature_offset: torch.Tensor

    @classmethod
    def allocate(cls, device: torch.device) -> "VisionInputs":
        def zeros(shape, dtype):
            return torch.zeros(shape, dtype=dtype, device=device)

        return cls(
            zeros((MAX_PATCHES, PATCH_DIM), torch.float32),
            zeros((MAX_PATCHES, 4), torch.int64),
            zeros((MAX_PATCHES, 4), torch.float32),
            zeros((MAX_PATCHES, 2), torch.int64),
            zeros(2, torch.int32),
            zeros(1, torch.int32),
            torch.full((1,), -1, dtype=torch.int32, device=device),
            zeros(1, torch.int64),
            zeros(1, torch.int32),
        )

    def buffers(self) -> dict[str, torch.Tensor]:
        return {name: getattr(self, name) for name in self.__dataclass_fields__}


class Hy4VisionState(VisionState):
    """VisionState that also injects `vit.perceive.image_newline` at `IMAGE_NEWLINE_TOKEN_ID`."""

    def __init__(
        self,
        inputs,
        prefill,
        requests,
        *,
        image_newline: torch.Tensor,
        image_token: int = IMAGE_TOKEN_ID,
        newline_token: int = IMAGE_NEWLINE_TOKEN_ID,
        features: int = FEATURES_PER_REQUEST,
        hidden: int = 3072,
        image_slots: int | None = None,
    ):
        super().__init__(
            inputs,
            prefill,
            requests,
            image_token=image_token,
            features=features,
            hidden=hidden,
            image_slots=image_slots,
        )
        if image_newline.dtype != torch.bfloat16:
            raise TypeError(f"Hy4 image_newline must be bfloat16, got {image_newline.dtype}")
        self.image_newline = image_newline
        self.newline_token = newline_token

    def inject(self, metadata, embedding: torch.Tensor) -> None:
        super().inject(metadata, embedding)
        is_nl = (metadata.token_ids == self.newline_token)[:, None]
        embedding.copy_(torch.where(is_nl, self.image_newline.unsqueeze(0).to(embedding.dtype), embedding))


class PreparedHy4VisionGeneration:
    """Validate/sanitize uploaded Hy4 patches, run `PreparedHy4Vision`, and publish features."""

    def __init__(self, encoder, inputs: VisionInputs, state: Hy4VisionState, completion, frame, sequence):
        self.encoder = encoder
        self.inputs = inputs
        self.state = state
        self.publish = PreparedFeaturePublication(state, inputs, completion, frame, sequence)

    def __call__(self):
        return self.forward()

    def forward(self):
        e, i, s = self.encoder, self.inputs, self.state
        r, capacity = s.requests, e.capacity
        slot = i.vision_slot.long().clamp(0, r.capacity - 1)
        count, offset = i.vision_num_patches, i.vision_feature_offset
        features = count // 4
        current = (i.vision_slot >= 0) & (i.vision_slot < r.capacity)
        current &= (i.vision_generation > 0) & (i.vision_generation == r.generation[slot]) & (r.status[slot] == 1)
        valid = current & (count > 0) & (count <= capacity) & (count % 4 == 0)
        same_epoch = s.generation[slot] == i.vision_generation
        valid &= (offset >= 0) & (offset.long() + features.long() <= s.arena.shape[1])
        valid &= offset == torch.where(same_epoch, s.count[slot], 0)
        valid &= (i.vision_cu_seqlens[0] == 0) & (i.vision_cu_seqlens[1] == count)
        valid &= (s.feature_slot >= 0) & (s.feature_slot < s.arena.shape[0])

        live = torch.arange(capacity, device=count.device) < count
        pixels = i.vision_pixel_values[:capacity]
        indices = i.vision_interpolation_indices[:capacity]
        weights = i.vision_interpolation_weights[:capacity]
        positions = i.vision_position_ids[:capacity]

        valid &= (~live[:, None] | torch.isfinite(pixels)).all()
        valid &= (~live[:, None] | ((indices >= 0) & (indices < POS_TABLE_SIZE))).all()
        valid &= (~live[:, None] | ((weights >= 0.0) & (weights <= 1.0))).all()
        valid &= (~live[:, None] | ((positions >= 0) & (positions < MAX_PATCHES))).all()

        errors = (~valid).to(torch.int32)
        meta = VisionMetadata(
            torch.where(valid & live[:, None], indices, 0),
            torch.where(valid & live[:, None], weights, 0.0),
            torch.where(valid & live[:, None], positions, 0),
            torch.where(valid, i.vision_cu_seqlens, 0),
            torch.where(valid, count, 0),
        )
        output = e(torch.where(valid & live[:, None], pixels, 0.0), meta)
        live_features = meta.num_patches // 4
        feature_live = torch.arange(capacity // 4, device=count.device) < live_features
        finite = (~feature_live[:, None] | torch.isfinite(output)).all()
        errors = errors | (~finite).to(torch.int32) * 64
        self.publish(output, live_features, errors)
        return output, errors
