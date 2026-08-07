"""Coordinate-aware global-to-native feature fusion."""

from __future__ import annotations

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from dermamap_acnefusion.models.contracts import (
    FeaturePyramid,
    GlobalFeatures,
    TensorContractError,
)
from dermamap_acnefusion.models.encoders import _group_count


class _FusionLevel(nn.Module):
    def __init__(
        self,
        local_channels: int,
        global_channels: int,
        output_channels: int,
    ) -> None:
        super().__init__()
        self.local_projection = nn.Conv2d(local_channels, output_channels, 1)
        self.global_projection = nn.Conv2d(global_channels, output_channels, 1)
        self.pooled_projection = nn.Linear(global_channels, output_channels)
        self.mix = nn.Sequential(
            nn.Conv2d(output_channels * 3, output_channels, 3, padding=1, bias=False),
            nn.GroupNorm(_group_count(output_channels), output_channels),
            nn.SiLU(),
        )

    @staticmethod
    def _sampling_grid(
        boxes: Tensor,
        *,
        height: int,
        width: int,
        dtype: torch.dtype,
    ) -> Tensor:
        # Pixel-centre samples in a tile, mapped into source-normalized coordinates.
        y = (torch.arange(height, device=boxes.device, dtype=dtype) + 0.5) / height
        x = (torch.arange(width, device=boxes.device, dtype=dtype) + 0.5) / width
        grid_y, grid_x = torch.meshgrid(y, x, indexing="ij")
        grid_x = grid_x.unsqueeze(0)
        grid_y = grid_y.unsqueeze(0)
        x0, y0, x1, y1 = boxes.to(dtype=dtype).unbind(dim=1)
        source_x = x0[:, None, None] + grid_x * (x1 - x0)[:, None, None]
        source_y = y0[:, None, None] + grid_y * (y1 - y0)[:, None, None]
        return torch.stack((source_x * 2 - 1, source_y * 2 - 1), dim=-1)

    def forward(
        self,
        local: Tensor,
        global_features: GlobalFeatures,
        source_index: Tensor,
        boxes: Tensor,
    ) -> Tensor:
        selected_spatial = global_features.spatial.index_select(0, source_index)
        selected_valid = global_features.valid.index_select(0, source_index)
        selected_spatial = selected_spatial * selected_valid.to(dtype=selected_spatial.dtype)
        selected_spatial = self.global_projection(selected_spatial)
        grid = self._sampling_grid(
            boxes,
            height=local.shape[-2],
            width=local.shape[-1],
            dtype=selected_spatial.dtype,
        )
        sampled_global = F.grid_sample(
            selected_spatial,
            grid,
            mode="bilinear",
            padding_mode="zeros",
            align_corners=False,
        )
        pooled = self.pooled_projection(global_features.pooled.index_select(0, source_index))[
            :, :, None, None
        ]
        pooled = pooled.expand(-1, -1, local.shape[-2], local.shape[-1])
        return self.mix(torch.cat((self.local_projection(local), sampled_global, pooled), dim=1))


class CrossScaleFusion(nn.Module):
    """Fuse source-coordinate global context into every native feature level."""

    def __init__(
        self,
        *,
        local_channels: tuple[int, int, int],
        global_channels: int,
        output_channels: int = 96,
    ) -> None:
        super().__init__()
        if len(local_channels) != 3:
            raise ValueError("local_channels must define strides 4, 8 and 16")
        if global_channels <= 0 or output_channels <= 0:
            raise ValueError("fusion channels must be positive")
        self.output_channels = output_channels
        self.s4 = _FusionLevel(local_channels[0], global_channels, output_channels)
        self.s8 = _FusionLevel(local_channels[1], global_channels, output_channels)
        self.s16 = _FusionLevel(local_channels[2], global_channels, output_channels)

    def forward(
        self,
        local: FeaturePyramid,
        global_features: GlobalFeatures,
        tile_source_index: Tensor,
        tile_boxes_normalized: Tensor,
    ) -> FeaturePyramid:
        local.validate()
        global_features.validate()
        if tile_source_index.shape != (local.s4.shape[0],):
            raise TensorContractError("tile_source_index must contain one row per tile")
        if tile_source_index.dtype is not torch.int64:
            raise TensorContractError("tile_source_index must have dtype torch.int64")
        if tile_boxes_normalized.shape != (local.s4.shape[0], 4):
            raise TensorContractError("tile boxes must have shape [T, 4]")

        result = FeaturePyramid(
            s4=self.s4(
                local.s4,
                global_features,
                tile_source_index,
                tile_boxes_normalized,
            ),
            s8=self.s8(
                local.s8,
                global_features,
                tile_source_index,
                tile_boxes_normalized,
            ),
            s16=self.s16(
                local.s16,
                global_features,
                tile_source_index,
                tile_boxes_normalized,
            ),
            valid_s4=local.valid_s4,
            valid_s8=local.valid_s8,
            valid_s16=local.valid_s16,
        )
        result.validate(tile_count=local.s4.shape[0])
        return result
