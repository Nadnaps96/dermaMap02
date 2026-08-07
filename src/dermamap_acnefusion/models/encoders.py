"""Untrained, weight-injectable global and native encoders."""

from __future__ import annotations

import hashlib
from abc import ABC, abstractmethod
from pathlib import Path

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from dermamap_acnefusion.models.contracts import (
    FeaturePyramid,
    GlobalFeatures,
    TensorContractError,
)


def _group_count(channels: int) -> int:
    for candidate in (16, 8, 4, 2):
        if channels % candidate == 0:
            return candidate
    return 1


class ConvNormAct(nn.Sequential):
    def __init__(self, input_channels: int, output_channels: int, *, stride: int) -> None:
        super().__init__(
            nn.Conv2d(
                input_channels,
                output_channels,
                kernel_size=3,
                stride=stride,
                padding=1,
                bias=False,
            ),
            nn.GroupNorm(_group_count(output_channels), output_channels),
            nn.SiLU(),
        )


class GlobalContextEncoder(nn.Module, ABC):
    """Adapter boundary for a rights-cleared global context encoder."""

    output_channels: int

    @abstractmethod
    def forward(self, rgb: Tensor, valid_mask: Tensor) -> GlobalFeatures:
        """Return a spatial feature map and a masked pooled feature."""


class ConvGlobalContextEncoder(GlobalContextEncoder):
    """Small randomly initialized global encoder for clean baselines.

    This module is an architecture component, not a pretrained dermatology
    model.  It performs no downloads and ships with no trained weights.
    """

    def __init__(self, output_channels: int = 96) -> None:
        super().__init__()
        if output_channels <= 0:
            raise ValueError("output_channels must be positive")
        hidden = max(16, output_channels // 2)
        self.output_channels = output_channels
        self.network = nn.Sequential(
            ConvNormAct(3, hidden, stride=2),
            ConvNormAct(hidden, hidden, stride=2),
            ConvNormAct(hidden, output_channels, stride=2),
            ConvNormAct(output_channels, output_channels, stride=2),
        )

    def forward(self, rgb: Tensor, valid_mask: Tensor) -> GlobalFeatures:
        if rgb.ndim != 4 or rgb.shape[1] != 3:
            raise TensorContractError("global encoder rgb must have shape [B, 3, H, W]")
        if valid_mask.shape != (rgb.shape[0], 1, rgb.shape[2], rgb.shape[3]):
            raise TensorContractError("global valid mask does not match rgb")
        if valid_mask.dtype is not torch.bool:
            raise TensorContractError("global valid mask must be boolean")
        spatial = self.network(rgb * valid_mask.to(dtype=rgb.dtype))
        valid = F.interpolate(
            valid_mask.to(dtype=spatial.dtype),
            size=spatial.shape[-2:],
            mode="nearest",
        ).to(dtype=torch.bool)
        weighted = spatial * valid.to(dtype=spatial.dtype)
        denominator = valid.sum(dim=(-2, -1)).clamp_min(1).to(dtype=spatial.dtype)
        pooled = weighted.sum(dim=(-2, -1)) / denominator
        result = GlobalFeatures(spatial=spatial, pooled=pooled, valid=valid)
        result.validate(batch_size=rgb.shape[0])
        return result


class _DinoAttention(nn.Module):
    def __init__(self, dim: int, heads: int) -> None:
        super().__init__()
        self.heads = heads
        self.qkv = nn.Linear(dim, dim * 3, bias=True)
        self.proj = nn.Linear(dim, dim, bias=True)

    def forward(self, tokens: Tensor) -> Tensor:
        batch, length, dim = tokens.shape
        qkv = self.qkv(tokens).reshape(batch, length, 3, self.heads, dim // self.heads)
        query, key, value = qkv.permute(2, 0, 3, 1, 4).unbind(0)
        attended = F.scaled_dot_product_attention(query, key, value)
        return self.proj(attended.transpose(1, 2).reshape(batch, length, dim))


class _DinoBlock(nn.Module):
    def __init__(self, dim: int, heads: int, mlp_ratio: float) -> None:
        super().__init__()
        hidden = int(dim * mlp_ratio)
        self.norm1 = nn.LayerNorm(dim, eps=1e-6)
        self.attn = _DinoAttention(dim, heads)
        self.ls1 = nn.ParameterDict({"gamma": nn.Parameter(torch.ones(dim))})
        self.norm2 = nn.LayerNorm(dim, eps=1e-6)
        self.mlp = nn.Sequential()
        self.mlp.fc1 = nn.Linear(dim, hidden)
        self.mlp.act = nn.GELU()
        self.mlp.fc2 = nn.Linear(hidden, dim)
        self.ls2 = nn.ParameterDict({"gamma": nn.Parameter(torch.ones(dim))})

    def forward(self, tokens: Tensor) -> Tensor:
        tokens = tokens + self.ls1["gamma"] * self.attn(self.norm1(tokens))
        return tokens + self.ls2["gamma"] * self.mlp.fc2(
            self.mlp.act(self.mlp.fc1(self.norm2(tokens)))
        )


class DinoV2GlobalContextEncoder(GlobalContextEncoder):
    """Pinned, locally loaded DINOv2 ViT-B/14 adapter (ablation flag).

    This adapter never downloads anything.  It loads exactly one local
    checkpoint file whose SHA-256 must match the pinned digest registered in
    ``governance/source_registry.v1.json``; any mismatch fails closed.  The
    architecture mirrors the released ``dinov2_vitb14`` weights (patch 14,
    twelve pre-norm blocks with LayerScale, no register tokens), and position
    embeddings are bicubically interpolated to the runtime grid.
    """

    PATCH_SIZE = 14
    EMBED_DIM = 768
    DEPTH = 12
    HEADS = 12
    MLP_RATIO = 4.0
    PRETRAIN_GRID = 37  # 518 / 14

    def __init__(
        self,
        *,
        checkpoint_path: Path,
        checkpoint_sha256: str,
    ) -> None:
        super().__init__()
        self.output_channels = self.EMBED_DIM
        self.cls_token = nn.Parameter(torch.zeros(1, 1, self.EMBED_DIM))
        self.mask_token = nn.Parameter(torch.zeros(1, self.EMBED_DIM))
        self.pos_embed = nn.Parameter(
            torch.zeros(1, self.PRETRAIN_GRID * self.PRETRAIN_GRID + 1, self.EMBED_DIM)
        )
        self.patch_embed = nn.Module()
        self.patch_embed.proj = nn.Conv2d(
            3,
            self.EMBED_DIM,
            kernel_size=self.PATCH_SIZE,
            stride=self.PATCH_SIZE,
        )
        self.blocks = nn.ModuleList(
            _DinoBlock(self.EMBED_DIM, self.HEADS, self.MLP_RATIO) for _ in range(self.DEPTH)
        )
        self.norm = nn.LayerNorm(self.EMBED_DIM, eps=1e-6)
        self._load_pinned(checkpoint_path, checkpoint_sha256)

    def _load_pinned(self, checkpoint_path: Path, checkpoint_sha256: str) -> None:
        if checkpoint_path.is_symlink() or not checkpoint_path.is_file():
            raise TensorContractError("foundation checkpoint must be a regular file")
        digest = hashlib.sha256()
        with checkpoint_path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
        if digest.hexdigest() != checkpoint_sha256:
            raise TensorContractError(
                "foundation checkpoint SHA-256 does not match its pinned registration"
            )
        state = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        if not isinstance(state, dict):
            raise TensorContractError("foundation checkpoint must be a state dictionary")
        remapped = {
            key.replace(".ls1.gamma", ".ls1.gamma"):  # keys already aligned
            value
            for key, value in state.items()
        }
        missing, unexpected = self.load_state_dict(remapped, strict=False)
        allowed_missing: set[str] = set()
        if set(missing) - allowed_missing or unexpected:
            raise TensorContractError(
                "foundation checkpoint keys do not match the pinned architecture: "
                f"missing={sorted(missing)[:4]} unexpected={sorted(unexpected)[:4]}"
            )

    def _interpolated_pos_embed(self, grid_height: int, grid_width: int) -> Tensor:
        class_embed = self.pos_embed[:, :1]
        patch_embed = self.pos_embed[:, 1:]
        if grid_height == self.PRETRAIN_GRID and grid_width == self.PRETRAIN_GRID:
            return torch.cat((class_embed, patch_embed), dim=1)
        grid = patch_embed.reshape(
            1, self.PRETRAIN_GRID, self.PRETRAIN_GRID, self.EMBED_DIM
        ).permute(0, 3, 1, 2)
        resized = F.interpolate(
            grid,
            size=(grid_height, grid_width),
            mode="bicubic",
            align_corners=False,
            antialias=False,
        )
        flat = resized.permute(0, 2, 3, 1).reshape(1, grid_height * grid_width, self.EMBED_DIM)
        return torch.cat((class_embed, flat), dim=1)

    def forward(self, rgb: Tensor, valid_mask: Tensor) -> GlobalFeatures:
        if rgb.ndim != 4 or rgb.shape[1] != 3:
            raise TensorContractError("global encoder rgb must have shape [B, 3, H, W]")
        if rgb.shape[-2] % self.PATCH_SIZE or rgb.shape[-1] % self.PATCH_SIZE:
            raise TensorContractError("dinov2 input sides must be divisible by 14")
        if valid_mask.shape != (rgb.shape[0], 1, rgb.shape[2], rgb.shape[3]):
            raise TensorContractError("global valid mask does not match rgb")
        if valid_mask.dtype is not torch.bool:
            raise TensorContractError("global valid mask must be boolean")

        # ImageNet normalisation matches the DINOv2 pretraining recipe.
        mean = rgb.new_tensor([0.485, 0.456, 0.406])[None, :, None, None]
        std = rgb.new_tensor([0.229, 0.224, 0.225])[None, :, None, None]
        masked = (rgb * valid_mask.to(dtype=rgb.dtype) - mean) / std

        patches = self.patch_embed.proj(masked)
        batch, dim, grid_height, grid_width = patches.shape
        tokens = patches.flatten(2).transpose(1, 2)
        tokens = torch.cat((self.cls_token.expand(batch, -1, -1), tokens), dim=1)
        tokens = tokens + self._interpolated_pos_embed(grid_height, grid_width)
        for block in self.blocks:
            tokens = block(tokens)
        tokens = self.norm(tokens)

        spatial = tokens[:, 1:].transpose(1, 2).reshape(batch, dim, grid_height, grid_width)
        valid = F.interpolate(
            valid_mask.to(dtype=spatial.dtype),
            size=spatial.shape[-2:],
            mode="nearest",
        ).to(dtype=torch.bool)
        weighted = spatial * valid.to(dtype=spatial.dtype)
        denominator = valid.sum(dim=(-2, -1)).clamp_min(1).to(dtype=spatial.dtype)
        pooled = weighted.sum(dim=(-2, -1)) / denominator
        result = GlobalFeatures(spatial=spatial, pooled=pooled, valid=valid)
        result.validate(batch_size=batch)
        return result


class NativeTileEncoder(nn.Module):
    """Owned CNN producing native-tile feature maps at strides 4, 8 and 16."""

    def __init__(self, channels: tuple[int, int, int] = (48, 96, 192)) -> None:
        super().__init__()
        if len(channels) != 3 or any(value <= 0 for value in channels):
            raise ValueError("channels must contain three positive integers")
        c4, c8, c16 = channels
        stem_channels = max(16, c4 // 2)
        self.channels = channels
        self.stem = ConvNormAct(3, stem_channels, stride=2)
        self.stage4 = ConvNormAct(stem_channels, c4, stride=2)
        self.stage8 = ConvNormAct(c4, c8, stride=2)
        self.stage16 = ConvNormAct(c8, c16, stride=2)

    def forward(self, rgb: Tensor, valid_mask: Tensor) -> FeaturePyramid:
        if rgb.ndim != 4 or rgb.shape[1] != 3:
            raise TensorContractError("native rgb must have shape [T, 3, S, S]")
        if rgb.shape[-2] != rgb.shape[-1] or rgb.shape[-1] % 16:
            raise TensorContractError("native tiles must be square and divisible by 16")
        if valid_mask.shape != (rgb.shape[0], 1, rgb.shape[2], rgb.shape[3]):
            raise TensorContractError("native valid mask does not match tile rgb")
        if valid_mask.dtype is not torch.bool:
            raise TensorContractError("native valid mask must be boolean")

        masked_rgb = rgb * valid_mask.to(dtype=rgb.dtype)
        s2 = self.stem(masked_rgb)
        s4 = self.stage4(s2)
        s8 = self.stage8(s4)
        s16 = self.stage16(s8)

        def resize_valid(feature: Tensor) -> Tensor:
            return F.interpolate(
                valid_mask.to(dtype=feature.dtype),
                size=feature.shape[-2:],
                mode="nearest",
            ).to(dtype=torch.bool)

        result = FeaturePyramid(
            s4=s4,
            s8=s8,
            s16=s16,
            valid_s4=resize_valid(s4),
            valid_s8=resize_valid(s8),
            valid_s16=resize_valid(s16),
        )
        result.validate(tile_count=rgb.shape[0])
        return result
