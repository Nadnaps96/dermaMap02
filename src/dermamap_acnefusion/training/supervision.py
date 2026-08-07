"""Source-aware supervision masks for incomplete clinical annotations.

Unobserved is a third state distinct from positive and negative.  Partial
annotations supervise only explicit positives and explicit negatives.  An
unlabelled pixel or finding never silently becomes class zero.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum

import torch
from torch import Tensor


class SupervisionContractError(ValueError):
    """Raised when source-aware labels are internally inconsistent."""


class SupervisionScope(IntEnum):
    EXHAUSTIVE = 0
    PARTIAL = 1
    NOT_ASSESSABLE = 2


def _require_bool(value: Tensor, name: str) -> None:
    if not isinstance(value, Tensor) or value.dtype is not torch.bool:
        raise SupervisionContractError(f"{name} must be a boolean tensor")


def _require_int64(value: Tensor, name: str) -> None:
    if not isinstance(value, Tensor) or value.dtype is not torch.int64:
        raise SupervisionContractError(f"{name} must have dtype torch.int64")


def validate_scope(scope: Tensor, *, batch_size: int) -> None:
    _require_int64(scope, "scope")
    if scope.shape != (batch_size,):
        raise SupervisionContractError(f"scope must have shape [{batch_size}]")
    if scope.numel() and (
        int(scope.min()) < int(SupervisionScope.EXHAUSTIVE)
        or int(scope.max()) > int(SupervisionScope.NOT_ASSESSABLE)
    ):
        raise SupervisionContractError("scope contains an unsupported value")


def gather_task_availability(
    source_index: Tensor,
    source_task_matrix: Tensor,
) -> Tensor:
    """Map each sample's source identifier to its explicitly available tasks."""

    _require_int64(source_index, "source_index")
    _require_bool(source_task_matrix, "source_task_matrix")
    if source_index.ndim != 1 or source_task_matrix.ndim != 2:
        raise SupervisionContractError(
            "source_index must be [N] and source_task_matrix must be [S, K]"
        )
    if source_index.numel() and (
        int(source_index.min()) < 0 or int(source_index.max()) >= source_task_matrix.shape[0]
    ):
        raise SupervisionContractError("source_index references a missing source policy")
    return source_task_matrix.index_select(0, source_index)


@dataclass(frozen=True, slots=True)
class DenseBinaryObservation:
    """Positive, explicit-negative and unobserved dense labels."""

    positive: Tensor
    explicit_negative: Tensor
    eligible: Tensor
    scope: Tensor
    task_available: Tensor

    def validate(self) -> None:
        for name, value in (
            ("positive", self.positive),
            ("explicit_negative", self.explicit_negative),
            ("eligible", self.eligible),
            ("task_available", self.task_available),
        ):
            _require_bool(value, name)
        if self.positive.ndim != 4:
            raise SupervisionContractError("positive must have shape [N, K, H, W]")
        if self.explicit_negative.shape != self.positive.shape:
            raise SupervisionContractError("explicit_negative must match positive")
        sample_count, task_count, height, width = self.positive.shape
        if self.eligible.shape not in {
            (sample_count, 1, height, width),
            (sample_count, task_count, height, width),
        }:
            raise SupervisionContractError("eligible must have shape [N, 1, H, W] or [N, K, H, W]")
        if self.task_available.shape != (sample_count, task_count):
            raise SupervisionContractError("task_available must have shape [N, K]")
        validate_scope(self.scope, batch_size=sample_count)
        if bool((self.positive & self.explicit_negative).any()):
            raise SupervisionContractError(
                "one dense location cannot be both positive and explicitly negative"
            )
        eligible = self.eligible.expand_as(self.positive)
        if bool(((self.positive | self.explicit_negative) & ~eligible).any()):
            raise SupervisionContractError(
                "explicit dense observations must remain inside eligible pixels"
            )
        available = self.task_available[:, :, None, None].expand_as(self.positive)
        if bool(((self.positive | self.explicit_negative) & ~available).any()):
            raise SupervisionContractError(
                "a source cannot carry labels for a task marked unavailable"
            )
        not_assessable = (self.scope == int(SupervisionScope.NOT_ASSESSABLE))[:, None, None, None]
        if bool(((self.positive | self.explicit_negative) & not_assessable).any()):
            raise SupervisionContractError("not-assessable samples cannot carry dense observations")


@dataclass(frozen=True, slots=True)
class DenseBinaryTargets:
    target: Tensor
    valid: Tensor


def build_dense_binary_targets(
    observation: DenseBinaryObservation,
) -> DenseBinaryTargets:
    """Build targets without interpreting missing labels as negatives."""

    observation.validate()
    eligible = observation.eligible.expand_as(observation.positive)
    available = observation.task_available[:, :, None, None].expand_as(observation.positive)
    exhaustive = (observation.scope == int(SupervisionScope.EXHAUSTIVE))[:, None, None, None]
    partial = (observation.scope == int(SupervisionScope.PARTIAL))[:, None, None, None]
    explicit = observation.positive | observation.explicit_negative
    valid = available & ((exhaustive & eligible) | (partial & explicit))
    target = observation.positive.to(dtype=torch.float32)
    return DenseBinaryTargets(target=target, valid=valid)


@dataclass(frozen=True, slots=True)
class CategoricalObservation:
    """One categorical target with independent presence and source availability."""

    target: Tensor
    label_present: Tensor
    scope: Tensor
    task_available: Tensor

    def validate(self) -> None:
        _require_int64(self.target, "target")
        _require_bool(self.label_present, "label_present")
        _require_bool(self.task_available, "task_available")
        if self.target.ndim != 1:
            raise SupervisionContractError("categorical target must have shape [N]")
        expected = (self.target.shape[0],)
        if self.label_present.shape != expected or self.task_available.shape != expected:
            raise SupervisionContractError(
                "categorical presence and availability must have shape [N]"
            )
        validate_scope(self.scope, batch_size=self.target.shape[0])
        if bool((self.label_present & ~self.task_available).any()):
            raise SupervisionContractError(
                "a source cannot carry a categorical label for an unavailable task"
            )
        not_assessable = self.scope == int(SupervisionScope.NOT_ASSESSABLE)
        if bool((self.label_present & not_assessable).any()):
            raise SupervisionContractError("not-assessable samples cannot carry categorical labels")


@dataclass(frozen=True, slots=True)
class CategoricalTargets:
    target: Tensor
    valid: Tensor


def build_categorical_targets(
    observation: CategoricalObservation,
) -> CategoricalTargets:
    """Preserve explicit categorical labels and ignore all missing labels."""

    observation.validate()
    assessable = observation.scope != int(SupervisionScope.NOT_ASSESSABLE)
    valid = observation.label_present & observation.task_available & assessable
    return CategoricalTargets(target=observation.target, valid=valid)
