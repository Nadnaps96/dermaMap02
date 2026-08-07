"""Strict per-class supervision support carried from training into runtime."""

from __future__ import annotations

from typing import Annotated, Final

from pydantic import BaseModel, ConfigDict, Field, model_validator

from dermamap_acnefusion.models.contracts import (
    ACTIVE_TYPE_ORDER,
    HARD_NEGATIVE_TYPE_ORDER,
    POST_INFLAMMATORY_TYPE_ORDER,
    SCAR_TYPE_ORDER,
    STATE_ORDER,
)

NonNegativeCount = Annotated[int, Field(strict=True, ge=0)]

TASK_CLASS_ORDERS: Final[dict[str, tuple[str, ...]]] = {
    "finding_state": STATE_ORDER,
    "active_type": ACTIVE_TYPE_ORDER,
    "post_inflammatory_type": POST_INFLAMMATORY_TYPE_ORDER,
    "scar_type": SCAR_TYPE_ORDER,
    "hard_negative_type": HARD_NEGATIVE_TYPE_ORDER,
}


class ClassPositiveSupervisionCounts(BaseModel):
    """Named counts of valid positive categorical rows seen by training.

    Every ontology class is required even when its count is zero.  This avoids
    ambiguous positional vectors and lets serving mask zero-support logits
    without inferring support from a task-level flag.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: str = Field(
        default="dermamap.class-positive-supervision-counts.v1",
        pattern=r"^dermamap\.class-positive-supervision-counts\.v1$",
    )
    finding_state: dict[str, NonNegativeCount]
    active_type: dict[str, NonNegativeCount]
    post_inflammatory_type: dict[str, NonNegativeCount]
    scar_type: dict[str, NonNegativeCount]
    hard_negative_type: dict[str, NonNegativeCount]

    @model_validator(mode="after")
    def require_exact_named_class_sets(self) -> ClassPositiveSupervisionCounts:
        for task, expected_order in TASK_CLASS_ORDERS.items():
            observed = set(getattr(self, task))
            expected = set(expected_order)
            if observed != expected:
                missing = sorted(expected - observed)
                unexpected = sorted(observed - expected)
                raise ValueError(
                    f"{task} support keys must exactly match the ontology; "
                    f"missing={missing}, unexpected={unexpected}"
                )
        return self

    def counts_for_task(self, task: str) -> tuple[int, ...]:
        """Return support in the model's frozen class order."""

        try:
            order = TASK_CLASS_ORDERS[task]
        except KeyError as exc:
            raise ValueError(f"unsupported categorical task: {task}") from exc
        values = getattr(self, task)
        return tuple(values[name] for name in order)

    def total_for_task(self, task: str) -> int:
        return sum(self.counts_for_task(task))

    def zero_support_classes(self, task: str) -> tuple[str, ...]:
        try:
            order = TASK_CLASS_ORDERS[task]
        except KeyError as exc:
            raise ValueError(f"unsupported categorical task: {task}") from exc
        values = getattr(self, task)
        return tuple(name for name in order if values[name] == 0)

    @classmethod
    def zeros(cls) -> ClassPositiveSupervisionCounts:
        """Construct a complete zero-support payload for guarded fixtures."""

        return cls(
            finding_state={name: 0 for name in STATE_ORDER},
            active_type={name: 0 for name in ACTIVE_TYPE_ORDER},
            post_inflammatory_type={name: 0 for name in POST_INFLAMMATORY_TYPE_ORDER},
            scar_type={name: 0 for name in SCAR_TYPE_ORDER},
            hard_negative_type={name: 0 for name in HARD_NEGATIVE_TYPE_ORDER},
        )
