from __future__ import annotations

import pytest
from pydantic import ValidationError

from dermamap_acnefusion.inference.class_support import (
    ClassPositiveSupervisionCounts,
)
from dermamap_acnefusion.models.contracts import ACTIVE_TYPE_ORDER, STATE_ORDER


def test_support_contract_requires_every_named_class_and_preserves_frozen_order() -> None:
    support = ClassPositiveSupervisionCounts.zeros().model_copy(
        update={
            "finding_state": {name: index + 1 for index, name in enumerate(reversed(STATE_ORDER))}
        }
    )

    assert support.counts_for_task("finding_state") == tuple(
        support.finding_state[name] for name in STATE_ORDER
    )
    assert support.zero_support_classes("finding_state") == ()


def test_support_contract_rejects_missing_or_unexpected_classes() -> None:
    payload = ClassPositiveSupervisionCounts.zeros().model_dump(mode="json")
    payload["active_type"].pop(ACTIVE_TYPE_ORDER[0])
    payload["active_type"]["invented"] = 1

    with pytest.raises(ValidationError, match="exactly match the ontology"):
        ClassPositiveSupervisionCounts.model_validate(payload)


@pytest.mark.parametrize("invalid_count", (-1, True, 1.5))
def test_support_contract_rejects_invalid_counts(invalid_count: object) -> None:
    payload = ClassPositiveSupervisionCounts.zeros().model_dump(mode="json")
    payload["finding_state"][STATE_ORDER[0]] = invalid_count

    with pytest.raises(ValidationError):
        ClassPositiveSupervisionCounts.model_validate(payload)
