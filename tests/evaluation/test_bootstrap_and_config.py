from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import ValidationError

from dermamap_acnefusion.evaluation import (
    EvaluationContractError,
    EvaluationStatus,
    FrozenEvaluationConfig,
    load_evaluation_config,
    patient_bootstrap,
)
from dermamap_acnefusion.evaluation.config import REQUIRED_FROZEN_COMPONENTS

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _frozen_config_payload() -> dict[str, object]:
    return {
        "schema_version": "dermamap.frozen-evaluation-config.v1",
        "status": "frozen",
        "requires_frozen": list(REQUIRED_FROZEN_COMPONENTS),
        "dependency_receipts": {
            name: f"{index + 1:064x}" for index, name in enumerate(REQUIRED_FROZEN_COMPONENTS)
        },
        "primary_localization_measure": "froc_sensitivity_at_fixed_fp_per_image",
        "fp_per_image_operating_points": [0.5, 1.0],
        "localization_iou_threshold": 0.3,
        "operating_score_threshold": 0.5,
        "bootstrap": {
            "unit": "patient",
            "resamples": 200,
            "confidence_level": 0.95,
            "seed": 7,
        },
        "physical_depth_mm": None,
    }


def test_checked_in_config_is_valid_but_intentionally_not_frozen() -> None:
    config = load_evaluation_config(PROJECT_ROOT / "configs/evaluation/frozen.json")

    assert config.status is EvaluationStatus.NOT_READY
    assert config.operating_score_threshold is None
    with pytest.raises(EvaluationContractError, match="not frozen"):
        config.require_frozen()


def test_frozen_config_requires_every_dependency_receipt() -> None:
    payload = _frozen_config_payload()
    payload["dependency_receipts"] = {}

    with pytest.raises(ValidationError, match="one receipt for every dependency"):
        FrozenEvaluationConfig.model_validate(payload)


def test_config_fingerprint_is_deterministic() -> None:
    left = FrozenEvaluationConfig.model_validate(_frozen_config_payload())
    right = FrozenEvaluationConfig.model_validate(_frozen_config_payload())

    assert left.fingerprint == right.fingerprint
    assert len(left.fingerprint) == 64


def test_patient_bootstrap_groups_records_and_is_seed_deterministic() -> None:
    records = (
        ("patient-a", 0.0),
        ("patient-a", 0.0),
        ("patient-b", 1.0),
    )

    def statistic(sample: tuple[tuple[str, float], ...] | list[tuple[str, float]]) -> float:
        return sum(item[1] for item in sample) / len(sample)

    left = patient_bootstrap(
        records,
        patient_id=lambda item: item[0],
        statistic=statistic,
        resamples=500,
        confidence_level=0.95,
        seed=42,
    )
    right = patient_bootstrap(
        records,
        patient_id=lambda item: item[0],
        statistic=statistic,
        resamples=500,
        confidence_level=0.95,
        seed=42,
    )

    assert left == right
    assert left.point_estimate == pytest.approx(1 / 3)
    assert left.patient_count == 2
    assert left.lower <= left.point_estimate <= left.upper
