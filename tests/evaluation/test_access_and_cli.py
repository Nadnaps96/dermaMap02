from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from dermamap_acnefusion.contracts.ontology import (
    ActiveLesionType,
    AnnotationScope,
    FindingState,
)
from dermamap_acnefusion.data.manifests import (
    DataOperation,
    DatasetManifest,
    DatasetPolicyError,
    DatasetRole,
)
from dermamap_acnefusion.evaluation import (
    EvaluationCase,
    EvaluationRunKind,
    FrozenEvaluationConfig,
    PredictedFinding,
    ReferenceFinding,
    authorize_calibration_manifest,
    authorize_report_manifest,
)
from dermamap_acnefusion.evaluation.cli import main
from dermamap_acnefusion.evaluation.config import REQUIRED_FROZEN_COMPONENTS
from dermamap_acnefusion.inference.schemas import NormalisedBox


def _config(source_manifest_sha256: str) -> FrozenEvaluationConfig:
    receipts = {name: f"{index + 20:064x}" for index, name in enumerate(REQUIRED_FROZEN_COMPONENTS)}
    receipts["source_manifests"] = source_manifest_sha256
    return FrozenEvaluationConfig.model_validate(
        {
            "status": "frozen",
            "requires_frozen": list(REQUIRED_FROZEN_COMPONENTS),
            "dependency_receipts": receipts,
            "primary_localization_measure": "froc_sensitivity_at_fixed_fp_per_image",
            "fp_per_image_operating_points": [0.5],
            "localization_iou_threshold": 0.3,
            "operating_score_threshold": 0.5,
            "subgroup_fields": [],
            "minimum_subgroup_images": 1,
            "bootstrap": {
                "unit": "patient",
                "resamples": 200,
                "confidence_level": 0.9,
                "seed": 17,
            },
        }
    )


def _manifest(
    role: DatasetRole,
    operation: DataOperation,
    *,
    image_count: int = 1,
) -> DatasetManifest:
    return DatasetManifest(
        dataset_id=f"synthetic-{role.value}",
        role=role,
        image_count=image_count,
        file_manifest_sha256=hashlib.sha256(role.value.encode()).hexdigest(),
        source_revision="synthetic-v1",
        rights_decision_id="synthetic-rights",
        production_approved=True,
        patient_grouped=True,
        annotation_scopes=("exhaustive",),
        permitted_operations=frozenset({operation}),
    )


def _case() -> EvaluationCase:
    box = NormalisedBox(x_min=0.1, y_min=0.1, x_max=0.2, y_max=0.2)
    return EvaluationCase(
        image_id="synthetic-image",
        patient_group_id="synthetic-patient",
        annotation_scope=AnnotationScope.EXHAUSTIVE,
        references=(
            ReferenceFinding(
                finding_id="reference",
                box=box,
                state=FindingState.ACTIVE_ACNE,
                active_type=ActiveLesionType.PAPULE,
            ),
        ),
        predictions=(
            PredictedFinding(
                finding_id="prediction",
                box=box,
                model_score=0.9,
                state_score=0.9,
                subtype_score=0.9,
                state=FindingState.ACTIVE_ACNE,
                active_type=ActiveLesionType.PAPULE,
            ),
        ),
        case_confidence=0.9,
        case_loss=0.0,
    )


def test_role_gates_accept_only_the_intended_quantitative_dataset() -> None:
    authorize_calibration_manifest(_manifest(DatasetRole.VALIDATION, DataOperation.CALIBRATION))
    with pytest.raises(DatasetPolicyError, match="validation-role"):
        authorize_calibration_manifest(
            _manifest(DatasetRole.LOCKED_TEST, DataOperation.FROZEN_EVALUATION)
        )

    locked_manifest = _manifest(DatasetRole.LOCKED_TEST, DataOperation.FROZEN_EVALUATION)
    authorize_report_manifest(
        locked_manifest,
        config=_config(locked_manifest.file_manifest_sha256),
        run_kind=EvaluationRunKind.ADMITTED_LOCKED_TEST,
    )
    with pytest.raises(DatasetPolicyError, match="source-manifest receipt"):
        authorize_report_manifest(
            locked_manifest,
            config=_config("f" * 64),
            run_kind=EvaluationRunKind.ADMITTED_LOCKED_TEST,
        )
    challenge_manifest = _manifest(
        DatasetRole.CHALLENGE,
        DataOperation.QUALITATIVE_INFERENCE,
    )
    with pytest.raises(DatasetPolicyError, match="locked-test-role"):
        authorize_report_manifest(
            challenge_manifest,
            config=_config(challenge_manifest.file_manifest_sha256),
            run_kind=EvaluationRunKind.ADMITTED_LOCKED_TEST,
        )


def test_cli_rejects_challenge_role_before_case_file_access(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    challenge_manifest = _manifest(
        DatasetRole.CHALLENGE,
        DataOperation.QUALITATIVE_INFERENCE,
    )
    config_path = tmp_path / "config.json"
    config_path.write_text(
        _config(challenge_manifest.file_manifest_sha256).canonical_json(),
        encoding="utf-8",
    )
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(
        challenge_manifest.model_dump_json(),
        encoding="utf-8",
    )

    result = main(
        [
            "report",
            "--config",
            str(config_path),
            "--role",
            "locked-test",
            "--dataset-manifest",
            str(manifest_path),
            "--cases-jsonl",
            str(tmp_path / "must-not-be-opened.jsonl"),
            "--model-release-id",
            "synthetic-release",
            "--run-id",
            "synthetic-refusal",
            "--generated-at-utc",
            "2026-07-24T00:00:00Z",
            "--output-dir",
            str(tmp_path / "output"),
        ]
    )

    captured = capsys.readouterr()
    assert result == 2
    assert "locked-test-role" in captured.err
    assert "evaluation case file is unavailable" not in captured.err


def test_cli_generates_a_locked_report_from_synthetic_case_records(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    locked_manifest = _manifest(DatasetRole.LOCKED_TEST, DataOperation.FROZEN_EVALUATION)
    config_path = tmp_path / "config.json"
    config_path.write_text(
        _config(locked_manifest.file_manifest_sha256).canonical_json(),
        encoding="utf-8",
    )
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(
        locked_manifest.model_dump_json(),
        encoding="utf-8",
    )
    cases_path = tmp_path / "cases.jsonl"
    cases_path.write_text(_case().model_dump_json() + "\n", encoding="utf-8")
    output_dir = tmp_path / "output"

    result = main(
        [
            "report",
            "--config",
            str(config_path),
            "--role",
            "locked-test",
            "--dataset-manifest",
            str(manifest_path),
            "--cases-jsonl",
            str(cases_path),
            "--model-release-id",
            "synthetic-release",
            "--run-id",
            "synthetic-cli-check",
            "--generated-at-utc",
            "2026-07-24T00:00:00Z",
            "--output-dir",
            str(output_dir),
        ]
    )

    captured = capsys.readouterr()
    assert result == 0, captured.err
    assert json.loads(captured.out)["clinical_accuracy_established"] is False
    assert sorted(path.name for path in output_dir.iterdir()) == [
        "evaluation_artifact_manifest.json",
        "evaluation_report.json",
        "evaluation_report.md",
    ]
