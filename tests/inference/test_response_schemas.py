from __future__ import annotations

import pytest
from pydantic import ValidationError

from dermamap_acnefusion.contracts.ontology import (
    ActiveLesionType,
    FindingState,
    ScarType,
)
from dermamap_acnefusion.inference.schemas import (
    AnalysisResponse,
    AnalysisStatus,
    FindingEvidence,
    FindingSummary,
    ImageMetadata,
    NormalisedBox,
)


def _image_metadata() -> ImageMetadata:
    return ImageMetadata(
        encoded_sha256="a" * 64,
        encoded_bytes=1234,
        detected_format="jpeg",
        detected_media_type="image/jpeg",
        original_width_px=900,
        original_height_px=1200,
        oriented_width_px=900,
        oriented_height_px=1200,
        exif_orientation_applied=False,
    )


def _box() -> NormalisedBox:
    return NormalisedBox(x_min=0.1, y_min=0.2, x_max=0.2, y_max=0.3)


def test_future_analysis_contract_is_visible_evidence_only() -> None:
    finding = FindingEvidence(
        finding_id="candidate-1",
        state=FindingState.ACTIVE_ACNE,
        active_type=ActiveLesionType.PAPULE,
        box=_box(),
        model_score=0.73,
    )
    response = AnalysisResponse(
        analysis_id="analysis-1",
        model_release_id="release-1",
        status=AnalysisStatus.PARTIAL,
        image=_image_metadata(),
        findings=(finding,),
        summary=FindingSummary(
            visible_candidate_count=1,
            active_acne_candidate_count=1,
            resolving_lesion_candidate_count=0,
            post_inflammatory_candidate_count=0,
            scar_candidate_count=0,
            mimic_or_nonacne_candidate_count=0,
            uncertain_candidate_count=0,
        ),
        limitations=("ordinary_rgb_only",),
    )
    payload = response.model_dump(mode="json")
    assert payload["physical_depth_mm"] is None
    assert payload["findings"][0]["physical_depth_mm"] is None
    assert payload["clinical_accuracy_established"] is False
    assert payload["treatment_recommendation_produced"] is False


def test_finding_rejects_subtype_from_another_state() -> None:
    with pytest.raises(ValidationError, match="subtype fields do not match state"):
        FindingEvidence(
            finding_id="candidate-1",
            state=FindingState.ACTIVE_ACNE,
            scar_type=ScarType.BOXCAR,
            box=_box(),
            model_score=0.2,
        )


def test_metric_depth_cannot_be_populated() -> None:
    with pytest.raises(ValidationError):
        FindingEvidence(
            finding_id="candidate-1",
            state=FindingState.ACTIVE_ACNE,
            box=_box(),
            model_score=0.2,
            physical_depth_mm=1.5,
        )


def test_contract_cannot_claim_clinical_accuracy() -> None:
    with pytest.raises(ValidationError):
        AnalysisResponse(
            analysis_id="analysis-1",
            model_release_id="release-1",
            status=AnalysisStatus.ABSTAINED,
            image=_image_metadata(),
            findings=(),
            summary=FindingSummary(
                visible_candidate_count=0,
                active_acne_candidate_count=0,
                resolving_lesion_candidate_count=0,
                post_inflammatory_candidate_count=0,
                scar_candidate_count=0,
                mimic_or_nonacne_candidate_count=0,
                uncertain_candidate_count=0,
            ),
            clinical_accuracy_established=True,
        )


def test_contract_rejects_summary_that_does_not_match_findings() -> None:
    finding = FindingEvidence(
        finding_id="candidate-1",
        state=FindingState.ACTIVE_ACNE,
        box=_box(),
        model_score=0.2,
    )
    with pytest.raises(ValidationError, match="derived exactly"):
        AnalysisResponse(
            analysis_id="analysis-1",
            model_release_id="release-1",
            status=AnalysisStatus.PARTIAL,
            image=_image_metadata(),
            findings=(finding,),
            summary=FindingSummary(
                visible_candidate_count=1,
                active_acne_candidate_count=0,
                resolving_lesion_candidate_count=0,
                post_inflammatory_candidate_count=0,
                scar_candidate_count=0,
                mimic_or_nonacne_candidate_count=0,
                uncertain_candidate_count=0,
            ),
        )
