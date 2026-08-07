from __future__ import annotations

from datetime import date

import pytest
from pydantic import ValidationError

from dermamap_acnefusion.analysis.progress import compare_visits
from dermamap_acnefusion.contracts.patient import (
    BiologicalSex,
    CaptureConditions,
    CardiffAcneDisabilityIndex,
    ClinicalVisit,
    ConsentBasis,
    PatientRecord,
)


def _patient(**overrides) -> PatientRecord:
    payload = {
        "patient_id": "p-001",
        "age_years": 24,
        "sex": BiologicalSex.FEMALE,
        "consent_recorded_on": date(2026, 7, 1),
    }
    payload.update(overrides)
    return PatientRecord(**payload)


def _capture(**overrides) -> CaptureConditions:
    payload = {
        "mean_luma": 130.0,
        "estimated_ita_degrees": 35.0,
        "face_width_px": 800.0,
        "focus_laplacian_variance": 120.0,
    }
    payload.update(overrides)
    return CaptureConditions(**payload)


def _visit(visit_id: str, day: int, counts: dict[str, int], **overrides) -> ClinicalVisit:
    payload = {
        "visit_id": visit_id,
        "patient_id": "p-001",
        "visit_date": date(2026, 7, day),
        "lesion_counts": counts,
        "capture": _capture(),
    }
    payload.update(overrides)
    return ClinicalVisit(**payload)


class TestPatientRecord:
    def test_holding_a_record_requires_recorded_consent(self) -> None:
        with pytest.raises(ValidationError):
            PatientRecord(patient_id="p-002", consent_basis=ConsentBasis.CLINICAL_CARE)

    def test_teratogen_precaution_defaults_to_required_when_unknown(self) -> None:
        # An unrecorded answer must never read as "no risk" for isotretinoin.
        assert _patient(childbearing_potential=None).teratogen_precaution_required

    def test_teratogen_precaution_cleared_only_by_an_explicit_negative(self) -> None:
        assert not _patient(childbearing_potential=False).teratogen_precaution_required

    def test_teratogen_precaution_not_required_for_male_patients(self) -> None:
        assert not _patient(sex=BiologicalSex.MALE).teratogen_precaution_required

    def test_marital_status_does_not_drive_prescribing_safety(self) -> None:
        # Marital status is a poor proxy in both directions; it must not change
        # the precaution flag.
        married = _patient(marital_status="married", childbearing_potential=True)
        single = _patient(marital_status="single", childbearing_potential=True)
        assert married.teratogen_precaution_required
        assert single.teratogen_precaution_required


class TestCardiffAcneDisabilityIndex:
    def test_total_and_band(self) -> None:
        cadi = CardiffAcneDisabilityIndex(
            aggression_or_embarrassment=3,
            social_interference=3,
            public_avoidance=2,
            mood_about_skin=3,
            self_rated_severity=2,
        )
        assert cadi.total == 13
        assert cadi.band == "severe_impact"

    def test_high_distress_is_flagged_independently_of_lesion_count(self) -> None:
        cadi = CardiffAcneDisabilityIndex(
            aggression_or_embarrassment=3,
            social_interference=3,
            public_avoidance=2,
            mood_about_skin=3,
            self_rated_severity=0,
        )
        assert cadi.exceeds_severity_expectation


class TestProgressComparison:
    def test_matched_captures_permit_a_quantified_change(self) -> None:
        report = compare_visits(
            _visit("v1", 1, {"papule": 20, "open_comedone": 10}, iga_grade=3),
            _visit("v2", 29, {"papule": 8, "open_comedone": 6}, iga_grade=2),
        )
        assert report.comparability.verdict == "comparable"
        assert report.inflammatory_change == -12
        assert report.comedonal_change == -4
        assert report.iga_change == -1
        assert "improved" in report.summary

    def test_a_lighting_change_blocks_the_change_figure(self) -> None:
        report = compare_visits(
            _visit("v1", 1, {"papule": 20}),
            _visit("v2", 29, {"papule": 8}, capture=_capture(estimated_ita_degrees=60.0)),
        )
        assert report.comparability.verdict == "not_comparable"
        assert not report.comparability.permits_quantitative_change
        assert "lighting change" in " ".join(report.comparability.reasons)
        assert "cannot be quantified" in report.summary

    def test_a_distance_change_blocks_the_change_figure(self) -> None:
        # A closer photograph resolves smaller lesions, inflating the count for
        # reasons that have nothing to do with the disease.
        report = compare_visits(
            _visit("v1", 1, {"papule": 10}),
            _visit("v2", 29, {"papule": 30}, capture=_capture(face_width_px=1600.0)),
        )
        assert report.comparability.verdict == "not_comparable"
        assert "capture distance" in " ".join(report.comparability.reasons)

    def test_counts_are_still_reported_when_not_comparable(self) -> None:
        report = compare_visits(
            _visit("v1", 1, {"papule": 20}),
            _visit("v2", 29, {"papule": 8}, capture=_capture(mean_luma=220.0)),
        )
        papule = next(c for c in report.class_changes if c.lesion_class == "papule")
        assert papule.baseline_count == 20
        assert papule.current_count == 8

    def test_missing_capture_metadata_blocks_comparison(self) -> None:
        report = compare_visits(
            _visit("v1", 1, {"papule": 20}, capture=None),
            _visit("v2", 29, {"papule": 8}),
        )
        assert report.comparability.verdict == "not_comparable"

    def test_percent_change_is_none_against_a_zero_baseline(self) -> None:
        report = compare_visits(
            _visit("v1", 1, {"papule": 0}),
            _visit("v2", 29, {"papule": 5}),
        )
        papule = next(c for c in report.class_changes if c.lesion_class == "papule")
        assert papule.percent_change is None
        assert papule.absolute_change == 5
