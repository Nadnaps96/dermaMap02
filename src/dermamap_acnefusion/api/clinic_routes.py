"""Clinic endpoints: patient intake, visits, reviews, and progress.

Every route here is registered only when a clinic store is configured. With no
store, the API stays the stateless analyser it was, and these paths do not
exist rather than returning an empty result — a 404 is an honest answer to
"list my patients" when no patient store is running.
"""

from __future__ import annotations

from datetime import UTC, date, datetime
from uuid import uuid4

from fastapi import APIRouter, HTTPException, status
from pydantic import BaseModel, ConfigDict, Field

from dermamap_acnefusion.analysis.progress import compare_visits
from dermamap_acnefusion.clinic import ClinicStore, ClinicStoreError
from dermamap_acnefusion.contracts.patient import (
    AcneOnset,
    BiologicalSex,
    CaptureConditions,
    CardiffAcneDisabilityIndex,
    ClinicalVisit,
    ConsentBasis,
    FitzpatrickType,
    PatientRecord,
)
from dermamap_acnefusion.contracts.review import (
    ClinicianReview,
    FindingReview,
    FindingVerdict,
    MissedLesion,
    ReviewLabelPool,
)


class PatientIntake(BaseModel):
    """What the front desk and the clinician fill in."""

    model_config = ConfigDict(extra="forbid")

    patient_id: str | None = None
    display_name: str | None = Field(default=None, max_length=160)
    age_years: int | None = Field(default=None, ge=0, le=120)
    sex: BiologicalSex = BiologicalSex.NOT_STATED
    fitzpatrick_type: FitzpatrickType = FitzpatrickType.NOT_ASSESSED
    childbearing_potential: bool | None = None
    contraception_in_use: bool | None = None
    marital_status: str | None = Field(default=None, max_length=64)
    acne_onset: AcneOnset = AcneOnset.NOT_STATED
    duration_months: int | None = Field(default=None, ge=0, le=1200)
    current_treatment: str | None = Field(default=None, max_length=1000)
    relevant_history: str | None = Field(default=None, max_length=2000)
    consent_given: bool = False
    consent_for_research: bool = False


class FindingReviewIntake(BaseModel):
    """One verdict as it arrives over HTTP, before strict validation."""

    model_config = ConfigDict(extra="forbid")

    finding_id: str
    verdict: FindingVerdict
    corrected_class: str | None = Field(default=None, max_length=64)
    note: str | None = Field(default=None, max_length=500)

    def to_record(self) -> FindingReview:
        return FindingReview(
            finding_id=self.finding_id,
            verdict=self.verdict,
            corrected_class=self.corrected_class,
            note=self.note,
        )


class MissedLesionIntake(BaseModel):
    model_config = ConfigDict(extra="forbid")

    x_normalised: float = Field(ge=0.0, le=1.0)
    y_normalised: float = Field(ge=0.0, le=1.0)
    lesion_class: str = Field(min_length=1, max_length=64)
    note: str | None = Field(default=None, max_length=500)

    def to_record(self) -> MissedLesion:
        return MissedLesion(
            x_normalised=self.x_normalised,
            y_normalised=self.y_normalised,
            lesion_class=self.lesion_class,
            note=self.note,
        )


class ReviewIntake(BaseModel):
    """Review payload as it arrives over HTTP.

    The stored :class:`ClinicianReview` runs in strict mode, which will not
    coerce a JSON array into a tuple or a string into a datetime. That is right
    for a record on disk and wrong for a request body, so the boundary gets its
    own lenient model and converts.
    """

    model_config = ConfigDict(extra="forbid")

    review_id: str
    analysis_id: str
    reviewer_id: str
    reviewed_at: datetime | None = None
    image_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    model_release_id: str = Field(min_length=1, max_length=128)
    finding_reviews: list[FindingReviewIntake] = Field(default_factory=list)
    missed_lesions: list[MissedLesionIntake] = Field(default_factory=list)
    review_complete: bool = False

    def to_record(self) -> ClinicianReview:
        return ClinicianReview(
            review_id=self.review_id,
            analysis_id=self.analysis_id,
            reviewer_id=self.reviewer_id,
            reviewed_at=self.reviewed_at or datetime.now(UTC),
            image_sha256=self.image_sha256,
            model_release_id=self.model_release_id,
            finding_reviews=tuple(item.to_record() for item in self.finding_reviews),
            missed_lesions=tuple(item.to_record() for item in self.missed_lesions),
            review_complete=self.review_complete,
        )


class VisitIntake(BaseModel):
    model_config = ConfigDict(extra="forbid")

    patient_id: str
    analysis_id: str | None = None
    lesion_counts: dict[str, int] = Field(default_factory=dict)
    iga_grade: int | None = Field(default=None, ge=0, le=4)
    gags_score: int | None = Field(default=None, ge=0, le=44)
    cadi: CardiffAcneDisabilityIndex | None = None
    capture: CaptureConditions | None = None
    treatment_since_last_visit: str | None = Field(default=None, max_length=1000)
    clinician_notes: str | None = Field(default=None, max_length=2000)


def build_clinic_router(store: ClinicStore) -> APIRouter:
    router = APIRouter(prefix="/v1/clinic", tags=["clinic"])

    @router.post("/patients", status_code=status.HTTP_201_CREATED)
    def create_patient(intake: PatientIntake) -> dict[str, object]:
        if not intake.consent_given:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail={
                    "code": "consent_required",
                    "message": ("A patient record cannot be created without recorded consent."),
                },
            )
        patient = PatientRecord(
            patient_id=intake.patient_id or f"p-{uuid4().hex[:12]}",
            display_name=intake.display_name,
            age_years=intake.age_years,
            sex=intake.sex,
            fitzpatrick_type=intake.fitzpatrick_type,
            childbearing_potential=intake.childbearing_potential,
            contraception_in_use=intake.contraception_in_use,
            marital_status=intake.marital_status,
            acne_onset=intake.acne_onset,
            duration_months=intake.duration_months,
            current_treatment=intake.current_treatment,
            relevant_history=intake.relevant_history,
            consent_basis=(
                ConsentBasis.CLINICAL_CARE_AND_RESEARCH
                if intake.consent_for_research
                else ConsentBasis.CLINICAL_CARE
            ),
            consent_recorded_on=date.today(),
        )
        store.upsert_patient(patient)
        return {
            "patient": patient.model_dump(mode="json"),
            # Surfaced explicitly so a prescriber never has to infer it.
            "teratogen_precaution_required": patient.teratogen_precaution_required,
        }

    @router.get("/patients")
    def list_patients() -> dict[str, object]:
        return {"patients": [item.model_dump(mode="json") for item in store.list_patients()]}

    @router.get("/patients/{patient_id}")
    def get_patient(patient_id: str) -> dict[str, object]:
        patient = store.get_patient(patient_id)
        if patient is None:
            raise HTTPException(status_code=404, detail={"code": "unknown_patient"})
        visits = store.list_visits(patient_id)
        return {
            "patient": patient.model_dump(mode="json"),
            "teratogen_precaution_required": patient.teratogen_precaution_required,
            "visits": [visit.model_dump(mode="json") for visit in visits],
        }

    @router.delete("/patients/{patient_id}")
    def delete_patient(patient_id: str) -> dict[str, object]:
        """Honour an erasure request across patient, visits, and reviews."""

        if store.get_patient(patient_id) is None:
            raise HTTPException(status_code=404, detail={"code": "unknown_patient"})
        return {"deleted_records": store.delete_patient(patient_id)}

    @router.post("/visits", status_code=status.HTTP_201_CREATED)
    def create_visit(intake: VisitIntake) -> dict[str, object]:
        visit = ClinicalVisit(
            visit_id=f"v-{uuid4().hex[:12]}",
            patient_id=intake.patient_id,
            visit_date=date.today(),
            analysis_id=intake.analysis_id,
            lesion_counts=intake.lesion_counts,
            iga_grade=intake.iga_grade,
            gags_score=intake.gags_score,
            cadi=intake.cadi,
            capture=intake.capture,
            treatment_since_last_visit=intake.treatment_since_last_visit,
            clinician_notes=intake.clinician_notes,
        )
        try:
            store.add_visit(visit)
        except ClinicStoreError as error:
            raise HTTPException(
                status_code=404,
                detail={"code": "unknown_patient", "message": str(error)},
            ) from error
        return {"visit": visit.model_dump(mode="json")}

    @router.get("/patients/{patient_id}/progress")
    def patient_progress(patient_id: str) -> dict[str, object]:
        """Compare the two most recent visits, if there are two."""

        visits = sorted(store.list_visits(patient_id), key=lambda item: item.visit_date)
        if len(visits) < 2:
            return {
                "comparable": False,
                "reason": "at least two visits are needed to show progress",
                "visit_count": len(visits),
            }
        report = compare_visits(visits[-2], visits[-1])
        return {
            "comparable": report.comparability.permits_quantitative_change,
            "verdict": report.comparability.verdict,
            "reasons": list(report.comparability.reasons),
            "days_between": report.days_between,
            "summary": report.summary,
            "iga_change": report.iga_change,
            "cadi_change": report.cadi_change,
            "inflammatory_change": report.inflammatory_change,
            "comedonal_change": report.comedonal_change,
            "class_changes": [
                {
                    "lesion_class": change.lesion_class,
                    "display_name": change.display_name,
                    "baseline_count": change.baseline_count,
                    "current_count": change.current_count,
                    "absolute_change": change.absolute_change,
                    "percent_change": change.percent_change,
                }
                for change in report.class_changes
            ],
        }

    @router.post("/reviews", status_code=status.HTTP_201_CREATED)
    def create_review(intake: ReviewIntake) -> dict[str, object]:
        review = intake.to_record()
        store.add_review(review)
        pool = ReviewLabelPool(pool_id="clinic-pool", reviews=tuple(store.list_reviews()))
        readiness = pool.readiness()
        return {
            "review": review.model_dump(mode="json"),
            "pool": {
                "review_count": len(pool.reviews),
                "complete_review_count": pool.complete_review_count,
                "reviewer_count": len(pool.reviewer_ids),
                "ready_for_training": readiness.ready,
                "blockers": list(readiness.blockers),
            },
        }

    @router.get("/learning")
    def learning_status() -> dict[str, object]:
        """How close the accumulated reviews are to supporting a training run."""

        reviews = tuple(store.list_reviews())
        if not reviews:
            return {
                "review_count": 0,
                "ready_for_training": False,
                "blockers": ["no clinician reviews recorded yet"],
                "observed_precision": None,
                "observed_recall": None,
            }
        pool = ReviewLabelPool(pool_id="clinic-pool", reviews=reviews)
        readiness = pool.readiness()
        precisions = [
            value
            for value in (review.precision_estimate for review in reviews)
            if value is not None
        ]
        recalls = [
            value for value in (review.recall_estimate for review in reviews) if value is not None
        ]
        return {
            "review_count": len(reviews),
            "complete_review_count": pool.complete_review_count,
            "reviewer_count": len(pool.reviewer_ids),
            "ready_for_training": readiness.ready,
            "blockers": list(readiness.blockers),
            # Measured on complete reviews only; a partial review cannot
            # support either figure.
            "observed_precision": (sum(precisions) / len(precisions) if precisions else None),
            "observed_recall": (sum(recalls) / len(recalls) if recalls else None),
            "measured_at": datetime.now(UTC).isoformat(),
        }

    return router
