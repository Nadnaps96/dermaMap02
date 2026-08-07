"""Patient, visit, and quality-of-life contracts for longitudinal follow-up.

WHY THESE FIELDS
----------------
Each field is here because it changes clinical interpretation, not because it
is convenient to collect. Anything that does not change a reading is left out,
because every stored identifier is a liability under data-protection law.

    age                 Adolescent and adult-onset acne differ in distribution
                        and management. Age also corrects the physical-size
                        estimate: facial width is not adult-sized under ~16.
    sex                 Adult female acne concentrates on the jawline and chin
                        and raises hormonal questions that male acne does not.
    childbearing        Isotretinoin and topical retinoids are teratogenic. The
    potential           clinically decisive question is pregnancy risk, not
                        marital status — see the note on ``marital_status``.
    Fitzpatrick / ITA   Post-inflammatory hyperpigmentation risk rises sharply
                        with phototype, and so does the risk of laser and peel
                        adverse effects.
    onset / duration    Separates a first presentation from refractory disease.
    current treatment   A change in lesion count between visits is
                        uninterpretable without knowing what was prescribed.

ON MARITAL STATUS
-----------------
Clinicians in Indian practice commonly record it as a proxy for pregnancy
possibility and contraception, which genuinely matters when prescribing
isotretinoin. It is a poor proxy in both directions, so this contract records
the decisive fact — ``childbearing_potential`` and ``contraception_in_use`` —
and keeps ``marital_status`` as an optional free field for continuity with
existing clinic paperwork. Prescribing safety should never key off the proxy.
"""

from __future__ import annotations

import re
from datetime import date
from enum import StrEnum
from typing import Annotated, Final, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

PATIENT_SCHEMA_VERSION: Final = "dermamap-patient-record.1"
VISIT_SCHEMA_VERSION: Final = "dermamap-clinical-visit.1"

_IDENTIFIER = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:-]{0,63}$")


class BiologicalSex(StrEnum):
    FEMALE = "female"
    MALE = "male"
    INTERSEX = "intersex"
    NOT_STATED = "not_stated"


class FitzpatrickType(StrEnum):
    TYPE_I = "i"
    TYPE_II = "ii"
    TYPE_III = "iii"
    TYPE_IV = "iv"
    TYPE_V = "v"
    TYPE_VI = "vi"
    NOT_ASSESSED = "not_assessed"


class AcneOnset(StrEnum):
    ADOLESCENT = "adolescent"
    ADULT_ONSET = "adult_onset"
    PERSISTENT_FROM_ADOLESCENCE = "persistent_from_adolescence"
    NOT_STATED = "not_stated"


class ConsentBasis(StrEnum):
    """Why this record may be held at all."""

    CLINICAL_CARE = "clinical_care"
    CLINICAL_CARE_AND_RESEARCH = "clinical_care_and_research"
    WITHDRAWN = "withdrawn"


class ClinicalModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)


class PatientRecord(ClinicalModel):
    """Identifying and clinically relevant patient detail.

    ``patient_id`` is the only field that should ever cross a system boundary.
    Name and contact detail stay in the clinic's own record system wherever
    that is possible; this contract accepts them so a single-clinic deployment
    is workable, not because carrying them is desirable.
    """

    schema_version: Literal["dermamap-patient-record.1"] = PATIENT_SCHEMA_VERSION
    patient_id: str
    display_name: str | None = None
    age_years: Annotated[int, Field(ge=0, le=120)] | None = None
    sex: BiologicalSex = BiologicalSex.NOT_STATED
    fitzpatrick_type: FitzpatrickType = FitzpatrickType.NOT_ASSESSED

    childbearing_potential: bool | None = None
    contraception_in_use: bool | None = None
    marital_status: str | None = Field(default=None, max_length=64)

    acne_onset: AcneOnset = AcneOnset.NOT_STATED
    duration_months: Annotated[int, Field(ge=0, le=1200)] | None = None
    current_treatment: str | None = Field(default=None, max_length=1000)
    relevant_history: str | None = Field(default=None, max_length=2000)

    consent_basis: ConsentBasis = ConsentBasis.CLINICAL_CARE
    consent_recorded_on: date | None = None

    @field_validator("patient_id")
    @classmethod
    def _identifier(cls, value: str) -> str:
        if _IDENTIFIER.fullmatch(value) is None:
            raise ValueError("patient_id must be a canonical identifier")
        return value

    @model_validator(mode="after")
    def _clinical_consistency(self) -> PatientRecord:
        if self.consent_basis is not ConsentBasis.WITHDRAWN and self.consent_recorded_on is None:
            raise ValueError("holding a patient record requires a recorded consent date")
        if self.childbearing_potential and self.age_years is not None and self.age_years < 9:
            raise ValueError("childbearing_potential is not plausible below age 9")
        return self

    @property
    def teratogen_precaution_required(self) -> bool:
        """Whether a teratogenic prescription needs pregnancy precautions.

        Deliberately conservative: unknown childbearing potential in a female
        patient of plausible age returns True. An unrecorded answer must not
        read as a negative one when the drug is isotretinoin.
        """

        if self.sex is BiologicalSex.MALE:
            return False
        if self.childbearing_potential is False:
            return False
        return not (self.age_years is not None and not 9 <= self.age_years <= 55)


# ---------------------------------------------------------------- CADI ------

CADI_ITEM_COUNT: Final = 5
CADI_MAX_SCORE: Final = 15


class CardiffAcneDisabilityIndex(ClinicalModel):
    """CADI: a five-item, acne-specific quality-of-life instrument, 0-15.

    A validated instrument is used rather than an ad-hoc "skin impact" score so
    the number is comparable between visits, between clinics, and against
    published cohorts. Each item is scored 0-3.

    1. Aggression, frustration or embarrassment from acne
    2. Interference with social life, events or relationships
    3. Avoidance of public changing or swimwear
    4. Mood state about the skin
    5. Self-rating of how bad the acne is now
    """

    schema_version: Literal["dermamap-cadi.1"] = "dermamap-cadi.1"
    aggression_or_embarrassment: Annotated[int, Field(ge=0, le=3)]
    social_interference: Annotated[int, Field(ge=0, le=3)]
    public_avoidance: Annotated[int, Field(ge=0, le=3)]
    mood_about_skin: Annotated[int, Field(ge=0, le=3)]
    self_rated_severity: Annotated[int, Field(ge=0, le=3)]

    @property
    def total(self) -> int:
        return (
            self.aggression_or_embarrassment
            + self.social_interference
            + self.public_avoidance
            + self.mood_about_skin
            + self.self_rated_severity
        )

    @property
    def band(self) -> str:
        total = self.total
        if total <= 3:
            return "minimal_impact"
        if total <= 7:
            return "mild_impact"
        if total <= 11:
            return "moderate_impact"
        return "severe_impact"

    @property
    def exceeds_severity_expectation(self) -> bool:
        """Whether distress is high enough to matter regardless of lesion count.

        Quality-of-life impact correlates only loosely with visible severity. A
        patient with few lesions and a CADI above 10 is a patient whose disease
        is affecting them severely, and treating the photograph rather than the
        person would miss that entirely.
        """

        return self.total >= 11


class CaptureConditions(ClinicalModel):
    """Photometric context, used to decide whether two visits are comparable."""

    schema_version: Literal["dermamap-capture-conditions.1"] = "dermamap-capture-conditions.1"
    mean_luma: float = Field(ge=0.0, le=255.0)
    estimated_ita_degrees: float = Field(ge=-90.0, le=90.0)
    face_width_px: float = Field(gt=0.0)
    focus_laplacian_variance: float = Field(ge=0.0)
    device_hint: str | None = Field(default=None, max_length=128)


class ClinicalVisit(ClinicalModel):
    """One dated assessment of one patient."""

    schema_version: Literal["dermamap-clinical-visit.1"] = VISIT_SCHEMA_VERSION
    visit_id: str
    patient_id: str
    visit_date: date
    analysis_id: str | None = None
    lesion_counts: dict[str, int] = Field(default_factory=dict)
    iga_grade: Annotated[int, Field(ge=0, le=4)] | None = None
    gags_score: Annotated[int, Field(ge=0, le=44)] | None = None
    cadi: CardiffAcneDisabilityIndex | None = None
    capture: CaptureConditions | None = None
    treatment_since_last_visit: str | None = Field(default=None, max_length=1000)
    clinician_notes: str | None = Field(default=None, max_length=2000)

    @field_validator("visit_id", "patient_id")
    @classmethod
    def _identifier(cls, value: str) -> str:
        if _IDENTIFIER.fullmatch(value) is None:
            raise ValueError("visit and patient identifiers must be canonical")
        return value

    @field_validator("lesion_counts")
    @classmethod
    def _nonnegative(cls, value: dict[str, int]) -> dict[str, int]:
        if any(count < 0 for count in value.values()):
            raise ValueError("lesion counts cannot be negative")
        return value
