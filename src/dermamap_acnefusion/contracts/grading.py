"""Case-level severity grading contract (Track A supervision).

One record is one grader's assessment of one case: an ordinal IGA 0-4 grade,
post-inflammatory hyperpigmentation burden, scar presence and type, and the
predominant morphology.  Records bind to grader, annotation-guide, and source
provenance so a grade can never outlive the evidence that produced it.

The CSV interchange format is the clinician-facing deliverable defined in the
build plan:

    case_id,grader_id,iga,pih_burden,scar_present,scar_type,predominant_morphology,notes

``iga`` is an integer 0-4, ``pih_burden`` an integer 0-3.  ``iga`` may also be
``NA`` to record an explicit not-assessable decision, which must carry notes.
"""

from __future__ import annotations

import csv
import io
import json
import re
from collections.abc import Mapping, Sequence
from typing import Any, Final, Literal

from pydantic import BaseModel, ConfigDict, ValidationError, field_validator, model_validator

from .ontology import (
    ONTOLOGY_FINGERPRINT,
    ONTOLOGY_VERSION,
    PIHBurden,
    PredominantMorphology,
    ScarType,
    SeverityGrade,
    pih_burden_index,
    severity_grade_index,
)

GRADING_SCHEMA_VERSION: Final = "dermamap-acne-case-grading.1"
GRADE_CSV_HEADER: Final = (
    "case_id",
    "grader_id",
    "iga",
    "pih_burden",
    "scar_present",
    "scar_type",
    "predominant_morphology",
    "notes",
)
MAX_GRADE_RECORDS: Final = 100_000
MAX_NOTES_LENGTH: Final = 2_000

_IDENTIFIER_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:-]{0,255}$")
_SHA256_PATTERN = re.compile(r"^[0-9a-f]{64}$")

_IGA_BY_INT: Final = dict(enumerate(SeverityGrade))
_PIH_BY_INT: Final = dict(enumerate(PIHBurden))


class GradingContractViolation(ValueError):
    """Raised when a grade record or sheet fails the clean-room contract."""


class GradingModel(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        frozen=True,
        strict=True,
        validate_default=True,
    )

    def to_dict(self) -> dict[str, Any]:
        return self.model_dump(mode="json", exclude_none=False)

    def to_json(self) -> str:
        return json.dumps(
            self.to_dict(),
            allow_nan=False,
            ensure_ascii=False,
            separators=(",", ":"),
            sort_keys=True,
        )


class CaseGradeRecord(GradingModel):
    """One grader's complete assessment of one case."""

    schema_version: Literal["dermamap-acne-case-grading.1"] = GRADING_SCHEMA_VERSION
    case_id: str
    grader_id: str
    assessable: bool
    iga: SeverityGrade | None
    pih_burden: PIHBurden | None
    scar_present: bool | None
    scar_type: ScarType | None
    predominant_morphology: PredominantMorphology | None
    notes: str = ""

    @field_validator("case_id", "grader_id")
    @classmethod
    def _identifier(cls, value: str, info: Any) -> str:
        if _IDENTIFIER_PATTERN.fullmatch(value) is None:
            raise ValueError(f"{info.field_name} must be a canonical identifier")
        return value

    @field_validator("notes")
    @classmethod
    def _bounded_notes(cls, value: str) -> str:
        if len(value) > MAX_NOTES_LENGTH:
            raise ValueError(f"notes cannot exceed {MAX_NOTES_LENGTH} characters")
        if "\n" in value or "\r" in value:
            raise ValueError("notes must be a single line")
        return value

    @model_validator(mode="after")
    def _assessability_contract(self) -> CaseGradeRecord:
        if self.assessable:
            missing = [
                name
                for name, value in (
                    ("iga", self.iga),
                    ("pih_burden", self.pih_burden),
                    ("scar_present", self.scar_present),
                    ("predominant_morphology", self.predominant_morphology),
                )
                if value is None
            ]
            if missing:
                raise ValueError(f"assessable grades require: {', '.join(missing)}")
            if self.scar_present is False and self.scar_type is not None:
                raise ValueError("scar_type requires scar_present=true")
        else:
            populated = [
                name
                for name, value in (
                    ("iga", self.iga),
                    ("pih_burden", self.pih_burden),
                    ("scar_present", self.scar_present),
                    ("scar_type", self.scar_type),
                    ("predominant_morphology", self.predominant_morphology),
                )
                if value is not None
            ]
            if populated:
                raise ValueError("a not-assessable record cannot carry grades")
            if not self.notes.strip():
                raise ValueError("a not-assessable record requires explanatory notes")
        return self

    @property
    def iga_index(self) -> int:
        if self.iga is None:
            raise GradingContractViolation("record is not assessable")
        return severity_grade_index(self.iga)

    @property
    def pih_index(self) -> int:
        if self.pih_burden is None:
            raise GradingContractViolation("record is not assessable")
        return pih_burden_index(self.pih_burden)


class CaseGradingSheet(GradingModel):
    """A provenance-bound collection of grade records for one source archive."""

    schema_version: Literal["dermamap-acne-case-grading.1"] = GRADING_SCHEMA_VERSION
    source_id: str
    source_revision: str
    annotation_guide_version: str
    annotation_guide_sha256: str
    grading_tool_version: str
    ontology_version: Literal["dermamap-indian-acne-visible-evidence.1"] = ONTOLOGY_VERSION
    ontology_fingerprint: str = ONTOLOGY_FINGERPRINT
    records: tuple[CaseGradeRecord, ...]

    @field_validator("source_id", "source_revision", "annotation_guide_version")
    @classmethod
    def _identifier(cls, value: str, info: Any) -> str:
        if _IDENTIFIER_PATTERN.fullmatch(value) is None:
            raise ValueError(f"{info.field_name} must be a canonical identifier")
        return value

    @field_validator("grading_tool_version")
    @classmethod
    def _tool_identifier(cls, value: str) -> str:
        if _IDENTIFIER_PATTERN.fullmatch(value) is None:
            raise ValueError("grading_tool_version must be a canonical identifier")
        return value

    @field_validator("annotation_guide_sha256", "ontology_fingerprint")
    @classmethod
    def _sha256(cls, value: str, info: Any) -> str:
        if _SHA256_PATTERN.fullmatch(value) is None:
            raise ValueError(f"{info.field_name} must be a lowercase SHA-256")
        return value

    @model_validator(mode="after")
    def _sheet_contract(self) -> CaseGradingSheet:
        if self.ontology_fingerprint != ONTOLOGY_FINGERPRINT:
            raise ValueError("ontology_fingerprint does not match the clean ontology")
        if not self.records:
            raise ValueError("a grading sheet requires at least one record")
        if len(self.records) > MAX_GRADE_RECORDS:
            raise ValueError("grading sheet exceeds its record limit")
        keys = [(record.case_id, record.grader_id) for record in self.records]
        if len(keys) != len(set(keys)):
            raise ValueError("one grader cannot grade the same case twice")
        ordered = sorted(keys)
        if keys != ordered:
            raise ValueError("records must be sorted by (case_id, grader_id)")
        return self

    @property
    def grader_ids(self) -> tuple[str, ...]:
        return tuple(sorted({record.grader_id for record in self.records}))

    @property
    def case_ids(self) -> tuple[str, ...]:
        return tuple(sorted({record.case_id for record in self.records}))

    def records_for_case(self, case_id: str) -> tuple[CaseGradeRecord, ...]:
        return tuple(record for record in self.records if record.case_id == case_id)

    def double_graded_case_ids(self) -> tuple[str, ...]:
        return tuple(
            case_id
            for case_id in self.case_ids
            if sum(1 for record in self.records if record.case_id == case_id) >= 2
        )


ADJUDICATION_GRADER_ID: Final = "adjudicated"


def consensus_case_grades(
    records: Sequence[CaseGradeRecord],
) -> tuple[dict[str, CaseGradeRecord], tuple[str, ...]]:
    """Resolve one training-grade per case, without inventing agreement.

    Resolution order per case: an explicit ``adjudicated`` grader record wins;
    otherwise a single assessable record stands; otherwise unanimous assessable
    records stand (first grader's record is returned as the exemplar).
    Disagreeing multi-grader cases are returned in the second element and must
    be adjudicated by a human before training.
    """

    by_case: dict[str, list[CaseGradeRecord]] = {}
    for record in records:
        by_case.setdefault(record.case_id, []).append(record)

    resolved: dict[str, CaseGradeRecord] = {}
    needs_adjudication: list[str] = []
    for case_id in sorted(by_case):
        case_records = tuple(sorted(by_case[case_id], key=lambda item: item.grader_id))
        adjudicated = tuple(
            record for record in case_records if record.grader_id == ADJUDICATION_GRADER_ID
        )
        if adjudicated:
            if adjudicated[0].assessable:
                resolved[case_id] = adjudicated[0]
            continue
        assessable = tuple(record for record in case_records if record.assessable)
        if not assessable:
            continue
        grades = {
            (
                record.iga,
                record.pih_burden,
                record.scar_present,
                record.predominant_morphology,
            )
            for record in assessable
        }
        if len(grades) == 1:
            resolved[case_id] = assessable[0]
        else:
            needs_adjudication.append(case_id)
    return resolved, tuple(needs_adjudication)


def _parse_int_field(value: str, *, name: str, mapping: Mapping[int, Any]) -> Any:
    text = value.strip()
    if not text.lstrip("-").isdigit():
        raise GradingContractViolation(f"{name} must be an integer, got {value!r}")
    number = int(text)
    if number not in mapping:
        raise GradingContractViolation(f"{name} must be in [0, {len(mapping) - 1}], got {number}")
    return mapping[number]


def _parse_bool_field(value: str, *, name: str) -> bool:
    text = value.strip().lower()
    if text in {"true", "1", "yes"}:
        return True
    if text in {"false", "0", "no"}:
        return False
    raise GradingContractViolation(f"{name} must be true or false, got {value!r}")


def parse_grade_csv(text: str) -> tuple[CaseGradeRecord, ...]:
    """Parse the clinician grade CSV into validated records.

    The header must match :data:`GRADE_CSV_HEADER` exactly.  ``iga`` accepts
    ``NA`` (case not assessable; requires notes and empty grade columns).
    """

    if not isinstance(text, str):
        raise GradingContractViolation("grade CSV must be text")
    reader = csv.reader(io.StringIO(text))
    try:
        header = next(reader)
    except StopIteration as exc:
        raise GradingContractViolation("grade CSV is empty") from exc
    if tuple(item.strip() for item in header) != GRADE_CSV_HEADER:
        raise GradingContractViolation(
            f"grade CSV header must be exactly: {','.join(GRADE_CSV_HEADER)}"
        )
    records: list[CaseGradeRecord] = []
    for line_number, row in enumerate(reader, start=2):
        if not row or all(not cell.strip() for cell in row):
            continue
        if len(row) != len(GRADE_CSV_HEADER):
            raise GradingContractViolation(
                f"line {line_number}: expected {len(GRADE_CSV_HEADER)} columns, got {len(row)}"
            )
        (
            case_id,
            grader_id,
            iga_raw,
            pih_raw,
            scar_present_raw,
            scar_type_raw,
            morphology_raw,
            notes,
        ) = (cell.strip() for cell in row)
        try:
            if iga_raw.upper() == "NA":
                for name, cell in (
                    ("pih_burden", pih_raw),
                    ("scar_present", scar_present_raw),
                    ("scar_type", scar_type_raw),
                    ("predominant_morphology", morphology_raw),
                ):
                    if cell:
                        raise GradingContractViolation(f"{name} must be empty when iga is NA")
                record = CaseGradeRecord(
                    case_id=case_id,
                    grader_id=grader_id,
                    assessable=False,
                    iga=None,
                    pih_burden=None,
                    scar_present=None,
                    scar_type=None,
                    predominant_morphology=None,
                    notes=notes,
                )
            else:
                scar_present = _parse_bool_field(scar_present_raw, name="scar_present")
                scar_type: ScarType | None = None
                if scar_type_raw:
                    try:
                        scar_type = ScarType(scar_type_raw)
                    except ValueError as exc:
                        raise GradingContractViolation(
                            f"unknown scar_type {scar_type_raw!r}"
                        ) from exc
                try:
                    morphology = PredominantMorphology(morphology_raw)
                except ValueError as exc:
                    raise GradingContractViolation(
                        f"unknown predominant_morphology {morphology_raw!r}"
                    ) from exc
                record = CaseGradeRecord(
                    case_id=case_id,
                    grader_id=grader_id,
                    assessable=True,
                    iga=_parse_int_field(iga_raw, name="iga", mapping=_IGA_BY_INT),
                    pih_burden=_parse_int_field(pih_raw, name="pih_burden", mapping=_PIH_BY_INT),
                    scar_present=scar_present,
                    scar_type=scar_type,
                    predominant_morphology=morphology,
                    notes=notes,
                )
        except ValidationError as exc:
            raise GradingContractViolation(f"line {line_number}: {exc}") from exc
        except GradingContractViolation as exc:
            raise GradingContractViolation(f"line {line_number}: {exc}") from exc
        records.append(record)
    if not records:
        raise GradingContractViolation("grade CSV contains no records")
    if len(records) > MAX_GRADE_RECORDS:
        raise GradingContractViolation("grade CSV exceeds its record limit")
    keys = [(record.case_id, record.grader_id) for record in records]
    if len(keys) != len(set(keys)):
        duplicates = sorted({key for key in keys if keys.count(key) > 1})
        raise GradingContractViolation(f"duplicate (case_id, grader_id) rows: {duplicates}")
    return tuple(sorted(records, key=lambda record: (record.case_id, record.grader_id)))


def grade_records_to_csv(records: Sequence[CaseGradeRecord]) -> str:
    """Serialize records back to the canonical clinician CSV format."""

    stream = io.StringIO()
    writer = csv.writer(stream, lineterminator="\n")
    writer.writerow(GRADE_CSV_HEADER)
    for record in sorted(records, key=lambda item: (item.case_id, item.grader_id)):
        if record.assessable:
            assert record.iga is not None and record.pih_burden is not None
            writer.writerow(
                [
                    record.case_id,
                    record.grader_id,
                    str(severity_grade_index(record.iga)),
                    str(pih_burden_index(record.pih_burden)),
                    "true" if record.scar_present else "false",
                    "" if record.scar_type is None else record.scar_type.value,
                    (
                        ""
                        if record.predominant_morphology is None
                        else record.predominant_morphology.value
                    ),
                    record.notes,
                ]
            )
        else:
            writer.writerow([record.case_id, record.grader_id, "NA", "", "", "", "", record.notes])
    return stream.getvalue()


def parse_grading_sheet_json(value: str | bytes) -> CaseGradingSheet:
    """Validate one canonical grading-sheet JSON document."""

    if isinstance(value, bytes):
        try:
            text = value.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise GradingContractViolation("grading sheet must be UTF-8") from exc
    elif isinstance(value, str):
        text = value
    else:
        raise GradingContractViolation("grading sheet must be str or bytes")
    try:
        sheet = CaseGradingSheet.model_validate_json(text)
    except ValidationError as exc:
        raise GradingContractViolation(f"grading sheet contract violation: {exc}") from exc
    return sheet
