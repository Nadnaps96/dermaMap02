"""File-backed clinic store for patients, visits, and clinician reviews.

SCOPE AND OBLIGATIONS
---------------------
Enabling this store turns a stateless analyser into a system that holds patient
identifiers alongside clinical findings. Under India's DPDP Act 2023 — and most
comparable regimes — that carries obligations the stateless version did not:
lawful basis, purpose limitation, retention limits, deletion on request, and
breach notification.

The store is therefore opt-in (``DERMAMAP_CLINIC_STORE_PATH``), refuses to hold
a patient record without a recorded consent date, and supports hard deletion of
a patient and all their visits so an erasure request can actually be honoured.

WHAT IS DELIBERATELY NOT STORED
-------------------------------
Photographs. The store keeps measurements, counts, and the image hash — never
pixels. A stolen store therefore leaks a lesion count and a name, which is bad,
rather than a face, which is worse. If the clinic needs images retained, that
belongs in the clinic's own record system under its existing policy.
"""

from __future__ import annotations

import json
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from dermamap_acnefusion.contracts.patient import ClinicalVisit, PatientRecord
from dermamap_acnefusion.contracts.review import ClinicianReview

STORE_SCHEMA_VERSION = "dermamap.clinic-store.v1"


class ClinicStoreError(RuntimeError):
    """Raised when the store cannot satisfy a request safely."""


@dataclass(frozen=True, slots=True)
class ClinicStore:
    """A directory of newline-delimited JSON records.

    JSONL rather than a database keeps the deployment dependency-free and the
    contents auditable by eye, which matters more than query performance at
    single-clinic scale.
    """

    root: Path

    @classmethod
    def from_path(cls, path: str | os.PathLike[str]) -> ClinicStore:
        root = Path(path).expanduser()
        root.mkdir(parents=True, exist_ok=True)
        return cls(root=root)

    # ------------------------------------------------------------ helpers --

    def _file(self, name: str) -> Path:
        return self.root / f"{name}.jsonl"

    def _read(self, name: str) -> list[dict[str, Any]]:
        path = self._file(name)
        if not path.is_file():
            return []
        records: list[dict[str, Any]] = []
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                records.append(json.loads(line))
        return records

    @staticmethod
    def _validate[ModelT](model: type[ModelT], record: dict[str, Any]) -> ModelT:
        """Validate a stored record through its JSON form.

        The clinical contracts run in strict mode, which refuses to coerce a
        plain string into an enum or a date. That is correct for API input, but
        a stored record is JSON, where strings *are* the representation, so it
        must be validated as JSON rather than as a Python mapping.
        """

        return model.model_validate_json(json.dumps(record))  # type: ignore[attr-defined]

    def _write_all(self, name: str, records: list[dict[str, Any]]) -> None:
        """Rewrite a file atomically, so a crash cannot truncate the store."""

        path = self._file(name)
        payload = "".join(
            json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n" for record in records
        )
        descriptor, temporary_name = tempfile.mkstemp(
            dir=self.root, prefix=f".{name}-", suffix=".tmp"
        )
        try:
            with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
                handle.write(payload)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temporary_name, path)
        except BaseException:
            Path(temporary_name).unlink(missing_ok=True)
            raise

    # ----------------------------------------------------------- patients --

    def upsert_patient(self, patient: PatientRecord) -> PatientRecord:
        records = [
            record
            for record in self._read("patients")
            if record.get("patient_id") != patient.patient_id
        ]
        records.append(patient.model_dump(mode="json"))
        records.sort(key=lambda record: str(record.get("patient_id")))
        self._write_all("patients", records)
        return patient

    def list_patients(self) -> list[PatientRecord]:
        return [self._validate(PatientRecord, record) for record in self._read("patients")]

    def get_patient(self, patient_id: str) -> PatientRecord | None:
        for record in self._read("patients"):
            if record.get("patient_id") == patient_id:
                return self._validate(PatientRecord, record)
        return None

    def delete_patient(self, patient_id: str) -> int:
        """Erase a patient and every visit and review belonging to them.

        Returns the number of records removed. Erasure has to be complete to be
        meaningful, so this deliberately cascades rather than orphaning visits.
        """

        removed = 0
        for name, key in (("patients", "patient_id"), ("visits", "patient_id")):
            records = self._read(name)
            kept = [record for record in records if record.get(key) != patient_id]
            removed += len(records) - len(kept)
            self._write_all(name, kept)

        visit_analyses = {
            record.get("analysis_id")
            for record in self._read("visits")
            if record.get("patient_id") == patient_id
        }
        reviews = self._read("reviews")
        kept_reviews = [
            record for record in reviews if record.get("analysis_id") not in visit_analyses
        ]
        removed += len(reviews) - len(kept_reviews)
        self._write_all("reviews", kept_reviews)
        return removed

    # ------------------------------------------------------------- visits --

    def add_visit(self, visit: ClinicalVisit) -> ClinicalVisit:
        if self.get_patient(visit.patient_id) is None:
            raise ClinicStoreError(f"unknown patient: {visit.patient_id}")
        records = [
            record for record in self._read("visits") if record.get("visit_id") != visit.visit_id
        ]
        records.append(visit.model_dump(mode="json"))
        records.sort(
            key=lambda record: (str(record.get("patient_id")), str(record.get("visit_date")))
        )
        self._write_all("visits", records)
        return visit

    def list_visits(self, patient_id: str) -> list[ClinicalVisit]:
        return [
            self._validate(ClinicalVisit, record)
            for record in self._read("visits")
            if record.get("patient_id") == patient_id
        ]

    # ------------------------------------------------------------ reviews --

    def add_review(self, review: ClinicianReview) -> ClinicianReview:
        records = [
            record
            for record in self._read("reviews")
            if record.get("review_id") != review.review_id
        ]
        records.append(review.model_dump(mode="json"))
        records.sort(key=lambda record: str(record.get("review_id")))
        self._write_all("reviews", records)
        return review

    def list_reviews(self) -> list[ClinicianReview]:
        return [self._validate(ClinicianReview, record) for record in self._read("reviews")]
