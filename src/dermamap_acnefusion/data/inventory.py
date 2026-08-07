"""Cohort inventory and frozen-split contracts for the governed archive.

The inventory CSV is produced by ``tools/build_cohort_inventory.py`` in the
governed store; the frozen splits live in ``governance/frozen_splits.v1.json``.
This module gives the rest of the system a validated, read-only view of both,
and enforces the patient-role boundary whenever cases are selected for work.
"""

from __future__ import annotations

import csv
import io
import re
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

from .manifests import DatasetPolicyError

INVENTORY_SCHEMA_VERSION = "dermamap.cohort-inventory.v1"
SPLIT_SCHEMA_VERSION = "dermamap.frozen-patient-splits.v1"

_SHA256 = re.compile(r"^[0-9a-f]{64}$")
_IDENTIFIER = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:-]{0,255}$")


class InventoryContractError(DatasetPolicyError):
    """Raised when the cohort inventory or frozen splits are inconsistent."""


class ViewRole(StrEnum):
    FRONTAL = "frontal"
    OBLIQUE_A = "oblique_a"
    OBLIQUE_B = "oblique_b"
    UNKNOWN = "unknown"


class CaseAssessability(StrEnum):
    FULL = "full"
    GRADE_ONLY = "grade_only"


class ToneConfidence(StrEnum):
    HIGH = "high"
    MEDIUM = "medium"
    LOW = "low"


class SplitRole(StrEnum):
    TRAIN = "train"
    VALIDATION = "validation"
    LOCKED_TEST = "locked_test"


class CohortImageRecord(BaseModel):
    """One measured archive image; hashes and scalars only, never pixels."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    case_id: str
    view_index: str
    view_role: ViewRole
    relative_path: str
    encoded_sha256: str
    canonical_sha256: str
    encoded_bytes: int = Field(ge=1)
    width_px: int = Field(ge=1)
    height_px: int = Field(ge=1)
    megapixels: float = Field(ge=0.0)
    focus_laplacian_var: float = Field(ge=0.0)
    mean_luma: float = Field(ge=0.0, le=255.0)
    # ITA is computed with atan2, so a non-physical negative skin b* (which
    # a white-balance overshoot can produce) yields magnitudes above 90.
    # Those readings are retained and flagged rather than silently clamped.
    ita_raw_degrees: float = Field(ge=-180.0, le=180.0)
    tone_group_raw: str
    ita_corrected_degrees: float = Field(ge=-180.0, le=180.0)
    tone_group_corrected: str
    illumination_stage: str
    illumination_applied: bool
    gain_r: float = Field(gt=0.0)
    gain_g: float = Field(gt=0.0)
    gain_b: float = Field(gt=0.0)

    @field_validator("case_id")
    @classmethod
    def _case_identifier(cls, value: str) -> str:
        if _IDENTIFIER.fullmatch(value) is None:
            raise ValueError("case_id must be a canonical identifier")
        return value

    @field_validator("encoded_sha256", "canonical_sha256")
    @classmethod
    def _hash(cls, value: str) -> str:
        if _SHA256.fullmatch(value) is None:
            raise ValueError("inventory hashes must be lowercase SHA-256")
        return value


@dataclass(frozen=True, slots=True)
class CohortCase:
    """All measured views of one patient case plus derived case facts."""

    case_id: str
    views: tuple[CohortImageRecord, ...]

    @property
    def frontal(self) -> CohortImageRecord | None:
        for view in self.views:
            if view.view_role is ViewRole.FRONTAL:
                return view
        return None

    @property
    def assessability(self) -> CaseAssessability:
        frontal = self.frontal
        reference = frontal if frontal is not None else self.views[0]
        if reference.focus_laplacian_var < 25.0:
            return CaseAssessability.GRADE_ONLY
        return CaseAssessability.FULL

    @property
    def tone_groups_observed(self) -> tuple[str, ...]:
        """Distinct per-view tone bands, measured on uncorrected pixels."""

        return tuple(sorted({view.tone_group_raw for view in self.views}))

    @property
    def tone_confidence(self) -> ToneConfidence:
        """Cross-view agreement of the tone band; the honest reliability flag.

        Only ``high`` cases (all views agreeing) should ever back a per-tone
        subgroup claim. On the current cohort most cases do not reach that
        bar, which is a capture-protocol problem, not a modelling one.
        """

        distinct = len(self.tone_groups_observed)
        if distinct == 1:
            return ToneConfidence.HIGH
        if distinct == 2:
            return ToneConfidence.MEDIUM
        return ToneConfidence.LOW

    @property
    def median_ita_degrees(self) -> float:
        """Case-level ITA: median across views, more stable than any one view."""

        values = sorted(view.ita_raw_degrees for view in self.views)
        middle = len(values) // 2
        if len(values) % 2:
            return values[middle]
        return (values[middle - 1] + values[middle]) / 2.0

    @property
    def skin_tone_bin(self) -> str:
        """Case tone band from the median-of-views ITA.

        Aggregating before binning is deliberate: a single view's band flips
        readily under ambient lighting, while the case median does not.
        Consumers must still gate on :attr:`tone_confidence`.
        """

        from dermamap_acnefusion.inference.preprocessing import ita_tone_group

        return ita_tone_group(self.median_ita_degrees)


class CohortInventory:
    """Validated cohort inventory grouped by patient case."""

    def __init__(self, records: tuple[CohortImageRecord, ...]) -> None:
        if not records:
            raise InventoryContractError("cohort inventory cannot be empty")
        encoded = [record.encoded_sha256 for record in records]
        if len(encoded) != len(set(encoded)):
            raise InventoryContractError("inventory contains duplicate encoded hashes")
        paths = [record.relative_path for record in records]
        if len(paths) != len(set(paths)):
            raise InventoryContractError("inventory contains duplicate image paths")
        grouped: dict[str, list[CohortImageRecord]] = {}
        for record in records:
            grouped.setdefault(record.case_id, []).append(record)
        self._cases = {
            case_id: CohortCase(
                case_id=case_id,
                views=tuple(sorted(views, key=lambda item: item.view_index)),
            )
            for case_id, views in grouped.items()
        }
        self.records = records

    def __len__(self) -> int:
        return len(self._cases)

    @property
    def case_ids(self) -> tuple[str, ...]:
        def sort_key(case_id: str) -> tuple[int, str]:
            return (0, f"{int(case_id):08d}") if case_id.isdigit() else (1, case_id)

        return tuple(sorted(self._cases, key=sort_key))

    def case(self, case_id: str) -> CohortCase:
        try:
            return self._cases[case_id]
        except KeyError as exc:
            raise InventoryContractError(f"unknown case_id: {case_id}") from exc


def load_cohort_inventory(csv_path: Path) -> CohortInventory:
    """Read and validate the measured inventory CSV from the governed store."""

    if csv_path.is_symlink() or not csv_path.is_file():
        raise InventoryContractError("inventory CSV must be a regular file")
    text = csv_path.read_text(encoding="utf-8")
    reader = csv.DictReader(io.StringIO(text))
    records: list[CohortImageRecord] = []
    for line_number, row in enumerate(reader, start=2):
        try:
            records.append(
                CohortImageRecord.model_validate(
                    {
                        **row,
                        "encoded_bytes": int(row["encoded_bytes"]),
                        "width_px": int(row["width_px"]),
                        "height_px": int(row["height_px"]),
                        "megapixels": float(row["megapixels"]),
                        "focus_laplacian_var": float(row["focus_laplacian_var"]),
                        "mean_luma": float(row["mean_luma"]),
                        "ita_raw_degrees": float(row["ita_raw_degrees"]),
                        "ita_corrected_degrees": float(row["ita_corrected_degrees"]),
                        "illumination_applied": row["illumination_applied"] == "True",
                        "gain_r": float(row["gain_r"]),
                        "gain_g": float(row["gain_g"]),
                        "gain_b": float(row["gain_b"]),
                    }
                )
            )
        except (KeyError, ValueError, ValidationError) as exc:
            raise InventoryContractError(f"inventory line {line_number}: {exc}") from exc
    return CohortInventory(tuple(records))


class FrozenSplitCase(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    role: SplitRole
    views: dict[str, str]

    @field_validator("views")
    @classmethod
    def _view_hashes(cls, value: dict[str, str]) -> dict[str, str]:
        if not value:
            raise ValueError("every split case requires at least one view hash")
        for name, digest in value.items():
            if _SHA256.fullmatch(digest) is None:
                raise ValueError(f"view {name} hash must be lowercase SHA-256")
        return value


class FrozenSplits(BaseModel):
    """Immutable patient-role assignment; the split boundary of record."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: Literal["dermamap.frozen-patient-splits.v1"] = SPLIT_SCHEMA_VERSION
    source_id: str
    archive_root_basis: str
    policy_status: Literal["active"]
    seed: int
    created_date: str
    stratification: str
    refreeze_policy: str
    revision_history: tuple[dict[str, str], ...] = ()
    role_counts: dict[str, int]
    cases: dict[str, FrozenSplitCase]

    def role_of(self, case_id: str) -> SplitRole:
        try:
            return self.cases[case_id].role
        except KeyError as exc:
            raise InventoryContractError(f"case {case_id} is not in the frozen splits") from exc

    def case_ids_for_role(self, role: SplitRole) -> tuple[str, ...]:
        def sort_key(case_id: str) -> tuple[int, str]:
            return (0, f"{int(case_id):08d}") if case_id.isdigit() else (1, case_id)

        return tuple(
            sorted(
                (case_id for case_id, entry in self.cases.items() if entry.role is role),
                key=sort_key,
            )
        )


def load_frozen_splits(path: Path) -> FrozenSplits:
    if path.is_symlink() or not path.is_file():
        raise InventoryContractError("frozen splits must be a regular file")
    try:
        splits = FrozenSplits.model_validate_json(path.read_text(encoding="utf-8"))
    except (OSError, ValueError, ValidationError) as exc:
        raise InventoryContractError(f"frozen splits are invalid: {exc}") from exc
    observed = {role.value: len(splits.case_ids_for_role(role)) for role in SplitRole}
    if observed != splits.role_counts:
        raise InventoryContractError("frozen split role counts do not match assignments")
    return splits


def assert_inventory_matches_splits(
    inventory: CohortInventory,
    splits: FrozenSplits,
) -> None:
    """Every case must appear in both, with identical encoded view hashes."""

    inventory_ids = set(inventory.case_ids)
    split_ids = set(splits.cases)
    if inventory_ids != split_ids:
        missing = sorted(inventory_ids ^ split_ids)[:10]
        raise InventoryContractError(f"inventory and splits disagree on cases: {missing}")
    for case_id in inventory.case_ids:
        case = inventory.case(case_id)
        split_views = splits.cases[case_id].views
        inventory_views = {
            Path(view.relative_path).name: view.encoded_sha256 for view in case.views
        }
        if inventory_views != split_views:
            raise InventoryContractError(
                f"case {case_id}: split view hashes do not match the inventory"
            )
