"""Strict JSON receipt schema for one immutable model release."""

from __future__ import annotations

import re
from datetime import datetime
from enum import StrEnum
from pathlib import PurePosixPath
from typing import Annotated, Final, Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StringConstraints,
    field_validator,
    model_validator,
)

SHA256_PATTERN: Final = re.compile(r"^[0-9a-f]{64}$")
RELEASE_ID_PATTERN: Final = re.compile(r"^[a-z0-9][a-z0-9._-]{2,79}$")
PORTABLE_PATH_PATTERN: Final = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._/-]{0,239}$")

Sha256 = Annotated[str, StringConstraints(pattern=SHA256_PATTERN.pattern)]
ReleaseId = Annotated[str, StringConstraints(pattern=RELEASE_ID_PATTERN.pattern)]


class ArtifactName(StrEnum):
    """Artifacts required to reproduce and interpret one frozen release."""

    SOURCE_CODE = "source_code"
    DEPENDENCY_LOCK = "dependency_lock"
    TRAINING_RECEIPT = "training_receipt"
    SOURCE_LINEAGE = "source_lineage"
    ONTOLOGY = "ontology"
    PREPROCESSING = "preprocessing"
    MODEL_WEIGHTS = "model_weights"
    POSTPROCESSING = "postprocessing"
    CALIBRATION = "calibration"
    ABSTENTION_POLICY = "abstention_policy"
    FROZEN_EVALUATION = "frozen_evaluation"
    EVALUATION_CONFIG = "evaluation_config"
    EVALUATION_REPORT = "evaluation_report"
    EVALUATION_ARTIFACT_MANIFEST = "evaluation_artifact_manifest"
    EVALUATION_DATASET_MANIFEST = "evaluation_dataset_manifest"
    EVALUATION_CASES = "evaluation_cases"
    EVALUATION_CASE_INDEX = "evaluation_case_index"
    PREDICTION_LEDGER = "prediction_ledger"


REQUIRED_ARTIFACTS: Final = frozenset(ArtifactName)


class ReleaseRole(StrEnum):
    """Explicit contexts in which an approved package may be evaluated."""

    RESEARCH_EVIDENCE = "research_evidence"
    CUSTOMER_EVALUATION = "customer_evaluation"
    CLINICIAN_EVALUATION = "clinician_evaluation"


class ReleaseDecision(StrEnum):
    APPROVED = "approved"
    REJECTED = "rejected"


class ArtifactReceipt(BaseModel):
    """Digest and byte length for one regular file inside the package."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    path: str
    size_bytes: int = Field(ge=1, le=34_359_738_368)
    sha256: Sha256

    @field_validator("path")
    @classmethod
    def validate_portable_relative_path(cls, value: str) -> str:
        if PORTABLE_PATH_PATTERN.fullmatch(value) is None or "\\" in value:
            raise ValueError("artifact path must be a portable relative POSIX path")
        path = PurePosixPath(value)
        if path.is_absolute() or path.as_posix() != value:
            raise ValueError("artifact path must be normalized and relative")
        if any(part in {"", ".", ".."} or part.startswith(".") for part in path.parts):
            raise ValueError("artifact path contains a forbidden component")
        return value


class ReleaseCapabilities(BaseModel):
    """Feature flags declared by the release, including locked safety flags."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    lesion_localization: bool = False
    lesion_state_classification: bool = False
    active_acne_subtyping: bool = False
    visible_attribute_estimation: bool = False
    scar_region_mapping: bool = False
    quality_abstention: bool = False
    clinical_diagnosis: bool = False
    treatment_recommendation: bool = False
    metric_depth: bool = False

    @model_validator(mode="after")
    def reject_unsupported_clinical_capabilities(self) -> ReleaseCapabilities:
        if self.clinical_diagnosis:
            raise ValueError("clinical diagnosis is not a supported release capability")
        if self.treatment_recommendation:
            raise ValueError("treatment recommendation is not a supported release capability")
        if self.metric_depth:
            raise ValueError("metric depth is not supported from an ordinary RGB image")
        return self


class ReleaseApproval(BaseModel):
    """Auditable approval assertion; cryptographic signer identity is external."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    decision: ReleaseDecision
    approved_at: datetime
    approved_by: str = Field(min_length=3, max_length=160)
    permitted_roles: tuple[ReleaseRole, ...] = ()
    evidence_reference: str = Field(min_length=3, max_length=240)

    @field_validator("approved_at")
    @classmethod
    def require_timezone(cls, value: datetime) -> datetime:
        if value.tzinfo is None or value.utcoffset() is None:
            raise ValueError("approved_at must include a timezone")
        return value

    @model_validator(mode="after")
    def validate_decision_scope(self) -> ReleaseApproval:
        if self.decision is ReleaseDecision.APPROVED and not self.permitted_roles:
            raise ValueError("an approved release must declare at least one permitted role")
        if self.decision is ReleaseDecision.REJECTED and self.permitted_roles:
            raise ValueError("a rejected release cannot declare permitted roles")
        if len(self.permitted_roles) != len(set(self.permitted_roles)):
            raise ValueError("permitted_roles cannot contain duplicates")
        return self


class PromotionCapabilityGates(BaseModel):
    """Independent promotion assertions that must all pass before runtime use.

    These booleans remain untrusted claims until an external approval verifier
    validates the exact receipt digest against an operator-controlled trust
    root. Literal ``True`` fields make omitted or failed gates impossible to
    reinterpret as a successful promotion.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    localization_gate_passed: Literal[True]
    classification_gate_passed: Literal[True]
    calibration_gate_passed: Literal[True]
    abstention_gate_passed: Literal[True]
    subgroup_gate_passed: Literal[True]
    data_rights_gate_passed: Literal[True]
    protected_challenge_exclusion_gate_passed: Literal[True]
    software_fixture_exclusion_gate_passed: Literal[True]


class PromotionEvidenceBinding(BaseModel):
    """Digest bindings for the evidence an independent approver evaluated."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: Literal["dermamap.promotion-evidence-binding.v2"]
    training_purpose: Literal["model_development"]
    quantitative_evaluation_run_kind: Literal["admitted_locked_test"]
    training_receipt_sha256: Sha256
    source_lineage_sha256: Sha256
    model_weights_sha256: Sha256
    frozen_evaluation_binding_sha256: Sha256
    evaluation_config_sha256: Sha256
    evaluation_report_sha256: Sha256
    evaluation_artifact_manifest_sha256: Sha256
    evaluation_dataset_manifest_artifact_sha256: Sha256
    evaluation_dataset_file_manifest_sha256: Sha256
    evaluation_cases_sha256: Sha256
    evaluation_case_index_sha256: Sha256
    prediction_ledger_sha256: Sha256
    protected_challenge_images_used: Literal[False] = False
    software_fixture_only: Literal[False] = False
    capability_gates: PromotionCapabilityGates


class ReleaseReceipt(BaseModel):
    """Complete immutable receipt for a deployable package candidate."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: Literal["dermamap.model-release-receipt.v2"]
    release_id: ReleaseId
    created_at: datetime
    model_contract: Literal["dermamap.hybrid-acne-evidence.v1"]
    ontology_schema: Literal["dermamap.acne-ontology.v2"]
    capabilities: ReleaseCapabilities
    approval: ReleaseApproval
    promotion_evidence: PromotionEvidenceBinding
    artifacts: dict[ArtifactName, ArtifactReceipt]

    @field_validator("created_at")
    @classmethod
    def require_created_timezone(cls, value: datetime) -> datetime:
        if value.tzinfo is None or value.utcoffset() is None:
            raise ValueError("created_at must include a timezone")
        return value

    @model_validator(mode="after")
    def require_complete_unique_artifact_set(self) -> ReleaseReceipt:
        names = set(self.artifacts)
        missing = REQUIRED_ARTIFACTS - names
        if missing:
            missing_names = ", ".join(sorted(item.value for item in missing))
            raise ValueError(f"release receipt is missing required artifacts: {missing_names}")
        paths = [receipt.path.casefold() for receipt in self.artifacts.values()]
        if len(paths) != len(set(paths)):
            raise ValueError("artifact paths must be unique, including case-folded names")
        if self.approval.approved_at < self.created_at:
            raise ValueError("release approval cannot predate release creation")
        bound_digests = {
            ArtifactName.TRAINING_RECEIPT: self.promotion_evidence.training_receipt_sha256,
            ArtifactName.SOURCE_LINEAGE: self.promotion_evidence.source_lineage_sha256,
            ArtifactName.MODEL_WEIGHTS: self.promotion_evidence.model_weights_sha256,
            ArtifactName.FROZEN_EVALUATION: (
                self.promotion_evidence.frozen_evaluation_binding_sha256
            ),
            ArtifactName.EVALUATION_CONFIG: self.promotion_evidence.evaluation_config_sha256,
            ArtifactName.EVALUATION_REPORT: self.promotion_evidence.evaluation_report_sha256,
            ArtifactName.EVALUATION_ARTIFACT_MANIFEST: (
                self.promotion_evidence.evaluation_artifact_manifest_sha256
            ),
            ArtifactName.EVALUATION_DATASET_MANIFEST: (
                self.promotion_evidence.evaluation_dataset_manifest_artifact_sha256
            ),
            ArtifactName.EVALUATION_CASES: self.promotion_evidence.evaluation_cases_sha256,
            ArtifactName.EVALUATION_CASE_INDEX: (
                self.promotion_evidence.evaluation_case_index_sha256
            ),
            ArtifactName.PREDICTION_LEDGER: self.promotion_evidence.prediction_ledger_sha256,
        }
        mismatched = [
            name.value
            for name, expected_digest in bound_digests.items()
            if self.artifacts[name].sha256 != expected_digest
        ]
        if mismatched:
            raise ValueError(
                "promotion evidence digests do not match artifact receipts: "
                + ", ".join(sorted(mismatched))
            )
        return self
