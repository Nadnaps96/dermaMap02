"""Fail-closed status and inference engine binding for a validated release."""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping
from enum import StrEnum
from pathlib import Path
from typing import Literal, Protocol, runtime_checkable

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    ValidationError,
    field_validator,
    model_validator,
)

from .schema import ReleaseCapabilities, ReleaseDecision, ReleaseRole, Sha256
from .validation import (
    ReleaseValidationError,
    ValidatedRelease,
    validate_production_promotion,
    validate_release_package,
)


class RuntimeState(StrEnum):
    RELEASE_NOT_CONFIGURED = "release_not_configured"
    RELEASE_INVALID = "release_invalid"
    RELEASE_REJECTED = "release_rejected"
    APPROVAL_UNVERIFIED = "approval_unverified"
    ROLE_NOT_APPROVED = "role_not_approved"
    ANALYSIS_DISABLED = "analysis_disabled"
    ENGINE_NOT_BOUND = "engine_not_bound"
    ENGINE_LOAD_FAILED = "engine_load_failed"
    ENGINE_RECEIPT_MISMATCH = "engine_receipt_mismatch"
    READY = "ready"


class RuntimePolicy(BaseModel):
    """Operator intent; it cannot weaken the immutable receipt requirements."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: Literal["dermamap.runtime-policy.v1"]
    requested_role: ReleaseRole
    analysis_requested: bool = False
    max_image_bytes: int = Field(default=20_971_520, ge=1_024, le=52_428_800)
    max_findings: int = Field(default=2_000, ge=1, le=10_000)


class ReleaseRuntimeStatus(BaseModel):
    """Stable JSON contract for backend health and frontend capability display."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    state: RuntimeState
    status_code: str
    message: str
    release_loaded: bool = False
    analysis_enabled: bool = False
    release_id: str | None = None
    receipt_sha256: Sha256 | None = None
    requested_role: ReleaseRole
    capabilities: ReleaseCapabilities = Field(default_factory=ReleaseCapabilities)
    approval_verified: bool = False
    approval_verifier_id: str | None = None
    approval_trust_root_id: str | None = None
    clinical_accuracy_established: Literal[False] = False
    physical_depth_supported: Literal[False] = False
    treatment_recommendation_supported: Literal[False] = False


class EngineEvidence(BaseModel):
    """Only evidence fields accepted from a receipt-bound model engine."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    findings: list[dict[str, object]] = Field(default_factory=list)
    abstained: bool
    abstention_reasons: list[str] = Field(default_factory=list, max_length=32)

    @field_validator("findings")
    @classmethod
    def reject_unsafe_finding_keys(
        cls,
        value: list[dict[str, object]],
    ) -> list[dict[str, object]]:
        forbidden = {
            "clinical_diagnosis",
            "diagnosis",
            "treatment",
            "treatment_recommendation",
            "physical_depth_mm",
            "depth_mm",
        }

        def walk(item: object) -> None:
            if isinstance(item, Mapping):
                for key, nested in item.items():
                    if str(key).casefold() in forbidden:
                        raise ValueError("engine evidence contains a forbidden clinical field")
                    walk(nested)
            elif isinstance(item, list):
                for nested in item:
                    walk(nested)

        walk(value)
        try:
            json.dumps(value, allow_nan=False)
        except (TypeError, ValueError) as exc:
            raise ValueError("engine findings must be finite JSON data") from exc
        return value


class EvidenceEnvelope(BaseModel):
    """Runtime-authored non-clinical response envelope."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    release_id: str
    receipt_sha256: Sha256
    findings: list[dict[str, object]]
    abstained: bool
    abstention_reasons: list[str]
    research_only: Literal[True] = True
    clinical_diagnosis: None = None
    treatment_recommendation: None = None
    physical_depth_mm: None = None


@runtime_checkable
class ReceiptBoundEngine(Protocol):
    """Minimal adapter contract for a future model-specific executor."""

    @property
    def bound_receipt_sha256(self) -> str:
        """Exact receipt digest used while creating this engine."""

    def analyze(self, image_bytes: bytes) -> Mapping[str, object]:
        """Return raw non-clinical evidence following ``EngineEvidence``."""


class ApprovalVerificationDecision(StrEnum):
    """Outcome returned by an external verifier."""

    VERIFIED = "verified"
    UNVERIFIED = "unverified"


class ApprovalVerification(BaseModel):
    """Trust-root result for the exact immutable release receipt.

    The runtime deliberately contains no signing keys and implements no
    cryptography. A deployment adapter must authenticate an external
    attestation (for example, through a reviewed Ed25519 or KMS verifier) and
    return this bound result.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: Literal["dermamap.approval-verification.v1"]
    decision: ApprovalVerificationDecision
    receipt_sha256: Sha256
    release_id: str = Field(min_length=3, max_length=80)
    evidence_reference: str = Field(min_length=3, max_length=240)
    verifier_id: str | None = Field(default=None, min_length=3, max_length=160)
    trust_root_id: str | None = Field(default=None, min_length=3, max_length=160)
    reason_code: str | None = Field(default=None, min_length=3, max_length=80)

    @model_validator(mode="after")
    def require_verified_identity_or_failure_reason(self) -> ApprovalVerification:
        if self.decision is ApprovalVerificationDecision.VERIFIED:
            if self.verifier_id is None or self.trust_root_id is None:
                raise ValueError("verified approval requires verifier and trust-root identifiers")
            if self.reason_code is not None:
                raise ValueError("verified approval cannot carry a failure reason")
        elif self.reason_code is None:
            raise ValueError("unverified approval requires a stable failure reason")
        return self


@runtime_checkable
class ApprovalVerifier(Protocol):
    """Deployment-owned verifier for an approval attestation and trust root."""

    def verify_approval(self, release: ValidatedRelease) -> ApprovalVerification:
        """Authenticate approval for the exact validated receipt digest."""


class RuntimeUnavailableError(RuntimeError):
    """Raised when analysis is attempted before every runtime gate is ready."""

    def __init__(self, status: ReleaseRuntimeStatus) -> None:
        super().__init__(status.message)
        self.status = status


def _status(
    *,
    state: RuntimeState,
    code: str,
    message: str,
    policy: RuntimePolicy,
    validated: ValidatedRelease | None = None,
    approval_verification: ApprovalVerification | None = None,
    analysis_enabled: bool = False,
) -> ReleaseRuntimeStatus:
    receipt = validated.receipt if validated is not None else None
    return ReleaseRuntimeStatus(
        state=state,
        status_code=code,
        message=message,
        release_loaded=validated is not None,
        analysis_enabled=analysis_enabled,
        release_id=receipt.release_id if receipt is not None else None,
        receipt_sha256=validated.receipt_sha256 if validated is not None else None,
        requested_role=policy.requested_role,
        capabilities=receipt.capabilities if receipt is not None else ReleaseCapabilities(),
        approval_verified=(
            approval_verification is not None
            and approval_verification.decision is ApprovalVerificationDecision.VERIFIED
        ),
        approval_verifier_id=(
            approval_verification.verifier_id
            if approval_verification is not None
            and approval_verification.decision is ApprovalVerificationDecision.VERIFIED
            else None
        ),
        approval_trust_root_id=(
            approval_verification.trust_root_id
            if approval_verification is not None
            and approval_verification.decision is ApprovalVerificationDecision.VERIFIED
            else None
        ),
    )


class InferenceRuntime:
    """Validated release plus exact-receipt engine binding."""

    def __init__(
        self,
        *,
        policy: RuntimePolicy,
        status: ReleaseRuntimeStatus,
        validated_release: ValidatedRelease | None = None,
        engine: ReceiptBoundEngine | None = None,
    ) -> None:
        self.policy = policy
        self.status = status
        self._validated_release = validated_release
        self._engine = engine

    @classmethod
    def from_package(
        cls,
        package_root: str | Path | None,
        *,
        policy: RuntimePolicy,
        engine: ReceiptBoundEngine | None = None,
        engine_loader: Callable[[ValidatedRelease], ReceiptBoundEngine] | None = None,
        approval_verifier: ApprovalVerifier | None = None,
    ) -> InferenceRuntime:
        if engine is not None and engine_loader is not None:
            raise ValueError("provide either an engine or an engine_loader, not both")
        if package_root is None or not str(package_root).strip():
            return cls(
                policy=policy,
                status=_status(
                    state=RuntimeState.RELEASE_NOT_CONFIGURED,
                    code="release_not_configured",
                    message="No checksum-bound model release package is configured.",
                    policy=policy,
                ),
            )
        try:
            validated = validate_release_package(package_root)
            validate_production_promotion(validated)
        except ReleaseValidationError as exc:
            return cls(
                policy=policy,
                status=_status(
                    state=RuntimeState.RELEASE_INVALID,
                    code=exc.code,
                    message=exc.message,
                    policy=policy,
                ),
            )

        approval = validated.receipt.approval
        active_engine = engine
        status: ReleaseRuntimeStatus | None = None
        approval_verification: ApprovalVerification | None = None
        if approval.decision is not ReleaseDecision.APPROVED:
            status = _status(
                state=RuntimeState.RELEASE_REJECTED,
                code="release_rejected",
                message="The checksum-valid release is not approved.",
                policy=policy,
                validated=validated,
            )
        elif approval_verifier is None:
            status = _status(
                state=RuntimeState.APPROVAL_UNVERIFIED,
                code="approval_verifier_not_configured",
                message=(
                    "The checksum-valid release approval has not been authenticated "
                    "against an external trust root."
                ),
                policy=policy,
                validated=validated,
            )
        else:
            try:
                candidate_verification = approval_verifier.verify_approval(validated)
                approval_verification = ApprovalVerification.model_validate(
                    candidate_verification,
                )
            except Exception:
                status = _status(
                    state=RuntimeState.APPROVAL_UNVERIFIED,
                    code="approval_verification_failed",
                    message=(
                        "The release approval could not be authenticated against "
                        "the configured trust root."
                    ),
                    policy=policy,
                    validated=validated,
                )
            if status is None and (
                approval_verification.decision is not ApprovalVerificationDecision.VERIFIED
                or approval_verification.receipt_sha256 != validated.receipt_sha256
                or approval_verification.release_id != validated.receipt.release_id
                or approval_verification.evidence_reference != approval.evidence_reference
            ):
                status = _status(
                    state=RuntimeState.APPROVAL_UNVERIFIED,
                    code="approval_unverified",
                    message=(
                        "The release approval is not verified for this exact receipt "
                        "and evidence reference."
                    ),
                    policy=policy,
                    validated=validated,
                )
        if status is None and policy.requested_role not in approval.permitted_roles:
            status = _status(
                state=RuntimeState.ROLE_NOT_APPROVED,
                code="role_not_approved",
                message="The requested runtime role is outside the release approval scope.",
                policy=policy,
                validated=validated,
                approval_verification=approval_verification,
            )
        elif status is None and not policy.analysis_requested:
            status = _status(
                state=RuntimeState.ANALYSIS_DISABLED,
                code="analysis_disabled_by_policy",
                message="The release is valid, but operator policy keeps analysis disabled.",
                policy=policy,
                validated=validated,
                approval_verification=approval_verification,
            )
        elif status is None:
            if active_engine is None and engine_loader is not None:
                try:
                    active_engine = engine_loader(validated)
                except Exception as exc:
                    error_code = getattr(exc, "code", "engine_load_failed")
                    error_message = getattr(
                        exc,
                        "message",
                        "The receipt-bound inference engine could not be loaded.",
                    )
                    if not isinstance(error_code, str) or not error_code:
                        error_code = "engine_load_failed"
                    if not isinstance(error_message, str) or not error_message:
                        error_message = "The receipt-bound inference engine could not be loaded."
                    status = _status(
                        state=RuntimeState.ENGINE_LOAD_FAILED,
                        code=error_code,
                        message=error_message,
                        policy=policy,
                        validated=validated,
                        approval_verification=approval_verification,
                    )
            if active_engine is None and status is None:
                status = _status(
                    state=RuntimeState.ENGINE_NOT_BOUND,
                    code="engine_not_bound",
                    message=(
                        "The release is valid, but no receipt-bound inference engine is loaded."
                    ),
                    policy=policy,
                    validated=validated,
                    approval_verification=approval_verification,
                )
            elif status is None and (
                active_engine is not None
                and active_engine.bound_receipt_sha256 != validated.receipt_sha256
            ):
                status = _status(
                    state=RuntimeState.ENGINE_RECEIPT_MISMATCH,
                    code="engine_receipt_mismatch",
                    message="The inference engine does not match the validated release receipt.",
                    policy=policy,
                    validated=validated,
                    approval_verification=approval_verification,
                )
            elif status is None and active_engine is not None:
                status = _status(
                    state=RuntimeState.READY,
                    code="ready",
                    message="Checksum-bound research evidence analysis is ready.",
                    policy=policy,
                    validated=validated,
                    approval_verification=approval_verification,
                    analysis_enabled=True,
                )
        if status is None:
            raise RuntimeError("runtime status assembly failed closed")
        return cls(
            policy=policy,
            status=status,
            validated_release=validated,
            engine=active_engine,
        )

    def analyze(self, image_bytes: bytes) -> EvidenceEnvelope:
        """Run a bound engine only after every release and policy gate passes."""

        if not self.status.analysis_enabled:
            raise RuntimeUnavailableError(self.status)
        if self._validated_release is None or self._engine is None:
            raise RuntimeUnavailableError(self.status)
        if not image_bytes:
            raise ValueError("image payload cannot be empty")
        if len(image_bytes) > self.policy.max_image_bytes:
            raise ValueError("image payload exceeds runtime policy")
        try:
            evidence = EngineEvidence.model_validate(self._engine.analyze(image_bytes))
        except ValidationError as exc:
            raise ValueError("inference engine returned invalid evidence") from exc
        if len(evidence.findings) > self.policy.max_findings:
            raise ValueError("inference engine returned too many findings")
        return EvidenceEnvelope(
            release_id=self._validated_release.receipt.release_id,
            receipt_sha256=self._validated_release.receipt_sha256,
            findings=evidence.findings,
            abstained=evidence.abstained,
            abstention_reasons=evidence.abstention_reasons,
        )
