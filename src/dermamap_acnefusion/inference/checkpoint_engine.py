"""Receipt-bound local checkpoint executor for hybrid visible-acne evidence.

The engine supports one owned, network-free architecture registration.  It
loads a weights-only checkpoint from a previously validated release, requires
an explicit trained-checkpoint attestation, and strictly loads every parameter.
Any missing or incompatible artifact prevents engine construction, so random
initialization can never become runtime evidence.
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping
from io import BytesIO
from typing import Literal

import torch
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    ValidationError,
    field_validator,
    model_validator,
)
from torch import Tensor, nn

from dermamap_acnefusion.contracts.ontology import (
    ONTOLOGY_FINGERPRINT,
    ONTOLOGY_VERSION,
    UncertaintyReason,
)
from dermamap_acnefusion.models import (
    ConvGlobalContextEncoder,
    HybridAcneFusion,
    HybridModelConfig,
)
from dermamap_acnefusion.models.contracts import HybridRawOutput
from dermamap_acnefusion.releases.schema import (
    ArtifactName,
    ReleaseCapabilities,
    ReleaseDecision,
    Sha256,
)
from dermamap_acnefusion.releases.validation import (
    ReleaseValidationError,
    ValidatedRelease,
)

from .class_support import (
    TASK_CLASS_ORDERS,
    ClassPositiveSupervisionCounts,
)
from .intake import ImageIntakeError, ImageIntakePolicy, decode_image_bytes
from .postprocessing import (
    AbstentionConfig,
    CalibrationConfig,
    PostprocessingConfig,
    candidate_sites,
    decode_and_suppress_proposals,
    image_abstention_reasons,
    map_candidate_evidence,
)
from .preprocessing import (
    CandidateSamplingMode,
    PreprocessingAbstention,
    PreprocessingConfig,
    prepare_hybrid_input,
)


class CheckpointEngineError(ValueError):
    """Stable fail-closed checkpoint or policy incompatibility."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


class ArchitectureConfig(BaseModel):
    """Architecture identity embedded inside the trained checkpoint."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    architecture_id: Literal["dermamap.hybrid-conv-global-roi.v2"]
    runtime_downloads_allowed: Literal[False] = False
    global_output_channels: int = Field(ge=8, le=1_024)
    native_channels: tuple[int, int, int]
    fusion_channels: int = Field(ge=8, le=1_024)
    candidate_hidden_channels: int = Field(ge=8, le=2_048)
    uncertainty_embedding_channels: int = Field(ge=1, le=1_024)

    @model_validator(mode="after")
    def validate_native_channels(self) -> ArchitectureConfig:
        if any(value < 8 or value > 2_048 for value in self.native_channels):
            raise ValueError("native channel counts must remain in [8, 2048]")
        return self


_SUPERVISED_RUNTIME_TASKS = frozenset(
    {
        "assessable_skin_roi",
        "trusted_lesion_locations",
        "finding_state",
        "active_type",
        "post_inflammatory_type",
        "scar_type",
        "hard_negative_type",
    }
)


class RuntimeSignalPolicy(BaseModel):
    """Fail-closed statement of which trained signals runtime may consume."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: Literal["dermamap.runtime-signal-policy.v3"]
    supervised_tasks: tuple[str, ...]
    proposal_geometry_mode: Literal[
        "fixed_cell_center_min_radius",
        "learned_offset_radius_v1",
    ]
    candidate_sampling_mode: CandidateSamplingMode
    assessable_skin_roi_mode: Literal["supervised_stride4_cell_center_threshold"]
    assessable_skin_roi_target_geometry: Literal["source_mask_cell_center_nearest_binary"]
    assessable_skin_roi_loss: Literal["masked_binary_cross_entropy_with_logits"]
    assessable_skin_roi_positive_supervision_count: int = Field(ge=0)
    assessable_skin_roi_negative_supervision_count: int = Field(ge=0)
    class_positive_supervision_counts: ClassPositiveSupervisionCounts
    image_uncertainty_mode: Literal["deterministic_resolution_only"]
    candidate_variance_mode: Literal["disabled"]
    deep_lesion_mode: Literal["disabled"]
    region_mapping_mode: Literal["disabled"]

    @field_validator("supervised_tasks")
    @classmethod
    def validate_supervised_tasks(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        if tuple(sorted(value)) != value or len(value) != len(set(value)):
            raise ValueError("supervised_tasks must be unique and lexically sorted")
        unsupported = set(value) - _SUPERVISED_RUNTIME_TASKS
        if unsupported:
            raise ValueError(f"unsupported supervised tasks: {sorted(unsupported)}")
        return value

    @model_validator(mode="after")
    def validate_runtime_supervision(self) -> RuntimeSignalPolicy:
        if "assessable_skin_roi" in self.supervised_tasks and (
            self.assessable_skin_roi_positive_supervision_count < 1
            or self.assessable_skin_roi_negative_supervision_count < 1
        ):
            raise ValueError(
                "runtime ROI use requires actual positive and negative ROI supervision"
            )
        for task in TASK_CLASS_ORDERS:
            has_supervised_rows = self.class_positive_supervision_counts.total_for_task(task) > 0
            if (task in self.supervised_tasks) != has_supervised_rows:
                raise ValueError(
                    f"{task} task availability must exactly match its positive class counts"
                )
        return self


def _release_zero_support_classes(
    runtime_policy: RuntimeSignalPolicy,
    postprocessing: PostprocessingConfig,
    capabilities: ReleaseCapabilities,
) -> tuple[str, ...]:
    """List enabled classes that have no valid positive training row."""

    support = runtime_policy.class_positive_supervision_counts
    missing = [
        f"finding_state:{state.value}"
        for state in postprocessing.emit_states
        if support.finding_state[state.value] < 1
    ]
    subtype_tasks: list[str] = []
    if capabilities.active_acne_subtyping:
        subtype_tasks.append("active_type")
    subtype_tasks.extend(
        task
        for task in (
            "post_inflammatory_type",
            "scar_type",
            "hard_negative_type",
        )
        if task in runtime_policy.supervised_tasks
    )
    for task in subtype_tasks:
        if task not in runtime_policy.supervised_tasks:
            missing.append(f"{task}:task_not_supervised")
            continue
        missing.extend(f"{task}:{class_name}" for class_name in support.zero_support_classes(task))
    return tuple(sorted(missing))


class CheckpointMetadata(BaseModel):
    """Non-tensor trained-checkpoint attestation stored beside the state dict."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: Literal["dermamap.hybrid-checkpoint.v1"]
    model_contract: Literal["dermamap.hybrid-acne-evidence.v1"]
    ontology_version: Literal["dermamap-indian-acne-visible-evidence.1"]
    ontology_fingerprint: Sha256
    training_status: Literal["trained"]
    training_run_id: str = Field(min_length=3, max_length=160)
    training_run_receipt_sha256: Sha256
    parameter_count: int = Field(ge=1)
    architecture: ArchitectureConfig
    preprocessing: PreprocessingConfig
    runtime_signal_policy: RuntimeSignalPolicy


class OntologyBinding(BaseModel):
    """Minimal runtime identity required from the receipt-bound ontology file."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: Literal["dermamap.acne-ontology.v2"]
    ontology_version: Literal["dermamap-indian-acne-visible-evidence.1"]
    ontology_fingerprint: Sha256


class TrainingLineageBinding(BaseModel):
    """Training completion attestation bound independently from the checkpoint."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: Literal["dermamap.training-lineage-binding.v1"]
    training_status: Literal["completed"]
    training_run_id: str = Field(min_length=3, max_length=160)
    training_run_receipt_sha256: Sha256
    protected_challenge_used_for_training: Literal[False]


class FrozenEvaluationBinding(BaseModel):
    """Approval evidence that binds the exact weights and operating point."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: Literal["dermamap.frozen-evaluation-binding.v1"]
    model_weights_sha256: Sha256
    training_run_receipt_sha256: Sha256
    operating_point_status: Literal["frozen"]
    release_recommendation: Literal["approved_for_visible_evidence_evaluation"]
    evidence_reference: str = Field(min_length=3, max_length=240)
    clinical_accuracy_established: Literal[False] = False


def _verified_json(
    release: ValidatedRelease,
    artifact: ArtifactName,
    model_type: type[BaseModel],
) -> BaseModel:
    try:
        payload = release.read_verified_artifact(artifact)
        raw = json.loads(payload.decode("utf-8"))
        return model_type.model_validate(raw)
    except ReleaseValidationError as exc:
        raise CheckpointEngineError(exc.code, exc.message) from exc
    except (UnicodeError, json.JSONDecodeError, ValidationError) as exc:
        raise CheckpointEngineError(
            "engine_artifact_invalid",
            f"the {artifact.value} artifact is incompatible with this inference engine",
        ) from exc


def _require_finite_state_dict(state_dict: Mapping[str, object]) -> dict[str, Tensor]:
    checked: dict[str, Tensor] = {}
    for name, value in state_dict.items():
        if not isinstance(name, str) or not name:
            raise CheckpointEngineError(
                "checkpoint_invalid",
                "checkpoint state keys must be non-empty strings",
            )
        if not isinstance(value, Tensor) or value.layout is not torch.strided:
            raise CheckpointEngineError(
                "checkpoint_invalid",
                "checkpoint state values must be dense tensors",
            )
        if value.device.type != "cpu":
            raise CheckpointEngineError(
                "checkpoint_invalid",
                "checkpoint tensors must load onto the CPU runtime",
            )
        if value.is_floating_point() and value.numel() and not bool(torch.isfinite(value).all()):
            raise CheckpointEngineError(
                "checkpoint_invalid",
                "checkpoint tensors must contain only finite values",
            )
        checked[name] = value
    if not checked:
        raise CheckpointEngineError("checkpoint_invalid", "checkpoint state cannot be empty")
    return checked


def _load_checkpoint(
    release: ValidatedRelease,
) -> tuple[CheckpointMetadata, dict[str, Tensor]]:
    try:
        payload = release.read_verified_artifact(ArtifactName.MODEL_WEIGHTS)
    except ReleaseValidationError as exc:
        raise CheckpointEngineError(exc.code, exc.message) from exc
    try:
        raw = torch.load(
            BytesIO(payload),
            map_location="cpu",
            weights_only=True,
        )
    except Exception as exc:
        raise CheckpointEngineError(
            "checkpoint_unreadable",
            "the receipt-bound checkpoint could not be loaded with the weights-only loader",
        ) from exc
    if not isinstance(raw, Mapping) or set(raw) != {"metadata", "state_dict"}:
        raise CheckpointEngineError(
            "checkpoint_invalid",
            "checkpoint must contain exactly metadata and state_dict",
        )
    try:
        metadata = CheckpointMetadata.model_validate(raw["metadata"])
    except ValidationError as exc:
        raise CheckpointEngineError(
            "checkpoint_metadata_invalid",
            "checkpoint training and architecture metadata is incomplete",
        ) from exc
    state_dict = raw["state_dict"]
    if not isinstance(state_dict, Mapping):
        raise CheckpointEngineError(
            "checkpoint_invalid",
            "checkpoint state_dict must be a mapping",
        )
    return metadata, _require_finite_state_dict(state_dict)


def _construct_model(
    metadata: CheckpointMetadata, state_dict: dict[str, Tensor]
) -> HybridAcneFusion:
    architecture = metadata.architecture
    model = HybridAcneFusion(
        global_encoder=ConvGlobalContextEncoder(
            output_channels=architecture.global_output_channels,
        ),
        config=HybridModelConfig(
            native_channels=architecture.native_channels,
            fusion_channels=architecture.fusion_channels,
            candidate_hidden_channels=architecture.candidate_hidden_channels,
            uncertainty_embedding_channels=architecture.uncertainty_embedding_channels,
        ),
    )
    parameter_count = sum(parameter.numel() for parameter in model.parameters())
    if parameter_count != metadata.parameter_count:
        raise CheckpointEngineError(
            "checkpoint_architecture_mismatch",
            "checkpoint parameter count does not match its architecture attestation",
        )
    try:
        model.load_state_dict(state_dict, strict=True)
    except RuntimeError as exc:
        raise CheckpointEngineError(
            "checkpoint_architecture_mismatch",
            "checkpoint tensors do not strictly match the registered architecture",
        ) from exc
    model.eval()
    model.requires_grad_(False)
    return model


class CheckpointInferenceEngine:
    """Two-pass, CPU-only hybrid engine bound to one validated receipt digest."""

    def __init__(
        self,
        *,
        receipt_sha256: str,
        model: nn.Module,
        preprocessing: PreprocessingConfig,
        postprocessing: PostprocessingConfig,
        calibration: CalibrationConfig,
        abstention: AbstentionConfig,
        capabilities: ReleaseCapabilities,
        runtime_signal_policy: RuntimeSignalPolicy,
        max_encoded_bytes: int,
    ) -> None:
        if (
            "assessable_skin_roi" not in runtime_signal_policy.supervised_tasks
            or runtime_signal_policy.assessable_skin_roi_positive_supervision_count < 1
            or runtime_signal_policy.assessable_skin_roi_negative_supervision_count < 1
        ):
            raise CheckpointEngineError(
                "checkpoint_supervision_mismatch",
                "localization requires an explicitly supervised assessable-skin ROI "
                "with positive and negative training cells",
            )
        self._receipt_sha256 = receipt_sha256
        self._model = model.eval()
        self._preprocessing = preprocessing
        self._postprocessing = postprocessing
        self._calibration = calibration
        self._abstention = abstention
        self._capabilities = capabilities
        self._runtime_signal_policy = runtime_signal_policy
        self._intake_policy = ImageIntakePolicy(max_encoded_bytes=max_encoded_bytes)

    @property
    def bound_receipt_sha256(self) -> str:
        return self._receipt_sha256

    @classmethod
    def from_validated_release(
        cls,
        release: ValidatedRelease,
        *,
        max_encoded_bytes: int = 20_971_520,
    ) -> CheckpointInferenceEngine:
        """Load only point-of-use verified artifacts from one approved release."""

        if release.receipt.approval.decision is not ReleaseDecision.APPROVED:
            raise CheckpointEngineError(
                "release_not_approved",
                "a rejected release cannot construct an inference engine",
            )
        capabilities = release.receipt.capabilities
        required_capabilities = {
            "lesion_localization": capabilities.lesion_localization,
            "lesion_state_classification": capabilities.lesion_state_classification,
            "quality_abstention": capabilities.quality_abstention,
        }
        if not all(required_capabilities.values()):
            missing = ", ".join(
                name for name, enabled in required_capabilities.items() if not enabled
            )
            raise CheckpointEngineError(
                "release_capability_mismatch",
                f"checkpoint engine requires approved capabilities: {missing}",
            )

        preprocessing = _verified_json(
            release,
            ArtifactName.PREPROCESSING,
            PreprocessingConfig,
        )
        postprocessing = _verified_json(
            release,
            ArtifactName.POSTPROCESSING,
            PostprocessingConfig,
        )
        calibration = _verified_json(
            release,
            ArtifactName.CALIBRATION,
            CalibrationConfig,
        )
        abstention = _verified_json(
            release,
            ArtifactName.ABSTENTION_POLICY,
            AbstentionConfig,
        )
        ontology = _verified_json(
            release,
            ArtifactName.ONTOLOGY,
            OntologyBinding,
        )
        lineage = _verified_json(
            release,
            ArtifactName.SOURCE_LINEAGE,
            TrainingLineageBinding,
        )
        evaluation = _verified_json(
            release,
            ArtifactName.FROZEN_EVALUATION,
            FrozenEvaluationBinding,
        )
        assert isinstance(preprocessing, PreprocessingConfig)
        assert isinstance(postprocessing, PostprocessingConfig)
        assert isinstance(calibration, CalibrationConfig)
        assert isinstance(abstention, AbstentionConfig)
        assert isinstance(ontology, OntologyBinding)
        assert isinstance(lineage, TrainingLineageBinding)
        assert isinstance(evaluation, FrozenEvaluationBinding)
        if (
            ontology.ontology_version != ONTOLOGY_VERSION
            or ontology.ontology_fingerprint != ONTOLOGY_FINGERPRINT
        ):
            raise CheckpointEngineError(
                "ontology_mismatch",
                "the receipt-bound ontology does not match the runtime evidence contract",
            )

        checkpoint_metadata, state_dict = _load_checkpoint(release)
        if (
            checkpoint_metadata.model_contract != release.receipt.model_contract
            or checkpoint_metadata.ontology_version != ONTOLOGY_VERSION
            or checkpoint_metadata.ontology_fingerprint != ONTOLOGY_FINGERPRINT
        ):
            raise CheckpointEngineError(
                "checkpoint_contract_mismatch",
                "checkpoint metadata does not match the release and ontology contracts",
            )
        if checkpoint_metadata.preprocessing != preprocessing:
            raise CheckpointEngineError(
                "checkpoint_preprocessing_mismatch",
                "runtime preprocessing does not match the transform used for training",
            )
        supervised_tasks = set(checkpoint_metadata.runtime_signal_policy.supervised_tasks)
        missing_supervision = {
            task
            for task in (
                "assessable_skin_roi",
                "trusted_lesion_locations",
                "finding_state",
            )
            if task not in supervised_tasks
        }
        if (
            checkpoint_metadata.runtime_signal_policy.assessable_skin_roi_positive_supervision_count
            < 1
            or (
                checkpoint_metadata.runtime_signal_policy.assessable_skin_roi_negative_supervision_count
                < 1
            )
        ):
            missing_supervision.add("assessable_skin_roi_positive_and_negative_cells")
        if capabilities.active_acne_subtyping and "active_type" not in supervised_tasks:
            missing_supervision.add("active_type")
        if missing_supervision:
            raise CheckpointEngineError(
                "checkpoint_supervision_mismatch",
                "release capabilities require unsupervised checkpoint tasks: "
                + ", ".join(sorted(missing_supervision)),
            )
        zero_support_classes = _release_zero_support_classes(
            checkpoint_metadata.runtime_signal_policy,
            postprocessing,
            capabilities,
        )
        if zero_support_classes:
            raise CheckpointEngineError(
                "checkpoint_class_support_mismatch",
                "release enables classes without positive supervised rows: "
                + ", ".join(zero_support_classes),
            )
        if capabilities.visible_attribute_estimation or capabilities.scar_region_mapping:
            raise CheckpointEngineError(
                "checkpoint_supervision_mismatch",
                "this checkpoint disables visible attributes and region mapping",
            )
        weights_receipt = dict(release.artifact_receipts)[ArtifactName.MODEL_WEIGHTS]
        if (
            lineage.training_run_id != checkpoint_metadata.training_run_id
            or lineage.training_run_receipt_sha256
            != checkpoint_metadata.training_run_receipt_sha256
            or evaluation.training_run_receipt_sha256
            != checkpoint_metadata.training_run_receipt_sha256
            or evaluation.model_weights_sha256 != weights_receipt.sha256
            or evaluation.evidence_reference != release.receipt.approval.evidence_reference
        ):
            raise CheckpointEngineError(
                "checkpoint_attestation_mismatch",
                "training, evaluation, checkpoint, and approval attestations do not match",
            )
        model = _construct_model(checkpoint_metadata, state_dict)
        return cls(
            receipt_sha256=release.receipt_sha256,
            model=model,
            preprocessing=preprocessing,
            postprocessing=postprocessing,
            calibration=calibration,
            abstention=abstention,
            capabilities=capabilities,
            runtime_signal_policy=checkpoint_metadata.runtime_signal_policy,
            max_encoded_bytes=max_encoded_bytes,
        )

    def _abstention_result(self, *reasons: str) -> dict[str, object]:
        ordered = tuple(
            name for name in (item.value for item in UncertaintyReason) if name in set(reasons)
        )
        return {
            "findings": [],
            "abstained": True,
            "abstention_reasons": list(ordered),
        }

    def analyze(self, image_bytes: bytes) -> Mapping[str, object]:
        """Run receipt-bound inference or return a reasoned zero-finding abstention."""

        try:
            decoded = decode_image_bytes(image_bytes, policy=self._intake_policy)
            prepared = prepare_hybrid_input(decoded, self._preprocessing)
        except ImageIntakeError as exc:
            raise CheckpointEngineError(exc.code, exc.message) from exc
        except PreprocessingAbstention as exc:
            return self._abstention_result(exc.reason)

        with torch.inference_mode():
            raw_proposals = self._model(prepared.batch)
        if not isinstance(raw_proposals, HybridRawOutput):
            raise CheckpointEngineError(
                "model_output_invalid",
                "the checkpoint model did not return the registered tensor contract",
            )
        raw_proposals.validate(
            tile_count=prepared.batch.tile_rgb.shape[0],
            batch_size=1,
            candidate_count=0,
        )
        quality_reasons = image_abstention_reasons(
            raw_proposals,
            decoded,
            calibration=self._calibration,
            policy=self._abstention,
            use_neural_ood=False,
            use_neural_quality=False,
        )
        if quality_reasons:
            return self._abstention_result(*quality_reasons)

        proposals = decode_and_suppress_proposals(
            raw_proposals,
            prepared,
            calibration=self._calibration,
            policy=self._postprocessing,
            geometry_mode=self._runtime_signal_policy.proposal_geometry_mode,
        )
        if not proposals:
            return self._abstention_result(UncertaintyReason.AMBIGUOUS_MORPHOLOGY.value)

        sites = candidate_sites(
            proposals,
            prepared,
            device=prepared.batch.tile_rgb.device,
        )
        with torch.inference_mode():
            classified = self._model(prepared.batch, sites)
        if not isinstance(classified, HybridRawOutput):
            raise CheckpointEngineError(
                "model_output_invalid",
                "the checkpoint model did not return the registered tensor contract",
            )
        classified.validate(
            tile_count=prepared.batch.tile_rgb.shape[0],
            batch_size=1,
            candidate_count=len(proposals),
        )
        quality_reasons = image_abstention_reasons(
            classified,
            decoded,
            calibration=self._calibration,
            policy=self._abstention,
            use_neural_ood=False,
            use_neural_quality=False,
        )
        if quality_reasons:
            return self._abstention_result(*quality_reasons)

        findings = map_candidate_evidence(
            classified,
            proposals,
            image_sha256=decoded.encoded_sha256,
            calibration=self._calibration,
            postprocessing=self._postprocessing,
            abstention=self._abstention,
            capabilities=self._capabilities,
            supervised_tasks=frozenset(self._runtime_signal_policy.supervised_tasks),
            class_support=self._runtime_signal_policy.class_positive_supervision_counts,
            use_candidate_variance=False,
            use_deep_lesion=False,
        )
        if not findings and self._abstention.abstain_when_no_candidates:
            return self._abstention_result(UncertaintyReason.AMBIGUOUS_MORPHOLOGY.value)
        if any(not math.isfinite(float(finding["model_score"])) for finding in findings):
            raise CheckpointEngineError(
                "model_output_invalid",
                "the checkpoint model produced non-finite evidence",
            )
        return {
            "findings": findings,
            "abstained": False,
            "abstention_reasons": [],
        }
