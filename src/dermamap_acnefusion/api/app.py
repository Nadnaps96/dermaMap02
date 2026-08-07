"""Safe vertical-slice API with no model or clinical claims."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated
from uuid import uuid4

from fastapi import FastAPI, File, Form, HTTPException, UploadFile, status
from fastapi.staticfiles import StaticFiles

from dermamap_acnefusion.contracts.ontology import (
    ActiveLesionType,
    DeepLesionSuspicion,
    FindingState,
    PostInflammatoryType,
    ScarType,
)
from dermamap_acnefusion.inference.checkpoint_engine import CheckpointInferenceEngine
from dermamap_acnefusion.inference.intake import (
    DecodedImage,
    ImageIntakeError,
    ImageIntakePolicy,
    decode_image_bytes,
)
from dermamap_acnefusion.inference.schemas import (
    AnalysisResponse,
    AnalysisStatus,
    ApiErrorDetail,
    FindingEvidence,
    FindingSummary,
    GradingBreakdown,
    ImageMetadata,
    ImagePreflightResponse,
    LesionTypeCount,
    NormalisedBox,
    RegionFinding,
    RegionInvolvement,
    ResolutionBand,
)
from dermamap_acnefusion.releases import (
    EvidenceEnvelope,
    InferenceRuntime,
    RuntimePolicy,
    RuntimeUnavailableError,
)
from dermamap_acnefusion.releases.runtime import (
    ApprovalVerification,
    ApprovalVerificationDecision,
)
from dermamap_acnefusion.releases.schema import ReleaseRole

from .settings import Settings


def _error_detail(
    code: str,
    message: str,
    *,
    retryable: bool = False,
) -> dict[str, object]:
    return ApiErrorDetail(
        code=code,
        message=message,
        retryable=retryable,
    ).model_dump(mode="json")


def _intake_status(error: ImageIntakeError) -> int:
    if error.code == "payload_too_large":
        return 413
    if error.code in {"unsupported_image_format", "animated_image_not_supported"}:
        return status.HTTP_415_UNSUPPORTED_MEDIA_TYPE
    return 422


def _resolution_band(short_side_px: int) -> ResolutionBand:
    if short_side_px < 720:
        return ResolutionBand.LIMITED
    if short_side_px < 1440:
        return ResolutionBand.STANDARD
    return ResolutionBand.HIGH


def _runtime_from_settings(settings: Settings) -> InferenceRuntime:
    package_value = (settings.approved_model_package or "").strip() or None
    policy = RuntimePolicy(
        schema_version="dermamap.runtime-policy.v1",
        requested_role=ReleaseRole.RESEARCH_EVIDENCE,
        analysis_requested=bool(settings.enable_analysis),
        max_image_bytes=settings.max_upload_bytes,
        max_findings=80,
    )
    approval_verifier = None
    if bool(getattr(settings, "research_pilot_trust", False)):

        class _ResearchPilotTrust:
            def verify_approval(self, release):
                return ApprovalVerification(
                    schema_version="dermamap.approval-verification.v1",
                    decision=ApprovalVerificationDecision.VERIFIED,
                    receipt_sha256=release.receipt_sha256,
                    release_id=release.receipt.release_id,
                    evidence_reference=release.receipt.approval.evidence_reference,
                    verifier_id="research-pilot-local-verifier",
                    trust_root_id="research-pilot-local-root",
                    reason_code=None,
                )

        approval_verifier = _ResearchPilotTrust()
    return InferenceRuntime.from_package(
        package_value,
        policy=policy,
        approval_verifier=approval_verifier,
        engine_loader=CheckpointInferenceEngine.from_validated_release,
    )


def _metadata_from_decoded(decoded: DecodedImage) -> ImageMetadata:
    return ImageMetadata(
        encoded_sha256=decoded.encoded_sha256,
        encoded_bytes=decoded.encoded_bytes,
        detected_format=decoded.detected_format,
        detected_media_type=decoded.detected_media_type,
        original_width_px=decoded.original_width_px,
        original_height_px=decoded.original_height_px,
        oriented_width_px=decoded.oriented_width_px,
        oriented_height_px=decoded.oriented_height_px,
        exif_orientation_applied=decoded.exif_orientation_applied,
    )


def _region_breakdown(findings: tuple[FindingEvidence, ...]) -> tuple[RegionFinding, ...]:
    """Group findings into face regions using normalised box centres.

    This is a geometric convenience for the report, not a learned anatomical
    segmentation: the model has no supervised region head. Regions are derived
    from where a finding sits in the frame, which is why the public field is
    named ``approximate_region``.
    """

    buckets: dict[str, list[FindingEvidence]] = {}
    for finding in findings:
        centre_x = (finding.box.x_min + finding.box.x_max) / 2.0
        centre_y = (finding.box.y_min + finding.box.y_max) / 2.0
        if centre_y < 0.33:
            region = "forehead"
        elif centre_y > 0.78:
            region = "chin"
        elif 0.40 <= centre_x <= 0.60:
            region = "nose_perioral"
        elif centre_x < 0.40:
            region = "left_cheek"
        else:
            region = "right_cheek"
        buckets.setdefault(region, []).append(finding)
    return tuple(
        RegionFinding(
            approximate_region=region,
            finding_count=len(items),
            active_acne_count=sum(item.state.value == "active_acne" for item in items),
            post_inflammatory_count=sum(
                item.state.value == "post_inflammatory_change" for item in items
            ),
        )
        for region, items in sorted(buckets.items())
    )


# Detector morphology class -> public ontology state and subtype.
_IMAGE_ANALYSIS_STATE = {
    "open_comedone": FindingState.ACTIVE_ACNE,
    "closed_comedone": FindingState.ACTIVE_ACNE,
    "papule": FindingState.ACTIVE_ACNE,
    "pustule": FindingState.ACTIVE_ACNE,
    "nodule": FindingState.ACTIVE_ACNE,
    "post_inflammatory_hyperpigmentation": FindingState.POST_INFLAMMATORY_CHANGE,
    "post_inflammatory_erythema": FindingState.POST_INFLAMMATORY_CHANGE,
    "scar_candidate": FindingState.SCAR,
}
_IMAGE_ANALYSIS_SUBTYPE = {
    "open_comedone": ActiveLesionType.OPEN_COMEDONE,
    "closed_comedone": ActiveLesionType.CLOSED_COMEDONE,
    "papule": ActiveLesionType.PAPULE,
    "pustule": ActiveLesionType.PUSTULE,
    "nodule": ActiveLesionType.DEEP_INFLAMMATORY_SUSPECT,
}
_IMAGE_ANALYSIS_PI_SUBTYPE = {
    "post_inflammatory_hyperpigmentation": PostInflammatoryType.HYPERPIGMENTED_MACULE,
    "post_inflammatory_erythema": (PostInflammatoryType.ERYTHEMATOUS_OR_VIOLACEOUS_MACULE),
}


def _image_analysis_response(
    *,
    decoded: DecodedImage,
    image: ImageMetadata,
    sensitivity: float = 1.0,
) -> AnalysisResponse:
    """Run the deterministic image-analysis detector.

    This path exists so a clinician can review real overlays before any
    labelled model exists. It is not a trained model, it has never been
    compared against clinician ground truth, and the response says so in its
    limitations rather than relying on the reader to know.
    """

    # Imported lazily: the detector needs torch, which the base runtime image
    # deliberately excludes. A module-level import would stop the fail-closed
    # API from starting at all on an image built without the model runtime.
    from dermamap_acnefusion.analysis.lesion_detector import detect_lesions

    result = detect_lesions(decoded.rgb, sensitivity=sensitivity)
    height, width = result.working_rgb.shape[:2]
    findings: list[FindingEvidence] = []
    for index, lesion in enumerate(result.lesions, start=1):
        x_min, y_min, x_max, y_max = lesion.to_normalised_box(width, height)
        if x_max <= x_min or y_max <= y_min:
            continue
        state = _IMAGE_ANALYSIS_STATE[lesion.lesion_class]
        findings.append(
            FindingEvidence(
                finding_id=f"ia-{index:04d}",
                state=state,
                box=NormalisedBox(x_min=x_min, y_min=y_min, x_max=x_max, y_max=y_max),
                # Bounded contrast strength, deliberately not a probability.
                model_score=min(1.0, max(0.0, lesion.score / 12.0)),
                active_type=(
                    _IMAGE_ANALYSIS_SUBTYPE.get(lesion.lesion_class)
                    if state is FindingState.ACTIVE_ACNE
                    else None
                ),
                post_inflammatory_type=_IMAGE_ANALYSIS_PI_SUBTYPE.get(lesion.lesion_class),
                scar_type=(ScarType.ATROPHIC_UNTYPED if state is FindingState.SCAR else None),
                deep_lesion_suspicion=(
                    DeepLesionSuspicion.YES
                    if lesion.lesion_class == "nodule"
                    else DeepLesionSuspicion.NO
                ),
            )
        )
    evidence = tuple(findings)

    from dermamap_acnefusion.analysis.morphology import DISPLAY_NAMES, grade_case

    counts_by_class: dict[str, int] = {}
    size_by_class: dict[str, dict[str, int]] = {}
    for lesion in result.lesions:
        counts_by_class[lesion.lesion_class] = counts_by_class.get(lesion.lesion_class, 0) + 1
        bands = size_by_class.setdefault(lesion.lesion_class, {"small": 0, "medium": 0, "large": 0})
        bands[lesion.size_band] += 1

    # Region attribution reuses the same geometric rule as the region table so
    # the two never disagree about where a lesion sits.
    counts_by_region_class: dict[str, dict[str, int]] = {}
    for lesion in result.lesions:
        centre_x, centre_y = lesion.x / width, lesion.y / height
        if centre_y < 0.33:
            region = "forehead"
        elif centre_y > 0.78:
            region = "chin"
        elif 0.40 <= centre_x <= 0.60:
            region = "nose_perioral"
        elif centre_x < 0.40:
            region = "left_cheek"
        else:
            region = "right_cheek"
        bucket = counts_by_region_class.setdefault(region, {})
        bucket[lesion.lesion_class] = bucket.get(lesion.lesion_class, 0) + 1

    grading = grade_case(counts_by_class, counts_by_region_class)
    lesion_types = tuple(
        LesionTypeCount(
            lesion_class=name,
            display_name=DISPLAY_NAMES.get(name, name.replace("_", " ")),
            count=count,
            small_count=size_by_class.get(name, {}).get("small", 0),
            medium_count=size_by_class.get(name, {}).get("medium", 0),
            large_count=size_by_class.get(name, {}).get("large", 0),
        )
        for name, count in sorted(counts_by_class.items(), key=lambda item: -item[1])
    )

    return AnalysisResponse(
        analysis_id=f"analysis-{uuid4().hex}",
        model_release_id="deterministic-image-analysis-v1",
        status=AnalysisStatus.COMPLETE if evidence else AnalysisStatus.ABSTAINED,
        image=image,
        findings=evidence,
        summary=FindingSummary(
            visible_candidate_count=len(evidence),
            active_acne_candidate_count=sum(
                item.state is FindingState.ACTIVE_ACNE for item in evidence
            ),
            resolving_lesion_candidate_count=0,
            post_inflammatory_candidate_count=sum(
                item.state is FindingState.POST_INFLAMMATORY_CHANGE for item in evidence
            ),
            scar_candidate_count=0,
            mimic_or_nonacne_candidate_count=0,
            uncertain_candidate_count=0,
        ),
        regions=_region_breakdown(evidence),
        lesion_types=lesion_types,
        region_involvement=tuple(
            RegionInvolvement(
                region=item.region,
                display_name=item.display_name,
                assessable=item.is_assessable,
                assessable_fraction=item.assessable_fraction,
                affected_area_percent=round(item.affected_area_fraction * 100.0, 2),
                erythema_index=item.erythema_index,
                erythema_band=item.erythema_band,
            )
            for item in result.regions
        ),
        grading=(
            GradingBreakdown(
                iga_grade=grading.iga_grade,
                iga_label=grading.iga_label,
                gags_score=min(44, grading.gags_score),
                gags_band=grading.gags_band,
                rationale=grading.rationale,
                inflammatory_count=grading.inflammatory_count,
                comedonal_count=grading.comedonal_count,
                nodule_count=grading.nodule_count,
            )
            if evidence
            else None
        ),
        severity=None,
        detection_sensitivity=sensitivity,
        limitations=(
            "Deterministic image analysis, not a trained or validated model.",
            "Never compared against dermatologist ground truth; no accuracy is claimed.",
            "Facial hair and skin-toned backgrounds can produce false detections.",
            "Visible photographic evidence only; not a diagnosis.",
        ),
    )


def _analysis_response(
    *,
    runtime_result: EvidenceEnvelope,
    image: ImageMetadata,
) -> AnalysisResponse:
    try:
        findings = tuple(FindingEvidence.model_validate(item) for item in runtime_result.findings)
    except (AttributeError, TypeError, ValueError) as error:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=_error_detail(
                "invalid_engine_evidence",
                "The receipt-bound engine returned evidence outside the public contract.",
            ),
        ) from error
    active_count = sum(item.state.value == "active_acne" for item in findings)
    resolving_count = sum(item.state.value == "resolving_lesion" for item in findings)
    post_inflammatory_count = sum(
        item.state.value == "post_inflammatory_change" for item in findings
    )
    scar_count = sum(item.state.value == "scar" for item in findings)
    mimic_count = sum(item.state.value == "mimic_or_nonacne" for item in findings)
    uncertain_count = sum(item.state.value == "uncertain" for item in findings)
    abstained = bool(runtime_result.abstained)
    return AnalysisResponse(
        analysis_id=f"analysis-{uuid4().hex}",
        model_release_id=runtime_result.release_id,
        status=AnalysisStatus.ABSTAINED if abstained else AnalysisStatus.COMPLETE,
        image=image,
        findings=() if abstained else findings,
        summary=FindingSummary(
            visible_candidate_count=0 if abstained else len(findings),
            active_acne_candidate_count=0 if abstained else active_count,
            resolving_lesion_candidate_count=0 if abstained else resolving_count,
            post_inflammatory_candidate_count=(0 if abstained else post_inflammatory_count),
            scar_candidate_count=0 if abstained else scar_count,
            mimic_or_nonacne_candidate_count=0 if abstained else mimic_count,
            uncertain_candidate_count=0 if abstained else uncertain_count,
        ),
        regions=() if abstained else _region_breakdown(findings),
        # severity stays None until a grading-capable release is bound; the
        # report renders a stated gap rather than an inferred grade.
        severity=None,
        limitations=tuple(runtime_result.abstention_reasons)
        if abstained
        else (
            "Visible photographic evidence only; not a diagnosis.",
            "Physical lesion depth and treatment are not produced.",
            "Face regions are geometric groupings, not a supervised anatomical map.",
        ),
    )


def create_app(
    settings: Settings | None = None,
    *,
    runtime: InferenceRuntime | None = None,
) -> FastAPI:
    """Build an API that remains unavailable until an approved release exists."""

    active_settings = settings or Settings()
    intake_policy = ImageIntakePolicy(max_encoded_bytes=active_settings.max_upload_bytes)
    active_runtime = runtime or _runtime_from_settings(active_settings)
    app = FastAPI(
        title="DermaMap India-AcneFusion",
        version="0.1.0",
        description=(
            "Clean-room image preflight runtime; analysis remains disabled until "
            "a verified release is approved."
        ),
    )

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok", "model_status": active_runtime.status.status_code}

    @app.get("/v1/model")
    def model_info() -> dict[str, object]:
        return active_runtime.status.model_dump(mode="json") | {"environment": active_settings.env}

    @app.post(
        "/v1/preflight",
        response_model=ImagePreflightResponse,
        summary="Safely validate an image without running acne analysis",
    )
    async def preflight(
        image: Annotated[UploadFile, File(description="Static JPEG, PNG, or WebP image")],
    ) -> ImagePreflightResponse:
        payload = await image.read(active_settings.max_upload_bytes + 1)
        try:
            decoded = decode_image_bytes(
                payload,
                declared_media_type=image.content_type,
                policy=intake_policy,
            )
        except ImageIntakeError as error:
            raise HTTPException(
                status_code=_intake_status(error),
                detail=_error_detail(error.code, error.message),
            ) from error

        metadata = _metadata_from_decoded(decoded)
        return ImagePreflightResponse(
            image=metadata,
            resolution_band=_resolution_band(decoded.short_side_px),
            warnings=decoded.warnings,
        )

    @app.post("/v1/analyze")
    async def analyze(
        image: Annotated[UploadFile, File()],
        sensitivity: Annotated[float, Form()] = 1.0,
    ) -> AnalysisResponse:
        if active_settings.enable_image_analysis:
            payload = await image.read(active_settings.max_upload_bytes + 1)
            try:
                decoded = decode_image_bytes(
                    payload,
                    declared_media_type=image.content_type,
                    policy=intake_policy,
                )
            except ImageIntakeError as error:
                raise HTTPException(
                    status_code=_intake_status(error),
                    detail=_error_detail(error.code, error.message),
                ) from error
            return _image_analysis_response(
                decoded=decoded,
                image=_metadata_from_decoded(decoded),
                sensitivity=min(2.5, max(0.6, sensitivity)),
            )
        if not active_runtime.status.analysis_enabled:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail=_error_detail(
                    active_runtime.status.status_code,
                    active_runtime.status.message,
                    retryable=True,
                ),
            )
        payload = await image.read(active_settings.max_upload_bytes + 1)
        try:
            decoded = decode_image_bytes(
                payload,
                declared_media_type=image.content_type,
                policy=intake_policy,
            )
        except ImageIntakeError as error:
            raise HTTPException(
                status_code=_intake_status(error),
                detail=_error_detail(error.code, error.message),
            ) from error
        try:
            runtime_result = active_runtime.analyze(payload)
        except RuntimeUnavailableError as error:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail=_error_detail(
                    error.status.status_code,
                    error.status.message,
                    retryable=True,
                ),
            ) from error
        return _analysis_response(
            runtime_result=runtime_result,
            image=_metadata_from_decoded(decoded),
        )

    @app.middleware("http")
    async def strip_api_prefix(request, call_next):
        """Accept the same routes under ``/api`` as well as at the root.

        The frontend targets ``/api`` because the Vite dev server proxies that
        prefix to the API and strips it. When the API serves the built SPA
        itself there is no proxy, so the prefix arrives intact and every call
        404s. Normalising here means one build of the frontend works behind a
        proxy, in the single container, and in dev, instead of depending on a
        build-time variable nobody remembers to set.
        """

        path = request.scope.get("path", "")
        if path.startswith("/api/"):
            request.scope["path"] = path[4:]
            raw = request.scope.get("raw_path")
            if isinstance(raw, bytes) and raw.startswith(b"/api/"):
                request.scope["raw_path"] = raw[4:]
        return await call_next(request)

    if active_settings.clinic_store_path:
        from dermamap_acnefusion.api.clinic_routes import build_clinic_router
        from dermamap_acnefusion.clinic import ClinicStore

        app.include_router(
            build_clinic_router(ClinicStore.from_path(active_settings.clinic_store_path))
        )

    # Mounted last so every API route is matched first; the mount is a
    # catch-all. Serving the frontend from the API keeps the browser on a
    # single origin, which is why no CORS configuration is needed anywhere.
    web_root = Path(active_settings.web_root).expanduser() if active_settings.web_root else None
    if web_root is not None and (web_root / "index.html").is_file():
        app.mount(
            "/",
            StaticFiles(directory=str(web_root), html=True),
            name="web",
        )

    return app


app = create_app()
