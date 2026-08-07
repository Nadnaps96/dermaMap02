from __future__ import annotations

import json

import pytest
from pydantic import ValidationError

from dermamap_acnefusion.contracts import (
    ANNOTATION_SCHEMA_VERSION,
    ONTOLOGY_FINGERPRINT,
    ActiveLesionType,
    AnnotationConfidence,
    AnnotationContractViolation,
    AnnotationProvenance,
    AnnotationScope,
    AnnotationUnit,
    CountInterval,
    DataRole,
    DeepLesionSuspicion,
    EllipseGeometry,
    FacialRegion,
    FindingAnnotation,
    FindingState,
    HardNegativeType,
    IgnoreRegion,
    IgnoreRegionType,
    ImageAnnotationV2,
    ImageLabelScope,
    LabelOrigin,
    LesionExtent,
    ObservationState,
    PhotographDepthAssessment,
    PointGeometry,
    PostInflammatoryType,
    RelativeColour,
    RelativeInflammation,
    ReviewStatus,
    ScarType,
    SourceProvenance,
    SurfaceElevation,
    UncertaintyReason,
    Visibility,
    VisibleFacialRegion,
    VisibleMorphology,
    annotations_to_jsonl,
    mask_from_foreground_intervals,
    parse_annotations_jsonl,
    parse_image_annotation_dict,
    parse_image_annotation_json,
)

WIDTH = 10
HEIGHT = 10


def _skin_mask():
    return mask_from_foreground_intervals(
        image_width_px=WIDTH,
        image_height_px=HEIGHT,
        foreground_intervals=((0, 80),),
    )


def _ignore_mask():
    return mask_from_foreground_intervals(
        image_width_px=WIDTH,
        image_height_px=HEIGHT,
        foreground_intervals=((80, 100),),
    )


def _source(*, asset_id: str = "image-1") -> SourceProvenance:
    return SourceProvenance(
        source_id="customer-archive",
        source_revision="manifest-v1",
        asset_id=asset_id,
        data_role=DataRole.COMMERCIAL_TRAIN,
        encoded_sha256="a" * 64,
        canonical_pixel_sha256="b" * 64,
        source_manifest_sha256="c" * 64,
        rights_decision_id="rights-001",
        rights_decision_sha256="d" * 64,
        patient_group_id="patient-001",
    )


def _annotation_provenance() -> AnnotationProvenance:
    return AnnotationProvenance(
        reviewer_ids=("reviewer-1",),
        review_status=ReviewStatus.SINGLE_REVIEW,
        label_origin=LabelOrigin.HUMAN_PRIMARY,
        annotation_guide_version="guide-v2",
        annotation_guide_sha256="e" * 64,
        annotation_tool_version="annotator-v1",
    )


def _scope(scope: AnnotationScope = AnnotationScope.EXHAUSTIVE) -> ImageLabelScope:
    if scope is AnnotationScope.NOT_ASSESSABLE:
        return ImageLabelScope(
            scope=scope,
            assessable_skin_mask=None,
            ignore_regions=(),
            visible_regions=(),
            reason_codes=(UncertaintyReason.OUT_OF_FOCUS,),
        )
    return ImageLabelScope(
        scope=scope,
        assessable_skin_mask=_skin_mask(),
        ignore_regions=(
            IgnoreRegion(
                region_id="ui",
                reason=IgnoreRegionType.TEXT_OR_UI,
                mask=_ignore_mask(),
            ),
        ),
        visible_regions=(
            VisibleFacialRegion(
                region=FacialRegion.LEFT_CHEEK,
                mask=_skin_mask(),
            ),
        ),
        reason_codes=(
            (UncertaintyReason.PARTIAL_VIEW,) if scope is AnnotationScope.PARTIAL else ()
        ),
    )


def _morphology(
    *,
    plug: ObservationState = ObservationState.ABSENT,
    pus: ObservationState = ObservationState.ABSENT,
    colour: RelativeColour = RelativeColour.ERYTHEMATOUS,
    extent: LesionExtent = LesionExtent.DISCRETE,
    visibility: Visibility = Visibility.CLEAR,
) -> VisibleMorphology:
    return VisibleMorphology(
        follicular_plug=plug,
        pus=pus,
        relative_inflammation=RelativeInflammation.MODERATE,
        relative_colour=colour,
        extent=extent,
        visibility=visibility,
        occlusion_fraction=0.0,
    )


def _finding(
    *,
    finding_id: str = "finding-1",
    state: FindingState = FindingState.ACTIVE_ACNE,
    active_type: ActiveLesionType | None = ActiveLesionType.PAPULE,
    post_type: PostInflammatoryType | None = None,
    scar_type: ScarType | None = None,
    hard_negative_type: HardNegativeType | None = None,
    morphology: VisibleMorphology | None = None,
    depth: PhotographDepthAssessment | None = None,
    confidence: AnnotationConfidence = AnnotationConfidence.HIGH,
    reasons: tuple[UncertaintyReason, ...] = (),
) -> FindingAnnotation:
    return FindingAnnotation(
        finding_id=finding_id,
        annotation_unit=AnnotationUnit.INDIVIDUAL,
        center=PointGeometry(x_px=3.5, y_px=3.5),
        geometry=EllipseGeometry(
            image_width_px=WIDTH,
            image_height_px=HEIGHT,
            center_x_px=3.5,
            center_y_px=3.5,
            radius_x_px=0.75,
            radius_y_px=0.75,
        ),
        state=state,
        active_type=active_type,
        post_inflammatory_type=post_type,
        scar_type=scar_type,
        hard_negative_type=hard_negative_type,
        morphology=morphology or _morphology(),
        photograph_depth=depth
        or PhotographDepthAssessment(
            surface_elevation=SurfaceElevation.RAISED,
            deep_lesion_suspected=DeepLesionSuspicion.NO,
        ),
        anatomical_region=FacialRegion.LEFT_CHEEK,
        count_interval=None,
        confidence=confidence,
        uncertainty_reason_codes=reasons,
    )


def _record(
    *,
    record_id: str = "record-1",
    image_id: str = "image-1",
    scope: ImageLabelScope | None = None,
    findings: tuple[FindingAnnotation, ...] | None = None,
) -> ImageAnnotationV2:
    return ImageAnnotationV2(
        record_id=record_id,
        image_id=image_id,
        image_width_px=WIDTH,
        image_height_px=HEIGHT,
        source=_source(asset_id=image_id),
        annotation=_annotation_provenance(),
        label_scope=scope or _scope(),
        findings=(_finding(),) if findings is None else findings,
    )


def test_record_binds_source_rights_guide_reviewer_and_ontology_hashes() -> None:
    record = _record()
    assert record.schema_version == ANNOTATION_SCHEMA_VERSION
    assert record.ontology_fingerprint == ONTOLOGY_FINGERPRINT
    assert record.source.encoded_sha256 == "a" * 64
    assert record.source.canonical_pixel_sha256 == "b" * 64
    assert record.source.source_manifest_sha256 == "c" * 64
    assert record.source.rights_decision_sha256 == "d" * 64
    assert record.annotation.annotation_guide_sha256 == "e" * 64
    assert record.annotation.reviewer_ids == ("reviewer-1",)


def test_canonical_json_and_jsonl_round_trip() -> None:
    record = _record()
    assert parse_image_annotation_json(record.to_json()) == record
    assert parse_image_annotation_json(record.to_json().encode()) == record
    assert parse_image_annotation_dict(record.to_dict()) == record
    assert parse_annotations_jsonl(annotations_to_jsonl((record,))) == (record,)


def test_all_six_states_have_distinct_supported_semantics() -> None:
    active = _finding()
    resolving = _finding(
        finding_id="resolving",
        state=FindingState.RESOLVING_LESION,
        active_type=None,
    )
    post = _finding(
        finding_id="post",
        state=FindingState.POST_INFLAMMATORY_CHANGE,
        active_type=None,
        post_type=PostInflammatoryType.HYPERPIGMENTED_MACULE,
        morphology=_morphology(colour=RelativeColour.HYPERPIGMENTED),
        depth=PhotographDepthAssessment(
            surface_elevation=SurfaceElevation.FLAT,
            deep_lesion_suspected=DeepLesionSuspicion.NO,
        ),
    )
    scar = _finding(
        finding_id="scar",
        state=FindingState.SCAR,
        active_type=None,
        scar_type=ScarType.ROLLING,
        depth=PhotographDepthAssessment(
            surface_elevation=SurfaceElevation.DEPRESSED,
            deep_lesion_suspected=DeepLesionSuspicion.NO,
        ),
    )
    mimic = _finding(
        finding_id="mimic",
        state=FindingState.MIMIC_OR_NONACNE,
        active_type=None,
        hard_negative_type=HardNegativeType.PORE_OR_FOLLICLE,
    )
    uncertain = _finding(
        finding_id="uncertain",
        state=FindingState.UNCERTAIN,
        active_type=None,
        confidence=AnnotationConfidence.LOW,
        reasons=(UncertaintyReason.AMBIGUOUS_MORPHOLOGY,),
    )
    assert {item.state for item in (active, resolving, post, scar, mimic, uncertain)} == set(
        FindingState
    )


def test_state_type_mismatch_fails_closed() -> None:
    with pytest.raises(ValidationError, match="require only post_inflammatory_type"):
        _finding(
            state=FindingState.POST_INFLAMMATORY_CHANGE,
            active_type=ActiveLesionType.PAPULE,
        )
    with pytest.raises(ValidationError, match="cannot carry"):
        _finding(
            state=FindingState.UNCERTAIN,
            active_type=ActiveLesionType.PAPULE,
            reasons=(UncertaintyReason.AMBIGUOUS_MORPHOLOGY,),
        )


def test_visible_attributes_constrain_supported_active_types() -> None:
    with pytest.raises(ValidationError, match="visible pus"):
        _finding(active_type=ActiveLesionType.PUSTULE)
    pustule = _finding(
        active_type=ActiveLesionType.PUSTULE,
        morphology=_morphology(pus=ObservationState.PRESENT),
    )
    assert pustule.active_type is ActiveLesionType.PUSTULE
    with pytest.raises(ValidationError, match="follicular plug"):
        _finding(active_type=ActiveLesionType.OPEN_COMEDONE)


def test_cluster_requires_mask_and_count_interval() -> None:
    cluster_mask = mask_from_foreground_intervals(
        image_width_px=WIDTH,
        image_height_px=HEIGHT,
        foreground_intervals=((22, 25), (32, 35)),
    )
    cluster = FindingAnnotation(
        finding_id="cluster-1",
        annotation_unit=AnnotationUnit.CLUSTER,
        center=PointGeometry(x_px=2.5, y_px=2.5),
        geometry=cluster_mask,
        state=FindingState.ACTIVE_ACNE,
        active_type=ActiveLesionType.CONFLUENT_DEEP_SUSPECT,
        post_inflammatory_type=None,
        scar_type=None,
        hard_negative_type=None,
        morphology=_morphology(extent=LesionExtent.CONFLUENT),
        photograph_depth=PhotographDepthAssessment(
            surface_elevation=SurfaceElevation.RAISED,
            deep_lesion_suspected=DeepLesionSuspicion.YES,
        ),
        anatomical_region=FacialRegion.LEFT_CHEEK,
        count_interval=CountInterval(minimum=2, maximum=5),
        confidence=AnnotationConfidence.MODERATE,
    )
    assert cluster.count_interval == CountInterval(minimum=2, maximum=5)
    assert _record(findings=(cluster,)).findings == (cluster,)


def test_individual_rejects_count_interval_and_cluster_rejects_low_minimum() -> None:
    papule = _finding()
    with pytest.raises(ValidationError, match="individual findings"):
        FindingAnnotation(
            **{
                **papule.model_dump(),
                "count_interval": CountInterval(minimum=1, maximum=1),
            }
        )

    cluster_mask = mask_from_foreground_intervals(
        image_width_px=WIDTH,
        image_height_px=HEIGHT,
        foreground_intervals=((22, 25),),
    )
    with pytest.raises(ValidationError, match="minimum at least two"):
        FindingAnnotation(
            finding_id="cluster-bad",
            annotation_unit=AnnotationUnit.CLUSTER,
            center=PointGeometry(x_px=2.5, y_px=2.5),
            geometry=cluster_mask,
            state=FindingState.ACTIVE_ACNE,
            active_type=ActiveLesionType.PAPULE,
            post_inflammatory_type=None,
            scar_type=None,
            hard_negative_type=None,
            morphology=_morphology(),
            photograph_depth=PhotographDepthAssessment(
                surface_elevation=SurfaceElevation.RAISED,
                deep_lesion_suspected=DeepLesionSuspicion.NO,
            ),
            anatomical_region=FacialRegion.LEFT_CHEEK,
            count_interval=CountInterval(minimum=1, maximum=3),
            confidence=AnnotationConfidence.MODERATE,
        )


def test_physical_depth_is_always_null() -> None:
    assert _finding().photograph_depth.physical_depth_mm is None
    payload = _finding().photograph_depth.to_dict()
    payload["physical_depth_mm"] = 2.0
    with pytest.raises(ValidationError):
        PhotographDepthAssessment.model_validate_json(json.dumps(payload))


def test_exhaustive_partial_and_not_assessable_are_distinct() -> None:
    exhaustive = _record(findings=())
    partial = _record(
        record_id="record-2",
        scope=_scope(AnnotationScope.PARTIAL),
        findings=(),
    )
    not_assessable = _record(
        record_id="record-3",
        scope=_scope(AnnotationScope.NOT_ASSESSABLE),
        findings=(),
    )
    assert exhaustive.label_scope.scope is AnnotationScope.EXHAUSTIVE
    assert partial.label_scope.scope is AnnotationScope.PARTIAL
    assert not_assessable.label_scope.scope is AnnotationScope.NOT_ASSESSABLE
    assert len({item.to_json() for item in (exhaustive, partial, not_assessable)}) == 3


def test_partial_and_not_assessable_require_reasons() -> None:
    with pytest.raises(ValidationError, match="partial scope"):
        ImageLabelScope(
            scope=AnnotationScope.PARTIAL,
            assessable_skin_mask=_skin_mask(),
            ignore_regions=(),
            visible_regions=(
                VisibleFacialRegion(region=FacialRegion.LEFT_CHEEK, mask=_skin_mask()),
            ),
            reason_codes=(),
        )
    with pytest.raises(ValidationError, match="at least one reason"):
        ImageLabelScope(
            scope=AnnotationScope.NOT_ASSESSABLE,
            assessable_skin_mask=None,
            ignore_regions=(),
            visible_regions=(),
            reason_codes=(),
        )


def test_not_assessable_rejects_findings() -> None:
    with pytest.raises(ValidationError, match="cannot carry findings"):
        _record(scope=_scope(AnnotationScope.NOT_ASSESSABLE))


def test_findings_must_remain_in_assessable_and_anatomical_masks() -> None:
    outside = FindingAnnotation(
        **{
            **_finding().model_dump(),
            "center": PointGeometry(x_px=5.5, y_px=9.5),
            "geometry": EllipseGeometry(
                image_width_px=WIDTH,
                image_height_px=HEIGHT,
                center_x_px=5.5,
                center_y_px=9.5,
                radius_x_px=0.4,
                radius_y_px=0.4,
            ),
        }
    )
    with pytest.raises(ValidationError, match="inside assessable skin"):
        _record(findings=(outside,))


def test_machine_assistance_is_explicitly_receipt_bound() -> None:
    with pytest.raises(ValidationError, match="receipt hash"):
        AnnotationProvenance(
            reviewer_ids=("reviewer-1",),
            review_status=ReviewStatus.SINGLE_REVIEW,
            label_origin=LabelOrigin.MACHINE_ASSISTED_HUMAN_VERIFIED,
            annotation_guide_version="guide-v2",
            annotation_guide_sha256="e" * 64,
            annotation_tool_version="annotator-v1",
        )
    assisted = AnnotationProvenance(
        reviewer_ids=("reviewer-1",),
        review_status=ReviewStatus.SINGLE_REVIEW,
        label_origin=LabelOrigin.MACHINE_ASSISTED_HUMAN_VERIFIED,
        annotation_guide_version="guide-v2",
        annotation_guide_sha256="e" * 64,
        annotation_tool_version="annotator-v1",
        machine_suggestion_receipt_sha256="f" * 64,
    )
    assert assisted.machine_suggestion_receipt_sha256 == "f" * 64


def test_adjudication_requires_multiple_reviewers() -> None:
    with pytest.raises(ValidationError, match="at least two"):
        AnnotationProvenance(
            reviewer_ids=("reviewer-1",),
            review_status=ReviewStatus.ADJUDICATED,
            label_origin=LabelOrigin.HUMAN_ADJUDICATED,
            annotation_guide_version="guide-v2",
            annotation_guide_sha256="e" * 64,
            annotation_tool_version="annotator-v1",
        )


def test_source_provenance_rejects_missing_patient_and_bad_hashes() -> None:
    with pytest.raises(ValidationError, match="patient_group_id"):
        SourceProvenance(
            source_id="customer",
            source_revision="v1",
            asset_id="image-1",
            data_role=DataRole.COMMERCIAL_LOCKED_TEST,
            encoded_sha256="a" * 64,
            canonical_pixel_sha256="b" * 64,
            source_manifest_sha256="c" * 64,
            rights_decision_id="rights-1",
            rights_decision_sha256="d" * 64,
            patient_group_id=None,
        )
    with pytest.raises(ValidationError, match="SHA-256"):
        SourceProvenance(**{**_source().model_dump(), "encoded_sha256": "not-a-hash"})


def test_parser_rejects_duplicate_nonfinite_and_noncanonical_json() -> None:
    with pytest.raises(AnnotationContractViolation, match="duplicate JSON"):
        parse_image_annotation_json('{"record_id":"a","record_id":"b"}')
    with pytest.raises(AnnotationContractViolation, match="non-finite"):
        parse_image_annotation_json('{"value":NaN}')
    with pytest.raises(AnnotationContractViolation, match="canonical byte form"):
        parse_image_annotation_json(_record().to_json() + " ")
    assert (
        parse_image_annotation_json(
            _record().to_json() + " ",
            canonical_required=False,
        )
        == _record()
    )


def test_parser_rejects_extra_fields_and_wrong_ontology() -> None:
    payload = _record().to_dict()
    payload["unexpected"] = True
    with pytest.raises(AnnotationContractViolation, match="contract violation"):
        parse_image_annotation_dict(payload)
    payload = _record().to_dict()
    payload["ontology_fingerprint"] = "0" * 64
    with pytest.raises(AnnotationContractViolation, match="ontology_fingerprint"):
        parse_image_annotation_dict(payload)


def test_noncanonical_collection_order_is_rejected() -> None:
    assisted = AnnotationProvenance(
        reviewer_ids=("reviewer-a", "reviewer-z"),
        review_status=ReviewStatus.DOUBLE_REVIEW,
        label_origin=LabelOrigin.HUMAN_PRIMARY,
        annotation_guide_version="guide-v2",
        annotation_guide_sha256="e" * 64,
        annotation_tool_version="annotator-v1",
    )
    payload = _record().to_dict()
    payload["annotation"] = assisted.to_dict()
    payload["annotation"]["reviewer_ids"] = ["reviewer-z", "reviewer-a"]
    with pytest.raises(AnnotationContractViolation, match="not canonical"):
        parse_image_annotation_dict(payload)


def test_jsonl_requires_final_newline_and_record_order() -> None:
    first = _record(record_id="record-a", image_id="image-a")
    second = _record(record_id="record-b", image_id="image-b")
    canonical = annotations_to_jsonl((second, first))
    assert parse_annotations_jsonl(canonical) == (first, second)
    with pytest.raises(AnnotationContractViolation, match="end with"):
        parse_annotations_jsonl(canonical.rstrip("\n"))
    reversed_jsonl = second.to_json() + "\n" + first.to_json() + "\n"
    with pytest.raises(AnnotationContractViolation, match="canonically ordered"):
        parse_annotations_jsonl(reversed_jsonl)


def test_adjacent_mask_intervals_have_one_canonical_encoding() -> None:
    mask = mask_from_foreground_intervals(
        image_width_px=WIDTH,
        image_height_px=HEIGHT,
        foreground_intervals=((0, 40), (40, 100)),
    )
    assert mask.starts_with_foreground is True
    assert mask.rle_counts == (100,)
