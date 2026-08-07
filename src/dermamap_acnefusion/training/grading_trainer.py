"""Deterministic case-level severity grading runs (Model A).

Trains :class:`CaseGradingModel` over frozen patient splits using clinician
grades, with patient-grouped cross-validation for model selection.  Every run
emits an immutable receipt binding the grade sheet, the split file, the
inventory, the encoder identity, and the ontology fingerprint.

The runner refuses to touch locked-test cases.  It also refuses to report an
accuracy number: it records cross-validation measurements for model selection
only, and the frozen evaluation stage remains the sole place where a claim can
be made.
"""

from __future__ import annotations

import hashlib
import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import torch
from pydantic import BaseModel, ConfigDict, Field
from torch import Tensor

from dermamap_acnefusion.contracts import (
    ONTOLOGY_FINGERPRINT,
    ONTOLOGY_VERSION,
    CaseGradeRecord,
    PredominantMorphology,
    consensus_case_grades,
    parse_grade_csv,
    pih_burden_index,
    severity_grade_index,
)
from dermamap_acnefusion.data.inventory import (
    CohortInventory,
    FrozenSplits,
    SplitRole,
    ViewRole,
    assert_inventory_matches_splits,
)
from dermamap_acnefusion.evaluation.metrics import GradedCase, grade_agreement_for_cases
from dermamap_acnefusion.models.grading import (
    IGA_GRADE_COUNT,
    PIH_BURDEN_COUNT,
    VIEW_SLOT_COUNT,
    CaseGradingModel,
    CoralOrdinalHead,
    coral_loss,
)

GRADING_RECEIPT_SCHEMA_VERSION = "dermamap.grading-training-receipt.v1"
_VIEW_SLOT_BY_ROLE = {
    ViewRole.FRONTAL: 0,
    ViewRole.OBLIQUE_A: 1,
    ViewRole.OBLIQUE_B: 2,
}
_MORPHOLOGY_ORDER = tuple(PredominantMorphology)


class GradingTrainingError(RuntimeError):
    """Raised when a grading run cannot produce a valid candidate model."""


class GradingRunConfig(BaseModel):
    """Fully pinned grading-run configuration."""

    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)

    schema_version: Literal["dermamap.grading-training-run.v1"] = "dermamap.grading-training-run.v1"
    run_id: str = Field(min_length=1, max_length=256)
    purpose: Literal["software_fixture", "model_development"]
    seed: int = Field(ge=0, le=2**32 - 1)
    epochs: int = Field(ge=1, le=1000)
    learning_rate: float = Field(gt=0, le=1)
    weight_decay: float = Field(ge=0, le=1)
    batch_size: int = Field(ge=1, le=256)
    view_dropout_probability: float = Field(ge=0.0, le=0.9)
    hidden_channels: int = Field(ge=16, le=2048)
    cross_validation_folds: int = Field(ge=2, le=10)
    encoder_id: Literal["dinov2_vitb14_pinned", "owned_conv_random_init"]
    loss_weight_iga: float = Field(ge=0, le=100)
    loss_weight_pih: float = Field(ge=0, le=100)
    loss_weight_morphology: float = Field(ge=0, le=100)
    loss_weight_scar: float = Field(ge=0, le=100)


@dataclass(frozen=True, slots=True)
class GradingCaseSample:
    """One case: fixed-slot view embeddings, presence mask, and labels."""

    case_id: str
    view_embeddings: Tensor
    view_present: Tensor
    iga: int
    pih: int
    morphology: int
    scar_present: bool
    skin_tone_bin: str


def build_case_samples(
    *,
    embeddings_by_image: dict[str, Tensor],
    inventory: CohortInventory,
    grades: dict[str, CaseGradeRecord],
    case_ids: tuple[str, ...],
) -> tuple[GradingCaseSample, ...]:
    """Assemble per-case tensors from precomputed per-image embeddings.

    ``embeddings_by_image`` is keyed by the inventory ``relative_path`` so an
    embedding can never be silently joined to the wrong image.
    """

    samples: list[GradingCaseSample] = []
    for case_id in case_ids:
        record = grades.get(case_id)
        if record is None or not record.assessable:
            continue
        case = inventory.case(case_id)
        channels = next(iter(embeddings_by_image.values())).shape[-1]
        view_embeddings = torch.zeros((VIEW_SLOT_COUNT, channels), dtype=torch.float32)
        view_present = torch.zeros(VIEW_SLOT_COUNT, dtype=torch.bool)
        for view in case.views:
            slot = _VIEW_SLOT_BY_ROLE.get(view.view_role)
            if slot is None:
                continue
            embedding = embeddings_by_image.get(view.relative_path)
            if embedding is None:
                continue
            view_embeddings[slot] = embedding
            view_present[slot] = True
        if not bool(view_present.any()):
            continue
        assert record.iga is not None and record.pih_burden is not None
        assert record.predominant_morphology is not None
        samples.append(
            GradingCaseSample(
                case_id=case_id,
                view_embeddings=view_embeddings,
                view_present=view_present,
                iga=severity_grade_index(record.iga),
                pih=pih_burden_index(record.pih_burden),
                morphology=_MORPHOLOGY_ORDER.index(record.predominant_morphology),
                scar_present=bool(record.scar_present),
                skin_tone_bin=case.skin_tone_bin,
            )
        )
    return tuple(samples)


def _stack(samples: tuple[GradingCaseSample, ...]) -> dict[str, Tensor]:
    return {
        "view_embeddings": torch.stack([item.view_embeddings for item in samples]),
        "view_present": torch.stack([item.view_present for item in samples]),
        "iga": torch.tensor([item.iga for item in samples], dtype=torch.int64),
        "pih": torch.tensor([item.pih for item in samples], dtype=torch.int64),
        "morphology": torch.tensor([item.morphology for item in samples], dtype=torch.int64),
        "scar": torch.tensor([float(item.scar_present) for item in samples], dtype=torch.float32),
    }


def _apply_view_dropout(
    view_present: Tensor,
    *,
    probability: float,
    generator: torch.Generator,
) -> Tensor:
    """Randomly hide oblique views so the model degrades to frontal-only.

    Slot 0 (frontal) is never dropped, and a case always keeps at least one
    present view, so the pooling contract can never be violated.
    """

    if probability <= 0.0:
        return view_present
    mask = view_present.clone()
    draws = torch.rand(view_present.shape, generator=generator) < probability
    draws[:, 0] = False
    mask &= ~draws
    empty = ~mask.any(dim=1)
    if bool(empty.any()):
        mask[empty] = view_present[empty]
    return mask


def train_one_model(
    train_samples: tuple[GradingCaseSample, ...],
    *,
    config: GradingRunConfig,
    embedding_channels: int,
    seed: int,
) -> CaseGradingModel:
    """Train one grading model deterministically on CPU."""

    if not train_samples:
        raise GradingTrainingError("grading training requires at least one graded case")
    torch.manual_seed(seed)
    model = CaseGradingModel(
        embedding_channels=embedding_channels,
        hidden_channels=config.hidden_channels,
    )
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config.learning_rate,
        weight_decay=config.weight_decay,
    )
    generator = torch.Generator(device="cpu")
    generator.manual_seed(seed)
    batch = _stack(train_samples)
    count = len(train_samples)
    model.train()
    for _ in range(config.epochs):
        order = torch.randperm(count, generator=generator)
        for start in range(0, count, config.batch_size):
            index = order[start : start + config.batch_size]
            present = _apply_view_dropout(
                batch["view_present"][index],
                probability=config.view_dropout_probability,
                generator=generator,
            )
            optimizer.zero_grad(set_to_none=True)
            output = model(batch["view_embeddings"][index], present)
            observed = torch.ones(len(index), dtype=torch.bool)
            loss = (
                config.loss_weight_iga
                * coral_loss(
                    output.iga_cumulative_logits,
                    batch["iga"][index],
                    observed,
                    category_count=IGA_GRADE_COUNT,
                )
                + config.loss_weight_pih
                * coral_loss(
                    output.pih_cumulative_logits,
                    batch["pih"][index],
                    observed,
                    category_count=PIH_BURDEN_COUNT,
                )
                + config.loss_weight_morphology
                * torch.nn.functional.cross_entropy(
                    output.morphology_logits,
                    batch["morphology"][index],
                )
                + config.loss_weight_scar
                * torch.nn.functional.binary_cross_entropy_with_logits(
                    output.scar_logit,
                    batch["scar"][index],
                )
            )
            if not bool(torch.isfinite(loss)):
                raise GradingTrainingError("grading run produced a non-finite loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
    return model


def predict_grades(
    model: CaseGradingModel,
    samples: tuple[GradingCaseSample, ...],
) -> tuple[GradedCase, ...]:
    """Predict IGA per case with all available views present."""

    model.eval()
    batch = _stack(samples)
    with torch.no_grad():
        output = model(batch["view_embeddings"], batch["view_present"])
        predicted = CoralOrdinalHead.predict(output.iga_cumulative_logits)
    return tuple(
        GradedCase(
            patient_group_id=sample.case_id,
            expected_grade=sample.iga,
            predicted_grade=int(predicted[index]),
            subgroups={"skin_tone_bin": sample.skin_tone_bin},
        )
        for index, sample in enumerate(samples)
    )


def patient_grouped_folds(
    samples: tuple[GradingCaseSample, ...],
    *,
    folds: int,
    seed: int,
) -> tuple[tuple[tuple[int, ...], tuple[int, ...]], ...]:
    """Split case indices into deterministic patient-disjoint folds.

    One case is one patient here, so index-level folding is already
    patient-grouped; the function still keys on ``case_id`` so that a future
    multi-session cohort cannot silently break the guarantee.
    """

    case_ids = sorted({sample.case_id for sample in samples})
    shuffled = list(case_ids)
    random.Random(seed).shuffle(shuffled)
    assignment = {case_id: index % folds for index, case_id in enumerate(shuffled)}
    output: list[tuple[tuple[int, ...], tuple[int, ...]]] = []
    for fold in range(folds):
        train_indices = tuple(
            index for index, sample in enumerate(samples) if assignment[sample.case_id] != fold
        )
        holdout_indices = tuple(
            index for index, sample in enumerate(samples) if assignment[sample.case_id] == fold
        )
        output.append((train_indices, holdout_indices))
    return tuple(output)


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _state_dict_sha256(state: dict[str, Tensor]) -> str:
    digest = hashlib.sha256()
    for name in sorted(state):
        tensor = state[name].detach().cpu().contiguous()
        digest.update(name.encode())
        digest.update(str(tensor.dtype).encode())
        digest.update(tensor.numpy().tobytes(order="C"))
    return digest.hexdigest()


def run_grading_training(
    *,
    config: GradingRunConfig,
    embeddings_by_image: dict[str, Tensor],
    inventory: CohortInventory,
    splits: FrozenSplits,
    grade_csv_path: Path,
    encoder_receipt: dict[str, Any],
    output_dir: Path,
) -> dict[str, Any]:
    """Cross-validate, then fit the final model on all admitted train cases."""

    assert_inventory_matches_splits(inventory, splits)
    grade_text = grade_csv_path.read_text(encoding="utf-8")
    records = parse_grade_csv(grade_text)
    sheet_case_ids = {record.case_id for record in records}

    locked = set(splits.case_ids_for_role(SplitRole.LOCKED_TEST))
    leaked = sheet_case_ids & locked
    if leaked:
        raise GradingTrainingError(
            f"grade sheet contains locked-test cases; refusing to train: {sorted(leaked)[:5]}"
        )

    resolved, needs_adjudication = consensus_case_grades(records)
    train_ids = splits.case_ids_for_role(SplitRole.TRAIN)
    samples = build_case_samples(
        embeddings_by_image=embeddings_by_image,
        inventory=inventory,
        grades=resolved,
        case_ids=train_ids,
    )
    if not samples:
        raise GradingTrainingError("no admitted train-role case carries a resolved clinician grade")
    embedding_channels = samples[0].view_embeddings.shape[-1]

    fold_results: list[dict[str, Any]] = []
    for fold_index, (train_indices, holdout_indices) in enumerate(
        patient_grouped_folds(samples, folds=config.cross_validation_folds, seed=config.seed)
    ):
        if not train_indices or not holdout_indices:
            continue
        fold_model = train_one_model(
            tuple(samples[index] for index in train_indices),
            config=config,
            embedding_channels=embedding_channels,
            seed=config.seed + fold_index,
        )
        holdout = tuple(samples[index] for index in holdout_indices)
        summary = grade_agreement_for_cases(
            predict_grades(fold_model, holdout),
            grade_count=IGA_GRADE_COUNT,
        )
        fold_results.append(
            {
                "fold": fold_index,
                "train_cases": len(train_indices),
                "holdout_cases": len(holdout_indices),
                "exact_agreement": summary.exact_agreement,
                "within_one_agreement": summary.within_one_agreement,
                "quadratic_weighted_kappa": summary.quadratic_weighted_kappa,
                "mean_absolute_error": summary.mean_absolute_error,
            }
        )

    final_model = train_one_model(
        samples,
        config=config,
        embedding_channels=embedding_channels,
        seed=config.seed,
    )
    state = {name: value.detach().cpu() for name, value in final_model.state_dict().items()}

    output_dir.mkdir(parents=True, exist_ok=True)
    weights_path = output_dir / f"{config.run_id}.grading.pt"
    receipt_path = output_dir / f"{config.run_id}.grading-receipt.json"
    for path in (weights_path, receipt_path):
        if path.exists():
            raise GradingTrainingError(f"refusing to overwrite run artifact: {path.name}")

    torch.save(
        {
            "metadata": {
                "schema_version": "dermamap.grading-checkpoint.v1",
                "run_id": config.run_id,
                "encoder_id": config.encoder_id,
                "embedding_channels": embedding_channels,
                "hidden_channels": config.hidden_channels,
                "ontology_fingerprint": ONTOLOGY_FINGERPRINT,
            },
            "state_dict": state,
        },
        weights_path,
    )

    receipt = {
        "receipt_schema_version": GRADING_RECEIPT_SCHEMA_VERSION,
        "run_id": config.run_id,
        "purpose": config.purpose,
        "clinical_accuracy_established": False,
        "release_eligible": False,
        "config": json.loads(config.model_dump_json()),
        "ontology": {"version": ONTOLOGY_VERSION, "fingerprint": ONTOLOGY_FINGERPRINT},
        "encoder": encoder_receipt,
        "grades": {
            "grade_csv_sha256": hashlib.sha256(grade_text.encode("utf-8")).hexdigest(),
            "record_count": len(records),
            "grader_ids": sorted({record.grader_id for record in records}),
            "resolved_case_count": len(resolved),
            "cases_needing_adjudication": list(needs_adjudication),
        },
        "splits": {
            "frozen_splits_sha256": _sha256_file(Path("governance/frozen_splits.v1.json").resolve())
            if Path("governance/frozen_splits.v1.json").exists()
            else None,
            "train_case_count": len(train_ids),
            "trained_case_count": len(samples),
            "locked_test_cases_touched": 0,
        },
        "cross_validation": {
            "folds": fold_results,
            "note": (
                "Cross-validation measurements exist for model selection only. "
                "They are not a clinical accuracy claim and must never be "
                "reported as one; only the frozen locked-test evaluation may "
                "support a claim."
            ),
        },
        "model": {
            "architecture": "dermamap.case-grading-coral.v1",
            "parameter_count": sum(value.numel() for value in final_model.parameters()),
            "state_dict_sha256": _state_dict_sha256(state),
            "weights_file_sha256": _sha256_file(weights_path),
        },
    }
    receipt_path.write_text(json.dumps(receipt, indent=1, sort_keys=False) + "\n", encoding="utf-8")
    return receipt
