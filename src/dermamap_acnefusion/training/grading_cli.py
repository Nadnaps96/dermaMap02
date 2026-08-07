"""Command line for the case-level severity grading pipeline (Model A).

Two stages, deliberately separate so the expensive one runs once:

``embed``  Extract per-image encoder embeddings for admitted train and
           validation cases into the governed store. Locked-test and any
           protected identity are refused.
``train``  Fit the CORAL grading model over frozen splits using a clinician
           grade CSV, with patient-grouped cross-validation, and emit an
           immutable receipt.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps

from dermamap_acnefusion.data.inventory import (
    SplitRole,
    assert_inventory_matches_splits,
    load_cohort_inventory,
    load_frozen_splits,
)
from dermamap_acnefusion.inference.preprocessing import (
    ILLUMINATION_SKIN_GREY_WORLD_V1,
    apply_illumination_normalisation,
)
from dermamap_acnefusion.models.encoders import (
    ConvGlobalContextEncoder,
    DinoV2GlobalContextEncoder,
)
from dermamap_acnefusion.training.grading_trainer import (
    GradingRunConfig,
    GradingTrainingError,
    run_grading_training,
)

EMBEDDING_SIDE_PX = 224  # 16 x 14 patch grid for DINOv2
Image.MAX_IMAGE_PIXELS = 120_000_000


def _load_protected_identities(path: Path) -> frozenset[str]:
    registry = json.loads(path.read_text(encoding="utf-8"))
    identities: set[str] = set()
    for image in registry["images"]:
        identities.add(image["encoded_sha256"])
        identities.add(image["canonical_sha256"])
    return frozenset(identities)


def _build_encoder(
    encoder_id: str,
    *,
    checkpoint: Path | None,
    checkpoint_sha256: str | None,
) -> tuple[torch.nn.Module, dict[str, object]]:
    if encoder_id == "dinov2_vitb14_pinned":
        if checkpoint is None or checkpoint_sha256 is None:
            raise GradingTrainingError(
                "the pinned DINOv2 encoder requires --encoder-checkpoint and its SHA-256"
            )
        encoder = DinoV2GlobalContextEncoder(
            checkpoint_path=checkpoint,
            checkpoint_sha256=checkpoint_sha256,
        )
        receipt = {
            "encoder_id": encoder_id,
            "architecture": "vit_base_patch14_no_registers",
            "checkpoint_sha256": checkpoint_sha256,
            "runtime_downloads_used": False,
            "frozen": True,
        }
        return encoder.eval(), receipt
    encoder = ConvGlobalContextEncoder(output_channels=96)
    return encoder.eval(), {
        "encoder_id": "owned_conv_random_init",
        "architecture": "owned_conv_random_init",
        "checkpoint_sha256": None,
        "runtime_downloads_used": False,
        "frozen": True,
    }


def _embed_image(
    encoder: torch.nn.Module,
    path: Path,
    *,
    illumination_stage: str,
) -> torch.Tensor:
    with Image.open(path) as source:
        oriented = ImageOps.exif_transpose(source).convert("RGB")
        resized = oriented.resize(
            (EMBEDDING_SIDE_PX, EMBEDDING_SIDE_PX),
            Image.Resampling.BILINEAR,
        )
        rgb = np.asarray(resized, dtype=np.uint8)
    rgb = apply_illumination_normalisation(rgb, illumination_stage)
    tensor = torch.tensor(rgb, dtype=torch.float32).permute(2, 0, 1).unsqueeze(0).div_(255.0)
    mask = torch.ones((1, 1, EMBEDDING_SIDE_PX, EMBEDDING_SIDE_PX), dtype=torch.bool)
    with torch.no_grad():
        return encoder(tensor, mask).pooled.squeeze(0).contiguous()


def command_embed(args: argparse.Namespace) -> int:
    inventory = load_cohort_inventory(args.inventory)
    splits = load_frozen_splits(args.splits)
    assert_inventory_matches_splits(inventory, splits)
    protected = _load_protected_identities(args.protected_registry)

    roles = {SplitRole.TRAIN, SplitRole.VALIDATION}
    if args.include_locked_test:
        print(
            "REFUSED: locked-test embeddings are not produced by this tool. "
            "The locked test is opened once, by the frozen evaluation stage.",
            file=sys.stderr,
        )
        return 2

    encoder, receipt = _build_encoder(
        args.encoder,
        checkpoint=args.encoder_checkpoint,
        checkpoint_sha256=args.encoder_checkpoint_sha256,
    )

    selected = [
        record
        for case_id in inventory.case_ids
        if splits.role_of(case_id) in roles
        for record in inventory.case(case_id).views
    ]
    for record in selected:
        if record.encoded_sha256 in protected or record.canonical_sha256 in protected:
            print(
                f"FATAL: {record.relative_path} matches a protected challenge identity",
                file=sys.stderr,
            )
            return 1

    print(f"embedding {len(selected)} images with {receipt['encoder_id']} ...")
    embeddings: dict[str, torch.Tensor] = {}
    for index, record in enumerate(selected, start=1):
        embeddings[record.relative_path] = _embed_image(
            encoder,
            args.archive_root / record.relative_path,
            illumination_stage=args.illumination,
        )
        if index % 50 == 0:
            print(f"  {index}/{len(selected)}")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "schema_version": "dermamap.grading-embeddings.v1",
            "encoder": receipt,
            "illumination_normalisation": args.illumination,
            "embedding_side_px": EMBEDDING_SIDE_PX,
            "embeddings": embeddings,
        },
        args.output,
    )
    digest = hashlib.sha256(args.output.read_bytes()).hexdigest()
    print(f"embeddings written: {args.output}")
    print(f"sha256: {digest}")
    print(f"images: {len(embeddings)}  channels: {next(iter(embeddings.values())).shape[-1]}")
    return 0


def command_train(args: argparse.Namespace) -> int:
    bundle = torch.load(args.embeddings, map_location="cpu", weights_only=False)
    if bundle.get("schema_version") != "dermamap.grading-embeddings.v1":
        print("ERROR: embeddings bundle has an unexpected schema", file=sys.stderr)
        return 2
    inventory = load_cohort_inventory(args.inventory)
    splits = load_frozen_splits(args.splits)

    config = GradingRunConfig(
        run_id=args.run_id,
        purpose=args.purpose,
        seed=args.seed,
        epochs=args.epochs,
        learning_rate=args.learning_rate,
        weight_decay=1e-4,
        batch_size=args.batch_size,
        view_dropout_probability=args.view_dropout,
        hidden_channels=args.hidden_channels,
        cross_validation_folds=args.folds,
        encoder_id=bundle["encoder"]["encoder_id"],
        loss_weight_iga=1.0,
        loss_weight_pih=0.5,
        loss_weight_morphology=0.3,
        loss_weight_scar=0.2,
    )
    try:
        receipt = run_grading_training(
            config=config,
            embeddings_by_image=bundle["embeddings"],
            inventory=inventory,
            splits=splits,
            grade_csv_path=args.grades,
            encoder_receipt=bundle["encoder"],
            output_dir=args.output_dir,
        )
    except GradingTrainingError as exc:
        print(f"GRADING_RUN_FAILED: {exc}", file=sys.stderr)
        return 1

    print(f"run_id: {receipt['run_id']}")
    print(f"trained cases: {receipt['splits']['trained_case_count']}")
    if receipt["grades"]["cases_needing_adjudication"]:
        print(
            "cases needing human adjudication (excluded): "
            f"{receipt['grades']['cases_needing_adjudication']}"
        )
    print("\ncross-validation (model selection only, NOT an accuracy claim):")
    for fold in receipt["cross_validation"]["folds"]:
        print(
            f"  fold {fold['fold']}: n={fold['holdout_cases']:>3} "
            f"exact={fold['exact_agreement']:.3f} "
            f"within1={fold['within_one_agreement']:.3f} "
            f"qwk={fold['quadratic_weighted_kappa']:+.3f}"
        )
    folds = receipt["cross_validation"]["folds"]
    if folds:
        print(f"  mean within-1: {sum(f['within_one_agreement'] for f in folds) / len(folds):.3f}")
    print(f"\nreceipt: {args.output_dir / (config.run_id + '.grading-receipt.json')}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    embed = sub.add_parser("embed", help="extract encoder embeddings for admitted cases")
    embed.add_argument("--archive-root", type=Path, required=True)
    embed.add_argument("--inventory", type=Path, required=True)
    embed.add_argument("--splits", type=Path, required=True)
    embed.add_argument("--output", type=Path, required=True)
    embed.add_argument(
        "--encoder",
        choices=["dinov2_vitb14_pinned", "owned_conv_random_init"],
        default="dinov2_vitb14_pinned",
    )
    embed.add_argument("--encoder-checkpoint", type=Path, default=None)
    embed.add_argument("--encoder-checkpoint-sha256", default=None)
    embed.add_argument(
        "--illumination",
        choices=["none", ILLUMINATION_SKIN_GREY_WORLD_V1],
        default=ILLUMINATION_SKIN_GREY_WORLD_V1,
    )
    embed.add_argument(
        "--protected-registry",
        type=Path,
        default=Path("governance/protected_challenge_images.v1.json"),
    )
    embed.add_argument("--include-locked-test", action="store_true")
    embed.set_defaults(handler=command_embed)

    train = sub.add_parser("train", help="fit the CORAL grading model")
    train.add_argument("--embeddings", type=Path, required=True)
    train.add_argument("--inventory", type=Path, required=True)
    train.add_argument("--splits", type=Path, required=True)
    train.add_argument("--grades", type=Path, required=True)
    train.add_argument("--output-dir", type=Path, required=True)
    train.add_argument("--run-id", required=True)
    train.add_argument(
        "--purpose",
        choices=["software_fixture", "model_development"],
        default="model_development",
    )
    train.add_argument("--seed", type=int, default=20260726)
    train.add_argument("--epochs", type=int, default=60)
    train.add_argument("--learning-rate", type=float, default=1e-3)
    train.add_argument("--batch-size", type=int, default=16)
    train.add_argument("--view-dropout", type=float, default=0.3)
    train.add_argument("--hidden-channels", type=int, default=256)
    train.add_argument("--folds", type=int, default=5)
    train.set_defaults(handler=command_train)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return int(args.handler(args))


if __name__ == "__main__":
    raise SystemExit(main())
