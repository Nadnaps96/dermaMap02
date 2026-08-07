"""Command-line entrypoint for validation, training, resume and fixture proof."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from dermamap_acnefusion.training.config import load_training_run_config
from dermamap_acnefusion.training.fixture import write_software_fixture
from dermamap_acnefusion.training.trainer import load_training_catalog, run_training


def _emit(payload: dict[str, Any]) -> None:
    print(
        json.dumps(
            payload,
            allow_nan=False,
            ensure_ascii=False,
            separators=(",", ":"),
            sort_keys=True,
        )
    )


def _validate(config_path: Path) -> int:
    loaded = load_training_run_config(config_path)
    catalog = load_training_catalog(loaded.config)
    # Resolve and decode every asset, not only its control-plane hashes.
    for dataset in catalog.datasets:
        for index in range(len(dataset)):
            dataset[index]
    _emit(
        {
            "config_sha256": loaded.config_semantic_sha256,
            "data_sha256": catalog.data_fingerprint,
            "dataset_count": len(catalog.datasets),
            "status": "admitted",
            "train_image_count": sum(len(item) for item in catalog.train_datasets),
        }
    )
    return 0


def _train(config_path: Path) -> int:
    result = run_training(load_training_run_config(config_path))
    _emit({"result": result.to_dict(), "status": "candidate_checkpoint_written"})
    return 0


def _fixture(
    output: Path,
    *,
    protected_registry: Path,
    execute: bool,
) -> int:
    config_path = write_software_fixture(
        output,
        protected_identity_registry=protected_registry,
    )
    if execute:
        return _train(config_path)
    _emit({"config_path": str(config_path), "status": "software_fixture_written"})
    return 0


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="dermamap-train",
        description="Governed deterministic training for admitted DermaMap sources.",
    )
    commands = parser.add_subparsers(dest="command", required=True)

    validate = commands.add_parser("validate", help="validate all admitted bytes and joins")
    validate.add_argument("--config", type=Path, required=True)

    train = commands.add_parser("train", help="execute or resume the pinned run")
    train.add_argument("--config", type=Path, required=True)

    fixture = commands.add_parser(
        "fixture",
        help="write a non-human software fixture outside the repository",
    )
    fixture.add_argument("--output", type=Path, required=True)
    fixture.add_argument(
        "--protected-registry",
        type=Path,
        default=Path("governance/protected_challenge_images.v1.json"),
    )
    fixture.add_argument(
        "--execute",
        action="store_true",
        help="train the one-step fixture immediately after creating it",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        if args.command == "validate":
            return _validate(args.config)
        if args.command == "train":
            return _train(args.config)
        return _fixture(
            args.output,
            protected_registry=args.protected_registry,
            execute=args.execute,
        )
    except (OSError, RuntimeError, ValueError) as exc:
        print(f"dermamap-train: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
