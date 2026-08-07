"""Safe command-line entry point for evaluation policy and reports."""

from __future__ import annotations

import argparse
import json
import stat
import sys
from datetime import datetime
from pathlib import Path
from typing import Final

from pydantic import ValidationError

from dermamap_acnefusion.data.manifests import DatasetManifest, DatasetPolicyError

from .access import authorize_calibration_manifest, authorize_report_manifest
from .config import FrozenEvaluationConfig, load_evaluation_config
from .contracts import EvaluationCase, EvaluationContractError
from .reporting import (
    EvaluationArtifactBundle,
    EvaluationRunKind,
    build_artifact_bundle,
    build_evaluation_report,
)

MAX_MANIFEST_BYTES: Final = 256 * 1024
MAX_CASE_FILE_BYTES: Final = 256 * 1024 * 1024
MAX_CASE_LINE_BYTES: Final = 2 * 1024 * 1024
MAX_EVALUATION_CASES: Final = 100_000


def _bounded_regular_file(path: Path, *, maximum_bytes: int, label: str) -> None:
    if path.is_symlink():
        raise EvaluationContractError(f"{label} cannot be a symlink")
    try:
        file_stat = path.stat(follow_symlinks=False)
    except OSError as exc:
        raise EvaluationContractError(f"{label} is unavailable") from exc
    if not stat.S_ISREG(file_stat.st_mode):
        raise EvaluationContractError(f"{label} must be a regular file")
    if file_stat.st_size > maximum_bytes:
        raise EvaluationContractError(f"{label} exceeds the size limit")


def _load_dataset_manifest(path: Path) -> DatasetManifest:
    _bounded_regular_file(path, maximum_bytes=MAX_MANIFEST_BYTES, label="dataset manifest")
    try:
        return DatasetManifest.model_validate_json(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, ValueError) as exc:
        raise EvaluationContractError("dataset manifest is invalid") from exc


def _load_cases(path: Path, *, manifest: DatasetManifest) -> tuple[EvaluationCase, ...]:
    """Open case records only after the caller has completed role authorization."""

    _bounded_regular_file(path, maximum_bytes=MAX_CASE_FILE_BYTES, label="evaluation case file")
    cases: list[EvaluationCase] = []
    try:
        with path.open("rb") as stream:
            for line_number, raw_line in enumerate(stream, start=1):
                if len(raw_line) > MAX_CASE_LINE_BYTES:
                    raise EvaluationContractError(
                        f"evaluation case line {line_number} exceeds the size limit"
                    )
                if not raw_line.strip():
                    continue
                if len(cases) >= MAX_EVALUATION_CASES:
                    raise EvaluationContractError("evaluation case count exceeds the limit")
                try:
                    cases.append(EvaluationCase.model_validate_json(raw_line))
                except (ValidationError, ValueError) as exc:
                    raise EvaluationContractError(
                        f"evaluation case line {line_number} is invalid"
                    ) from exc
    except OSError as exc:
        raise EvaluationContractError("evaluation case file could not be read") from exc
    if len(cases) != manifest.image_count:
        raise EvaluationContractError(
            "evaluation case count does not match the admitted dataset manifest"
        )
    image_ids = [case.image_id for case in cases]
    if len(image_ids) != len(set(image_ids)):
        raise EvaluationContractError("evaluation image identifiers must be unique")
    observed_scopes = {case.annotation_scope.value for case in cases}
    if not observed_scopes.issubset(set(manifest.annotation_scopes)):
        raise EvaluationContractError(
            "evaluation case scopes are not declared by the admitted dataset manifest"
        )
    return tuple(cases)


def _parse_utc(value: str) -> datetime:
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as exc:
        raise EvaluationContractError("generated time must be ISO-8601 UTC") from exc
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        raise EvaluationContractError("generated time must be timezone-aware UTC")
    if parsed.utcoffset().total_seconds() != 0:
        raise EvaluationContractError("generated time must use UTC")
    return parsed


def _write_bundle(output_dir: Path, bundle: EvaluationArtifactBundle) -> None:
    if output_dir.is_symlink():
        raise EvaluationContractError("output directory cannot be a symlink")
    output_dir.mkdir(parents=True, exist_ok=True)
    if not output_dir.is_dir():
        raise EvaluationContractError("output path must be a directory")
    payloads = (
        ("evaluation_report.json", bundle.report_json),
        ("evaluation_report.md", bundle.report_markdown),
        ("evaluation_artifact_manifest.json", bundle.manifest_json),
    )
    destinations = tuple((output_dir / name, name, content) for name, content in payloads)
    for destination, name, _ in destinations:
        if destination.exists() or destination.is_symlink():
            raise EvaluationContractError(f"refusing to overwrite {name}")
    for destination, name, content in destinations:
        try:
            with destination.open("x", encoding="utf-8", newline="\n") as stream:
                stream.write(content)
        except OSError as exc:
            raise EvaluationContractError(f"could not write {name}") from exc


def _run_kind(value: str) -> EvaluationRunKind:
    return {
        "validation": EvaluationRunKind.ADMITTED_VALIDATION,
        "locked-test": EvaluationRunKind.ADMITTED_LOCKED_TEST,
    }[value]


def _validate_config_command(config: FrozenEvaluationConfig) -> int:
    print(
        json.dumps(
            {
                "schema_version": config.schema_version,
                "status": config.status.value,
                "fingerprint": config.fingerprint,
                "report_generation_enabled": config.status.value == "frozen",
                "physical_depth_mm": None,
            },
            sort_keys=True,
        )
    )
    return 0


def _authorize_calibration_command(args: argparse.Namespace) -> int:
    manifest = _load_dataset_manifest(Path(args.dataset_manifest))
    authorize_calibration_manifest(manifest)
    print(
        json.dumps(
            {
                "dataset_id": manifest.dataset_id,
                "role": manifest.role.value,
                "calibration_access": "authorized",
                "case_file_opened": False,
            },
            sort_keys=True,
        )
    )
    return 0


def _report_command(args: argparse.Namespace, config: FrozenEvaluationConfig) -> int:
    manifest = _load_dataset_manifest(Path(args.dataset_manifest))
    run_kind = _run_kind(args.role)

    # This gate intentionally precedes the first access to the case file.
    authorize_report_manifest(manifest, config=config, run_kind=run_kind)
    cases = _load_cases(Path(args.cases_jsonl), manifest=manifest)
    report = build_evaluation_report(
        cases,
        config=config,
        run_id=args.run_id,
        generated_at_utc=_parse_utc(args.generated_at_utc),
        run_kind=run_kind,
        model_release_id=args.model_release_id,
        dataset_manifest_sha256=manifest.file_manifest_sha256,
    )
    bundle = build_artifact_bundle(report)
    _write_bundle(Path(args.output_dir), bundle)
    print(
        json.dumps(
            {
                "run_id": report.run_id,
                "run_kind": report.run_kind.value,
                "output_dir": str(Path(args.output_dir)),
                "clinical_accuracy_established": False,
                "physical_depth_mm": None,
            },
            sort_keys=True,
        )
    )
    return 0


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="dermamap-evaluate",
        description="Fail-closed visible-evidence evaluation tooling.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)
    validate = subparsers.add_parser("validate-config")
    validate.add_argument("--config", required=True)

    authorize = subparsers.add_parser("authorize-calibration")
    authorize.add_argument("--dataset-manifest", required=True)

    report = subparsers.add_parser("report")
    report.add_argument("--config", required=True)
    report.add_argument("--role", choices=("validation", "locked-test"), required=True)
    report.add_argument("--dataset-manifest", required=True)
    report.add_argument("--cases-jsonl", required=True)
    report.add_argument("--model-release-id", required=True)
    report.add_argument("--run-id", required=True)
    report.add_argument("--generated-at-utc", required=True)
    report.add_argument("--output-dir", required=True)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        if args.command == "authorize-calibration":
            return _authorize_calibration_command(args)
        config = load_evaluation_config(args.config)
        if args.command == "validate-config":
            return _validate_config_command(config)
        return _report_command(args, config)
    except (
        DatasetPolicyError,
        EvaluationContractError,
        OSError,
        ValidationError,
        ValueError,
    ) as exc:
        print(f"evaluation refused: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
