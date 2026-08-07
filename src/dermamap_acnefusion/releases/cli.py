"""Read-only command-line validation for immutable release packages."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Final, TextIO

from .validation import ReleaseValidationError, validate_release_package

SUMMARY_SCHEMA_VERSION: Final = "dermamap.release-validation-summary.v1"
VALIDATION_SCOPE: Final = "receipt_schema_and_package_integrity_only"
INVALID_PACKAGE_EXIT: Final = 2
INTERNAL_FAILURE_EXIT: Final = 3


def _emit(stream: TextIO, payload: dict[str, object]) -> None:
    print(
        json.dumps(
            payload,
            allow_nan=False,
            ensure_ascii=False,
            separators=(",", ":"),
            sort_keys=True,
        ),
        file=stream,
    )


def _validate(package_root: Path) -> int:
    validated = validate_release_package(package_root)
    receipt = validated.receipt
    _emit(
        sys.stdout,
        {
            "approval_decision": receipt.approval.decision.value,
            "declared_capabilities": receipt.capabilities.model_dump(mode="json"),
            "package_valid": True,
            "permitted_roles": sorted(role.value for role in receipt.approval.permitted_roles),
            "receipt_sha256": validated.receipt_sha256,
            "release_id": receipt.release_id,
            "schema_version": SUMMARY_SCHEMA_VERSION,
            "validation_scope": VALIDATION_SCOPE,
        },
    )
    return 0


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="dermamap-validate-release",
        description=(
            "Validate receipt schema, declared files, byte lengths, and SHA-256 digests "
            "without loading a model."
        ),
    )
    parser.add_argument(
        "package",
        type=Path,
        help="read-only release package directory",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        return _validate(args.package)
    except ReleaseValidationError as exc:
        _emit(
            sys.stderr,
            {
                "error_code": exc.code,
                "message": exc.message,
                "package_valid": False,
                "schema_version": SUMMARY_SCHEMA_VERSION,
                "validation_scope": VALIDATION_SCOPE,
            },
        )
        return INVALID_PACKAGE_EXIT
    except Exception:
        # Do not expose filesystem details or exception text from an unexpected failure.
        _emit(
            sys.stderr,
            {
                "error_code": "release_validation_failed",
                "message": "release validation failed closed",
                "package_valid": False,
                "schema_version": SUMMARY_SCHEMA_VERSION,
                "validation_scope": VALIDATION_SCOPE,
            },
        )
        return INTERNAL_FAILURE_EXIT


if __name__ == "__main__":
    raise SystemExit(main())
