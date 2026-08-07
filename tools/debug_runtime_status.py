#!/usr/bin/env python3
from __future__ import annotations

import json
import os
import sys
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

package = Path(
    os.environ.get("DERMAMAP_APPROVED_MODEL_PACKAGE", "/tmp/dm-pilot-smoke/release-package")
)
os.environ["DERMAMAP_APPROVED_MODEL_PACKAGE"] = str(package)
os.environ["DERMAMAP_ENABLE_ANALYSIS"] = "true"
os.environ["DERMAMAP_RESEARCH_PILOT_TRUST"] = "true"

from dermamap_acnefusion.api.app import _runtime_from_settings
from dermamap_acnefusion.api.settings import Settings
from dermamap_acnefusion.inference.checkpoint_engine import CheckpointInferenceEngine
from dermamap_acnefusion.releases.runtime import (
    ApprovalVerification,
    ApprovalVerificationDecision,
    InferenceRuntime,
    RuntimePolicy,
)
from dermamap_acnefusion.releases.schema import ReleaseRole
from dermamap_acnefusion.releases.validation import validate_release_package


def main() -> int:
    print("package_exists", package.exists(), package)
    validated = validate_release_package(package)
    print("validated", validated.receipt.release_id, validated.receipt_sha256[:16])

    def verifier(release):
        return ApprovalVerification(
            schema_version="dermamap.approval-verification.v1",
            decision=ApprovalVerificationDecision.VERIFIED,
            receipt_sha256=release.receipt_sha256,
            release_id=release.receipt.release_id,
            evidence_reference=release.receipt.approval.evidence_reference,
            verifier_id="debug-verifier",
            trust_root_id="debug-root",
            reason_code=None,
        )

    try:
        engine = CheckpointInferenceEngine.from_validated_release(validated)
        print("engine_ok", type(engine))
    except Exception:
        print("ENGINE_FAIL")
        traceback.print_exc()
        # Inspect checkpoint metadata
        import torch

        for path in package.rglob("*.bundle"):
            if "model_weights" in path.name or path.stat().st_size > 10_000:
                # try load
                try:
                    obj = torch.load(path, map_location="cpu", weights_only=False)
                    if isinstance(obj, dict) and "metadata" in obj:
                        md = obj["metadata"]
                        md = md if isinstance(md, dict) else md.model_dump(mode="json")
                        print("WEIGHTS", path)
                        print("META_KEYS", sorted(md.keys()))
                        print(
                            "RUNTIME_SIGNAL",
                            json.dumps(md.get("runtime_signal_policy"), indent=2)[:3000],
                        )
                        print("PRE", md.get("preprocessing"))
                        print("ARCH", md.get("architecture"))
                        break
                except Exception as exc:
                    print("skip", path, exc)
        return 2

    runtime = InferenceRuntime.from_package(
        package,
        policy=RuntimePolicy(
            schema_version="dermamap.runtime-policy.v1",
            requested_role=ReleaseRole.RESEARCH_EVIDENCE,
            analysis_requested=True,
            max_image_bytes=20_000_000,
            max_findings=80,
        ),
        approval_verifier=verifier,
        engine_loader=CheckpointInferenceEngine.from_validated_release,
    )
    print("RUNTIME", runtime.status.model_dump())
    settings_runtime = _runtime_from_settings(Settings())
    print("SETTINGS_RUNTIME", settings_runtime.status.model_dump())
    return 0 if runtime.status.analysis_enabled else 3


if __name__ == "__main__":
    raise SystemExit(main())
