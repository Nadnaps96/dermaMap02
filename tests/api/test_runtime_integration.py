from __future__ import annotations

from io import BytesIO

from fastapi.testclient import TestClient
from PIL import Image

from dermamap_acnefusion.api import create_app
from dermamap_acnefusion.releases import (
    EvidenceEnvelope,
    ReleaseCapabilities,
    ReleaseRole,
    ReleaseRuntimeStatus,
    RuntimeState,
)


def _png() -> bytes:
    image = Image.new("RGB", (800, 720), (116, 82, 62))
    buffer = BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


class _ReadyRuntime:
    status = ReleaseRuntimeStatus(
        state=RuntimeState.READY,
        status_code="ready",
        message="Receipt-bound evidence analysis is ready.",
        release_loaded=True,
        analysis_enabled=True,
        release_id="test-release-001",
        receipt_sha256="a" * 64,
        requested_role=ReleaseRole.RESEARCH_EVIDENCE,
        capabilities=ReleaseCapabilities(
            lesion_localization=True,
            lesion_state_classification=True,
            quality_abstention=True,
        ),
    )

    def analyze(self, image_bytes: bytes) -> EvidenceEnvelope:
        assert image_bytes.startswith(b"\x89PNG")
        return EvidenceEnvelope(
            release_id="test-release-001",
            receipt_sha256="a" * 64,
            findings=[
                {
                    "finding_id": "candidate-1",
                    "state": "active_acne",
                    "box": {
                        "x_min": 0.2,
                        "y_min": 0.3,
                        "x_max": 0.3,
                        "y_max": 0.4,
                    },
                    "model_score": 0.75,
                    "active_type": "papule",
                    "post_inflammatory_type": None,
                    "scar_type": None,
                    "hard_negative_type": None,
                    "deep_lesion_suspicion": "no",
                    "uncertainty_reasons": [],
                }
            ],
            abstained=False,
            abstention_reasons=[],
        )


def test_ready_receipt_bound_runtime_emits_public_analysis_contract() -> None:
    client = TestClient(create_app(runtime=_ReadyRuntime()))  # type: ignore[arg-type]

    model = client.get("/v1/model").json()
    assert model["release_id"] == "test-release-001"
    assert model["analysis_enabled"] is True

    response = client.post(
        "/v1/analyze",
        files={"image": ("capture.png", _png(), "image/png")},
    )
    assert response.status_code == 200
    body = response.json()
    assert body["schema_version"] == "dermamap-visible-evidence-response.2"
    assert body["model_release_id"] == "test-release-001"
    assert body["summary"]["visible_candidate_count"] == 1
    assert body["findings"][0]["active_type"] == "papule"
    assert body["physical_depth_mm"] is None
    assert body["treatment_recommendation_produced"] is False
