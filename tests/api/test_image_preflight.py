from __future__ import annotations

from io import BytesIO

from fastapi.testclient import TestClient
from PIL import Image

from dermamap_acnefusion.api import create_app
from dermamap_acnefusion.api.settings import Settings


def _image_bytes(image_format: str, size: tuple[int, int] = (800, 720)) -> bytes:
    image = Image.new("RGB", size, (80, 110, 140))
    buffer = BytesIO()
    image.save(buffer, format=image_format)
    return buffer.getvalue()


def test_preflight_returns_versioned_non_diagnostic_metadata() -> None:
    client = TestClient(create_app())
    response = client.post(
        "/v1/preflight",
        files={"image": ("capture.png", _image_bytes("PNG"), "image/png")},
    )
    assert response.status_code == 200
    body = response.json()
    assert body["schema_version"] == "dermamap-image-preflight.1"
    assert body["accepted"] is True
    assert body["diagnostic_result_produced"] is False
    assert body["physical_depth_mm"] is None
    assert body["resolution_band"] == "standard"
    assert body["image"]["detected_format"] == "png"
    assert body["image"]["metadata_retained_for_analysis"] is False


def test_preflight_uses_decoded_type_not_filename_or_declared_type() -> None:
    client = TestClient(create_app())
    response = client.post(
        "/v1/preflight",
        files={"image": ("misleading.png", _image_bytes("JPEG"), "image/png")},
    )
    assert response.status_code == 200
    body = response.json()
    assert body["image"]["detected_format"] == "jpeg"
    assert body["warnings"] == ["declared_media_type_mismatch"]


def test_preflight_rejects_invalid_image_with_versioned_error() -> None:
    client = TestClient(create_app())
    response = client.post(
        "/v1/preflight",
        files={"image": ("bad.png", b"not-an-image", "image/png")},
    )
    assert response.status_code == 422
    detail = response.json()["detail"]
    assert detail["schema_version"] == "dermamap-api-error.1"
    assert detail["code"] == "invalid_image"
    assert detail["findings"] == []
    assert detail["physical_depth_mm"] is None


def test_preflight_rejects_unsupported_decoded_format() -> None:
    client = TestClient(create_app())
    response = client.post(
        "/v1/preflight",
        files={"image": ("capture.gif", _image_bytes("GIF"), "image/gif")},
    )
    assert response.status_code == 415
    assert response.json()["detail"]["code"] == "unsupported_image_format"


def test_preflight_applies_configured_encoded_byte_limit() -> None:
    # 1 KiB is the smallest limit the runtime policy accepts and is still far
    # below the test image, so the limit is what rejects the upload.
    client = TestClient(create_app(Settings(max_upload_bytes=1_024)))
    response = client.post(
        "/v1/preflight",
        files={"image": ("capture.png", _image_bytes("PNG"), "image/png")},
    )
    assert response.status_code == 413
    assert response.json()["detail"]["code"] == "payload_too_large"


def test_analyze_fails_closed_before_attempting_to_decode() -> None:
    client = TestClient(create_app(Settings(enable_analysis=True)))
    response = client.post(
        "/v1/analyze",
        files={"image": ("invalid.png", b"not-an-image", "image/png")},
    )
    assert response.status_code == 503
    detail = response.json()["detail"]
    assert detail["schema_version"] == "dermamap-api-error.1"
    assert detail["code"] == "release_not_configured"
    assert detail["retryable"] is True
