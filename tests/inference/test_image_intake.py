from __future__ import annotations

import hashlib
from io import BytesIO

import numpy as np
import pytest
from PIL import Image

from dermamap_acnefusion.inference.intake import (
    ImageIntakeError,
    ImageIntakePolicy,
    decode_image_bytes,
)


def _encoded_image(
    image_format: str,
    *,
    size: tuple[int, int] = (800, 720),
    mode: str = "RGB",
    exif: Image.Exif | None = None,
) -> bytes:
    image = Image.new(mode, size, (90, 120, 150, 180) if mode == "RGBA" else (90, 120, 150))
    buffer = BytesIO()
    save_kwargs = {} if exif is None else {"exif": exif}
    image.save(buffer, format=image_format, **save_kwargs)
    return buffer.getvalue()


def test_decodes_static_image_to_immutable_metadata_free_rgb() -> None:
    payload = _encoded_image("PNG")
    decoded = decode_image_bytes(payload, declared_media_type="image/png")

    assert decoded.rgb.shape == (720, 800, 3)
    assert decoded.rgb.dtype == np.uint8
    assert decoded.rgb.flags.writeable is False
    assert decoded.encoded_sha256 == hashlib.sha256(payload).hexdigest()
    assert decoded.detected_format == "png"
    assert decoded.detected_media_type == "image/png"
    assert decoded.warnings == ()


def test_content_type_is_untrusted_and_mismatch_is_reported() -> None:
    decoded = decode_image_bytes(
        _encoded_image("JPEG"),
        declared_media_type="image/png; charset=binary",
    )
    assert decoded.detected_media_type == "image/jpeg"
    assert decoded.warnings == ("declared_media_type_mismatch",)


def test_exif_orientation_is_applied_before_model_facing_array() -> None:
    exif = Image.Exif()
    exif[274] = 6
    decoded = decode_image_bytes(
        _encoded_image("JPEG", size=(30, 20), exif=exif),
        declared_media_type="image/jpeg",
    )
    assert (decoded.original_width_px, decoded.original_height_px) == (30, 20)
    assert (decoded.oriented_width_px, decoded.oriented_height_px) == (20, 30)
    assert decoded.rgb.shape == (30, 20, 3)
    assert decoded.exif_orientation_applied is True
    assert decoded.warnings == ("limited_resolution",)


def test_alpha_is_flattened_and_disclosed() -> None:
    decoded = decode_image_bytes(
        _encoded_image("PNG", mode="RGBA"),
        declared_media_type="image/png",
    )
    assert decoded.rgb.shape == (720, 800, 3)
    assert decoded.source_had_alpha is True
    assert decoded.warnings == ("alpha_channel_flattened",)


@pytest.mark.parametrize("payload", [b"", b"not an image", b"\x89PNG\r\n\x1a\n"])
def test_rejects_empty_or_invalid_payload(payload: bytes) -> None:
    with pytest.raises(ImageIntakeError) as caught:
        decode_image_bytes(payload)
    assert caught.value.code in {"empty_image", "invalid_image"}


def test_rejects_encoded_payload_before_parser_runs() -> None:
    policy = ImageIntakePolicy(max_encoded_bytes=32)
    with pytest.raises(ImageIntakeError, match="cannot exceed") as caught:
        decode_image_bytes(b"x" * 33, policy=policy)
    assert caught.value.code == "payload_too_large"


def test_rejects_dimensions_outside_deployment_policy() -> None:
    policy = ImageIntakePolicy(
        max_dimension_px=64,
        max_pixels=64 * 64,
        min_recommended_short_side_px=64,
    )
    with pytest.raises(ImageIntakeError) as caught:
        decode_image_bytes(_encoded_image("PNG", size=(65, 32)), policy=policy)
    assert caught.value.code == "image_dimensions_exceeded"


def test_rejects_decodable_but_unsupported_format() -> None:
    with pytest.raises(ImageIntakeError) as caught:
        decode_image_bytes(_encoded_image("GIF"))
    assert caught.value.code == "unsupported_image_format"
