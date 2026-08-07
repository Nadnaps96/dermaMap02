"""Bounded, metadata-stripping image intake for untrusted uploads.

The caller receives an oriented, immutable RGB array suitable for a future
model pipeline.  Original EXIF, ICC, filenames, and ancillary chunks are not
copied into that array or the public metadata contract.
"""

from __future__ import annotations

import hashlib
import warnings
from dataclasses import dataclass
from io import BytesIO
from types import MappingProxyType
from typing import Final

import numpy as np
from numpy.typing import NDArray
from PIL import Image, ImageOps, UnidentifiedImageError

HARD_MAX_ENCODED_BYTES: Final = 20 * 1024 * 1024
HARD_MAX_DIMENSION_PX: Final = 12_000
HARD_MAX_PIXELS: Final = 40_000_000
MIN_RECOMMENDED_SHORT_SIDE_PX: Final = 720

_FORMAT_TO_MEDIA_TYPE: Final = MappingProxyType(
    {
        "JPEG": "image/jpeg",
        "PNG": "image/png",
        "WEBP": "image/webp",
    }
)
_MEDIA_TYPE_ALIASES: Final = MappingProxyType(
    {
        "image/jpg": "image/jpeg",
        "image/pjpeg": "image/jpeg",
        "application/octet-stream": None,
    }
)


class ImageIntakeError(ValueError):
    """Structured rejection from the untrusted image boundary."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


@dataclass(frozen=True, slots=True)
class ImageIntakePolicy:
    """Resource and format limits for one intake surface.

    Values can be reduced for a deployment but cannot exceed the hard process
    envelope defined in this module.
    """

    max_encoded_bytes: int = HARD_MAX_ENCODED_BYTES
    max_dimension_px: int = HARD_MAX_DIMENSION_PX
    max_pixels: int = HARD_MAX_PIXELS
    min_recommended_short_side_px: int = MIN_RECOMMENDED_SHORT_SIDE_PX

    def __post_init__(self) -> None:
        limits = (
            ("max_encoded_bytes", self.max_encoded_bytes, HARD_MAX_ENCODED_BYTES),
            ("max_dimension_px", self.max_dimension_px, HARD_MAX_DIMENSION_PX),
            ("max_pixels", self.max_pixels, HARD_MAX_PIXELS),
        )
        for name, value, hard_limit in limits:
            invalid_value = isinstance(value, bool) or not isinstance(value, int)
            if invalid_value or not 1 <= value <= hard_limit:
                raise ValueError(f"{name} must be an integer in [1, {hard_limit}]")
        if (
            isinstance(self.min_recommended_short_side_px, bool)
            or not isinstance(self.min_recommended_short_side_px, int)
            or self.min_recommended_short_side_px < 1
            or self.min_recommended_short_side_px > self.max_dimension_px
        ):
            raise ValueError(
                "min_recommended_short_side_px must be a positive integer no greater "
                "than max_dimension_px"
            )


DEFAULT_INTAKE_POLICY: Final = ImageIntakePolicy()


@dataclass(frozen=True, slots=True)
class DecodedImage:
    """Sanitized image and non-diagnostic intake metadata."""

    rgb: NDArray[np.uint8]
    encoded_sha256: str
    encoded_bytes: int
    detected_format: str
    detected_media_type: str
    original_width_px: int
    original_height_px: int
    oriented_width_px: int
    oriented_height_px: int
    original_mode: str
    exif_orientation_applied: bool
    source_had_alpha: bool
    source_had_icc_profile: bool
    warnings: tuple[str, ...]

    @property
    def short_side_px(self) -> int:
        return min(self.oriented_width_px, self.oriented_height_px)


def _validate_resource_envelope(
    width: int,
    height: int,
    *,
    policy: ImageIntakePolicy,
) -> None:
    if width < 1 or height < 1:
        raise ImageIntakeError("invalid_image", "Image dimensions must be positive.")
    if width > policy.max_dimension_px or height > policy.max_dimension_px:
        raise ImageIntakeError(
            "image_dimensions_exceeded",
            f"Image sides cannot exceed {policy.max_dimension_px} pixels.",
        )
    if width * height > policy.max_pixels:
        raise ImageIntakeError(
            "image_pixels_exceeded",
            f"Image pixel count cannot exceed {policy.max_pixels}.",
        )


def _normalise_declared_media_type(value: str | None) -> str | None:
    if value is None:
        return None
    media_type = value.split(";", maxsplit=1)[0].strip().lower()
    return _MEDIA_TYPE_ALIASES.get(media_type, media_type)


def decode_image_bytes(
    payload: bytes,
    *,
    declared_media_type: str | None = None,
    policy: ImageIntakePolicy = DEFAULT_INTAKE_POLICY,
) -> DecodedImage:
    """Decode and sanitize one untrusted encoded image.

    The encoded payload is bounded before any parser runs.  Type is determined
    from decoded content, never the upload filename or declared media type.
    """

    if not isinstance(payload, bytes):
        raise TypeError("payload must be bytes")
    if not payload:
        raise ImageIntakeError("empty_image", "The uploaded image is empty.")
    if len(payload) > policy.max_encoded_bytes:
        raise ImageIntakeError(
            "payload_too_large",
            f"Encoded image cannot exceed {policy.max_encoded_bytes} bytes.",
        )

    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            with Image.open(BytesIO(payload)) as source:
                detected_format = (source.format or "").upper()
                if detected_format not in _FORMAT_TO_MEDIA_TYPE:
                    raise ImageIntakeError(
                        "unsupported_image_format",
                        "Only static JPEG, PNG, and WebP images are accepted.",
                    )
                frame_count = int(getattr(source, "n_frames", 1))
                if frame_count != 1:
                    raise ImageIntakeError(
                        "animated_image_not_supported",
                        "Animated or multi-frame images are not accepted.",
                    )

                original_width, original_height = source.size
                _validate_resource_envelope(
                    original_width,
                    original_height,
                    policy=policy,
                )
                original_mode = source.mode
                source_had_alpha = "A" in source.getbands() or "transparency" in source.info
                source_had_icc_profile = bool(source.info.get("icc_profile"))
                try:
                    orientation = int(source.getexif().get(274, 1))
                except (AttributeError, TypeError, ValueError):
                    orientation = 1

                source.load()
                oriented = ImageOps.exif_transpose(source)
                oriented.load()
                oriented_width, oriented_height = oriented.size
                _validate_resource_envelope(
                    oriented_width,
                    oriented_height,
                    policy=policy,
                )
                with oriented.convert("RGB") as rgb_image:
                    rgb = np.asarray(rgb_image, dtype=np.uint8).copy()
    except ImageIntakeError:
        raise
    except (Image.DecompressionBombError, Image.DecompressionBombWarning) as error:
        raise ImageIntakeError(
            "image_pixels_exceeded",
            "The decoded image exceeds the safe pixel envelope.",
        ) from error
    except (OSError, SyntaxError, UnidentifiedImageError, ValueError) as error:
        raise ImageIntakeError(
            "invalid_image",
            "The payload is not a complete, decodable image.",
        ) from error

    rgb.setflags(write=False)
    detected_media_type = _FORMAT_TO_MEDIA_TYPE[detected_format]
    warnings_found: list[str] = []
    declared = _normalise_declared_media_type(declared_media_type)
    if declared is not None and declared != detected_media_type:
        warnings_found.append("declared_media_type_mismatch")
    if min(oriented_width, oriented_height) < policy.min_recommended_short_side_px:
        warnings_found.append("limited_resolution")
    if source_had_alpha:
        warnings_found.append("alpha_channel_flattened")

    return DecodedImage(
        rgb=rgb,
        encoded_sha256=hashlib.sha256(payload).hexdigest(),
        encoded_bytes=len(payload),
        detected_format=detected_format.lower(),
        detected_media_type=detected_media_type,
        original_width_px=original_width,
        original_height_px=original_height,
        oriented_width_px=oriented_width,
        oriented_height_px=oriented_height,
        original_mode=original_mode,
        exif_orientation_applied=orientation in {2, 3, 4, 5, 6, 7, 8},
        source_had_alpha=source_had_alpha,
        source_had_icc_profile=source_had_icc_profile,
        warnings=tuple(warnings_found),
    )
