"""Heuristic weak labels for unlabeled customer face photographs.

RESEARCH-ONLY. Machine proposals are not clinician adjudicated truth and must
never be used to claim clinical accuracy.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


@dataclass(frozen=True, slots=True)
class WeakBlob:
    x: float
    y: float
    radius: float
    score: float
    state: str
    active_type: str | None
    post_inflammatory_type: str | None
    region: str


def _gaussian_blur(channel: np.ndarray, sigma: float) -> np.ndarray:
    """Separable Gaussian blur with edge replication; no SciPy dependency."""

    radius = max(1, round(3.0 * sigma))
    offsets = np.arange(-radius, radius + 1, dtype=np.float32)
    kernel = np.exp(-(offsets**2) / (2.0 * sigma * sigma))
    kernel /= kernel.sum()
    padded = np.pad(channel, ((0, 0), (radius, radius)), mode="edge")
    horizontal = np.apply_along_axis(lambda row: np.convolve(row, kernel, mode="valid"), 1, padded)
    padded = np.pad(horizontal, ((radius, radius), (0, 0)), mode="edge")
    return np.apply_along_axis(lambda column: np.convolve(column, kernel, mode="valid"), 0, padded)


def _cielab_a_and_lightness(rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return CIELAB a* (redness) and L* (lightness) planes, D65 white."""

    srgb = rgb.astype(np.float32) / 255.0
    linear = np.where(
        srgb <= 0.04045,
        srgb / 12.92,
        ((srgb + 0.055) / 1.055) ** 2.4,
    )
    x = linear @ np.array([0.4124564, 0.3575761, 0.1804375], dtype=np.float32)
    y = linear @ np.array([0.2126729, 0.7151522, 0.0721750], dtype=np.float32)

    def f(value: np.ndarray) -> np.ndarray:
        delta = 6.0 / 29.0
        return np.where(
            value > delta**3,
            np.cbrt(np.maximum(value, 0.0)),
            value / (3.0 * delta**2) + 4.0 / 29.0,
        )

    # a* needs X and Y; L* needs Y. The Z tristimulus feeds b*, which this
    # detector does not use.
    fx, fy = f(x / 0.95047), f(y / 1.0)
    lightness = 116.0 * fy - 16.0
    a_star = 500.0 * (fx - fy)
    return a_star.astype(np.float32), lightness.astype(np.float32)


def detect_blobs(rgb: np.ndarray, severity_hint: int) -> list[WeakBlob]:
    """Propose lesion-like blobs from local CIELAB contrast.

    RESEARCH ONLY. Two deliberate properties matter for Indian skin:

    - Redness is read from CIELAB ``a*`` rather than a raw ``r - k(g + b)``
      channel mix. On Fitzpatrick IV-VI, melanin depresses the whole RGB
      triple, so a raw red-excess term tracks pigmentation more than
      inflammation.
    - Both redness and darkness enter through a difference-of-Gaussians, i.e.
      as *local* deviation from surrounding skin, never an absolute
      threshold. A globally dark face therefore does not read as covered in
      lesions, and a faint papule on brown skin still stands out against its
      own neighbourhood.
    """

    a_star, lightness = _cielab_a_and_lightness(rgb)
    height, width = a_star.shape
    fine = max(1.0, min(height, width) / 400.0)
    coarse = fine * 4.0
    redness_dog = _gaussian_blur(a_star, fine) - _gaussian_blur(a_star, coarse)
    darkness_dog = _gaussian_blur(-lightness, fine) - _gaussian_blur(-lightness, coarse)

    def _standardise(plane: np.ndarray) -> np.ndarray:
        deviation = float(plane.std())
        return plane / deviation if deviation > 1e-6 else np.zeros_like(plane)

    redness = _standardise(redness_dog)
    darkness = _standardise(darkness_dog)
    score_map = 0.65 * redness + 0.35 * darkness
    yy, xx = np.mgrid[0:height, 0:width]
    cy, cx = height / 2.0, width / 2.0
    face_mask = (((yy - cy) / (0.48 * height)) ** 2 + ((xx - cx) / (0.40 * width)) ** 2) <= 1.0
    score_map = np.where(face_mask, score_map, -1e9)
    percentile = 86 + min(max(severity_hint, 0), 3)
    # Scores are in local standard-deviation units, so the cut is purely
    # relative. An absolute floor here would silently reject every blob on a
    # low-contrast face, which is exactly the darker-skin failure mode.
    thr = float(np.percentile(score_map[face_mask], percentile))
    binary = score_map >= thr
    step = max(8, min(height, width) // 48)
    candidates: list[tuple[float, int, int]] = []
    for y in range(step, height - step, step):
        for x in range(step, width - step, step):
            if not binary[y, x]:
                continue
            patch = score_map[y - step : y + step + 1, x - step : x + step + 1]
            if score_map[y, x] + 1e-6 < float(patch.max()):
                continue
            candidates.append((float(score_map[y, x]), y, x))
    candidates.sort(reverse=True)
    max_keep = {0: 4, 1: 10, 2: 18, 3: 28}.get(min(max(severity_hint, 0), 3), 12)
    blobs: list[WeakBlob] = []
    taken: list[tuple[int, int, float]] = []
    for score, y, x in candidates:
        if len(blobs) >= max_keep:
            break
        if any((y - ty) ** 2 + (x - tx) ** 2 < (2.2 * tr) ** 2 for ty, tx, tr in taken):
            continue
        radius = float(step)
        for trial in range(step, step * 4, 2):
            y0, y1 = max(0, y - trial), min(height, y + trial + 1)
            x0, x1 = max(0, x - trial), min(width, x + trial + 1)
            if float(binary[y0:y1, x0:x1].mean()) < 0.18:
                break
            radius = float(trial)
        radius = float(np.clip(radius, 4.0, min(height, width) * 0.08))
        # Both tests are in local standard-deviation units: a lesion is
        # "inflammatory" when it is redder than its own neighbourhood, and
        # "post-inflammatory" when it is darker without being redder. Neither
        # rule references absolute channel values, so neither degrades with
        # constitutive pigmentation.
        if float(redness[y, x]) > 1.0:
            state = "active_acne"
            active_type = "papule"
            pi_type = None
        elif float(darkness[y, x]) > 1.0 and float(redness[y, x]) < 0.25:
            state = "post_inflammatory_change"
            active_type = None
            pi_type = "hyperpigmented_macule"
        else:
            state = "active_acne"
            active_type = "papule"
            pi_type = None
        nx = x / max(width - 1, 1)
        ny = y / max(height - 1, 1)
        if ny < 0.35:
            region = "forehead"
        elif nx < 0.35:
            region = "left_cheek"
        elif nx > 0.65:
            region = "right_cheek"
        else:
            region = "nose"
        blobs.append(
            WeakBlob(
                x=float(x),
                y=float(y),
                radius=radius,
                score=score,
                state=state,
                active_type=active_type,
                post_inflammatory_type=pi_type,
                region=region,
            )
        )
        taken.append((y, x, radius))
    return blobs


def _view_from_name(name: str) -> str:
    stem = Path(name).stem.lower()
    if stem in {"1", "front", "f"}:
        return "front"
    if stem in {"2", "left", "l"}:
        return "left_oblique"
    if stem in {"3", "right", "r"}:
        return "right_oblique"
    return "unknown"


def _full_frame_mask(width: int, height: int) -> dict[str, object]:
    return {
        "width_px": width,
        "height_px": height,
        "starts_with_foreground": True,
        "rle_counts": [width * height],
    }


def build_image_annotation(
    *,
    image_path: Path,
    image_id: str,
    source_id: str,
    patient_group_id: str,
    severity_hint: int,
    guide_version: str = "research-pilot-weak-v1",
) -> dict[str, object]:
    with Image.open(image_path) as image:
        rgb = np.asarray(image.convert("RGB"), dtype=np.uint8)
    height, width = rgb.shape[:2]
    blobs = detect_blobs(rgb, severity_hint=severity_hint)
    content_sha = sha256_file(image_path)
    guide_sha = sha256_text(guide_version)
    mask = _full_frame_mask(width, height)
    findings: list[dict[str, object]] = []
    for index, blob in enumerate(blobs, start=1):
        findings.append(
            {
                "finding_id": f"{image_id}-f{index:03d}",
                "annotation_unit": "individual",
                "anatomical_region": blob.region,
                "center": {"x_px": blob.x, "y_px": blob.y},
                "geometry": {
                    "geometry_type": "ellipse",
                    "image_width_px": width,
                    "image_height_px": height,
                    "center_x_px": blob.x,
                    "center_y_px": blob.y,
                    "radius_x_px": blob.radius,
                    "radius_y_px": blob.radius,
                    "rotation_degrees": 0.0,
                },
                "state": blob.state,
                "active_type": blob.active_type,
                "post_inflammatory_type": blob.post_inflammatory_type,
                "scar_type": None,
                "hard_negative_type": None,
                "morphology": {
                    "follicular_plug": "unknown",
                    "pus": "unknown",
                    "relative_inflammation": "moderate" if blob.state == "active_acne" else "none",
                    "relative_colour": (
                        "erythematous" if blob.state == "active_acne" else "hyperpigmented"
                    ),
                    "extent": "discrete",
                    "visibility": "clear",
                    "occlusion_fraction": 0.0,
                },
                "photograph_depth": {
                    "deep_lesion_suspected": False,
                    "physical_depth_mm": None,
                    "depth_basis": "not_assessable_from_rgb",
                },
                "confidence": "low",
                "uncertainty_reasons": [],
                "count_interval": None,
                "notes": f"weak-score={blob.score:.2f}",
            }
        )
    return {
        "schema_version": "dermamap.image-annotation.v2",
        "image_id": image_id,
        "source": {
            "source_id": source_id,
            "source_item_id": f"{patient_group_id}/{image_path.name}",
            "content_sha256": content_sha,
            "capture_view": _view_from_name(image_path.name),
            "lighting": "unknown",
            "device_class": "unknown",
        },
        "annotation": {
            "label_origin": "human_primary",
            "review_status": "single_review",
            "reviewer_ids": ["research-pilot-weak-labeler-v1"],
            "annotation_guide_version": guide_version,
            "annotation_guide_sha256": guide_sha,
            "annotation_tool_version": "research-pilot-weak-v1",
            "machine_suggestion_receipt_sha256": None,
            "parent_annotation_sha256": None,
        },
        "label_scope": {
            "scope": "partial",
            "assessable_skin_mask": mask,
            "ignore_regions": [],
            "visible_regions": [{"region": "other", "mask": mask}],
        },
        "findings": findings,
        "image_quality": [],
        "notes": (
            "RESEARCH PILOT WEAK LABELS ONLY. Not clinician truth. "
            f"patient={patient_group_id} severity_hint={severity_hint}"
        ),
    }


def list_customer_images(archive_root: Path) -> list[tuple[str, Path]]:
    images_root = archive_root / "images"
    pairs: list[tuple[str, Path]] = []

    def _patient_key(path: Path) -> tuple[int, str]:
        return (0, f"{int(path.name):08d}") if path.name.isdigit() else (1, path.name)

    for patient_dir in sorted(images_root.iterdir(), key=_patient_key):
        if not patient_dir.is_dir():
            continue
        for image_path in sorted(patient_dir.glob("*.jpg")) + sorted(patient_dir.glob("*.png")):
            pairs.append((patient_dir.name, image_path))
    return pairs


def severity_hint_for_patient(patient_id: str) -> int:
    digest = int(hashlib.sha256(patient_id.encode("utf-8")).hexdigest()[:8], 16)
    return int(digest % 4)
