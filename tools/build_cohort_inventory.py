#!/usr/bin/env python3
"""Measure and inventory a governed customer archive without moving pixels.

Reads case-per-directory face photographs from a governed store OUTSIDE the
repository, measures per-image identity and quality signals, estimates skin
tone before and after the shared illumination-normalisation stage, audits the
cohort against the protected challenge registry, and writes an immutable
inventory CSV plus a JSON summary into the governed store's ``derived/`` root.

No pixels, crops, or embeddings are written. Output rows carry hashes and
scalar measurements only.

Usage:
    python tools/build_cohort_inventory.py \
        --archive-root /path/to/governed/customer_archive_229 \
        --output-dir  /path/to/governed/derived
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from dermamap_acnefusion.data.index import canonical_pixel_sha256  # noqa: E402
from dermamap_acnefusion.inference.preprocessing import (  # noqa: E402
    ILLUMINATION_SKIN_GREY_WORLD_V1,
    estimate_ita_rgb8,
    normalise_illumination_rgb8,
)

INVENTORY_SCHEMA_VERSION = "dermamap.cohort-inventory.v1"
FOCUS_GRADE_ONLY_THRESHOLD = 25.0
VIEW_ROLES = {"1": "frontal", "2": "oblique_a", "3": "oblique_b"}

# The cohort spans 20 distinct capture resolutions. Laplacian variance and ITA
# are both resolution-sensitive, so every measurement runs on a fixed-long-edge
# working copy: the scores become comparable across cases, and peak memory
# stays bounded regardless of a 40 MP source.
MEASUREMENT_LONG_EDGE_PX = 1024

Image.MAX_IMAGE_PIXELS = 120_000_000


@dataclass(frozen=True, slots=True)
class ImageInventoryRow:
    case_id: str
    view_index: str
    view_role: str
    relative_path: str
    encoded_sha256: str
    canonical_sha256: str
    encoded_bytes: int
    width_px: int
    height_px: int
    megapixels: float
    focus_laplacian_var: float
    mean_luma: float
    ita_raw_degrees: float
    tone_group_raw: str
    ita_corrected_degrees: float
    tone_group_corrected: str
    illumination_stage: str
    illumination_applied: bool
    gain_r: float
    gain_g: float
    gain_b: float


def _laplacian_variance(gray: np.ndarray) -> float:
    interior = gray[1:-1, 1:-1]
    laplacian = gray[:-2, 1:-1] + gray[2:, 1:-1] + gray[1:-1, :-2] + gray[1:-1, 2:] - 4.0 * interior
    return float(np.var(laplacian))


def measure_image(arguments: tuple[str, str, str]) -> ImageInventoryRow:
    archive_root, case_id, name = arguments
    path = Path(archive_root) / "images" / case_id / name
    payload = path.read_bytes()
    encoded_sha256 = hashlib.sha256(payload).hexdigest()
    with Image.open(path) as source:
        oriented = ImageOps.exif_transpose(source)
        full = oriented.convert("RGB")
        width, height = full.size
        # Canonical identity must bind the full oriented pixels, exactly as
        # the governed dataset loader computes it.
        canonical_sha256 = canonical_pixel_sha256(np.asarray(full, dtype=np.uint8))
        working = full.copy()
        working.thumbnail(
            (MEASUREMENT_LONG_EDGE_PX, MEASUREMENT_LONG_EDGE_PX),
            Image.Resampling.BILINEAR,
        )
        rgb = np.asarray(working, dtype=np.uint8)
        working.close()
        full.close()

    gray = (
        0.299 * rgb[:, :, 0].astype(np.float32)
        + 0.587 * rgb[:, :, 1].astype(np.float32)
        + 0.114 * rgb[:, :, 2].astype(np.float32)
    )
    raw_tone = estimate_ita_rgb8(rgb)
    corrected = normalise_illumination_rgb8(rgb)
    corrected_tone = estimate_ita_rgb8(corrected.rgb)

    stem = Path(name).stem
    return ImageInventoryRow(
        case_id=case_id,
        view_index=stem,
        view_role=VIEW_ROLES.get(stem, "unknown"),
        relative_path=f"images/{case_id}/{name}",
        encoded_sha256=encoded_sha256,
        canonical_sha256=canonical_sha256,
        encoded_bytes=len(payload),
        width_px=width,
        height_px=height,
        megapixels=round(width * height / 1e6, 2),
        focus_laplacian_var=round(_laplacian_variance(gray), 2),
        mean_luma=round(float(gray.mean()), 2),
        ita_raw_degrees=round(raw_tone.ita_degrees, 2),
        tone_group_raw=raw_tone.tone_group,
        ita_corrected_degrees=round(corrected_tone.ita_degrees, 2),
        tone_group_corrected=corrected_tone.tone_group,
        illumination_stage=ILLUMINATION_SKIN_GREY_WORLD_V1,
        illumination_applied=corrected.applied,
        gain_r=round(corrected.channel_gains[0], 4),
        gain_g=round(corrected.channel_gains[1], 4),
        gain_b=round(corrected.channel_gains[2], 4),
    )


def _case_sort_key(case_id: str) -> tuple[int, str]:
    return (0, f"{int(case_id):08d}") if case_id.isdigit() else (1, case_id)


def load_protected_identities(registry_path: Path) -> frozenset[str]:
    registry = json.loads(registry_path.read_text(encoding="utf-8"))
    identities: set[str] = set()
    for image in registry["images"]:
        identities.add(image["encoded_sha256"])
        identities.add(image["canonical_sha256"])
    return frozenset(identities)


def build_case_summaries(rows: list[ImageInventoryRow]) -> dict[str, dict[str, object]]:
    cases: dict[str, list[ImageInventoryRow]] = {}
    for row in rows:
        cases.setdefault(row.case_id, []).append(row)
    summaries: dict[str, dict[str, object]] = {}
    for case_id, case_rows in cases.items():
        case_rows.sort(key=lambda item: item.view_index)
        raw_groups = {row.tone_group_raw for row in case_rows}
        corrected_groups = {row.tone_group_corrected for row in case_rows}
        worst_focus = min(row.focus_laplacian_var for row in case_rows)
        frontal_focus = next(
            (row.focus_laplacian_var for row in case_rows if row.view_role == "frontal"),
            worst_focus,
        )
        if len(corrected_groups) == 1:
            tone_confidence = "high"
        elif len(corrected_groups) == 2:
            tone_confidence = "medium"
        else:
            tone_confidence = "low"
        summaries[case_id] = {
            "view_count": len(case_rows),
            "assessability": (
                "grade_only" if frontal_focus < FOCUS_GRADE_ONLY_THRESHOLD else "full"
            ),
            "worst_focus_laplacian_var": worst_focus,
            "tone_groups_raw": sorted(raw_groups),
            "tone_groups_corrected": sorted(corrected_groups),
            "tone_consistent_raw": len(raw_groups) == 1,
            "tone_consistent_corrected": len(corrected_groups) == 1,
            "tone_confidence": tone_confidence,
            "median_ita_corrected": round(
                float(np.median([row.ita_corrected_degrees for row in case_rows])), 2
            ),
        }
    return summaries


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--protected-registry",
        type=Path,
        default=PROJECT_ROOT / "governance" / "protected_challenge_images.v1.json",
    )
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()

    images_root = args.archive_root / "images"
    if not images_root.is_dir():
        print(f"ERROR: {images_root} is not a directory", file=sys.stderr)
        return 2
    protected = load_protected_identities(args.protected_registry)

    work: list[tuple[str, str, str]] = []
    for case_dir in sorted(
        (item for item in images_root.iterdir() if item.is_dir()),
        key=lambda item: _case_sort_key(item.name),
    ):
        for image_path in sorted(case_dir.glob("*.jpg")):
            work.append((str(args.archive_root), case_dir.name, image_path.name))
    print(f"measuring {len(work)} images across {len({w[1] for w in work})} cases ...")

    rows: list[ImageInventoryRow] = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for index, row in enumerate(pool.map(measure_image, work, chunksize=4), start=1):
            rows.append(row)
            if index % 100 == 0:
                print(f"  {index}/{len(work)}")
    rows.sort(key=lambda item: (_case_sort_key(item.case_id), item.view_index))

    protected_hits = [
        row.relative_path
        for row in rows
        if row.encoded_sha256 in protected or row.canonical_sha256 in protected
    ]
    encoded_counts: dict[str, int] = {}
    canonical_counts: dict[str, int] = {}
    for row in rows:
        encoded_counts[row.encoded_sha256] = encoded_counts.get(row.encoded_sha256, 0) + 1
        canonical_counts[row.canonical_sha256] = canonical_counts.get(row.canonical_sha256, 0) + 1
    exact_duplicates = sorted(
        hash_value for hash_value, count in encoded_counts.items() if count > 1
    )
    pixel_duplicates = sorted(
        hash_value for hash_value, count in canonical_counts.items() if count > 1
    )

    case_summaries = build_case_summaries(rows)
    raw_inconsistent = sum(
        1 for summary in case_summaries.values() if not summary["tone_consistent_raw"]
    )
    corrected_inconsistent = sum(
        1 for summary in case_summaries.values() if not summary["tone_consistent_corrected"]
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = args.output_dir / "cohort_inventory.v1.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(asdict(rows[0])))
        writer.writeheader()
        for row in rows:
            writer.writerow(asdict(row))
    inventory_sha256 = hashlib.sha256(csv_path.read_bytes()).hexdigest()

    summary = {
        "schema_version": INVENTORY_SCHEMA_VERSION,
        "archive_root": str(args.archive_root),
        "inventory_csv": csv_path.name,
        "inventory_csv_sha256": inventory_sha256,
        "case_count": len(case_summaries),
        "image_count": len(rows),
        "protected_challenge_overlap": protected_hits,
        "exact_duplicate_encoded_sha256": exact_duplicates,
        "exact_duplicate_canonical_sha256": pixel_duplicates,
        "focus": {
            "median_laplacian_var": round(
                float(np.median([row.focus_laplacian_var for row in rows])), 2
            ),
            "grade_only_cases": sorted(
                (
                    case_id
                    for case_id, summary_row in case_summaries.items()
                    if summary_row["assessability"] == "grade_only"
                ),
                key=_case_sort_key,
            ),
        },
        "luma": {
            "min": round(min(row.mean_luma for row in rows), 2),
            "max": round(max(row.mean_luma for row in rows), 2),
        },
        "tone": {
            "median_ita_raw": round(float(np.median([row.ita_raw_degrees for row in rows])), 2),
            "median_ita_corrected": round(
                float(np.median([row.ita_corrected_degrees for row in rows])), 2
            ),
            "cases_tone_inconsistent_raw": raw_inconsistent,
            "cases_tone_inconsistent_corrected": corrected_inconsistent,
            "tone_group_distribution_corrected": {
                group: sum(
                    1
                    for summary_row in case_summaries.values()
                    if len(summary_row["tone_groups_corrected"]) == 1
                    and summary_row["tone_groups_corrected"][0] == group
                )
                for group in ("very_light", "light", "intermediate", "tan", "brown", "dark")
            },
        },
        "case_summaries": {
            case_id: case_summaries[case_id]
            for case_id in sorted(case_summaries, key=_case_sort_key)
        },
    }
    summary_path = args.output_dir / "cohort_inventory.v1.summary.json"
    summary_path.write_text(json.dumps(summary, indent=1, sort_keys=False) + "\n", encoding="utf-8")

    print(f"\ninventory: {csv_path}")
    print(f"summary:   {summary_path}")
    print(f"cases={len(case_summaries)} images={len(rows)}")
    print(f"protected-challenge overlap: {len(protected_hits)} (must be 0)")
    print(f"exact duplicate files: {len(exact_duplicates)}")
    print(f"exact duplicate pixels: {len(pixel_duplicates)}")
    print(
        "tone inconsistent cases: "
        f"raw {raw_inconsistent}/{len(case_summaries)} -> "
        f"corrected {corrected_inconsistent}/{len(case_summaries)}"
    )
    if protected_hits:
        print("FATAL: protected challenge identity found in the archive", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
