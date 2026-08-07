#!/usr/bin/env python3
"""Render lesion-detection overlays so a human can inspect detector quality.

Writes annotated JPEGs into the governed store. Nothing here is a clinical
result; the overlays exist so a clinician can look at the boxes and say which
ones are wrong, which is how the first real labels get created.

    python tools/render_detection_overlays.py \
        --images <dir-or-files> --output-dir <governed-store>/derived/overlays
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageOps

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from dermamap_acnefusion.analysis.lesion_detector import (  # noqa: E402
    detect_lesions,
)

Image.MAX_IMAGE_PIXELS = 120_000_000

COLOURS = {
    "papule": (255, 70, 70),
    "pustule": (255, 200, 0),
    "nodule": (255, 0, 140),
    "open_comedone": (40, 40, 40),
    "closed_comedone": (250, 250, 250),
    "post_inflammatory_hyperpigmentation": (120, 150, 255),
    "post_inflammatory_erythema": (255, 140, 190),
    "scar_candidate": (150, 255, 210),
}


def render(path: Path, output_dir: Path, *, sensitivity: float, show_mask: bool) -> dict:
    with Image.open(path) as source:
        rgb = np.asarray(ImageOps.exif_transpose(source).convert("RGB"), dtype=np.uint8)
    result = detect_lesions(rgb, sensitivity=sensitivity)
    canvas = Image.fromarray(result.working_rgb).convert("RGB")

    if show_mask:
        # Dim everything outside the searched skin region.
        overlay = np.asarray(canvas).astype(np.float32)
        dim = overlay * 0.45
        skin = result.skin_mask[:, :, None]
        canvas = Image.fromarray(np.where(skin, overlay, dim).astype(np.uint8))

    draw = ImageDraw.Draw(canvas)
    for lesion in result.lesions:
        colour = COLOURS.get(lesion.lesion_class, (255, 255, 255))
        radius = max(4.0, lesion.radius * 1.6)
        draw.ellipse(
            [lesion.x - radius, lesion.y - radius, lesion.x + radius, lesion.y + radius],
            outline=colour,
            width=2,
        )
    counts = result.counts
    legend = "  ".join(f"{k}:{v}" for k, v in sorted(counts.items())) or "no lesions detected"
    draw.rectangle([0, 0, canvas.width, 22], fill=(0, 0, 0))
    draw.text((6, 5), f"{path.name}   {legend}", fill=(255, 255, 255))

    output_dir.mkdir(parents=True, exist_ok=True)
    # Include the parent directory: every case stores views as 1/2/3.jpg, so
    # stem alone collides and silently overwrites earlier overlays.
    destination = output_dir / f"{path.parent.name}_{path.stem}.overlay.jpg"
    canvas.save(destination, format="JPEG", quality=90)
    return {
        "image": path.name,
        "total": len(result.lesions),
        "counts": counts,
        "skin_fraction": round(float(result.skin_mask.mean()), 3),
        "output": str(destination),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images", type=Path, nargs="+", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--sensitivity", type=float, default=1.0)
    parser.add_argument("--show-mask", action="store_true")
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()

    paths: list[Path] = []
    for entry in args.images:
        if entry.is_dir():
            paths.extend(sorted(p for p in entry.rglob("*.jpg")))
            paths.extend(sorted(p for p in entry.rglob("*.jpeg")))
            paths.extend(sorted(p for p in entry.rglob("*.png")))
        elif entry.is_file():
            paths.append(entry)
    if args.limit:
        paths = paths[: args.limit]
    if not paths:
        print("no images found", file=sys.stderr)
        return 2

    print(f"{'image':<26} {'total':>6}  breakdown")
    totals = 0
    for path in paths:
        info = render(path, args.output_dir, sensitivity=args.sensitivity, show_mask=args.show_mask)
        totals += info["total"]
        breakdown = ", ".join(f"{k}={v}" for k, v in sorted(info["counts"].items()))
        print(f"{info['image']:<26} {info['total']:>6}  {breakdown}")
    print(f"\n{len(paths)} images, {totals} lesions, mean {totals / len(paths):.1f} per image")
    print(f"overlays written to {args.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
