"""Face localisation, used to anchor skin segmentation.

WHY THIS EXISTS
---------------
Chrominance skin segmentation cannot tell a face from a skin-coloured object,
and in this cohort that was the dominant source of wrong answers. A pink
painted wall, a stack of cardboard cartons, a wooden door, pink clothing and
auburn hair all satisfy every Cr/Cb skin test. Worse, they touch the face at
the hairline or jaw, so no connected-component or erosion step separates them:
measured on the clinic archive, one brick wall inside the mask contributed
roughly eighty false "comedones" along its mortar lines, and a wall of cartons
contributed about sixty along the packing tape — in both cases swamping the
genuine findings from the face entirely.

Four model-free localisation strategies were tried against this cohort and
each fixed some captures while breaking others: largest connected component,
a centred elliptical prior, the centroid of enclosed dark features ("a face
has eyes"), and picking the hue cluster with the most face-like geometry. The
best of them located the face in three of eight problem captures. A detector
locates it in all of them, so the heuristics are kept only as the fallback
path.

MEASURED ON THE 85 NON-LOCKED IMAGES OF THE CLINIC BATCH
    Haar cascade (frontal + profile)   66/85 = 78%, failing mostly on the
                                       oblique views, which are two of every
                                       three photographs in the capture
                                       protocol
    YuNet                              85/85 = 100%, 0.094 s per image

WHY THE WEIGHTS ARE NOT IN THIS REPOSITORY
------------------------------------------
The clean-room policy forbids weight files in the tree, and that rule is not
worth weakening for convenience: it is what keeps unadmitted models from
arriving by being copied in. The detector is therefore referenced by path,
pinned by hash, and admitted through the source registry like any other
model. If it is absent or fails its hash check the detector is simply not
used and segmentation falls back to the geometric prior, so a deployment
without the file is degraded rather than broken.
"""

from __future__ import annotations

import hashlib
import math
import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Final

import numpy as np
from numpy.typing import NDArray

# face_detection_yunet_2023mar.onnx from the OpenCV Zoo (Apache-2.0).
# Registered as ``opencv_zoo_yunet_2023mar`` in governance/source_registry.v1.json.
FACE_DETECTOR_SHA256: Final = "8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4"
FACE_DETECTOR_PATH_ENV: Final = "DERMAMAP_FACE_DETECTOR_PATH"
_DETECTION_SIDE_PX: Final = 640
_SCORE_THRESHOLD: Final = 0.6


@dataclass(frozen=True, slots=True)
class FaceBox:
    """Face bounding box and landmarks, in pixels of the image detected on.

    The five landmarks are what let eyes, brows and lips be excluded by
    position instead of by colour. Guessing those regions from the box alone
    put false comedones along every eyebrow and lip border, because a dark brow
    hair and the oxidised plug of an open comedone are the same object at this
    resolution and no colour rule separates them.

    They are optional: a detector that supplies only a box still works, and
    exclusion falls back to the colour and geometry heuristics.
    """

    x: float
    y: float
    width: float
    height: float
    score: float
    right_eye: tuple[float, float] | None = None
    left_eye: tuple[float, float] | None = None
    nose_tip: tuple[float, float] | None = None
    right_mouth: tuple[float, float] | None = None
    left_mouth: tuple[float, float] | None = None

    @property
    def centre(self) -> tuple[float, float]:
        return self.x + self.width / 2.0, self.y + self.height / 2.0

    @property
    def has_landmarks(self) -> bool:
        return None not in (
            self.right_eye,
            self.left_eye,
            self.right_mouth,
            self.left_mouth,
        )

    @property
    def interocular_distance(self) -> float:
        """Distance between the eyes: the natural scale for facial features.

        Preferred over box width because it is unaffected by how much hair or
        jaw the detector chose to include, and it shrinks correctly on an
        oblique view where the face is foreshortened.
        """

        if self.right_eye is None or self.left_eye is None:
            return 0.35 * self.width
        return max(
            1.0,
            math.hypot(self.left_eye[0] - self.right_eye[0], self.left_eye[1] - self.right_eye[1]),
        )


def _model_path() -> Path | None:
    raw = os.environ.get(FACE_DETECTOR_PATH_ENV, "").strip()
    if not raw:
        return None
    path = Path(raw)
    return path if path.is_file() else None


@lru_cache(maxsize=1)
def _load_detector(path: str, size: int) -> object | None:
    """Load and hash-verify the detector once per process.

    A hash mismatch disables detection rather than raising. Refusing to
    analyse at all because an auxiliary localiser changed would be a worse
    outcome than falling back to the geometric prior, and the fallback is
    already the behaviour everywhere the file is absent.
    """

    try:
        import cv2
    except ImportError:
        return None

    digest = hashlib.sha256(Path(path).read_bytes()).hexdigest()
    if digest != FACE_DETECTOR_SHA256:
        return None
    try:
        return cv2.FaceDetectorYN.create(path, "", (size, size), score_threshold=_SCORE_THRESHOLD)
    except Exception:  # a broken model must not break analysis
        return None


def face_detection_available() -> bool:
    """Whether a hash-verified detector is loadable in this process."""

    path = _model_path()
    return path is not None and _load_detector(str(path), _DETECTION_SIDE_PX) is not None


def detect_face(rgb: NDArray[np.uint8]) -> FaceBox | None:
    """Locate the largest face, or return None if it cannot be located.

    Returning None is a supported outcome, not an error: callers fall back to
    the geometric prior.
    """

    path = _model_path()
    if path is None:
        return None
    detector = _load_detector(str(path), _DETECTION_SIDE_PX)
    if detector is None:
        return None

    try:
        import cv2

        height, width = rgb.shape[:2]
        bgr = cv2.cvtColor(np.ascontiguousarray(rgb), cv2.COLOR_RGB2BGR)
        detector.setInputSize((width, height))
        _, faces = detector.detect(bgr)
    except Exception:  # see _load_detector: never fail the analysis
        return None

    if faces is None or len(faces) == 0:
        return None
    best = max(faces, key=lambda row: float(row[2]) * float(row[3]))

    def point(index: int) -> tuple[float, float] | None:
        offset = 4 + 2 * index
        if len(best) <= offset + 1:
            return None
        return float(best[offset]), float(best[offset + 1])

    return FaceBox(
        x=float(best[0]),
        y=float(best[1]),
        width=float(best[2]),
        height=float(best[3]),
        score=float(best[-1]),
        right_eye=point(0),
        left_eye=point(1),
        nose_tip=point(2),
        right_mouth=point(3),
        left_mouth=point(4),
    )
