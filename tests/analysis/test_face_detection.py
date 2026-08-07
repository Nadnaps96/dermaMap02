"""Face detection must degrade to a fallback, never to a crash.

The detector weights live outside the repository by design, so absence is the
normal case in CI and in any deployment that has not fetched them. Every path
here therefore asserts the same thing from a different angle: a missing,
unreadable or tampered model disables face detection and leaves analysis
working.
"""

from __future__ import annotations

import numpy as np
import pytest

from dermamap_acnefusion.analysis import face_detection
from dermamap_acnefusion.analysis.face_detection import (
    FACE_DETECTOR_PATH_ENV,
    FACE_DETECTOR_SHA256,
    FaceBox,
    detect_face,
    face_detection_available,
)


@pytest.fixture(autouse=True)
def _clear_detector_cache():
    face_detection._load_detector.cache_clear()
    yield
    face_detection._load_detector.cache_clear()


def test_absent_environment_variable_disables_detection(monkeypatch) -> None:
    monkeypatch.delenv(FACE_DETECTOR_PATH_ENV, raising=False)
    assert face_detection_available() is False
    assert detect_face(np.zeros((64, 64, 3), dtype=np.uint8)) is None


def test_missing_file_disables_detection(monkeypatch, tmp_path) -> None:
    monkeypatch.setenv(FACE_DETECTOR_PATH_ENV, str(tmp_path / "absent.onnx"))
    assert face_detection_available() is False
    assert detect_face(np.zeros((64, 64, 3), dtype=np.uint8)) is None


def test_hash_mismatch_disables_detection(monkeypatch, tmp_path) -> None:
    """A model that is not the pinned one must not be used silently."""

    impostor = tmp_path / "face.onnx"
    impostor.write_bytes(b"not the pinned detector")
    monkeypatch.setenv(FACE_DETECTOR_PATH_ENV, str(impostor))
    assert face_detection_available() is False
    assert detect_face(np.zeros((64, 64, 3), dtype=np.uint8)) is None


def test_blank_environment_variable_is_treated_as_unset(monkeypatch) -> None:
    monkeypatch.setenv(FACE_DETECTOR_PATH_ENV, "   ")
    assert face_detection_available() is False


def test_pinned_hash_is_a_sha256_digest() -> None:
    assert len(FACE_DETECTOR_SHA256) == 64
    assert set(FACE_DETECTOR_SHA256) <= set("0123456789abcdef")


def test_face_box_centre() -> None:
    box = FaceBox(x=10.0, y=20.0, width=100.0, height=200.0, score=0.9)
    assert box.centre == (60.0, 120.0)


def test_analysis_runs_without_a_detector(monkeypatch) -> None:
    """The whole point of the fallback: analysis still works."""

    from dermamap_acnefusion.analysis.lesion_detector import detect_lesions

    from .test_lesion_detector import synthetic_face

    monkeypatch.delenv(FACE_DETECTOR_PATH_ENV, raising=False)
    rgb, _ = synthetic_face()
    result = detect_lesions(rgb)
    assert result.skin_mask.any()
