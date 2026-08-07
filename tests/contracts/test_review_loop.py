from __future__ import annotations

from datetime import UTC, datetime

import pytest
from pydantic import ValidationError

from dermamap_acnefusion.contracts.review import (
    ClinicianReview,
    FindingReview,
    FindingVerdict,
    MissedLesion,
    ReviewLabelPool,
)


def _review(
    review_id: str,
    reviewer: str = "derm_a",
    *,
    findings: tuple[FindingReview, ...] = (),
    missed: tuple[MissedLesion, ...] = (),
    complete: bool = True,
) -> ClinicianReview:
    return ClinicianReview(
        review_id=review_id,
        analysis_id=f"analysis-{review_id}",
        reviewer_id=reviewer,
        reviewed_at=datetime(2026, 7, 28, 10, 0, tzinfo=UTC),
        image_sha256="a" * 64,
        model_release_id="deterministic-image-analysis-v1",
        finding_reviews=findings,
        missed_lesions=missed,
        review_complete=complete,
    )


class TestFindingReview:
    def test_wrong_class_must_name_the_correct_class(self) -> None:
        with pytest.raises(ValidationError):
            FindingReview(finding_id="ia-0001", verdict=FindingVerdict.WRONG_CLASS)

    def test_corrected_class_is_rejected_for_a_confirmation(self) -> None:
        with pytest.raises(ValidationError):
            FindingReview(
                finding_id="ia-0001",
                verdict=FindingVerdict.CONFIRMED,
                corrected_class="papule",
            )

    def test_reclassified_findings_remain_usable_positives(self) -> None:
        # A misclassified lesion is still a lesion: it teaches the detector
        # where to look even though the class was wrong.
        item = FindingReview(
            finding_id="ia-0001",
            verdict=FindingVerdict.WRONG_CLASS,
            corrected_class="pustule",
        )
        assert item.is_usable_positive
        assert item.resolved_class == "pustule"


class TestReviewMetrics:
    def test_precision_and_recall_from_a_complete_review(self) -> None:
        review = _review(
            "r1",
            findings=(
                FindingReview(finding_id="ia-0001", verdict=FindingVerdict.CONFIRMED),
                FindingReview(finding_id="ia-0002", verdict=FindingVerdict.CONFIRMED),
                FindingReview(finding_id="ia-0003", verdict=FindingVerdict.NOT_A_LESION),
            ),
            missed=(MissedLesion(x_normalised=0.4, y_normalised=0.5, lesion_class="papule"),),
        )
        assert review.precision_estimate == pytest.approx(2 / 3)
        # 2 confirmed of 3 real lesions (2 found + 1 missed).
        assert review.recall_estimate == pytest.approx(2 / 3)

    def test_a_partial_review_cannot_estimate_precision(self) -> None:
        # Correcting the obvious errors and stopping says nothing about the
        # findings that were never looked at.
        review = _review(
            "r2",
            findings=(FindingReview(finding_id="ia-0001", verdict=FindingVerdict.NOT_A_LESION),),
            complete=False,
        )
        assert review.precision_estimate is None
        assert review.recall_estimate is None


class TestPoolReadiness:
    def test_a_single_reviewer_blocks_training(self) -> None:
        pool = ReviewLabelPool(
            pool_id="pool-1",
            reviews=tuple(
                _review(
                    f"r{index}",
                    findings=(
                        FindingReview(finding_id="ia-0001", verdict=FindingVerdict.CONFIRMED),
                    ),
                    missed=(
                        MissedLesion(x_normalised=0.4, y_normalised=0.5, lesion_class="papule"),
                    ),
                )
                for index in range(30)
            ),
        )
        readiness = pool.readiness()
        assert not readiness.ready
        assert any("one reviewer" in blocker for blocker in readiness.blockers)

    def test_absent_missed_lesions_block_training(self) -> None:
        # Training only on corrected proposals teaches the detector to refine
        # what it already finds and never to find what it misses.
        reviews = tuple(
            _review(
                f"r{index}",
                reviewer="derm_a" if index % 2 else "derm_b",
                findings=(FindingReview(finding_id="ia-0001", verdict=FindingVerdict.CONFIRMED),),
            )
            for index in range(30)
        )
        readiness = ReviewLabelPool(pool_id="pool-2", reviews=reviews).readiness()
        assert not readiness.ready
        assert any("missed lesions" in blocker for blocker in readiness.blockers)

    def test_a_complete_two_reviewer_pool_is_ready(self) -> None:
        reviews = tuple(
            _review(
                f"r{index}",
                reviewer="derm_a" if index % 2 else "derm_b",
                findings=(FindingReview(finding_id="ia-0001", verdict=FindingVerdict.CONFIRMED),),
                missed=(MissedLesion(x_normalised=0.4, y_normalised=0.5, lesion_class="papule"),),
            )
            for index in range(30)
        )
        assert ReviewLabelPool(pool_id="pool-3", reviews=reviews).readiness().ready

    def test_reviews_must_be_unique_within_a_pool(self) -> None:
        with pytest.raises(ValidationError):
            ReviewLabelPool(pool_id="pool-4", reviews=(_review("r1"), _review("r1")))
