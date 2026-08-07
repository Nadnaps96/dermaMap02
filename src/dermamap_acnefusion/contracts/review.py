"""Clinician review of machine detections, and its conversion into labels.

THE LOOP
--------
The detector proposes, a clinician corrects, the corrections become labels, and
a later training run consumes them. This is how a system with no ground truth
acquires some: every review is a small annotation session that costs the
clinician seconds rather than the minutes a blank-page annotation task would.

WHY RETRAINING IS NOT AUTOMATIC
-------------------------------
It is tempting to retrain the moment corrections arrive. That produces a model
nobody can characterise:

  - A single mistaken correction propagates into the weights with no way to
    find it again.
  - Accuracy becomes a moving target, so "the model is 85% accurate" refers to
    a model that no longer exists.
  - Corrections come from whichever patients happened to attend, so the label
    distribution drifts toward whoever is in the clinic this month.
  - Reviewing the model's own output and training on the result is a feedback
    loop that reinforces the model's existing bias: lesions it already misses
    are never shown to the reviewer, so they are never corrected.

So reviews accumulate into an immutable, provenance-bound pool. Promoting a new
model is a deliberate, versioned act that must beat the incumbent on a held-out
set before it can serve. The clinician's effort is captured continuously; the
model changes on evidence.

THE LAST POINT DESERVES EMPHASIS
--------------------------------
Correcting only what the detector proposed teaches it to refine what it already
finds and never to find what it misses. A review session must therefore also
capture lesions the detector did not propose at all - see
:class:`MissedLesion`. Without those, recall can only fall.
"""

from __future__ import annotations

import re
from datetime import datetime
from enum import StrEnum
from typing import Annotated, Final, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

REVIEW_SCHEMA_VERSION: Final = "dermamap-clinician-review.1"
LABEL_POOL_SCHEMA_VERSION: Final = "dermamap-review-label-pool.1"

_IDENTIFIER = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:-]{0,63}$")


class FindingVerdict(StrEnum):
    """A clinician's judgement on one machine-proposed finding."""

    CONFIRMED = "confirmed"
    WRONG_CLASS = "wrong_class"
    NOT_A_LESION = "not_a_lesion"
    UNCERTAIN = "uncertain"


class ReviewModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)


class FindingReview(ReviewModel):
    """One verdict on one proposed finding."""

    finding_id: str
    verdict: FindingVerdict
    corrected_class: str | None = Field(default=None, max_length=64)
    note: str | None = Field(default=None, max_length=500)

    @field_validator("finding_id")
    @classmethod
    def _identifier(cls, value: str) -> str:
        if _IDENTIFIER.fullmatch(value) is None:
            raise ValueError("finding_id must be a canonical identifier")
        return value

    @model_validator(mode="after")
    def _verdict_consistency(self) -> FindingReview:
        if self.verdict is FindingVerdict.WRONG_CLASS and not self.corrected_class:
            raise ValueError("a wrong_class verdict must name the correct class")
        if self.verdict is not FindingVerdict.WRONG_CLASS and self.corrected_class:
            raise ValueError("corrected_class is only meaningful for a wrong_class verdict")
        return self

    @property
    def is_usable_positive(self) -> bool:
        return self.verdict in {FindingVerdict.CONFIRMED, FindingVerdict.WRONG_CLASS}

    @property
    def resolved_class(self) -> str | None:
        if self.verdict is FindingVerdict.WRONG_CLASS:
            return self.corrected_class
        return None


class MissedLesion(ReviewModel):
    """A lesion the detector failed to propose.

    These are the most valuable records in the whole loop and the easiest to
    skip. Without them the training signal contains only lesions the model can
    already see, so recall cannot improve.
    """

    x_normalised: Annotated[float, Field(ge=0.0, le=1.0)]
    y_normalised: Annotated[float, Field(ge=0.0, le=1.0)]
    lesion_class: str = Field(min_length=1, max_length=64)
    note: str | None = Field(default=None, max_length=500)


class ClinicianReview(ReviewModel):
    """A complete review of one analysis by one clinician."""

    schema_version: Literal["dermamap-clinician-review.1"] = REVIEW_SCHEMA_VERSION
    review_id: str
    analysis_id: str
    reviewer_id: str
    reviewed_at: datetime
    image_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    model_release_id: str = Field(min_length=1, max_length=128)
    finding_reviews: tuple[FindingReview, ...] = ()
    missed_lesions: tuple[MissedLesion, ...] = ()
    review_complete: bool = False

    @field_validator("review_id", "analysis_id", "reviewer_id")
    @classmethod
    def _identifier(cls, value: str) -> str:
        if _IDENTIFIER.fullmatch(value) is None:
            raise ValueError("review identifiers must be canonical")
        return value

    @field_validator("finding_reviews")
    @classmethod
    def _unique_findings(cls, value: tuple[FindingReview, ...]) -> tuple[FindingReview, ...]:
        ids = [item.finding_id for item in value]
        if len(ids) != len(set(ids)):
            raise ValueError("each finding may be reviewed once per review record")
        return value

    @property
    def confirmed_count(self) -> int:
        return sum(item.verdict is FindingVerdict.CONFIRMED for item in self.finding_reviews)

    @property
    def rejected_count(self) -> int:
        return sum(item.verdict is FindingVerdict.NOT_A_LESION for item in self.finding_reviews)

    @property
    def reclassified_count(self) -> int:
        return sum(item.verdict is FindingVerdict.WRONG_CLASS for item in self.finding_reviews)

    @property
    def precision_estimate(self) -> float | None:
        """Observed precision on this image, if the review covered everything.

        A partial review cannot estimate precision: a clinician who corrected
        the three obvious errors and stopped has not told us the rest were
        right. Only a review marked complete is counted.
        """

        if not self.review_complete:
            return None
        judged = [
            item for item in self.finding_reviews if item.verdict is not FindingVerdict.UNCERTAIN
        ]
        if not judged:
            return None
        correct = sum(item.verdict is FindingVerdict.CONFIRMED for item in judged)
        return correct / len(judged)

    @property
    def recall_estimate(self) -> float | None:
        """Observed recall on this image, if the review covered everything."""

        if not self.review_complete:
            return None
        true_positives = sum(item.is_usable_positive for item in self.finding_reviews)
        total_real = true_positives + len(self.missed_lesions)
        if total_real == 0:
            return None
        return true_positives / total_real


class ReviewLabelPool(ReviewModel):
    """An accumulated, provenance-bound set of reviews ready for training.

    The pool is append-only. A training run binds the pool's fingerprint, so a
    checkpoint can always be traced back to exactly which reviews produced it.
    """

    schema_version: Literal["dermamap-review-label-pool.1"] = LABEL_POOL_SCHEMA_VERSION
    pool_id: str
    reviews: tuple[ClinicianReview, ...]

    @field_validator("pool_id")
    @classmethod
    def _identifier(cls, value: str) -> str:
        if _IDENTIFIER.fullmatch(value) is None:
            raise ValueError("pool_id must be a canonical identifier")
        return value

    @field_validator("reviews")
    @classmethod
    def _unique_reviews(cls, value: tuple[ClinicianReview, ...]) -> tuple[ClinicianReview, ...]:
        ids = [item.review_id for item in value]
        if len(ids) != len(set(ids)):
            raise ValueError("review identifiers must be unique within a pool")
        return value

    @property
    def reviewer_ids(self) -> tuple[str, ...]:
        return tuple(sorted({review.reviewer_id for review in self.reviews}))

    @property
    def complete_review_count(self) -> int:
        return sum(review.review_complete for review in self.reviews)

    def readiness(self, *, minimum_complete_reviews: int = 30) -> PoolReadiness:
        """Whether the pool can support a training run yet.

        The thresholds are deliberately conservative. Training on a handful of
        reviews from a single clinician produces a model that has learned one
        person's habits on one month's patients, and no way to tell that apart
        from having learned acne.
        """

        blockers: list[str] = []
        complete = self.complete_review_count
        if complete < minimum_complete_reviews:
            blockers.append(f"{complete} complete reviews; {minimum_complete_reviews} needed")
        if len(self.reviewer_ids) < 2:
            blockers.append(
                "only one reviewer; a second is needed to measure inter-rater agreement"
            )
        missed_total = sum(len(review.missed_lesions) for review in self.reviews)
        if complete and missed_total == 0:
            blockers.append("no missed lesions recorded; without them recall cannot improve")
        return PoolReadiness(ready=not blockers, blockers=tuple(blockers))


class PoolReadiness(ReviewModel):
    ready: bool
    blockers: tuple[str, ...]


def aggregate_class_corrections(pool: ReviewLabelPool) -> dict[str, dict[str, int]]:
    """Return a confusion table of proposed class against clinician verdict.

    This is the most directly actionable output of the whole loop: it shows
    exactly which morphology classes the detector confuses, so a rule can be
    fixed rather than a model blindly retrained. If every "open comedone" is
    being corrected to "not a lesion", the problem is brow hair, and no amount
    of retraining is as effective as excluding brows properly.
    """

    table: dict[str, dict[str, int]] = {}
    for review in pool.reviews:
        for item in review.finding_reviews:
            proposed = item.finding_id.rsplit("-", 1)[0] if "-" in item.finding_id else "unknown"
            outcome = item.resolved_class or item.verdict.value
            table.setdefault(proposed, {})
            table[proposed][outcome] = table[proposed].get(outcome, 0) + 1
    return table
