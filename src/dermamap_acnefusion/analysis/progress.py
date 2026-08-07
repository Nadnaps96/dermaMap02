"""Visit-to-visit progress comparison with explicit comparability gating.

THE PROBLEM THIS SOLVES
-----------------------
Subtracting one visit's lesion count from another's is trivial arithmetic and
usually wrong. Measured on this cohort, the same patient photographed three
times in a single sitting produced a different skin-tone band in 38 of 50
cases: apparent colour is dominated by ambient light, not by skin. Capture
distance moves counts too, because a face filling more of the frame resolves
smaller lesions.

So between two visits, a change in the photograph competes with a change in
the patient, and the photograph usually wins. A "40% reduction" that is really
a brighter room is worse than no number at all, because it will be believed.

This module therefore refuses to report a change when the two captures are not
photometrically comparable, and states which condition broke.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Final, Literal

from dermamap_acnefusion.analysis.morphology import (
    COMEDONAL_CLASSES,
    DISPLAY_NAMES,
    INFLAMMATORY_CLASSES,
)

# Tolerances beyond which two captures are not treated as comparable. Derived
# from the cross-view variation measured within single sittings in this cohort,
# where nothing about the patient could have changed between frames.
MAX_LUMA_DIFFERENCE: Final = 45.0
MAX_ITA_DIFFERENCE_DEGREES: Final = 15.0
MAX_FACE_WIDTH_RATIO: Final = 1.5
# Laplacian variance over skin only. The absolute floor is deliberately very
# low, because this number does not measure focus alone.
#
# It was originally set at 3.0 against a handful of captures the cohort
# inventory had flagged as soft. That calibration no longer holds and was
# wrong to rely on: once segmentation began excluding brows, hair and lips,
# the statistic was computed over clean skin rather than over the
# high-frequency structures that had been inflating it, and the whole scale
# moved. Re-measured across the clinic batch the median is 3.3 and the
# quartile 1.7, so the old floor would have refused a numerical comparison on
# 41% of captures — including sharp photographs carrying forty and fifty
# visible lesions.
#
# The deeper problem is that smooth young skin and a heavily denoised phone
# JPEG both produce a low reading while being perfectly assessable, so no
# absolute threshold separates "soft" from "smooth". Only degenerate captures
# are rejected outright here; the comparison between two visits is guarded by
# the ratio below instead, which is the question actually being asked.
MIN_FOCUS_VARIANCE: Final = 0.35
# Two visits are compared with each other, not against an absolute standard,
# so what matters is whether one capture is markedly softer than the other.
# A lesion count falls when detail is lost, and that drop would otherwise be
# read as treatment response.
MAX_FOCUS_RATIO: Final = 4.0

ComparabilityVerdict = Literal["comparable", "marginal", "not_comparable"]


@dataclass(frozen=True, slots=True)
class Comparability:
    verdict: ComparabilityVerdict
    reasons: tuple[str, ...]

    @property
    def permits_quantitative_change(self) -> bool:
        return self.verdict == "comparable"


@dataclass(frozen=True, slots=True)
class ClassChange:
    lesion_class: str
    display_name: str
    baseline_count: int
    current_count: int

    @property
    def absolute_change(self) -> int:
        return self.current_count - self.baseline_count

    @property
    def percent_change(self) -> float | None:
        if self.baseline_count == 0:
            return None
        return 100.0 * (self.current_count - self.baseline_count) / self.baseline_count


@dataclass(frozen=True, slots=True)
class ProgressReport:
    baseline_visit_id: str
    current_visit_id: str
    days_between: int
    comparability: Comparability
    class_changes: tuple[ClassChange, ...]
    inflammatory_change: int
    comedonal_change: int
    iga_change: int | None
    cadi_change: int | None
    summary: str


def assess_comparability(
    baseline_capture: object | None,
    current_capture: object | None,
) -> Comparability:
    """Decide whether two captures can support a quantitative comparison."""

    if baseline_capture is None or current_capture is None:
        return Comparability(
            "not_comparable",
            ("capture conditions were not recorded for one or both visits",),
        )

    reasons: list[str] = []
    hard_fail = False

    luma_delta = abs(float(current_capture.mean_luma) - float(baseline_capture.mean_luma))
    if luma_delta > MAX_LUMA_DIFFERENCE:
        hard_fail = True
        reasons.append(f"exposure differs by {luma_delta:.0f} luma levels")
    elif luma_delta > MAX_LUMA_DIFFERENCE * 0.6:
        reasons.append(f"exposure differs by {luma_delta:.0f} luma levels")

    ita_delta = abs(
        float(current_capture.estimated_ita_degrees) - float(baseline_capture.estimated_ita_degrees)
    )
    if ita_delta > MAX_ITA_DIFFERENCE_DEGREES:
        hard_fail = True
        reasons.append(
            f"apparent skin tone differs by {ita_delta:.0f}°, indicating a lighting change"
        )

    baseline_width = float(baseline_capture.face_width_px)
    current_width = float(current_capture.face_width_px)
    ratio = max(baseline_width, current_width) / max(1.0, min(baseline_width, current_width))
    if ratio > MAX_FACE_WIDTH_RATIO:
        hard_fail = True
        reasons.append(
            f"capture distance differs by {ratio:.1f}x, "
            "which changes the smallest resolvable lesion"
        )

    for label, capture in (("baseline", baseline_capture), ("current", current_capture)):
        focus = float(capture.focus_laplacian_variance)
        if focus < MIN_FOCUS_VARIANCE:
            hard_fail = True
            reasons.append(f"the {label} photograph is too soft to resolve small lesions")

    baseline_focus = float(baseline_capture.focus_laplacian_variance)
    current_focus = float(current_capture.focus_laplacian_variance)
    focus_ratio = max(baseline_focus, current_focus) / max(1e-3, min(baseline_focus, current_focus))
    if focus_ratio > MAX_FOCUS_RATIO:
        hard_fail = True
        softer = "current" if current_focus < baseline_focus else "baseline"
        reasons.append(
            f"the {softer} photograph resolves {focus_ratio:.1f}x less fine detail, "
            "so a lower count may be lost detail rather than improvement"
        )

    if hard_fail:
        return Comparability("not_comparable", tuple(reasons))
    if reasons:
        return Comparability("marginal", tuple(reasons))
    return Comparability("comparable", ())


def compare_visits(baseline, current) -> ProgressReport:
    """Compare two :class:`ClinicalVisit` records.

    Counts are always reported side by side, because a clinician can read two
    numbers and judge for themselves. Derived *change* figures are only framed
    as change when the captures support it.
    """

    comparability = assess_comparability(
        getattr(baseline, "capture", None),
        getattr(current, "capture", None),
    )
    baseline_counts: dict[str, int] = dict(getattr(baseline, "lesion_counts", {}) or {})
    current_counts: dict[str, int] = dict(getattr(current, "lesion_counts", {}) or {})

    changes = tuple(
        ClassChange(
            lesion_class=name,
            display_name=DISPLAY_NAMES.get(name, name.replace("_", " ")),
            baseline_count=baseline_counts.get(name, 0),
            current_count=current_counts.get(name, 0),
        )
        for name in sorted(set(baseline_counts) | set(current_counts))
    )

    def total(counts: dict[str, int], classes: frozenset[str]) -> int:
        return sum(counts.get(name, 0) for name in classes)

    inflammatory_change = total(current_counts, INFLAMMATORY_CLASSES) - total(
        baseline_counts, INFLAMMATORY_CLASSES
    )
    comedonal_change = total(current_counts, COMEDONAL_CLASSES) - total(
        baseline_counts, COMEDONAL_CLASSES
    )

    baseline_iga = getattr(baseline, "iga_grade", None)
    current_iga = getattr(current, "iga_grade", None)
    iga_change = None if baseline_iga is None or current_iga is None else current_iga - baseline_iga

    baseline_cadi = getattr(baseline, "cadi", None)
    current_cadi = getattr(current, "cadi", None)
    cadi_change = (
        None
        if baseline_cadi is None or current_cadi is None
        else current_cadi.total - baseline_cadi.total
    )

    days = (current.visit_date - baseline.visit_date).days

    return ProgressReport(
        baseline_visit_id=str(baseline.visit_id),
        current_visit_id=str(current.visit_id),
        days_between=days,
        comparability=comparability,
        class_changes=changes,
        inflammatory_change=inflammatory_change,
        comedonal_change=comedonal_change,
        iga_change=iga_change,
        cadi_change=cadi_change,
        summary=_summarise(
            comparability=comparability,
            days=days,
            inflammatory_change=inflammatory_change,
            comedonal_change=comedonal_change,
            iga_change=iga_change,
        ),
    )


def _summarise(
    *,
    comparability: Comparability,
    days: int,
    inflammatory_change: int,
    comedonal_change: int,
    iga_change: int | None,
) -> str:
    if not comparability.permits_quantitative_change:
        detail = "; ".join(comparability.reasons)
        return (
            f"Counts from both visits are shown, but change over {days} days cannot be "
            f"quantified: {detail}. Re-photograph under matched conditions to compare."
        )

    parts: list[str] = []
    if iga_change is not None and iga_change != 0:
        direction = "improved" if iga_change < 0 else "worsened"
        parts.append(f"IGA {direction} by {abs(iga_change)} grade")
    if inflammatory_change:
        direction = "fewer" if inflammatory_change < 0 else "more"
        parts.append(f"{abs(inflammatory_change)} {direction} inflammatory lesions")
    if comedonal_change:
        direction = "fewer" if comedonal_change < 0 else "more"
        parts.append(f"{abs(comedonal_change)} {direction} comedones")
    if not parts:
        return f"No material change in lesion counts over {days} days."
    return f"Over {days} days: " + ", ".join(parts) + "."
