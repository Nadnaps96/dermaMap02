"""Patient-level bootstrap confidence intervals."""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Callable, Hashable, Sequence

import numpy as np

from .contracts import BootstrapInterval, EvaluationContractError


def patient_bootstrap[RecordT](
    records: Sequence[RecordT],
    *,
    patient_id: Callable[[RecordT], Hashable],
    statistic: Callable[[Sequence[RecordT]], float],
    resamples: int,
    confidence_level: float,
    seed: int,
) -> BootstrapInterval:
    """Bootstrap complete patient groups with replacement.

    All records for a sampled patient are retained together. Sampling one
    patient more than once duplicates the full group, as required by a cluster
    bootstrap. The random generator is local and seeded, so this function has
    no global RNG side effects.
    """

    if not records:
        raise EvaluationContractError("patient bootstrap requires at least one record")
    if not isinstance(resamples, int) or isinstance(resamples, bool) or resamples < 1:
        raise EvaluationContractError("resamples must be a positive integer")
    if not math.isfinite(confidence_level) or not 0.0 < confidence_level < 1.0:
        raise EvaluationContractError("confidence_level must be finite and in (0, 1)")
    if not isinstance(seed, int) or isinstance(seed, bool) or seed < 0:
        raise EvaluationContractError("seed must be a nonnegative integer")

    grouped: dict[Hashable, list[RecordT]] = defaultdict(list)
    for record in records:
        identifier = patient_id(record)
        if identifier is None:
            raise EvaluationContractError("every bootstrap record requires a patient identifier")
        grouped[identifier].append(record)
    patient_ids = tuple(sorted(grouped, key=lambda value: (type(value).__name__, repr(value))))
    patient_count = len(patient_ids)

    point_estimate = float(statistic(records))
    if not math.isfinite(point_estimate):
        raise EvaluationContractError("bootstrap statistic must return a finite scalar")

    generator = np.random.default_rng(seed)
    estimates = np.empty(resamples, dtype=np.float64)
    for resample_index in range(resamples):
        selected_indices = generator.integers(0, patient_count, size=patient_count)
        sample: list[RecordT] = []
        for selected_index in selected_indices:
            sample.extend(grouped[patient_ids[int(selected_index)]])
        estimate = float(statistic(sample))
        if not math.isfinite(estimate):
            raise EvaluationContractError("bootstrap statistic returned a non-finite scalar")
        estimates[resample_index] = estimate

    tail = (1.0 - confidence_level) / 2.0
    lower, upper = np.quantile(estimates, (tail, 1.0 - tail), method="linear")
    return BootstrapInterval(
        point_estimate=point_estimate,
        lower=float(lower),
        upper=float(upper),
        confidence_level=confidence_level,
        resamples=resamples,
        patient_count=patient_count,
    )
