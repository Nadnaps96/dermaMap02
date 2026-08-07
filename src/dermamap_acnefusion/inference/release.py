"""Fail-closed release state for the clean runtime."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Final, Literal


@dataclass(frozen=True, slots=True)
class ReleaseState:
    """Runtime release state.

    Loading and verification will be implemented only with a checksum-bound
    package, calibrator, evaluation receipt, and explicit approval receipt.
    Environment flags alone cannot construct a loaded state.
    """

    status: Literal["release_not_loaded"] = "release_not_loaded"
    release_loaded: Literal[False] = False
    analysis_enabled: Literal[False] = False
    clinical_accuracy_established: Literal[False] = False
    physical_depth_supported: Literal[False] = False


NULL_RELEASE_STATE: Final = ReleaseState()
