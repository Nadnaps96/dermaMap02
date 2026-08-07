from __future__ import annotations

import hashlib

from dermamap_acnefusion.contracts.ontology import (
    ONTOLOGY_FINGERPRINT,
    ONTOLOGY_VERSION,
    STATE_SUBTYPE_FIELD,
    FindingState,
    canonical_ontology_json,
    canonical_ontology_payload,
)


def test_six_finding_states_are_explicit_and_nonoverlapping() -> None:
    assert tuple(item.value for item in FindingState) == (
        "active_acne",
        "resolving_lesion",
        "post_inflammatory_change",
        "scar",
        "mimic_or_nonacne",
        "uncertain",
    )


def test_state_before_subtype_mapping_is_complete() -> None:
    assert set(STATE_SUBTYPE_FIELD) == set(FindingState)
    assert STATE_SUBTYPE_FIELD[FindingState.ACTIVE_ACNE] == "active_type"
    assert STATE_SUBTYPE_FIELD[FindingState.POST_INFLAMMATORY_CHANGE] == ("post_inflammatory_type")
    assert STATE_SUBTYPE_FIELD[FindingState.SCAR] == "scar_type"
    assert STATE_SUBTYPE_FIELD[FindingState.MIMIC_OR_NONACNE] == "hard_negative_type"
    assert STATE_SUBTYPE_FIELD[FindingState.RESOLVING_LESION] is None
    assert STATE_SUBTYPE_FIELD[FindingState.UNCERTAIN] is None


def test_ontology_fingerprint_binds_canonical_payload() -> None:
    payload = canonical_ontology_payload()
    assert payload["version"] == ONTOLOGY_VERSION
    assert (
        hashlib.sha256(canonical_ontology_json().encode("utf-8")).hexdigest()
        == ONTOLOGY_FINGERPRINT
    )
    assert len(ONTOLOGY_FINGERPRINT) == 64
