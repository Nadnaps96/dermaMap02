from __future__ import annotations

import torch

from dermamap_acnefusion.models import STATE_ORDER, gate_subtype_logits
from dermamap_acnefusion.models.contracts import (
    ACTIVE_TYPE_ORDER,
    HARD_NEGATIVE_TYPE_ORDER,
    POST_INFLAMMATORY_TYPE_ORDER,
    SCAR_TYPE_ORDER,
    SubtypeLogits,
)


def test_gate_returns_only_ontology_compatible_subtypes() -> None:
    count = len(STATE_ORDER)
    subtypes = SubtypeLogits(
        active=torch.randn(count, len(ACTIVE_TYPE_ORDER)),
        post_inflammatory=torch.randn(count, len(POST_INFLAMMATORY_TYPE_ORDER)),
        scar=torch.randn(count, len(SCAR_TYPE_ORDER)),
        hard_negative=torch.randn(count, len(HARD_NEGATIVE_TYPE_ORDER)),
    )
    state_index = torch.arange(count, dtype=torch.int64)

    gated = gate_subtype_logits(subtypes, state_index)

    assert gated.active_candidate_index.tolist() == [STATE_ORDER.index("active_acne")]
    assert gated.post_inflammatory_candidate_index.tolist() == [
        STATE_ORDER.index("post_inflammatory_change")
    ]
    assert gated.scar_candidate_index.tolist() == [STATE_ORDER.index("scar")]
    assert gated.hard_negative_candidate_index.tolist() == [STATE_ORDER.index("mimic_or_nonacne")]
    resolving = STATE_ORDER.index("resolving_lesion")
    uncertain = STATE_ORDER.index("uncertain")
    emitted = torch.cat(
        (
            gated.active_candidate_index,
            gated.post_inflammatory_candidate_index,
            gated.scar_candidate_index,
            gated.hard_negative_candidate_index,
        )
    ).tolist()
    assert resolving not in emitted
    assert uncertain not in emitted


def test_gate_supports_no_candidates_for_a_subtype() -> None:
    count = 3
    subtypes = SubtypeLogits(
        active=torch.randn(count, len(ACTIVE_TYPE_ORDER)),
        post_inflammatory=torch.randn(count, len(POST_INFLAMMATORY_TYPE_ORDER)),
        scar=torch.randn(count, len(SCAR_TYPE_ORDER)),
        hard_negative=torch.randn(count, len(HARD_NEGATIVE_TYPE_ORDER)),
    )
    state_index = torch.full(
        (count,),
        STATE_ORDER.index("uncertain"),
        dtype=torch.int64,
    )

    gated = gate_subtype_logits(subtypes, state_index)

    assert gated.active.shape == (0, len(ACTIVE_TYPE_ORDER))
    assert gated.post_inflammatory.shape == (
        0,
        len(POST_INFLAMMATORY_TYPE_ORDER),
    )
    assert gated.scar.shape == (0, len(SCAR_TYPE_ORDER))
    assert gated.hard_negative.shape == (0, len(HARD_NEGATIVE_TYPE_ORDER))
