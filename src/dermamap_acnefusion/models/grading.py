"""Case-level ordinal severity grading model (Model A).

Encodes up to three views of one case with a shared image encoder, pools them
into a single case embedding with learned attention over view-role embeddings,
and predicts:

- IGA severity 0-4 through a CORAL cumulative-link ordinal head;
- PIH burden 0-3 through a second CORAL head (multi-task regulariser and a
  headline output for Indian skin, where PIH is often the chief complaint);
- predominant morphology (4-way softmax); and
- scar presence (binary auxiliary).

CORAL shares one weight vector across thresholds, so the cumulative logits
``P(grade > k)`` are rank-consistent by construction.  Predictions count
crossed thresholds instead of taking an argmax, which keeps far misses
expensive during training (each missed threshold adds loss) and impossible to
express silently at inference.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from dermamap_acnefusion.models.contracts import TensorContractError

IGA_GRADE_COUNT = 5
PIH_BURDEN_COUNT = 4
MORPHOLOGY_COUNT = 4
VIEW_SLOT_COUNT = 3  # frontal, oblique_a, oblique_b


class CoralOrdinalHead(nn.Module):
    """Cumulative-link ordinal regression head (CORAL).

    One shared linear projection produces a scalar score; ``category_count-1``
    independent biases form the ordered thresholds.  ``logit_k = score + b_k``
    models ``P(y > k)``.
    """

    def __init__(self, input_channels: int, category_count: int) -> None:
        super().__init__()
        if category_count < 2:
            raise ValueError("ordinal heads require at least two categories")
        self.category_count = category_count
        self.score = nn.Linear(input_channels, 1)
        self.thresholds = nn.Parameter(torch.zeros(category_count - 1))

    def forward(self, embedding: Tensor) -> Tensor:
        """Return cumulative logits with shape [N, category_count - 1]."""

        return self.score(embedding) + self.thresholds[None, :]

    @staticmethod
    def cumulative_targets(labels: Tensor, *, category_count: int) -> Tensor:
        """Binary targets ``[y > 0, y > 1, ...]`` with shape [N, K-1]."""

        if labels.dtype is not torch.int64:
            raise TensorContractError("ordinal labels must be int64")
        thresholds = torch.arange(category_count - 1, device=labels.device)
        return (labels[:, None] > thresholds[None, :]).to(dtype=torch.float32)

    @staticmethod
    def predict(cumulative_logits: Tensor) -> Tensor:
        """Count crossed thresholds; rank-consistent ordinal prediction."""

        return (torch.sigmoid(cumulative_logits) > 0.5).sum(dim=1)

    @staticmethod
    def expected_grade(cumulative_logits: Tensor) -> Tensor:
        """Continuous expectation ``sum_k P(y > k)`` for calibration curves."""

        return torch.sigmoid(cumulative_logits).sum(dim=1)


def coral_loss(
    cumulative_logits: Tensor,
    labels: Tensor,
    valid: Tensor,
    *,
    category_count: int,
) -> Tensor:
    """Mean cumulative binary cross-entropy over observed labels only."""

    if cumulative_logits.ndim != 2 or cumulative_logits.shape[1] != category_count - 1:
        raise TensorContractError("cumulative logits must have shape [N, K-1]")
    if labels.shape != (cumulative_logits.shape[0],) or valid.shape != labels.shape:
        raise TensorContractError("ordinal labels and valid must have shape [N]")
    if valid.dtype is not torch.bool:
        raise TensorContractError("ordinal valid mask must be boolean")
    if not bool(valid.any()):
        return cumulative_logits.sum() * 0.0
    selected = labels[valid]
    if int(selected.min()) < 0 or int(selected.max()) >= category_count:
        raise TensorContractError("ordinal label is out of range")
    targets = CoralOrdinalHead.cumulative_targets(selected, category_count=category_count)
    return F.binary_cross_entropy_with_logits(cumulative_logits[valid], targets)


@dataclass(frozen=True, slots=True)
class GradingOutput:
    """Raw case-level logits; nothing here is a calibrated probability."""

    iga_cumulative_logits: Tensor
    pih_cumulative_logits: Tensor
    morphology_logits: Tensor
    scar_logit: Tensor
    view_attention: Tensor

    def validate(self, *, batch_size: int) -> None:
        if self.iga_cumulative_logits.shape != (batch_size, IGA_GRADE_COUNT - 1):
            raise TensorContractError("iga logits must have shape [B, 4]")
        if self.pih_cumulative_logits.shape != (batch_size, PIH_BURDEN_COUNT - 1):
            raise TensorContractError("pih logits must have shape [B, 3]")
        if self.morphology_logits.shape != (batch_size, MORPHOLOGY_COUNT):
            raise TensorContractError("morphology logits must have shape [B, 4]")
        if self.scar_logit.shape != (batch_size,):
            raise TensorContractError("scar logit must have shape [B]")
        if self.view_attention.shape != (batch_size, VIEW_SLOT_COUNT):
            raise TensorContractError("view attention must have shape [B, 3]")


class CaseGradingModel(nn.Module):
    """Shared-encoder multi-view grading network.

    The image encoder maps one view to a pooled embedding.  Views arrive in
    fixed role slots (frontal, oblique_a, oblique_b) with a presence mask;
    missing or dropped views receive zero attention, so the model degrades
    gracefully to frontal-only input.
    """

    def __init__(
        self,
        *,
        embedding_channels: int,
        hidden_channels: int = 256,
    ) -> None:
        super().__init__()
        if embedding_channels <= 0 or hidden_channels <= 0:
            raise ValueError("embedding and hidden channels must be positive")
        self.embedding_channels = embedding_channels
        self.view_role_embedding = nn.Parameter(torch.zeros(VIEW_SLOT_COUNT, embedding_channels))
        nn.init.normal_(self.view_role_embedding, std=0.02)
        self.attention_score = nn.Sequential(
            nn.Linear(embedding_channels, hidden_channels),
            nn.SiLU(),
            nn.Linear(hidden_channels, 1),
        )
        self.trunk = nn.Sequential(
            nn.Linear(embedding_channels, hidden_channels),
            nn.SiLU(),
            nn.Dropout(p=0.1),
            nn.Linear(hidden_channels, hidden_channels),
            nn.SiLU(),
        )
        self.iga_head = CoralOrdinalHead(hidden_channels, IGA_GRADE_COUNT)
        self.pih_head = CoralOrdinalHead(hidden_channels, PIH_BURDEN_COUNT)
        self.morphology_head = nn.Linear(hidden_channels, MORPHOLOGY_COUNT)
        self.scar_head = nn.Linear(hidden_channels, 1)

    def forward(
        self,
        view_embeddings: Tensor,
        view_present: Tensor,
    ) -> GradingOutput:
        """Pool per-view embeddings and emit case-level logits.

        ``view_embeddings``: float [B, 3, C]; ``view_present``: bool [B, 3].
        Every case must contribute at least one present view.
        """

        if view_embeddings.ndim != 3 or view_embeddings.shape[1] != VIEW_SLOT_COUNT:
            raise TensorContractError("view embeddings must have shape [B, 3, C]")
        if view_embeddings.shape[2] != self.embedding_channels:
            raise TensorContractError("view embedding channels do not match the model")
        if view_present.shape != view_embeddings.shape[:2]:
            raise TensorContractError("view presence must have shape [B, 3]")
        if view_present.dtype is not torch.bool:
            raise TensorContractError("view presence must be boolean")
        if not bool(view_present.any(dim=1).all()):
            raise TensorContractError("every case requires at least one present view")

        keyed = view_embeddings + self.view_role_embedding[None, :, :]
        scores = self.attention_score(keyed).squeeze(-1)
        scores = scores.masked_fill(~view_present, float("-inf"))
        attention = torch.softmax(scores, dim=1)
        case_embedding = torch.einsum("bv,bvc->bc", attention, keyed)
        hidden = self.trunk(case_embedding)
        output = GradingOutput(
            iga_cumulative_logits=self.iga_head(hidden),
            pih_cumulative_logits=self.pih_head(hidden),
            morphology_logits=self.morphology_head(hidden),
            scar_logit=self.scar_head(hidden).squeeze(-1),
            view_attention=attention,
        )
        output.validate(batch_size=view_embeddings.shape[0])
        return output
