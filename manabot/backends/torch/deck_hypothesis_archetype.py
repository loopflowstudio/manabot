"""Auxiliary deck profiles and optional code feedback between trunk blocks."""

from dataclasses import dataclass

import numpy as np
import torch
from torch import Tensor, nn
from torch.nn import functional as F

from manabot.belief.deck_hypothesis import ArchetypeSettings
from manabot.belief.deck_stats import COLOR_DIM, MACRO_SCALES


@dataclass(frozen=True, slots=True)
class ArchetypeReadout:
    pip_logits: Tensor
    prototypes: Tensor | None
    macro: Tensor | None  # source-centered, standardized non-land profile


@dataclass(frozen=True, slots=True)
class ArchetypeLabels:
    """Partial-deck pip profile, prototype weights and macro in original units."""

    pip_profile: np.ndarray
    prototypes: np.ndarray | None
    macro: np.ndarray | None
    has_color_code: bool

    @property
    def color(self) -> np.ndarray | None:
        """The explicit color code, not a profile decoded from B1 prototypes."""
        return self.pip_profile if self.has_color_code else None


def feedback_projection(width: int, hidden_dim: int) -> nn.Linear:
    projection = nn.Linear(width, hidden_dim)
    nn.init.zeros_(projection.weight)
    nn.init.zeros_(projection.bias)
    return projection


class ArchetypeHead(nn.Module):
    """Read from the shared trunk, without restricting its information flow."""

    def __init__(self, settings: ArchetypeSettings, hidden_dim: int) -> None:
        super().__init__()
        self.color_proj = nn.Linear(hidden_dim, COLOR_DIM) if settings.color else None
        self.color_to_trunk = (
            feedback_projection(COLOR_DIM, hidden_dim) if settings.color else None
        )
        self.prototype_proj = (
            nn.Linear(hidden_dim, settings.prototypes) if settings.prototypes else None
        )
        self.prototype_to_trunk = (
            feedback_projection(settings.prototypes, hidden_dim)
            if settings.prototypes
            else None
        )
        self.stats_head = None
        if settings.prototypes or not settings.color:
            # B1 decodes both profiles from the same simplex. B2's stats
            # decoder reads only the macro simplex, never the color output.
            self.stats_head = nn.Linear(
                settings.prototypes or hidden_dim,
                len(MACRO_SCALES) + (0 if settings.color else COLOR_DIM),
            )
            nn.init.normal_(self.stats_head.weight, std=0.01)
            nn.init.zeros_(self.stats_head.bias)
        self.register_buffer(
            "macro_mean",
            torch.zeros(len(MACRO_SCALES)) if self.stats_head is not None else None,
        )
        self.register_buffer(
            "macro_scale",
            torch.tensor(MACRO_SCALES) if self.stats_head is not None else None,
        )

    def forward(
        self, h: Tensor, *, feedback: bool = True
    ) -> tuple[Tensor, ArchetypeReadout]:
        color = self.color_proj(h) if self.color_proj is not None else None
        prototypes = (
            F.softmax(self.prototype_proj(h), dim=-1)
            if self.prototype_proj is not None
            else None
        )
        stats = (
            self.stats_head(h if prototypes is None else prototypes)
            if self.stats_head is not None
            else None
        )
        if feedback:
            if color is not None and self.color_to_trunk is not None:
                h = h + self.color_to_trunk(F.softmax(color, dim=-1))
            if prototypes is not None and self.prototype_to_trunk is not None:
                h = h + self.prototype_to_trunk(prototypes)
        if color is None:
            assert stats is not None
            color, stats = stats.split((COLOR_DIM, len(MACRO_SCALES)), dim=-1)
        return h, ArchetypeReadout(color, prototypes, stats)
