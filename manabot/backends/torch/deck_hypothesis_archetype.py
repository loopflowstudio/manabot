"""Auxiliary deck profiles and optional code feedback between trunk blocks."""

from dataclasses import dataclass
import math

import numpy as np
import torch
from torch import Tensor, nn
from torch.nn import functional as F

from manabot.belief.deck_hypothesis import ArchetypeSettings
from manabot.belief.deck_stats import (
    COLOR_DIM,
    MACRO_SCALES,
    NUM_COLOR_CHANNELS,
    NUM_SLOTS,
    NUM_TYPE_MV_BINS,
)


@dataclass(frozen=True, slots=True)
class ArchetypeReadout:
    pip_logits: Tensor
    prototypes: Tensor | None
    macro: Tensor | None  # source-centered, standardized non-land profile
    log_slot_probs: Tensor | None
    log_slot_color: Tensor | None
    log_slot_type_mv: Tensor | None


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
        color_width = NUM_COLOR_CHANNELS if settings.bridge == "slot" else COLOR_DIM
        self.color_proj = nn.Linear(hidden_dim, color_width) if settings.color else None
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
        self.slot_head = (
            nn.Linear(
                settings.prototypes, NUM_TYPE_MV_BINS if settings.color else NUM_SLOTS
            )
            if settings.bridge == "slot"
            else None
        )
        initial_bridge_scale = math.log(math.expm1(0.5))
        self.bridge_scale = (
            nn.Parameter(torch.tensor(initial_bridge_scale))
            if settings.bridge != "none"
            else None
        )
        self.slot_macro_scale = (
            nn.Parameter(torch.tensor(initial_bridge_scale))
            if self.slot_head is not None and settings.color
            else None
        )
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
        pips = color[..., :COLOR_DIM] if color is not None else None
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
            if pips is not None and self.color_to_trunk is not None:
                h = h + self.color_to_trunk(F.softmax(pips, dim=-1))
            if prototypes is not None and self.prototype_to_trunk is not None:
                h = h + self.prototype_to_trunk(prototypes)
        if pips is None:
            assert stats is not None
            pips, stats = stats.split((COLOR_DIM, len(MACRO_SCALES)), dim=-1)
        log_slot_probs = log_slot_color = log_slot_type_mv = None
        if self.slot_head is not None:
            slot_logits = self.slot_head(prototypes)
            if color is None:
                log_slot_probs = F.log_softmax(slot_logits, dim=-1)
            else:
                log_slot_color = F.log_softmax(color, dim=-1)
                log_slot_type_mv = F.log_softmax(slot_logits, dim=-1)
                spell = log_slot_color[..., :, None] + log_slot_type_mv[..., None, :-1]
                log_slot_probs = torch.cat(
                    (spell.flatten(-2), log_slot_type_mv[..., -1:]), dim=-1
                )
        return h, ArchetypeReadout(
            pips, prototypes, stats, log_slot_probs, log_slot_color, log_slot_type_mv
        )
