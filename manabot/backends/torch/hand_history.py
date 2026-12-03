"""Offline hand prediction with causal tokens from a viewer's decision history.

Token sources share the keyframe encoder's card programs. Each own decision
ends with its keyframe, after the intervening public groups. The same trunk
and conditional head score a single keyframe or the whole observed prefix.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

import numpy as np
import torch
from torch import Tensor, nn

from manabot.backends.torch.hand_prediction import (
    HandKeyframeEncoder,
    conditional_hand_logp,
)
from manabot.backends.torch.policy import ObjectEncoder
from manabot.belief.hand_trajectories import HistoryStep


@dataclass(frozen=True)
class HistoryTokens:
    values: Tensor
    decisions: Tensor  # Journal decision index for each token.

    def ends(self, decisions: Sequence[int]) -> Tensor:
        """Exclusive token ends, including all tokens at each scored decision."""
        return torch.searchsorted(
            self.decisions, self.decisions.new_tensor(decisions), right=True
        )


class TokenSource(Protocol):
    def required_definitions(
        self, steps: Sequence[HistoryStep]
    ) -> Sequence[np.ndarray]: ...

    def __call__(
        self, steps: Sequence[HistoryStep], keyframes: Tensor, definitions: Tensor
    ) -> HistoryTokens: ...


class KeyframeSource(nn.Module):
    def __init__(self, width: int) -> None:
        super().__init__()
        self.project = nn.Linear(2 * width, width)

    def required_definitions(
        self, steps: Sequence[HistoryStep]
    ) -> Sequence[np.ndarray]:
        return ()

    def forward(
        self, steps: Sequence[HistoryStep], keyframes: Tensor, definitions: Tensor
    ) -> HistoryTokens:
        return HistoryTokens(
            self.project(keyframes),
            torch.tensor(
                [step.decision_index for step in steps], device=keyframes.device
            ),
        )


class ChosenActionSource(nn.Module):
    """Read the opponent's chosen legal row and its focused card programs."""

    def __init__(self, width: int, action_width: int) -> None:
        super().__init__()
        self.action = nn.Linear(action_width, width)
        self.norm = nn.LayerNorm(width)

    def required_definitions(self, steps: Sequence[HistoryStep]) -> list[np.ndarray]:
        return [
            np.asarray(step.action.definitions, dtype=np.int32)
            for step in steps
            if step.action is not None
        ]

    def forward(
        self, steps: Sequence[HistoryStep], keyframes: Tensor, definitions: Tensor
    ) -> HistoryTokens:
        decisions = torch.tensor(
            [step.decision_index for step in steps if step.action is not None],
            device=keyframes.device,
            dtype=torch.long,
        )
        choices = [step.action for step in steps if step.action is not None]
        if not choices:
            return HistoryTokens(
                keyframes.new_empty((0, definitions.shape[-1])), decisions
            )
        rows = [choice.features for choice in choices]
        values = self.action(torch.as_tensor(np.stack(rows), device=keyframes.device))
        focus = torch.as_tensor(
            [key for choice in choices for key in choice.definitions],
            device=keyframes.device,
            dtype=torch.long,
        )
        owners = decisions.new_tensor(
            np.repeat(
                np.arange(len(choices)), [len(choice.definitions) for choice in choices]
            )
        )
        values = values.index_add(0, owners, definitions[focus])
        return HistoryTokens(self.norm(values), decisions)


def positions(values: Tensor, width: int) -> Tensor:
    """Sinusoidal coordinates retain order for histories of arbitrary length."""
    scale = 10_000 ** (-torch.arange(0, width, 2, device=values.device) / width)
    phase = values.float().unsqueeze(-1) * scale
    return torch.cat((phase.sin(), phase.cos()), dim=-1)[..., :width]


class LogSource(nn.Module):
    """Project public groups, pooling roles and passes within each group."""

    def __init__(self, width: int) -> None:
        super().__init__()
        self.kind = nn.Embedding(7, width)
        self.choice = nn.Embedding(8, width)
        self.role = nn.Embedding(7, width)
        self.object_kind = nn.Embedding(4, width)
        self.seat = nn.Embedding(2, width)
        self.passers = nn.Embedding(4, width)
        self.header = nn.Sequential(
            nn.Linear(5, width), nn.GELU(), nn.Linear(width, width)
        )
        self.role_state = nn.Linear(3, width)
        self.role_project = nn.Sequential(nn.Linear(width, width), nn.GELU())
        self.pass_project = nn.Sequential(nn.Linear(width, width), nn.GELU())
        self.norm = nn.LayerNorm(width)

    def required_definitions(self, steps: Sequence[HistoryStep]) -> list[np.ndarray]:
        return [
            ids
            for step in steps
            for ids in (
                step.delta.header["definition"],
                step.delta.role_objects.definition,
            )
        ]

    def forward(
        self, steps: Sequence[HistoryStep], keyframes: Tensor, definitions: Tensor
    ) -> HistoryTokens:
        deltas = [step.delta for step in steps]
        group_counts = [len(delta.header["kind"]) for delta in deltas]
        device = definitions.device
        width = definitions.shape[-1]

        def tensor(parts: Sequence[np.ndarray]) -> Tensor:
            return torch.as_tensor(np.concatenate(parts), device=device)

        def header(name: str) -> Tensor:
            return tensor([delta.header[name] for delta in deltas])

        def membership(offsets: Sequence[np.ndarray]) -> Tensor:
            counts = np.concatenate([np.diff(offset) for offset in offsets])
            return torch.as_tensor(
                np.repeat(np.arange(len(counts)), counts), device=device
            )

        kinds = header("kind")
        features = torch.stack(
            [
                header(name)
                for name in ("turn", "first_step", "last_step", "amount", "amount2")
            ],
            dim=-1,
        ).float()
        groups = (
            self.kind(kinds)
            + self.choice(header("choice"))
            + self.seat(header("actor"))
            + self.passers(header("passers"))
            + self.header(features.sign() * features.abs().log1p())
            + definitions[header("definition")]
        )
        objects = [delta.role_objects for delta in deltas]
        roles = self.role_project(
            definitions[tensor([obj.definition for obj in objects])]
            + self.role(tensor([delta.roles["role"] for delta in deltas]))
            + self.seat(tensor([obj.seat for obj in objects]))
            + self.object_kind(tensor([obj.kind for obj in objects]))
            + self.role_state(tensor([obj.state for obj in objects]))
            + positions(tensor([delta.roles["ordinal"] for delta in deltas]), width)
        )
        pass_slots = [
            np.arange(offset[-1]) - np.repeat(offset[:-1], np.diff(offset))
            for delta in deltas
            for offset in (delta.pass_offsets,)
        ]
        passes = self.pass_project(
            self.seat(tensor([delta.passes["seat"] for delta in deltas]))
            + positions(tensor([delta.passes["step"] for delta in deltas]), width)
            + positions(tensor(pass_slots), width)
        )
        groups = groups.index_add(
            0, membership([d.role_offsets for d in deltas]), roles
        )
        groups = groups.index_add(
            0, membership([d.pass_offsets for d in deltas]), passes
        )
        return HistoryTokens(
            self.norm(groups),
            torch.as_tensor(
                np.repeat([step.decision_index for step in steps], group_counts),
                device=device,
            ),
        )


class HistoryHandHead(nn.Module):
    def __init__(self, width: int, heads: int) -> None:
        super().__init__()
        self.counts = nn.Linear(5, width)
        self.deck = nn.Linear(width, width)
        self.partial = nn.Linear(width, width)
        self.attend = nn.MultiheadAttention(width, heads, batch_first=True)
        self.score = nn.Linear(width, 1, bias=False)
        nn.init.zeros_(self.score.weight)

    def forward(
        self, context: Tensor, definitions: Tensor, counts: Tensor, partial: Tensor
    ) -> Tensor:
        deck = counts[..., 0]
        pooled_deck = (deck[:, None] @ definitions) / deck.sum(1)[
            :, None, None
        ].clamp_min(1)
        pooled_hand = (partial[:, None] @ definitions) / partial.sum(1)[
            :, None, None
        ].clamp_min(1)
        cards = (
            definitions
            + self.counts(torch.cat((counts, partial.unsqueeze(-1)), dim=-1).log1p())
            + self.deck(pooled_deck)
            + self.partial(pooled_hand)
        )
        attended, _ = self.attend(cards, context, context, need_weights=False)
        return conditional_hand_logp(
            self.score(torch.tanh(cards + attended)).squeeze(-1), counts, partial
        )


class HandHistoryPredictor(HandKeyframeEncoder):
    """Use a shared causal trunk and four readout queries for every source tuple."""

    def __init__(
        self, encoder: ObjectEncoder, sources: tuple[TokenSource, ...]
    ) -> None:
        super().__init__(encoder)
        self.sources = sources
        for index, source in enumerate(sources):
            assert isinstance(source, nn.Module)
            self.add_module(f"source_{index}", source)
        width, heads = encoder.config.hidden_dim, encoder.config.num_attention_heads
        self.history = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(
                width, heads, 4 * width, dropout=0, batch_first=True, norm_first=True
            ),
            num_layers=2,
            enable_nested_tensor=False,
        )
        self.queries = nn.Parameter(torch.empty(4, width))
        nn.init.normal_(self.queries, std=width**-0.5)
        self.readout = nn.MultiheadAttention(width, heads, batch_first=True)
        self.hand = HistoryHandHead(width, heads)

    def tokenize(
        self, steps: Sequence[HistoryStep], candidates: np.ndarray
    ) -> tuple[HistoryTokens, Tensor]:
        """Encode the keyframes once, with all scoring and role programs admitted."""
        extra = [candidates.ravel()]
        for source in self.sources:
            extra.extend(source.required_definitions(steps))
        definition_ids = np.unique(np.concatenate(extra))
        encoded = self.encode_keyframes(
            (step.observation for step in steps), definition_ids
        )
        assert self.encoder.semantic_cards is not None
        by_definition = encoded.definitions[self.encoder.semantic_cards.definition_rows]
        streams = [
            source(steps, encoded.context, by_definition) for source in self.sources
        ]
        decisions = torch.cat([stream.decisions for stream in streams])
        values = torch.cat([stream.values for stream in streams])
        # Stable order keeps source order within each decision. Keyframes come last.
        order = decisions.argsort(stable=True)
        return HistoryTokens(values[order], decisions[order]), by_definition

    def contexts(
        self, tokens: Tensor, ends: Tensor, *, current_only: bool = False
    ) -> Tensor:
        """Read through each root's keyframe, with exclusive token end offsets."""
        width = tokens.shape[-1]
        if current_only:
            rows = tokens[ends - 1, None]
            encoded = self.history(
                rows + positions(torch.zeros(1, device=tokens.device), width)
            )
            queries = self.queries.expand(len(ends), -1, -1)
            return self.readout(queries, encoded, encoded, need_weights=False)[0]

        slots = torch.arange(len(tokens), device=tokens.device)
        encoded = self.history(
            (tokens + positions(slots, width))[None],
            mask=slots[None, :] > slots[:, None],
            is_causal=True,
        )
        # Treat each root's queries as part of one readout so they share K/V.
        queries = self.queries.repeat(len(ends), 1)[None]
        mask = slots[None, :] >= ends.repeat_interleave(len(self.queries))[:, None]
        context, _ = self.readout(
            queries, encoded, encoded, attn_mask=mask, need_weights=False
        )
        return context.reshape(len(ends), len(self.queries), width)
