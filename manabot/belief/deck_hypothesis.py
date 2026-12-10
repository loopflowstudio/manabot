"""Torch-free opponent deck hypothesis protocol, metadata, config, and belief wrapper.

`LearnedDeckBelief` wraps any `DeckHypothesisModel` into the `DeckBelief` sampling
contract used by closed-decklist search (`hypothesized_worlds`) and evaluation.
Unlike exact-density parametric baselines, sequential learned hypothesizers make no
distributional assumptions and are evaluated via provably conservative multi-order
upper bounds (`order_bound_nll`) plus sample-based calibration.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
import json
from pathlib import Path
from typing import Literal, Protocol, Self

import numpy as np
from pydantic import Field, field_validator, model_validator

from manabot.belief.deck_belief import (
    DeckBatch,
    DeckEvidence,
    Format,
    FormatCards,
    completion_capacities,
    deck_sampling_rng,
    draw_hidden_slots,
    finish_deck_batch,
    format_cards,
    known_format_counts,
    project_residual,
)
from manabot.belief.deck_gameplay import (
    BOARD_SCALAR_DIM,
    DeckGameplayContext,
    DeckTrajectoryRoot,
    GameTrajectory,
)
from manabot.belief.sampling_types import sampling_digest
from manabot.infra.files import atomic_output
from manabot.infra.identity import StrictModel
from manabot.model.writer_catalog import writer_catalog
from manabot.policy.binding import catalog_program_rows, packed, rebind_program_tokens
from manabot.policy.catalog import CatalogTables, catalog_tables
from manabot.policy.checkpoint import read_safetensor_metadata
import managym

FORMAT = "opponent-deck-hypothesizer/v1"
BELIEF_WEIGHTS_FILE = "deck_belief.safetensors"
BELIEF_META_FILE = "deck_belief_meta.json"
BELIEF_OPTIMIZER_FILE = "deck_belief_optimizer.safetensors"
BELIEF_BUFFER_FILE = "deck_belief_buffer.npz"
BELIEF_CONTINUATION_FILES: tuple[str, ...] = (
    BELIEF_WEIGHTS_FILE,
    BELIEF_META_FILE,
    BELIEF_OPTIMIZER_FILE,
    BELIEF_BUFFER_FILE,
)
KEYED_TENSORS: tuple[str, ...] = (
    "id_in",
    "id_out",
    "id_bias",
    "copy_id",
    "seen_copies",
    "seen_decks_with_card",
)


class DeckHypothesisModel(Protocol):
    """Framework-backed sequential opponent deck hypothesizer on a format's card axis."""

    @property
    def identity(self) -> str: ...

    @property
    def keys(self) -> tuple[str, ...]: ...

    @property
    def basics(self) -> np.ndarray: ...

    def sample(
        self,
        known: np.ndarray,
        remaining: np.ndarray,
        capacities: np.ndarray,
        *,
        gameplay: Sequence[DeckGameplayContext | None] | None = None,
        seed: int,
    ) -> np.ndarray:
        """Draw residual main-deck counts `[batch, cards]` respecting capacities."""
        ...

    def next_card(
        self,
        known: np.ndarray,
        capacities: np.ndarray,
        *,
        gameplay: Sequence[DeckGameplayContext | None] | None = None,
    ) -> np.ndarray:
        """Return next-card probabilities `[batch, cards]` for virtual slot sightings."""
        ...

    def order_bound_losses(
        self,
        known: np.ndarray,
        residual: np.ndarray,
        capacities: np.ndarray,
        *,
        gameplay: Sequence[DeckGameplayContext | None] | None = None,
        perms: int = 8,
        seed: int = 0,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return `(rb_ordered_nll, iwae_ordered_nll)` per row.

        Both values (divided by residual size `R`) are provably conservative upper
        bounds on exact multiset `(-log P_multiset(r) + log(R! / prod r_c!)) / R`.
        """
        ...


class MemberFormat(StrictModel):
    """Named member card file on a hypothesizer's union card axis."""

    name: str = Field(min_length=1)
    format_identity: str
    keys: tuple[str, ...] = Field(min_length=1)

    @model_validator(mode="after")
    def validate_keys(self) -> Self:
        if len(self.keys) != len(set(self.keys)):
            raise ValueError("duplicate card keys in deck hypothesis member")
        return self


def member_format(name: str, fmt: Format) -> MemberFormat:
    cards = format_cards(fmt)
    return MemberFormat(
        name=name, format_identity=cards.format_identity, keys=cards.keys
    )


def member_card_masks(
    keys: Sequence[str], members: Sequence[MemberFormat]
) -> np.ndarray:
    """Bind named member files to boolean rows on the union card axis."""
    if len({m.name for m in members}) != len(members):
        raise ValueError("duplicate deck hypothesis member names")
    index = {key: i for i, key in enumerate(keys)}
    masks = np.zeros((len(members), len(keys)), dtype=bool)
    for mask, member in zip(masks, members, strict=True):
        if missing := set(member.keys).difference(index):
            raise ValueError(
                f"member {member.name!r} has keys outside the union: {sorted(missing)}"
            )
        mask[[index[key] for key in member.keys]] = True
    return masks


class ArchetypeSettings(StrictModel):
    """Select a color simplex, learned prototypes, or a linear auxiliary control."""

    color: bool = False
    prototypes: int = Field(default=0, ge=0)
    bridge: Literal["none", "color", "slot"] = Field(
        default="none", exclude_if=lambda mode: mode == "none"
    )

    @model_validator(mode="after")
    def validate_readout(self) -> Self:
        if self.prototypes == 1:
            raise ValueError("a prototype simplex requires at least two prototypes")
        if self.bridge == "color" and not self.color:
            raise ValueError("the color logit bridge requires a color readout")
        if self.bridge == "slot" and not self.prototypes:
            raise ValueError("the slot logit bridge requires a prototype simplex")
        return self


class OpponentDeckHypothesizerMetadata(StrictModel):
    """Header metadata binding a saved hypothesizer to definition keys and format."""

    keys: tuple[str, ...]
    basics: tuple[bool, ...]
    format_identity: str
    sem_dim: int = Field(ge=1)
    card_dim: int = Field(ge=1)
    hidden_dim: int = Field(ge=1)
    context_dim: int = Field(ge=1)
    seen_games: int = Field(default=0, ge=0)
    seen_decks: int = Field(default=0, ge=0)
    seed: int = 0
    fit_metrics: dict[str, float] = Field(default_factory=dict)
    definition_keys: tuple[str, ...]
    members: tuple[MemberFormat, ...] = Field(default=(), exclude_if=lambda v: not v)
    archetypes: ArchetypeSettings | None = Field(
        default=None, exclude_if=lambda v: v is None
    )

    # compatibility: remove in 0.4.0 (cross-set readout headers)
    @field_validator("archetypes", mode="before")
    @classmethod
    def read_fit_settings(cls, value: object) -> object:
        if isinstance(value, dict) and "aux_only" in value:
            return {
                key: setting
                for key, setting in value.items()
                if key not in ("aux_only", "stats_weight", "balance_weight")
            }
        return value

    @model_validator(mode="after")
    def validate_axes(self) -> Self:
        if (
            not self.keys
            or len(self.keys) != len(set(self.keys))
            or len(self.keys) != len(self.basics)
            or len(self.definition_keys) != len(set(self.definition_keys))
            or not set(self.keys).issubset(self.definition_keys)
        ):
            raise ValueError("invalid opponent deck hypothesizer axes or dimensions")
        member_card_masks(self.keys, self.members)
        return self


class DeckBeliefTraining(StrictModel):
    """Settings for co-training an OpponentDeckHypothesizer inside self-play.

    Runs decoupled from the gameplay optimizer by default: policy weights, EMA,
    and RL RNG streams remain bit-identical whether enabled or not.
    """

    format_kind: Literal["limited_boosters", "constructed_sets"] = "limited_boosters"
    format_sets: tuple[str, ...] = ("tla",)
    sem_dim: int = Field(default=64, ge=8)
    card_dim: int = Field(default=128, ge=16)
    hidden_dim: int = Field(default=512, ge=32)
    context_dim: int = Field(default=64, ge=8)
    dropout: float = Field(default=0.1, ge=0.0, lt=1.0)
    card_dropout: float = Field(default=0.15, ge=0.0, lt=1.0)
    context_dropout: float = Field(default=0.25, ge=0.0, lt=1.0)
    learning_rate: float = Field(default=1e-3, gt=0.0)
    weight_decay: float = Field(default=1e-4, ge=0.0)
    max_games_buffer: int = Field(default=4096, ge=16)
    max_games_per_update: int = Field(default=16, ge=1)
    roots_per_seat: int = Field(default=8, ge=1)
    warmup_games: int = Field(default=16, ge=1)
    steps_per_update: int = Field(default=2, ge=1)
    batch_size: int = Field(default=64, ge=2)
    prefixes_per_row: int = Field(default=2, ge=1)
    trajectory_fraction: float = Field(default=0.5, ge=0.0, le=1.0)
    seed_offset: int = 30_000

    def build_format(self) -> Format:
        if self.format_kind == "limited_boosters":
            return managym.format.Limited.of_boosters(list(self.format_sets))
        return managym.format.Constructed.of_sets(list(self.format_sets))


def read_deck_hypothesizer_metadata(path: Path) -> OpponentDeckHypothesizerMetadata:
    """Read and validate the header without loading any tensor data."""
    return parse_deck_hypothesizer_metadata(read_safetensor_metadata(path))


def parse_deck_hypothesizer_metadata(
    metadata: Mapping[str, str],
) -> OpponentDeckHypothesizerMetadata:
    if metadata.get("format") != FORMAT or "hypothesizer" not in metadata:
        raise ValueError("unknown opponent deck hypothesizer format")
    return OpponentDeckHypothesizerMetadata.model_validate_json(
        metadata["hypothesizer"]
    )


class LearnedDeckBelief:
    """`DeckBelief` backed by an `OpponentDeckHypothesizer`."""

    kind = "learned"

    def __init__(
        self,
        model: DeckHypothesisModel,
        fmt: Format,
        *,
        use_gameplay: bool = True,
    ) -> None:
        self.model = model
        self.format = fmt
        self.use_gameplay = use_gameplay
        self._cards: FormatCards = format_cards(fmt)
        if model.keys != self._cards.keys or not np.array_equal(
            model.basics, self._cards.basics
        ):
            raise ValueError(
                "opponent deck hypothesizer must be bound to the current format"
            )

    @property
    def identity(self) -> str:
        return sampling_digest(
            [
                FORMAT,
                self.model.identity,
                self._cards.format_identity,
                self.use_gameplay,
            ]
        )

    def sample(
        self,
        evidence: DeckEvidence,
        *,
        count: int,
        seed: int,
        check: Callable[[], None] | None = None,
    ) -> DeckBatch:
        known = self._cards.counts(evidence.known_main)
        identity = self.identity
        rng = deck_sampling_rng(identity, evidence, seed, count)
        gameplay_ctx = evidence.gameplay if self.use_gameplay else None

        def predictive(
            rows: np.ndarray, picks: np.ndarray, capacities: np.ndarray
        ) -> np.ndarray:
            ctx_batch = [gameplay_ctx] * len(rows) if gameplay_ctx is not None else None
            return self.model.next_card(known + picks, capacities, gameplay=ctx_batch)

        sightings = draw_hidden_slots(
            self._cards, evidence, count, rng, predictive, check
        )
        if check is not None:
            check()
        ctx_list = [gameplay_ctx] * count if gameplay_ctx is not None else None
        draws = self.model.sample(
            known + sightings.counts,
            sightings.remaining,
            sightings.capacities,
            gameplay=ctx_list,
            seed=int(rng.integers(2**63)),
        )
        return finish_deck_batch(
            self._cards, evidence, identity, seed, draws + sightings.counts
        )

    def order_bound_nll(
        self,
        rows: Sequence[tuple[DeckEvidence, Mapping[str, int]]],
        *,
        perms: int = 8,
        seed: int = 0,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Compute `(rb_ordered_nll, iwae_ordered_nll)` per row.

        Rows with zero remaining main cards score `0.0`; unsupported residuals
        score `+inf`. Raises `ValueError` on nonempty hidden-slot rows.
        """
        rb_scores = np.full(len(rows), np.inf, dtype=np.float64)
        iwae_scores = np.full(len(rows), np.inf, dtype=np.float64)
        indices: list[int] = []
        known_rows: list[np.ndarray] = []
        draws: list[np.ndarray] = []
        taken: list[np.ndarray] = []
        contexts: list[DeckGameplayContext | None] = []

        for index, (evidence, residual) in enumerate(rows):
            counts = project_residual(self._cards, evidence, residual)
            if evidence.remaining_main == 0:
                rb_scores[index] = 0.0
                iwae_scores[index] = 0.0
                continue
            if evidence.hidden_slots:
                raise ValueError("deck scoring requires draws without hidden slots")
            if counts is None:
                continue
            indices.append(index)
            known_rows.append(self._cards.counts(evidence.known_main))
            draws.append(counts)
            taken.append(known_format_counts(self._cards, evidence))
            contexts.append(evidence.gameplay if self.use_gameplay else None)

        if indices:
            residuals = np.stack(draws)
            capacities = completion_capacities(
                self._cards, np.stack(taken), residuals.sum(axis=1)
            )
            supported = (residuals <= capacities).all(axis=1)
            if supported.any():
                kept = np.flatnonzero(supported)
                rb_vals, iwae_vals = self.model.order_bound_losses(
                    np.stack([known_rows[i] for i in kept]),
                    residuals[kept],
                    capacities[kept],
                    gameplay=[contexts[i] for i in kept],
                    perms=perms,
                    seed=seed,
                )
                for local, rb_v, iw_v in zip(kept, rb_vals, iwae_vals, strict=True):
                    target = indices[int(local)]
                    rb_scores[target] = float(rb_v)
                    iwae_scores[target] = float(iw_v)

        return rb_scores, iwae_scores


# ---------------------------------------------------------------------------
# Framework-neutral helpers shared by Torch and MLX backends


def hypothesis_catalog() -> CatalogTables:
    return catalog_tables(managym.WORLD_SETUP, records=False, decision_memory=False)


def token_joins(catalog: CatalogTables) -> dict[str, np.ndarray]:
    return {
        "record_token_keys": np.asarray(
            [packed(kind, value) for kind, value in catalog.vocabulary],
            dtype=np.int64,
        ),
        "record_token_rows": np.arange(1, len(catalog.vocabulary) + 1),
    }


def bind_hypothesis_catalog(
    arrays: dict[str, np.ndarray],
    definitions: Sequence[str],
    catalog: CatalogTables,
) -> CatalogTables:
    """Consume stored programs and rebind the token embedding in place."""
    joins = token_joins(catalog)
    keys = ("tokens", "lengths", *joins)
    if not all(key in arrays for key in keys):
        return catalog
    old = {key: arrays.pop(key) for key in keys}
    buffers = {**catalog.buffers, **joins}
    programs = catalog_program_rows(
        definitions, writer_catalog()["definition_keys"], len(old["tokens"])
    )
    token_param = "card_encoder.token_embedding.weight"
    weights = arrays[token_param]
    rows, _ = rebind_program_tokens(
        len(weights), old, buffers, catalog.embedding_rows, programs
    )
    arrays[token_param] = rows.weights(weights)
    return replace(
        catalog,
        buffers={key: buffers[key] for key in catalog.buffers},
        embedding_rows=len(rows.sources),
    )


def rebind_keyed_array(
    saved: np.ndarray,
    saved_keys: Sequence[str],
    target_keys: Sequence[str],
    *,
    axis: int = 0,
) -> np.ndarray:
    """Project a keyed axis into `target_keys` order; new keys are zero."""
    rows = np.moveaxis(saved, axis, 0)
    out = np.zeros((len(target_keys), *rows.shape[1:]), dtype=saved.dtype)
    index = {key: i for i, key in enumerate(saved_keys)}
    for dest, key in enumerate(target_keys):
        src = index.get(key)
        if src is not None:
            out[dest] = rows[src]
    return np.moveaxis(out, 0, axis)


def sample_random_prefixes(
    residuals: np.ndarray,
    rng: np.random.Generator,
    *,
    prefixes_per_row: int = 2,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Draw `prefixes_per_row` uniform random partial draws `S subset r` per row.

    Returns `(row_idx, sampled S, unseen U, original R)` with `S + U = r` and `|U| >= 1`.
    """
    n, num_cards = residuals.shape
    total_out = n * prefixes_per_row
    row_idx = np.repeat(np.arange(n, dtype=np.int64), prefixes_per_row)
    sampled = np.zeros((total_out, num_cards), dtype=np.int32)
    unseen = np.zeros((total_out, num_cards), dtype=np.int32)
    r_orig = np.zeros(total_out, dtype=np.float32)

    out_i = 0
    for i in range(n):
        row = residuals[i]
        nz = np.flatnonzero(row)
        expanded = np.repeat(nz, row[nz])
        r = len(expanded)
        for _ in range(prefixes_per_row):
            t = int(rng.integers(r))
            if t > 0:
                perm = rng.permutation(r)
                s_counts = np.bincount(expanded[perm[:t]], minlength=num_cards)
                sampled[out_i] = s_counts
                unseen[out_i] = row - s_counts
            else:
                unseen[out_i] = row
            r_orig[out_i] = float(r)
            out_i += 1
    return row_idx, sampled, unseen, r_orig


@dataclass(frozen=True, slots=True)
class SampledDeckBatch:
    known: np.ndarray
    residual: np.ndarray
    capacities: np.ndarray
    gameplay: list[DeckGameplayContext | None]
    members: np.ndarray  # int32 [batch]


def _sample_games(
    games: list[GameTrajectory],
    rng: np.random.Generator,
    count: int,
    balance_members: bool,
) -> list[GameTrajectory]:
    if not balance_members:
        return [games[i] for i in rng.integers(len(games), size=count)]
    groups: dict[int, list[GameTrajectory]] = {}
    for game in games:
        groups.setdefault(game.member, []).append(game)
    members = [groups[member] for member in sorted(groups)]
    return [
        members[i][rng.integers(len(members[i]))]
        for i in rng.integers(len(members), size=count)
    ]


@dataclass
class DeckHypothesisBuffer:
    """Bounded game-indexed replay buffer over completed closed-decklist games."""

    max_games: int
    games: deque[GameTrajectory] = field(default_factory=deque)
    member_names: tuple[str, ...] = ()

    def append(self, trajectory: GameTrajectory) -> None:
        if not 0 <= trajectory.member < max(1, len(self.member_names)):
            raise ValueError("game member is outside the buffer's member axis")
        self.games.append(trajectory)
        while len(self.games) > self.max_games:
            self.games.popleft()

    @property
    def num_games(self) -> int:
        return len(self.games)

    @property
    def num_roots(self) -> int:
        return sum(len(g.roots) for g in self.games)

    def sample_batch(
        self,
        cards: FormatCards,
        rng: np.random.Generator,
        *,
        batch_size: int,
        trajectory_fraction: float,
        member_masks: np.ndarray | None = None,
        balance_members: bool = False,
    ) -> SampledDeckBatch:
        """Sample a mixed batch of live trajectory roots and uniform deck reveals.

        Sample games before roots so long games do not outweigh short ones.
        Balancing samples represented members uniformly before games in each group.
        """
        if not self.games:
            raise ValueError("cannot sample from an empty deck hypothesis buffer")
        game_list = list(self.games)
        games_with_roots = (
            [g for g in game_list if g.roots] if trajectory_fraction else []
        )

        n_traj = (
            min(batch_size, round(batch_size * trajectory_fraction))
            if games_with_roots
            else 0
        )
        n_unif = batch_size - n_traj
        num_cards = len(cards.keys)

        known_rows: list[np.ndarray] = []
        res_rows: list[np.ndarray] = []
        taken_rows: list[np.ndarray] = []
        ctx_rows: list[DeckGameplayContext | None] = []
        member_rows: list[int] = []

        if n_traj > 0:
            for game in _sample_games(games_with_roots, rng, n_traj, balance_members):
                root = game.roots[int(rng.integers(len(game.roots)))]
                known_rows.append(root.known_main)
                res_rows.append(root.residual_main)
                taken_rows.append(root.known_main + root.known_sideboard)
                ctx_rows.append(root.gameplay)
                member_rows.append(game.member)

        if n_unif > 0:
            pick_games = _sample_games(game_list, rng, n_unif, balance_members)
            pick_seats = rng.integers(2, size=n_unif)
            for game, seat in zip(pick_games, pick_seats, strict=True):
                deck_vec = game.seat_decks[int(seat)]
                nz = np.flatnonzero(deck_vec)
                expanded = np.repeat(nz, deck_vec[nz])
                total = len(expanded)
                k = int(rng.integers(total)) if total > 1 else 0
                if k > 0:
                    chosen = rng.choice(expanded, size=k, replace=False)
                    k_vec = np.bincount(chosen, minlength=num_cards).astype(np.int32)
                else:
                    k_vec = np.zeros(num_cards, dtype=np.int32)
                known_rows.append(k_vec)
                res_rows.append(deck_vec - k_vec)
                taken_rows.append(k_vec)
                ctx_rows.append(None)
                member_rows.append(game.member)

        known_np = np.stack(known_rows)
        res_np = np.stack(res_rows)
        taken_np = np.stack(taken_rows)
        cap_np = completion_capacities(cards, taken_np, res_np.sum(axis=1))
        members = np.asarray(member_rows, dtype=np.int32)
        if member_masks is not None:
            cap_np *= member_masks[members]
        return SampledDeckBatch(known_np, res_np, cap_np, ctx_rows, members)


def save_buffer_npz(buffer: DeckHypothesisBuffer, num_cards: int, path: Path) -> None:
    """Serialize `DeckHypothesisBuffer` portably as uncompressed NumPy arrays (no pickle)."""
    games = list(buffer.games)
    game_keys_json = json.dumps([g.game_key for g in games]).encode("utf-8")
    root_offsets = [0]
    seat_decks = (
        np.stack([np.stack(g.seat_decks) for g in games]).astype(np.int32)
        if games
        else np.zeros((0, 2, num_cards), dtype=np.int32)
    )

    roots: list[DeckTrajectoryRoot] = []
    for g in games:
        roots.extend(g.roots)
        root_offsets.append(len(roots))

    n_roots = len(roots)
    if n_roots:
        viewer_seats = np.asarray([r.viewer_seat for r in roots], dtype=np.int8)
        turns = np.asarray([r.turn for r in roots], dtype=np.int32)
        decision_indices = np.asarray([r.decision_index for r in roots], dtype=np.int32)
        known_main = np.stack([r.known_main for r in roots]).astype(np.int32)
        known_sideboard = np.stack([r.known_sideboard for r in roots]).astype(np.int32)
        residual_main = np.stack([r.residual_main for r in roots]).astype(np.int32)
        board_scalars = np.stack([r.gameplay.board_scalars for r in roots]).astype(
            np.float32
        )
        opp_bf = np.stack([r.gameplay.opp_battlefield_counts for r in roots]).astype(
            np.float32
        )
        opp_gy = np.stack([r.gameplay.opp_graveyard_counts for r in roots]).astype(
            np.float32
        )
        ev_offsets = [0]
        for r in roots:
            ev_offsets.append(ev_offsets[-1] + len(r.gameplay.event_kinds))
        if ev_offsets[-1] > 0:
            ev_kinds = np.concatenate([r.gameplay.event_kinds for r in roots]).astype(
                np.int16
            )
            ev_actors = np.concatenate([r.gameplay.event_actors for r in roots]).astype(
                np.int8
            )
            ev_cards = np.concatenate([r.gameplay.event_cards for r in roots]).astype(
                np.int16
            )
            ev_scalars = np.concatenate(
                [r.gameplay.event_scalars for r in roots]
            ).astype(np.float32)
        else:
            ev_kinds = np.zeros(0, dtype=np.int16)
            ev_actors = np.zeros(0, dtype=np.int8)
            ev_cards = np.zeros(0, dtype=np.int16)
            ev_scalars = np.zeros((0, 3), dtype=np.float32)
    else:
        viewer_seats = np.zeros(0, dtype=np.int8)
        turns = np.zeros(0, dtype=np.int32)
        decision_indices = np.zeros(0, dtype=np.int32)
        known_main = np.zeros((0, num_cards), dtype=np.int32)
        known_sideboard = np.zeros((0, num_cards), dtype=np.int32)
        residual_main = np.zeros((0, num_cards), dtype=np.int32)
        board_scalars = np.zeros((0, BOARD_SCALAR_DIM), dtype=np.float32)
        opp_bf = np.zeros((0, num_cards), dtype=np.float32)
        opp_gy = np.zeros((0, num_cards), dtype=np.float32)
        ev_offsets = [0]
        ev_kinds = np.zeros(0, dtype=np.int16)
        ev_actors = np.zeros(0, dtype=np.int8)
        ev_cards = np.zeros(0, dtype=np.int16)
        ev_scalars = np.zeros((0, 3), dtype=np.float32)

    member_arrays = {}
    if buffer.member_names:
        member_arrays["member_names"] = np.asarray(buffer.member_names)
    if any(g.member for g in games):
        member_arrays["game_members"] = np.asarray(
            [g.member for g in games], dtype=np.int32
        )
    with atomic_output(path) as handle:
        np.savez(
            handle,
            game_keys_utf8=np.frombuffer(game_keys_json, dtype=np.uint8),
            root_offsets=np.asarray(root_offsets, dtype=np.int64),
            seat_decks=seat_decks,
            viewer_seats=viewer_seats,
            turns=turns,
            decision_indices=decision_indices,
            known_main=known_main,
            known_sideboard=known_sideboard,
            residual_main=residual_main,
            board_scalars=board_scalars,
            opp_bf=opp_bf,
            opp_gy=opp_gy,
            ev_offsets=np.asarray(ev_offsets, dtype=np.int64),
            ev_kinds=ev_kinds,
            ev_actors=ev_actors,
            ev_cards=ev_cards,
            ev_scalars=ev_scalars,
            **member_arrays,
        )


def load_buffer_npz(
    path: Path, *, max_games: int, member_names: tuple[str, ...] = ()
) -> DeckHypothesisBuffer:
    """Restore `DeckHypothesisBuffer` from a portable `.npz` archive (no pickle)."""
    with np.load(path, allow_pickle=False) as data:
        game_keys: list[str] = json.loads(
            data["game_keys_utf8"].tobytes().decode("utf-8")
        )
        saved_members = (
            tuple(data["member_names"].tolist()) if "member_names" in data else ()
        )
        if saved_members != member_names:
            raise ValueError("saved deck buffer member names do not match the trainer")
        game_members = (
            data["game_members"]
            if "game_members" in data
            else np.zeros(len(game_keys), dtype=np.int32)
        )
        if (
            game_members.shape != (len(game_keys),)
            or ((game_members < 0) | (game_members >= max(1, len(member_names)))).any()
        ):
            raise ValueError("invalid game members in saved deck buffer")
        root_offsets = data["root_offsets"]
        seat_decks = data["seat_decks"]
        viewer_seats = data["viewer_seats"]
        turns = data["turns"]
        decision_indices = data["decision_indices"]
        known_main = data["known_main"]
        known_sideboard = data["known_sideboard"]
        residual_main = data["residual_main"]
        board_scalars = data["board_scalars"]
        opp_bf = data["opp_bf"]
        opp_gy = data["opp_gy"]
        ev_offsets = data["ev_offsets"]
        ev_kinds = data["ev_kinds"]
        ev_actors = data["ev_actors"]
        ev_cards = data["ev_cards"]
        ev_scalars = data["ev_scalars"]

    trajectories: list[GameTrajectory] = []
    for g_idx, game_key in enumerate(game_keys):
        r_start, r_stop = int(root_offsets[g_idx]), int(root_offsets[g_idx + 1])
        roots: list[DeckTrajectoryRoot] = []
        for r_idx in range(r_start, r_stop):
            e_start, e_stop = int(ev_offsets[r_idx]), int(ev_offsets[r_idx + 1])
            ctx = DeckGameplayContext(
                board_scalars=board_scalars[r_idx].copy(),
                opp_battlefield_counts=opp_bf[r_idx].copy(),
                opp_graveyard_counts=opp_gy[r_idx].copy(),
                event_kinds=ev_kinds[e_start:e_stop].copy(),
                event_actors=ev_actors[e_start:e_stop].copy(),
                event_cards=ev_cards[e_start:e_stop].copy(),
                event_scalars=ev_scalars[e_start:e_stop].copy(),
            )
            seat: Literal[0, 1] = 0 if int(viewer_seats[r_idx]) == 0 else 1
            roots.append(
                DeckTrajectoryRoot(
                    game_key=game_key,
                    viewer_seat=seat,
                    turn=int(turns[r_idx]),
                    decision_index=int(decision_indices[r_idx]),
                    known_main=known_main[r_idx].copy(),
                    known_sideboard=known_sideboard[r_idx].copy(),
                    residual_main=residual_main[r_idx].copy(),
                    gameplay=ctx,
                )
            )
        trajectories.append(
            GameTrajectory(
                game_key=game_key,
                seat_decks=(seat_decks[g_idx, 0].copy(), seat_decks[g_idx, 1].copy()),
                roots=tuple(roots),
                member=int(game_members[g_idx]),
            )
        )
    return DeckHypothesisBuffer(
        max_games=max_games,
        games=deque(trajectories[-max_games:], maxlen=max_games),
        member_names=member_names,
    )
