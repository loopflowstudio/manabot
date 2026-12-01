"""Viewer-safe gameplay context and verified closed-game trajectory extraction.

`DeckGameplayContext` captures strictly viewer-visible board state and public
commitment history at one acting decision. `extract_game_trajectories` replays
completed closed-decklist `GameRecord` entries once, freezing viewer evidence
before reading the opponent's privileged starting decklist as the training label.
`JournalCursor` tracks byte offsets and seen record hashes across `games/*.jsonl`
shards so live self-play ingestion is incremental and resume-safe.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field
import hashlib
from pathlib import Path
from typing import Literal

import numpy as np
from pydantic import Field

from manabot.belief.deck_belief import FormatCards
from manabot.infra.identity import StrictModel
import managym
from managym.enums import ActionEnum, ZoneEnum
from managym.recording import GameInputs, GameRecord

BOARD_SCALAR_DIM = 20
MAX_GAMEPLAY_EVENTS = 64

# Canonical viewer-visible public commitment kinds (index 0 is padding).
EVENT_KINDS: tuple[str, ...] = (
    "pad",
    "play_land",
    "cast_spell",
    "pass_priority",
    "activate_ability",
    "declare_attacker",
    "declare_blocker",
    "discard",
    "mulligan",
)
EVENT_KIND_IDS: dict[str, int] = {kind: i for i, kind in enumerate(EVENT_KINDS)}
NUM_EVENT_KINDS = len(EVENT_KINDS)

_PUBLIC_ACTION_MAP: dict[int, str] = {
    int(ActionEnum.PRIORITY_PLAY_LAND): "play_land",
    int(ActionEnum.PRIORITY_CAST_SPELL): "cast_spell",
    int(ActionEnum.PRIORITY_PASS_PRIORITY): "pass_priority",
    int(ActionEnum.PRIORITY_ACTIVATE_ABILITY): "activate_ability",
    int(ActionEnum.DECLARE_ATTACKER): "declare_attacker",
    int(ActionEnum.DECLARE_BLOCKER): "declare_blocker",
}


@dataclass(frozen=True, slots=True)
class DeckGameplayContext:
    """Immutable, strictly viewer-safe gameplay summary at one acting decision.

    All card references are indices into the scoped format's card axis (`-1` when
    the event references no format card or an off-format token/card).
    """

    board_scalars: np.ndarray  # float32 [BOARD_SCALAR_DIM]
    opp_battlefield_counts: np.ndarray  # float32 [C]
    opp_graveyard_counts: np.ndarray  # float32 [C]
    event_kinds: np.ndarray  # int16 [T], T <= MAX_GAMEPLAY_EVENTS
    event_actors: np.ndarray  # int8 [T], 0 = viewer, 1 = opponent
    event_cards: np.ndarray  # int16 [T], format index or -1
    event_scalars: (
        np.ndarray
    )  # float32 [T, 3]: (turn/15, phase/4, opp_untapped_lands/10)

    def __post_init__(self) -> None:
        if self.board_scalars.shape != (BOARD_SCALAR_DIM,):
            raise ValueError(
                f"board_scalars must have shape ({BOARD_SCALAR_DIM},), got {self.board_scalars.shape}"
            )
        length = len(self.event_kinds)
        if length > MAX_GAMEPLAY_EVENTS:
            raise ValueError(
                f"gameplay events exceed limit {MAX_GAMEPLAY_EVENTS}: {length}"
            )
        if (
            self.event_actors.shape != (length,)
            or self.event_cards.shape != (length,)
            or self.event_scalars.shape != (length, 3)
        ):
            raise ValueError("gameplay event arrays must share length")
        for arr in (
            self.board_scalars,
            self.opp_battlefield_counts,
            self.opp_graveyard_counts,
            self.event_kinds,
            self.event_actors,
            self.event_cards,
            self.event_scalars,
        ):
            arr.flags.writeable = False

    @property
    def digest(self) -> str:
        hasher = hashlib.sha256()
        for arr in (
            self.board_scalars,
            self.opp_battlefield_counts,
            self.opp_graveyard_counts,
            self.event_kinds,
            self.event_actors,
            self.event_cards,
            self.event_scalars,
        ):
            hasher.update(np.ascontiguousarray(arr).tobytes())
            hasher.update(b"|")
        return hasher.hexdigest()


@dataclass(frozen=True, slots=True)
class DeckTrajectoryRoot:
    """One viewer-safe decision paired with its privileged opponent residual deck."""

    game_key: str
    viewer_seat: Literal[0, 1]
    turn: int
    decision_index: int
    known_main: np.ndarray  # int32 [C]
    known_sideboard: np.ndarray  # int32 [C]
    residual_main: np.ndarray  # int32 [C]
    gameplay: DeckGameplayContext


@dataclass(frozen=True, slots=True)
class GameTrajectory:
    """Extracted training labels from one completed closed-decklist game."""

    game_key: str
    seat_decks: tuple[np.ndarray, np.ndarray]  # int32 [C] main-deck counts per seat
    roots: tuple[DeckTrajectoryRoot, ...]


def _count_permanents(
    permanents: Sequence[object],
) -> tuple[int, int, int, int]:
    """Return (lands, untapped_lands, creatures, attacking_creatures)."""
    lands = untapped_lands = creatures = attacking = 0
    for perm in permanents:
        chars = getattr(perm, "characteristics", None)
        types = getattr(chars, "card_types", None) if chars is not None else None
        if types is not None:
            if types.is_land:
                lands += 1
                if not getattr(perm, "tapped", False):
                    untapped_lands += 1
            if types.is_creature:
                creatures += 1
                if getattr(perm, "attacking", False):
                    attacking += 1
    return lands, untapped_lands, creatures, attacking


def extract_board_features(
    obs: managym.Observation,
    name_to_idx: Mapping[str, int],
    num_cards: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """Extract strictly viewer-safe board scalars and opponent public zone counts.

    Returns (board_scalars [20], opp_battlefield [C], opp_graveyard [C], opp_untapped_lands).
    """
    opp_lands, opp_untapped, opp_creatures, opp_attacking = _count_permanents(
        obs.opponent_permanents
    )
    agent_lands, _, agent_creatures, _ = _count_permanents(obs.agent_permanents)
    turn = int(obs.turn.turn_number)
    opp_turns = max(1, (turn + 1) // 2)
    opp_zones = obs.opponent.zone_counts
    agent_zones = obs.agent.zone_counts
    scalars = np.array(
        [
            turn / 15.0,
            float(int(obs.turn.phase)) / 4.0,
            float(int(obs.turn.step)) / 12.0,
            1.0 if obs.agent.is_active else 0.0,
            float(obs.agent.life) / 20.0,
            float(obs.opponent.life) / 20.0,
            float(obs.agent.life - obs.opponent.life) / 20.0,
            float(opp_zones[int(ZoneEnum.HAND)]) / 7.0,
            float(opp_zones[int(ZoneEnum.LIBRARY)]) / 40.0,
            float(opp_zones[int(ZoneEnum.BATTLEFIELD)]) / 15.0,
            float(opp_zones[int(ZoneEnum.GRAVEYARD)]) / 15.0,
            float(opp_zones[int(ZoneEnum.EXILE)]) / 10.0,
            float(agent_zones[int(ZoneEnum.HAND)]) / 7.0,
            opp_lands / 10.0,
            opp_untapped / 10.0,
            opp_creatures / 10.0,
            opp_attacking / 5.0,
            agent_lands / 10.0,
            agent_creatures / 10.0,
            opp_lands / float(opp_turns),
        ],
        dtype=np.float32,
    )
    opp_bf = np.zeros(num_cards, dtype=np.float32)
    for perm in obs.opponent_permanents:
        if getattr(perm, "face_down", False) or getattr(perm, "is_token", False):
            continue
        chars = getattr(perm, "characteristics", None)
        name = getattr(chars, "name", None) if chars is not None else None
        if isinstance(name, str) and name in name_to_idx:
            opp_bf[name_to_idx[name]] += 1.0

    opp_gy = np.zeros(num_cards, dtype=np.float32)
    gy_zone = int(ZoneEnum.GRAVEYARD)
    for card in obs.opponent_cards:
        if int(getattr(card, "zone", -1)) != gy_zone:
            continue
        name = getattr(card, "name", None)
        if not isinstance(name, str):
            chars = getattr(card, "characteristics", None)
            name = getattr(chars, "name", None) if chars is not None else None
        if isinstance(name, str) and name in name_to_idx:
            opp_gy[name_to_idx[name]] += 1.0

    return scalars, opp_bf, opp_gy, opp_untapped


def _public_card_from_action(
    obs: managym.Observation, action_index: int, kind: str
) -> str | None:
    """Resolve the publicly visible card name committed by `action_index`.

    Only called for actions whose card identity becomes public upon commitment
    (playing a land, casting a spell, activating/attacking/blocking with a
    face-up permanent). Never inspects unchosen offers.
    """
    if kind == "pass_priority":
        return None
    actions = obs.action_space.actions
    if not 0 <= action_index < len(actions):
        return None
    action = actions[action_index]
    focus = getattr(action, "focus", ())
    if not focus:
        return None
    target_id = int(focus[0])
    for perm in (*obs.agent_permanents, *obs.opponent_permanents):
        if (
            int(getattr(perm, "id", -1)) == target_id
            or int(getattr(perm, "object_id", -1)) == target_id
        ):
            if getattr(perm, "face_down", False):
                return None
            chars = getattr(perm, "characteristics", None)
            name = getattr(chars, "name", None) if chars is not None else None
            return name if isinstance(name, str) else None
    for card in (*obs.agent_cards, *obs.opponent_cards):
        if (
            int(getattr(card, "id", -1)) == target_id
            or int(getattr(card, "object_id", -1)) == target_id
        ):
            name = getattr(card, "name", None)
            if isinstance(name, str):
                return name
            chars = getattr(card, "characteristics", None)
            cname = getattr(chars, "name", None) if chars is not None else None
            return cname if isinstance(cname, str) else None
    return None


@dataclass(slots=True)
class PublicEventLog:
    """Rolling viewer-safe public event timeline for both seats during a game."""

    name_to_idx: Mapping[str, int]
    num_cards: int
    kinds: list[int] = field(default_factory=list)
    actors: list[int] = field(default_factory=list)  # native seat 0 or 1
    cards: list[int] = field(default_factory=list)
    turns: list[float] = field(default_factory=list)
    phases: list[float] = field(default_factory=list)
    # Untapped lands of each seat when the event committed: (seat0, seat1)
    untapped: list[tuple[float, float]] = field(default_factory=list)

    def record_action(self, obs: managym.Observation, action_index: int) -> None:
        """Append one committed action if it is a publicly observable game event."""
        actions = obs.action_space.actions
        if not 0 <= action_index < len(actions):
            return
        act_type = int(actions[action_index].action_type)
        kind_name = _PUBLIC_ACTION_MAP.get(act_type)
        if kind_name is None:
            return
        acting = int(obs.agent.player_index)
        card_name = _public_card_from_action(obs, action_index, kind_name)
        card_idx = self.name_to_idx.get(card_name, -1) if card_name is not None else -1
        _, agent_untapped, _, _ = _count_permanents(obs.agent_permanents)
        _, opp_untapped, _, _ = _count_permanents(obs.opponent_permanents)
        seat_untapped = (
            (agent_untapped / 10.0, opp_untapped / 10.0)
            if acting == 0
            else (opp_untapped / 10.0, agent_untapped / 10.0)
        )
        self.kinds.append(EVENT_KIND_IDS[kind_name])
        self.actors.append(acting)
        self.cards.append(card_idx)
        self.turns.append(float(obs.turn.turn_number) / 15.0)
        self.phases.append(float(int(obs.turn.phase)) / 4.0)
        self.untapped.append(seat_untapped)

    def snapshot(self, obs: managym.Observation, *, viewer: int) -> DeckGameplayContext:
        """Build an immutable viewer-relative `DeckGameplayContext` from `obs`."""
        scalars, opp_bf, opp_gy, _ = extract_board_features(
            obs, self.name_to_idx, self.num_cards
        )
        start = max(0, len(self.kinds) - MAX_GAMEPLAY_EVENTS)
        opp = 1 - viewer
        kinds = np.asarray(self.kinds[start:], dtype=np.int16)
        actors = np.asarray(
            [0 if actor == viewer else 1 for actor in self.actors[start:]],
            dtype=np.int8,
        )
        cards = np.asarray(self.cards[start:], dtype=np.int16)
        event_scalars = (
            np.asarray(
                [
                    (t, p, u[opp])
                    for t, p, u in zip(
                        self.turns[start:],
                        self.phases[start:],
                        self.untapped[start:],
                        strict=True,
                    )
                ],
                dtype=np.float32,
            )
            if len(kinds)
            else np.zeros((0, 3), dtype=np.float32)
        )
        return DeckGameplayContext(
            board_scalars=scalars,
            opp_battlefield_counts=opp_bf,
            opp_graveyard_counts=opp_gy,
            event_kinds=kinds,
            event_actors=actors,
            event_cards=cards,
            event_scalars=event_scalars,
        )


def _select_stratified_roots(
    candidates: Sequence[DeckTrajectoryRoot],
    max_roots: int,
    rng: np.random.Generator,
) -> list[DeckTrajectoryRoot]:
    """Keep diverse reveal counts and behavioral transitions within a seat's game."""
    if len(candidates) <= max_roots:
        return list(candidates)
    # Partition into distinct reveal-count milestones vs behavioral (same-known) states.
    seen_known: set[int] = set()
    milestones: list[int] = []
    behavioral: list[int] = []
    for i, root in enumerate(candidates):
        k = int(root.known_main.sum())
        if k not in seen_known:
            seen_known.add(k)
            milestones.append(i)
        else:
            behavioral.append(i)
    n_milestones = min(len(milestones), max(1, (max_roots * 2) // 3))
    chosen: list[int] = []
    if milestones:
        if len(milestones) <= n_milestones:
            chosen.extend(milestones)
        else:
            pick = np.linspace(0, len(milestones) - 1, n_milestones).round().astype(int)
            chosen.extend(milestones[int(j)] for j in pick)
    rem = max_roots - len(chosen)
    if rem > 0 and behavioral:
        take = rng.choice(behavioral, size=min(rem, len(behavioral)), replace=False)
        chosen.extend(int(i) for i in take)
    chosen.sort()
    return [candidates[i] for i in chosen]


class InvalidClosedGame(ValueError):
    """The journal entry cannot supply a completed closed trajectory."""


def replay_closed_game(
    game: GameInputs,
    *,
    skip_trivial: bool,
    decision_memory: bool = False,
    decision_memory_include_own: bool = False,
) -> Iterator[tuple[int, managym.Env, managym.Observation, int]]:
    """Yield each pre-action position. The borrowed Env advances on iteration."""
    if (
        game.end is None
        or game.end.status != "complete"
        or len(game.players) != 2
        or game.interventions
        or any(p.disclosure != "closed" for p in game.players)
        or any(not isinstance(action, int) for action in game.actions)
    ):
        raise InvalidClosedGame("expected a completed, unmodified closed-decklist game")

    if not game.actions:
        raise InvalidClosedGame("completed game has no actions")
    env = managym.Env(
        seed=game.seed,
        skip_trivial=skip_trivial,
        decision_memory=decision_memory,
        decision_memory_include_own=decision_memory_include_own,
    )
    try:
        obs, _ = env.reset(game.setup())
    except managym.AgentError as error:
        raise InvalidClosedGame("could not reset recorded game") from error
    for decision_index, action in enumerate(game.actions):
        assert isinstance(action, int)
        yield decision_index, env, obs, action
        try:
            obs, _, done, truncated, _ = env.step(action)
        except (managym.AgentError, IndexError, OverflowError) as error:
            raise InvalidClosedGame(
                f"could not replay decision {decision_index}"
            ) from error
        if truncated or done:
            if (
                done
                and not truncated
                and decision_index + 1 == len(game.actions)
                and env.winner_index() == game.end.winner
            ):
                return
            break
    raise InvalidClosedGame("actions did not reproduce the recorded end")


def extract_game_trajectory(
    game: GameInputs,
    cards: FormatCards,
    *,
    game_key: str,
    roots_per_seat: int = 8,
    skip_trivial: bool = True,
    rng: np.random.Generator | None = None,
) -> GameTrajectory | None:
    """Replay one completed closed-decklist game and extract viewer-safe roots.

    Returns ``None`` for incomplete, open-decklist, failed, intervened, or
    off-format games. Viewer evidence is frozen at each pre-action decision before
    reading the opponent's true starting decklist as the supervised residual.
    """
    if len(game.players) != 2:
        return None
    name_to_idx = {name: i for i, name in enumerate(cards.names)}
    num_cards = len(cards.names)

    # Verify both starting main decks fit the scoped format before replaying.
    seat_decks_list: list[np.ndarray] = []
    for player in game.players:
        vec = np.zeros(num_cards, dtype=np.int32)
        for name, count in player.decklist.items():
            if name not in name_to_idx:
                return None
            vec[name_to_idx[name]] = int(count)
        seat_decks_list.append(vec)
    seat_decks = (seat_decks_list[0], seat_decks_list[1])

    log = PublicEventLog(name_to_idx=name_to_idx, num_cards=num_cards)
    by_seat: tuple[list[DeckTrajectoryRoot], list[DeckTrajectoryRoot]] = ([], [])

    try:
        for decision_idx, env, obs, action in replay_closed_game(
            game, skip_trivial=skip_trivial
        ):
            viewer = 0 if obs.agent.player_index == 0 else 1
            opp = 1 - viewer
            known = env.known_decklist(viewer)
            hidden_slots = env.hidden_slot_classes(viewer)

            # Freeze viewer-safe inputs strictly before reading opponent's true deck.
            if not hidden_slots:
                known_main = cards.counts(known.known_main).astype(np.int32)
                known_side = cards.counts(known.known_sideboard).astype(np.int32)
                residual = seat_decks[opp] - known_main
                if (residual >= 0).all() and int(residual.sum()) > 0:
                    context = log.snapshot(obs, viewer=viewer)
                    by_seat[viewer].append(
                        DeckTrajectoryRoot(
                            game_key=game_key,
                            viewer_seat=viewer,
                            turn=int(obs.turn.turn_number),
                            decision_index=decision_idx,
                            known_main=known_main,
                            known_sideboard=known_side,
                            residual_main=residual,
                            gameplay=context,
                        )
                    )

            log.record_action(obs, action)
    except (InvalidClosedGame, managym.AgentError):
        return None

    local_rng = (
        rng
        if rng is not None
        else np.random.default_rng(
            int.from_bytes(hashlib.sha256(game_key.encode()).digest()[:8], "little")
        )
    )
    selected: list[DeckTrajectoryRoot] = []
    for seat in (0, 1):
        selected.extend(
            _select_stratified_roots(by_seat[seat], roots_per_seat, local_rng)
        )
    return GameTrajectory(
        game_key=game_key,
        seat_decks=seat_decks,
        roots=tuple(selected),
    )


class JournalCursor(StrictModel):
    """Resume-safe byte offsets and deduplicated game keys across `games/*.jsonl`."""

    offsets: dict[str, int] = Field(default_factory=dict)
    seen_keys: list[str] = Field(default_factory=list)
    max_seen_keys: int = Field(default=65_536, ge=1)

    def read_new_games(
        self,
        games_dir: Path,
        *,
        max_games: int | None = None,
    ) -> tuple["JournalCursor", list[tuple[str, GameInputs, bool]]]:
        """Read newly appended complete closed games from `games_dir/*.jsonl`.

        Returns ``(next_cursor, [(game_key, game_inputs, skip_trivial), ...])``.
        Incomplete trailing lines are left unread until flushed.
        """
        if not games_dir.is_dir():
            return self, []
        offsets = dict(self.offsets)
        seen_list = list(self.seen_keys)
        seen_set = set(seen_list)
        collected: list[tuple[str, GameInputs, bool]] = []

        paths = {path.name: path for path in sorted(games_dir.glob("*.jsonl"))}
        for name in paths:
            offsets.setdefault(name, 0)
        # On resume, consume any backlog before the new collector's shard.
        for rel in offsets:
            if max_games is not None and len(collected) >= max_games:
                break
            if rel not in paths:
                continue
            path = paths[rel]
            pos = offsets[rel]
            size = path.stat().st_size
            if size < pos:
                pos = 0
            if size == pos:
                continue
            with path.open("rb") as handle:
                handle.seek(pos)
                while True:
                    if max_games is not None and len(collected) >= max_games:
                        break
                    line_start = handle.tell()
                    raw = handle.readline()
                    if not raw or not raw.endswith(b"\n"):
                        handle.seek(line_start)
                        break
                    pos = handle.tell()
                    if not raw.strip():
                        continue
                    try:
                        record = GameRecord.model_validate_json(raw)
                    except Exception:
                        continue
                    rec_hash = hashlib.sha256(raw).hexdigest()[:16]
                    for idx, game in enumerate(record.games):
                        if (
                            game.end is None
                            or game.end.status != "complete"
                            or any(p.disclosure != "closed" for p in game.players)
                        ):
                            continue
                        key = f"{rec_hash}:{idx}"
                        if key in seen_set:
                            continue
                        seen_set.add(key)
                        seen_list.append(key)
                        collected.append((key, game, record.skip_trivial))
            offsets[rel] = pos

        if len(seen_list) > self.max_seen_keys:
            seen_list = seen_list[-self.max_seen_keys :]
        return (
            JournalCursor(
                offsets=offsets,
                seen_keys=seen_list,
                max_seen_keys=self.max_seen_keys,
            ),
            collected,
        )
