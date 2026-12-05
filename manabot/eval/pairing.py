"""Paired deals: one deal's leg schedule, its replay settlement and its Etude result.

A pairing seats a candidate and an opponent, each a checkpoint or a code
player, on one deal and plays its four cross legs, or all eight with mirrors,
or the subset `leg_indices` names.
`pairing_legs` schedules the legs. `manabot.eval.vector` plays them and writes
each game's `LegContext` into its record. `settle_leg` replays that in-memory
record once, checking it, capturing its cards and counting play. Then
`pairing_result` turns the deal's settled legs into the one Etude `Result`
every entry point returns.
"""

from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Literal

from etude.eval.records import CheckpointPlayer, Code, Match
from etude.eval.result import Result, Row, Value

from manabot.env.decision_settings import DecisionSettings
from manabot.eval.agents import (
    CheckpointInputs,
    CheckpointReader,
    blank_decision_memory,
    code_seat,
    read_checkpoint_inputs,
    seat_kind,
)
from manabot.eval.behaviour import Play, PlayCounts, checkpoint_counts
from manabot.eval.card_metrics import game_card_tables
from manabot.infra.config import MatchConfig
from manabot.infra.identity import canonical_sha256
from manabot.policy.inference import InferenceExecution
from manabot.scene.rows import SceneSpace
from manabot.sim.card_evidence import (
    EvidenceRef,
    GameEvidence,
    GameTrace,
    LegContext,
    encode_evidence,
    game_evidence,
)
from manabot.sim.matchup import AuthoredMatchup, DeckMatchup
from manabot.sim.registration import EvalPrecision, require_open_decklists
from manabot.sim.replay import ReplayReceipt, verify_record
from manabot.sim.search.local_update_receipt import LocalSearchConfig
from managym.recording import GameRecord, atomic_private_json
from managym.statistics import Reduction

PARTICIPANTS = ("candidate", "opponent")
PLAYER_SEED_DERIVATION = "pairing-deal-role-v1"


@dataclass(frozen=True)
class PairingSpec:
    """Arena parameters for one paired-deal match."""

    matchup: AuthoredMatchup | DeckMatchup
    deal: int
    matchup_mode: Literal["cross", "all"]
    game_seconds: float
    arena: str
    precision: EvalPrecision = "float32"
    max_commands: int = 10_000
    bootstrap_seed: int = 6510
    keep_game_logs: bool = False
    # A subset of the mode's legs to play; None plays every leg.
    leg_indices: tuple[int, ...] | None = None

    def __post_init__(self) -> None:
        if self.leg_indices is not None:
            mode = range(4 if self.matchup_mode == "cross" else 8)
            if not self.leg_indices or any(i not in mode for i in self.leg_indices):
                raise ValueError("leg_indices must name legs of the matchup mode")
            if sorted(set(self.leg_indices)) != list(self.leg_indices):
                raise ValueError("leg_indices must be distinct and ascending")

    @property
    def leg_numbers(self) -> tuple[int, ...]:
        """The leg indices this deal plays, ascending."""
        if self.leg_indices is not None:
            return self.leg_indices
        return tuple(range(4 if self.matchup_mode == "cross" else 8))

    @property
    def legs(self) -> int:
        return len(self.leg_numbers)


@dataclass(frozen=True)
class Leg:
    """One game of a deal: who sits where, with which deck, under which seeds."""

    deal: int
    index: int
    seat_players: tuple[str, str]
    seat_decks: tuple[str, str]
    setup: MatchConfig
    player_seeds: Mapping[str, int]
    game: str


def derive_player_seed(spec: PairingSpec, participant: str) -> int:
    """A participant's sampling seed for the deal, from its role alone.

    Neither player's bytes nor precision enter, so an opponent plays the same
    random stream against every candidate on a deal.
    """
    identity = canonical_sha256(
        {
            "derivation": PLAYER_SEED_DERIVATION,
            "arena": spec.arena,
            "content_suite": spec.matchup.content_suite,
            "deal": spec.deal,
            "participant": participant,
        }
    )
    return int(identity[:16], 16)


def admit_pairing(
    match: Match,
    spec: PairingSpec,
    *,
    read: CheckpointReader = read_checkpoint_inputs,
) -> dict[str, CheckpointInputs]:
    """Validate both seats before any game starts; return each checkpoint's inputs."""
    # An indexed Etude match is one deal. A legacy multi-game match declares legs.
    expected_games = spec.legs if match.index is None else 1
    if match.games != expected_games or len(match.players) != 2:
        raise ValueError("a pairing requires two players and every declared leg")
    setup = spec.matchup.match()
    require_open_decklists(
        setup.decklists,
        {
            name: seat_kind(player)
            for name, player in zip(PARTICIPANTS, match.players, strict=True)
        },
    )
    inputs: dict[str, CheckpointInputs] = {}
    for name, player in zip(PARTICIPANTS, match.players, strict=True):
        if isinstance(player, Code):
            code_seat(player)
            continue
        if not isinstance(player, CheckpointPlayer):
            raise ValueError("a pairing seats checkpoints and code players")
        checkpoint = read(player.checkpoint)
        checkpoint.admit(setup, allow_deck_repetition=True)
        scene = isinstance(checkpoint.space, SceneSpace)
        blank = blank_decision_memory(player)
        if blank and scene:
            raise ValueError("Scene does not support decision-memory ablation")
        if "local_update" in player.config:
            if scene:
                raise ValueError("Search does not support Scene checkpoints.")
            if blank:
                raise ValueError("local-update seats cannot blank decision memory")
            search = LocalSearchConfig.model_validate(player.config["local_update"])
            if (
                search.sampling != "physical_deal"
                or search.rollout_evidence != "compact"
            ):
                raise ValueError(
                    "pooled local update requires sampling='physical_deal' "
                    "and compact rollout evidence"
                )
        inputs[name] = checkpoint
    return inputs


def seat_mana(
    setup: MatchConfig,
    seat_players: tuple[str, str],
    settings: Mapping[str, DecisionSettings],
) -> MatchConfig:
    """Give each seat its player's trained mana settings, defaults for code seats."""
    seats = [settings.get(player, DecisionSettings()) for player in seat_players]
    return setup.model_copy(
        update={
            "hero": seat_players[0],
            "villain": seat_players[1],
            "mana_payment": tuple(seat.mana_payment for seat in seats),
            "mana_floats": tuple(seat.mana_floats for seat in seats),
        }
    )


def pairing_legs(
    match: Match,
    spec: PairingSpec,
    settings: Mapping[str, DecisionSettings] | None = None,
) -> tuple[Leg, ...]:
    """Schedule the deal: the candidate is on the play in even legs."""
    seeds = {name: derive_player_seed(spec, name) for name in PARTICIPANTS}
    legs = []
    for index in spec.leg_numbers:
        seat_players = PARTICIPANTS if index % 2 == 0 else PARTICIPANTS[::-1]
        legs.append(
            Leg(
                deal=spec.deal,
                index=index,
                seat_players=seat_players,
                seat_decks=spec.matchup.decks(index),
                setup=seat_mana(
                    spec.matchup.match(index), seat_players, settings or {}
                ),
                player_seeds=seeds,
                game=f"{spec.arena}:{match.key}:{spec.deal}:{index}",
            )
        )
    return tuple(legs)


def leg_directory(match: Match, spec: PairingSpec, output_dir: Path) -> Path:
    """Where a deal's retained game records go."""
    return output_dir / "arena" / match.key / "failures"


# ---- Settlement --------------------------------------------------------------


@dataclass(frozen=True)
class SettledLeg:
    """A finished leg after its verifying replay."""

    leg: Leg
    context: LegContext
    receipt: ReplayReceipt
    # Native-seat play counts of a complete, verified game; None otherwise.
    counts: tuple[PlayCounts, PlayCounts] | None
    evidence: GameEvidence
    blob: bytes
    ref: EvidenceRef

    @property
    def valid(self) -> bool:
        context = self.context
        return (
            context.failure is None
            and context.terminated
            and not context.truncated
            and self.receipt.passed
        )

    @property
    def score(self) -> float | None:
        """The candidate's score: 1 win, 0.5 draw, 0 loss; None when invalid."""
        if not self.valid:
            return None
        winner = self.context.winner
        if winner is None:
            return 0.5
        return float(self.leg.seat_players[winner] == PARTICIPANTS[0])

    @property
    def failure(self) -> str | None:
        if self.context.failure is not None:
            return self.context.failure
        if not self.receipt.passed:
            return "replay_failed"
        if self.context.truncated:
            return "truncated"
        return None if self.context.terminated else "execution_outcome_unknown"


def settle_leg(
    leg: Leg, record: GameRecord, *, retain: Path | None = None, keep: bool = False
) -> SettledLeg:
    """Replay one finished game's record once and bind its card evidence.

    With `retain`, an invalid leg's record (every record under `keep`) is
    written there for diagnosis.
    """
    trace = GameTrace(data=record.model_dump(mode="json", by_alias=True))
    context = trace.context
    if context.match_id != leg.game:
        raise ValueError("record context names another game")
    reduction = Reduction((Play(),))
    receipt, cards = verify_record(
        record, failed=context.failure is not None, reduction=reduction
    )
    rows = reduction.rows[0]
    counts = (rows[0], rows[1]) if reduction.error is None and len(rows) == 2 else None
    evidence = game_evidence(trace, receipt, cards)
    blob, ref = encode_evidence(evidence)
    settled = SettledLeg(leg, context, receipt, counts, evidence, blob, ref)
    if retain is not None and (keep or not settled.valid):
        atomic_private_json(retain / f"{leg.deal}.{leg.index}.jsonl", trace.data)
    return settled


# ---- Result ------------------------------------------------------------------


def pairing_result(
    match: Match,
    spec: PairingSpec,
    settled: Sequence[SettledLeg],
    inference: Mapping[str, InferenceExecution] | None = None,
) -> Result:
    """The deal's `plays`, `behaviour` and card tables, and one blob per leg.

    Etude's `seat` is the participant; `game_seat` is its native seat (0 is on
    the play). `deck` is the deck the row's participant played. Behaviour rows
    describe the candidate against a code opponent in valid legs. Missing legs
    raise so Etude records the match as failed and plays it again on resume.
    """
    legs = sorted(settled, key=lambda item: item.leg.index)
    if tuple(item.leg.index for item in legs) != spec.leg_numbers:
        raise ValueError("pairing deal incomplete; every leg must settle")
    behaviour_wanted = isinstance(match.players[1], Code)
    plays: list[Row] = []
    behaviour: list[Row] = []
    tables: dict[str, list[Row]] = {}
    for item in legs:
        leg = item.leg
        score = item.score
        for seat, participant_name in enumerate(PARTICIPANTS):
            game_seat = leg.seat_players.index(participant_name)
            deck, opponent_deck = (
                leg.seat_decks[game_seat],
                leg.seat_decks[1 - game_seat],
            )
            participant: dict[str, Value] = {
                "seat": seat,
                "game": leg.index,
                "deck": deck,
                "opponent_deck": opponent_deck,
                "matchup": f"{deck} v {opponent_deck}",
                "game_seat": game_seat,
                "on_play": game_seat == 0,
                "decklists": spec.matchup.decklists,
            }
            plays.append(
                {
                    **participant,
                    "score": score if seat == 0 or score is None else 1.0 - score,
                    "valid": item.valid,
                    "failure": item.failure,
                }
            )
            if seat == 0 and behaviour_wanted and item.valid and item.counts:
                behaviour.append(
                    {**checkpoint_counts(item.counts, game_seat), **participant}
                )
        for name, rows in game_card_tables(
            item.ref, item.evidence, PARTICIPANTS
        ).items():
            tables.setdefault(name, []).extend(rows)
    tables["plays"] = plays
    if behaviour:
        tables["behaviour"] = behaviour
    execution = (
        {"inference": {seat: asdict(profile) for seat, profile in inference.items()}}
        if inference
        else {}
    )
    return Result(
        tables=tables, blobs=[item.blob for item in legs], execution=execution
    )
