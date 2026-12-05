"""Replay-verified card evidence for one evaluated game, and its wire format.

`LegContext` is what the evaluation runner knew about a leg. The runner writes
it once to `record.context["evaluation"]` before the record is digested, and
every reader of a stored game reads it through this model. `GameEvidence` is a
gzipped blob of Etude's match: the game's record, its replay receipt and the
cards the replay captured. No metric reduction happens here.
"""

from __future__ import annotations

import gzip
from hashlib import sha256
from pathlib import Path
from typing import Literal

from etude.storage import DirectoryStorage
from pydantic import BaseModel, ConfigDict, JsonValue, model_validator

from manabot.infra.config import MatchConfig
from manabot.infra.identity import StrictModel, canonical_json, canonical_sha256
from manabot.sim.replay import ReplayReceipt, replay_game
from managym.card_capture import CapturedCards, Seat
from managym.recording import GameRecord
from managym.statistics import Reduction

CAPTURE_VERSION = 1
RECORD_SCHEMA = "managym-game-v1"

type Outcome = Literal[
    "win_loss", "draw", "crash", "timeout", "truncated", "replay_failed"
]


class LegContext(BaseModel):
    """The evaluation runner's facts about one leg, stored in its record.

    Keys keep the spelling stored blobs already use. Reading ignores keys a
    wider, older context carried. `winner` and `terminated` are never written
    into a record's context; the record's ending supplies them on read
    (`GameTrace.context`). Retained pre-record traces carry them inline.
    """

    model_config = ConfigDict(extra="ignore", frozen=True)

    match_id: str
    deal_seed: int
    leg: int
    seat_players: tuple[str, str]
    seat_decks: tuple[str, str] = ("mirror", "mirror")
    match_hypers: dict[str, JsonValue]
    observation_hypers: dict[str, JsonValue] | None = None
    runtime_identities: dict[str, JsonValue] | None = None
    player_seeds: dict[str, int] | None = None
    execution_limits: dict[str, float] | None = None
    execution_seconds: float | None = None
    failure: str | None = None
    failed_player_id: str | None = None
    error_class: str | None = None
    failure_trace: str | None = None
    truncated: bool = False
    termination_reason: str | None = None
    policy_action_cutoff: dict[str, JsonValue] | None = None
    winner: Seat | None = None
    terminated: bool = False

    def stored(self) -> dict[str, JsonValue]:
        """The JSON written to `record.context["evaluation"]`."""
        return self.model_dump(
            mode="json", exclude={"winner", "terminated"}, exclude_none=True
        )

    @property
    def outcome(self) -> Outcome:
        """The leg's outcome before replay; `replay_failed` is the replay's to set."""
        if self.termination_reason == "timeout":
            return "timeout"
        if self.failure:
            return "crash"
        if self.truncated:
            return "truncated"
        return "win_loss" if self.winner is not None else "draw"


def recorded_context(record: GameRecord) -> LegContext:
    """Read a record's runner context, taking its outcome from the record's ending.

    A runner failure voids the result even after a terminal step. An ending
    with uncommitted actions and no recorded failure is an unknown outcome.
    """
    stored = LegContext.model_validate(record.context["evaluation"])
    (game,) = record.games
    end = game.end
    terminated = stored.failure is None and end is not None and end.status == "complete"
    failure = stored.failure
    committed = len(game.actions) if game.committed is None else game.committed
    if committed < len(game.actions) and failure is None:
        failure = (
            f"{record.error_class}: {record.error}"
            if record.error_class is not None
            else "execution_outcome_unknown"
        )
    return stored.model_copy(
        update={
            "terminated": terminated,
            "winner": end.winner if terminated and end is not None else None,
            "failure": failure,
        }
    )


class GameTrace(StrictModel):
    """A stored game: a `GameRecord`, or a retained pre-record Command trace."""

    data: dict[str, JsonValue]

    @property
    def is_record(self) -> bool:
        return self.data.get("schema") == RECORD_SCHEMA

    @property
    def context(self) -> LegContext:
        if self.is_record:
            return recorded_context(GameRecord.model_validate(self.data))
        return LegContext.model_validate(self.data)

    @property
    def sha256(self) -> str | None:
        if self.is_record:
            return GameRecord.model_validate(self.data).sha256
        value = self.data.get("game_trace_sha256")
        if value is not None and not isinstance(value, str):
            raise ValueError("invalid trace digest")
        return value


class GameEvidence(StrictModel):
    version: Literal[1] = 1
    # Frozen v1 envelope tag; counting rules are owned by eval.card_metrics.
    metric_version: Literal["gih-copies-v1"] = "gih-copies-v1"
    game: str
    deal: int
    leg: int
    seat_players: tuple[str, str]
    seat_decks: tuple[str, str]
    setup: MatchConfig
    winner: Seat | None
    outcome: Outcome
    trace: GameTrace
    trace_sha256: str
    replay: dict[str, int | bool]
    replay_sha256: str
    cards: CapturedCards

    @model_validator(mode="after")
    def bound(self) -> GameEvidence:
        context = self.trace.context
        digest = self.trace.sha256
        unsigned = dict(self.trace.data)
        unsigned.pop("game_trace_sha256", None)
        if digest != self.trace_sha256 or (
            not self.trace.is_record and canonical_sha256(unsigned) != digest
        ):
            raise ValueError("trace digest mismatch")
        if canonical_sha256(self.replay) != self.replay_sha256:
            raise ValueError("replay receipt digest mismatch")
        runtime = context.runtime_identities
        if (
            runtime is None
            or runtime.get("content_digest") != self.cards.capture.content_digest
        ):
            raise ValueError("captured content differs from retained runtime")
        if (
            self.game != context.match_id
            or self.deal != context.deal_seed
            or self.leg != context.leg
            or self.seat_players != context.seat_players
            or self.winner != context.winner
            or self.setup != MatchConfig.model_validate(context.match_hypers)
        ):
            raise ValueError("evidence differs from trace")
        if self.seat_decks != context.seat_decks:
            raise ValueError("evidence deck labels differ from trace")
        if self.outcome == "win_loss" and (
            self.winner is None
            or not self.replay.get("passed")
            or context.failure
            or not context.terminated
            or context.truncated
        ):
            raise ValueError("ineligible outcome cannot claim win/loss")
        return self


class EvidenceRef(StrictModel):
    path: str
    sha256: str
    bytes: int
    game: str


def game_evidence(
    trace: GameTrace, receipt: ReplayReceipt, cards: CapturedCards
) -> GameEvidence:
    """Bind a stored game to the receipt and cards of its verifying replay."""
    context = trace.context
    if context.runtime_identities is None or not isinstance(
        context.runtime_identities.get("content_digest"), str
    ):
        raise ValueError("card capture requires recorded runtime/content identity")
    replay = receipt.to_dict()
    return GameEvidence(
        game=context.match_id,
        deal=context.deal_seed,
        leg=context.leg,
        seat_players=context.seat_players,
        seat_decks=context.seat_decks,
        setup=MatchConfig.model_validate(context.match_hypers),
        winner=context.winner,
        outcome="replay_failed" if not receipt.passed else context.outcome,
        trace=trace,
        trace_sha256=trace.sha256,
        replay=replay,
        replay_sha256=canonical_sha256(replay),
        cards=cards,
    )


def capture_verified_game(
    trace: GameTrace, *, reduction: Reduction | None = None
) -> GameEvidence:
    """Replay a stored game and bind the cards that replay captured."""
    receipt, captured = replay_game(trace.data, capture_cards=True, reduction=reduction)
    if captured is None:
        raise ValueError("native capture unavailable")
    return game_evidence(trace, receipt, CapturedCards.model_validate(captured))


def evidence_key(digest: str) -> str:
    """The content-addressed name of the evidence whose bytes have SHA256 `digest`."""
    return f"evidence/{digest}.json.gz"


def encode_evidence(evidence: GameEvidence) -> tuple[bytes, EvidenceRef]:
    """Return the blob Etude stores for one game, and the reference naming it."""
    body = gzip.compress(
        canonical_json(evidence.model_dump(mode="json", by_alias=True)), mtime=0
    )
    digest = sha256(body).hexdigest()
    return body, EvidenceRef(
        path=evidence_key(digest), sha256=digest, bytes=len(body), game=evidence.game
    )


def retain_evidence(directory: Path, evidence: GameEvidence) -> EvidenceRef:
    """Write a game's evidence once under `directory`, named by its content."""
    body, reference = encode_evidence(evidence)
    store = DirectoryStorage(directory)
    if (directory / reference.path).exists():
        if store.get(reference.path) != body:
            raise ValueError("immutable evidence collision")
    else:
        store.put(reference.path, body)
    return reference


def read_evidence(body: bytes, reference: EvidenceRef) -> GameEvidence:
    if len(body) != reference.bytes or sha256(body).hexdigest() != reference.sha256:
        raise ValueError("card evidence bytes differ from reference")
    evidence = GameEvidence.model_validate_json(gzip.decompress(body))
    if evidence.game != reference.game:
        raise ValueError("card evidence game differs from reference")
    return evidence
