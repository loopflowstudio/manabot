"""Etude scheduling and delivery for replay-derived card statistics.

One match is one deal's eight legs (four crossed decks, four mirrors) between
two entrants, played on the vector runner by `batch_play.play_deals`. Each
leg's game record is replayed once in memory; `pairing.pairing_result` returns
the deal's `plays` and card tables with one evidence blob per leg, named in
`card_plays` by its SHA256, and the benchmark declares `CARD_ROLLUPS` so its
blocks carry the totals card queries read. A crash, timeout or failed replay
is an ineligible `card_plays` row, never a reason to drop the rest of its deal.

Entrants are Etude players: checkpoints seated by their bytes, code players by
name, so a resumed tournament keeps its match keys across revisions.
"""

from __future__ import annotations

from collections.abc import Sequence
from itertools import combinations
from pathlib import Path
from typing import Literal

from etude.eval.records import Benchmark, Environment, Match, Seating
from etude.eval.result import Emit, EvalResult
from etude.eval.tournament import evaluating
from pydantic import Field, model_validator

from manabot.eval.batch_play import play_deals
from manabot.eval.card_metrics import CARD_ROLLUPS, METRIC_VERSION
from manabot.eval.card_schedule import RUNTIME_FIELDS, CardConditions
from manabot.eval.head_to_head import DEFAULT_MATCHUP, seat
from manabot.eval.pairing import PairingSpec
from manabot.infra.identity import StrictModel, canonical_sha256
from manabot.infra.provenance import runtime_fingerprints
from manabot.sim.card_evidence import CAPTURE_VERSION
from manabot.sim.matchup import AuthoredMatchup

VERIFY_EXPERIMENT = "card-verification"
ARENA = "card-evaluation"

NAME = r"^[A-Za-z0-9][A-Za-z0-9._=-]{0,199}$"


class CardEvaluationSpec(StrictModel):
    """A card evaluation: every pair of `players` on every deal.

    A player is a checkpoint path or a code player's name (`random`,
    `scripted_greedy`, `heuristic`), as `head_to_head --candidate` reads it.
    """

    experiment: str = Field(pattern=NAME)
    run: str = Field(pattern=NAME)
    players: tuple[str, ...] = Field(min_length=2)
    deals: tuple[int, ...] = Field(min_length=1)
    authored_matchup: AuthoredMatchup = DEFAULT_MATCHUP
    game_seconds: float = Field(default=120, gt=0, allow_inf_nan=False)
    max_commands: int = Field(default=10000, gt=0)
    capture_version: Literal[1] = CAPTURE_VERSION
    metric_version: Literal["gih-copies-v1"] = METRIC_VERSION

    @model_validator(mode="after")
    def unique(self) -> CardEvaluationSpec:
        if len(set(self.deals)) != len(self.deals) or any(
            not 0 <= seed < 2**64 for seed in self.deals
        ):
            raise ValueError("deal seeds must be unique uint64 values")
        if len(set(self.players)) != len(self.players):
            raise ValueError("players must be unique")
        return self


def verification_spec(games: int) -> CardEvaluationSpec:
    """The bounded scripted schedule: scripted greedy against random."""
    if games < 8 or games % 8:
        raise ValueError("games must be a positive multiple of eight")
    return CardEvaluationSpec(
        experiment=VERIFY_EXPERIMENT,
        run=f"verify-{games}",
        players=("scripted_greedy", "random"),
        deals=tuple(range(230000, 230000 + games // 8)),
        authored_matchup=AuthoredMatchup(
            pack_key="elemental-world-v2",
            role_a="elemental_ug",
            role_b="elemental_bg",
        ),
        game_seconds=60,
        max_commands=10000,
    )


def deal_spec(match: Match) -> PairingSpec:
    conditions = CardConditions.model_validate(match.config)
    if conditions.authored_matchup is None:
        raise ValueError("card evaluation requires an authored matchup")
    return PairingSpec(
        matchup=conditions.authored_matchup,
        deal=conditions.deal,
        matchup_mode="all",
        game_seconds=conditions.game_seconds,
        arena=ARENA,
        max_commands=conditions.max_commands,
    )


def play_card_batch(matches: Sequence[Match], emit: Emit) -> None:
    """Etude's callback: play each deal's eight legs on the vector runner."""
    play_deals(matches, emit, deal_spec)


def card_environment(spec: CardEvaluationSpec) -> Environment:
    runtime = runtime_fingerprints(match_config=spec.authored_matchup.match())
    # File names and the compiled extension's platform bytes are not environment semantics.
    identity = {key: runtime[key] for key in RUNTIME_FIELDS}
    return Environment(
        name=spec.experiment,
        files=canonical_sha256(identity),
        config={
            **identity,
            "capture_version": CAPTURE_VERSION,
            "metric_version": METRIC_VERSION,
        },
    )


def card_benchmark(spec: CardEvaluationSpec) -> Benchmark:
    entrants = [seat(player) for player in spec.players]
    return Benchmark(
        name=spec.experiment + "-agents-v1",
        environment=card_environment(spec),
        seatings=tuple(
            Seating(
                name=f"players-{i}-{j}-deal-{deal}",
                players=(first, second),
                config=CardConditions(
                    deal=deal,
                    authored_matchup=spec.authored_matchup,
                    game_seconds=spec.game_seconds,
                    max_commands=spec.max_commands,
                ).model_dump(mode="json", exclude_none=True),
                games=1,
            )
            for (i, first), (j, second) in combinations(enumerate(entrants), 2)
            for deal in spec.deals
        ),
        rollups=CARD_ROLLUPS,
    )


def evaluate_cards(spec: CardEvaluationSpec, directory: Path) -> EvalResult:
    with evaluating(
        card_benchmark(spec),
        experiment=spec.experiment,
        directory=directory,
        resume=True,
        run=spec.run,
    ) as active:
        return active.play_batch(play_card_batch)
