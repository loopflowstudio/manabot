"""Play standing TLA trophy deals through the batched, replay-checked arena.

Deal configs and pool order fix the crossed deck and seat assignments.
The worker and its playing helpers define the Etude evaluation environment.
"""

from collections.abc import Sequence
from pathlib import Path

from etude.eval.records import Code, Environment, Match
from etude.eval.result import Emit
from etude.eval.source import digest_files
from pydantic import Field

from manabot.eval.batch_play import play_deals
from manabot.eval.pairing import PairingSpec
from manabot.infra.identity import StrictModel
from manabot.pools import Pool
from manabot.recipes.tla_trophy_pools import ROOT, corpus_input, deck, playable
from manabot.sim.heuristic import HEURISTIC_VERSION, heuristic_source_paths
from manabot.sim.matchup import DeckMatchup
from manabot.sim.registration import EvalPrecision

ARENA = "tla-trophy-standing"
HEURISTIC: dict[str, str | int] = {
    "kind": "heuristic",
    "max_actions": 64,
    "action_overflow": "first-legal",
}


class Deal(StrictModel):
    first: int
    second: int
    seed: int
    # Keep float32's stored seating keys stable.
    precision: EvalPrecision = Field(
        default="float32", exclude_if=lambda value: value == "float32"
    )


def held_out_deal(index: int, precision: EvalPrecision = "float32") -> Deal:
    return Deal(
        first=index * 2, second=index * 2 + 1, seed=40900 + index, precision=precision
    )


def held_out_pairing(
    deal: Deal,
    pools: tuple[Pool, ...],
    corpus_sha256: str,
    *,
    arena: str = "tla-trophies",
) -> PairingSpec:
    first, second = pools[deal.first], pools[deal.second]
    matchup = DeckMatchup(
        population_sha256=corpus_sha256,
        entries=(first.id, second.id),
        lists=(deck(first), deck(second)),
        decklists="closed",
    )
    return PairingSpec(
        matchup=matchup,
        deal=deal.seed,
        matchup_mode="cross",
        game_seconds=120,
        arena=arena,
        precision=deal.precision,
    )


def trophy_heuristic(version: str | None) -> Code:
    config = HEURISTIC if version is None else {**HEURISTIC, "version": version}
    return Code(name="heuristic", source=heuristic_source_paths(), config=config)


def pairing_spec(match: Match[Deal]) -> PairingSpec:
    return held_out_pairing(
        Deal.model_validate(match.config),
        playable("held_out"),
        corpus_input().sha256,
        arena=ARENA,
    )


def play_batch(matches: Sequence[Match[Deal]], emit: Emit[Deal]) -> None:
    play_deals(matches, emit, pairing_spec)


def trophy_environment(corpus_sha256: str) -> Environment:
    """Identify the standing arena and the code that plays its games."""
    return Environment(
        name=ARENA,
        files=digest_files(
            (
                Path(__file__),
                ROOT / "manabot/eval/pairing.py",
                ROOT / "manabot/eval/batch_play.py",
                ROOT / "manabot/recipes/tla_trophy_pools.py",
            )
        ),
        config={"pools": corpus_sha256, "heuristic_version": HEURISTIC_VERSION},
    )
