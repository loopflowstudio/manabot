"""Check that every fact and shared-effect id real games emit has a catalog row.

Catalog models (`ModelConfig.record_vocabulary="catalog"`) embed fact and
effect ids through the card encoder's exact vocabulary and reject an id outside
it. That vocabulary is native `record_vocabulary` for names and
`catalog_tokens` with `runtime_tokens` for program tokens, lists maintained
beside the encoders, so an encoder that starts emitting a new name or token
without listing it would stop training mid-run. This sweep plays seeded random games whose decks
together hold every eligible world card, encodes each decision at policy input
v11 and runs a tiny catalog policy over the batch, so a missing name fails here
with the game that produced it. `--decks elemental` instead exercises the curated
Elemental matchups, whose searches and composed effects retain execution state.

Entry points: `coverage_sweep` (library) and
`uv run python -m manabot.verify.record_coverage --games 200` (CLI).
"""

import argparse
from dataclasses import dataclass
import random
from typing import Literal, Protocol

from manabot.env.observation import (
    ObservationSpace,
)
from manabot.infra.config import ModelConfig, ObservationConfig
from manabot.policy.protocol import BackendPolicy
from manabot.policy.spans import BatchRow, ObservationSelection
import managym


class PolicyFactory(Protocol):
    def create_policy(
        self, space: ObservationSpace, config: ModelConfig
    ) -> BackendPolicy: ...
    def configure(
        self, threads: int, precision: Literal["float32"], device: str
    ) -> None: ...


class FreshPolicies(Protocol):
    @property
    def runtime(self) -> PolicyFactory: ...
    def seed(self, seed: int) -> None: ...


_BASICS = ("Plains", "Island", "Swamp", "Mountain", "Forest")
# Each deck: five of each basic plus `_SPELLS_PER_DECK` spells, three copies each.
_SPELLS_PER_DECK = 12
_MAX_DECISIONS = 600
_BATCH = 128


@dataclass(frozen=True)
class CoverageReport:
    games: int
    decisions: int
    fact_rows: int
    effect_rows: int
    capacity_overflows: int
    cards_played: int
    eligible_cards: int


def _eligible_spells() -> list[str]:
    pool = managym.content_pool(managym.WORLD_SETUP)["definitions"]
    return sorted(
        row["registry_name"]
        for row in pool
        if row["eligibility"] == "eligible" and row["registry_name"] not in _BASICS
    )


def games_to_deal_every_card() -> int:
    """The fewest games whose decks deal every eligible world card once."""
    per_game = 2 * _SPELLS_PER_DECK
    return -(-len(_eligible_spells()) // per_game)


def _decks(games: int, seed: int) -> list[tuple[list[str], list[str]]]:
    """Two spell lists per game, cycling a seeded shuffle of the eligible pool
    so every eligible card is dealt before any repeats."""
    rng = random.Random(seed)
    spells = _eligible_spells()
    order: list[str] = []
    out = []
    for _ in range(games):
        seats = []
        for _ in range(2):
            deck: list[str] = []
            while len(deck) < _SPELLS_PER_DECK:
                if not order:
                    order = rng.sample(spells, len(spells))
                name = order.pop()
                if name not in deck:
                    deck.append(name)
            seats.append(deck)
        out.append((seats[0], seats[1]))
    return out


def _player(name: str, spells: list[str]) -> managym.PlayerConfig:
    deck = {basic: 5 for basic in _BASICS} | {spell: 3 for spell in spells}
    return managym.PlayerConfig(name, deck)


def coverage_sweep(
    games: int,
    seed: int = 0,
    *,
    backend: FreshPolicies,
    decks: Literal["world", "elemental"] = "world",
    start_game: int = 0,
) -> CoverageReport:
    """Embed every decision in a slice of seeded games through a catalog policy.

    A game's deal and actions depend on its index, so slices can run independently.
    Raise `ValueError` naming the game on an unknown id.
    """
    backend.seed(seed)
    space = ObservationSpace(ObservationConfig())
    model = backend.runtime.create_policy(
        space,
        ModelConfig(hidden_dim=8, num_attention_heads=2, world=managym.WORLD_SETUP),
    ).eval()
    assert model.config.record_vocabulary == "catalog"
    decisions = facts = effects = overflows = 0
    played: set[str] = set()
    if decks == "elemental":
        keys = managym.authored_deck_keys("elemental-world-v2")
        pairs = [
            (first, second) for first in keys for second in keys if first != second
        ]
        players = [
            [
                managym.authored_deck_setup("elemental-world-v2", key)
                for key in pairs[game % len(pairs)]
            ]
            for game in range(start_game, start_game + games)
        ]
    else:
        players = [
            [_player("first", first), _player("second", second)]
            for first, second in _decks(start_game + games, seed)[start_game:]
        ]
    for game, seats in enumerate(players, start_game):
        first, second = [sorted(set(seat.decklist) - set(_BASICS)) for seat in seats]
        played.update(first, second)
        game_seed = seed * 100_003 + game
        rng = random.Random(game_seed)
        env = managym.Env(
            seed=game_seed,
            decision_memory=space.config.max_decision_records > 0,
        )
        env.reset(seats)
        pending: list[BatchRow] = []
        for _ in range(_MAX_DECISIONS):
            player = env.current_agent_index()
            if player is None:
                break
            obs = env.observation_for_player(player)
            try:
                encoded = managym.encode_observation_batch([obs], space.layout)
            except managym.ObservationCapacity:
                # Training aborts a game past its capacities (`recover_capacity`).
                overflows += 1
                break
            pending.append((encoded, 0))
            if len(pending) == _BATCH:
                fact_count, effect_count = _embed(model, pending, game, first, second)
                facts += fact_count
                effects += effect_count
                decisions += len(pending)
                pending = []
            _, _, done, truncated, _ = env.step(
                rng.randrange(len(obs.action_space.actions))
            )
            if done or truncated:
                break
        if pending:
            fact_count, effect_count = _embed(model, pending, game, first, second)
            facts += fact_count
            effects += effect_count
            decisions += len(pending)
    return CoverageReport(
        games=games,
        decisions=decisions,
        fact_rows=facts,
        effect_rows=effects,
        capacity_overflows=overflows,
        cards_played=len(played),
        eligible_cards=len(_eligible_spells()),
    )


def _embed(
    model: BackendPolicy,
    rows: list[BatchRow],
    game: int,
    first: list[str],
    second: list[str],
) -> tuple[int, int]:
    batch = ObservationSelection(model.observation_space, tuple(rows))
    try:
        model.evaluate(model.prepare(batch, inference=True))
    except ValueError as error:
        raise ValueError(
            f"game {game} (decks {first} / {second}) emitted an id outside the "
            f"catalog record vocabulary: {error}"
        ) from error
    tables = batch.spans.tables
    return len(tables["facts"].records), len(tables["effects"].records)


def main() -> None:
    from manabot.backends import resolve

    backend = resolve("torch")
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--games", type=int, default=200)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--decks", choices=("world", "elemental"), default="world")
    args = parser.parse_args()
    backend.runtime.configure(1, "float32", "cpu")
    report = coverage_sweep(args.games, args.seed, decks=args.decks, backend=backend)
    print(
        f"{report.games} games, {report.decisions} decisions "
        f"({report.fact_rows} fact rows, {report.effect_rows} effect rows; "
        f"{report.capacity_overflows} games ended at a capacity limit), "
        f"{report.cards_played}/{report.eligible_cards} eligible cards dealt: "
        "every id has a catalog row"
    )


if __name__ == "__main__":
    main()
