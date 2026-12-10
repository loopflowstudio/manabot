"""Elemental groups as Etude matches, played on the vectorized pairing runner.

Each Etude match owns one deck/seat group: one leg of the authored pair across
the group's deals. `play_batch` splits every group into one paired deal per
deal seed (`deal_matches`), plays them all through `play_deals` and merges
each group's deals back into its one result (`group_result`).
"""

from collections.abc import Callable, Mapping, Sequence
from functools import cache
from pathlib import Path
from typing import Literal

from etude.eval.match import environment
from etude.eval.records import Code, Environment, Match
from etude.eval.result import Emit, Result, Row, Tables
from pydantic import BaseModel, ConfigDict

from experiments.elemental_grid import (
    GAME_SECONDS,
    MAX_COMMANDS,
    PACK,
    Group,
    _legs,
)
from experiments.elemental_long import H2HGame
from manabot.eval.agent_loader import EvalTarget
from manabot.eval.agents import PolicyCache, resident_policies
from manabot.eval.batch_play import play_deals
from manabot.eval.pairing import PairingSpec
from manabot.sim.heuristic import heuristic_source_paths
from manabot.sim.matchup import AuthoredMatchup

ROOT = Path(__file__).resolve().parents[1]
HEURISTIC = "heuristic"
ARENA = "elemental"
type Kind = Literal["full", "subset", "pair"]


def eval_environment() -> Environment:
    return environment(
        "elemental-world",
        files=[
            ROOT / "experiments/elemental_long.py",
            ROOT / "experiments/elemental_grid.py",
        ],
        config={
            "world": "w17",
            "pack": PACK,
            "game_seconds": GAME_SECONDS,
            "max_commands": MAX_COMMANDS,
        },
    )


@cache
def heuristic_code() -> Code:
    return Code(name=HEURISTIC, source=heuristic_source_paths())


class Conditions(BaseModel):
    """One row of a grid: player 0's deck against each opposing deck and seat.

    Each group is one (opposing deck, player 0's native seat) cell half of the
    frozen schedule.
    """

    model_config = ConfigDict(extra="forbid")
    # A heuristic grid (`full` or the declared `subset`) or a checkpoint pair.
    kind: Kind
    deck: str
    groups: tuple[Group, ...]


def h2h_groups(games: Sequence[H2HGame]) -> list[Group]:
    """The cross-checkpoint schedule as grid groups: the newer checkpoint is `model_*`."""
    found: dict[tuple[str, str, int], list[int]] = {}
    for game in games:
        key = (game.newer_deck, game.older_deck, game.newer_seat)
        found.setdefault(key, []).append(game.deal)
    return [
        Group(model_deck=x, heuristic_deck=y, model_seat=seat, deals=tuple(deals))  # type: ignore[arg-type]
        for (x, y, seat), deals in found.items()
    ]


def rows(kind: Kind, found: Sequence[Group]) -> list[Conditions]:
    return [Conditions(kind=kind, deck=g.model_deck, groups=(g,)) for g in found]


def group_of(match: Match[Conditions]) -> tuple[Conditions, Group]:
    conditions = Conditions.model_validate(match.config)
    if len(conditions.groups) != 1:
        raise ValueError("new Elemental matches contain exactly one group")
    [group] = conditions.groups
    if group.model_deck != conditions.deck:
        raise ValueError("group differs from its declared deck")
    return conditions, group


def deal_matches(
    match: Match[Conditions],
) -> list[tuple[Match[dict[str, str | int]], PairingSpec]]:
    """The group as paired deals, each playing only the group's leg.

    The model (player 0) is the pairing's candidate; the group's leg puts its
    deck in its seat. Each deal's game id names its own deal match, whose
    config names the group match it belongs to.
    """
    _, group = group_of(match)
    role_a, role_b, leg = _legs(group)
    matchup = AuthoredMatchup(pack_key=PACK, role_a=role_a, role_b=role_b)
    return [
        (
            Match[dict[str, str | int]](
                players=match.players, config={"group": match.key, "deal": deal}
            ),
            PairingSpec(
                matchup=matchup,
                deal=deal,
                matchup_mode="cross" if leg < 4 else "all",
                game_seconds=GAME_SECONDS,
                max_commands=MAX_COMMANDS,
                arena=ARENA,
                leg_indices=(leg,),
            ),
        )
        for deal in group.deals
    ]


def group_result(
    kind: Kind, specs: Sequence[PairingSpec], results: Sequence[Result]
) -> Result:
    """One group's deals as one result: `games` rows by player, per deal.

    `games` is each deal's `plays` rows with the group's `unit` and the `deal`;
    player 0's row is the rated checkpoint's. Behaviour and card tables pool
    across deals. A group without one valid game raises so Etude plays it again.
    """
    tables: Tables = {}
    for spec, result in zip(specs, results, strict=True):
        for name, found in result.tables.items():
            target = "games" if name == "plays" else name
            extra: Row = (
                {"unit": kind, "deal": spec.deal}
                if name in ("plays", "behaviour")
                else {}
            )
            tables.setdefault(target, []).extend({**row, **extra} for row in found)
    if not any(row["valid"] for row in tables.get("games", ())):
        raise ValueError(
            "Elemental match has no valid replayed games; "
            "invalid records are retained under ETUDE_OUTPUT_DIR"
        )
    execution = {key: value for r in results for key, value in r.execution.items()}
    return Result(
        tables=tables,
        blobs=[blob for result in results for blob in result.blobs],
        execution=execution,
    )


def play_batch(
    matches: Sequence[Match[Conditions]],
    emit: Emit[Conditions],
    *,
    policies_for: Callable[[EvalTarget], PolicyCache] = resident_policies,
) -> None:
    """Play every group's deals together; emit each group once all its deals end."""
    groups: dict[str, list[tuple[Match[dict[str, str | int]], PairingSpec]]] = {}
    for match in matches:
        try:
            groups[match.key] = deal_matches(match)
        except Exception as error:
            emit(match, error)
    specs = {deal.key: spec for found in groups.values() for deal, spec in found}
    outcomes: dict[str, Result | Exception] = {}

    def collect(
        deal: Match[dict[str, str | int]], outcome: Tables | Result | Exception
    ) -> None:
        outcomes[deal.key] = (
            Result(tables=outcome) if isinstance(outcome, Mapping) else outcome
        )

    play_deals(
        [deal for found in groups.values() for deal, _ in found],
        collect,
        lambda deal: specs[deal.key],
        policies_for=policies_for,
    )
    for match in matches:
        if match.key not in groups:
            continue
        found = groups[match.key]
        played = [outcomes[deal.key] for deal, _ in found]
        failed = next((o for o in played if isinstance(o, Exception)), None)
        if failed is not None:
            emit(match, failed)
            continue
        try:
            conditions, _ = group_of(match)
            result = group_result(
                conditions.kind,
                [spec for _, spec in found],
                [o for o in played if isinstance(o, Result)],
            )
        except Exception as error:
            emit(match, error)
        else:
            emit(match, result)
