"""Bind each card game to its scheduled deal and arena matrix, and to its runtime.

CardConditions is shared by production and audit. A game is admitted when its
match is played; an audit re-checks it, with runtime identity taken from the
eval run's declared environment, never the reader's installed runtime."""

from __future__ import annotations

from typing import Any, Literal

from etude.eval.records import Environment, Match

from manabot.eval.card_metrics import METRIC_VERSION
from manabot.eval.pairing import PARTICIPANTS
from manabot.infra.config import MatchConfig
from manabot.infra.identity import StrictModel, canonical_sha256
from manabot.sim.card_evidence import CAPTURE_VERSION, GameEvidence
from manabot.sim.matchup import AuthoredMatchup, selected_decks
from manabot.sim.registration import PlayerRegistration

RUNTIME_FIELDS = (
    "engine_source_sha256",
    "content_manifest_sha256",
    "content_digest",
)


class CardConditions(StrictModel):
    """One card match's deal and arena. Fresh matches omit `key`; historical
    tournaments recorded their evaluation key there and still validate."""

    deal: int
    key: dict[str, Any] | None = None
    authored_matchup: AuthoredMatchup | None = None
    game_seconds: float
    max_commands: int
    capture_version: Literal[1] = CAPTURE_VERSION
    metric_version: Literal["gih-copies-v1"] = METRIC_VERSION


def registered_players(match: Match) -> tuple[PlayerRegistration, ...] | None:
    """The registrations a historical card match seated its players with."""
    if not all("registration" in player.config for player in match.players):
        return None
    players = tuple(
        PlayerRegistration.model_validate(player.config["registration"])
        for player in match.players
    )
    if tuple(p.player_id for p in players) != tuple(a.name for a in match.players):
        raise ValueError("scheduled participant differs from registration")
    return players


def admit_card_game(game: GameEvidence, match: Match) -> tuple[str, str]:
    """Bind one game to its match's deal, seating, decks, setup and runtime.

    Returns participant names in Etude row order. Each game is admitted on its
    own; the other legs of its deal need not exist. Games seated by historical
    registrations are also bound to each registration's ABIs; current games
    seat `candidate` and `opponent`, whose ABIs the play-time admission and
    the environment's runtime identity bind.
    """
    conditions = CardConditions.model_validate(match.config)
    if len(match.players) != 2 or match.games not in (1, 8):
        raise ValueError("card evaluation schedules eight legs per deal")
    players = registered_players(match)
    names = (
        (players[0].player_id, players[1].player_id) if players else PARTICIPANTS
    )
    if game.deal != conditions.deal:
        raise ValueError("card evidence differs from scheduled deal")
    matrix = conditions.authored_matchup
    seats = names if game.leg % 2 == 0 else names[::-1]
    decks = matrix.decks(game.leg) if matrix else selected_decks(game.leg)
    setup = (
        matrix.match(game.leg)
        if matrix
        else MatchConfig.authored("ur-lessons-vs-gw-allies", *decks)
    ).model_copy(update={"hero": seats[0], "villain": seats[1]})
    if players is None:
        # A checkpoint seat plays with its trained mana settings.
        setup = setup.model_copy(
            update={
                "mana_payment": game.setup.mana_payment,
                "mana_floats": game.setup.mana_floats,
            }
        )
    if game.seat_players != seats or game.seat_decks != decks or game.setup != setup:
        raise ValueError("card evidence differs from scheduled seat/deck assignment")
    runtime = game.trace.context.runtime_identities
    setup_data = game.setup.model_dump()
    if (
        not isinstance(runtime, dict)
        or runtime.get("matchup") != setup_data
        or runtime.get("matchup_sha256") != canonical_sha256(setup_data)
        or any(
            runtime.get(field) != getattr(player, field)
            for player in players or ()
            for field in ("observation_abi_sha256", "action_abi_sha256")
        )
    ):
        raise ValueError("card evidence differs from scheduled runtime setup/ABI")
    return names


def admit_card_runtime(game: GameEvidence, environment: Environment) -> None:
    """Bind a game to the runtime and content its eval run declared."""
    # An environment declared before the world label was removed hashed it
    # into `files`; it is read back as one more field of that identity.
    fields = (*RUNTIME_FIELDS, *(["world"] if "world" in environment.config else []))
    identity = {field: environment.config.get(field) for field in fields}
    if (
        any(not isinstance(value, str) or not value for value in identity.values())
        or environment.files != canonical_sha256(identity)
        or environment.config.get("capture_version") != CAPTURE_VERSION
        or environment.config.get("metric_version") != METRIC_VERSION
    ):
        raise ValueError("incompatible card environment")
    runtime = game.trace.context.runtime_identities
    if not isinstance(runtime, dict) or any(
        runtime.get(field) != value for field, value in identity.items()
    ):
        raise ValueError("card evidence differs from declared runtime/content identity")
