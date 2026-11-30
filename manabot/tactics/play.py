"""Build a closed-decklist position and play it through its goal boundary."""

from collections.abc import Callable
from dataclasses import dataclass, replace
from functools import cache

from manabot.env.match import Match
from manabot.infra.config import MatchConfig
from manabot.tactics.choices import (
    HERO,
    VILLAIN,
    PlayedAction,
    PositionError,
    action_evidence,
    resolve_choice,
    subjects,
)
from manabot.tactics.position import Line, Position
from manabot.verify.text_observation import keep_opening_hands
import managym

Solver = Callable[[managym.Env, managym.Observation], int]


@dataclass(frozen=True)
class Play:
    env: managym.Env
    obs: managym.Observation
    line: tuple[PlayedAction, ...] = ()
    drew: bool | None = None

    def fork(self) -> "Play":
        return replace(self, env=self.env.clone_env())


class OpeningMainSkipped(PositionError):
    """The deal had no native hero priority offer at the injection point."""


@cache
def suite_format(*, tla: bool) -> managym.format.Limited:
    """Scoped Limited rules for deck validation and the closed-decklist control."""
    limited = managym.format.Limited
    if tla:
        return limited.of_boosters(["tla"])
    return limited(
        [
            row["registry_name"]
            for row in managym.content_pool("world")["definitions"]
            if row["eligibility"] == "eligible"
        ]
    )


def deck_issues(position: Position, deck_format: managym.format.Limited) -> list[str]:
    return [
        f"{side} deck: {issue.message}"
        for side, deck in (
            ("hero", position.decks.hero),
            ("villain", position.decks.villain),
        )
        for issue in deck_format.issues(deck)
    ]


def matchup(position: Position) -> managym.GameSetup:
    return Match(
        MatchConfig(
            hero="hero",
            villain="villain",
            hero_deck=position.decks.hero,
            villain_deck=position.decks.villain,
            world=managym.WORLD_SETUP,
            decklists="closed",
        )
    ).to_rust()


def build_position(
    position: Position,
    seed: int,
    setup: managym.GameSetup,
    *,
    track_draws: bool = False,
) -> Play:
    """Rebuild the root, preserving ordinary native decisions after injection."""
    env = managym.Env(seed=seed)
    obs = keep_opening_hands(env, env.reset(setup)[0])
    if (
        obs.turn.turn_number != 1
        or obs.turn.phase != managym.PhaseEnum.PRECOMBAT_MAIN
        or obs.agent.player_index != HERO
        or obs.action_space.action_space_type != managym.ActionSpaceEnum.PRIORITY
    ):
        raise OpeningMainSkipped(
            f"{position.key}: deal {seed} skipped hero turn-one main priority"
        )

    edit = managym.GameStateEdit
    tokens: list[managym.GameStateEdit] = []
    for seat, authored in (
        (HERO, position.setup.hero),
        (VILLAIN, position.setup.villain),
    ):
        env.scenario_clear_hand(seat)
        for name in authored.hand:
            env.scenario_force_card_in_hand(seat, name)
        for perm in authored.battlefield:
            if perm.token is not None:
                tokens.append(edit.create_token(perm.token, seat, tapped=perm.tapped))
            else:
                assert perm.name is not None
                env.scenario_force_battlefield(seat, perm.name, True)
        env.scenario_set_life(seat, authored.life)

    obs = env.scenario_refresh()
    if tokens:
        obs = env.edit_game_state(tokens)
    edits: list[managym.GameStateEdit] = []
    for authored, permanents in (
        (position.setup.hero, obs.agent_permanents),
        (position.setup.villain, obs.opponent_permanents),
    ):
        # Token edits run after placing the deck cards, preserving relative
        # order within each group.
        specs = sorted(authored.battlefield, key=lambda spec: spec.token is not None)
        for spec, perm in zip(specs, permanents, strict=True):
            if (spec.token is not None) != perm.is_token or (
                spec.name is not None and spec.name != perm.characteristics.name
            ):
                raise PositionError(
                    f"{position.key}: injected battlefield order or name changed"
                )
            if spec.tapped and spec.token is None:
                edits.append(edit.set_tapped(perm.id, True))
            if spec.damage:
                edits.append(edit.set_damage(perm.id, spec.damage))
            for kind, count in sorted(spec.counters.items()):
                edits.append(edit.set_counters(perm.id, kind, count))
    if edits:
        obs = env.edit_game_state(edits)

    # Refreshing an injected root publishes priority without running the tick.
    play = Play(env, obs, drew=False if track_draws else None)
    if len(obs.action_space.actions) == 1:
        play = step_position(play, 0, position)
    play = play_line(play, position, position.prelude)
    if finished(play, position) or play.obs.agent.player_index != HERO:
        raise PositionError(
            f"{position.key}: the prelude must stop at a live hero decision"
        )
    return replace(play, line=())


def finished(play: Play, position: Position) -> bool:
    return play.obs.game_over or play.obs.turn.turn_number > position.goal.turn


def solved(play: Play, position: Position) -> bool:
    return (
        play.obs.game_over
        and play.obs.turn.turn_number <= position.goal.turn
        and play.env.winner_index() == HERO
    )


def step_position(play: Play, index: int, position: Position) -> Play:
    watch_draws = play.drew is False
    if watch_draws:
        # Forced passes can cross the deadline inside one native step.
        play.env.enable_presentation()
    obs = play.env.step(index)[0]
    drew = play.drew
    if watch_draws:
        cuts = play.env.take_presentation_positions()
        drew = has_draw(obs, position.goal.turn)
        if not drew and obs.turn.turn_number > play.obs.turn.turn_number:
            drew = any(
                has_draw(cut.observation_for_player(HERO), position.goal.turn)
                for cut in cuts
            )
    return replace(play, obs=obs, drew=drew)


def has_draw(obs: managym.Observation, deadline: int) -> bool:
    return obs.turn.turn_number <= deadline and bool(
        obs.agent.turn_history.cards_drawn or obs.opponent.turn_history.cards_drawn
    )


def commit(play: Play, index: int, position: Position) -> Play:
    """Step the owned environment in place and retain the selected offer."""
    actions = play.obs.action_space.actions
    if index < 0 or index >= len(actions):
        raise PositionError(f"solver chose {index} from {len(actions)} offered actions")
    evidence = action_evidence(play.obs, index, actions[index], subjects(play.obs))
    return replace(step_position(play, index, position), line=(*play.line, evidence))


def play_line(play: Play, position: Position, line: Line) -> Play:
    """Replay the authored variation as the native chooser of each decision."""
    for choice in line:
        if finished(play, position):
            raise PositionError(
                f"position ended before {choice.model_dump_json(exclude_none=True)}"
            )
        play = commit(play, resolve_choice(play.obs, choice), position)
    return play
