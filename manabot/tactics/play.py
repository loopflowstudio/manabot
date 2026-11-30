"""Build a closed-decklist position and play it through its goal boundary."""

from collections.abc import Callable
from dataclasses import dataclass, replace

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
from manabot.tactics.position import (
    Absent,
    And,
    Continuation,
    Goal,
    LifeAtLeast,
    Line,
    Position,
    TurnGoal,
    checks_board,
)
from manabot.verify.text_observation import keep_opening_hands
import managym

Solver = Callable[[managym.Env, managym.Observation], int]


@dataclass(frozen=True)
class Play:
    env: managym.Env
    obs: managym.Observation
    line: tuple[PlayedAction, ...] = ()
    villain_choices: int = 0
    villain_history: tuple[managym.Observation, ...] = ()
    horizon_board: managym.Observation | None = None
    # None skips the draw survey on deals used only for controls or scoring.
    drew: bool | None = None

    def fork(self) -> "Play":
        return replace(self, env=self.env.clone_env())


class OpeningMainSkipped(PositionError):
    """The deal had no native hero priority offer at the injection point."""


def suite_format() -> managym.format.Limited:
    """TLA set Limited: the cards the retained checkpoints trained on, 40+ cards."""
    return managym.format.Limited.of_boosters(["tla"])


def deck_issues(position: Position) -> list[str]:
    """Each way a position's decks fall outside `suite_format`, by seat."""
    rules = suite_format()
    return [
        f"{side} deck: {issue.message}"
        for side, deck in (
            ("hero", position.decks.hero),
            ("villain", position.decks.villain),
        )
        for issue in rules.issues(deck)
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
            if spec.tapped:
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
    for choice in position.prelude:
        play = step_position(play, resolve_choice(play.obs, choice), position)
    obs = play.obs
    if (
        obs.game_over
        or obs.agent.player_index != HERO
        or obs.turn.turn_number > position.horizon_turns
    ):
        raise PositionError(
            f"{position.key}: the prelude must stop at a live hero decision"
        )
    return play


def finished(play: Play, position: Position) -> bool:
    return play.obs.game_over or play.obs.turn.turn_number > position.horizon_turns


def meets_goal(goal: Goal, hero: managym.Observation, *, terminal: bool) -> bool:
    if isinstance(goal, TurnGoal):
        if goal.kind == "win_by":
            return hero.game_over and hero.won and hero.turn.turn_number <= goal.turn
        return hero.turn.turn_number > goal.turn or (
            hero.turn.turn_number == goal.turn and not terminal
        )
    if isinstance(goal, And):
        return all(meets_goal(part, hero, terminal=terminal) for part in goal.goals)
    if terminal:
        return False
    if isinstance(goal, Absent):
        permanents = (
            hero.agent_permanents if goal.side == "hero" else hero.opponent_permanents
        )
        return all(perm.characteristics.name != goal.card for perm in permanents)
    assert isinstance(goal, LifeAtLeast)
    return hero.agent.life >= goal.life


def solved(play: Play, position: Position) -> bool:
    """Judge the turn boundary, overruling the goal on a timely game win."""
    if not finished(play, position):
        raise ValueError("cannot judge a live position before its horizon")
    terminal = (
        play.obs.game_over and play.obs.turn.turn_number <= position.horizon_turns
    )
    if terminal and play.env.winner_index() == HERO:
        return True
    hero = play.horizon_board
    if hero is None:
        hero = (
            play.obs
            if play.obs.agent.player_index == HERO
            else play.env.observation_for_player(HERO)
        )
    return meets_goal(position.goal, hero, terminal=terminal)


def passive_action(obs: managym.Observation) -> int:
    for index, action in enumerate(obs.action_space.actions):
        if (
            action.action_type
            in (
                managym.ActionEnum.PRIORITY_PASS_PRIORITY,
                managym.ActionEnum.DECLINE_CHOICE,
            )
            or action.declared is False
        ):
            return index
    raise PositionError(
        f"pass continuation cannot answer {obs.action_space.action_space_type}"
    )


def horizon_board(cuts: list[managym.Env], horizon: int) -> managym.Observation:
    for cut in reversed(cuts):
        hero = cut.observation_for_player(HERO)
        if (
            hero.turn.turn_number == horizon
            and hero.turn.step == managym.StepEnum.ENDING_CLEANUP
        ):
            return hero
    raise PositionError(f"no native cleanup position for turn {horizon}")


def step_position(play: Play, index: int, position: Position) -> Play:
    board_goal = checks_board(position.goal)
    watch_draws = play.drew is False
    if board_goal or watch_draws:
        # Forced passes may cross the deadline and resolve the next upkeep
        # within one step. The last cleanup cut belongs to the measured turn.
        play.env.enable_presentation()
    obs = play.env.step(index)[0]
    board = None
    drew = play.drew
    if board_goal or watch_draws:
        cuts = play.env.take_presentation_positions()
        if board_goal and obs.turn.turn_number > position.horizon_turns:
            board = horizon_board(cuts, position.horizon_turns)
        if watch_draws:
            drew = has_draw(obs, position.horizon_turns)
            if not drew and obs.turn.turn_number > play.obs.turn.turn_number:
                drew = any(
                    has_draw(cut.observation_for_player(HERO), position.horizon_turns)
                    for cut in cuts
                )
    return replace(play, obs=obs, horizon_board=board, drew=drew)


def has_draw(obs: managym.Observation, horizon: int) -> bool:
    return obs.turn.turn_number <= horizon and bool(
        obs.agent.turn_history.cards_drawn or obs.opponent.turn_history.cards_drawn
    )


def commit(play: Play, index: int, position: Position) -> Play:
    """Step the owned environment in place and retain the selected offer."""
    actions = play.obs.action_space.actions
    if index < 0 or index >= len(actions):
        raise PositionError(f"solver chose {index} from {len(actions)} offered actions")
    evidence = action_evidence(play.obs, index, actions[index], subjects(play.obs))
    return replace(step_position(play, index, position), line=(*play.line, evidence))


def play_hero_action(play: Play, index: int, position: Position) -> Play:
    """Play the hero offer and all villain replies up to the next hero decision.

    A fork keeps the inputs to the stateful heuristic so its combat plans
    can be reconstructed independently of the choices made on siblings.
    """
    play = commit(play, index, position)
    heuristic = None
    script = position.villain.script
    while not finished(play, position) and play.obs.agent.player_index == VILLAIN:
        if play.villain_choices < len(script):
            index = resolve_choice(play.obs, script[play.villain_choices])
        elif position.villain.then == "pass":
            index = passive_action(play.obs)
        else:
            if heuristic is None:
                heuristic = managym.Heuristic()
                for prior in play.villain_history:
                    heuristic.select_action(prior)
            index = heuristic.select_action(play.obs)
            play = replace(play, villain_history=(*play.villain_history, play.obs))
        play = replace(
            commit(play, index, position), villain_choices=play.villain_choices + 1
        )
    return play


def play_line(play: Play, position: Position, line: Line) -> Play:
    for choice in line:
        if finished(play, position):
            raise PositionError(
                f"position ended before {choice.model_dump_json(exclude_none=True)}"
            )
        play = play_hero_action(play, resolve_choice(play.obs, choice), position)
    return play


def continuation(kind: Continuation) -> Solver:
    if kind == "pass":
        return lambda _env, obs: passive_action(obs)
    heuristic = managym.Heuristic()
    return lambda _env, obs: heuristic.select_action(obs)


def finish(play: Play, position: Position, solver: Solver) -> Play:
    while not finished(play, position):
        if len(play.line) >= 2_000:
            raise PositionError(f"{position.key}: exceeded 2,000 decisions")
        play = play_hero_action(play, solver(play.env, play.obs), position)
    return play
