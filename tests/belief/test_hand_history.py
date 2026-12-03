"""Viewer history is fixed at the root of a completed closed-game replay."""

from dataclasses import replace

import numpy as np
import torch

from experiments.hand_sensitivity import hand, redraw
from experiments.offline_hand_belief import (
    Config,
    history_prefix,
    make_history_model,
    seats,
    tag_roots,
)
from experiments.planted_hand_tell import QUENCH, planted_choice
from experiments.tla_frontier import OBSERVATION
from manabot.belief.deck_gameplay import replay_closed_game
from manabot.belief.hand_prediction import HandInputs
from manabot.belief.hand_trajectories import extract_hand_trajectory
from manabot.env.observation import ObservationSpace
import managym
from managym.enums import ActionEnum, PhaseEnum
from managym.recording import GameEnd, GameInputs
from tests.belief.test_hand_prediction import closed_game


def alternate_game(game: GameInputs) -> tuple[GameInputs, int]:
    env = managym.Env(seed=game.seed, skip_trivial=True)
    obs, _ = env.reset(game.setup())
    actions: list[int] = []
    first_difference = -1
    for index in range(len(game.actions) + 100):
        legal = obs.action_space.actions
        action = 0
        if index >= 8 and first_difference < 0 and len(legal) > 1:
            action = 1
            first_difference = index
        actions.append(action)
        obs, _, done, truncated, _ = env.step(action)
        assert not truncated
        if done:
            assert first_difference >= 8
            return game.model_copy(
                update={
                    "actions": actions,
                    "end": GameEnd(status="complete", winner=env.winner_index()),
                }
            ), first_difference
    raise AssertionError("alternative suffix did not finish")


@torch.no_grad()
def test_replay_suffix_cannot_change_root_tokens() -> None:
    game = closed_game()
    alternate, fork = alternate_game(game)
    space = ObservationSpace(OBSERVATION)
    first, second = (
        extract_hand_trajectory(
            journal,
            space,
            game_key="prefix",
            rng=np.random.default_rng(0),
            roots_per_seat=256,
            capture_history=True,
        )
        for journal in (game, alternate)
    )
    assert first is not None and second is not None
    root = max(
        (root for root in first.roots if root.decision_index <= fork),
        key=lambda root: root.decision_index,
    )
    other_root = next(
        candidate
        for candidate in second.roots
        if candidate.decision_index == root.decision_index
    )
    first_seat = next(
        seat for seat in seats([first]) if any(r is root for r in seat.roots)
    )
    second_seat = next(
        seat for seat in seats([second]) if any(r is other_root for r in seat.roots)
    )
    steps = history_prefix(first_seat, (root,), "keyframes_plus_log")
    changed = history_prefix(second_seat, (other_root,), "keyframes_plus_log")
    assert len(steps) > 1
    assert sum(len(step.delta.header["kind"]) for step in steps) > 0
    assert steps[-1].observation is root.observation
    assert changed[-1].observation is other_root.observation
    assert np.array_equal(root.target, other_root.target)
    for original, alternative in zip(steps, changed, strict=True):
        assert original.delta.cursor == alternative.delta.cursor
        assert (
            original.observation.batch.to_bytes()
            == alternative.observation.batch.to_bytes()
        )
        assert original.delta.boards.to_bytes() == alternative.delta.boards.to_bytes()

    model = make_history_model(space, "keyframes_plus_log", "cpu").eval()
    candidates = HandInputs.batch([root.conditions]).definition_ids
    tokens, _ = model.tokenize(steps, candidates)
    other, _ = model.tokenize(changed, candidates)
    assert torch.equal(tokens.decisions, other.decisions)
    assert tokens.values.numpy().tobytes() == other.values.numpy().tobytes()

    # Even when several roots share one Transformer pass, a later decision
    # cannot change the readout at an earlier root.
    # Each public group and its following keyframe belong to the same decision.
    ends = tokens.ends([step.decision_index for step in steps])
    assert (
        ends.tolist()
        == np.cumsum([len(step.delta.header["kind"]) + 1 for step in steps]).tolist()
    )
    end = ends[-1:]
    future = torch.randn(4, tokens.values.shape[-1])
    extended = torch.cat((tokens.values, future))
    torch.testing.assert_close(
        model.contexts(tokens.values, end), model.contexts(extended, end)
    )


def test_sparse_roots_join_to_their_own_history_and_passes() -> None:
    trajectory = extract_hand_trajectory(
        closed_game(),
        ObservationSpace(OBSERVATION),
        game_key="sparse",
        rng=np.random.default_rng(0),
        roots_per_seat=4,
        capture_history=True,
    )
    assert trajectory is not None
    by_seat = seats([trajectory])
    assert len(by_seat) == 2
    assert sum(len(seat.roots) for seat in by_seat) == len(trajectory.roots)
    for seat in by_seat:
        assert 1 < len(seat.roots) < len(seat.steps)
        current = history_prefix(seat, seat.roots, "none")
        assert [step.decision_index for step in current] == [
            root.decision_index for root in seat.roots
        ]
        assert all(
            step.observation is root.observation
            for step, root in zip(current, seat.roots, strict=True)
        )
        tagged = tag_roots(seat)
        assert [entry.root.decision_index for entry in tagged] == [
            root.decision_index for root in seat.roots
        ]
        assert any(entry.mana_at_pass is not None for entry in tagged)


def test_planted_enables_instant_rich_config() -> None:
    assert Config(policy="planted").instant_rich
    assert Config(policy="planted", instant_rich=False).instant_rich
    assert not Config(policy="heuristic").instant_rich
    assert Config(policy="heuristic", instant_rich=True).instant_rich


def test_recorded_land_choice_uses_policy_definition_id() -> None:
    game = closed_game()
    space = ObservationSpace(OBSERVATION)
    decision, card = next(
        (index, card)
        for index, _, obs, action in replay_closed_game(game, skip_trivial=True)
        if int(obs.action_space.actions[action].action_type)
        == ActionEnum.PRIORITY_PLAY_LAND
        for card in obs.agent_cards
        if card.id in obs.action_space.actions[action].focus
    )
    trajectory = extract_hand_trajectory(
        game,
        space,
        game_key="land",
        rng=np.random.default_rng(0),
        capture_history=True,
        capture_choices=True,
    )
    assert trajectory is not None
    step = next(
        step
        for seat in trajectory.history
        for step in seat
        if step.decision_index == decision
    )
    assert step.action is not None
    assert step.action.definitions == (card.registry_key + 1, 0)


@torch.no_grad()
def test_leak_ceiling_uses_only_past_opponent_choices() -> None:
    space = ObservationSpace(OBSERVATION)
    trajectory = extract_hand_trajectory(
        closed_game(),
        space,
        game_key="ceiling",
        rng=np.random.default_rng(0),
        capture_history=True,
        capture_choices=True,
    )
    assert trajectory is not None
    seat = seats([trajectory])[0]
    root = seat.roots[-1]
    history = history_prefix(seat, (root,), "leak_ceiling")
    opponent = [step for step in history if step.action is not None]
    assert opponent
    assert history[-1].observation is root.observation
    assert history[-1].action is None
    assert [step.decision_index for step in opponent] == [
        step.decision_index
        for step in seat.opponent_steps
        if step.decision_index < root.decision_index
    ]
    model = make_history_model(space, "leak_ceiling", "cpu").eval()
    candidates = HandInputs.batch([root.conditions]).definition_ids
    tokens, _ = model.tokenize(history, candidates)
    assert len(tokens.values) == len(history) + len(opponent)
    altered = replace(
        seat,
        opponent_steps=tuple(
            replace(step, action=None)
            if step.decision_index > root.decision_index
            else step
            for step in seat.opponent_steps
        ),
    )
    other, _ = model.tokenize(
        history_prefix(altered, (root,), "leak_ceiling"), candidates
    )
    torch.testing.assert_close(tokens.values, other.values, rtol=0, atol=0)


def test_hand_redraw_changes_hand_without_mutating_the_replay() -> None:
    game = closed_game()
    _, env, original, _ = next(replay_closed_game(game, skip_trivial=True))
    actor = original.agent.player_index
    deck = managym.Deck(game.players[actor].decklist, game.players[actor].sideboard)
    digest = env.state_digest()
    draws = [redraw(env, original, deck, seed) for seed in range(8)]
    assert all(draw is not None for draw in draws)
    assert any(draw is not None and hand(draw) != hand(original) for draw in draws)
    for draw in draws:
        assert draw is not None
        assert hand(draw).total() == hand(original).total()
        assert draw.turn.turn_number == original.turn.turn_number
        assert draw.agent.player_index == actor
    assert env.state_digest() == digest


def test_planted_quench_passes_instead_of_spending_the_reserve() -> None:
    decks = [
        managym.PlayerConfig("blue", {"Island": 17, QUENCH: 6, "Gran-Gran": 17}),
        managym.PlayerConfig("green", {"Forest": 40}),
    ]
    env = managym.Env(seed=7, skip_trivial=False)
    obs, _ = env.reset(managym.GameSetup(decks, decklists="closed"))
    for _ in range(30):
        if (
            obs.agent.player_index == 0
            and int(obs.turn.phase) == PhaseEnum.PRECOMBAT_MAIN
            and any(
                int(action.action_type) == ActionEnum.PRIORITY_PASS_PRIORITY
                for action in obs.action_space.actions
            )
        ):
            break
        obs, *_ = env.step(0)
    env.scenario_force_battlefield(0, "Island", ready=True)
    env.scenario_force_battlefield(0, "Island", ready=True)
    for holds_quench in (True, False):
        env.scenario_clear_hand(0)
        env.scenario_force_card_in_hand(0, "Gran-Gran")
        if holds_quench:
            env.scenario_force_card_in_hand(0, QUENCH)
        obs = env.scenario_refresh()
        cast = next(
            i
            for i, action in enumerate(obs.action_space.actions)
            if int(action.action_type) == ActionEnum.PRIORITY_CAST_SPELL
        )
        decision = planted_choice(obs, lambda _: cast)
        expected = (
            ActionEnum.PRIORITY_PASS_PRIORITY
            if holds_quench
            else ActionEnum.PRIORITY_CAST_SPELL
        )
        assert int(obs.action_space.actions[decision].action_type) == expected
