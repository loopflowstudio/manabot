"""Viewer history is fixed at the root of a completed closed-game replay."""

import numpy as np
import torch

from experiments.offline_hand_belief import make_history_model
from experiments.tla_frontier import OBSERVATION
from manabot.belief.hand_prediction import HandInputs
from manabot.belief.hand_trajectories import extract_hand_trajectory
from manabot.env.observation import ObservationSpace
import managym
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
    steps = first.history[root.viewer][: root.step + 1]
    changed = second.history[root.viewer][: root.step + 1]
    assert len(steps) > 1
    assert sum(len(step.delta.header["kind"]) for step in steps) > 0
    assert first.history[root.viewer][root.step].observation is root.observation
    other_root = next(
        candidate
        for candidate in second.roots
        if candidate.decision_index == root.decision_index
    )
    assert (other_root.viewer, other_root.step) == (root.viewer, root.step)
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
    assert torch.equal(tokens.steps, other.steps)
    assert tokens.values.numpy().tobytes() == other.values.numpy().tobytes()

    # Even when several roots share one Transformer pass, a later decision
    # cannot change the readout at an earlier root.
    end = torch.tensor([len(tokens.values)])
    future = torch.randn(4, tokens.values.shape[-1])
    extended = torch.cat((tokens.values, future))
    torch.testing.assert_close(
        model.contexts(tokens.values, end), model.contexts(extended, end)
    )
