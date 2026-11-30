"""Conditional hand mass and learning across the native-row checkpoint path."""

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from manabot.backends.torch.hand_prediction import (
    OpponentHandPredictor,
    load_hand_predictor,
    save_hand_predictor,
)
from manabot.backends.torch.hand_prediction_fit import train_steps
from manabot.backends.torch.policy import ActorCritic
from manabot.belief.deck_belief import format_cards
from manabot.belief.hand_checkpoint import read_hand_predictor_metadata
from manabot.belief.hand_prediction import (
    MAX_EXACT_STATES,
    draw_hidden_hands,
    hand_conditions,
    hand_encoder_config,
    hand_likelihood,
    physical_hand_nll,
)
from manabot.belief.hand_trajectories import (
    extract_hand_trajectory,
    observation_rows,
)
from manabot.env.observation import ObservationSpace, encode_policy_batch
from manabot.infra.config import ModelConfig, ObservationConfig
from manabot.policy.checkpoint import read_safetensors
import managym
from managym.recording import GameEnd, GameInputs, PlayerSetup


@pytest.mark.parametrize("fallback", [False, True])
def test_multiset_likelihood_equals_physical_deal(fallback: bool) -> None:
    # Both cases include repeated copies; the fallback has more than 512 states.
    target = np.ones(11, dtype=np.int32) if fallback else np.array([2, 1, 0])
    if fallback:
        target[0] = 2
        assert np.prod(target + 1) > MAX_EXACT_STATES
    available = target + np.arange(len(target)) + 1

    def next_logp(partial: np.ndarray) -> np.ndarray:
        left = available - partial
        with np.errstate(divide="ignore"):
            return np.log(left) - np.log(left.sum(axis=1, keepdims=True))

    result = hand_likelihood(available, target, next_logp, rng=np.random.default_rng(7))
    assert result.exact is not fallback
    assert result.nll == pytest.approx(physical_hand_nll(available, target), abs=1e-12)


def test_multiset_likelihood_sums_two_different_orders() -> None:
    def next_logp(partial: np.ndarray) -> np.ndarray:
        rows = {
            (0, 0, 0): [0.25, 0.5, 0.25],
            (1, 0, 0): [0.1, 0.2, 0.7],
            (0, 1, 0): [0.4, 0.0, 0.6],
        }
        with np.errstate(divide="ignore"):
            return np.log([rows[tuple(row)] for row in partial])

    likelihood = hand_likelihood(
        np.array([2, 1, 1]),
        np.array([1, 1, 0]),
        next_logp,
        rng=np.random.default_rng(0),
    )
    assert np.exp(-likelihood.nll) == pytest.approx(0.25 * 0.2 + 0.5 * 0.4)


def closed_game() -> GameInputs:
    players = [
        managym.PlayerConfig(
            "viewer", {"Plains": 20, "Forest": 20}, {}, world=managym.WORLD_SETUP
        ),
        managym.PlayerConfig(
            "opponent", {"Island": 28, "Mountain": 12}, {}, world=managym.WORLD_SETUP
        ),
    ]
    env = managym.Env(seed=7, skip_trivial=True)
    env.reset(managym.GameSetup(players, decklists="closed"))
    actions = []
    for _ in range(400):
        actions.append(0)
        _, _, done, truncated, _ = env.step(0)
        assert not truncated
        if done:
            return GameInputs(
                seed=7,
                players=[PlayerSetup.retain(player, "closed") for player in players],
                actions=actions,
                end=GameEnd(status="complete", winner=env.winner_index()),
            )
    raise AssertionError("fixture did not finish")


@pytest.mark.parametrize("memory", [False, True])
def test_train_and_load_predictor_through_native_rows(
    tmp_path: Path, memory: bool
) -> None:
    fmt = managym.format.Limited.of_boosters(["tla"])
    cards = format_cards(fmt)
    rng = np.random.default_rng(7)
    observation = ObservationConfig(
        max_decision_records=512 if memory else 0,
        max_decision_references=8192 if memory else 0,
        max_decision_reference_details=8192 if memory else 0,
        max_decision_members=16384 if memory else 0,
    )
    space = ObservationSpace(observation)
    config = hand_encoder_config(
        ModelConfig(
            world=managym.WORLD_SETUP,
            decision_memory="gru" if memory else "none",
            policy_film=memory,
        ),
        hidden_dim=32,
    )
    game = closed_game()
    trajectory = extract_hand_trajectory(
        game,
        cards,
        space,
        game_key="test",
        rng=rng,
        skip_trivial=True,
        roots_per_seat=2,
    )
    assert trajectory is not None and len(trajectory.roots) == 4
    incomplete = game.model_copy(update={"actions": game.actions[:-1]})
    assert (
        extract_hand_trajectory(
            incomplete,
            cards,
            space,
            game_key="short",
            rng=rng,
            skip_trivial=True,
            roots_per_seat=1,
        )
        is None
    )
    root = trajectory.roots[0]
    rows = observation_rows(space, [root.observation])
    model = OpponentHandPredictor(ActorCritic(space, config), cards)
    prepared = model.prepare(rows)
    columns = model.encoder.semantic_cards.definition_rows[model.format_columns + 1]
    assert (
        prepared.programs is not None
        and torch.isin(columns, prepared.programs.rows).all()
    )
    assert (prepared.memory is not None) is memory

    def next_logp(partial: np.ndarray) -> np.ndarray:
        with torch.no_grad():
            encoded = model.encode(prepared)
            return model.next_card(
                encoded,
                np.zeros(len(partial), dtype=np.int64),
                root.conditions,
                partial,
            )

    partial = np.zeros_like(root.target[None])
    initial = next_logp(partial)
    likelihood = hand_likelihood(
        root.conditions.available, root.target, next_logp, rng=rng
    )
    assert likelihood.nll == pytest.approx(
        physical_hand_nll(root.conditions.available, root.target), abs=2e-6
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-2)
    assert np.isfinite(train_steps(model, optimizer, trajectory.roots, rng, steps=2))
    trained = next_logp(partial)
    assert (
        np.max(np.abs(trained[np.isfinite(trained)] - initial[np.isfinite(initial)]))
        > 1e-4
    )

    path = tmp_path / "hands.safetensors"
    save_hand_predictor(model, path)
    metadata = read_hand_predictor_metadata(path)
    assert metadata.keys == cards.keys
    tensors, _ = read_safetensors(path)
    assert "hand.score.weight" in tensors
    assert not any(
        name.startswith(("policy_head.", "value_head.", "policy_film."))
        for name in tensors
    )
    loaded = load_hand_predictor(path, fmt)
    with torch.no_grad():
        encoded = loaded.encode(loaded.prepare(rows))
    np.testing.assert_array_equal(
        trained, loaded.next_card(encoded, np.array([0]), root.conditions, partial)
    )


def test_inadmissible_observations_are_counted_and_skipped() -> None:
    cards = format_cards(managym.format.Limited.of_boosters(["tla"]))
    trajectory = extract_hand_trajectory(
        closed_game(),
        cards,
        ObservationSpace(ObservationConfig(max_cards_per_player=4)),
        game_key="overflow",
        rng=np.random.default_rng(7),
    )
    assert trajectory is not None
    assert trajectory.capacity_overflows > 0


def test_closed_root_keeps_hidden_cards_out_of_model_inputs() -> None:
    cards = format_cards(managym.format.Limited.of_boosters(["tla"]))
    space = ObservationSpace()
    players = [
        managym.PlayerConfig("viewer", {"Plains": 40}, {}, world=managym.WORLD_SETUP),
        managym.PlayerConfig("opponent", {"Island": 40}, {}, world=managym.WORLD_SETUP),
    ]
    proposed = {"Forest": 20, "Mountain": 20}
    observations = []
    actual = []
    drawn = []
    for opponent in ("Island", "Swamp"):
        env = managym.Env(seed=7)
        players[1] = managym.PlayerConfig(
            "opponent", {opponent: 40}, {}, world=managym.WORLD_SETUP
        )
        obs, _ = env.reset(managym.GameSetup(players, decklists="closed"))
        if obs.agent.player_index != 0:
            obs, _, _, _, _ = env.step(0)
        assert obs.agent.player_index == 0
        actual.append(dict(env.hand_snapshot(1).cards))
        observations.append(encode_policy_batch(space, [obs]).to_bytes())
        branch = env.hypothesize_decklist(
            env.known_decklist(0), managym.Deck(proposed, {}), 11
        )
        constraints = branch.hidden_hand_constraints_json(0)
        result = hand_conditions(cards, proposed, constraints)
        assert result is not None
        conditions, size = result

        def physical(_: np.ndarray, partial: np.ndarray) -> np.ndarray:
            with np.errstate(divide="ignore"):
                return np.log(conditions.available - partial)

        sample = draw_hidden_hands(
            conditions.available[None],
            np.array([size]),
            physical,
            np.random.default_rng(4),
        )[0]
        hand = {
            name: int(count)
            for name, count in zip(cards.names, sample, strict=True)
            if count
        }
        materialized = branch.materialize_sampled_hand(0, constraints, hand, 11)
        assert dict(materialized.hand_snapshot(1).cards) == hand
        drawn.append(hand)
        assert (
            hand_conditions(
                cards,
                proposed,
                json.dumps({**json.loads(constraints), "retained_selection": True}),
            )
            is None
        )
    assert actual[0] != actual[1]
    assert observations[0] == observations[1]
    assert drawn[0] == drawn[1]
