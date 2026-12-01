"""Opponent-hand heads: physical deal at init, batching, Fisher DP and checkpoints."""

from pathlib import Path

import numpy as np
import pytest
import torch

from manabot.backends.torch.hand_heads import (
    HEADS,
    HeadKind,
    fisher_log_partition,
    fisher_log_weights,
    fisher_nll,
)
from manabot.backends.torch.hand_prediction import (
    OpponentHandPredictor,
    load_hand_predictor,
    save_hand_predictor,
)
from manabot.backends.torch.hand_prediction_fit import train_steps
from manabot.backends.torch.policy import ObjectEncoder
from manabot.belief.fisher import log_partition, multiset_nll
from manabot.belief.hand_checkpoint import read_hand_predictor_metadata
from manabot.belief.hand_prediction import (
    HandBeliefTraining,
    HandInputs,
    LearnedHandBelief,
    hand_conditions,
    physical_hand_nll,
)
from manabot.belief.hand_trajectories import HandTrajectoryRoot, extract_hand_trajectory
from manabot.env.observation import ObservationSpace
from manabot.infra.config import ModelConfig
from manabot.policy.spans import ObservationSelection
import managym
from tests.belief.test_hand_prediction import closed_game

ARMS: list[tuple[HeadKind, bool]] = [(head, False) for head in HEADS] + [
    ("fisher", True)
]


def roots() -> tuple[ObservationSpace, list[HandTrajectoryRoot]]:
    space = ObservationSpace()
    trajectory = extract_hand_trajectory(
        closed_game(),
        space,
        game_key="test",
        rng=np.random.default_rng(7),
        skip_trivial=True,
        roots_per_seat=2,
    )
    assert trajectory is not None
    return space, list(trajectory.roots)


def predictor(
    space: ObservationSpace, head: HeadKind, deck_attention: bool
) -> OpponentHandPredictor:
    torch.manual_seed(0)
    config = HandBeliefTraining(
        hidden_dim=16, num_attention_heads=2, attention_layers=1
    ).encoder_config(ModelConfig(world=managym.WORLD_SETUP))
    return OpponentHandPredictor(
        ObjectEncoder(space, config), head=head, deck_attention=deck_attention
    ).eval()


@pytest.mark.parametrize(("head", "deck_attention"), ARMS)
def test_every_head_starts_as_the_physical_deal(
    head: HeadKind, deck_attention: bool
) -> None:
    space, found = roots()
    model = predictor(space, head, deck_attention)
    for root in found:
        inputs = HandInputs.batch([root.conditions])
        encoded = model.encode_for_sampling(root.observation, inputs.definition_ids)
        nll = model.nll(encoded, 0, inputs, root.target, np.random.default_rng(0))
        assert nll.nll == pytest.approx(
            physical_hand_nll(root.conditions.available, root.target), abs=2e-5
        )


@pytest.mark.parametrize(("head", "deck_attention"), ARMS)
def test_trained_head_scores_a_deck_alone_as_in_a_batch(
    tmp_path: Path, head: HeadKind, deck_attention: bool
) -> None:
    space, found = roots()
    model = predictor(space, head, deck_attention)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-2)
    assert np.isfinite(
        train_steps(model, optimizer, found, np.random.default_rng(1), steps=3)
    )
    path = tmp_path / "hands.safetensors"
    save_hand_predictor(model, path)
    metadata = read_hand_predictor_metadata(path)
    assert (metadata.head, metadata.deck_attention) == (head, deck_attention)
    loaded = load_hand_predictor(path)
    assert (loaded.head, loaded.deck_attention) == (head, deck_attention)

    root = found[0]
    alone = HandInputs.batch([root.conditions])
    # Search encodes a root once for every proposed deck: the deck's score
    # must not depend on which other decks share the candidate rows.
    decks = HandInputs.batch([other.conditions for other in found])
    single = loaded.encode_for_sampling(root.observation, alone.definition_ids)
    shared = loaded.encode_for_sampling(root.observation, decks.definition_ids)
    rng = np.random.default_rng(0)
    first = loaded.nll(single, 0, alone, root.target, rng)
    second = loaded.nll(shared, 0, alone, root.target, np.random.default_rng(0))
    assert first.nll == pytest.approx(second.nll, abs=1e-5)
    trained = model.encode_for_sampling(root.observation, alone.definition_ids)
    assert model.nll(
        trained, 0, alone, root.target, np.random.default_rng(0)
    ).nll == pytest.approx(first.nll, abs=1e-5)
    physical = physical_hand_nll(root.conditions.available, root.target)
    assert first.nll != pytest.approx(physical, abs=1e-6)


def test_paired_boards_in_one_encoding_stay_per_root() -> None:
    space, found = roots()
    model = predictor(space, "cross_attention", False)
    for parameter in model.hand.parameters():
        torch.nn.init.normal_(parameter, std=0.2)
    rows = ObservationSelection.concatenate([root.observation for root in found])
    inputs = HandInputs.batch([root.conditions for root in found])
    together = model.encode_for_sampling(rows, inputs.definition_ids)
    for i, root in enumerate(found):
        alone = HandInputs.batch([root.conditions])
        single = model.encode_for_sampling(root.observation, alone.definition_ids)
        expected = model.nll(single, 0, alone, root.target, np.random.default_rng(0))
        actual = model.nll(together, i, alone, root.target, np.random.default_rng(0))
        assert actual.nll == pytest.approx(expected.nll, abs=1e-5)


@pytest.mark.parametrize("head", ["film", "fisher"])
def test_check_raising_mid_draw_stops_sampling(head: HeadKind) -> None:
    space, found = roots()
    model = predictor(space, head, False)
    model.identity = "test"
    belief = LearnedHandBelief(model)
    root = max(found, key=lambda r: r.conditions.hidden_size)
    env = managym.Env(seed=0, skip_trivial=True)
    observation, _ = env.reset(closed_game().setup())
    calls = 0

    def check() -> None:
        nonlocal calls
        calls += 1
        if calls == 3:
            raise RuntimeError("cancelled")

    with pytest.raises(RuntimeError, match="cancelled"):
        belief.sample(observation, [root.conditions] * 2, seed=0, check=check)
    assert calls == 3


def one_copy_deck() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    available = torch.tensor([[1.0, 3.0, 0.0, 2.0], [1.0, 1.0, 1.0, 1.0]])
    sizes = torch.tensor([4.0, 2.0])
    targets = torch.tensor([[1, 2, 0, 1], [0, 1, 1, 0]])
    generator = torch.Generator().manual_seed(3)
    steps = torch.randn((2, 4, 4), generator=generator)
    potentials = torch.cat((torch.zeros(2, 4, 1), steps.cumsum(-1)), dim=-1)
    return available, potentials.requires_grad_(), sizes, targets


def test_torch_fisher_matches_host_dp_with_finite_gradients() -> None:
    available, potentials, sizes, targets = one_copy_deck()
    nll = fisher_nll(available, potentials, sizes, targets)
    host = multiset_nll(
        available.long().numpy(),
        potentials.detach().double().numpy(),
        sizes.long().numpy(),
        targets.numpy(),
    )
    np.testing.assert_allclose(nll.detach().numpy(), host, rtol=0, atol=1e-5)
    log_z = fisher_log_partition(
        fisher_log_weights(available, potentials, sizes), sizes
    )
    np.testing.assert_allclose(
        log_z.detach().numpy(),
        log_partition(
            available.long().numpy(),
            potentials.detach().double().numpy(),
            sizes.long().numpy(),
        ),
        rtol=0,
        atol=1e-5,
    )
    nll.sum().backward()
    assert potentials.grad is not None
    assert torch.isfinite(potentials.grad).all()
    # Counts a card cannot reach get no gradient.
    assert (potentials.grad[0, 0, 2:] == 0).all()


@pytest.mark.parametrize(("head", "deck_attention"), ARMS)
def test_hidden_hand_never_reaches_any_head(
    head: HeadKind, deck_attention: bool
) -> None:
    """Two roots that differ only in the opponent's hidden hand draw alike."""
    space = ObservationSpace()
    model = predictor(space, head, deck_attention)
    for parameter in model.hand.parameters():
        torch.nn.init.normal_(parameter, std=0.2)
    model.identity = "test"
    belief = LearnedHandBelief(model)
    proposed = {"Forest": 19, "Mountain": 20, "Ajani's Pridemate": 1}
    viewer = managym.PlayerConfig(
        "viewer", {"Plains": 40}, {}, world=managym.WORLD_SETUP
    )
    hands = []
    draws = []
    for opponent in ("Island", "Swamp"):
        env = managym.Env(seed=7)
        players = [
            viewer,
            managym.PlayerConfig(
                "opponent", {opponent: 40}, {}, world=managym.WORLD_SETUP
            ),
        ]
        obs, _ = env.reset(managym.GameSetup(players, decklists="closed"))
        if obs.agent.player_index != 0:
            obs, _, _, _, _ = env.step(0)
        hands.append(dict(env.hand_snapshot(1).cards))
        branch = env.hypothesize_decklist(
            env.known_decklist(0), managym.Deck(proposed, {}), 11
        )
        conditions = hand_conditions(proposed, branch.hidden_hand_constraints_json(0))
        assert conditions is not None
        draws.append(belief.sample(obs, [conditions] * 3, seed=5))
    assert hands[0] != hands[1]
    assert draws[0] == draws[1]
