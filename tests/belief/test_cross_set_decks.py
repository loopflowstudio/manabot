"""Behavior of the Torch deck hypothesizer on a shared card axis."""

from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pytest
import torch

from manabot.backends.torch.deck_hypothesis import (
    OpponentDeckHypothesizer,
    load_deck_hypothesizer,
    save_deck_hypothesizer,
)
from manabot.backends.torch.deck_hypothesis_fit import (
    create_deck_hypothesis_trainer,
    ingest_trajectories,
    rao_blackwell_loss,
    restore_trainer_state,
    save_trainer_state,
    train_steps,
)
from manabot.belief.deck_belief import format_cards
from manabot.belief.deck_gameplay import GameTrajectory
from manabot.belief.deck_hypothesis import DeckBeliefTraining, member_format
import managym

MEMBER_CARDS = ("Combustion Technique", "Badgermole Cub", "Sozin's Comet")


def union_format(*extra: str) -> managym.format.Constructed:
    return managym.format.Constructed([*MEMBER_CARDS, *extra], min_cards=8)


@pytest.fixture(autouse=True)
def one_torch_thread() -> Iterator[None]:
    old = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield
    finally:
        torch.set_num_threads(old)


@pytest.fixture
def model() -> OpponentDeckHypothesizer:
    members = tuple(
        member_format(name, managym.format.Constructed([name], min_cards=8))
        for name in MEMBER_CARDS
    )
    return OpponentDeckHypothesizer(
        union_format(),
        members=members,
        sem_dim=8,
        card_dim=16,
        hidden_dim=32,
        context_dim=8,
        dropout=0.0,
        card_dropout=0.0,
    ).eval()


def test_every_entry_requires_a_valid_member_even_without_draws(
    model: OpponentDeckHypothesizer,
) -> None:
    zero = np.zeros((1, model.num_cards), dtype=np.int32)
    t = torch.from_numpy(zero).float()
    r = np.zeros(1, dtype=np.int32)
    for member in (None, -1, 3, True, 0.5):
        with pytest.raises(ValueError, match="member"):
            model.record_decks(zero[:0], member=member)
        with pytest.raises(ValueError, match="member"):
            model.forward_logits(t, t, t.sum(dim=1), t, member=member)
        with pytest.raises(ValueError, match="member"):
            model.next_card(zero, zero, member=member)
        with pytest.raises(ValueError, match="member"):
            model.sample(zero, r, zero, seed=0, member=member)
        with pytest.raises(ValueError, match="member"):
            model.order_bound_losses(zero, zero, zero, member=member)


def test_legality_is_owned_by_the_selected_member(
    model: OpponentDeckHypothesizer,
) -> None:
    known = np.zeros((1, model.num_cards), dtype=np.int32)
    caps = np.full_like(known, 4)
    mask = model.member_mask[1].numpy()
    probabilities = model.next_card(known, caps, member=1)
    assert (probabilities[:, mask] > 0).all()
    assert not probabilities[:, ~mask].any()
    residual = model.sample(known, np.array([8]), caps, seed=0, member=1)
    assert residual.sum() == 8
    assert (residual <= caps).all()
    assert not residual[:, ~mask].any()
    losses = model.order_bound_losses(known, residual, caps, perms=2, member=1)
    assert np.isfinite(losses).all()
    residual[0, np.flatnonzero(~mask)[0]] = 1
    assert np.isposinf(
        model.order_bound_losses(known, residual, caps, perms=2, member=1)
    ).all()
    with pytest.raises(ValueError, match="outside its member"):
        model.record_decks(residual, member=1)
    caps[:, mask] = 0
    assert not model.next_card(known, caps, member=1).any()
    with pytest.raises(ValueError, match="capacities"):
        model.sample(known, np.array([1]), caps, seed=0, member=1)


def test_dropped_member_is_exactly_unseen_without_changing_other_members(
    model: OpponentDeckHypothesizer, monkeypatch: pytest.MonkeyPatch
) -> None:
    cards = format_cards(union_format())
    mountain = cards.names.index("Mountain")
    red = cards.counts({"Mountain": 7, MEMBER_CARDS[0]: 1})[None, :]
    green = cards.counts({"Mountain": 6, MEMBER_CARDS[1]: 2})[None, :]
    model.record_decks(red, member=0)
    known = torch.zeros((1, model.num_cards))
    known[0, mountain] = 2
    remaining = torch.tensor([6.0])
    cap = torch.full_like(known, 8.0)

    def logits(member: int) -> torch.Tensor:
        with torch.no_grad():
            return model.forward_logits(
                known, torch.zeros_like(known), remaining, cap, member=member
            )

    with torch.no_grad():
        # Exercise a learned set vector as well as the prior.
        assert not model.format_to_trunk.weight.any()
        model.format_to_trunk.weight.fill_(0.1)
    unseen = logits(1)
    with torch.no_grad():
        # Perturb both shared basics and every exclusive card.
        for param in (model.id_in, model.id_out, model.id_bias, model.copy_id):
            param.add_(
                torch.arange(model.num_cards).view(-1, *([1] * (param.ndim - 1))) + 1
            )
    assert torch.equal(unseen, logits(1))
    retained = logits(0)
    model.record_decks(green, member=1)
    assert torch.equal(retained, logits(0))
    seen = logits(1)
    assert not torch.equal(unseen, seen)
    counts = model.seen_copies.clone()
    totals = model.seen_total_copies.clone()

    def drop_only_green(size: int, *, device: torch.device) -> torch.Tensor:
        assert size == 3
        return torch.tensor([0.9, 0.1, 0.9], device=device)

    with monkeypatch.context() as patch:
        patch.setattr(torch, "rand", drop_only_green)
        model.train()
        assert torch.equal(unseen, logits(1))
        assert torch.equal(retained, logits(0))
        model.eval()
        assert torch.equal(seen, logits(1))

    assert torch.equal(counts, model.seen_copies)
    assert torch.equal(totals, model.seen_total_copies)
    model.record_decks(green, decay=0.5, member=1)
    assert torch.equal(counts[0], model.seen_copies[0])
    torch.testing.assert_close(model.seen_copies[1], counts[1] * 1.5)
    assert model.seen_total_copies[2] == 0


def test_mixed_loss_preserves_weights_and_excludes_unseen_frequency_targets(
    model: OpponentDeckHypothesizer,
) -> None:
    cards = format_cards(union_format())
    red = cards.counts({"Mountain": 7, MEMBER_CARDS[0]: 1})
    green = cards.counts({"Forest": 6, MEMBER_CARDS[1]: 2})
    for member, deck in enumerate((red, green)):
        model.record_decks(deck[None, :], member=member)
    unseen = torch.from_numpy(np.stack([green, red, green])).float()
    zero = torch.zeros_like(unseen)
    capacities = torch.full_like(unseen, 8.0)
    weights = torch.tensor([6.0, 2.0, 3.0])
    members = np.array([1, 0, 1])
    total, deck, freq = rao_blackwell_loss(
        model, zero, zero, unseen, capacities, weights, member=members
    )
    per_row = [
        rao_blackwell_loss(
            model,
            zero[i : i + 1],
            zero[i : i + 1],
            unseen[i : i + 1],
            capacities[i : i + 1],
            weights[i : i + 1],
            member=int(member),
        )[1]
        for i, member in enumerate(members)
    ]
    torch.testing.assert_close(
        deck, (torch.stack(per_row) * weights).sum() / weights.sum()
    )
    tables = model.card_tables()
    per_member = [
        -(model.empirical_distribution()[i, mask] * tables.sem_freq_logp[i, mask]).sum()
        for i, mask in enumerate(model.member_mask)
        if i < 2
    ]
    torch.testing.assert_close(freq, torch.stack(per_member).mean())
    total.backward()
    assert model.format_to_trunk.weight.grad.abs().sum() > 0
    assert torch.isfinite(model.sem_freq_head[-1].weight.grad).all()


def test_checkpoint_round_trip_and_rebinding_keep_member_counts(
    model: OpponentDeckHypothesizer, tmp_path: Path
) -> None:
    fmt = union_format()
    cards = format_cards(fmt)
    for i, name in enumerate(MEMBER_CARDS[:2]):
        model.record_decks(
            cards.counts({"Forest": 7 - i, name: i + 1})[None, :], member=i
        )
    checkpoint = tmp_path / "checkpoint.safetensors"
    metadata = save_deck_hypothesizer(model, checkpoint)
    assert metadata.members == model.members
    assert metadata.seen_decks == 2
    restored = load_deck_hypothesizer(checkpoint, fmt)
    assert restored.identity == model.identity
    resaved = tmp_path / "resaved.safetensors"
    save_deck_hypothesizer(restored, resaved)
    assert resaved.read_bytes() == checkpoint.read_bytes()
    known = np.zeros((1, model.num_cards), dtype=np.int32)
    capacities = np.full_like(known, 4)
    for i in range(3):
        np.testing.assert_array_equal(
            restored.next_card(known, capacities, member=i),
            model.next_card(known, capacities, member=i),
        )
    rebound = load_deck_hypothesizer(checkpoint, union_format("Lightning Strike"))
    columns = [rebound.keys.index(key) for key in model.keys]
    torch.testing.assert_close(rebound.seen_copies[:, columns], model.seen_copies)
    torch.testing.assert_close(
        rebound.seen_decks_with_card[:, columns], model.seen_decks_with_card
    )
    torch.testing.assert_close(rebound.seen_total_copies, model.seen_total_copies)
    (inserted,) = set(range(rebound.num_cards)) - set(columns)
    assert not rebound.seen_copies[:, inserted].any()
    assert not rebound.member_mask[:, inserted].any()


def test_trainer_routes_replay_and_restores_member_order(
    model: OpponentDeckHypothesizer, tmp_path: Path
) -> None:
    cfg = DeckBeliefTraining(
        batch_size=4,
        sem_dim=8,
        card_dim=16,
        hidden_dim=32,
        context_dim=8,
        trajectory_fraction=0.0,
    )
    fmt = union_format()
    cards = format_cards(fmt)
    trainer = create_deck_hypothesis_trainer(
        cfg, seed=0, fmt=fmt, members=model.members
    )
    decks = tuple(cards.counts({"Forest": 7, name: 1}) for name in MEMBER_CARDS[:2])
    trajectories = [
        GameTrajectory(str(i), (deck, deck), (), member=i)
        for i, deck in enumerate(decks)
    ]
    assert ingest_trajectories(trainer, trajectories) == 2
    assert trainer.model.seen_total_copies.tolist() == [16.0, 16.0, 0.0]
    metrics = train_steps(trainer, steps=1, balance_members=True)
    assert np.isfinite(metrics["deck_belief/loss"])
    save_trainer_state(trainer, tmp_path)
    other = create_deck_hypothesis_trainer(cfg, seed=0, fmt=fmt, members=model.members)
    restore_trainer_state(other, tmp_path)
    assert other.model.identity == trainer.model.identity
    assert [game.member for game in other.buffer.games] == [0, 1]
    reordered = create_deck_hypothesis_trainer(
        cfg, seed=0, fmt=fmt, members=model.members[::-1]
    )
    with pytest.raises(ValueError, match="continuation members"):
        restore_trainer_state(reordered, tmp_path)
