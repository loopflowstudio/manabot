"""Behavior of the Torch deck hypothesizer on a shared card axis."""

from collections.abc import Iterator
import math
from pathlib import Path

import numpy as np
import pytest
import torch

from manabot.backends.torch.deck_hypothesis import (
    OpponentDeckHypothesizer,
    infer_archetype,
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
from manabot.belief.deck_hypothesis import (
    ArchetypeSettings,
    DeckBeliefTraining,
    member_format,
)
from manabot.belief.deck_stats import (
    MACRO_SCALES,
    MACRO_START,
    NUM_SLOTS,
    card_slots,
    deck_stats,
    summarize,
)
from manabot.policy.checkpoint import read_safetensors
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
            model.forward_prediction(t, t, t.sum(dim=1), t, member=member)
        with pytest.raises(ValueError, match="member"):
            model.next_card(zero, zero, member=member)
        with pytest.raises(ValueError, match="member"):
            model.sample(zero, r, zero, seed=0, member=member)
        with pytest.raises(ValueError, match="member"):
            model.order_bound_losses(zero, zero, zero, member=member)
        with pytest.raises(ValueError, match="member"):
            model.ordered_deck_scores(zero, zero, zero, member=member)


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
    unsupported = model.ordered_deck_scores(known, residual, caps, perms=2, member=1)
    assert np.isposinf(unsupported.iwae_nll).all()
    assert np.isnan(unsupported.order_kl).all()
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
            logits, _ = model.forward_prediction(
                known, torch.zeros_like(known), remaining, cap, member=member
            )
            return logits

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
    loss = rao_blackwell_loss(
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
        ).deck
        for i, member in enumerate(members)
    ]
    torch.testing.assert_close(
        loss.deck, (torch.stack(per_row) * weights).sum() / weights.sum()
    )
    tables = model.card_tables()
    per_member = [
        -(model.empirical_distribution()[i, mask] * tables.sem_freq_logp[i, mask]).sum()
        for i, mask in enumerate(model.member_mask)
        if i < 2
    ]
    torch.testing.assert_close(loss.freq, torch.stack(per_member).mean())
    loss.total.backward()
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


def archetype_model(
    settings: ArchetypeSettings | None, *, multiple_members: bool = False
) -> OpponentDeckHypothesizer:
    fmt = union_format()
    members = (
        (member_format("source", fmt), member_format("unseen", fmt))
        if multiple_members
        else ()
    )
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(4)
        return OpponentDeckHypothesizer(
            fmt,
            archetypes=settings,
            members=members,
            sem_dim=8,
            card_dim=16,
            hidden_dim=32,
            context_dim=8,
            dropout=0,
            card_dropout=0,
            member_dropout=0,
        )


@pytest.mark.parametrize(
    "settings",
    [
        ArchetypeSettings(prototypes=16),
        ArchetypeSettings(color=True, prototypes=8),
        ArchetypeSettings(),
    ],
)
def test_macro_objective_is_centered_on_source_and_excludes_land(
    settings: ArchetypeSettings, tmp_path: Path
) -> None:
    model = archetype_model(settings, multiple_members=True)
    cards = format_cards(union_format())
    full = np.stack(
        [
            cards.counts({"Mountain": 16, MEMBER_CARDS[0]: 12, MEMBER_CARDS[1]: 12}),
            cards.counts({"Forest": 18, MEMBER_CARDS[0]: 8, MEMBER_CARDS[1]: 14}),
            cards.counts({"Forest": 17, MEMBER_CARDS[0]: 7, MEMBER_CARDS[1]: 16}),
        ]
    )
    # The unseen member does not contribute to the stored centering profile.
    stats = summarize(deck_stats(cards), full)[:, MACRO_START:]
    mean = stats[[0, 2]].mean(axis=0)
    head = model.archetype_head
    assert head is not None
    head.macro_mean.copy_(torch.from_numpy(mean))
    model.record_decks(full[[0, 2]], member=0)
    full_t = torch.from_numpy(full).float()
    revealed = full_t * torch.from_numpy(cards.basics.copy())
    sampled = (full_t - revealed).clamp(max=2)
    remaining = full_t - revealed - sampled
    loss = rao_blackwell_loss(
        model,
        revealed,
        sampled,
        remaining,
        torch.full_like(full_t, 40),
        remaining.sum(dim=1),
        member=np.array([0, 1, 0]),
    )
    predicted = []
    for i, member in enumerate((0, 1, 0)):
        _, readout = model.forward_prediction(
            revealed[i : i + 1],
            sampled[i : i + 1],
            remaining[i : i + 1].sum(dim=1),
            torch.full_like(full_t[i : i + 1], 40),
            member=member,
        )
        assert readout is not None and readout.macro is not None
        predicted.append(readout.macro.detach().numpy()[0])
    expected = np.mean(np.square(np.array(predicted) - (stats - mean) / MACRO_SCALES))
    assert loss.macro.item() == pytest.approx(expected, abs=1e-6)
    assert 0.05 < expected < 2  # bounded scale despite a nonzero mean profile
    assert loss.stats.item() == pytest.approx((loss.color + loss.macro).item())
    assert loss.balance.item() >= 0
    loss.stats.backward()
    assert head.stats_head.weight.grad.norm() > 0
    if settings.prototypes:
        assert head.prototype_proj.weight.grad.norm() > 0
    else:
        assert (
            head.prototype_proj
            is head.prototype_to_trunk
            is head.color_to_trunk
            is None
        )

    zero = np.zeros_like(full)
    slots = full.sum(axis=1)
    with pytest.raises(ValueError, match="member"):
        infer_archetype(model, zero, slots)
    assert model.training
    labels = infer_archetype(model, zero, slots, member=1)
    assert model.training  # inference restores the caller's mode
    assert labels.macro is not None
    np.testing.assert_allclose(
        labels.macro, np.broadcast_to(mean, stats.shape), atol=0.006
    )
    np.testing.assert_allclose(labels.pip_profile.sum(axis=-1), 1, atol=1e-6)
    assert (labels.color is not None) == settings.color
    assert (labels.prototypes is not None) == bool(settings.prototypes)
    path = tmp_path / "readout.safetensors"
    header = save_deck_hypothesizer(model, path)
    saved = header.model_dump()
    assert saved["archetypes"] == {
        "color": settings.color,
        "prototypes": settings.prototypes,
    }
    saved["archetypes"].update(
        aux_only=not (settings.color or settings.prototypes),
        stats_weight=0.25,
        balance_weight=0.01,
    )
    assert type(header).model_validate(saved) == header
    restored = load_deck_hypothesizer(path, cards.format)
    assert header.archetypes == settings
    assert restored.identity == model.identity
    result = infer_archetype(restored, zero, slots, member=1)
    np.testing.assert_array_equal(result.macro, labels.macro)
    np.testing.assert_array_equal(result.pip_profile, labels.pip_profile)
    np.testing.assert_array_equal(result.prototypes, labels.prototypes)


def test_b2_auxiliary_gradients_do_not_cross_between_readouts() -> None:
    model = archetype_model(ArchetypeSettings(color=True, prototypes=8))
    head = model.archetype_head
    assert head is not None
    cards = format_cards(union_format())
    full = torch.from_numpy(
        cards.counts({"Mountain": 16, MEMBER_CARDS[0]: 24})[None, :]
    ).float()
    zero = torch.zeros_like(full)
    loss = rao_blackwell_loss(
        model, zero, zero, full, torch.full_like(full, 40), full.sum(dim=1)
    )
    loss.color.backward(retain_graph=True)
    assert head.color_proj.bias.grad.norm() > 0
    for module in (
        head.prototype_proj,
        head.stats_head,
        head.prototype_to_trunk,
        head.color_to_trunk,
    ):
        assert all(param.grad is None for param in module.parameters())
    model.zero_grad(set_to_none=True)
    loss.macro.backward()
    assert head.stats_head.bias.grad.norm() > 0
    assert head.prototype_proj.bias.grad.norm() > 0
    for module in (head.color_proj, head.color_to_trunk, head.prototype_to_trunk):
        assert all(param.grad is None for param in module.parameters())


def test_feedback_ablation_removes_only_the_residual_from_the_same_orders() -> None:
    model = archetype_model(ArchetypeSettings(color=True, prototypes=8))
    reference = archetype_model(None)
    aux = archetype_model(ArchetypeSettings())
    cards = format_cards(union_format())
    residual = cards.counts({"Mountain": 4, MEMBER_CARDS[0]: 4})[None, :]
    known = np.zeros_like(residual)
    caps = np.full_like(known, 8)
    before = reference.order_bound_losses(known, residual, caps, perms=3)
    np.testing.assert_array_equal(
        model.order_bound_losses(known, residual, caps, perms=3), before
    )
    np.testing.assert_array_equal(
        aux.order_bound_losses(known, residual, caps, perms=3), before
    )
    with pytest.raises(ValueError, match="no archetype"):
        infer_archetype(reference, known, residual.sum(axis=1))
    full = torch.from_numpy(residual).float()
    zero = torch.zeros_like(full)
    loss = rao_blackwell_loss(
        model,
        zero,
        zero,
        full,
        torch.from_numpy(caps).float(),
        full.sum(dim=1),
        stats_weight=0,
        balance_weight=0,
    )
    torch.testing.assert_close(loss.total, loss.deck + 0.05 * loss.freq)
    loss.total.backward()
    head = model.archetype_head
    assert head is not None
    assert head.stats_head.weight.grad is None
    assert not head.color_proj.weight.grad.any()
    assert not head.prototype_proj.weight.grad.any()
    assert head.color_to_trunk.weight.grad.norm() > 0
    assert head.prototype_to_trunk.weight.grad.norm() > 0
    with torch.no_grad():
        for projection in (head.color_to_trunk, head.prototype_to_trunk):
            projection.weight.add_(projection.weight.grad)
    on = model.order_bound_losses(known, residual, caps, perms=3)
    assert not np.array_equal(on, before)
    off = model.order_bound_losses(
        known, residual, caps, perms=3, disable_archetype_feedback=True
    )
    np.testing.assert_array_equal(off, before)


def test_color_only_learns_mono_color_from_eight_reveals() -> None:
    model = archetype_model(ArchetypeSettings(color=True))
    cards = format_cards(union_format())
    decks = np.stack(
        [
            cards.counts({"Mountain": 36, MEMBER_CARDS[0]: 4}),
            cards.counts({"Forest": 36, MEMBER_CARDS[1]: 4}),
        ]
    )
    known = np.stack(
        [
            cards.counts({"Mountain": 6, MEMBER_CARDS[0]: 2}),
            cards.counts({"Forest": 6, MEMBER_CARDS[1]: 2}),
        ]
    )
    residual = torch.from_numpy(decks - known).float()
    reveals = torch.from_numpy(known).float()
    remaining = residual.sum(dim=-1)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    for _ in range(24):
        loss = rao_blackwell_loss(
            model,
            reveals,
            torch.zeros_like(reveals),
            residual,
            torch.full_like(residual, 40),
            remaining,
        )
        assert loss.macro.item() == loss.balance.item() == 0
        optimizer.zero_grad(set_to_none=True)
        loss.total.backward()
        optimizer.step()
    labels = infer_archetype(model, known, remaining.numpy())
    assert labels.macro is labels.prototypes is None
    assert labels.color is not None
    assert labels.color[0, 3] > 0.75
    assert labels.color[1, 4] > 0.75


def test_card_slots_split_colored_spells_and_separate_lands() -> None:
    cards = format_cards(
        union_format(
            "Aang, Swift Savior",
            "Sol Ring",
            "Lightning Strike",
            "Meteor Golem",
            "Wind-Scarred Crag",
        )
    )
    slots = card_slots(cards)
    assert slots.slot_table.shape == (len(cards.keys), NUM_SLOTS)
    assert slots.color_channel_table.shape == (len(cards.keys), 6)
    assert slots.type_mv_table.shape == (len(cards.keys), 19)
    for table in (slots.slot_table, slots.color_channel_table, slots.type_mv_table):
        assert table.dtype == np.float32
        assert not table[cards.basics].any()
    np.testing.assert_allclose(slots.slot_table.sum(axis=1), ~cards.basics)

    def nonzero(card: str) -> dict[int, float]:
        row = slots.slot_table[cards.names.index(card)]
        return {int(i): float(row[i]) for i in np.flatnonzero(row)}

    assert nonzero("Aang, Swift Savior") == {2: 0.5, 20: 0.5}
    assert nonzero("Lightning Strike") == {3 * 18 + 6 + 1: 1.0}
    assert nonzero("Sol Ring") == {5 * 18 + 12: 1.0}
    assert nonzero("Meteor Golem") == {5 * 18 + 5: 1.0}
    assert nonzero("Wind-Scarred Crag") == {108: 1.0}
    land = cards.names.index("Wind-Scarred Crag")
    assert not slots.color_channel_table[land].any()
    assert slots.type_mv_table[land, 18] == 1


@pytest.mark.parametrize(
    "settings",
    [
        ArchetypeSettings(color=True, bridge="color"),
        ArchetypeSettings(prototypes=4, bridge="slot"),
        ArchetypeSettings(color=True, prototypes=4, bridge="slot"),
    ],
)
def test_bridge_conserves_mass_and_round_trips(
    settings: ArchetypeSettings, tmp_path: Path
) -> None:
    fmt = union_format("Aang, Swift Savior", "Sol Ring", "Wind-Scarred Crag")
    target = managym.format.Constructed(
        [*MEMBER_CARDS[:2], "Aang, Swift Savior", "Sol Ring", "Wind-Scarred Crag"],
        min_cards=8,
    )
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(4)
        model = OpponentDeckHypothesizer(
            fmt,
            members=(member_format("unseen", target),),
            archetypes=settings,
            sem_dim=8,
            card_dim=16,
            hidden_dim=32,
            context_dim=8,
        ).eval()
    cards = format_cards(fmt)
    head = model.archetype_head
    assert head is not None
    if head.color_proj is not None:
        with torch.no_grad():
            head.color_proj.weight.zero_()
            head.color_proj.bias.copy_(
                torch.arange(head.color_proj.out_features).float()
            )
    if head.slot_head is not None:
        with torch.no_grad():
            head.slot_head.bias.copy_(
                torch.linspace(-3.0, 3.0, head.slot_head.out_features)
            )
    full = torch.tensor(
        np.stack(
            [
                cards.counts(
                    {
                        "Mountain": 4,
                        MEMBER_CARDS[0]: 1,
                        "Aang, Swift Savior": 1,
                        "Sol Ring": 1,
                        "Wind-Scarred Crag": 1,
                    }
                ),
                cards.counts({"Forest": 8}),
            ]
        ),
        dtype=torch.float32,
    )
    revealed = torch.zeros_like(full)
    revealed[:, cards.names.index("Mountain")] = full[:, cards.names.index("Mountain")]
    sampled = torch.zeros_like(full)
    sampled[0, cards.names.index("Sol Ring")] = 1
    unseen = full - revealed - sampled
    capacities = torch.full_like(full, 8)
    capacities[0, cards.names.index(MEMBER_CARDS[1])] = 0
    capacities[1, ~model.is_basic.bool()] = 0
    remaining = unseen.sum(dim=1)
    args = revealed, sampled, remaining, capacities
    logits, readout = model.forward_prediction(*args, member=0)
    baseline, off = model.forward_prediction(
        *args, member=0, disable_archetype_feedback=True
    )
    assert readout is not None and off is None
    assert torch.nn.functional.softplus(head.bridge_scale).item() == pytest.approx(0.5)
    slots = card_slots(cards)
    torched_slots = torch.tensor(slots.slot_table)
    if settings.bridge == "slot":
        assert readout.log_slot_probs is not None
        slot_logits = head.slot_head(readout.prototypes)
        if settings.color:
            color = torch.arange(6).float().softmax(dim=-1)
            type_mv = slot_logits.softmax(dim=-1)
            expected = torch.cat(
                ((color[:, None] * type_mv[:, None, :-1]).flatten(1), type_mv[:, -1:]),
                dim=1,
            )
        else:
            expected = slot_logits.softmax(dim=-1)
        torch.testing.assert_close(readout.log_slot_probs.exp(), expected)
    else:
        assert readout.log_slot_probs is None
        pips = torch.tensor(slots.color_channel_table[:, :5])
    legal = (capacities > 0) & model.member_mask[0]
    basics = model.is_basic.bool()
    nonbasic = legal & ~basics
    assert torch.equal(logits[~legal], baseline[~legal])
    torch.testing.assert_close(
        logits[legal & ~nonbasic], baseline[legal & ~nonbasic], atol=0, rtol=0
    )
    if settings.bridge == "slot":
        scored = nonbasic
    else:
        scored = nonbasic & (pips.sum(dim=-1) > 0)[None, :]
        unscored = nonbasic & ~scored
        assert unscored[
            0, [cards.names.index(n) for n in ("Sol Ring", "Wind-Scarred Crag")]
        ].all()
        torch.testing.assert_close(logits[unscored], baseline[unscored], atol=0, rtol=0)
    probs, base_probs = logits.softmax(dim=-1), baseline.softmax(dim=-1)
    assert scored[0].sum() > 1 and not scored[1].any()
    torch.testing.assert_close(
        probs[:, basics].sum(dim=-1),
        base_probs[:, basics].sum(dim=-1),
        atol=1e-5,
        rtol=0,
    )
    torch.testing.assert_close(probs[~scored], base_probs[~scored], atol=1e-5, rtol=0)
    torch.testing.assert_close(
        (probs * scored).sum(dim=-1),
        (base_probs * scored).sum(dim=-1),
        atol=1e-5,
        rtol=0,
    )

    if settings.bridge == "slot" and settings.color:
        assert torch.nn.functional.softplus(
            head.slot_macro_scale
        ).item() == pytest.approx(0.5)
        # Unequal scales must affect the two terms separately, never the KL target.
        with torch.no_grad():
            head.bridge_scale.fill_(math.log(math.expm1(0.8)))
            head.slot_macro_scale.fill_(math.log(math.expm1(0.2)))
        logits, rescaled = model.forward_prediction(*args, member=0)
        assert torch.equal(rescaled.log_slot_probs, readout.log_slot_probs)
        colors = torch.tensor(slots.color_channel_table)
        macros = torch.tensor(slots.type_mv_table)
        bonus = 0.8 * (torch.arange(6).float().log_softmax(-1) @ colors.T) + 0.2 * (
            slot_logits.log_softmax(-1) @ macros.T
        )
    elif settings.bridge == "slot":
        assert head.slot_macro_scale is None
        bonus = 0.5 * (readout.log_slot_probs @ torched_slots.T)
    else:
        assert head.slot_macro_scale is None
        bonus = 0.5 * (readout.pip_logits.log_softmax(dim=-1) @ pips.T)
    actual = logits[scored] - baseline[scored]
    expected = bonus[scored]
    torch.testing.assert_close(actual - actual[0], expected - expected[0])
    assert not torch.allclose(actual, actual[0].expand_as(actual))
    torch.testing.assert_close(
        logits.softmax(dim=-1)[~scored], base_probs[~scored], atol=1e-5, rtol=0
    )

    loss = rao_blackwell_loss(
        model, revealed, sampled, unseen, capacities, remaining, member=0
    )
    if settings.bridge == "slot":
        counts = full @ torched_slots
        target_slots = counts / counts.sum(dim=-1, keepdim=True).clamp_min(1)
        expected_kl = (
            torch.special.xlogy(target_slots, target_slots)
            - target_slots * readout.log_slot_probs
        )
        torch.testing.assert_close(loss.slot, expected_kl.sum() / len(full))
        loss.slot.backward(retain_graph=True)
        assert head.slot_head.weight.grad.norm() > 0
        assert head.prototype_proj.weight.grad.norm() > 0
        if settings.color:
            assert head.color_proj.bias.grad[-1].abs() > 0
    else:
        assert loss.slot.item() == 0
    torch.testing.assert_close(
        loss.total,
        loss.deck + 0.05 * loss.freq + 0.25 * loss.stats + 0.01 * loss.balance,
    )
    loss.total.backward()
    for scale in (head.bridge_scale, head.slot_macro_scale):
        if scale is not None:
            assert torch.isfinite(scale.grad)
            assert scale.grad.abs() > 0

    with torch.no_grad():
        for projection in (head.color_to_trunk, head.prototype_to_trunk):
            if projection is not None:
                projection.bias.fill_(0.2)
    disabled, _ = model.forward_prediction(
        *args, member=0, disable_archetype_feedback=True
    )
    torch.testing.assert_close(disabled, baseline, atol=0, rtol=0)
    path = tmp_path / "bridge.safetensors"
    assert save_deck_hypothesizer(model, path).archetypes == settings
    tensors, _ = read_safetensors(path)
    assert (
        not {
            "card_slot_table",
            "card_color_channels",
            "card_type_mv_table",
            "card_pip_frac",
        }
        & tensors.keys()
    )
    restored = load_deck_hypothesizer(path, fmt)
    assert restored.identity == model.identity
    resaved = tmp_path / "resaved-bridge.safetensors"
    save_deck_hypothesizer(restored, resaved)
    assert resaved.read_bytes() == path.read_bytes()
    assert torch.equal(
        restored.forward_prediction(*args, member=0)[0],
        model.forward_prediction(*args, member=0)[0],
    )


def test_draw_split_uses_likelihood_weighted_orders_and_real_first_draw(
    model: OpponentDeckHypothesizer, monkeypatch: pytest.MonkeyPatch
) -> None:
    cards = format_cards(union_format())
    basic = cards.names.index("Mountain")
    spell = cards.names.index(MEMBER_CARDS[0])
    residual = np.zeros((2, len(cards.keys)), dtype=np.int32)
    residual[0, [basic, spell]] = 1
    known = np.zeros_like(residual)
    capacities = np.full_like(residual, 4)

    def logits(
        revealed: torch.Tensor,
        sampled: torch.Tensor,
        remaining: torch.Tensor,
        capacities: torch.Tensor,
        **kwargs: object,
    ) -> tuple[torch.Tensor, None]:
        # At t=0, the two true next copies are equally likely in the data.
        # The model gives them .75 and .25, then changes odds by prior draw.
        p_basic = torch.where(
            remaining == 2, 0.75, torch.where(sampled[:, basic] > 0, 0.5, 0.25)
        )
        result = torch.full_like(revealed, -torch.inf)
        result[:, basic] = p_basic.log()
        result[:, spell] = (1 - p_basic).log()
        return result, None

    monkeypatch.setattr(model, "forward_prediction", logits)
    scores = model.ordered_deck_scores(known, residual, capacities, perms=4, member=0)
    rb, iwae = model.order_bound_losses(known, residual, capacities, perms=4, member=0)
    np.testing.assert_array_equal(scores.iwae_nll, iwae)
    np.testing.assert_array_equal(scores.rb_nll, rb)

    rng = np.random.default_rng(0)
    first = np.array([rng.permutation(sorted((basic, spell)))[0] for _ in range(4)])
    assert set(first) == {basic, spell}
    p_basic = np.where(first == basic, 0.75, 0.25)
    p_spell = np.where(first == basic, 0.5, 0.25)
    order_p = p_basic * p_spell
    q = order_p / order_p.sum()
    np.testing.assert_allclose(scores.iwae_nll, [-np.log(order_p.mean()), 0])
    np.testing.assert_allclose(scores.iwae_draws.basic, [-q @ np.log(p_basic), 0])
    np.testing.assert_allclose(scores.iwae_draws.nonbasic, [-q @ np.log(p_spell), 0])
    np.testing.assert_allclose(scores.order_kl, [q @ np.log(4 * q), 0])
    np.testing.assert_allclose(
        scores.iwae_draws.basic + scores.iwae_draws.nonbasic + scores.order_kl,
        scores.iwae_nll,
        atol=2e-7,
    )
    np.testing.assert_allclose(
        scores.first_draw.basic, [-0.5 * np.log(0.75), 0], atol=5e-8
    )
    np.testing.assert_allclose(
        scores.first_draw.nonbasic, [-0.5 * np.log(0.25), 0], atol=5e-8
    )
