"""Enumerate the distribution, exercise fitting and bind a stored encoder by key."""

from collections.abc import Iterator
from hashlib import sha256
from itertools import combinations_with_replacement
from pathlib import Path

import numpy as np
import pytest
import torch

from manabot.backends.torch.deck_completion import (
    DeckCompleter,
    deck_completer_metadata,
    load_deck_completer,
    save_deck_completer,
)
from manabot.backends.torch.deck_completion_fit import (
    completion_batch,
    fit_deck_completer,
    mixed_deck_examples,
    snapshot_deck_examples,
    uniform_deck_examples,
    validation_nats,
)
from manabot.belief.deck_belief import (
    DeckEvidence,
    deck_counts,
    format_cards,
    format_identity,
)
from manabot.belief.deck_completion import (
    DeckCompleterMetadata,
    LearnedDeckBelief,
    read_deck_completer_metadata,
)
from manabot.belief.deck_data import DeckSnapshot, write_deck_snapshots
from manabot.policy.checkpoint import read_safetensors, write_safetensors
from manabot.pools import Pool
from manabot.semantic.learning import TOKEN_KINDS
import managym

SPELLS = [
    "Airbender Ascension",
    "Sozin's Comet",
    "Elemental Teachings",
    "Boomerang Basics",
]


@pytest.fixture(autouse=True)
def single_torch_thread() -> Iterator[None]:
    threads = torch.get_num_threads()
    with torch.random.fork_rng(devices=[]):
        torch.set_num_threads(1)
        torch.manual_seed(7)
        try:
            yield
        finally:
            torch.set_num_threads(threads)


@pytest.mark.parametrize("include_basics", [False, True])
@pytest.mark.parametrize("cap", [1, 3])
def test_residual_probabilities_sum_to_one_and_sampling_uses_same_conditionals(
    include_basics: bool, cap: int
) -> None:
    fmt = managym.format.Constructed(
        SPELLS,
        include_basics=include_basics,
        max_copies=cap,
        min_cards=3,
    )
    cards = format_cards(fmt)
    model = DeckCompleter(fmt, hidden_dim=8, max_basics=3).eval()
    width = len(cards.keys)
    counts = np.stack(
        [
            np.bincount(order, minlength=width)
            for order in combinations_with_replacement(range(width), 3)
        ]
    )
    known = np.zeros_like(counts)
    capacities = np.broadcast_to(np.where(model.basics, 3, cap), counts.shape)
    logs = model.log_probability(known, counts, capacities)
    assert np.exp(logs).sum() == pytest.approx(1, abs=1e-6)
    assert np.isneginf(logs).tolist() == (counts > capacities).any(1).tolist()
    sample_known = np.zeros((40, width), dtype=np.int64)
    sample_cap = np.broadcast_to(capacities[0], sample_known.shape)
    residual, mass = model.sample(sample_known, np.full(40, 3), sample_cap, seed=20)
    assert (residual <= sample_cap).all()
    assert residual.sum(1).tolist() == [3] * 40
    np.testing.assert_allclose(
        mass, model.log_probability(sample_known, residual, sample_cap), atol=1e-6
    )


def test_checkpoint_round_trip_and_inserted_card(tmp_path: Path) -> None:
    fmt = managym.format.Constructed(SPELLS[:2], include_basics=False, min_cards=2)
    original = DeckCompleter(fmt, hidden_dim=8, max_basics=4).eval()

    def metadata(model: DeckCompleter) -> DeckCompleterMetadata:
        return deck_completer_metadata(
            model,
            corpus_digest="a" * 64,
            encoder_arm="scratch",
            data_path="uniform",
            seed=7,
            fit_metrics={},
        )

    saved = metadata(original)
    path = tmp_path / "writer" / "completion.safetensors"
    live_identity = original.identity
    save_deck_completer(original, path, saved)
    assert original.identity == live_identity
    assert read_deck_completer_metadata(path) == saved
    with torch.inference_mode():
        restored = load_deck_completer(path, fmt)
    assert restored.identity == sha256(path.read_bytes()).hexdigest()
    np.testing.assert_array_equal(
        restored.embeddings().detach(), original.embeddings().detach()
    )
    parameters, header = read_safetensors(path)
    # Simulate a writer that numbers every definition in reverse. Its
    # stored program rows and definition-reference token keys move together.
    reversed_defs = saved.model_copy(
        update={"definition_keys": saved.definition_keys[::-1]}
    )
    header["completion"] = reversed_defs.model_dump_json()
    for key in ("tokens", "lengths"):
        parameters[key] = parameters[key][::-1]
    keys = parameters["record_token_keys"]
    kinds, definitions = np.divmod(keys, 1 << 32)
    references = kinds == TOKEN_KINDS["definition_ref"]
    assert references.any()
    keys[references] = (
        kinds[references] * (1 << 32)
        + len(saved.definition_keys)
        - 1
        - definitions[references]
    )
    write_safetensors(path, parameters, header)
    expanded = managym.format.Constructed(
        [SPELLS[2], *reversed(SPELLS[:2])], include_basics=False, min_cards=2
    )
    loaded = load_deck_completer(path, expanded)
    writer_identity = sha256(path.read_bytes()).hexdigest()
    assert loaded.identity == writer_identity
    loaded.train().eval()
    assert loaded.identity == writer_identity
    assert len(loaded.keys) == 3
    left = original.embeddings().detach()
    right = loaded.embeddings().detach()
    for card in original.keys:
        source = original.inverse_order[original.keys.index(card)]
        target = loaded.inverse_order[loaded.keys.index(card)]
        np.testing.assert_allclose(left[source], right[target], atol=1e-6)
    belief = LearnedDeckBelief(loaded, expanded)
    expanded_cards = format_cards(expanded)
    evidence = DeckEvidence(format_identity(expanded), 2, 0, {}, {})
    for sample in belief.sample(evidence, count=12, seed=3).samples:
        residual = expanded_cards.counts(sample.deck.main)[None, :]
        capacities = np.full_like(residual, 2)
        expected = loaded.log_probability(np.zeros_like(residual), residual, capacities)
        assert belief.log_probability(evidence, sample.deck.main) == pytest.approx(
            expected[0], abs=1e-6
        )

    rebound_path = tmp_path / "rebound" / path.name
    with pytest.raises(ValueError, match="metadata does not match the bound model"):
        save_deck_completer(loaded, rebound_path, saved)
    assert not rebound_path.exists()
    rebound_metadata = metadata(loaded)
    save_deck_completer(loaded, rebound_path, rebound_metadata)
    assert loaded.identity == writer_identity
    rebound = load_deck_completer(rebound_path, expanded)
    assert rebound.identity == sha256(rebound_path.read_bytes()).hexdigest()
    assert read_deck_completer_metadata(rebound_path) == rebound_metadata
    torch.testing.assert_close(rebound.embeddings(), right)


def test_weight_changes_refresh_eval_identity_and_embeddings() -> None:
    fmt = managym.format.Constructed(SPELLS[:2], include_basics=False, min_cards=2)
    model = DeckCompleter(fmt, hidden_dim=8).eval()
    fresh_identity = model.identity
    with torch.inference_mode():
        embeddings = model.embeddings()
    assert model.embedding_cache is embeddings
    state = model.state_dict()
    key = "card_encoder.token_embedding.weight"
    state[key] = state[key] + 0.5
    model.load_state_dict(state)
    assert model.embedding_cache is None
    assert model.identity != fresh_identity
    with torch.inference_mode():
        updated = model.embeddings()
    assert not torch.equal(updated, embeddings)

    updated_identity = model.identity
    with torch.no_grad():
        model.card_encoder.token_embedding.weight.add_(0.5)
        assert not torch.equal(model.embeddings(), updated)
    assert model.identity != updated_identity


def test_constructed_default_scores_sixty_basic_lands() -> None:
    fmt = managym.format.Constructed(SPELLS[:1], min_cards=60)
    cards = format_cards(fmt)
    model = DeckCompleter(fmt, hidden_dim=8).eval()
    assert not cards.basics.flags.writeable
    assert model.max_basics == fmt.min_cards
    evidence = DeckEvidence(cards.format_identity, 60, 0, {}, {})
    assert np.isfinite(
        LearnedDeckBelief(model, fmt).log_probability(evidence, {"Mountain": 60})
    )


def test_snapshot_examples_spend_sideboard_copies_and_mix_half_the_batch() -> None:
    first, second, side = SPELLS[:3]
    fmt = managym.format.Constructed(
        SPELLS, include_basics=False, max_copies=1, min_cards=2
    )
    cards = format_cards(fmt)
    decks, _ = deck_counts([{first: 1, second: 1}], fmt)
    snapshot = DeckSnapshot(
        target_pool_id="opponent",
        viewer_pool_id="viewer",
        seed=1,
        viewer_seat=0,
        turn=4,
        known_main={first: 1},
        known_sideboard={side: 1},
        hidden_exile=0,
    )
    trajectory = snapshot_deck_examples(
        [snapshot, snapshot.model_copy(update={"hidden_exile": 1, "known_main": {}})],
        {"opponent": decks[0]},
        cards,
    )
    rng = np.random.default_rng(0)
    rows = trajectory(rng, 4)
    assert rows.known[:, cards.names.index(first)].tolist() == [1] * 4
    assert rows.residual[:, cards.names.index(second)].tolist() == [1] * 4
    assert rows.capacities[:, cards.names.index(side)].tolist() == [0] * 4
    assert rows.capacities[:, cards.names.index(second)].tolist() == [1] * 4
    mixed = mixed_deck_examples(uniform_deck_examples(decks, cards), trajectory)(rng, 8)
    assert mixed.capacities[:, cards.names.index(side)].tolist() == [1] * 4 + [0] * 4


def test_trajectory_fit_rejects_a_mixed_split_pair(tmp_path: Path) -> None:
    from experiments.deck_belief import trajectory_examples

    fit = Pool(id="fit", cards={}, human_build={"Mountain": 40}, split="train")
    validation = Pool(id="val", cards={}, human_build={"Mountain": 40}, split="train")
    path = tmp_path / "snapshots.jsonl.gz"
    write_deck_snapshots(
        path,
        [
            DeckSnapshot(
                target_pool_id="fit",
                viewer_pool_id="val",
                seed=0,
                viewer_seat=1,
                turn=0,
                known_main={},
                known_sideboard={},
                hidden_exile=0,
            )
        ],
    )
    fmt = managym.format.Limited.of_boosters(["tla"])
    with pytest.raises(ValueError, match="snapshot pair crosses corpus splits"):
        trajectory_examples(path, ([fit], [validation]), format_cards(fmt))


def test_fit_learns_a_planted_archetype_from_one_known_card() -> None:
    fmt = managym.format.Constructed(
        SPELLS[:2],
        include_basics=False,
        min_cards=4,
        max_copies=4,
    )
    cards = format_cards(fmt)
    model = DeckCompleter(fmt, hidden_dim=8, max_basics=4)
    decks, _ = deck_counts([{card: 4} for card in SPELLS[:2]], fmt)
    validation = [completion_batch(cards, decks, decks // 4)]
    fit_deck_completer(
        model,
        uniform_deck_examples(decks, cards),
        validation,
        steps=45,
        batch_size=16,
        learning_rate=0.012,
    )
    assert validation_nats(model, validation) < 0.25
