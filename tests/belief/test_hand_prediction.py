"""Conditional hand mass and learning across the native-row checkpoint path."""

import json
from pathlib import Path

from etude.train.state import read_state
import numpy as np
import pytest
import torch

from manabot.backends import resolve
from manabot.backends.torch.hand_prediction import (
    OpponentHandPredictor,
    save_hand_predictor,
)
from manabot.backends.torch.hand_prediction_fit import train_steps
from manabot.backends.torch.policy import ObjectEncoder
from manabot.belief.deck_belief import format_cards
from manabot.belief.deck_gameplay import JournalCursor
from manabot.belief.deck_hypothesis import DeckBeliefTraining
from manabot.belief.hand_checkpoint import read_hand_predictor_metadata
from manabot.belief.hand_prediction import (
    MAX_EXACT_STATES,
    HandBeliefTraining,
    HandInputs,
    candidate_slots,
    draw_hidden_hands,
    hand_catalog,
    hand_conditions,
    hand_likelihood,
    physical_hand_nll,
)
from manabot.belief.hand_training import (
    HAND_CONTINUATION_FILES,
    HAND_META_FILE,
    HAND_OPTIMIZER_FILE,
    HAND_WEIGHTS_FILE,
    load_hand_buffer,
    open_hand_training,
    sample_training_batch,
    save_hand_buffer,
)
from manabot.belief.hand_trajectories import HandTrajectoryRoot, extract_hand_trajectory
from manabot.env.memory_store import gather_memory
from manabot.env.observation import ObservationSpace, encode_policy_batch
from manabot.infra.config import MatchConfig, ModelConfig, ObservationConfig
from manabot.infra.run_settings import RunSettings
from manabot.policy.checkpoint import read_safetensors, write_safetensors
from manabot.policy.spans import ObservationSelection
from manabot.training.decks import UniformDecks
from manabot.training.learning import Learning
from manabot.training.loops.self_play import CLOCKS, SelfPlay, self_play
import managym
from managym.recording import GameEnd, GameInputs, GameRecord, PlayerSetup
from tests.fixtures.training_records import recording
from tests.training.backend_fixtures import installed_backend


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
            "opponent",
            {"Island": 28, "Mountain": 10, "Swamp": 2},
            {},
            world=managym.WORLD_SETUP,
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


def test_journal_resume_reads_backlog_before_new_shard(tmp_path: Path) -> None:
    game = closed_game()

    def line(seed: int) -> str:
        return (
            GameRecord(
                mode="vector",
                operation="step",
                identities={},
                context={},
                seconds=0,
                games=[game.model_copy(update={"seed": seed})],
            ).model_dump_json(by_alias=True)
            + "\n"
        )

    (tmp_path / "zzz.jsonl").write_text(line(1) + line(2))
    cursor, games = JournalCursor().read_new_games(tmp_path, max_games=1)
    assert [game.seed for _, game, _ in games] == [1]
    (tmp_path / "aaa.jsonl").write_text(line(3))
    restored = JournalCursor.model_validate_json(cursor.model_dump_json())
    _, games = restored.read_new_games(tmp_path)
    assert [game.seed for _, game, _ in games] == [2, 3]


@pytest.mark.parametrize("memory", [False, True])
@pytest.mark.parametrize("reader", ["torch", "mlx"])
def test_train_and_load_predictor_through_native_rows(
    tmp_path: Path, memory: bool, reader: str
) -> None:
    backend = installed_backend(reader)
    rng = np.random.default_rng(7)
    observation = ObservationConfig(
        max_decision_records=512 if memory else 0,
        max_decision_references=8192 if memory else 0,
        max_decision_reference_details=8192 if memory else 0,
        max_decision_members=16384 if memory else 0,
    )
    space = ObservationSpace(observation)
    config = HandBeliefTraining(hidden_dim=32).encoder_config(
        ModelConfig(
            world=managym.WORLD_SETUP,
            decision_memory="gru" if memory else "none",
            policy_film=memory,
            stream_norm=True,
            definition_names=memory,
        ),
    )
    game = closed_game()
    trajectory = extract_hand_trajectory(
        game,
        space,
        game_key="test",
        rng=rng,
        skip_trivial=True,
        roots_per_seat=2,
    )
    assert trajectory is not None and len(trajectory.roots) == 4
    assert {len(root.conditions.keys) for root in trajectory.roots} == {2, 3}
    data = open_hand_training(HandBeliefTraining(max_games_buffer=1), space, seed=7)
    data.buffer.append(trajectory)
    archive = tmp_path / "buffer.npz"
    save_hand_buffer(data.buffer, archive)
    restored = load_hand_buffer(archive, data)
    assert [game.game_key for game in restored] == [trajectory.game_key]
    for original, copy in zip(trajectory.roots, restored[0].roots, strict=True):
        np.testing.assert_array_equal(original.target, copy.target)
        assert original.conditions.keys == copy.conditions.keys
        assert original.conditions.hidden_size == copy.conditions.hidden_size
        np.testing.assert_array_equal(
            original.conditions.counts, copy.conditions.counts
        )
        assert (
            original.observation.batch.to_bytes() == copy.observation.batch.to_bytes()
        )
        if memory:
            before, after = original.observation.memory, copy.observation.memory
            assert before is not None and after is not None
            assert before.prefixes[0].counts == after.prefixes[0].counts
            restored_memory = gather_memory(after.prefixes)
            for field, values in gather_memory(before.prefixes).items():
                np.testing.assert_array_equal(values, restored_memory[field])
    incomplete = game.model_copy(update={"actions": game.actions[:-1]})
    assert (
        extract_hand_trajectory(
            incomplete,
            space,
            game_key="short",
            rng=rng,
            skip_trivial=True,
            roots_per_seat=1,
        )
        is None
    )
    root = trajectory.roots[0]
    rows = root.observation
    model = OpponentHandPredictor(ObjectEncoder(space, config))
    inputs = HandInputs.batch([root.conditions])
    prepared = model.prepare(rows, inputs.definition_ids)
    assert model.encoder.semantic_cards is not None
    columns = model.encoder.semantic_cards.definition_rows[inputs.definition_ids]
    assert (
        prepared.programs is not None
        and torch.isin(columns, prepared.programs.rows).all()
    )
    assert (prepared.memory is not None) is memory
    with torch.no_grad():
        encoding = model.encode(prepared, inputs.definition_ids)
        programs = model.encoder.semantic_cards.definitions(prepared.programs)
        names = model.encoder.name_candidates
        public = names.public_definitions(programs) if names is not None else programs
        expected = model.encoder.stream_norms["definition"](public[columns])
        slots = candidate_slots(
            encoding.queries, np.zeros(1, dtype=np.int64), inputs.definition_ids
        )
        torch.testing.assert_close(encoding.cards[0, slots[0]], expected[0])

    def next_logp(partial: np.ndarray) -> np.ndarray:
        with torch.no_grad():
            encoded = model.encode(prepared, inputs.definition_ids)
            return model.next_card(
                encoded,
                np.zeros(len(partial), dtype=np.int64),
                inputs.select(np.zeros(len(partial), dtype=np.int64)),
                partial,
            )

    partial = np.zeros((2, root.target.size), dtype=root.target.dtype)
    partial[1, np.flatnonzero(root.target)[0]] = 1
    initial = next_logp(partial)
    likelihood = hand_likelihood(
        root.conditions.available, root.target, next_logp, rng=rng
    )
    assert likelihood.nll == pytest.approx(
        physical_hand_nll(root.conditions.available, root.target), abs=2e-6
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-2)
    assert np.isfinite(train_steps(model, optimizer, trajectory.roots, rng, steps=2))
    model.eval()
    trained = next_logp(partial)
    assert (
        np.max(np.abs(trained[np.isfinite(trained)] - initial[np.isfinite(initial)]))
        > 1e-4
    )

    path = tmp_path / "hands.safetensors"
    save_hand_predictor(model, path)
    metadata = read_hand_predictor_metadata(path)
    assert metadata.model == config
    assert metadata.observation == observation
    tensors, _ = read_safetensors(path)
    assert "hand.score.weight" in tensors
    policy_modules = {
        "action_embedding",
        "action_layer",
        "focus_film",
        "policy_film",
        "policy_head",
        "value_head",
        "value_readout",
        "value_token",
    }
    assert not any(
        name.removeprefix("buffer/").partition(".")[0] in policy_modules
        for name in tensors
    )
    assert policy_modules.isdisjoint(dict(model.encoder.named_children()))
    assert all(parameter.requires_grad for parameter in model.parameters())
    assert any("name_candidates." in name for name in tensors) is memory
    assert (model.encoder.name_candidates is not None) is memory

    card = "Boros Guildgate"
    fmt = managym.format.Limited.of_boosters(["tla"])
    assert card not in format_cards(fmt).names
    deck = {card: 1, "Forest": 38, "Swamp": 1}
    off_format = hand_conditions(
        deck,
        json.dumps({"hand_size": 7, "pool": deck, "known_hand": {}, "foretold": 0}),
    )
    assert off_format is not None
    candidate_inputs = HandInputs.batch([root.conditions, off_format])
    candidate_partial = np.zeros_like(candidate_inputs.definition_ids)
    indices = np.zeros(2, dtype=np.int64)
    loaded = backend.hand_prediction.load_hand_predictor(path)
    with torch.no_grad():
        prepared_for_sampling = loaded.prepare(rows, candidate_inputs.definition_ids)
    with pytest.raises(TypeError, match="ObjectEncoder requires encode_objects"):
        loaded.encoder(prepared_for_sampling)
    if reader == "torch":
        assert prepared_for_sampling.programs is None
    encoded = loaded.encode_for_sampling(rows, candidate_inputs.definition_ids)
    cached = loaded.next_card(encoded, indices, candidate_inputs, candidate_partial)
    np.testing.assert_allclose(
        trained[0], cached[0, : root.target.size], rtol=0, atol=3e-5
    )
    card_id = hand_catalog().by_name[card].definition_id
    assert np.isfinite(cached[1, candidate_inputs.definition_ids[1] == card_id]).all()
    assert (np.exp(cached[candidate_inputs.definition_ids == 0]) == 0).all()
    np.testing.assert_allclose(np.exp(cached).sum(axis=1), 1, rtol=0, atol=1e-6)

    loaded.encoder.clear_cache()
    encoded = loaded.encode_for_sampling(rows, candidate_inputs.definition_ids)
    uncached = loaded.next_card(encoded, indices, candidate_inputs, candidate_partial)
    np.testing.assert_allclose(cached, uncached, rtol=0, atol=3e-5)

    tensors, header = read_safetensors(path)
    tensors["policy_head.0.bias"] = np.zeros(config.hidden_dim, dtype=np.float32)
    write_safetensors(path, tensors, header)
    with pytest.raises((KeyError, ValueError), match="policy_head"):
        backend.hand_prediction.load_hand_predictor(path)


@pytest.mark.parametrize("backend_name", ["torch", "mlx"])
def test_fine_tuning_loaded_hand_predictor_refreshes_programs(
    tmp_path: Path, backend_name: str
) -> None:
    backend = installed_backend(backend_name)
    fit = backend.hand_prediction_fit
    space = ObservationSpace()
    config = ModelConfig(world=managym.WORLD_SETUP)
    settings = HandBeliefTraining(
        hidden_dim=16, num_attention_heads=2, attention_layers=1, weight_decay=0
    )
    trainer = fit.create_hand_prediction_trainer(
        settings, space, config, device="cpu", seed=7
    )
    with pytest.raises(TypeError, match="hand prediction requires an ObjectEncoder"):
        backend.hand_prediction.OpponentHandPredictor(
            backend.runtime.create_policy(space, settings.encoder_config(config))
        )
    rng = np.random.default_rng(7)
    trajectory = extract_hand_trajectory(
        closed_game(),
        space,
        game_key="test",
        rng=rng,
        skip_trivial=True,
        roots_per_seat=2,
    )
    assert trajectory is not None
    roots = trajectory.roots
    root = roots[0]
    inputs = HandInputs.batch([root.conditions])
    partial = np.zeros_like(inputs.definition_ids)
    index = np.zeros(1, dtype=np.int64)

    # The initial zero score weight blocks encoder gradients on the first step.
    fit.train_steps(trainer.model, trainer.optimizer, roots, rng, steps=1, batch_size=2)
    path = tmp_path / "hands.safetensors"
    backend.hand_prediction.save_hand_predictor(trainer.model, path)
    loaded = backend.hand_prediction.load_hand_predictor(path)
    cached = loaded.encode_for_sampling(root.observation, inputs.definition_ids)
    before = loaded.next_card(cached, index, inputs, partial)

    if backend_name == "mlx":
        # Even while the serving cache is present, training only encodes the
        # programs selected by this batch.
        prepared = loaded.prepare(root.observation, inputs.definition_ids)
        _, _, cached_definitions = loaded.encoder.encode_objects(prepared)
        loaded.train()
        prepared = loaded.prepare(root.observation, inputs.definition_ids)
        _, _, training_definitions = loaded.encoder.encode_objects(prepared)
        cached_rows = np.any(np.asarray(cached_definitions) != 0, axis=-1)
        training_rows = np.any(np.asarray(training_definitions) != 0, axis=-1)
        assert np.any(cached_rows & ~training_rows)
        loaded.eval()

    optimizer = (
        torch.optim.AdamW(
            loaded.parameters(), lr=settings.learning_rate, weight_decay=0
        )
        if backend_name == "torch"
        else fit.Adam(settings.learning_rate, eps=1e-8, weight_decay=0)
    )
    assert np.isfinite(
        fit.train_steps(loaded, optimizer, roots, rng, steps=1, batch_size=2)
    )
    assert not loaded.training
    assert not loaded.encoder.training
    updated = loaded.encode_for_sampling(root.observation, inputs.definition_ids)
    after = loaded.next_card(updated, index, inputs, partial)
    live = np.isfinite(before)
    assert np.max(np.abs(after[live] - before[live])) > 1e-6

    loaded.encoder.cache_programs()
    recached = loaded.encode_for_sampling(root.observation, inputs.definition_ids)
    np.testing.assert_allclose(
        loaded.next_card(recached, index, inputs, partial), after, atol=3e-5
    )

    updated_path = tmp_path / "updated.safetensors"
    backend.hand_prediction.save_hand_predictor(loaded, updated_path)
    original, _ = read_safetensors(path)
    updated_tensors, _ = read_safetensors(updated_path)
    token_weights = "semantic_cards.token_embedding.weight"
    assert np.any(updated_tensors[token_weights] != original[token_weights])


def test_self_play_validates_hand_attention_alignment() -> None:
    with pytest.raises(ValueError, match="training attention head width"):
        SelfPlay(
            match=MatchConfig(decklists="closed"),
            learning=Learning(horizon=2),
            run_settings=RunSettings(record_games=1.0),
            hand_belief=HandBeliefTraining(hidden_dim=24, num_attention_heads=4),
        )


@pytest.mark.parametrize("belief", ["hand_belief", "deck_belief"])
@pytest.mark.parametrize("source", ["match", "decks"])
def test_self_play_beliefs_require_closed_decklist_games(
    belief: str, source: str
) -> None:
    decks = (managym.Deck({"Forest": 40}), managym.Deck({"Mountain": 40}))
    options = {
        "model": ModelConfig(world=managym.WORLD_SETUP),
        "learning": Learning(horizon=2),
        "run_settings": RunSettings(record_games=1.0),
        belief: HandBeliefTraining()
        if belief == "hand_belief"
        else DeckBeliefTraining(),
    }
    key, match_or_decks = (
        ("match", MatchConfig())
        if source == "match"
        else ("deck_source", UniformDecks(decks=decks))
    )
    with pytest.raises(
        ValueError, match=f"{belief} co-training requires closed-decklist games"
    ):
        SelfPlay.model_validate({**options, key: match_or_decks})
    SelfPlay.model_validate(
        {**options, key: match_or_decks.model_copy(update={"decklists": "closed"})}
    )
    if source == "decks":
        SelfPlay.model_validate(
            {**options, key: match_or_decks.model_copy(update={"decklists": "mixed"})}
        )


@pytest.mark.parametrize("backend_name", ["torch", "mlx"])
def test_hand_loss_weights_prefixes_by_original_hidden_size(backend_name: str) -> None:
    fit = installed_backend(backend_name).hand_prediction_fit
    space = ObservationSpace()
    engine = managym.Env(seed=7)
    obs, _ = engine.reset(
        managym.GameSetup(
            [
                managym.PlayerConfig("viewer", {"Forest": 40}),
                managym.PlayerConfig("opponent", {"Mountain": 40}),
            ],
            decklists="closed",
        )
    )
    rows = ObservationSelection(space, ((encode_policy_batch(space, [obs]), 0),))
    roots: list[HandTrajectoryRoot] = []
    for size, deck in (
        (1, {"Mountain": 1, "Forest": 39}),
        (5, {"Mountain": 30, "Forest": 10}),
    ):
        conditions = hand_conditions(
            deck,
            json.dumps(
                {"hand_size": size, "pool": deck, "known_hand": {}, "foretold": 0}
            ),
        )
        assert conditions is not None
        roots.append(
            HandTrajectoryRoot(
                0, 1, rows, conditions, conditions.target({"Mountain": size})
            )
        )
    seed = 7
    batch = sample_training_batch(
        roots, np.random.default_rng(seed), batch_size=2, prefixes_per_row=2
    )
    remaining = batch.inputs.features[batch.row_indices, :, 3] - batch.partial
    # A fresh model uses the physical deal. Each target contains only Mountains.
    probabilities = (remaining * (batch.unseen > 0)).sum(-1) / remaining.sum(-1)
    prefix_loss = -np.log(probabilities)
    sizes = (batch.partial + batch.unseen).sum(-1)
    expected = np.average(prefix_loss, weights=sizes)
    assert abs(expected - prefix_loss.mean()) > 0.5
    trainer = fit.create_hand_prediction_trainer(
        HandBeliefTraining(hidden_dim=16, num_attention_heads=2, attention_layers=1),
        space,
        ModelConfig(world=managym.WORLD_SETUP),
        device="cpu",
        seed=seed,
    )
    actual = fit.train_steps(
        trainer.model,
        trainer.optimizer,
        roots,
        np.random.default_rng(seed),
        steps=1,
        batch_size=2,
        prefixes_per_row=2,
    )
    assert actual == pytest.approx(expected, abs=1e-6)


@pytest.mark.parametrize("backend_name", ["torch", "mlx"])
def test_self_play_hand_belief_is_decoupled_and_resumes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, backend_name: str
) -> None:
    backend = installed_backend(backend_name, precision="float32")
    base = SelfPlay(
        deck_source=UniformDecks(
            decks=(
                managym.Deck({"Forest": 18, "Badgermole Cub": 22}),
                managym.Deck({"Mountain": 18, "Combustion Technique": 22}),
            ),
            decklists="closed",
        ),
        model=ModelConfig(
            hidden_dim=16,
            num_attention_heads=2,
            attention_layers=1,
            world=managym.WORLD_SETUP,
        ),
        learning=Learning(horizon=2, minibatches=1, epochs=1, ema=0.99),
        streams=2,
        transitions=16,
        games_per_stream=1,
        run_settings=RunSettings(record_games=1.0, combat_probe_every=0),
        checkpoint_every=1,
    )
    hand = HandBeliefTraining(
        hidden_dim=16,
        num_attention_heads=2,
        attention_layers=1,
        warmup_games=1,
        max_games_per_update=1,
        max_games_buffer=2,
        roots_per_seat=2,
        steps_per_update=1,
        batch_size=4,
        prefixes_per_row=1,
    )
    enabled = base.model_copy(update={"hand_belief": hand})

    def train(
        name: str, settings: SelfPlay, updates: int, *, resume: bool = False
    ) -> Path:
        root = tmp_path / name
        monkeypatch.setenv("ETUDE_OUT", str(root / "out"))
        with recording(
            experiment="test",
            run=name,
            clocks=CLOCKS,
            directory=root / "track",
            seed=17,
            resume=resume,
        ) as run:
            self_play(settings, run, updates=updates, backend=backend)
        saved = read_state(root / "out/state")
        assert saved is not None
        return saved.path

    plain = train("plain", base, 2)
    full = train("full", enabled, 2)
    train("resume", enabled, 1)
    split = train("resume", enabled, 2, resume=True)

    for name in ("learner.safetensors", "sampling.safetensors", HAND_OPTIMIZER_FILE):
        expected, _ = read_safetensors(full / name)
        peers = (plain, split) if name != HAND_OPTIMIZER_FILE else (split,)
        for peer in peers:
            actual, _ = read_safetensors(peer / name)
            assert actual.keys() == expected.keys()
            for key in expected:
                np.testing.assert_array_equal(actual[key], expected[key], err_msg=key)
    assert (plain / "continuation.json").read_bytes() == (
        full / "continuation.json"
    ).read_bytes()
    for folder in (full, split):
        manifest = json.loads((folder / "state.json").read_bytes())
        assert set(HAND_CONTINUATION_FILES) <= manifest["files"].keys()
        meta = json.loads((folder / HAND_META_FILE).read_bytes())
        assert meta["steps"] == 2 and meta["games_ingested"] == 2
    for name in ("full", "resume"):
        milestones = tmp_path / name / "out/hands"
        initial, _ = read_safetensors(milestones / "00000000.safetensors")
        trained, _ = read_safetensors(milestones / "00000002.safetensors")
        assert np.any(initial["hand.score.weight"] != trained["hand.score.weight"])
        saved, _ = read_safetensors(full / "hand_belief.safetensors")
        assert trained.keys() == saved.keys()
        for key in saved:
            np.testing.assert_array_equal(trained[key], saved[key], err_msg=key)


def test_hand_trainer_continuation_crosses_backends(tmp_path: Path) -> None:
    torch_fit = resolve("torch").hand_prediction_fit
    mlx_fit = installed_backend("mlx").hand_prediction_fit
    config = HandBeliefTraining(
        hidden_dim=16,
        num_attention_heads=2,
        attention_layers=1,
        warmup_games=1,
        roots_per_seat=2,
        steps_per_update=1,
        prefixes_per_row=2,
    )
    space = ObservationSpace()
    settings = ModelConfig(world=managym.WORLD_SETUP)
    torch_trainer = torch_fit.create_hand_prediction_trainer(
        config, space, settings, seed=17, device="cpu"
    )
    mlx_trainer = mlx_fit.create_hand_prediction_trainer(
        config, space, settings, seed=23, device="cpu"
    )
    games = tmp_path / "games"
    games.mkdir()
    record = GameRecord(
        mode="vector",
        operation="step",
        identities={},
        context={},
        skip_trivial=True,
        seconds=0,
        games=[closed_game()],
    )
    (games / "0001.jsonl").write_text(record.model_dump_json(by_alias=True) + "\n")

    def equal_state(before: Path, after: Path) -> None:
        for name in (HAND_WEIGHTS_FILE, HAND_OPTIMIZER_FILE):
            left, left_meta = read_safetensors(before / name)
            right, right_meta = read_safetensors(after / name)
            assert left.keys() == right.keys()
            for key, value in left.items():
                np.testing.assert_array_equal(right[key], value, err_msg=key)
            if name == HAND_OPTIMIZER_FILE:
                assert json.loads(left_meta["param_steps"]) == json.loads(
                    right_meta["param_steps"]
                )
        assert (before / HAND_META_FILE).read_text() == (
            after / HAND_META_FILE
        ).read_text()

    for name in ("torch", "mlx-import", "mlx", "torch-import"):
        (tmp_path / name).mkdir()
    assert np.isfinite(
        torch_fit.step_from_games(torch_trainer, games)["hand_belief/loss"]
    )
    torch_fit.save_trainer_state(torch_trainer, tmp_path / "torch")
    mlx_fit.restore_trainer_state(mlx_trainer, tmp_path / "torch")
    mlx_fit.save_trainer_state(mlx_trainer, tmp_path / "mlx-import")
    equal_state(tmp_path / "torch", tmp_path / "mlx-import")
    metrics = mlx_fit.step_from_games(mlx_trainer, games)
    assert metrics["hand_belief/new_games"] == 0
    assert metrics["hand_belief/steps"] == 2 and np.isfinite(
        metrics["hand_belief/loss"]
    )

    mlx_fit.save_trainer_state(mlx_trainer, tmp_path / "mlx")
    torch_tensors, _ = read_safetensors(tmp_path / "torch" / HAND_WEIGHTS_FILE)
    mlx_tensors, _ = read_safetensors(tmp_path / "mlx" / HAND_WEIGHTS_FILE)
    assert torch_tensors.keys() == mlx_tensors.keys()
    moments, _ = read_safetensors(tmp_path / "mlx" / HAND_OPTIMIZER_FILE)
    assert not any("name_candidates." in name for name in (*mlx_tensors, *moments))
    torch_fit.restore_trainer_state(torch_trainer, tmp_path / "mlx")
    torch_fit.save_trainer_state(torch_trainer, tmp_path / "torch-import")
    equal_state(tmp_path / "mlx", tmp_path / "torch-import")
    assert torch_fit.step_from_games(torch_trainer, games)["hand_belief/steps"] == 3


def test_inadmissible_observations_are_counted_and_skipped() -> None:
    trajectory = extract_hand_trajectory(
        closed_game(),
        ObservationSpace(ObservationConfig(max_cards_per_player=4)),
        game_key="overflow",
        rng=np.random.default_rng(7),
    )
    assert trajectory is not None
    assert trajectory.capacity_overflows > 0


def test_closed_root_keeps_hidden_cards_out_of_model_inputs() -> None:
    space = ObservationSpace()
    players = [
        managym.PlayerConfig("viewer", {"Plains": 40}, {}, world=managym.WORLD_SETUP),
        managym.PlayerConfig("opponent", {"Island": 40}, {}, world=managym.WORLD_SETUP),
    ]
    name = "Ajani's Pridemate"
    proposed = {"Forest": 19, "Mountain": 20, name: 1}
    [card] = [
        row
        for row in managym.content_pool("world")["definitions"]
        if row["registry_name"] == name and row["eligibility"] == "eligible"
    ]
    assert hand_catalog().by_name[name].definition_id == card["card_def_id"] + 1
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
        conditions = hand_conditions(proposed, constraints)
        assert conditions is not None

        def physical(_: np.ndarray, partial: np.ndarray) -> np.ndarray:
            with np.errstate(divide="ignore"):
                return np.log(conditions.available - partial)

        sample = draw_hidden_hands(
            conditions.available[None],
            np.array([conditions.hidden_size]),
            physical,
            np.random.default_rng(4),
        )[0]
        hand = dict(conditions.hand_counts(sample + conditions.known_hand))
        materialized = branch.materialize_sampled_hand(0, constraints, hand, 11)
        assert dict(materialized.hand_snapshot(1).cards) == hand
        drawn.append(hand)
        assert (
            hand_conditions(
                proposed,
                json.dumps({**json.loads(constraints), "retained_selection": True}),
            )
            is None
        )
    assert actual[0] != actual[1]
    assert observations[0] == observations[1]
    assert drawn[0] == drawn[1]


def test_root_weights_draw_only_weighted_roots() -> None:
    space = ObservationSpace()
    engine = managym.Env(seed=7)
    obs, _ = engine.reset(
        managym.GameSetup(
            [
                managym.PlayerConfig("viewer", {"Forest": 40}),
                managym.PlayerConfig("opponent", {"Mountain": 40}),
            ],
            decklists="closed",
        )
    )
    rows = ObservationSelection(space, ((encode_policy_batch(space, [obs]), 0),))
    roots = []
    for size in (1, 2, 3, 4):
        deck = {"Mountain": 40}
        conditions = hand_conditions(
            deck,
            json.dumps(
                {"hand_size": size, "pool": deck, "known_hand": {}, "foretold": 0}
            ),
        )
        assert conditions is not None
        roots.append(
            HandTrajectoryRoot(
                0, 1, rows, conditions, conditions.target({"Mountain": size})
            )
        )
    rng = np.random.default_rng(0)
    for _ in range(20):
        batch = sample_training_batch(
            roots,
            rng,
            batch_size=4,
            prefixes_per_row=1,
            root_weights=np.array([0.0, 0.5, 0.0, 0.5]),
        )
        # Only the weighted roots (hidden sizes 2 and 4) are ever drawn.
        assert sorted(batch.hidden_sizes.tolist()) == [2.0, 4.0]
