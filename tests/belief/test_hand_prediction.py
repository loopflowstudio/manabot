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
    load_hand_predictor,
    save_hand_predictor,
)
from manabot.backends.torch.hand_prediction_fit import train_steps
from manabot.backends.torch.policy import ActorCritic
from manabot.belief.deck_belief import format_cards
from manabot.belief.deck_gameplay import JournalCursor
from manabot.belief.hand_checkpoint import read_hand_predictor_metadata
from manabot.belief.hand_prediction import (
    MAX_EXACT_STATES,
    HandBeliefTraining,
    draw_hidden_hands,
    hand_conditions,
    hand_encoder_config,
    hand_likelihood,
    physical_hand_nll,
)
from manabot.belief.hand_training import (
    HAND_CONTINUATION_FILES,
    HAND_META_FILE,
    HAND_OPTIMIZER_FILE,
    load_hand_buffer,
    open_hand_training,
    save_hand_buffer,
)
from manabot.belief.hand_trajectories import extract_hand_trajectory
from manabot.env.memory_store import gather_memory
from manabot.env.observation import ObservationSpace, encode_policy_batch
from manabot.infra.config import ModelConfig, ObservationConfig
from manabot.infra.run_settings import RunSettings
from manabot.policy.checkpoint import read_safetensors
from manabot.training.decks import UniformDecks
from manabot.training.learning import Learning
from manabot.training.loops.self_play import CLOCKS, SelfPlay, self_play
import managym
from managym.recording import GameEnd, GameInputs, GameRecord, PlayerSetup
from tests.fixtures.training_records import recording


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
    data = open_hand_training(HandBeliefTraining(max_games_buffer=1), space, seed=7)
    data.buffer.append(trajectory)
    archive = tmp_path / "buffer.npz"
    save_hand_buffer(data.buffer, archive)
    restored = load_hand_buffer(archive, data)
    assert [game.game_key for game in restored] == [trajectory.game_key]
    for original, copy in zip(trajectory.roots, restored.roots, strict=True):
        np.testing.assert_array_equal(original.target, copy.target)
        np.testing.assert_array_equal(
            original.conditions.features, copy.conditions.features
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
    rows = root.observation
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
    model.eval()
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


def test_self_play_hand_belief_is_decoupled_and_resumes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    backend = resolve("torch")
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
