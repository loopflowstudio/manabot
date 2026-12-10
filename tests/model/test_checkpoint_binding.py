"""Load an earlier world through each public file format and use its saved rows."""

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

from manabot.backends.torch.checkpoint import BACKEND, load_checkpoint, save_checkpoint
from manabot.backends.torch.policy import ActorCritic
from manabot.env.match import Match
from manabot.env.observation import ObservationSpace, encode_policy_batch
from manabot.infra.config import ModelConfig, ObservationConfig
from manabot.infra.identity import canonical_sha256
from manabot.model.catalog import inspect_checkpoint
from manabot.policy.binding import (
    catalog_key,
    packed,
    rebind_program_tokens,
    successors,
)
from manabot.policy.catalog import catalog_tables
from manabot.policy.checkpoint import read_container, write_container
from manabot.policy.prepare import RecordNamespace
from manabot.policy.readings import (
    fresh_readings,
    input_width,
    legacy_readings,
    parse_reading,
    read_numeric,
)
from manabot.recipes.builders import elemental_self_play, gray_ogre_self_play
from manabot.semantic.learning import TOKEN_KINDS
import managym
from tests.fixtures.observation_rows import observation_arrays
from tests.model.checkpoint_fixture import read_checkpoint, write_checkpoint


@pytest.mark.parametrize("exact_decks", [False, True])
def test_checkpoint_keeps_vectors_after_vocabulary_keys_retire(
    tmp_path: Path, exact_decks: bool
) -> None:
    """A world-bound and an exact-deck checkpoint both rebind record rows by key."""
    players = [
        managym.PlayerConfig("A", {"Forest": 20, "Gray Ogre": 20}),
        managym.PlayerConfig("B", {"Mountain": 20, "Gray Ogre": 20}),
    ]
    space = ObservationSpace(
        ObservationConfig(
            max_decision_records=8,
            max_decision_reference_details=64,
            max_decision_references=64,
            max_decision_members=256,
            decision_memory_include_own=True,
        )
    )
    writer = ActorCritic(
        space,
        ModelConfig(
            hidden_dim=8,
            world=managym.WORLD_SETUP,
            attention_on=True,
            policy_film=True,
            decision_memory="gru",
        ),
    ).eval()
    path = tmp_path / "before-vocabulary-split.safetensors"
    save_checkpoint(
        writer, space, path, player_configs=players if exact_decks else None
    )
    record = read_checkpoint(path)
    assert ("world_digest" in record["world_binding"]) != exact_decks
    state = record["model_state_dict"]
    weights = "semantic_cards.token_embedding.weight"
    no_memory = catalog_tables(managym.WORLD_SETUP, records=True, decision_memory=False)
    assert len(state[weights]) == no_memory.embedding_rows + 44

    def rows_by_key(family: str) -> dict[int, int]:
        keys = state[f"semantic_cards.record_{family}_keys"]
        rows = state[f"semantic_cards.record_{family}_rows"]
        return dict(zip(keys.tolist(), rows.tolist(), strict=True))

    names = rows_by_key("name")
    tokens = rows_by_key("token")
    # Each historical pair of keys addressed one learned vector.
    memory = "DecisionMemory::Priority"
    tokens[catalog_key(3, memory)] = names[catalog_key(RecordNamespace.TOKEN, memory)]
    old = catalog_key(6, "hand choices remaining")
    tokens[old] = tokens.pop(catalog_key(6, "revealed choices remaining"))
    names[catalog_key(RecordNamespace.TOKEN, "execution/6/kept creature")] = tokens[old]
    # Unnamed tokens were once named for their bare subtypes (CR 111.4).
    renamed_names = {
        catalog_key(RecordNamespace.NAME, new): names[
            catalog_key(RecordNamespace.NAME, new)
        ]
        for new in ("Ally Token", "Elf Warrior Token")
    }
    names[catalog_key(RecordNamespace.NAME, "Ally")] = names.pop(
        catalog_key(RecordNamespace.NAME, "Ally Token")
    )
    names[catalog_key(RecordNamespace.NAME, "Elf Warrior")] = names.pop(
        catalog_key(RecordNamespace.NAME, "Elf Warrior Token")
    )
    renamed_text = tokens.pop(catalog_key(6, "Elf Warrior Token"))
    tokens[catalog_key(6, "Elf Warrior")] = renamed_text

    for family, table in (("name", names), ("token", tokens)):
        keys = sorted(table)
        state[f"semantic_cards.record_{family}_keys"] = torch.tensor(keys)
        state[f"semantic_cards.record_{family}_rows"] = torch.tensor(
            [table[k] for k in keys]
        )
    write_checkpoint(record, path)

    restored, _ = load_checkpoint(str(path))
    torch.testing.assert_close(
        restored.state_dict()[weights], state[weights], atol=0, rtol=0
    )
    restored_state = restored.state_dict()

    def restored_rows(family: str) -> dict[int, int]:
        keys = restored_state[f"semantic_cards.record_{family}_keys"]
        rows = restored_state[f"semantic_cards.record_{family}_rows"]
        return dict(zip(keys.tolist(), rows.tolist(), strict=True))

    restored_names = restored_rows("name")
    for renamed, row in renamed_names.items():
        assert restored_names[renamed] == row
    assert restored_rows("token")[catalog_key(6, "Elf Warrior Token")] == renamed_text
    env = managym.Env(seed=17, decision_memory_include_own=True)
    env.reset(players)
    for _ in range(4):
        env.step(0)
    batch = managym.encode_observation_batch([env], space.layout)
    prepared = writer.prepare(batch)
    assert prepared.memory is not None
    expected = writer.evaluate(prepared)
    actual = restored.evaluate(restored.prepare(batch))
    for before, after in zip(expected, actual, strict=True):
        np.testing.assert_array_equal(before, after)


@pytest.mark.parametrize("legacy_file", [False, True])
def test_writer_programs_names_and_player_columns_survive_catalog_growth(
    tmp_path: Path, legacy_file: bool
) -> None:
    space = ObservationSpace()
    agent = ActorCritic(space, ModelConfig(hidden_dim=8, world="world"))
    path = tmp_path / "pilot"
    save_checkpoint(agent, space, path, player_configs=None)
    record = read_checkpoint(path)
    # Construct a writer with the definition rows reversed and one fewer name.
    # References in the writer's learned token table are its own definition ids.
    writer = record["writer_catalog"]
    writer["definition_keys"].reverse()
    count = len(writer["definition_keys"])
    writer["naming_catalog"].pop()
    for candidate in writer["naming_catalog"]:
        if candidate["definition"] is not None:
            candidate["definition"] = count - 1 - candidate["definition"]
    state = record["model_state_dict"]
    token_keys = state["semantic_cards.record_token_keys"]
    refs = token_keys >> 32 == 7
    runtime_ref_keys = token_keys[refs].clone()
    original_ref_rows = state["semantic_cards.record_token_rows"][refs]
    token_keys[refs] = (7 << 32) + count - 1 - (runtime_ref_keys & 0xFFFFFFFF)
    # One renamed field, one retired variant and one new runtime token.
    field = catalog_key(2, "picks")
    token_keys[token_keys == field] = catalog_key(2, "opponent_picks")
    token_rows = state["semantic_cards.record_token_rows"]
    record_rows = set(state["semantic_cards.record_name_rows"].tolist())
    slot = next(
        i
        for i, (key, row) in enumerate(
            zip(token_keys.tolist(), token_rows.tolist(), strict=True)
        )
        if key >> 32 == 3 and row not in record_rows
    )
    new_key = int(token_keys[slot])
    retired_row = int(token_rows[slot])
    token_keys[slot] = catalog_key(3, "TriggerCondition::YouCastSpell")
    order = token_keys.argsort()
    state["semantic_cards.record_token_keys"] = token_keys[order]
    state["semantic_cards.record_token_rows"] = token_rows[order]
    state["semantic_cards.tokens"] = state["semantic_cards.tokens"].flip((0,))
    state["semantic_cards.lengths"] = state["semantic_cards.lengths"].flip((0,))
    state["semantic_cards.tokens"][-1, 0] = retired_row
    weight = state["semantic_cards.token_embedding.weight"]
    expected = weight[
        state["semantic_cards.tokens"][-1, : state["semantic_cards.lengths"][-1]]
    ]
    name_param = "name_candidates.embedding.weight"
    state[name_param] = state[name_param][:-1].clone()
    binding = record["world_binding"]
    binding["world"] = "previous"
    binding["world_digest"] = writer["world_digest"] = "0" * 64
    binding["naming_vocabulary"] = canonical_sha256(writer["naming_catalog"])
    binding["rules"]["possible_world_version"] -= 1
    for key in ("agent_player", "opponent_player"):
        binding["input_schema"][key]["shape"][-1] -= 1
        record["input_columns"][key].pop()
        last = input_width(parse_reading(record["input_readings"][key].pop()))
    player = "player_embedding.projection.0.weight"
    state[player] = state[player][:, :-last].contiguous()
    del record["architecture"]
    if legacy_file:
        torch.save(record, path)
    else:
        write_checkpoint(record, path)
    assert inspect_checkpoint(path, backend=BACKEND).compatible
    loaded, _ = load_checkpoint(str(path))
    cards = loaded.semantic_cards
    assert cards is not None
    runtime_ref_rows = cards.record_token_rows[
        torch.searchsorted(cards.record_token_keys, runtime_ref_keys)
    ]
    torch.testing.assert_close(
        cards.token_embedding(runtime_ref_rows),
        weight[original_ref_rows],
        atol=0,
        rtol=0,
    )
    actual = cards.token_embedding(cards.tokens[0, : cards.lengths[0]])
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    row = cards.record_token_rows[cards.record_token_keys == new_key]
    torch.testing.assert_close(
        cards.token_embedding.weight[row.item()], weight[1:].mean(0)
    )
    torch.testing.assert_close(
        loaded.name_candidates.embedding.weight[-1], state[name_param][1:].mean(0)
    )
    torch.testing.assert_close(
        loaded.player_embedding.projection[0].weight, state[player]
    )

    env = managym.Env(seed=17)
    env.reset(
        [
            managym.PlayerConfig("A", {"Forest": 20, "Gray Ogre": 20}),
            managym.PlayerConfig("B", {"Mountain": 20, "Gray Ogre": 20}),
        ]
    )
    observation = env.observation_for_player(0)
    batch = encode_policy_batch(space, [observation])
    arrays = observation_arrays(space, observation)
    # The runtime encodes one more player column than the writer saved.
    assert arrays["agent_player"].shape[-1] > len(loaded.readings["agent_player"])
    prepared = loaded.prepare(batch)
    np.testing.assert_array_equal(
        prepared.agent_player,
        np.concatenate(
            (
                read_numeric(
                    arrays["agent_player"][
                        None, : len(loaded.readings["agent_player"])
                    ],
                    loaded.readings["agent_player"],
                ),
                read_numeric(
                    arrays["player_turn_state"][None, :1],
                    loaded.readings["player_turn_state"],
                ),
            ),
            axis=-1,
        ),
    )
    assert np.isfinite(loaded.evaluate(prepared)[0]).all()

    if not legacy_file:
        fork = BACKEND.runtime.create_policy(space, loaded.config, pretrained=loaded)
        assert fork is not loaded
        fork_path = tmp_path / "fork.safetensors"
        save_checkpoint(fork, space, fork_path, player_configs=None)
        restored_fork, _ = load_checkpoint(str(fork_path))
        for policy in (fork, restored_fork):
            np.testing.assert_array_equal(
                policy.evaluate_probabilities(policy.prepare(batch))[0],
                loaded.evaluate_probabilities(prepared)[0],
            )

        carried = tmp_path / "carried.safetensors"
        write_container(carried, read_container(path))
        restored, _ = load_checkpoint(str(carried))
        np.testing.assert_array_equal(
            restored.evaluate_probabilities(restored.prepare(batch))[0],
            loaded.evaluate_probabilities(prepared)[0],
        )

    keys = state["semantic_cards.record_token_keys"]
    keys[0] = packed(3, 12345)
    if legacy_file:
        torch.save(record, path)
    else:
        write_checkpoint(record, path)
    with pytest.raises(
        ValueError, match=f"unexplained record_token key {keys[0].item()}"
    ) as refusal:
        load_checkpoint(str(path))
    assert inspect_checkpoint(path, backend=BACKEND).incompatibility == str(
        refusal.value
    )


def test_saved_policy_uses_its_embedded_catalog_and_column_prefixes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    space = ObservationSpace(ObservationConfig(policy_history_version=1))
    policy = ActorCritic(
        space, ModelConfig(hidden_dim=8, world="world", recent_events=True)
    ).eval()
    path = tmp_path / "world.safetensors"
    # The writing engine has a digest for which no external catalog exists.
    identity = managym.world_identity
    pool = managym.content_pool
    with monkeypatch.context() as writer:
        writer.setattr(
            managym, "world_identity", lambda: {**identity(), "card_digest": "f" * 64}
        )
        writer.setattr(
            managym,
            "content_pool",
            lambda key: {**pool(key), "content_digest": "f" * 64},
        )
        save_checkpoint(policy, space, path, player_configs=None)
    record = read_checkpoint(path)
    assert record["source"]["commit"]
    assert record["writer_catalog"]["definition_keys"]
    assert record["writer_catalog"]["naming_catalog"][0]["name"]
    env = managym.Env(seed=7)
    observation, _ = env.reset(
        [
            managym.PlayerConfig("A", {"Mountain": 20, "Gray Ogre": 20}),
            managym.PlayerConfig("B", {"Forest": 20, "Gray Ogre": 20}),
        ]
    )
    batch = encode_policy_batch(space, [observation])
    expected = policy.evaluate(policy.prepare(batch))
    # Without the embedded writer catalog the original file cannot bind here.
    loaded, runtime = load_checkpoint(str(path))
    actual = loaded.evaluate(loaded.prepare(batch))
    for before, after in zip(expected, actual, strict=True):
        np.testing.assert_array_equal(before, after)

    # A later engine with appended columns admits the saved column prefixes.
    native_layout = managym.ObservationLayout
    growing = (
        "agent_cards",
        "opponent_cards",
        "stack",
        "actions",
        "decklists",
        "events",
    )

    class ExtendedLayout:
        def __init__(self, **options: Any) -> None:
            self._inner = native_layout(**options)

        @property
        def arrays(self) -> dict[str, Any]:
            rows = self._inner.arrays
            for key in growing:
                columns = rows[key]["columns"]
                columns["appended"] = {"index": len(columns), "kind": "flag"}
                rows[key]["shape"] = [*rows[key]["shape"][:-1], len(columns)]
            return rows

        @property
        def shapes(self) -> dict[str, tuple[int, ...]]:
            shapes = dict(self._inner.shapes)
            for key in growing:
                shapes[key] = (*shapes[key][:-1], shapes[key][-1] + 1)
            return shapes

        @property
        def dtypes(self) -> dict[str, str]:
            return self._inner.dtypes

        def __getattr__(self, name: str) -> Any:
            return getattr(self._inner, name)

    with monkeypatch.context() as later:
        later.setattr(managym, "ObservationLayout", ExtendedLayout)
        grown, grown_runtime = load_checkpoint(str(path))
        assert grown.readings == loaded.readings
        rebound = tmp_path / "rebound.safetensors"
        save_checkpoint(grown, grown_runtime, rebound, player_configs=None)
    rewritten = read_checkpoint(rebound)
    assert rewritten["input_columns"] == record["input_columns"]
    assert rewritten["input_readings"] == record["input_readings"]
    again, _ = load_checkpoint(str(rebound))
    np.testing.assert_array_equal(again.evaluate(again.prepare(batch))[0], expected[0])

    record["input_columns"]["agent_cards"][0] = "lost_column"
    write_checkpoint(record, path)
    with pytest.raises(ValueError, match="agent_cards columns:.*lost_column"):
        load_checkpoint(str(path))


@pytest.mark.parametrize("elemental", [False, True])
@pytest.mark.parametrize("recorded", [False, True])
def test_setup_policy_keeps_its_pre_x_action_scores(
    tmp_path: Path, elemental: bool, recorded: bool
) -> None:
    settings = elemental_self_play() if elemental else gray_ogre_self_play(horizon=2)
    space = ObservationSpace(settings.observation)
    readings = (fresh_readings if recorded else legacy_readings)(space)
    readings["actions"] = readings["actions"][:23]
    writer = ActorCritic(space, settings.model, readings=readings).eval()
    players = Match(settings.match).to_rust()
    path = tmp_path / "earlier.safetensors"
    save_checkpoint(writer, space, path, player_configs=players)
    if not recorded:
        record = read_checkpoint(path)
        del record["input_readings"]
        write_checkpoint(record, path)
    loaded, runtime = load_checkpoint(str(path))
    env = managym.Env(seed=17)
    obs, _ = env.reset(players)
    batch = encode_policy_batch(runtime, [obs])
    # Offers carry the later columns; the writer and its reload read 23.
    assert observation_arrays(runtime, obs)["actions"].shape[-1] > 23
    expected = writer.evaluate(writer.prepare(batch))
    actual = loaded.evaluate(loaded.prepare(batch))
    for before, after in zip(expected, actual, strict=True):
        np.testing.assert_array_equal(before, after)


def token_program(keys: list[int]) -> dict[str, np.ndarray]:
    """One card whose program reads each key's distinct embedding row in order."""
    rows = np.arange(1, len(keys) + 1, dtype=np.int64)
    return {
        "record_token_keys": np.array(keys, dtype=np.int64),
        "record_token_rows": rows,
        "tokens": rows[None, :],
        "lengths": np.array([len(keys)]),
    }


def test_new_token_name_text_starts_from_its_old_spelling() -> None:
    """A writer from before CR 111.4 names learned `Ally` only; its row seeds
    the running `Ally Token` text and still serves the live subtype `Ally`."""

    def program(names: list[str]) -> dict[str, np.ndarray]:
        return token_program([catalog_key(TOKEN_KINDS["text"], n) for n in names])

    def bind(learned: list[str]) -> tuple[np.ndarray, np.ndarray, int]:
        weights = np.arange(1 + len(learned), dtype=np.float32)[:, None] * [1.0, 2.0]
        old = program(learned)
        running = program(["Ally", "Ally Token", "Elf Warrior Token"])
        rows, report = rebind_program_tokens(len(weights), old, running, 4, {0: 0})
        table = rows.weights(weights)
        program_rows = running["tokens"][0, : running["lengths"][0]]
        assert program_rows[0] == 1  # The stored subtype still uses the live Ally row.
        np.testing.assert_array_equal(table[program_rows], weights[1:])
        return table, rows.moments(weights), report.new_tokens

    # Historical writer: bare `Ally`, and `Elf Warrior` before its text rename.
    table, moments, new = bind(["Ally", "Elf Warrior"])
    np.testing.assert_array_equal(table[1], [1.0, 2.0])
    np.testing.assert_array_equal(table[2], table[1])
    np.testing.assert_array_equal(table[3], [2.0, 4.0])
    np.testing.assert_array_equal(moments[1:4], [[1.0, 2.0], [0.0, 0.0], [2.0, 4.0]])
    assert new == 0
    # A writer that learned both spellings keeps both vectors.
    table, moments, new = bind(["Ally", "Ally Token", "Elf Warrior Token"])
    np.testing.assert_array_equal(table[1:4], [[1.0, 2.0], [2.0, 4.0], [3.0, 6.0]])
    np.testing.assert_array_equal(moments[1:4], table[1:4])
    assert new == 0


@pytest.mark.parametrize("learned_successor", [False, True])
@pytest.mark.parametrize(
    ("kind", "predecessors", "after"),
    [
        (
            "variant",
            ("ObjectSelector::You", "ObjectSelector::TriggeringPlayer"),
            "ObjectSelector::Players",
        ),
        (
            "variant",
            ("ObjectSelector::TriggeringPlayer",),
            "ObjectSelector::Players",
        ),
        ("variant", ("Effect::DealDamageToPlayer",), "Effect::DealDamage"),
        ("structure", ("/Effect::DealDamageToPlayer",), "/Effect::DealDamage"),
        ("variant", ("Effect::GivePlayerCounters",), "Effect::PutCounters"),
        ("structure", ("/Effect::GivePlayerCounters",), "/Effect::PutCounters"),
        ("variant", ("PlayWindow::ThisTurn",), "PlayDuration::ThisTurn"),
        ("text", ("cascade mana value limit",), "spell mana value limit"),
        ("variant", ("EffectValue::CardsInHand",), "PlayerQuantity::CardsInHand"),
        ("variant", ("EffectValue::SpellsCastThisTurn",), "EffectValue::TurnHistory"),
        ("variant", ("StaticAbility::Flashback",), "PlayKeyword::Flashback"),
        ("variant", ("StaticAbility::Disturb",), "PlayKeyword::Disturb"),
        ("variant", ("StaticAbility::Mayhem",), "PlayKeyword::Mayhem"),
        (
            "variant",
            ("StaticAbility::PlayersCantGainLife",),
            "Modification::CantGainLife",
        ),
        (
            "variant",
            ("StaticAbility::CantLoseAndOpponentsCantWin",),
            "Modification::CantLoseAndOpponentsCantWin",
        ),
        ("variant", ("ProhibitedAction::CastSource",), "StaticAbility::CastOnlyIf"),
        (
            "variant",
            ("ProhibitedAction::CastOrActivateNonmana",),
            "Modification::CantCastOrActivateNonmana",
        ),
        (
            "variant",
            ("Effect::OpponentsCastOnlyFromHand",),
            "Modification::CastOnlyFromHand",
        ),
        (
            "variant",
            (
                "StaticAbility::OpponentsCastOnlyFromHand",
                "Effect::OpponentsCastOnlyFromHand",
            ),
            "Modification::CastOnlyFromHand",
        ),
    ],
)
def test_program_rename_preserves_learned_vectors(
    kind: str, predecessors: tuple[str, ...], after: str, learned_successor: bool
) -> None:
    # Store predecessors in reverse priority so writer order cannot choose the live row.
    learned = [catalog_key(TOKEN_KINDS[kind], name) for name in reversed(predecessors)]
    live_key = catalog_key(TOKEN_KINDS[kind], after)
    if learned_successor:
        learned.append(live_key)
    writer = token_program(learned)
    running = token_program([live_key])
    weights = np.arange(2 * (len(learned) + 1), dtype=np.float32).reshape(-1, 2)
    rows, report = rebind_program_tokens(len(weights), writer, running, 2, {0: 0})

    assert rows.sources[1] == len(learned)
    np.testing.assert_array_equal(
        rows.weights(weights)[running["tokens"][0]], weights[1:]
    )
    assert report.retired_keys == len(learned) - 1
    assert report.renamed_keys == int(not learned_successor)


@pytest.mark.parametrize("learned_this", [False, True])
def test_program_keeps_exact_source_separate_from_this(learned_this: bool) -> None:
    exact_source = catalog_key(TOKEN_KINDS["variant"], "ObjectSelector::ExactSource")
    this = catalog_key(TOKEN_KINDS["variant"], "ObjectSelector::This")
    writer = token_program([exact_source, this] if learned_this else [exact_source])
    running = token_program([this])
    weights = np.arange(
        2 * (len(writer["record_token_keys"]) + 1), dtype=np.float32
    ).reshape(-1, 2)
    rows, report = rebind_program_tokens(len(weights), writer, running, 2, {0: 0})

    np.testing.assert_array_equal(rows.sources, [0, 2 if learned_this else -1, 1])
    np.testing.assert_array_equal(
        rows.weights(weights)[running["tokens"][0]], weights[1:]
    )
    assert report.retired_keys == 1
    assert report.renamed_keys == 0
    assert report.new_tokens == int(not learned_this)


def test_program_keeps_each_retired_discard_and_offset_vector() -> None:
    # /EventBinding::Discard, offset, EventBinding::Discard in the TLA writer.
    writer = token_program([5219941014, 9927844101, 14209698619])
    running = token_program([])
    weights = np.arange(8, dtype=np.float32).reshape(-1, 2)
    rows, report = rebind_program_tokens(len(weights), writer, running, 1, {0: 0})
    table = rows.weights(weights)

    np.testing.assert_array_equal(table[running["tokens"][0]], weights[1:])
    assert report.retired_keys == 3


def test_program_keeps_retired_cost_vectors_and_adds_a_new_modifier_row() -> None:
    writer = token_program(
        [
            catalog_key(TOKEN_KINDS[kind], spelling)
            for kind, spelling in [
                ("variant", "StaticAbility::SpellsCostLess"),
                ("structure", "/StaticAbility::SpellsCostLess"),
                ("field", "cost_reduction_per"),
            ]
        ]
    )
    running = token_program(
        [catalog_key(TOKEN_KINDS["variant"], "StaticAbility::CostModification")]
    )
    weights = np.arange(8, dtype=np.float32).reshape(-1, 2)
    rows, report = rebind_program_tokens(len(weights), writer, running, 2, {0: 0})

    table = rows.weights(weights)
    np.testing.assert_array_equal(table[running["tokens"][0]], weights[1:])
    assert report.retired_keys == 3
    assert report.renamed_keys == 0
    assert report.new_tokens == 1


@pytest.mark.parametrize(
    "fixture",
    sorted(
        (Path(__file__).parents[1] / "fixtures").glob("checkpoint-vocabulary-*.json")
    ),
    ids=lambda path: path.stem.removeprefix("checkpoint-vocabulary-"),
)
def test_checkpoint_token_vocabulary_binds(fixture: Path) -> None:
    writer = json.loads(fixture.read_text())
    catalog = catalog_tables(
        managym.WORLD_SETUP, records=True, decision_memory=writer["decision_memory"]
    )
    token_keys = np.array(writer["record_token_keys"], dtype=np.int64)
    # Definition references require the writer's definition catalog to bind.
    token_keys = token_keys[(token_keys >> 32) != TOKEN_KINDS["definition_ref"]]
    saved = {
        "record_token_keys": token_keys,
        "record_token_rows": np.arange(1, len(token_keys) + 1, dtype=np.int64),
        "tokens": np.empty((0, 0), dtype=np.int64),
        "lengths": np.empty(0, dtype=np.int64),
    }
    running = {key: catalog.buffers[key] for key in saved}
    rows, _ = rebind_program_tokens(
        len(token_keys) + 1,
        saved,
        running,
        catalog.embedding_rows,
        {},
    )

    # Renames whose learned vector must follow, where this writer has the old key.
    for writer_name, running_name in [
        ("Condition::Always", "Condition::Always"),
        ("StaticAbility::Flashback", "PlayKeyword::Flashback"),
        ("TriggerCondition::Crews", "TriggerCondition::CrewsOrSaddles"),
    ]:
        old_key = catalog_key(TOKEN_KINDS["variant"], writer_name)
        live_key = catalog_key(TOKEN_KINDS["variant"], running_name)
        # A writer that learned both spellings keeps the live one's vector.
        if old_key not in token_keys or (
            old_key != live_key and live_key in token_keys
        ):
            continue
        learned_row = saved["record_token_rows"][token_keys == old_key].item()
        live_row = running["record_token_rows"][
            running["record_token_keys"] == live_key
        ].item()
        assert rows.sources[live_row] == learned_row

    # Record names can share token rows. The fixture only records their keys.
    missing = set(writer["record_name_keys"]).difference(
        catalog.buffers["record_name_keys"], successors()["record_name"]
    )
    assert not missing, (
        f"{writer['writer_revision']}: unclassified record_name {sorted(missing)}"
    )
