"""Runtime effect symbols must reach the production policy's admission tables.

The exhaustive effect inventory lives in Rust. These bounded probes check its
vocabulary sources across the native encoder, admission and embedding-row join.
"""

from dataclasses import replace

import numpy as np
import pytest

from manabot.backends.torch.policy import ActorCritic
from manabot.backends.torch.semantic_cards import SemanticCardEncoder
from manabot.env.observation import (
    FACT_CONTINUATION_PROGRAM,
    FACT_EFFECT_PROGRAM,
    ObservationSpace,
)
from manabot.env.shared_effects import DETAIL_KIND_NAMES
from manabot.infra.config import ModelConfig, ObservationConfig
from manabot.policy.admission import Spec
from manabot.policy.prepare import (
    RecordNamespace,
    record_key,
)
from manabot.policy.spans import batch_layout
from manabot.verify.text_observation import priority_root, reset_to_first_main
import managym
from tests.model.prepared_routes import admit_record_rows, record_spec

# Incident keys from diagnostic run 13bb90d47e30.
_KOH_KEYS: list[tuple[int, int]] = [
    (1, 0x31DDFF0E),
    (2, 0x3DECD349),
    (3, 0x193062FF),
]

# Closing structure and variant emitted when By Invitation Only retains its number.
_ENTRY_NUMBER_KEYS = {(1, 0x6317E6A4), (3, 0x08C00736)}


@pytest.fixture(scope="module")
def encoder() -> SemanticCardEncoder:
    return SemanticCardEncoder("world", 4, records=True, decision_memory=False)


@pytest.fixture(scope="module")
def spec(encoder: SemanticCardEncoder) -> Spec:
    return record_spec(ObservationSpace(), encoder)


def _program_token_pairs() -> set[tuple[int, int]]:
    printed = managym.catalog_tokens()
    return set(zip(printed["token_kind"], printed["token_value"], strict=True)) | {
        (kind, value) for kind, _, value in managym.runtime_tokens()
    }


@pytest.mark.parametrize("decision_memory", [False, True])
def test_program_vocabulary_is_the_printed_and_runtime_union(
    decision_memory: bool,
) -> None:
    tables = record_spec(
        ObservationSpace(),
        SemanticCardEncoder("world", 4, records=True, decision_memory=decision_memory),
    ).tables
    kinds, values = np.array(list(_program_token_pairs()), dtype=np.int64).T
    np.testing.assert_array_equal(
        tables.record_token_keys, np.sort(record_key(kinds, values))
    )
    memory_values = np.array([value for _, value in managym.decision_memory_names()])
    memory_keys = record_key(RecordNamespace.TOKEN, memory_values)
    assert (np.isin(memory_keys, tables.record_name_keys) == decision_memory).all()


def _admit_program(spec: Spec, pairs: list[tuple[int, int]]) -> None:
    kinds, words = np.array(pairs, dtype=np.int64).astype(np.int32).T
    if len(pairs) > spec.space.config.max_facts:
        spec = replace(
            spec, space=ObservationSpace(ObservationConfig(max_facts=len(pairs)))
        )
    layout = batch_layout(spec.space.layout).records
    rows = np.zeros(len(pairs), dtype=layout["facts"].dtype)
    rows["kind"] = FACT_CONTINUATION_PROGRAM
    rows["detail"] = words
    rows["value"] = kinds
    rows["value_2"] = np.arange(len(pairs))
    rows["valid"] = 1
    admit_record_rows(spec, facts=rows)


def test_facts_admit_printed_and_registered_program_tokens(spec: Spec) -> None:
    _admit_program(spec, sorted(_program_token_pairs()))


def test_by_invitation_only_prepares_the_suspended_sacrifice() -> None:
    spell = "By Invitation Only"
    creatures = ("Gray Ogre", "Hill Giant", "Youthful Knight")
    deck = {"Plains": 32, spell: 2, **dict.fromkeys(creatures, 2)}
    setup = managym.GameSetup(
        [managym.PlayerConfig(seat, deck) for seat in ("a", "b")],
        mana_payment=("auto", "auto"),
    )
    env = managym.Env(seed=17)
    actor = reset_to_first_main(env, setup)
    env.scenario_clear_hand(actor)
    env.scenario_force_card_in_hand(actor, spell)
    for _ in range(5):
        env.scenario_force_battlefield(actor, "Plains")
    for creature in creatures:
        env.scenario_force_battlefield(actor, creature)
    ready = env.scenario_refresh()
    (cast,) = [
        index
        for index, action in enumerate(ready.action_space.actions)
        if action.action_type == managym.ActionEnum.PRIORITY_CAST_SPELL
    ]
    choose_number, *_ = env.step(cast)
    assert choose_number.action_space.action_space_type == managym.ActionSpaceEnum.MODAL
    assert len(choose_number.action_space.actions) == 14
    (choose_two,) = [
        index
        for index, action in enumerate(choose_number.action_space.actions)
        if action.mode_index == 2
    ]
    sacrifice, *_ = env.step(choose_two)
    assert len(sacrifice.action_space.actions) == 3

    assert _ENTRY_NUMBER_KEYS <= {
        (kind, value) for kind, _, value in managym.runtime_tokens()
    }
    space = ObservationSpace()
    batch = managym.encode_observation_batch([env], space.layout)
    facts = np.frombuffer(
        batch.tables()["facts"][2],
        dtype=batch_layout(space.layout).records["facts"].dtype,
    )
    program = facts[facts["kind"] == FACT_CONTINUATION_PROGRAM]
    assert _ENTRY_NUMBER_KEYS <= set(
        zip(program["value"], program["detail"], strict=True)
    )
    policy = ActorCritic(space, ModelConfig(world="world", hidden_dim=8))
    policy.prepare(batch)


@pytest.mark.parametrize(
    "kind,word", [(2, -1), (3, managym.catalog_token_value("Effect::None"))]
)
def test_facts_reject_unknown_program_tokens(spec: Spec, kind: int, word: int) -> None:
    with pytest.raises(
        ValueError, match=rf"missing keys: \({kind}, 0x{word & 0xFFFFFFFF:08x}\)$"
    ):
        _admit_program(spec, [(kind, word)])


def test_effects_admit_modification_program_tokens_and_reject_unknown_pairs(
    spec: Spec,
) -> None:
    layout = batch_layout(spec.space.layout).records
    effects = np.zeros(2, dtype=layout["effects"].dtype)
    details = np.zeros(2, dtype=layout["effect_details"].dtype)
    names = ("Modification::AddTypes", "Modification::AddColors")
    effects["modification"] = [managym.catalog_token_value(name) for name in names]
    effects["detail_offset"] = [0, 1]
    effects["detail_count"] = effects["valid"] = 1
    details["kind"] = DETAIL_KIND_NAMES["program_structure"]
    details["value"] = [managym.catalog_token_value(f"/{name}") for name in names]
    admit_record_rows(spec, effects=effects, effect_details=details)

    details["kind"][1] = DETAIL_KIND_NAMES["program_variant"]
    details["value"] = [-1, -2]
    with pytest.raises(
        ValueError,
        match=r"missing keys: \(1, 0xffffffff\), \(3, 0xfffffffe\)$",
    ):
        admit_record_rows(spec, effects=effects, effect_details=details)


def test_koh_runtime_tokens_have_admitted_embedding_rows(
    encoder: SemanticCardEncoder, spec: Spec
) -> None:
    kinds, words = np.array(_KOH_KEYS, dtype=np.int64).T
    _admit_program(spec, _KOH_KEYS)
    rows = spec.tables.tokens(kinds, words)
    assert (rows > 0).all()
    assert (rows < encoder.token_embedding.num_embeddings).all()
    assert len(np.unique(rows)) == len(_KOH_KEYS)


@pytest.mark.parametrize(
    ("kind", "word"),
    _KOH_KEYS,
    ids=[
        "closing-/Effect::HaveAbilitiesOf",
        "field-definition",
        "variant-Effect::HaveAbilitiesOf",
    ],
)
def test_missing_koh_registration_is_rejected(
    monkeypatch: pytest.MonkeyPatch, kind: int, word: int
) -> None:
    registrations = managym.runtime_tokens()
    filtered = [
        entry for entry in registrations if (entry[0], entry[2]) != (kind, word)
    ]
    assert len(filtered) < len(registrations)
    monkeypatch.setattr(managym, "runtime_tokens", lambda: filtered)
    spec = record_spec(
        ObservationSpace(), SemanticCardEncoder("world", 4, records=True)
    )
    with pytest.raises(
        ValueError,
        match=rf"program token outside the vocabulary; missing keys: \({kind}, 0x{word:08x}\)$",
    ):
        _admit_program(spec, [(kind, word)])


def test_unseen_numeric_values_use_numeric_embedding_rows(spec: Spec) -> None:
    tables = spec.tables
    kinds = np.array([4, 4, 5, 5])
    words = np.array([-(2**31), 1234567, -1234567, 1234567])
    assert not np.isin(record_key(kinds, words), tables.record_token_keys).any()
    _admit_program(spec, list(zip(kinds.tolist(), words.tolist(), strict=True)))
    np.testing.assert_array_equal(
        tables.tokens(kinds, words), tables.record_number_rows[kinds]
    )
    assert (tables.tokens(kinds, words) > 0).all()


@pytest.mark.parametrize("kind", [7, 8])
def test_definition_reference_and_null_require_exact_pairs(
    encoder: SemanticCardEncoder, spec: Spec, kind: int
) -> None:
    tables = spec.tables
    keys = tables.record_token_keys
    key = keys[(keys >> 32) == kind][0]
    word = int(key & 0xFFFFFFFF)
    _admit_program(spec, [(kind, word)])
    rows = tables.tokens(np.array([kind]), np.array([word]))
    assert 0 < rows[0] < encoder.token_embedding.num_embeddings
    without_pair = replace(
        tables,
        record_token_keys=keys[keys != key],
        record_token_rows=tables.record_token_rows[keys != key],
    )
    with pytest.raises(ValueError, match="program token outside the vocabulary"):
        _admit_program(replace(spec, tables=without_pair), [(kind, word)])


@pytest.mark.parametrize("kind", [0, 10])
def test_invalid_program_token_kind_is_rejected(spec: Spec, kind: int) -> None:
    with pytest.raises(ValueError, match="invalid program token kind"):
        _admit_program(spec, [(kind, 0)])


def test_fin_chosen_permanents_and_lore_grant_reach_tokens_and_policy_tensors(
    encoder: SemanticCardEncoder, spec: Spec
) -> None:
    lore_field = (2, managym.catalog_token_value("put_lore_counter_on_source"))
    assert lore_field in {(kind, value) for kind, _, value in managym.runtime_tokens()}
    _admit_program(spec, [lore_field])
    lore_row = int(
        spec.tables.tokens(np.array([lore_field[0]]), np.array([lore_field[1]]))[0]
    )
    assert 0 < lore_row < encoder.token_embedding.num_embeddings

    printed = _program_token_pairs()
    for variant in (
        "Effect::RecordSourceChoice",
        "TriggerSubject::ChosenBySource",
        "Condition::PutLoreCounterOnSourceThisTurn",
    ):
        pair = (3, managym.catalog_token_value(variant))
        assert pair in printed, variant
        _admit_program(spec, [pair])

    space = ObservationSpace()
    policy = ActorCritic(space, ModelConfig(world="world", hidden_dim=8))

    # Zenos: chosen_permanents reaches v11 relations (kind 13) and policy.prepare().
    zenos_env = priority_root(
        ("Zenos yae Galvus",),
        ("Swamp",) * 5,
        opponent=("Gray Ogre", "Hill Giant"),
    )
    obs = zenos_env.observation_for_player(0)
    (cast,) = [
        i
        for i, a in enumerate(obs.action_space.actions)
        if a.action_type == managym.ActionEnum.PRIORITY_CAST_SPELL
    ]
    obs, *_ = zenos_env.step(cast)
    for _ in range(12):
        selects = [
            i
            for i, a in enumerate(obs.action_space.actions)
            if a.action_type == managym.ActionEnum.SELECT_CARD
        ]
        if selects:
            obs, *_ = zenos_env.step(selects[0])
        elif any(p.chosen_permanents for p in obs.agent_permanents):
            break
        else:
            pass_idx = next(
                i
                for i, a in enumerate(obs.action_space.actions)
                if a.action_type == managym.ActionEnum.PRIORITY_PASS_PRIORITY
            )
            obs, *_ = zenos_env.step(pass_idx)
    assert any(p.chosen_permanents for p in obs.agent_permanents)
    batch = managym.encode_observation_batch([zenos_env], space.layout)
    relations = np.frombuffer(
        batch.tables()["relations"][2],
        dtype=batch_layout(space.layout).records["relations"].dtype,
    )
    chosen_rows = relations[(relations["valid"] == 1) & (relations["kind"] == 13)]
    assert len(chosen_rows) == 1
    assert chosen_rows["source"][0] >= 0 and chosen_rows["reference"][0] >= 0
    prepared = policy.prepare(batch)
    # relation kind is column 0, read as one_hot:13 (flags 0..12 map kinds 1..13).
    assert (prepared.relation_features[0, :, 12] == 1).any()

    # Summon: Brynhildr: put_lore_counter_on_source reaches v11 facts and policy.prepare().
    saga_env = priority_root(
        ("Summon: Brynhildr",),
        ("Mountain",) * 2,
    )
    obs = saga_env.observation_for_player(0)
    (cast,) = [
        i
        for i, a in enumerate(obs.action_space.actions)
        if a.action_type == managym.ActionEnum.PRIORITY_CAST_SPELL
    ]
    obs, *_ = saga_env.step(cast)
    for _ in range(12):
        if any(
            perm.put_lore_counter_on_source
            for card in obs.agent_cards
            for perm in card.cast_permissions
        ):
            break
        pass_idx = next(
            i
            for i, a in enumerate(obs.action_space.actions)
            if a.action_type == managym.ActionEnum.PRIORITY_PASS_PRIORITY
        )
        obs, *_ = saga_env.step(pass_idx)
    assert any(
        perm.put_lore_counter_on_source
        for card in obs.agent_cards
        for perm in card.cast_permissions
    )
    batch = managym.encode_observation_batch([saga_env], space.layout)
    facts = np.frombuffer(
        batch.tables()["facts"][2],
        dtype=batch_layout(space.layout).records["facts"].dtype,
    )
    grant_id = managym.catalog_token_value("CastPermission::Grant")
    program = facts[
        (facts["valid"] == 1)
        & (facts["kind"] == FACT_EFFECT_PROGRAM)
        & (facts["id"] == grant_id)
    ]
    assert lore_field in set(zip(program["value"], program["detail"], strict=True))
    prepared = policy.prepare(batch)
    assert (
        (prepared.facts.token_rows == lore_row) & (prepared.facts.token_mask > 0)
    ).any()
