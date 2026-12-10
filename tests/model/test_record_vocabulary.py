"""Fact and shared-effect ids read the card encoder's exact vocabulary."""

import json
from pathlib import Path
from typing import Literal

import numpy as np
import pytest
import torch

from manabot.backends.torch.checkpoint import load_checkpoint, save_checkpoint
from manabot.backends.torch.facts import FactEncoder
from manabot.backends.torch.policy import ActorCritic
from manabot.backends.torch.semantic_cards import SemanticCardEncoder
from manabot.backends.torch.shared_effects import SharedEffectEncoder
from manabot.env.observation import (
    FACT_DETAIL_INDEX,
    FACT_DIM,
    FACT_EFFECT,
    FACT_ID_INDEX,
    FACT_KIND_INDEX,
    FACT_OBJECT_INDEX,
    FACT_SOURCE_INDEX,
    FACT_VALID_INDEX,
    V11_LAYOUT,
    ObservationSpace,
    encode_policy_batch,
)
from manabot.infra.config import ModelConfig
from manabot.model.architecture import architecture_identity
from manabot.policy.binding import packed
from manabot.policy.prepare import RecordNamespace
from manabot.policy.spans import batch_layout
import managym
from tests.fixtures.observation_rows import observation_arrays
from tests.fixtures.representation import kellan_upgrade_root
from tests.model.checkpoint_fixture import read_checkpoint, write_checkpoint
from tests.model.prepared_routes import (
    admit_record_rows,
    device_input,
    effect_rows,
    fact_rows,
    program_input,
    record_spec,
)

WIDTH = 8
_value = managym.catalog_token_value


@pytest.fixture(scope="module")
def cards() -> SemanticCardEncoder:
    torch.manual_seed(30)
    # Memory names are an optional capability; select them so every name has a row.
    return SemanticCardEncoder(
        managym.WORLD_SETUP, WIDTH, True, records=True, decision_memory=True
    )


def _halves(value: int) -> tuple[int, int]:
    word = value & 0xFFFFFFFF
    return word >> 16, word & 0xFFFF


def _card_row(cards: SemanticCardEncoder, kind: int, value: int) -> int:
    return cards.token_vocabulary.index((kind, value)) + 1


def _granted_keyword(name: str, source: int = 0) -> torch.Tensor:
    """One `AddKeywords` effect fact granting `name` to object 1."""
    facts = torch.zeros(1, 4, FACT_DIM)
    row = facts[0, 0]
    row[FACT_OBJECT_INDEX] = 1
    row[FACT_KIND_INDEX] = FACT_EFFECT
    row[FACT_ID_INDEX : FACT_ID_INDEX + 2] = torch.tensor(
        _halves(_value("Modification::AddKeywords"))
    )
    row[FACT_DETAIL_INDEX : FACT_DETAIL_INDEX + 2] = torch.tensor(_halves(_value(name)))
    row[FACT_SOURCE_INDEX] = source
    row[FACT_VALID_INDEX] = 1
    return facts


def _fact_encoder() -> FactEncoder:
    encoder = FactEncoder(WIDTH, numeric=6, vocabulary="catalog")
    # A fresh fact output is zero; expose the representation and its gradients.
    with torch.no_grad():
        encoder.output.weight.copy_(torch.eye(WIDTH))
    return encoder


def test_every_record_name_reads_exactly_one_row(cards: SemanticCardEncoder) -> None:
    def by_key(keys: torch.Tensor, rows: torch.Tensor) -> dict[int, int]:
        ordered = keys.tolist()
        assert ordered == sorted(ordered)  # Policy lookup uses searchsorted.
        return dict(zip(ordered, rows.tolist(), strict=True))

    names = by_key(cards.record_name_keys, cards.record_name_rows)
    tokens = by_key(cards.record_token_keys, cards.record_token_rows)
    assert len(set(names.values())) == len(cards.record_name_keys)
    assert all(0 < row < cards.token_embedding.num_embeddings for row in names.values())
    last_program_row = max(tokens.values())

    for space, name, value, kind, token in managym.record_vocabulary():
        row = names.pop(packed(RecordNamespace[space.upper()], value))
        if kind is not None and token is not None:
            assert row == tokens[packed(kind, token)], name
        else:
            assert row > last_program_row, name
    for name, value in managym.decision_memory_names():
        assert names.pop(packed(RecordNamespace.TOKEN, value)) > last_program_row, name
    assert not names


def test_granted_fact_and_printed_keyword_share_one_row(
    cards: SemanticCardEncoder,
) -> None:
    printed = _card_row(cards, 3, _value("Keyword::flying"))
    rows = fact_rows(_granted_keyword("flying"), torch.zeros(1, 2, WIDTH), cards)
    granted = cards.token_embedding(rows.detail_rows[0, :1])
    torch.testing.assert_close(granted[0], cards.token_embedding.weight[printed])


def test_shroud_reaches_policy_tensor_and_learning_tokens(
    cards: SemanticCardEncoder,
) -> None:
    token_rows = dict(
        zip(
            cards.record_token_keys.tolist(),
            cards.record_token_rows.tolist(),
            strict=True,
        )
    )
    shroud_token = token_rows[packed(3, _value("Keyword::shroud"))]
    assert shroud_token > 0
    granted_rows = fact_rows(
        _granted_keyword("shroud"), torch.zeros(1, 2, WIDTH), cards
    )
    torch.testing.assert_close(
        cards.token_embedding(granted_rows.detail_rows[0, :1])[0],
        cards.token_embedding.weight[shroud_token],
    )

    env = kellan_upgrade_root()
    obs = env.observation_for_player(env.current_agent_index())
    raw = json.loads(obs.toJSON())
    permanent = raw["agent_permanents"][0]
    permanent["keywords"]["shroud"] = True
    permanent["card"]["keywords"]["shroud"] = True
    shrouded = managym.Observation.from_json(json.dumps(raw))
    assert shrouded.agent_permanents[0].characteristics.keywords.shroud

    space = ObservationSpace()
    values = observation_arrays(space, shrouded)
    facts = values["facts"]
    keyword_kind = V11_LAYOUT["facts"]["row_kind_names"]["keyword"]
    shroud_halves = _halves(_value("shroud"))
    matches = [
        index
        for index, row in enumerate(facts)
        if row[FACT_VALID_INDEX] == 1.0
        and int(row[FACT_KIND_INDEX]) == keyword_kind
        and (int(row[FACT_ID_INDEX]), int(row[FACT_ID_INDEX + 1])) == shroud_halves
    ]
    assert len(matches) == 1

    object_count = sum(
        values[key].shape[0]
        for key in (
            "agent_player",
            "opponent_player",
            "agent_cards",
            "opponent_cards",
            "agent_permanents",
            "opponent_permanents",
            "stack",
        )
    )
    prepared = fact_rows(
        torch.from_numpy(facts).unsqueeze(0), torch.zeros(1, object_count, WIDTH), cards
    )
    torch.testing.assert_close(
        cards.token_embedding(prepared.id_rows[0, matches[0]]),
        cards.token_embedding.weight[shroud_token],
    )


def test_fact_and_effect_gradients_reach_shared_rows(
    cards: SemanticCardEncoder,
) -> None:
    torch.set_num_threads(1)
    printed = _card_row(cards, 3, _value("Keyword::flying"))
    modification = _card_row(cards, 3, _value("Modification::AddKeywords"))
    source = int(cards.definition_rows.nonzero()[0])  # a definition id + 1
    cards.zero_grad()
    definitions = cards.definitions(program_input(cards))
    out = _fact_encoder()(
        fact_rows(_granted_keyword("flying", source), torch.zeros(1, 2, WIDTH), cards),
        torch.zeros(1, 2, WIDTH),
        cards.token_embedding,
        definitions,
    )
    out.square().sum().backward()
    grad = cards.token_embedding.weight.grad
    assert grad is not None
    assert grad[printed].abs().sum() > 0 and grad[modification].abs().sum() > 0
    assert cards.encoder.weight_ih_l0.grad is not None  # through the source row
    assert cards.encoder.weight_ih_l0.grad.abs().sum() > 0

    cards.zero_grad()
    headers = torch.zeros(1, 128, 18)
    details = torch.zeros(1, 4096, 3)
    members = torch.zeros(1, 2048, 2)
    headers[0, 0, :2] = torch.tensor(_halves(_value("Modification::AddKeywords")))
    headers[0, 0, 8:13] = torch.tensor([2, 1, 1, source, 0])
    headers[0, 0, 13:18] = torch.tensor([0, 1, 0, 1, 1])
    details[0, 0] = torch.tensor([1, *_halves(_value("flying"))])
    members[0, 0] = torch.tensor([2, 1])
    effects = SharedEffectEncoder(WIDTH, numeric=8, vocabulary="catalog")
    definitions = cards.definitions(program_input(cards))
    effects(
        effect_rows(headers, details, members, torch.zeros(1, 2, WIDTH), cards),
        torch.zeros(1, 2, WIDTH),
        cards.token_embedding,
        definitions,
    ).square().sum().backward()
    grad = cards.token_embedding.weight.grad
    assert grad is not None
    assert grad[printed].abs().sum() > 0 and grad[modification].abs().sum() > 0


@pytest.mark.parametrize("empty", [False, True])
def test_catalog_fact_inference_preserves_sparse_rows(
    cards: SemanticCardEncoder, empty: bool
) -> None:
    torch.set_num_threads(1)
    encoder = _fact_encoder()
    source = int(cards.definition_rows.nonzero()[0])
    definitions = cards.definitions(program_input(cards))
    facts = torch.cat(
        (_granted_keyword("flying", source), _granted_keyword("trample", source)), 0
    )
    facts[1] = facts[1].flip(0)
    if empty:
        facts.zero_()
    objects = torch.randn(2, 2, WIDTH)
    expected = encoder(
        fact_rows(facts, objects, cards), objects, cards.token_embedding, definitions
    )
    with torch.inference_mode():
        actual = encoder(
            fact_rows(facts, objects, cards),
            objects,
            cards.token_embedding,
            definitions,
        )
    torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-5)
    if empty:
        torch.testing.assert_close(actual, objects)
    else:
        assert not torch.allclose(actual[:, 0], objects[:, 0])


def test_unknown_ids_fail_admission_instead_of_hashing(
    cards: SemanticCardEncoder,
) -> None:
    space = ObservationSpace()
    spec = record_spec(space, cards)
    facts = np.zeros(1, dtype=batch_layout(space.layout).records["facts"].dtype)
    facts["object"] = facts["valid"] = 1
    facts["kind"] = FACT_EFFECT
    facts["id"] = _value("Modification::AddKeywords")
    facts["detail"] = _value("flying")
    admit_record_rows(spec, facts=facts)

    facts["detail"] = _value("not a keyword")
    with pytest.raises(ValueError, match="outside the record vocabulary"):
        admit_record_rows(spec, facts=facts)
    facts["detail"] = _value("flying")
    facts["id"] = _value("Modification::NoSuchModification")
    with pytest.raises(ValueError, match="outside the record vocabulary"):
        admit_record_rows(spec, facts=facts)
    facts["id"] = _value("Modification::AddKeywords")
    facts["source_definition"] = len(cards.definition_rows)
    with pytest.raises(ValueError, match="unadmitted"):
        admit_record_rows(spec, facts=facts)


def test_catalog_effect_batch_preserves_independent_outputs_and_gradients(
    cards: SemanticCardEncoder,
) -> None:
    """Program boundaries and source gradients survive batched vocabulary lookup."""
    torch.set_num_threads(1)
    env = kellan_upgrade_root()
    space = ObservationSpace()
    observation = observation_arrays(
        space, env.observation_for_player(env.current_agent_index())
    )
    headers = torch.from_numpy(observation["effects"]).repeat(3, 1, 1)
    details = torch.from_numpy(observation["effect_details"]).repeat(3, 1, 1)
    members = torch.from_numpy(observation["effect_members"]).repeat(3, 1, 1)
    # An empty observation between live ones must not shift another program's rows.
    headers[1].zero_()
    count = int(
        torch.cat((members[..., 0].flatten(), headers[..., 10:13:2].flatten())).max()
    )
    objects = torch.randn(3, count, WIDTH)
    effects = SharedEffectEncoder(WIDTH, numeric=8, vocabulary="catalog")
    parameters = [*effects.parameters(), *cards.parameters()]

    def reading(batched: bool) -> tuple[torch.Tensor, list[torch.Tensor | None]]:
        effects.zero_grad(set_to_none=True)
        cards.zero_grad(set_to_none=True)
        definitions = cards.definitions(program_input(cards))
        if batched:
            result = effects(
                effect_rows(headers, details, members, objects, cards),
                objects,
                cards.token_embedding,
                definitions,
            )
        else:
            result = torch.cat(
                [
                    effects(
                        effect_rows(
                            headers[i : i + 1],
                            details[i : i + 1],
                            members[i : i + 1],
                            objects[i : i + 1],
                            cards,
                        ),
                        objects[i : i + 1],
                        cards.token_embedding,
                        definitions,
                    )
                    for i in range(3)
                ]
            )
        result.square().sum().backward()
        return result.detach(), [
            p.grad.clone() if p.grad is not None else None for p in parameters
        ]

    together, joint_gradients = reading(True)
    separate, separate_gradients = reading(False)
    torch.testing.assert_close(together, separate)
    for joint, individual in zip(joint_gradients, separate_gradients, strict=True):
        if joint is None or individual is None:
            assert joint is individual
        else:
            torch.testing.assert_close(joint, individual, rtol=1e-4, atol=1e-5)


def test_effect_admission_rejects_unknown_modification(
    cards: SemanticCardEncoder,
) -> None:
    space = ObservationSpace()
    spec = record_spec(space, cards)
    effects = np.zeros(1, dtype=batch_layout(space.layout).records["effects"].dtype)
    effects["valid"] = 1
    effects["source_definition"] = int(cards.definition_rows.nonzero()[0])
    effects["modification"] = _value("Modification::AddKeywords")
    admit_record_rows(spec, effects=effects)
    effects["modification"] = _value("Modification::NoSuchModification")
    with pytest.raises(ValueError, match="outside the record vocabulary"):
        admit_record_rows(spec, effects=effects)


def test_real_program_ids_map_and_checkpoints_keep_their_vocabulary(
    tmp_path: Path,
) -> None:
    torch.set_num_threads(1)
    env = kellan_upgrade_root()
    obs = env.observation_for_player(env.current_agent_index())
    space = ObservationSpace()
    assert (observation_arrays(space, obs)["effect_details"][..., 0] >= 11).any()
    values = encode_policy_batch(space, [obs])
    fresh = ModelConfig(hidden_dim=16, world=managym.WORLD_SETUP)
    assert fresh.record_vocabulary == "catalog"
    for vocabulary in ("catalog", "hashed"):
        config = fresh.model_copy(update={"record_vocabulary": vocabulary})
        model = ActorCritic(space, config)
        assert hasattr(model.shared_effects, "modification") == (vocabulary == "hashed")
        logits, _ = model(device_input(model, values))
        assert torch.isfinite(logits).all()
        path = tmp_path / f"{vocabulary}.pt"
        save_checkpoint(model, space, path, player_configs=None)
        if vocabulary == "hashed":
            # Frozen checkpoints predate the field; omission means hashed ids.
            checkpoint = read_checkpoint(path, weights_only=False)
            del checkpoint["hypers"]["agent_hypers"]["record_vocabulary"]
            write_checkpoint(checkpoint, path)
        restored, _ = load_checkpoint(str(path))
        assert restored.config.record_vocabulary == vocabulary
        assert restored.architecture_receipt() == model.architecture_receipt()
        torch.testing.assert_close(
            model(device_input(model, values))[0],
            restored(device_input(restored, values))[0],
        )


def test_architecture_identity_names_catalog_only_where_it_applies() -> None:
    space = ObservationSpace()

    def identity(world: str | None, vocabulary: Literal["hashed", "catalog"]) -> str:
        config = ModelConfig(world=world, record_vocabulary=vocabulary)
        return architecture_identity(config, space)

    # Without a world there is no card vocabulary for record ids to read.
    assert identity(None, "catalog") == identity(None, "hashed")
    assert identity(managym.WORLD_SETUP, "catalog") != identity(
        managym.WORLD_SETUP, "hashed"
    )
    assert ModelConfig().model_dump()["record_vocabulary"] == "catalog"


def test_fresh_regimes_can_select_hashed_ids() -> None:
    """A fresh regime naming `hashed` keeps it through serialization and builds
    the hashed tables, so one recipe can train both layouts side by side."""
    regime = ModelConfig(
        hidden_dim=16, world=managym.WORLD_SETUP, record_vocabulary="hashed"
    )
    payload = regime.model_dump()
    assert payload["record_vocabulary"] == "hashed"
    assert ModelConfig.model_validate(payload) == regime
    assert ModelConfig.from_checkpoint(regime.checkpoint_payload()) == regime
    space = ObservationSpace()
    model = ActorCritic(space, regime)
    assert hasattr(model.shared_effects, "modification")
    assert hasattr(model.facts, "ident")


def test_checkpoints_without_the_field_read_hashed_only_with_a_world() -> None:
    world = {"world": managym.WORLD_SETUP}
    assert ModelConfig.from_checkpoint(world).record_vocabulary == "hashed"
    # Without a world the record-vocabulary selector uses the fresh default.
    assert ModelConfig.from_checkpoint({}).record_vocabulary == "catalog"
    explicit = ModelConfig(**world).checkpoint_payload()
    assert ModelConfig.from_checkpoint(explicit).record_vocabulary == "catalog"


def test_checkpoints_without_definition_names_add_them_only_with_a_world() -> None:
    world = {"world": managym.WORLD_SETUP}
    assert ModelConfig.from_checkpoint(world).definition_names
    assert not ModelConfig.from_checkpoint({}).definition_names
    fresh = ModelConfig(**world)
    assert fresh.model_dump()["definition_names"] is False
    assert not ModelConfig.from_checkpoint(fresh.checkpoint_payload()).definition_names
    assert architecture_identity(
        ModelConfig(**world, definition_names=True), ObservationSpace()
    ) != architecture_identity(fresh, ObservationSpace())
