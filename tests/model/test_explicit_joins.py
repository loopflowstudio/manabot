"""Continuation programs follow native frame and viewer-safe reference joins."""

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from manabot.backends import resolve
from manabot.backends.torch.checkpoint import save_checkpoint
from manabot.backends.torch.policy import ActorCritic
from manabot.env.observation import ObservationSpace, encode_policy_batch
from manabot.infra.config import ModelConfig, ObservationConfig
from manabot.model.architecture import architecture_identity
from manabot.verify.text_observation import priority_root
import managym
from tests.fixtures.observation_rows import observation_arrays
from tests.model.prepared_routes import device_input

# The unchanged learning schema's integer token kind.
INTEGER = 4


@pytest.fixture
def fetch_choice() -> managym.Observation:
    env = priority_root((), ("Fabled Passage", "Mountain"))
    obs = env.scenario_refresh()
    for kind in (
        managym.ActionEnum.PRIORITY_ACTIVATE_ABILITY,
        *([managym.ActionEnum.PRIORITY_PASS_PRIORITY] * 8),
    ):
        action = next(
            i
            for i, offer in enumerate(obs.action_space.actions)
            if offer.action_type == kind
        )
        obs, *_ = env.step(action)
        if any(
            frame.effect_execution_reference_positions for frame in obs.continuation
        ):
            return obs
    raise AssertionError("fetch library choice not reached")


def _program_choice(
    obs: managym.Observation,
    *,
    swap_slots: bool = False,
    amount: int = 2,
    departed: str = "eld.fabled_passage",
) -> managym.Observation:
    frames = json.loads(obs.continuation_json())
    for frame in frames:
        for field in (
            "program",
            "effect_execution",
            "effect_execution_references",
            "effect_execution_reference_positions",
        ):
            frame.pop(field, None)
    definition = list(managym.catalog_tokens()["keys"]).index(departed)
    references = [
        {"object": obs.agent_permanents[0].id, "definition": None, "player": None},
        {"object": None, "definition": definition, "player": None},
    ]
    slots = [1, 2]
    if swap_slots:
        references.reverse()
        slots.reverse()
    frames[0].update(
        program=[[INTEGER, 1]],
        effect_execution=[[INTEGER, amount], *[[INTEGER, slot] for slot in slots]],
        effect_execution_reference_positions=[1, 2],
        effect_execution_references=references,
    )
    frames[1].update(program=[[INTEGER, 7]])
    assert frames[0]["controller"] == frames[1]["controller"]
    return managym.Observation.from_json(
        obs.toJSON(), continuation_json=json.dumps(frames)
    )


def _model(*, bucketed_shapes: bool = False) -> ActorCritic:
    torch.set_num_threads(1)
    torch.manual_seed(609)
    model = ActorCritic(
        ObservationSpace(),
        ModelConfig(
            hidden_dim=8, num_attention_heads=2, value_aggregation="masked_mean"
        ),
        bucketed_shapes=bucketed_shapes,
    )
    with torch.no_grad():
        model.facts.output.weight.copy_(torch.eye(8))
    return model


def test_frame_programs_join_live_objects_and_departed_definitions(
    fetch_choice: managym.Observation,
) -> None:
    model = _model()
    original = _program_choice(fetch_choice)
    batch = device_input(model, original)
    programs = batch.facts.programs
    assert programs is not None and programs.joins is not None
    joins = programs.joins
    assert joins.frames.tolist() == [0, 0, 0, 0, 1]
    assert joins.reference_tokens.tolist() == [2, 3]
    assert joins.reference_object_mask.tolist() == [True, False]
    assert programs.numbers.tolist() == [1, 2, 0, 0, 7]
    assert batch.facts.columns.flatten(0, 1)[joins.frame_facts, -1].count_nonzero() == 0
    assert batch.facts.linked.flatten()[joins.frame_facts].count_nonzero() == 0

    cards = model.semantic_cards
    assert cards is not None and batch.programs is not None
    definitions = cards.definitions(batch.programs).detach().requires_grad_()
    objects = torch.randn(1, batch.validity.shape[1], 8, requires_grad=True)
    _, encoded = model.facts(batch.facts, objects, cards.token_embedding, definitions)
    assert encoded is not None
    object_grad, definition_grad = torch.autograd.grad(
        encoded.sum(), (objects, definitions)
    )
    assert object_grad[0, joins.reference_objects[0]].abs().sum() > 0
    assert object_grad.abs().sum(-1).count_nonzero() == 1
    assert definition_grad[joins.reference_definitions[1]].abs().sum() > 0
    changed_objects = objects.detach().clone()
    changed_objects[0, joins.reference_objects[0], 0] += 1
    _, changed = model.facts(
        batch.facts, changed_objects, cards.token_embedding, definitions
    )
    assert not torch.allclose(encoded[:4], changed[:4])
    torch.testing.assert_close(encoded[4], changed[4])

    def embed(obs: managym.Observation) -> tuple[torch.Tensor, torch.Tensor]:
        with torch.no_grad():
            state = model._gather_object_embeddings(device_input(model, obs))
        return state.objects, state.frame_context

    original_objects, context = embed(original)
    swapped = _program_choice(fetch_choice, swap_slots=True)
    _, swapped_context = embed(swapped)
    torch.testing.assert_close(context, swapped_context)
    rel_kind = managym.observation_layout()["relations"]["columns"]["kind"]["index"]
    reference_rows = np.flatnonzero(
        observation_arrays(model.observation_space, original)["relations"][:, rel_kind]
        == 10
    )
    torch.testing.assert_close(
        batch.relation_features[:, reference_rows],
        device_input(model, swapped).relation_features[:, reference_rows].flip(1),
    )
    amount_objects, amount_context = embed(_program_choice(fetch_choice, amount=5))
    torch.testing.assert_close(original_objects, amount_objects, rtol=0, atol=0)
    assert not torch.allclose(context[:, 0], amount_context[:, 0])
    torch.testing.assert_close(context[:, 1], amount_context[:, 1], rtol=0, atol=0)
    _, departed_context = embed(
        _program_choice(fetch_choice, departed="fdn.goblin_surprise")
    )
    assert not torch.allclose(context[:, 0], departed_context[:, 0])


def test_fresh_model_admits_native_execution_and_rejects_missing_positions(
    fetch_choice: managym.Observation,
) -> None:
    model = _model()
    assert model.config.explicit_joins and model.config.world == managym.WORLD_SETUP
    with pytest.raises(ValueError, match="requires a catalog world"):
        ModelConfig(world=None, explicit_joins=True)
    batch = device_input(model, fetch_choice)
    programs = batch.facts.programs
    assert programs is not None and programs.joins is not None
    joins = programs.joins
    assert ((joins.reference_objects < 2) & joins.reference_object_mask).any()
    with torch.no_grad():
        logits, values = model(batch)
    assert torch.isfinite(logits[batch.legal]).all()
    assert torch.isfinite(values).all()
    capture = json.loads(fetch_choice.continuation_json())
    for frame in capture:
        frame.pop("effect_execution_reference_positions", None)
    older = managym.Observation.from_json(
        fetch_choice.toJSON(), continuation_json=json.dumps(capture)
    )
    with pytest.raises(
        ValueError, match="requires effect_execution_reference_positions"
    ):
        device_input(model, older)
    frames = json.loads(fetch_choice.continuation_json())
    frame = next(f for f in frames if f.get("effect_execution_reference_positions"))
    position = frame["effect_execution_reference_positions"][0]
    frame["effect_execution"][position][1] = (
        len(frame["effect_execution_references"]) + 1
    )
    missing_slot = managym.Observation.from_json(
        fetch_choice.toJSON(), continuation_json=json.dumps(frames)
    )
    with pytest.raises(ValueError, match="no matching reference slot"):
        device_input(model, missing_slot)
    legacy_config = ModelConfig.from_checkpoint(
        {"hidden_dim": 8, "num_attention_heads": 2}
    )
    assert legacy_config.world is None and not legacy_config.explicit_joins
    assert (
        ModelConfig.from_checkpoint(legacy_config.checkpoint_payload()) == legacy_config
    )
    legacy = ActorCritic(model.observation_space, legacy_config)
    assert (
        architecture_identity(
            model.config.model_copy(update={"explicit_joins": False}),
            model.observation_space,
        )
        != model.architecture_receipt().identity
    )
    assert architecture_identity(
        legacy_config, model.observation_space
    ) == architecture_identity(
        ModelConfig.model_validate(legacy_config.model_dump()), model.observation_space
    )
    prepared = device_input(legacy, older)
    assert prepared.facts.programs is not None and prepared.facts.programs.joins is None


def test_program_frame_overflow_raises_capacity(
    fetch_choice: managym.Observation,
) -> None:
    space = ObservationSpace(ObservationConfig(max_relations=1))
    with pytest.raises(managym.ObservationCapacity, match="continuation relations"):
        encode_policy_batch(space, [fetch_choice])


def test_frame_programs_match_mlx(
    fetch_choice: managym.Observation, tmp_path: Path
) -> None:
    mx = pytest.importorskip("mlx.core")
    model = _model(bucketed_shapes=True)
    path = tmp_path / "joins.safetensors"
    save_checkpoint(model, model.observation_space, path, player_configs=None)
    mlx, _ = resolve("mlx").load_policy(
        str(path), bucketed_shapes=True, live_tokens=True
    )
    batch = encode_policy_batch(
        model.observation_space, [_program_choice(fetch_choice)]
    )
    torch_batch = device_input(model, batch)
    mlx_batch = mlx.prepare(batch)
    cards = model.semantic_cards
    assert cards is not None and torch_batch.programs is not None
    assert mlx_batch.programs is not None
    assert mlx_batch.facts.compact and not torch_batch.facts.compact
    torch_definitions = cards.definitions(torch_batch.programs)
    mlx_definitions = mlx.programs(mlx_batch.programs)
    # Convert both to the same admitted object coordinates before testing the GRU.
    assert mlx_batch.validity.shape == torch_batch.validity.shape
    objects = torch.randn(*torch_batch.validity.shape, 8)
    _, expected = model.facts(
        torch_batch.facts, objects, cards.token_embedding, torch_definitions
    )
    _, actual = mlx._facts(
        mlx_batch,
        mx.array(objects.numpy()),
        mlx.semantic_cards.token_embedding.weight,
        mlx_definitions,
    )
    np.testing.assert_allclose(
        np.array(actual), expected.detach().numpy(), rtol=1e-5, atol=1e-6
    )
