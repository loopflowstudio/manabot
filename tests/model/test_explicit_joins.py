"""Continuation programs follow native frame and viewer-safe reference joins."""

from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from manabot.backends import resolve, torch as torch_backend
from manabot.backends.parity import TOLERANCES, gradient_agreement, minibatch_loss
from manabot.backends.torch.checkpoint import (
    load_checkpoint,
    read_policy,
    restore_policy,
    save_checkpoint,
)
from manabot.backends.torch.learner import Learner as TorchLearner
from manabot.backends.torch.policy import ActorCritic, ObjectEncoder, PolicyInference
from manabot.env.observation import ObservationSpace, columns, encode_policy_batch
from manabot.infra.config import ModelConfig, ObservationConfig
from manabot.model.architecture import architecture_identity
from manabot.model.writer_catalog import writer_catalog
from manabot.policy.batching import concatenate
from manabot.policy.binding import bind_catalog, packed
from manabot.policy.checkpoint import canonical_parameters
from manabot.policy.prepare import Prepared, reference_distribution
from manabot.policy.protocol import Precision, Settings, Targets
from manabot.semantic.learning import TOKEN_KINDS
from manabot.semantic.text_observation import (
    TextEncodingError,
    capture_text_decision,
    render_decision,
)
from manabot.verify.text_observation import priority_root
import managym
from tests.fixtures.observation_rows import observation_arrays, pack_rows, packed_batch
from tests.model.prepared_routes import device_input

# The unchanged learning schema's integer token kind.
INTEGER = 4


@pytest.fixture(autouse=True)
def limit_torch_threads(request: pytest.FixtureRequest) -> None:
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    request.addfinalizer(lambda: torch.set_num_threads(threads))


@pytest.fixture(scope="module")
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
    nested: bool = False,
) -> managym.Observation:
    frames = json.loads(obs.continuation_json())
    for frame in frames:
        for field in (
            "program",
            "program_clause_positions",
            "effect_execution",
            "effect_execution_references",
            "effect_execution_reference_positions",
        ):
            frame.pop(field, None)
        if not nested:
            frame["parent"] = None
            frame.pop("asks", None)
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


def _step_offer(
    env: managym.Env,
    obs: managym.Observation,
    kind: managym.ActionEnum,
    *,
    focus: int | None = None,
) -> managym.Observation:
    index = next(
        i
        for i, offer in enumerate(obs.action_space.actions)
        if offer.action_type == kind and (focus is None or offer.focus == [focus])
    )
    return env.step(index)[0]


def _capture_with_frames(capture: str, frames: list[dict[str, object]]) -> str:
    payload = json.loads(capture)
    payload.pop("digest")
    payload["frames"] = frames
    payload["digest"] = sha256(
        json.dumps(
            payload, sort_keys=True, ensure_ascii=False, separators=(",", ":")
        ).encode()
    ).hexdigest()
    return json.dumps(payload)


def _stack_text(text: str) -> str:
    return text.split("Stack (native order, top to bottom):\n", 1)[1].split("\n\n", 1)[
        0
    ]


def stacked_spell_positions() -> dict[str, managym.Observation]:
    """A printed Omen and the retained programs of a prepared spell and its copy."""
    actions = managym.ActionEnum
    omen = priority_root(
        ("Twinmaw Stormbrood",), ("Mountain", "Mountain"), opponent=("Gray Ogre",)
    )
    target = _step_offer(omen, omen.scenario_refresh(), actions.PRIORITY_CAST_SPELL)
    stacked = _step_offer(omen, target, actions.CHOOSE_TARGET)
    assert len(stacked.stack_objects) == 1
    frame = stacked.continuation[0]
    assert (
        frame.spell_profile == 2 and not frame.reads_own_program and not frame.program
    )

    crafter = priority_root(
        ("Heartwood Crafter",), ("Forest",) * 5 + ("Codie, Ravenous Codex",)
    )
    prepared = crafter.scenario_refresh()
    for kind in (
        actions.PRIORITY_CAST_SPELL,
        actions.PRIORITY_PASS_PRIORITY,
        actions.PRIORITY_PASS_PRIORITY,
        actions.PRIORITY_CAST_SPELL,
        actions.PRIORITY_PASS_PRIORITY,
        actions.PRIORITY_PASS_PRIORITY,
    ):
        prepared = _step_offer(crafter, prepared, kind)
    assert [spell.from_prepared for spell in prepared.stack_objects] == [False, True]
    copy, original = prepared.continuation[:2]
    assert copy.reads_own_program and original.reads_own_program
    assert copy.program == original.program and original.program
    return {"stacked Omen": stacked, "prepared spell and copy": prepared}


def test_stacked_omen_reads_its_printed_profile() -> None:
    obs = stacked_spell_positions()["stacked Omen"]
    joined = _model()
    space = joined.observation_space
    batch = encode_policy_batch(space, [obs])
    archive = managym.ObservationBatch.from_bytes(batch.to_bytes())
    prepared = joined.prepare(archive)
    assert prepared.stack_slices is not None and prepared.relation_slices is not None
    program = prepared.stack_slices[0, 0]
    assert program > 0 and prepared.relation_slices[0, 0, 0] == program
    assert prepared.relation_slices[0, 1, 1] > 0

    frames = json.loads(obs.continuation_json())
    del frames[0]["spell_profile"]
    before = managym.Observation.from_json(
        obs.toJSON(), continuation_json=json.dumps(frames)
    )
    legacy = ActorCritic(space, ModelConfig(explicit_joins=False))
    earlier = legacy.prepare(encode_policy_batch(space, [before]))
    current = legacy.prepare(archive)
    np.testing.assert_array_equal(current.relation_features, earlier.relation_features)


@pytest.mark.parametrize(
    ("creature", "lands"),
    [
        ("Kellan, Planar Trailblazer", ("Mountain",) * 5),
        ("Rhys the Redeemed", ("Forest",) * 6),
    ],
)
def test_repriced_activations_join_printed_abilities_and_restore_their_numbers(
    creature: str, lands: tuple[str, ...]
) -> None:
    env = priority_root((), (creature, "Training Grounds", *lands))
    obs = env.scenario_refresh()
    offers = [
        index
        for index, action in enumerate(obs.action_space.actions)
        if action.action_type == managym.ActionEnum.PRIORITY_ACTIVATE_ABILITY
    ]
    assert [obs.action_space.actions[index].ability_index for index in offers] == [0, 1]

    model = _model()
    space = model.observation_space
    batch = encode_policy_batch(space, [obs])
    packed = model.prepare(managym.ObservationBatch.from_bytes(batch.to_bytes()))
    assert packed.action_slices is not None
    first, second = packed.action_slices[offers]
    assert 0 < first != second > 0
    np.testing.assert_array_equal(*packed.action_features[offers])

    restored = managym.Observation.from_json(obs.toJSON())
    missed = model.prepare(encode_policy_batch(space, [restored]))
    assert missed.action_slices is not None and not missed.action_slices[offers].any()
    assert not np.array_equal(*missed.action_features[offers])
    with torch.no_grad():
        for prepared in (packed, missed):
            logits, _ = model(device_input(model, prepared))
            first_logit, second_logit = logits[0, offers]
            assert first_logit != second_logit


def test_stack_programs_follow_object_identity() -> None:
    actions = managym.ActionEnum
    env = priority_root(
        (), ("Kellan, Planar Trailblazer", "Mountain") + ("Mountain",) * 5
    )
    obs = env.scenario_refresh()
    for ability in (0, 1):
        offer = next(
            i
            for i, offer in enumerate(obs.action_space.actions)
            if offer.action_type == actions.PRIORITY_ACTIVATE_ABILITY
            and offer.ability_index == ability
        )
        obs = env.step(offer)[0]
    assert len(obs.stack_objects) == 2

    model = _model()
    space = model.observation_space
    frames = json.loads(obs.continuation_json())
    assert len(frames) == 2
    batch = encode_policy_batch(space, [obs])
    expected = model.prepare(batch)
    assert expected.stack_slices is not None
    first, second = expected.stack_slices[0, :2]
    assert 0 < first != second > 0

    def restore(frames: list[dict[str, object]]) -> managym.Observation:
        return managym.Observation.from_json(
            obs.toJSON(), continuation_json=json.dumps(frames)
        )

    reordered = encode_policy_batch(space, [restore(frames[::-1])])
    archived = managym.ObservationBatch.from_bytes(reordered.to_bytes())
    recovered = model.prepare(archived)
    np.testing.assert_array_equal(recovered.stack_slices, expected.stack_slices)

    mismatched = [dict(frame) for frame in frames]
    mismatched[0]["ability"], mismatched[1]["ability"] = (
        mismatched[1]["ability"],
        mismatched[0]["ability"],
    )
    with pytest.raises(ValueError, match="continuation stack association"):
        restore(mismatched)

    kind, stack, valid = columns("relations", "kind", "stack", "valid")
    relations = observation_arrays(space, obs)["relations"][None]
    headers = (relations[..., kind] == 1) & (relations[..., stack] != 0)
    relations[..., stack][headers] = relations[..., stack][headers][::-1]
    mismatched_batch = packed_batch(
        batch,
        {
            "relations": pack_rows(
                space, "relations", relations, relations[..., valid] == 1
            )
        },
    )
    with pytest.raises(
        ValueError, match="invalid packed continuation stack association"
    ):
        model.prepare(mismatched_batch)
    with pytest.raises(
        ValueError, match="invalid packed continuation stack association"
    ):
        managym.ObservationBatch.from_bytes(mismatched_batch.to_bytes())


@pytest.mark.parametrize("departed", [False, True], ids=["live", "departed"])
def test_stack_ability_headers_bind_the_recorded_source(departed: bool) -> None:
    actions = managym.ActionEnum
    env = priority_root(
        ("Hero's Downfall",),
        ("Shivan Dragon", "Shivan Dragon", "Mountain", "Mountain", *("Swamp",) * 3),
    )
    obs = env.scenario_refresh()
    first, second = [
        p.id for p in obs.agent_permanents if p.characteristics.name == "Shivan Dragon"
    ]
    for source in (first, second):
        obs = _step_offer(env, obs, actions.PRIORITY_ACTIVATE_ABILITY, focus=source)
    if departed:
        obs = _step_offer(env, obs, actions.PRIORITY_CAST_SPELL)
        obs = _step_offer(env, obs, actions.CHOOSE_TARGET, focus=first)
        for _ in range(2):
            obs = _step_offer(env, obs, actions.PRIORITY_PASS_PRIORITY)

    top, bottom = obs.stack_objects
    assert top.source_permanent_id == second and bottom.source_permanent_id == first
    assert top.source_card_registry_key == bottom.source_card_registry_key
    assert top.ability_index == bottom.ability_index
    assert [frame.source.object for frame in obs.continuation] == [
        second,
        None if departed else first,
    ]
    assert obs.continuation[1].source.definition == bottom.source_card_registry_key

    viewer = json.loads(obs.toJSON())
    viewer["stack_objects"].reverse()
    reordered = managym.Observation.from_json(
        json.dumps(viewer), continuation_json=obs.continuation_json()
    )
    capture = capture_text_decision(env)
    frames = json.loads(capture.capture_json)["frames"]
    assert render_decision(capture.capture_json).text == capture.text
    reordered_text = render_decision(
        _capture_with_frames(capture.capture_json, frames[::-1])
    ).text
    assert _stack_text(reordered_text) == _stack_text(capture.text)
    stack_link, source, source_definition, valid = columns(
        "relations", "stack", "source", "source_definition", "valid"
    )
    space = ObservationSpace()
    batch = encode_policy_batch(space, [obs])
    reordered_batch = encode_policy_batch(space, [reordered])
    archive = managym.ObservationBatch.from_bytes(reordered_batch.to_bytes())
    arrays = observation_arrays(space, reordered)
    np.testing.assert_array_equal(arrays["relations"][:2, stack_link], [2, 1])
    stack_sources = arrays["stack"][:2, columns("stack", "source")[0]]
    np.testing.assert_array_equal(arrays["relations"][:2, source], stack_sources[::-1])
    assert (stack_sources[0] == 0) == departed
    assert stack_sources[1] > 0
    models = [_model(bucketed_shapes=bucketed) for bucketed in (False, True)]
    for model in models:
        before, after = (
            model.prepare(batch).stack_slices,
            model.prepare(archive).stack_slices,
        )
        assert before is not None and after is not None
        assert before[0, 0] == before[0, 1] > 0
        np.testing.assert_array_equal(after, before)

    relations = observation_arrays(space, obs)["relations"][None]
    if departed:
        # There is no live object join for the departed Dragon. Its saved
        # definition must still agree with the stack entry.
        frames[1]["source"]["definition"] = None
        relations[0, 1, source_definition] = 0
    else:
        frames[0]["stack_object_id"], frames[1]["stack_object_id"] = (
            frames[1]["stack_object_id"],
            frames[0]["stack_object_id"],
        )
        relations[0, :2, stack_link] = [2, 1]

    with pytest.raises(ValueError, match="continuation stack association"):
        managym.Observation.from_json(
            obs.toJSON(), continuation_json=json.dumps(frames)
        )
    with pytest.raises(TextEncodingError, match="continuation stack association"):
        render_decision(_capture_with_frames(capture.capture_json, frames))
    mismatched = packed_batch(
        batch,
        {
            "relations": pack_rows(
                space, "relations", relations, relations[..., valid] == 1
            )
        },
    )
    for model in models:
        with pytest.raises(
            ValueError, match="invalid packed continuation stack association"
        ):
            model.prepare(mismatched)
    with pytest.raises(
        ValueError, match="invalid packed continuation stack association"
    ):
        managym.ObservationBatch.from_bytes(mismatched.to_bytes())


def test_resolving_activation_keeps_its_printed_slice(
    fetch_choice: managym.Observation,
) -> None:
    actions = managym.ActionEnum
    env = priority_root((), ("Fabled Passage", "Mountain"))
    stacked = _step_offer(
        env, env.scenario_refresh(), actions.PRIORITY_ACTIVATE_ABILITY
    )
    model = _model()
    space = model.observation_space
    prepared = model.prepare(encode_policy_batch(space, [stacked]))
    assert prepared.stack_slices is not None
    program = prepared.stack_slices[0, 0]
    assert program > 0
    assert not fetch_choice.stack_objects
    restored = managym.Observation.from_json(
        fetch_choice.toJSON(), continuation_json=fetch_choice.continuation_json()
    )
    for obs in (fetch_choice, restored):
        [owner] = [frame for frame in obs.continuation if frame.resolution_ability]
        assert owner.kind == 5 and not owner.program and owner.stack_object_id is None
        batch = encode_policy_batch(space, [obs])
        for rows in (batch, managym.ObservationBatch.from_bytes(batch.to_bytes())):
            resolved = model.prepare(rows)
            assert resolved.relation_slices is not None
            np.testing.assert_array_equal(
                resolved.relation_slices[0, :, 0][
                    resolved.relation_slices[0, :, 0] != 0
                ],
                [program],
            )


@pytest.mark.parametrize("retained", [False, True], ids=["opt", "peer-review"])
def test_resolving_spell_inherits_its_stack_program(retained: bool) -> None:
    actions = managym.ActionEnum
    if retained:
        env = priority_root(("Semester Foreseer",), ("Island",) * 7)
        path = (
            actions.PRIORITY_CAST_SPELL,
            *([actions.PRIORITY_PASS_PRIORITY] * 4),
            actions.DECLINE_CHOICE,
            actions.PRIORITY_CAST_SPELL,
        )
    else:
        env = priority_root(("Opt", "Opt"), ("Island", "Island"))
        path = (actions.PRIORITY_CAST_SPELL, actions.PRIORITY_CAST_SPELL)
    obs = env.scenario_refresh()
    for action in (
        *path,
        actions.PRIORITY_PASS_PRIORITY,
        actions.PRIORITY_PASS_PRIORITY,
    ):
        obs = _step_offer(env, obs, action)

    frames = obs.continuation
    owner = obs.stack_objects[0]
    assert owner.characteristics is not None
    assert owner.characteristics.name == ("Peer Review" if retained else "Opt")
    assert owner.from_prepared == retained
    root = len(obs.stack_objects)
    asking = len(frames) - 1
    assert frames[root].kind == 5 and frames[root].parent is None
    assert frames[root].stack_object_id == owner.stack_object_id
    assert all(not frame.program for frame in frames[root:])
    assert frames[asking].asks == 1
    assert frames[0].reads_own_program == retained

    capture = capture_text_decision(env)
    assert render_decision(capture.capture_json).text == capture.text
    frames_json = obs.continuation_json()
    viewer_json = obs.toJSON()
    restored = managym.Observation.from_json(viewer_json, continuation_json=frames_json)
    model = _model(bucketed_shapes=True).eval()
    space = model.observation_space
    batch = encode_policy_batch(space, [obs])
    archive = managym.ObservationBatch.from_bytes(batch.gather([(batch, 0)]).to_bytes())
    positions = [(batch, 0), (archive, 0), (encode_policy_batch(space, [restored]), 0)]
    if not retained:
        assert len(obs.stack_objects) == 2
        assert (
            obs.stack_objects[1].source_card_registry_key
            == owner.source_card_registry_key
        )
        viewer = json.loads(viewer_json)
        viewer["stack_objects"].reverse()
        reordered = managym.Observation.from_json(
            json.dumps(viewer), continuation_json=frames_json
        )
        reordered_batch = encode_policy_batch(space, [reordered])
        positions.append(
            (managym.ObservationBatch.from_bytes(reordered_batch.to_bytes()), 1)
        )

    for rows, slot in positions:
        prepared = model.prepare(rows)
        assert (
            prepared.stack_slices is not None and prepared.relation_slices is not None
        )
        if retained:
            assert prepared.stack_slices[0, slot] == 0
            programs = prepared.facts.programs
            assert programs is not None and programs.joins is not None
            assert np.count_nonzero(programs.joins.frames == 0) == len(
                frames[0].program
            )
        else:
            program = prepared.stack_slices[0, slot]
            assert program > 0 and prepared.relation_slices[0, 0, 0] == program
        assert prepared.decision_frames is not None
        assert prepared.decision_frames.tolist() == [asking]
        assert [
            (level.parents.tolist(), level.children.tolist())
            for level in prepared.frame_parents
        ] == [
            ([0], [root]),
            *[([child - 1], [child]) for child in range(root + 1, asking + 1)],
        ]

    historical_frames = json.loads(frames_json)
    del historical_frames[root]["stack_object_id"]
    historical = managym.Observation.from_json(
        viewer_json, continuation_json=json.dumps(historical_frames)
    )
    legacy = ActorCritic(
        space, model.config.model_copy(update={"explicit_joins": False})
    ).eval()
    with torch.no_grad():
        current_state = model._gather_object_embeddings(device_input(model, archive))
        historical_state = model._gather_object_embeddings(
            device_input(model, historical)
        )
        assert not torch.allclose(
            current_state.frame_context[:, asking],
            historical_state.frame_context[:, asking],
        )
        legacy.facts.output.weight.copy_(0.1 * torch.eye(8))
        for actual, expected in zip(
            legacy(device_input(legacy, archive)),
            legacy(device_input(legacy, historical)),
            strict=True,
        ):
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    if not retained:
        swapped_frames = json.loads(frames_json)
        swapped_frames[0]["stack_object_id"], swapped_frames[1]["stack_object_id"] = (
            swapped_frames[1]["stack_object_id"],
            swapped_frames[0]["stack_object_id"],
        )
        with pytest.raises(ValueError, match="continuation stack association"):
            managym.Observation.from_json(
                viewer_json, continuation_json=json.dumps(swapped_frames)
            )

        historical_frames[root]["stack_object_id"] = obs.stack_objects[
            1
        ].stack_object_id
        with pytest.raises(ValueError, match="continuation stack association"):
            managym.Observation.from_json(
                viewer_json, continuation_json=json.dumps(historical_frames)
            )
        relation_kind, frame, stack, valid = columns(
            "relations", "kind", "frame", "stack", "valid"
        )
        relations = observation_arrays(space, obs)["relations"][None]
        headers = relations[..., relation_kind] == 1
        spell_headers = headers & np.isin(relations[..., frame], [1, 2])
        root_header = headers & (relations[..., frame] == root + 1)
        assert relations[..., stack][spell_headers].tolist() == [1, 2]
        assert relations[..., stack][root_header].tolist() == [1]
        for mask, links in ((spell_headers, [2, 1]), (root_header, [2])):
            mismatched_relations = relations.copy()
            mismatched_relations[..., stack][mask] = links
            mismatched = packed_batch(
                batch,
                {
                    "relations": pack_rows(
                        space,
                        "relations",
                        mismatched_relations,
                        relations[..., valid] == 1,
                    )
                },
            )
            with pytest.raises(
                ValueError, match="invalid packed continuation stack association"
            ):
                model.prepare(mismatched)
            with pytest.raises(
                ValueError, match="invalid packed continuation stack association"
            ):
                managym.ObservationBatch.from_bytes(mismatched.to_bytes())


def test_observation_rejects_a_different_spell_continuation() -> None:
    actions = managym.ActionEnum

    def stack_spell(name: str, *, modal: bool) -> managym.Observation:
        env = priority_root((name,), ("Mountain",) * 2, opponent=("Gray Ogre",))
        obs = _step_offer(env, env.scenario_refresh(), actions.PRIORITY_CAST_SPELL)
        if modal:
            obs = _step_offer(env, obs, actions.CHOOSE_MODE)
        return _step_offer(env, obs, actions.CHOOSE_TARGET)

    abrade = stack_spell("Abrade", modal=True)
    bolt = stack_spell("Lightning Bolt", modal=False)
    with pytest.raises(ValueError, match="continuation stack association"):
        managym.Observation.from_json(
            abrade.toJSON(), continuation_json=bolt.continuation_json()
        )


def test_legacy_fact_budget_excludes_retained_spell_programs() -> None:
    obs = stacked_spell_positions()["prepared spell and copy"]
    ordinary = ObservationSpace()
    original = encode_policy_batch(ordinary, [obs])
    tables = original.tables()
    base_count = int(np.frombuffer(tables["facts"][1], np.int32)[-1])
    retained_count = int(np.frombuffer(tables["retained_programs"][1], np.int32)[-1])
    assert retained_count == 20
    space = ObservationSpace(ObservationConfig(max_facts=max(1, base_count)))
    constrained = encode_policy_batch(space, [obs])
    archive = managym.ObservationBatch.from_bytes(constrained.to_bytes())

    frames = json.loads(obs.continuation_json())
    for frame in frames[:2]:
        for field in (
            "program",
            "program_description",
            "program_clause_positions",
            "program_requires_joins",
            "reads_own_program",
            "stack_object_id",
        ):
            frame.pop(field, None)
    base = managym.Observation.from_json(
        obs.toJSON(), continuation_json=json.dumps(frames)
    )
    base_batch = encode_policy_batch(space, [base])
    assert archive.tables()["facts"] == base_batch.tables()["facts"]

    config = ModelConfig(hidden_dim=8, num_attention_heads=2, explicit_joins=False)
    legacy = ActorCritic(space, config).eval()
    with torch.no_grad():
        legacy.facts.output.weight.copy_(0.1 * torch.eye(8))
        for actual, expected in zip(
            legacy(device_input(legacy, archive)),
            legacy(device_input(legacy, base_batch)),
            strict=True,
        ):
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    joined = ActorCritic(space, config.model_copy(update={"explicit_joins": True}))
    with pytest.raises(managym.ObservationCapacity, match="facts"):
        joined.prepare(archive)


def test_granted_activation_preserves_the_legacy_fact_budget() -> None:
    actions = managym.ActionEnum
    env = priority_root(
        (),
        ("Trusty Boomerang", "Gray Ogre", "Mountain", "Mountain"),
        opponent=("Gray Ogre",),
    )
    obs = env.scenario_refresh()
    ogre = next(
        row.id
        for row in obs.agent_permanents
        if row.characteristics.name == "Gray Ogre"
    )
    for action in (
        actions.PRIORITY_ACTIVATE_ABILITY,
        actions.CHOOSE_TARGET,
        actions.PRIORITY_PASS_PRIORITY,
        actions.PRIORITY_PASS_PRIORITY,
    ):
        obs = _step_offer(env, obs, action)
    launch = _step_offer(env, obs, actions.PRIORITY_ACTIVATE_ABILITY, focus=ogre)
    stacked = _step_offer(env, launch, actions.CHOOSE_TARGET)
    config = ModelConfig(hidden_dim=8, num_attention_heads=2, explicit_joins=False)
    for obs, kind in ((launch, 4), (stacked, 2)):
        frames = json.loads(obs.continuation_json())
        frame = next(frame for frame in frames if frame["kind"] == kind)
        assert frame["program_requires_joins"] and len(frame["program"]) == 14
        unconstrained = encode_policy_batch(ObservationSpace(), [obs])
        facts = unconstrained.tables()["facts"]
        count = int(np.frombuffer(facts[1], np.int32)[-1])
        space = ObservationSpace(ObservationConfig(max_facts=max(1, count)))
        batch = encode_policy_batch(space, [obs])
        archive = managym.ObservationBatch.from_bytes(batch.to_bytes())
        for key in (
            "program",
            "program_description",
            "program_clause_positions",
            "program_clause_reference_positions",
            "program_requires_joins",
            "reads_own_program",
        ):
            frame.pop(key, None)
        old = managym.Observation.from_json(
            obs.toJSON(), continuation_json=json.dumps(frames)
        )
        old_batch = encode_policy_batch(space, [old])
        assert archive.tables()["facts"] == old_batch.tables()["facts"] == facts
        legacy = ActorCritic(space, config).eval()
        with torch.no_grad():
            legacy.facts.output.weight.copy_(0.1 * torch.eye(8))
            for actual, expected in zip(
                legacy(device_input(legacy, archive)),
                legacy(device_input(legacy, old_batch)),
                strict=True,
            ):
                torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        joined = ActorCritic(space, config.model_copy(update={"explicit_joins": True}))
        with pytest.raises(managym.ObservationCapacity, match="facts"):
            joined.prepare(archive)


@pytest.mark.parametrize("stack_slot", [0, 1])
def test_targeted_abilities_on_one_source_join_distinct_stack_rows(
    stack_slot: int,
) -> None:
    actions = managym.ActionEnum
    env = priority_root(
        ("Bolt Bend",),
        ("Wildheart Invoker", "Mountain", *("Forest",) * 16),
        opponent=("Gray Ogre",),
    )
    obs = env.scenario_refresh()
    for _ in range(2):
        obs = _step_offer(env, obs, actions.PRIORITY_ACTIVATE_ABILITY)
        obs = _step_offer(env, obs, actions.CHOOSE_TARGET)
        obs = _step_offer(env, obs, actions.PAY_COST)
    obs = _step_offer(env, obs, actions.PRIORITY_CAST_SPELL)
    selected = obs.stack_objects[stack_slot].stack_object_id
    offer = next(
        i
        for i, action in enumerate(obs.action_space.actions)
        if action.action_type == actions.CHOOSE_TARGET and action.focus == [selected]
    )
    model = _model()
    space = model.observation_space
    focus = model.prepare(encode_policy_batch(space, [obs])).focus[offer, 0]
    stacked = env.step(offer)[0]
    target = stacked.continuation[0].targets[0]
    assert target.stack_object_id == selected
    assert target.reference.object == next(
        permanent.id
        for permanent in stacked.agent_permanents
        if permanent.characteristics.name == "Wildheart Invoker"
    )
    # Bolt Bend is now on top of both abilities.
    assert stacked.stack_objects[stack_slot + 1].stack_object_id == selected
    target_row = focus + 1
    batch = encode_policy_batch(space, [stacked])
    archived = managym.ObservationBatch.from_bytes(batch.to_bytes())
    assert model.prepare(batch).relation_objects[1][1] == target_row
    assert model.prepare(archived).relation_objects[1][1] == target_row
    restored = managym.Observation.from_json(
        stacked.toJSON(), continuation_json=stacked.continuation_json()
    )
    assert (
        model.prepare(encode_policy_batch(space, [restored])).relation_objects[1][1]
        == target_row
    )
    legacy = ActorCritic(space, ModelConfig(explicit_joins=False))
    assert legacy.prepare(archived).relation_objects[1][1] < focus

    live = capture_text_decision(env)
    alias = f"S{stack_slot + 2}"

    frames = json.loads(live.capture_json)["frames"]
    stack = _stack_text(live.text)
    assert f"targets clause 1: {alias}." in stack
    assert f"target 1, clause 1: {alias};" in live.text
    assert render_decision(live.capture_json).text == live.text
    reordered = render_decision(_capture_with_frames(live.capture_json, frames[::-1]))
    assert _stack_text(reordered.text) == stack

    error = "invalid continuation stack association: missing stack frame"
    incomplete = [dict(frame) for frame in frames]
    incomplete[0].pop("stack_object_id")
    with pytest.raises(ValueError, match=error):
        managym.Observation.from_json(
            stacked.toJSON(), continuation_json=json.dumps(incomplete)
        )
    with pytest.raises(TextEncodingError, match=error):
        render_decision(_capture_with_frames(live.capture_json, incomplete))

    # Bypass JSON admission to exercise the packed readers independently.
    kind, stack_column, valid = columns("relations", "kind", "stack", "valid")
    relations = observation_arrays(space, stacked)["relations"][None]
    bolt_bend = (relations[..., kind] == 1) & (relations[..., stack_column] == 1)
    assert bolt_bend.sum() == 1
    relations[..., stack_column][bolt_bend] = 0
    incomplete_batch = packed_batch(
        batch,
        {
            "relations": pack_rows(
                space, "relations", relations, relations[..., valid] == 1
            )
        },
    )
    with pytest.raises(ValueError, match=error):
        model.prepare(incomplete_batch)
    with pytest.raises(ValueError, match=error):
        managym.ObservationBatch.from_bytes(incomplete_batch.to_bytes())

    for frame in incomplete:
        frame.pop("stack_object_id", None)
    incomplete[0]["targets"] = [
        {
            key: value
            for key, value in frames[0]["targets"][0].items()
            if key != "stack_object_id"
        }
    ]
    historical = render_decision(_capture_with_frames(live.capture_json, incomplete))
    assert "targets clause 1: P1 (Wildheart Invoker)." in _stack_text(historical.text)

    retarget = stacked
    for _ in range(8):
        retarget = _step_offer(env, retarget, actions.PRIORITY_PASS_PRIORITY)
        if any(
            frame.asks and frame.effect_execution_stack_targets
            for frame in retarget.continuation
        ):
            break
    asking = next(frame for frame in retarget.continuation if frame.asks)
    assert asking.kind == 6
    [(position, identity)] = asking.effect_execution_stack_targets
    assert identity == selected
    token_kind, slot = asking.effect_execution[position]
    assert token_kind == INTEGER
    assert (
        asking.effect_execution_references[slot - 1].object == target.reference.object
    )
    retarget_text = capture_text_decision(env)
    assert render_decision(retarget_text.capture_json).text == retarget_text.text

    retarget_batch = encode_policy_batch(space, [retarget])
    arrays = observation_arrays(space, retarget)
    stack_column, valid_fact = columns("facts", "reference_stack", "valid")
    [fact] = np.flatnonzero(arrays["facts"][:, stack_column])
    assert arrays["facts"][fact, stack_column] == stack_slot + 2
    # The resolving Bolt Bend is still the topmost stack entry.
    assert retarget.stack_objects[stack_slot + 1].stack_object_id == selected
    assert f"E{slot} at execution token {position + 1}: {alias}" in retarget_text.text
    retarget_restored = managym.Observation.from_json(
        retarget.toJSON(), continuation_json=retarget.continuation_json()
    )
    for rows in (
        retarget_batch,
        managym.ObservationBatch.from_bytes(retarget_batch.to_bytes()),
        encode_policy_batch(space, [retarget_restored]),
    ):
        programs = model.prepare(rows).facts.programs
        assert programs is not None and programs.joins is not None
        joins = programs.joins
        [reference] = np.flatnonzero(joins.reference_tokens == programs.positions[fact])
        assert joins.reference_objects[reference] == target_row
        assert joins.reference_object_mask[reference]
        legacy_programs = legacy.prepare(rows).facts.programs
        assert legacy_programs is not None
        assert legacy_programs.numbers[legacy_programs.positions[fact]] == slot

    if stack_slot == 0:
        execution_only = json.loads(retarget_text.capture_json)["frames"]
        for frame in execution_only:
            frame.pop("stack_object_id", None)
            for target_json in frame.get("targets", []):
                target_json.pop("stack_object_id", None)
        rendered = render_decision(
            _capture_with_frames(retarget_text.capture_json, execution_only)
        )
        assert f"E{slot} at execution token {position + 1}: {alias}" in rendered.text

        execution = next(frame for frame in execution_only if frame.get("asks"))
        execution["effect_execution_stack_targets"] = [
            [position, target.reference.object]
        ]
        error = "invalid continuation stack association for targeted ability"
        with pytest.raises(ValueError, match=error):
            managym.Observation.from_json(
                retarget.toJSON(), continuation_json=json.dumps(execution_only)
            )
        with pytest.raises(TextEncodingError, match=error):
            render_decision(
                _capture_with_frames(retarget_text.capture_json, execution_only)
            )

        facts = arrays["facts"][None]
        facts[0, fact, stack_column] = 1  # The resolving spell is not an ability.
        invalid = packed_batch(
            retarget_batch,
            {"facts": pack_rows(space, "facts", facts, facts[..., valid_fact] == 1)},
        )
        with pytest.raises(ValueError, match="invalid continuation target stack row"):
            model.prepare(invalid)
        with pytest.raises(ValueError, match="invalid execution stack target"):
            managym.ObservationBatch.from_bytes(invalid.to_bytes())

        # Two exact operands can reuse one legacy source slot in one program.
        frames = json.loads(retarget.continuation_json())
        asking_json = next(frame for frame in frames if frame.get("asks"))
        other = len(asking_json["effect_execution"])
        asking_json["effect_execution"].append([INTEGER, slot])
        asking_json["effect_execution_reference_positions"].append(other)
        asking_json["effect_execution_stack_targets"].append(
            [other, retarget.stack_objects[2].stack_object_id]
        )
        both = managym.Observation.from_json(
            retarget.toJSON(), continuation_json=json.dumps(frames)
        )
        arrays = observation_arrays(space, both)
        exact_facts = np.flatnonzero(arrays["facts"][:, stack_column])
        programs = model.prepare(encode_policy_batch(space, [both])).facts.programs
        assert programs is not None and programs.joins is not None
        joins = programs.joins
        references = np.isin(joins.reference_tokens, programs.positions[exact_facts])
        np.testing.assert_array_equal(
            joins.reference_objects[references], [target_row, target_row + 1]
        )


def test_saved_policy_reads_archived_inline_trigger(tmp_path: Path) -> None:
    env = priority_root(
        ("Earth Rumble",), ("Forest",) * 4 + ("Craw Wurm",), opponent=("Gray Ogre",)
    )
    obs = env.scenario_refresh()
    for kind in (
        managym.ActionEnum.PRIORITY_CAST_SPELL,
        managym.ActionEnum.CHOOSE_TARGET,
        managym.ActionEnum.PRIORITY_PASS_PRIORITY,
        managym.ActionEnum.PRIORITY_PASS_PRIORITY,
    ):
        index = next(
            index
            for index, offer in enumerate(obs.action_space.actions)
            if offer.action_type == kind
        )
        obs = env.step(index)[0]
    [(index, trigger)] = [
        (index, frame) for index, frame in enumerate(obs.continuation) if frame.asks
    ]
    assert trigger.reads_own_program
    assert len(trigger.program_clause_positions) == 2

    model = _model()
    space = model.observation_space
    batch = encode_policy_batch(space, [obs])
    archive = managym.ObservationBatch.from_bytes(batch.to_bytes())

    # Captures written before clause starts still use the numeric selector.
    frames = json.loads(obs.continuation_json())
    frames[index].pop("program_clause_positions")
    historical = managym.Observation.from_json(
        obs.toJSON(), continuation_json=json.dumps(frames)
    )
    before = model.prepare(encode_policy_batch(space, [historical]))
    after = model.prepare(archive)
    assert before.relation_clause_tokens is not None
    assert not before.relation_clause_tokens.any()
    assert not np.array_equal(before.relation_features, after.relation_features)

    path = tmp_path / "inline-trigger.safetensors"
    save_checkpoint(model, space, path, player_configs=None)
    loaded, _ = load_checkpoint(str(path))
    with torch.no_grad():
        prepared = device_input(loaded, archive)
        assert prepared.facts.programs is not None
        joins = prepared.facts.programs.joins
        assert joins is not None
        assert (joins.frames == index).sum() == (
            len(trigger.program) + len(trigger.effect_execution)
        )
        assert prepared.relation_clause_tokens is not None
        assert prepared.relation_slices is not None
        relation = (prepared.frame_indexes == index).nonzero()[0].item()
        assert prepared.relation_clause_tokens.flatten()[relation] > 0
        assert not prepared.relation_slices.flatten(0, 1)[relation].any()
        context = loaded._gather_object_embeddings(prepared).frame_context
        assert context[0, index].count_nonzero() > 0
        for saved, live in zip(
            loaded(prepared), model(device_input(model, batch)), strict=True
        ):
            torch.testing.assert_close(saved, live)


def _stacked_earth_rumble() -> managym.Observation:
    actions = managym.ActionEnum
    env = priority_root(
        ("Earth Rumble",), ("Forest",) * 4 + ("Craw Wurm",), opponent=("Gray Ogre",)
    )
    obs = env.scenario_refresh()
    for action in (
        actions.PRIORITY_CAST_SPELL,
        actions.CHOOSE_TARGET,
        actions.PRIORITY_PASS_PRIORITY,
        actions.PRIORITY_PASS_PRIORITY,
        actions.CHOOSE_TARGET,
        actions.CHOOSE_TARGET,
    ):
        obs = _step_offer(env, obs, action)
    return obs


def test_retained_clause_reference_reads_mean_and_ignores_operand_numbers() -> None:
    obs = _stacked_earth_rumble()
    frames = json.loads(obs.continuation_json())
    frame = next(frame for frame in frames if frame["kind"] == 3)
    positions = frame["program_clause_reference_positions"]
    assert [frame["program"][pos][1] for pos in positions] == [0, 1]
    assert len(frame["targets"]) == 2

    model = _model()
    space = model.observation_space

    def prepare() -> Prepared[np.ndarray]:
        source = managym.Observation.from_json(
            obs.toJSON(), continuation_json=json.dumps(frames)
        )
        return model.prepare(encode_policy_batch(space, [source]))

    base = prepare()
    original = base.facts.programs
    assert original is not None and original.joins is not None
    assert original.joins.reference_counts.tolist() == [1, 1]
    assert not original.numbers[original.joins.reference_tokens].any()
    for pos in positions:
        frame["program"][pos][1] = 1 - frame["program"][pos][1]
    for target in frame["targets"]:
        target["clause"] = 1 - target["clause"]
    swapped_batch = prepare()
    swapped = swapped_batch.facts.programs
    assert swapped is not None and swapped.joins is not None
    for key in ("reference_tokens", "reference_objects", "reference_counts"):
        np.testing.assert_array_equal(
            getattr(swapped.joins, key), getattr(original.joins, key)
        )
    np.testing.assert_array_equal(swapped.numbers, original.numbers)

    frame["targets"][1]["clause"] = frame["targets"][0]["clause"]
    several_batch = prepare()
    several = several_batch.facts.programs
    assert several is not None and several.joins is not None
    assert several.joins.reference_counts.tolist() == [2, 2]
    assert (
        several.joins.reference_tokens.tolist()
        == [original.joins.reference_tokens[0]] * 2
    )
    np.testing.assert_array_equal(several.numbers, original.numbers)
    assert np.any(original.numbers != 0)

    with torch.no_grad():
        cards = model.semantic_cards
        assert cards is not None
        inputs = device_input(model, base)
        assert inputs.programs is not None
        definitions = cards.definitions(inputs.programs)
        objects = (
            torch.arange(inputs.validity.size(1) * 8, dtype=torch.float32).reshape(
                1, -1, 8
            )
            / 100
        )

        def encode(batch: Prepared[np.ndarray]) -> torch.Tensor:
            _, programs = model.facts(
                device_input(model, batch).facts,
                objects,
                cards.token_embedding,
                definitions,
            )
            assert programs is not None
            return programs

        torch.testing.assert_close(encode(swapped_batch), encode(base))
        assert not torch.allclose(encode(several_batch), encode(base))


def test_retained_player_selector_reads_first_eligible_player_in_its_clause() -> None:
    obs = _stacked_earth_rumble()
    frames = json.loads(obs.continuation_json())
    frame = next(frame for frame in frames if frame["kind"] == 3)
    first, _ = frame["program_clause_reference_positions"]
    assert frame["program"][first - 1] == [
        TOKEN_KINDS["variant"],
        managym.catalog_token_value("ObjectSelector::ClauseTarget"),
    ]
    frame["program"][first - 1][1] = managym.catalog_token_value(
        "PlayerSelector::TargetClause"
    )
    creature = frame["targets"][0]
    # Only a resolution frame can report resolution-time eligibility.
    resolution = dict(frame, kind=5, targets=list(frame["targets"]))
    resolution.pop("stack_object_id")
    for player, eligible in (
        (obs.agent.player_index, False),
        (obs.opponent.player_index, True),
        (obs.agent.player_index, True),
    ):
        resolution["targets"].append(
            {
                "reference": {"object": None, "definition": None, "player": player},
                "clause": creature["clause"],
                "legal_at_resolution_start": eligible,
            }
        )
    for key in (
        "program",
        "program_description",
        "program_clause_positions",
        "program_clause_reference_positions",
        "program_requires_joins",
        "reads_own_program",
    ):
        frame.pop(key, None)
    frames.append(resolution)
    source = managym.Observation.from_json(
        obs.toJSON(), continuation_json=json.dumps(frames)
    )
    model = _model()
    batch = encode_policy_batch(model.observation_space, [source])
    archived = managym.ObservationBatch.from_bytes(batch.to_bytes())
    programs = model.prepare(archived).facts.programs
    assert programs is not None and programs.joins is not None
    joins = programs.joins
    assert joins.reference_counts.tolist() == [1, 1]
    assert joins.reference_objects[0] == 1
    assert programs.numbers[joins.reference_tokens[0]] == 0


def test_printed_spell_joins_offers_stack_and_target_clause(tmp_path: Path) -> None:
    env = priority_root(
        ("Abrade",),
        ("Mountain", "Mountain", "Fabled Passage"),
        opponent=("Gray Ogre", "Codie, Ravenous Codex"),
    )
    model = _model()
    space = model.observation_space
    obs = env.scenario_refresh()
    cast = next(
        index
        for index, action in enumerate(obs.action_space.actions)
        if action.action_type == managym.ActionEnum.PRIORITY_CAST_SPELL
    )
    batch = model.prepare(encode_policy_batch(space, [obs]))
    assert batch.action_slices is not None
    whole = batch.action_slices[cast]
    assert whole > 0
    assert len(set(batch.action_slices[batch.action_slices > 0])) > 1
    restored = managym.Observation.from_json(obs.toJSON())
    loose = model.prepare(encode_policy_batch(space, [restored]))
    assert loose.action_slices is not None and not loose.action_slices.any()

    obs = env.step(cast)[0]
    choices = encode_policy_batch(space, [obs])
    prepared = model.prepare(choices)
    assert prepared.action_slices is not None and prepared.slice_programs is not None
    assert len(prepared.action_slices) == 2
    first, second = prepared.action_slices
    assert 0 < first != second > 0
    assert whole not in (first, second)
    assert set(prepared.slice_programs.rows) == {whole, first, second}

    with torch.no_grad():
        uncached = model(device_input(model, choices))
        with PolicyInference(model) as scope:
            cached = model(scope.prepare(choices))
        for expected, actual in zip(uncached, cached, strict=True):
            torch.testing.assert_close(actual, expected)

    path = tmp_path / "printed-modes.safetensors"
    save_checkpoint(model, space, path, player_configs=None)
    loaded, _ = load_checkpoint(str(path))
    rebound = loaded.prepare(choices)
    np.testing.assert_array_equal(rebound.action_slices, prepared.action_slices)
    assert rebound.slice_programs is not None
    np.testing.assert_array_equal(
        rebound.slice_programs.tokens, prepared.slice_programs.tokens
    )

    # Simulate a writer before Abrade was registered. Its learned rows and
    # original card programs still load beside slices from the running catalog.
    weights = read_policy(str(path))
    current = writer_catalog()
    previous = writer_catalog()
    definition = previous["definition_keys"].index("hou.abrade")
    previous["definition_keys"].pop(definition)
    for entry in previous["naming_catalog"]:
        old = entry["definition"]
        if old == definition:
            entry["definition"] = None
        elif old is not None and old > definition:
            entry["definition"] = old - 1
    buffers = {
        name: value
        for name, value in weights.buffers.items()
        if not name.startswith("semantic_cards.slice_")
    }
    for name in ("semantic_cards.tokens", "semantic_cards.lengths"):
        buffers[name] = np.delete(buffers[name], definition, axis=0)
    key_field = "semantic_cards.record_token_keys"
    kind = TOKEN_KINDS["definition_ref"]
    keys = buffers[key_field]
    missing = packed(kind, definition)
    present = keys != missing
    later = (keys[present] >> 32 == kind) & (keys[present] > missing)
    buffers[key_field] = keys[present] - later
    row_field = "semantic_cards.record_token_rows"
    buffers[row_field] = buffers[row_field][present]
    rebound_weights, report = bind_catalog(
        replace(weights, buffers=buffers), previous, current
    )
    assert report.stored_programs == len(previous["definition_keys"])
    unseen = restore_policy(replace(rebound_weights, report=report)).prepare(choices)
    np.testing.assert_array_equal(unseen.action_slices, prepared.action_slices)
    assert unseen.slice_programs is not None
    np.testing.assert_array_equal(
        unseen.slice_programs.tokens, prepared.slice_programs.tokens
    )

    obs = env.step(0)[0]
    targets = model.prepare(encode_policy_batch(space, [obs]))
    assert targets.relation_slices is not None and targets.action_slices is not None
    selected, clause = targets.relation_slices[0, 0]
    assert selected == first and clause > 0
    assert all(targets.action_slices == clause)
    joined = concatenate([prepared, targets])
    assert joined.slice_programs is not None
    assert set(joined.slice_programs.rows) == {whole, first, second, clause}
    with torch.no_grad():
        logits, _ = model(device_input(model, joined))
        target_logits, _ = model(device_input(model, targets))
        torch.testing.assert_close(logits[1:], target_logits)

    obs = env.step(0)[0]
    stack = model.prepare(encode_policy_batch(space, [obs]))
    assert stack.stack_slices is not None and stack.relation_slices is not None
    assert stack.stack_slices[0, 0] == first
    assert stack.relation_slices[0, 1, 1] == clause

    # A restored capture can report a miss for that same stack selector.
    frames = json.loads(obs.continuation_json())
    frames[0]["reads_own_program"] = True
    retained = managym.Observation.from_json(
        obs.toJSON(), continuation_json=json.dumps(frames)
    )
    missed = model.prepare(encode_policy_batch(space, [retained]))
    assert missed.stack_slices is not None and missed.stack_slices[0, 0] == 0
    assert np.count_nonzero(missed.stack[0, 0] != stack.stack[0, 0]) == 1


@pytest.mark.parametrize("mode_index", (1, 2))
def test_printed_trigger_mode_joins_after_source_departs(mode_index: int) -> None:
    name = "Momo, Playful Pet"
    env = priority_root(("Lightning Bolt",), ("Mountain", name, "Gray Ogre"))
    obs = env.scenario_refresh()
    definition = list(managym.catalog_tokens()["registry_names"]).index(name)
    source = next(p.id for p in obs.agent_permanents if p.registry_key == definition)
    actions = managym.ActionEnum
    for kind in (
        actions.PRIORITY_CAST_SPELL,
        actions.CHOOSE_TARGET,
        actions.PRIORITY_PASS_PRIORITY,
        actions.PRIORITY_PASS_PRIORITY,
    ):
        index = next(
            i
            for i, offer in enumerate(obs.action_space.actions)
            if offer.action_type == kind
            and (kind != actions.CHOOSE_TARGET or offer.focus == [source])
        )
        obs = env.step(index)[0]
    assert all(p.id != source for p in obs.agent_permanents)
    [asking] = [frame for frame in obs.continuation if frame.asks == 2]
    assert asking.source.definition == definition
    model = _model()
    space = model.observation_space
    batch = model.prepare(encode_policy_batch(space, [obs]))
    assert batch.action_slices is not None
    assert batch.action_slices.min() > 0 and len(set(batch.action_slices)) == 3
    target_mode = next(
        i
        for i, offer in enumerate(obs.action_space.actions)
        if offer.mode_index == mode_index
    )
    selected = batch.action_slices[target_mode]

    obs = env.step(target_mode)[0]
    if mode_index == 2:  # Scry suspends after the modal trigger leaves the stack.
        stacked = model.prepare(encode_policy_batch(space, [obs]))
        assert (
            stacked.stack_slices is not None and stacked.stack_slices[0, 0] == selected
        )
        while obs.stack_objects:
            obs = _step_offer(env, obs, actions.PRIORITY_PASS_PRIORITY)
        [owner] = [
            frame.resolution_ability
            for frame in obs.continuation
            if frame.resolution_ability
        ]
        assert (
            owner.triggered
            and owner.mode == mode_index
            and owner.definition == definition
        )
        resolved = model.prepare(encode_policy_batch(space, [obs]))
        assert resolved.relation_slices is not None
        assert np.count_nonzero(resolved.relation_slices[0, :, 0] == selected) == 1
        return

    batch = model.prepare(encode_policy_batch(space, [obs]))
    assert batch.action_slices is not None and batch.relation_slices is not None
    [clause] = batch.relation_slices[0, batch.relation_slices[0, :, 0] == selected, 1]
    assert clause > 0
    assert all(batch.action_slices == clause)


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


def test_continuation_occurrences_follow_program_roles(
    fetch_choice: managym.Observation,
) -> None:
    model = _model()
    obs = _program_choice(fetch_choice)
    frames = json.loads(obs.continuation_json())
    frames[0]["program"].append([INTEGER, 11])
    frames[0]["program_clause_positions"] = [1]
    obs = managym.Observation.from_json(
        obs.toJSON(), continuation_json=json.dumps(frames)
    )
    space = model.observation_space
    facts = observation_arrays(space, obs)["facts"][None]
    columns = managym.observation_layout()["facts"]["columns"]
    role, ordinal, valid = (
        columns[key]["index"] for key in ("program_role", "value_2", "valid")
    )
    live_program = facts[0, :, role] != 0
    assert facts[0, live_program, role].tolist() == [1, 2, 3, 4, 4, 1]
    packed = encode_policy_batch(space, [obs])
    programs = model.prepare(packed).facts.programs
    assert programs is not None
    assert programs.schedule.lengths == (2, 3, 1)
    # The host groups by frame and occurrence role even if a packed producer
    # does not reset ordinal at the two occurrence boundaries.
    facts[0, live_program, ordinal] = np.arange(6)
    altered = packed_batch(
        packed, {"facts": pack_rows(space, "facts", facts, facts[..., valid] == 1)}
    )
    prepared = model.prepare(altered).facts.programs
    assert prepared is not None
    assert prepared.schedule.lengths == programs.schedule.lengths
    np.testing.assert_array_equal(prepared.schedule.gather, programs.schedule.gather)
    frames[0]["program_clause_positions"] = [2]
    with pytest.raises(ValueError, match="invalid continuation frame relationship"):
        managym.Observation.from_json(
            obs.toJSON(), continuation_json=json.dumps(frames)
        )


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


def test_asking_frame_reads_its_parent_chain(fetch_choice: managym.Observation) -> None:
    model = _model()
    obs = _program_choice(fetch_choice, nested=True)
    packed = encode_policy_batch(model.observation_space, [obs])
    batch = device_input(model, managym.ObservationBatch.from_bytes(packed.to_bytes()))
    assert batch.decision_frames is not None
    assert batch.decision_frames.tolist() == [2]
    assert [
        (level.parents.tolist(), level.children.tolist())
        for level in batch.frame_parents
    ] == [
        ([0], [1]),
        ([1], [2]),
    ]
    state = model._gather_object_embeddings(batch)
    frames = json.loads(obs.continuation_json())
    frames[2].pop("asks")
    historical = managym.Observation.from_json(
        obs.toJSON(), continuation_json=json.dumps(frames)
    )
    with torch.no_grad():
        mean = model._gather_object_embeddings(
            device_input(model, historical)
        ).shared_context
    torch.testing.assert_close(state.shared_context, mean + state.frame_context[:, 2])
    projection = model.continuation.parent_projection
    assert projection is not None
    (gradient,) = torch.autograd.grad(
        state.shared_context.square().sum(), projection[0].weight
    )
    assert gradient.count_nonzero() > 0

    changed = _program_choice(fetch_choice, nested=True, amount=5)
    with torch.no_grad():
        changed_state = model._gather_object_embeddings(device_input(model, changed))
    assert not torch.allclose(state.shared_context, changed_state.shared_context)

    frames = json.loads(obs.continuation_json())
    frames[2]["parent"] = 0
    reparented = managym.Observation.from_json(
        obs.toJSON(), continuation_json=json.dumps(frames)
    )
    with torch.no_grad():
        reparented_state = model._gather_object_embeddings(
            device_input(model, reparented)
        )
    torch.testing.assert_close(
        state.frame_context[:, :2], reparented_state.frame_context[:, :2]
    )
    assert not torch.allclose(state.shared_context, reparented_state.shared_context)


def test_asking_decision_reads_non_ancestor_stack_target(
    fetch_choice: managym.Observation,
) -> None:
    model = _model()
    obs = _program_choice(fetch_choice, nested=True)
    frames = json.loads(obs.continuation_json())
    spell = dict(frames[0], kind=1, parent=None)
    for field in (
        "program",
        "program_clause_positions",
        "effect_execution",
        "effect_execution_references",
        "effect_execution_reference_positions",
    ):
        spell.pop(field, None)
    frames.append(spell)
    states = []
    for player in (0, 1):
        spell["targets"] = [
            {
                "clause": 0,
                "reference": {"object": None, "definition": None, "player": player},
            }
        ]
        targeting = managym.Observation.from_json(
            obs.toJSON(), continuation_json=json.dumps(frames)
        )
        with torch.no_grad():
            states.append(
                model._gather_object_embeddings(device_input(model, targeting))
            )
    first, second = states
    torch.testing.assert_close(first.frame_context[:, 2], second.frame_context[:, 2])
    assert not torch.allclose(first.shared_context, second.shared_context)


def test_asking_frame_fallback_and_prepared_batching(
    fetch_choice: managym.Observation,
) -> None:
    model = _model()
    nested = _program_choice(fetch_choice, nested=True)
    frames = json.loads(nested.continuation_json())
    frames[-1].pop("asks")
    historical = managym.Observation.from_json(
        nested.toJSON(), continuation_json=json.dumps(frames)
    )
    flat = _program_choice(fetch_choice)
    space = model.observation_space
    rows = [
        model.prepare(encode_policy_batch(space, [obs]))
        for obs in (flat, nested, historical)
    ]
    joined = concatenate(rows)
    cap = joined.relation_features.shape[1]
    np.testing.assert_array_equal(joined.decision_frames, [-1, cap + 2, -1])
    np.testing.assert_array_equal(
        joined.frame_parents[1].parents, [cap + 1, 2 * cap + 1]
    )
    assert rows[0].decision_frames is None and rows[2].decision_frames is None
    with torch.no_grad():
        states = [
            model._gather_object_embeddings(device_input(model, row)) for row in rows
        ]
        actual = model._gather_object_embeddings(device_input(model, joined))
    # A historical capture still pools relation rows even when parents exist.
    torch.testing.assert_close(states[0].shared_context, states[2].shared_context)
    assert not torch.allclose(states[1].shared_context, states[2].shared_context)
    torch.testing.assert_close(
        actual.shared_context, torch.cat([state.shared_context for state in states])
    )
    torch.testing.assert_close(
        actual.frame_context, torch.cat([state.frame_context for state in states])
    )


@pytest.mark.parametrize(
    ("relation_kind", "parent", "message"),
    [
        (1, 2, "cyclic"),
        (1, 1, "parent itself"),
        (1, 4, "out of range"),
        (10, 2, "conflicting continuation frame parents"),
    ],
)
def test_invalid_frame_parent_fails_preparation(
    fetch_choice: managym.Observation, relation_kind: int, parent: int, message: str
) -> None:
    model = _model()
    space = model.observation_space
    obs = _program_choice(fetch_choice, nested=True)
    columns = managym.observation_layout()["relations"]["columns"]
    frame, kind, parent_column, valid = (
        columns[key]["index"] for key in ("frame", "kind", "parent", "valid")
    )
    relations = observation_arrays(space, obs)["relations"][None]
    relation = np.flatnonzero(
        (relations[0, :, frame] == 1) & (relations[0, :, kind] == relation_kind)
    )[0]
    # Every row of a frame repeats its parent except in the conflict case.
    if relation_kind == 1:
        relations[0, relations[0, :, frame] == 1, parent_column] = parent
    else:
        relations[0, relation, parent_column] = parent
    malformed = packed_batch(
        encode_policy_batch(space, [obs]),
        {
            "relations": pack_rows(
                space, "relations", relations, relations[..., valid] == 1
            )
        },
    )
    with pytest.raises(ValueError, match=message):
        device_input(model, malformed)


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
        model.observation_space, [_program_choice(fetch_choice, nested=True)]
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
    with torch.no_grad():
        torch_state = model._gather_object_embeddings(torch_batch, torch_definitions)
        torch_logits, torch_values = model(torch_batch)
    mlx_state = mlx._encode_objects(mlx_batch)
    mlx_logits, mlx_values = mlx(mlx_batch)
    tol = TOLERANCES["float32"]
    np.testing.assert_allclose(
        np.array(mlx_state.shared),
        torch_state.shared_context.numpy(),
        rtol=1e-5,
        atol=1e-6,
    )
    np.testing.assert_allclose(
        np.array(mlx_logits)[mlx_batch.legal],
        torch_logits[torch_batch.legal].numpy(),
        atol=tol.logits,
    )
    np.testing.assert_allclose(
        np.array(mlx_values), torch_values.numpy(), atol=tol.values
    )


@pytest.fixture(scope="module")
def joined_policy_positions(
    fetch_choice: managym.Observation,
) -> list[managym.Observation]:
    actions = managym.ActionEnum
    abrade = priority_root(
        ("Abrade",),
        ("Mountain", "Mountain", "Fabled Passage"),
        opponent=("Gray Ogre", "Codie, Ravenous Codex"),
    )
    modes = _step_offer(abrade, abrade.scenario_refresh(), actions.PRIORITY_CAST_SPELL)
    targets = _step_offer(abrade, modes, actions.CHOOSE_MODE)
    return [
        modes,
        targets,
        _program_choice(fetch_choice, nested=True),
        _stacked_earth_rumble(),
        *stacked_spell_positions().values(),
    ]


@pytest.mark.parametrize(
    ("bucketed", "live_tokens"),
    [(False, False), (True, False), (True, True)],
    ids=["plain", "bucketed", "live_tokens"],
)
@pytest.mark.parametrize("precision", ["float32", "bfloat16"])
def test_joined_policy_matches_mlx_forward_and_gradients(
    joined_policy_positions: list[managym.Observation],
    tmp_path: Path,
    precision: Precision,
    bucketed: bool,
    live_tokens: bool,
) -> None:
    pytest.importorskip("mlx.core")
    from manabot.backends import mlx as mlx_backend
    from manabot.backends.mlx.checkpoint import assemble, save_checkpoint as save_mlx
    from manabot.backends.mlx.learner import Learner as MLXLearner

    agent = _model()
    agent.eval()
    space = agent.observation_space
    observations = encode_policy_batch(space, joined_policy_positions)
    path = tmp_path / "torch.safetensors"
    save_checkpoint(agent, space, path, player_configs=None)
    weights = read_policy(str(path))
    reference = restore_policy(weights)
    policy = assemble(
        weights, precision=precision, bucketed_shapes=bucketed, live_tokens=live_tokens
    ).eval()
    torch_batch = reference.prepare(observations)
    mlx_batch = policy.prepare(observations)
    tol = TOLERANCES[precision]
    expected_logits, expected_values = reference.evaluate(torch_batch)
    actual_logits, actual_values = policy.evaluate(mlx_batch)
    np.testing.assert_allclose(
        actual_logits[mlx_batch.legal],
        expected_logits[torch_batch.legal],
        atol=tol.logits,
        rtol=0,
    )
    np.testing.assert_allclose(actual_values, expected_values, atol=tol.values, rtol=0)

    if live_tokens:
        # Cached collection uses full catalog tables. Learning must still
        # differentiate the selected slice programs after leaving the cache.
        with policy.forward_precision():
            policy.cache_programs()
            cached = policy.prepare(observations, inference=True)
            cached_logits, cached_values = policy.evaluate(cached)
        np.testing.assert_allclose(
            cached_logits[cached.legal],
            expected_logits[torch_batch.legal],
            atol=tol.logits,
            rtol=0,
        )
        np.testing.assert_allclose(
            cached_values, expected_values, atol=tol.values, rtol=0
        )

        round_trip = tmp_path / "mlx.safetensors"
        save_mlx(policy, space, round_trip, player_configs=None)
        restored = read_policy(str(round_trip))
        assert restored.model.explicit_joins
        assert restored.parameters.keys() == weights.parameters.keys()
        for name, expected in weights.parameters.items():
            np.testing.assert_array_equal(
                restored.parameters[name], expected, err_msg=name
            )

    count = observations.batch_size
    distribution = reference_distribution(observations, "uniform")
    logs = np.full_like(distribution, -np.inf)
    np.log(distribution, out=logs, where=distribution > 0)
    targets = Targets(
        actions=np.zeros(count, dtype=np.int64),
        advantages=np.linspace(-0.2, 0.4, count, dtype=np.float32),
        value_targets=np.linspace(-0.3, 0.7, count, dtype=np.float32),
        actor_mask=np.ones(count, dtype=bool),
        behavior_logs=logs,
        reference=distribution,
    )
    settings = Settings(
        learning_rate=2.5e-4,
        clip=0.2,
        collection_kl=0.1,
        tau=0.1,
        max_grad_norm=0.05,
    )
    torch_learner = TorchLearner(reference, "cpu", minibatch_rows=count)
    mlx_learner = MLXLearner(policy, minibatch_rows=count)
    torch_loss = minibatch_loss(
        torch_backend, reference, torch_learner, torch_batch, targets, settings
    )
    mlx_loss = minibatch_loss(
        mlx_backend, policy, mlx_learner, mlx_batch, targets, settings
    )
    assert mlx_loss.item() == pytest.approx(torch_loss.item(), rel=tol.loss)
    expected_grads = resolve("mlx").gradient_layout(
        canonical_parameters(torch_learner.gradients(torch_loss))
    )
    actual_grads = mlx_learner.gradients(mlx_loss)
    for name in (
        "continuation.parent_projection.layers.0.weight",
        "facts.output.weight",
        "slice_projections.actions.weight",
    ):
        assert np.any(expected_grads[name]), name
        assert np.any(actual_grads[name]), name
    agreement = gradient_agreement(actual_grads, expected_grads)
    cosine = (
        agreement.min_cosine if tol.cosine_scope == "per_tensor" else agreement.cosine
    )
    assert cosine >= tol.cosine, (agreement.worst, agreement.min_cosine)


@pytest.mark.parametrize("precision", ["float32", "bfloat16"])
def test_joined_object_encoder_matches_mlx(
    joined_policy_positions: list[managym.Observation],
    tmp_path: Path,
    precision: Precision,
) -> None:
    mx = pytest.importorskip("mlx.core")
    from mlx import nn

    from manabot.backends.mlx.arrays import flat_numpy, to_numpy
    from manabot.backends.mlx.checkpoint import assemble
    from manabot.backends.mlx.policy import ObjectEncoder as MLXObjectEncoder

    torch.manual_seed(609)
    space = ObservationSpace()
    config = ModelConfig(hidden_dim=8, num_attention_heads=2)
    encoder = ObjectEncoder(space, config, bucketed_shapes=True, live_tokens=True)
    with torch.no_grad():
        encoder.facts.output.weight.copy_(torch.eye(config.hidden_dim))
    path = tmp_path / "objects.safetensors"
    save_checkpoint(encoder, space, path, player_configs=None)
    port = assemble(
        read_policy(str(path)),
        precision=precision,
        bucketed_shapes=True,
        live_tokens=True,
        object_encoder=True,
    )
    assert isinstance(port, MLXObjectEncoder)
    observations = encode_policy_batch(space, joined_policy_positions)
    torch_batch = device_input(encoder, observations)
    mlx_batch = port.prepare(observations)
    expected, valid, _ = encoder.encode_objects(torch_batch)
    actual, mlx_valid, _ = port.encode_objects(mlx_batch)
    np.testing.assert_array_equal(to_numpy(mlx_valid), valid.numpy())
    live = valid.bool()
    tol = TOLERANCES[precision]
    if precision == "float32":
        np.testing.assert_allclose(
            to_numpy(actual)[live.numpy()],
            expected.detach().numpy()[live.numpy()],
            atol=tol.values,
            rtol=0,
        )
    # A prediction head reads the masked mean of the encoded objects.
    head = np.linspace(-1, 1, config.hidden_dim, dtype=np.float32)
    head /= np.linalg.norm(head)
    expected_scores = ((expected @ torch.from_numpy(head)) * valid).sum(1) / valid.sum(
        1
    )

    def readout(rows: mx.array, validity: mx.array) -> mx.array:
        scores = rows.astype(mx.float32) @ mx.array(head)
        validity = validity.astype(mx.float32)
        return (scores * validity).sum(1) / validity.sum(1)

    np.testing.assert_allclose(
        to_numpy(readout(actual, mlx_valid)),
        expected_scores.detach().numpy(),
        atol=tol.values,
        rtol=0,
    )

    def object_loss() -> mx.array:
        rows, validity, _ = port.encode_objects(mlx_batch)
        return (readout(rows, validity) - 0.25).square().mean()

    expected_loss = (expected_scores - 0.25).square().mean()
    actual_loss, gradients = nn.value_and_grad(port, object_loss)()
    assert actual_loss.item() == pytest.approx(expected_loss.item(), rel=tol.loss)
    learner = TorchLearner(encoder, "cpu", minibatch_rows=len(joined_policy_positions))
    expected_grads = resolve("mlx").gradient_layout(
        canonical_parameters(learner.gradients(expected_loss))
    )
    agreement = gradient_agreement(flat_numpy(gradients), expected_grads)
    cosine = (
        agreement.min_cosine if tol.cosine_scope == "per_tensor" else agreement.cosine
    )
    assert cosine >= tol.cosine, (agreement.worst, agreement.min_cosine)
