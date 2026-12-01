"""Native retained-state pairs reach the policy input, text and real model.

The fixture is produced by effect_execution_inputs_separate_results_iteration_and_completion
with EFFECT_EXECUTION_EVIDENCE set. It records constructed positions, not a
training receipt or an admitted replay world.
"""

import json
from pathlib import Path
import pickle
import sys

import numpy as np
from pydantic import BaseModel, JsonValue, TypeAdapter
import pytest
import torch

from manabot.backends.torch.policy import ActorCritic
from manabot.env.observation import ObservationSpace, encode_policy_batch
from manabot.infra.config import ModelConfig, ObservationConfig
from manabot.managym.decision_capture import DecisionInput
from manabot.semantic.text_observation import render_decision
from manabot.verify.text_observation import priority_root
import managym
from tests.fixtures.observation_rows import observation_arrays
from tests.model.prepared_routes import device_input

# Relation decision code of a pending native `Decision::SelectCards`.
SELECTION_OBLIGATION = 28
RELATIONS = managym.observation_layout()["relations"]["columns"]


def _relation(name: str) -> int:
    return RELATIONS[name]["index"]


class ExecutionEvidence(BaseModel):
    case: str
    choice: int
    capture: dict[str, JsonValue]
    facts: list[float]
    relations: list[float]


def _evidence() -> list[ExecutionEvidence]:
    return TypeAdapter(list[ExecutionEvidence]).validate_json(
        (Path(__file__).parents[1] / "fixtures/effect-execution-v8.json").read_text()
    )


def test_real_fetch_search_encodes_its_pending_selection_frame() -> None:
    env = priority_root((), ("Fabled Passage", "Mountain"))
    observation = env.scenario_refresh()
    activate = next(
        index
        for index, action in enumerate(observation.action_space.actions)
        if action.action_type == managym.ActionEnum.PRIORITY_ACTIVATE_ABILITY
    )
    observation, *_ = env.step(activate)
    for _ in range(8):
        if any(
            frame.decision == SELECTION_OBLIGATION for frame in observation.continuation
        ):
            break
        passing = next(
            index
            for index, action in enumerate(observation.action_space.actions)
            if action.action_type == managym.ActionEnum.PRIORITY_PASS_PRIORITY
        )
        observation, *_ = env.step(passing)
    else:
        raise AssertionError("fetch search not reached")
    encoded = observation_arrays(ObservationSpace(), observation)
    rows = encoded["relations"][encoded["relations"][:, _relation("valid")] == 1]
    # Frame header rows (kind 1), one per continuation frame, each under its parent.
    headers = rows[rows[:, _relation("kind")] == 1]
    frames = observation.continuation
    np.testing.assert_array_equal(
        headers[:, _relation("frame")], np.arange(1, len(frames) + 1)
    )
    np.testing.assert_array_equal(
        headers[:, _relation("parent")], np.arange(len(frames))
    )
    np.testing.assert_array_equal(
        headers[:, _relation("frame_kind")], [frame.kind for frame in frames]
    )
    # The resolving fetch ability names Fabled Passage (definition id + 1).
    passage = list(managym.catalog_tokens()["keys"]).index("eld.fabled_passage") + 1
    np.testing.assert_array_equal(headers[:-1, _relation("source_definition")], passage)
    # The innermost frame is the pending, declinable library selection.
    selection = headers[-1]
    assert [frame.asks for frame in frames] == [0] * (len(frames) - 1) + [1]
    assert selection[_relation("asks")] == 1
    assert not headers[:-1, _relation("asks")].any()
    assert not any(
        frame.asks
        for frame in env.observation_for_player(
            1 - env.current_agent_index()
        ).continuation
    )
    assert selection[_relation("decision")] == SELECTION_OBLIGATION
    assert selection[_relation("can_decline")] == 1
    assert (rows[:, _relation("decision")] == SELECTION_OBLIGATION).sum() == 2
    assert encoded["actions_valid"].sum() == len(observation.action_space.actions)
    role = managym.observation_layout()["facts"]["columns"]["program_role"]["index"]
    assert (
        (encoded["facts"][:, role] == 4).sum()
        == sum(len(frame.effect_execution_reference_positions) for frame in frames)
        > 0
    )


def test_spell_announcement_asks_for_printed_mode() -> None:
    env = priority_root(("Goblin Surprise",), ("Mountain",) * 3)
    observation = env.scenario_refresh()
    assert not any(frame.asks for frame in observation.continuation)
    cast = next(
        i
        for i, action in enumerate(observation.action_space.actions)
        if action.action_type == managym.ActionEnum.PRIORITY_CAST_SPELL
    )
    observation, *_ = env.step(cast)
    assert [action.mode_index for action in observation.action_space.actions] == [0, 1]
    [asking] = [frame for frame in observation.continuation if frame.asks]
    assert asking.asks == 2
    space = ObservationSpace()
    batch = encode_policy_batch(space, [observation])
    restored = managym.ObservationBatch.from_bytes(batch.to_bytes())
    assert restored.layout.supplies_column("relations", "asks")
    assert restored.tables() == batch.tables()


@pytest.mark.skipif(
    sys.byteorder != "little", reason="fixture uses native little endian"
)
def test_format_one_archive_retains_saved_columns() -> None:
    # The pre-join writer packed the first two v8 evidence positions below.
    data = (
        Path(__file__).parents[1] / "fixtures/observation-batch-v11-before-joins.bin"
    ).read_bytes()
    old = managym.ObservationBatch.from_bytes(data)
    space = ObservationSpace(ObservationConfig(policy_history_version=0))
    observations = [_evidence_observation(record) for record in _evidence()[:2]]
    fresh = encode_policy_batch(space, observations)
    assert old.batch_size == 2
    assert old.action_counts == fresh.action_counts
    assert (
        managym.ObservationBatch.from_bytes(fresh.to_bytes()).tables() == fresh.tables()
    )
    assert space.layout.accepts_layout(old.layout)
    assert old.layout != space.layout
    for table, column, width in (
        ("facts", "program_role", 12),
        ("relations", "asks", 52),
        ("relations", "reads_own_program", 52),
    ):
        assert old.layout.shapes[table][-1] == width
        assert not old.layout.supplies_column(table, column)
        assert space.layout.supplies_column(table, column)
    for restored in (
        managym.ObservationBatch.from_bytes(old.to_bytes()),
        pickle.loads(pickle.dumps(old)),
    ):
        assert restored.layout == old.layout
        assert restored.tables() == old.tables()
    assert old.gather([(old, 1), (old, 0)]).layout == old.layout
    with pytest.raises(ValueError, match="coordinate or layout"):
        fresh.gather([(old, 0)])
    joined = ActorCritic(space, ModelConfig(hidden_dim=16))
    with pytest.raises(ValueError, match=r"packed column facts\.program_role"):
        joined.prepare(old)
    with torch.no_grad():
        model = ActorCritic(space, ModelConfig(hidden_dim=16, world=None))
        for saved, current in zip(
            model(device_input(model, old)),
            model(device_input(model, fresh)),
            strict=True,
        ):
            torch.testing.assert_close(saved, current, rtol=0, atol=0)


def _evidence_observation(record: ExecutionEvidence) -> managym.Observation:
    capture = DecisionInput.model_validate(record.capture)
    # The capture stores frames apart from the viewer JSON.
    return managym.Observation.from_json(
        json.dumps(capture.observation.viewer_state),
        continuation_json=json.dumps(record.capture["frames"]),
    )


def test_effect_execution_pairs_reach_actual_model_and_text(
    request: pytest.FixtureRequest,
) -> None:
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    request.addfinalizer(lambda: torch.set_num_threads(threads))
    torch.manual_seed(241)
    space = ObservationSpace(
        ObservationConfig(max_permanents_per_player=40, max_relations=64)
    )
    model = ActorCritic(space, ModelConfig(hidden_dim=16, world=None))
    # Facts deliberately start with zero output weights. A fixed nonzero
    # readout tests representability without fitting weights or running training.
    with torch.no_grad():
        model.facts.output.weight.copy_(
            torch.eye(model.facts.output.weight.shape[0]) * 0.01
        )
    records = _evidence()
    for start in range(0, len(records), 2):
        observations = []
        texts: list[str] = []
        for record in records[start : start + 2]:
            capture_json = json.dumps(record.capture)
            obs = _evidence_observation(record)
            tensors = observation_arrays(space, obs)
            for name, width, expected in (
                ("facts", 12, record.facts),
                ("relations", 49, record.relations),
            ):
                # Compare the recorded columns and validate appended metadata separately.
                native = np.zeros_like(tensors[name][:, :width])
                native[: len(expected) // width] = np.asarray(expected).reshape(
                    -1, width
                )
                np.testing.assert_array_equal(
                    tensors[name][:, :width], native, err_msg=f"{record.case}: {name}"
                )
            fact_columns = managym.observation_layout()["facts"]["columns"]
            roles = tensors["facts"][:, fact_columns["program_role"]["index"]]
            assert set(roles) <= {0, 1, 3}
            assert not tensors["relations"][:, 49:].any()
            observations.append(obs)
            text = render_decision(capture_json).text
            assert "effect execution:" in text
            texts.append(text)
        assert texts[0] != texts[1]
        prepared = device_input(model, encode_policy_batch(space, observations))
        logits, values = model(prepared)
        assert torch.isfinite(values).all()
        assert not torch.equal(values[0], values[1]), records[start].case
        assert not torch.equal(logits[0], logits[1]), records[start].case
        model.zero_grad()
        (values.sum() + logits[prepared.legal].sum()).backward()
        assert any(
            p.grad is not None and p.grad.abs().sum() > 0
            for p in model.facts.parameters()
        )
