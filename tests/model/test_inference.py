"""Serving preparation preserves policy meaning across collection and learning."""

from copy import deepcopy
from dataclasses import dataclass, fields
from unittest.mock import patch

import numpy as np
import pytest
import torch

from manabot.backends.torch.collection import (
    CollectionSession as TorchCollectionSession,
)
from manabot.backends.torch.policy import ActorCritic, PolicyInference
from manabot.env.match import Match, Reward
from manabot.env.observation import (
    PERMANENT_DEFINITION_INDEX,
    ObservationBuffers,
    ObservationSpace,
)
from manabot.infra.config import RewardConfig
from manabot.policy.prepare import CatalogPrograms, Prepared
from manabot.training.rollout import collection
from manabot.training.rollout.collection import (
    Collector,
    RolloutBatch,
    collect,
    open_collector,
)
from tests.fixtures.dense_collector import dense_collector
from tests.model.policy_fixture import recipe
from tests.model.prepared_routes import device_input, program_input


def _batch_tensors(batch: RolloutBatch) -> dict[str, torch.Tensor]:
    rows = batch.observations()
    result = {
        "log_probabilities": torch.from_numpy(rows.log_probabilities),
        **{
            f"obs/{key}": torch.from_numpy(value)
            for key, value in rows.observation.items()
        },
    }
    for field in fields(batch):
        if field.name in {"recorded", "action_data"}:
            continue  # Compared above through the complete materialized evidence.
        value = getattr(batch, field.name)
        if isinstance(value, np.ndarray):
            result[field.name] = torch.from_numpy(value)
        elif isinstance(value, dict):
            for key, array in value.items():
                result[f"{field.name}/{key}"] = torch.from_numpy(array)
        elif value is not None:
            raise TypeError(f"unexpected rollout field {field.name}")
    return result


@dataclass
class PolicyFixture:
    agent: ActorCritic
    collector: Collector
    obs: ObservationBuffers


def _policy(
    *,
    semantic: bool = True,
    history: bool = False,
    input_version: int | None = None,
    bucketed_shapes: bool = False,
) -> PolicyFixture:
    torch.set_num_threads(1)
    torch.manual_seed(819)
    config = recipe()
    config.agent.value_aggregation = "masked_mean"
    if input_version is not None:
        config.observation = config.observation.model_copy(
            update={"policy_input_version": input_version}
        )
    if history:
        config.observation.policy_history_version = 1
        config.agent.recent_events = True
    if not semantic:
        config.agent.world = None
    space = ObservationSpace(config.observation)
    agent = ActorCritic(space, config.agent, bucketed_shapes=bucketed_shapes).eval()
    collector = open_collector(
        space,
        Match(config.match),
        Reward(RewardConfig()),
        num_envs=2,
        seed=91,
        opponent_mode="self",
        numerics=TorchCollectionSession(device="cpu", seed=91, precision="float32"),
    )
    dense_collector(collector)
    return PolicyFixture(
        agent, collector, collection._retain_obs_rows(collector, np.arange(2))
    )


def test_half_precision_head_keeps_finite_public_logits() -> None:
    """The output boundary handles half scores without overflowing -1e8."""
    case = _policy()

    def half_scores(
        module: torch.nn.Module, args: tuple[torch.Tensor, ...], output: torch.Tensor
    ) -> torch.Tensor:
        return output.half()

    # Inject the autocast head's output dtype without depending on a GPU or
    # running unrelated encoder operators in CPU half precision.
    handle = case.agent.policy_head.register_forward_hook(half_scores)
    try:
        logits, _ = case.agent(device_input(case.agent, case.obs))
        legal = torch.from_numpy(case.obs["actions_valid"]).bool()
        assert logits.dtype == torch.float32
        assert torch.isfinite(logits).all()
        assert (logits[~legal] == -1e8).all()
        logits[legal].sum().backward()
        parameter = case.agent.policy_head[-1].weight
        assert parameter.grad is not None and torch.isfinite(parameter.grad).all()
    finally:
        handle.remove()


@pytest.mark.parametrize("semantic", [False, True])
def test_preparation_preserves_forward_and_training_gradients(semantic: bool) -> None:
    case = _policy(semantic=semantic)
    reference = deepcopy(case.agent)
    with PolicyInference(case.agent) as scope, torch.no_grad():
        for _ in range(2):
            prepared = scope.prepare(case.obs)
            actual = case.agent.forward_distribution(prepared)
            expected = reference.forward_distribution(device_input(reference, case.obs))
            for a, b in zip(actual, expected, strict=True):
                torch.testing.assert_close(a, b, atol=0, rtol=0)
    # Serving must not detach or reuse a catalog during a subsequent update.
    for agent in (case.agent, reference):
        logits, values = agent.forward_distribution(device_input(agent, case.obs))
        loss = (
            logits[torch.from_numpy(case.obs["actions_valid"]).bool()].square().mean()
            + values.square().mean()
        )
        loss.backward()
    for a, b in zip(case.agent.parameters(), reference.parameters(), strict=True):
        assert (a.grad is None) == (b.grad is None)
        if a.grad is not None:
            torch.testing.assert_close(a.grad, b.grad, atol=0, rtol=0)


@pytest.mark.parametrize("history", [False, True])
def test_training_encodes_only_referenced_definitions_without_changing_learning(
    history: bool,
) -> None:
    case = _policy(history=history)
    if history:
        # Later decisions carry public history.
        batch = collect(case.collector, case.agent, 16)
        case.obs = {
            key: value[-8:, 0].astype(np.float32)
            if key == "action_focus"
            else value[-8:, 0]
            for key, value in batch.observations().observation.items()
        }
    semantic = case.agent.semantic_cards
    assert semantic is not None
    _plant_unseen_definitions(case.obs, semantic.definition_rows, history)
    full = deepcopy(case.agent)
    encode = semantic.definitions
    referenced: list[int] = []

    def poisoned(programs: CatalogPrograms[torch.Tensor]) -> torch.Tensor:
        """Unreferenced rows read NaN, so any missed reference source fails."""
        rows = programs.rows
        referenced.append(int(rows.unique().numel()))
        table = encode(programs)
        unreferenced = torch.ones(len(table), dtype=torch.bool)
        unreferenced[0] = False
        unreferenced[rows] = False
        return table.masked_fill(unreferenced[:, None], float("nan"))

    semantic.definitions = poisoned  # type: ignore[method-assign]
    # The reference encodes the complete catalog.
    assert full.semantic_cards is not None
    full_encode = full.semantic_cards.definitions
    full.semantic_cards.definitions = lambda programs: full_encode(
        program_input(full.semantic_cards)
    )  # type: ignore[method-assign]
    outputs = []
    for agent in (case.agent, full):
        logits, values = agent.forward_distribution(device_input(agent, case.obs))
        outputs.append((logits, values))
        (
            logits[torch.from_numpy(case.obs["actions_valid"]).bool()].square().mean()
            + values.square().mean()
        ).backward()
    assert 0 < referenced[0] < semantic.catalog_shape.definitions
    for a, b in zip(outputs[0], outputs[1], strict=True):
        torch.testing.assert_close(a, b, atol=1e-6, rtol=1e-5)
    for a, b in zip(case.agent.parameters(), full.parameters(), strict=True):
        assert (a.grad is None) == (b.grad is None)
        if a.grad is not None:
            torch.testing.assert_close(a.grad, b.grad, atol=1e-6, rtol=1e-5)


def _plant_unseen_definitions(
    obs: ObservationBuffers, lookup: torch.Tensor, history: bool
) -> None:
    """Give every reference source a definition no other source names, so
    the encoded subset must draw on each source separately."""
    named = set(
        lookup[torch.from_numpy(obs["semantic_cards"]).long()].flatten().tolist()
    )
    unseen = iter(
        transport
        for transport in range(1, len(lookup))
        if int(lookup[transport]) > 0 and int(lookup[transport]) not in named
    )
    obs["agent_permanents"][0, 0, PERMANENT_DEFINITION_INDEX] = next(unseen)
    obs["known_hand"][0, 0, 0, 0] = next(unseen)
    obs["decklists"][0, 0, 0, 0] = next(unseen)
    obs["relations"][0, 0, 5] = next(unseen)
    if history:
        batch, event = np.argwhere(obs["events_valid"])[0].tolist()
        obs["events"][batch, event, 2] = next(unseen)


@pytest.mark.parametrize("bad", [-1.0, 0.5, float("nan"), 1e6])
@pytest.mark.parametrize("semantic", [False, True])
def test_cpu_admission_rejects_invalid_definition(bad: float, semantic: bool) -> None:
    case = _policy(semantic=semantic)
    case.obs["semantic_cards"][0, 0, 0] = bad
    with PolicyInference(case.agent) as scope:
        with pytest.raises(ValueError, match="unadmitted"):
            scope.prepare(case.obs)


def test_preparation_preserves_object_validity_and_mode_checks() -> None:
    case = _policy()
    with PolicyInference(case.agent) as scope:
        case.agent.train()
        with pytest.raises(RuntimeError, match="mode/configuration"):
            scope.prepare(case.obs)
    for key in (
        "agent_player_valid",
        "opponent_player_valid",
        "agent_cards_valid",
        "opponent_cards_valid",
        "agent_permanents_valid",
        "opponent_permanents_valid",
    ):
        case.obs[key].fill(0)
    with PolicyInference(case.agent) as scope:
        with pytest.raises(ValueError, match="valid object"):
            scope.prepare(case.obs)
    with pytest.raises(ValueError, match="valid object"):
        device_input(case.agent, case.obs)


def test_scope_rejects_autograd_closed_and_changed_policy() -> None:
    case = _policy()
    with PolicyInference(case.agent) as scope:
        prepared = scope.prepare(case.obs)
        with pytest.raises(RuntimeError, match="autograd"):
            case.agent(prepared)
        with torch.no_grad():
            case.agent(prepared)
            next(case.agent.parameters()).add_(0.1)
            with pytest.raises(RuntimeError, match="policy changed"):
                case.agent(prepared)
    with torch.no_grad(), pytest.raises(RuntimeError, match="closed"):
        case.agent(prepared)
    with PolicyInference(case.agent) as fresh, torch.no_grad():
        expected = case.agent(device_input(case.agent, case.obs))
        actual = case.agent(fresh.prepare(case.obs))
        for a, b in zip(actual, expected, strict=True):
            torch.testing.assert_close(a, b, atol=0, rtol=0)


def test_scope_rejects_parameter_replacement() -> None:
    case = _policy()
    module = case.agent.player_embedding
    name, parameter = next(iter(module.named_parameters()))
    parent, _, field = name.rpartition(".")
    owner = module.get_submodule(parent)
    with PolicyInference(case.agent) as scope, torch.no_grad():
        prepared = scope.prepare(case.obs)
        setattr(owner, field, torch.nn.Parameter(parameter.detach().clone()))
        with pytest.raises(RuntimeError, match="policy changed"):
            case.agent(prepared)


def test_prepared_collection_matches_reference() -> None:
    optimized, reference = _policy(), _policy()

    @torch.no_grad()
    def plain_inputs(
        scope: PolicyInference, obs: ObservationBuffers
    ) -> Prepared[torch.Tensor]:
        """Admitted outside the scope: no cached catalog or scope checks."""
        return device_input(scope.agent, obs)

    actual = collect(optimized.collector, optimized.agent, 8)
    with patch.object(PolicyInference, "prepare", plain_inputs):
        expected = collect(reference.collector, reference.agent, 8)
    for key, value in _batch_tensors(actual).items():
        torch.testing.assert_close(value, _batch_tensors(expected)[key], atol=0, rtol=0)
    torch.testing.assert_close(
        optimized.collector.numerics.snapshot_rng(),
        reference.collector.numerics.snapshot_rng(),
        atol=0,
        rtol=0,
    )
