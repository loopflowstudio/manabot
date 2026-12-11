"""Complete hierarchical name support, encoding parity and learned scoring.

Naming is a sequence of ordinary native decisions: prompts over more than
`managym.NAME_BRANCHING` names offer balanced groups of sorted names, and only
the final name choice commits. The policy input encodes group spans and names
at ordinary action capacity.
"""

from dataclasses import dataclass, replace
import itertools
import json
from pathlib import Path
from unittest.mock import patch

from naming_reference import DenseActionReference, packed_definitions
import numpy as np
import pytest
import torch

from manabot.backends.torch.checkpoint import load_checkpoint, save_checkpoint
from manabot.backends.torch.policy import ActorCritic, PolicyInference
from manabot.env.observation import (
    ACTION_MODE_INDEX,
    NAME_DIM,
    ObservationSpace,
    encode_policy_batch,
    step_buffers,
)
from manabot.infra.config import ModelConfig
from manabot.model.world import deck_world
from manabot.policy.prepare import Prepared
from manabot.policy.spans import ObservationSelection
from manabot.semantic.text_observation import capture_text_decision
from manabot.verify.choice_inputs import reorder_offers
import managym
from tests.fixtures.naming import root_span
from tests.fixtures.observation_rows import observation_arrays, vector_arrays
from tests.model.checkpoint_fixture import read_checkpoint, write_checkpoint
from tests.model.prepared_routes import device_input


@dataclass(frozen=True)
class NamingTrace:
    root: managym.Env
    actions: tuple[int, ...]


def _players() -> managym.GameSetup:
    return managym.GameSetup(
        [
            managym.PlayerConfig("Hero", {"Swamp": 24, "The Rise of Sozin": 12}),
            managym.PlayerConfig("Villain", {"Plains": 20, "Gray Ogre": 20}),
        ],
        decklists="closed",
    )


def _reach_naming(
    setup: managym.GameSetup, spell: str, group_label: str
) -> NamingTrace:
    env = managym.Env(seed=165)
    observation, _ = env.reset(setup)
    assert observation.decklists_closed is True
    actions: list[int] = []
    cast = False
    cast_label = f"Cast {spell}"
    for ordinal in range(200):
        frame = json.loads(env.semantic_decision_frame_json())
        if any(offer["label"].startswith(group_label) for offer in frame["offers"]):
            return NamingTrace(env, tuple(actions))
        labels = ["Target Villain", "Play Swamp", "Play Plains"]
        if not cast:
            labels.append(cast_label)
        labels.extend(["Pass priority", "Decline"])
        offer = next(
            (
                offer
                for label in labels
                for offer in frame["offers"]
                if offer["label"] == label
            ),
            frame["offers"][0],
        )
        cast |= offer["label"] == cast_label
        actions.append(frame["offers"].index(offer))
        env.execute_semantic_command_json(
            json.dumps(
                {
                    "command_id": f"naming.{ordinal}",
                    "expected_revision": frame["revision"],
                    "offer_id": offer["id"],
                    "answers": [],
                }
            )
        )
    pytest.fail("naming decision was not reached")


@pytest.fixture(scope="module")
def naming_trace() -> NamingTrace:
    return _reach_naming(_players(), "The Rise of Sozin", "Names ")


@pytest.fixture(scope="module")
def naming_root(naming_trace: NamingTrace) -> managym.Env:
    return naming_trace.root


def _acting(env: managym.Env) -> managym.Observation:
    return env.observation_for_player(env.current_agent_index())


def _published(
    vector: managym.VectorEnv, space: ObservationSpace
) -> dict[str, np.ndarray]:
    """The padded fields of the vector's current native rows."""
    return vector_arrays(space, vector.observation_rows())


def _offer_toward(env: managym.Env, name: str) -> tuple[int, bool]:
    """The published group containing `name`, or its leaf offer, from labels."""
    actions = env.observation_for_player(env.current_agent_index()).action_space
    for index, action in enumerate(actions.actions):
        label = action.description or ""
        if label == f"Name {name}":
            return index, True
        first, _, last = label.removeprefix("Names ").partition(" through ")
        if label.startswith("Names ") and first <= name <= last:
            return index, False
    raise AssertionError(f"{name} is unreachable")


def _name_path(env: managym.Env, name: str) -> list[int]:
    """Step `env` through group prompts until the leaf offering `name`."""
    path: list[int] = []
    while True:
        index, leaf = _offer_toward(env, name)
        if leaf:
            return path
        env.step(index)
        path.append(index)


def _command(frame: dict, offer: int, tag: str) -> str:
    return json.dumps(
        {
            "command_id": tag,
            "expected_revision": frame["revision"],
            "offer_id": frame["offers"][offer]["id"],
            "answers": [],
        }
    )


def _acting_input(env: managym.Env, space: ObservationSpace) -> dict:
    return observation_arrays(
        space, env.observation_for_player(env.current_agent_index())
    )


def test_catalog_naming_groups_then_names_with_private_text(
    naming_root: managym.Env,
) -> None:
    space = ObservationSpace()
    catalog = managym.naming_catalog()
    # Ordinary capacity, independent of the vocabulary.
    assert space.shapes["name_candidates"] == (512, NAME_DIM)
    raw = naming_root.observation_for_player(naming_root.current_agent_index())
    reference = _acting_input(naming_root, space)
    groups = [action.name_group for action in raw.action_space.actions]
    assert all(group is not None for group in groups)
    assert 2 <= len(groups) <= managym.NAME_BRANCHING
    assert groups[0][0] == 0 and groups[-1][1] == len(catalog) - 1
    assert all(a[1] + 1 == b[0] for a, b in zip(groups, groups[1:]))
    sizes = [last - first + 1 for first, last in groups]
    assert max(sizes) - min(sizes) <= 1
    for row, (first, last) in enumerate(groups):
        assert reference["name_candidates"][row].tolist() == [
            0,
            0,
            first + 1,
            last + 1,
            0,
        ]
        assert raw.action_space.actions[row].description == (
            f"Names {catalog[first].name} through {catalog[last].name}"
        )
    assert not reference["actions"][:, ACTION_MODE_INDEX].any()
    assert not reference["decklists"][1].any()
    assert not raw.opponent.main_counts
    text = capture_text_decision(naming_root).text
    assert f"Names {catalog[0].name} through" in text
    assert not naming_root.observation_for_player(1).action_space.actions

    leaf = naming_root.clone_env()
    path = _name_path(leaf, "Fire Lord Sozin")
    parent = naming_root.clone_env()
    for index in path[:-1]:
        parent.step(index)
    first, last = _acting(parent).action_space.actions[path[-1]].name_group
    raw = leaf.observation_for_player(0)
    reference = _acting_input(leaf, space)
    assert [a.name_index for a in raw.action_space.actions] == list(
        range(first, last + 1)
    )
    for row, index in enumerate(range(first, last + 1)):
        definition = catalog[index].definition
        assert reference["name_candidates"][row].tolist() == [
            index + 1,
            definition + 1 if definition is not None else 0,
            0,
            0,
            0,
        ]
    text = capture_text_decision(leaf).text
    assert "Fire Lord Sozin" in text


def _supervised_step(
    model: ActorCritic, tensors: dict[str, torch.Tensor], target: int
) -> torch.Tensor:
    """One bounded supervised gradient witness through the real policy head.

    A unit check of learnability, not a game/training experiment or strength claim.
    """
    # Keep the witness local: a large step can overshoot as catalog embeddings change.
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
    logits, _ = model(device_input(model, tensors))
    before = torch.nn.functional.cross_entropy(logits, torch.tensor([target]))
    model.zero_grad()
    before.backward()
    optimizer.step()
    after, _ = model(device_input(model, tensors))
    assert torch.nn.functional.cross_entropy(after, torch.tensor([target])) < before
    return after


def test_artifact_name_groups_score_only_the_names_they_offer() -> None:
    setup = managym.GameSetup(
        [
            managym.PlayerConfig("Hero", {"Swamp": 24, "Dispossess": 12}),
            managym.PlayerConfig("Villain", {"Plains": 20, "Gray Ogre": 20}),
        ],
        decklists="closed",
    )
    root = _reach_naming(setup, "Dispossess", "Artifact names ").root
    space = ObservationSpace()
    model = ActorCritic(space, ModelConfig(hidden_dim=16, attention_on=False))
    batch = managym.encode_observation_batch([root], space.layout)
    restored = managym.ObservationBatch.from_bytes(batch.to_bytes())
    assert restored.tables() == batch.tables()
    prepared = device_input(model, restored)
    encoder = model.name_candidates
    assert encoder is not None
    encoded = encoder(prepared)
    for index, offer in enumerate(_acting(root).action_space.actions):
        assert offer.name_group_artifact_only
        leaf = root.clone_env()
        leaf.step(index)
        members = [
            choice.name_index + 1
            for choice in _acting(leaf).action_space.actions
            if choice.name_index is not None
        ]
        assert offer.name_group is not None
        first, last = offer.name_group
        assert members[0] == first + 1 and members[-1] == last + 1
        assert len(members) < last - first + 1
        torch.testing.assert_close(
            encoded[index], encoder.embedding.weight[members].mean(0)
        )
        encoder.zero_grad()
        encoded[index].sum().backward(retain_graph=True)
        grad = encoder.embedding.weight.grad
        assert grad is not None
        assert grad.abs().sum(1).nonzero().flatten().tolist() == members


def test_catalog_naming_large_support_learns_and_rejects_wrong_binding(
    naming_trace: NamingTrace,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    torch.set_num_threads(1)
    torch.manual_seed(243)
    root = naming_trace.root.clone_env()
    installed = managym.naming_catalog()
    catalog = root.scenario_naming_vocabulary()
    assert len(catalog) > 600
    assert [c.name for c in managym.naming_catalog()] == [c.name for c in installed]
    definition_free = next(c.name for c in catalog if c.definition is None)
    assert managym.unsupported_cards([definition_free]) == [definition_free]
    monkeypatch.setattr(managym, "naming_catalog", lambda: catalog)
    space = ObservationSpace()
    assert space.shapes["actions"][0] == 512
    values = _acting_input(root, space)
    raw = root.observation_for_player(0)
    groups = [action.name_group for action in raw.action_space.actions]
    span, prompts = root_span(len(catalog))
    assert len(groups) == -(-len(catalog) // span)
    model = ActorCritic(space, ModelConfig(hidden_dim=16, attention_on=False))
    tensors = _acting(root)
    logits, _ = model(device_input(model, tensors))
    assert logits.shape == (1, 512)
    assert (logits.softmax(-1)[0, : len(groups)] > 0).all()
    prepared = device_input(model, tensors)
    assert prepared is not None
    embedded = model.name_candidates(prepared)
    assert embedded.unique(dim=0).shape[0] == len(groups)
    # One group contains names on both sides of 512; its preference trains every
    # member's public identity through the group's mean vector.
    target = next(i for i, (a, b) in enumerate(groups) if a <= 512 <= b)
    model.zero_grad()
    _supervised_step(model, tensors, target)
    grad = model.name_candidates.embedding.weight.grad
    assert grad is not None
    first, last = groups[target]
    members = grad[first + 1 : last + 2]
    assert members.abs().sum(-1).gt(0).all()
    # The mean shares one group gradient equally among members; padding is inert.
    torch.testing.assert_close(members, members[:1].expand_as(members))
    assert not grad[0].any()
    # The policy's choices execute through scalar Commands and vector rows,
    # one ordinary decision per level.
    vector = managym.VectorEnv(num_envs=1, seed=165)
    vector.reset_all(_players())
    for action in naming_trace.actions:
        vector.step([action])
    vector.set_observation_layout(step_buffers(1), layout=space.layout)
    vector.scenario_naming_vocabulary_into_buffers()
    published = _published(vector, space)
    for key, expected in values.items():
        np.testing.assert_array_equal(published[key][0], expected, err_msg=key)
    frame = json.loads(root.semantic_decision_frame_json())
    assert json.loads(vector.semantic_decision_frames_json()[0]) == frame
    # Descend to the prompt that names catalog entry 512, comparing both routes.
    leaf = root.clone_env()
    while True:
        row, is_leaf = _offer_toward(leaf, catalog[512].name)
        if is_leaf:
            break
        frame = json.loads(leaf.semantic_decision_frame_json())
        group_command = _command(frame, row, "large-group")
        leaf.step_semantic_command(group_command)
        vector.step_into_buffers([row])
        leaf_frame = json.loads(leaf.semantic_decision_frame_json())
        assert json.loads(vector.semantic_decision_frames_json()[0]) == leaf_frame
        leaf_values = _acting_input(leaf, space)
        published = _published(vector, space)
        for key, expected in leaf_values.items():
            np.testing.assert_array_equal(published[key][0], expected, err_msg=key)
    with pytest.raises(Exception, match="revision|stale"):
        leaf.step_semantic_command(group_command)
    leaf_tensors = _acting(leaf)
    assert leaf_values["name_candidates"][row, 0] == 513
    model.zero_grad()
    trained = _supervised_step(model, leaf_tensors, row)
    leaf_grad = model.name_candidates.embedding.weight.grad
    assert leaf_grad is not None and leaf_grad[513].any()

    root_digest = root.state_digest()
    back = next(i for i, c in enumerate(catalog) if c.name == "Fire Lord Sozin")
    ogre = next(i for i, c in enumerate(catalog) if c.name == "Gray Ogre")
    for choice in dict.fromkeys([0, 511, 512, len(catalog) - 1, back, ogre]):
        branch = root.clone_env()
        commands: list[str] = []
        while True:
            offer, is_leaf = _offer_toward(branch, catalog[choice].name)
            command = _command(
                json.loads(branch.semantic_decision_frame_json()),
                offer,
                f"large-name.{choice}.{len(commands)}",
            )
            commands.append(command)
            before = branch.state_digest()
            branch.step_semantic_command(command)
            if is_leaf:
                break
            # Group navigation changes the pending prompt and nothing else.
            assert branch.state_digest() != before
            assert not branch.observation_for_player(0).opponent.main_counts
        assert len(commands) == prompts
        replay = root.clone_env()
        for command in commands:
            replay.step_semantic_command(command)
        assert branch.state_digest() == replay.state_digest()
        pending = branch.observation_for_player(0)
        searching = any(f.decision == 25 and f.mode == 4 for f in pending.continuation)
        if searching:
            assert not branch.observation_for_player(1).action_space.actions
        assert not pending.opponent.main_counts
        for command in commands:
            with pytest.raises(Exception, match="revision|stale"):
                branch.step_semantic_command(command)
        assert branch.state_digest() == replay.state_digest()
        offers = json.loads(branch.semantic_decision_frame_json())["offers"]
        if choice == ogre:
            assert searching
            assert len(offers) > 5
            assert all(
                "Gray Ogre" in o["label"] or o["label"] == "Stop searching and shuffle"
                for o in offers
            )
        if choice == 512:
            vector.step_into_buffers([row])
            assert json.loads(vector.semantic_decision_frames_json()[0]) == json.loads(
                branch.semantic_decision_frame_json()
            )
            published = _published(vector, space)
            for key, expected in observation_arrays(space, pending).items():
                np.testing.assert_array_equal(published[key][0], expected, err_msg=key)
        if searching:
            stop = next(
                i
                for i, offer in enumerate(offers)
                if offer["label"] == "Stop searching and shuffle"
            )
            branch.step(stop)
        else:
            # No matching cards leaves only fail-to-find, skipped natively.
            assert all(
                offer["label"] != "Stop searching and shuffle" for offer in offers
            )
    assert root.state_digest() == root_digest
    # Portable model state preserves candidate preferences exactly.
    restored = ActorCritic(space, ModelConfig(hidden_dim=16, attention_on=False))
    restored.load_state_dict(model.state_dict())
    torch.testing.assert_close(
        restored(device_input(restored, leaf_tensors))[0], trained
    )
    world = deck_world(space)
    assert world["naming_representation"] == "public-groups-v1"
    assert world["naming_branching"] == managym.NAME_BRANCHING
    assert "naming_vocabulary" in world


def test_catalog_naming_programs_affect_scores(
    naming_root: managym.Env,
) -> None:
    torch.set_num_threads(1)
    space = ObservationSpace()
    model = ActorCritic(
        space, ModelConfig(hidden_dim=8, attention_on=False, world=managym.WORLD_SETUP)
    )
    leaf = naming_root.clone_env()
    _name_path(leaf, "Fire Lord Sozin")
    raw = leaf.observation_for_player(0)
    tensors = raw
    with torch.no_grad():
        model.name_candidates.embedding.weight.zero_()
    logits, _ = model(device_input(model, tensors))
    # These rows have identical action features/focus and zero name-identity
    # vectors. Different scores must therefore read their different programs.
    assert logits[0, : len(raw.action_space.actions)].unique().numel() > 1
    index = next(
        i
        for i, action in enumerate(raw.action_space.actions)
        if action.description == "Name Fire Lord Sozin"
    )
    torch.nn.functional.cross_entropy(logits, torch.tensor([index])).backward()
    assert model.semantic_cards is not None
    assert model.semantic_cards.token_embedding.weight.grad is not None
    assert model.semantic_cards.token_embedding.weight.grad.abs().sum() > 0


@pytest.mark.parametrize("change", ["name", "order", "definition", "representation"])
def test_naming_checkpoint_binds_names_before_loading_weights(
    naming_root: managym.Env,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    change: str,
) -> None:
    space = ObservationSpace()
    model = ActorCritic(
        space, ModelConfig(hidden_dim=8, attention_on=False, world=managym.WORLD_SETUP)
    ).eval()
    tensors = naming_root.observation_for_player(0)
    path = tmp_path / "naming.pt"
    save_checkpoint(model, space, path, player_configs=None)
    restored, restored_space = load_checkpoint(str(path))
    assert restored_space.shapes == space.shapes
    with torch.no_grad():
        for actual, expected in zip(
            restored(device_input(restored, tensors)),
            model(device_input(model, tensors)),
            strict=True,
        ):
            torch.testing.assert_close(actual, expected, atol=0, rtol=0)

    # Keep tensor shapes identical: admission must bind identities and joins,
    # not merely the number of candidate embedding rows.
    candidates = list(managym.naming_catalog())
    first = candidates[0]
    if change == "name":
        candidates[0] = managym.NameCandidate("Changed name", first.definition)
    elif change == "order":
        candidates[0], candidates[1] = candidates[1], candidates[0]
    elif change == "definition":
        assert first.definition is not None
        candidates[0] = managym.NameCandidate(first.name, None)
    else:
        checkpoint = read_checkpoint(path, weights_only=False)
        del checkpoint["world_binding"]["naming_representation"]
        write_checkpoint(checkpoint, path)
    monkeypatch.setattr(managym, "naming_catalog", lambda: candidates)
    # Learned name rows bind by name: reordering or rejoining a name loads,
    # while a vanished name or another naming representation refuses.
    refusal = {
        "name": "missing learned naming rows",
        "representation": "binding for naming_representation",
    }.get(change)
    with patch.object(ActorCritic, "load_state_dict") as load_weights:
        if refusal is None:
            load_checkpoint(str(path))
            load_weights.assert_called_once()
            return
        with pytest.raises(ValueError, match=refusal):
            load_checkpoint(str(path))
        load_weights.assert_not_called()


@pytest.mark.parametrize("naming", [False, True])
def test_naming_shares_program_encoding_and_preserves_padded_action_order(
    naming_root: managym.Env, naming: bool
) -> None:
    torch.set_num_threads(1)
    env = naming_root.clone_env()
    _name_path(env, "Gray Ogre")
    if not naming:
        # The following private search has no naming candidates.
        env.step(_offer_toward(env, "Gray Ogre")[0])
    space = ObservationSpace()
    tensors = env.observation_for_player(0)
    model = ActorCritic(
        space, ModelConfig(hidden_dim=8, attention_on=False, world=managym.WORLD_SETUP)
    ).eval()
    semantic = model.semantic_cards
    assert semantic is not None
    with patch.object(semantic, "definitions", wraps=semantic.definitions) as encode:
        model(device_input(model, tensors))
        assert encode.call_count == 1
        rows = encode.call_args.args[0].rows
        if not naming:
            assert len(rows) < semantic.catalog_shape.definitions

    with torch.no_grad():
        expected = model(device_input(model, tensors))
        with (
            patch.object(semantic, "definitions", wraps=semantic.definitions) as encode,
            PolicyInference(model) as scope,
        ):
            prepared = scope.prepare(encode_policy_batch(space, [tensors]))
            for _ in range(2):
                actual = model(prepared)
                for left, right in zip(actual, expected, strict=True):
                    torch.testing.assert_close(left, right, atol=0, rtol=0)
            assert encode.call_count == 1

        # Present the offers in reverse: each keeps its scores at its new slot.
        count = len(tensors.action_space.actions)
        order = list(range(count))[::-1]
        with reorder_offers(tensors, order):
            logits, value = model(device_input(model, tensors))
        torch.testing.assert_close(logits[:, :count], expected[0][:, order])
        torch.testing.assert_close(value, expected[1])


def test_catalog_naming_vector_rows_match_scalar_and_clear_after_choice(
    naming_trace: NamingTrace,
) -> None:
    space = ObservationSpace()
    vector = managym.VectorEnv(1, seed=165)
    scalar = managym.Env(seed=165)
    vector.set_observation_layout(step_buffers(1), layout=space.layout)
    vector.reset_all_into_buffers(_players())
    raw = scalar.reset(_players())[0]
    # Replay one Command trace through both step APIs so their per-step events
    # have the same lifetime; observation_for_player omits already-drained events.
    for index in naming_trace.actions:
        raw = scalar.step(index)[0]
        vector.step_into_buffers([index])
    catalog = managym.naming_catalog()
    assert _published(vector, space)["name_candidates"][0, :, 3].max() == len(catalog)
    assert not _published(vector, space)["name_candidates"][0, :, :2].any()
    # Every group prompt, then the leaf prompt, then the private search without
    # names. The number of group levels follows the size of the catalog.
    row = [c.name for c in catalog].index("Gray Ogre")
    for depth in itertools.count():
        published = _published(vector, space)
        for key, expected in observation_arrays(space, raw).items():
            np.testing.assert_allclose(
                published[key][0], expected, atol=1e-6, err_msg=f"{depth}:{key}"
            )
        index = next(
            (
                i
                for i, action in enumerate(raw.action_space.actions)
                if action.name_index == row
                or (
                    action.name_group is not None
                    and action.name_group[0] <= row <= action.name_group[1]
                )
            ),
            None,
        )
        if index is None:
            break
        raw = scalar.step(index)[0]
        vector.step_into_buffers([index])
    assert depth >= 2
    assert not _published(vector, space)["name_candidates"].any()
    published = _published(vector, space)
    for key, expected in observation_arrays(space, raw).items():
        np.testing.assert_allclose(published[key][0], expected, atol=1e-6, err_msg=key)


def _mixed_naming_batch(
    naming_root: managym.Env,
) -> tuple[ObservationSpace, managym.ObservationBatch, dict[str, torch.Tensor]]:
    """Group prompt, name prompt, private search and an ordinary decision,
    natively and as their padded projection."""
    space = ObservationSpace()
    leaf = naming_root.clone_env()
    _name_path(leaf, "Gray Ogre")
    search = leaf.clone_env()
    search.step(_offer_toward(search, "Gray Ogre")[0])
    ordinary = managym.Env(seed=243)
    ordinary.reset(
        [
            managym.PlayerConfig("A", {"Forest": 20, "Llanowar Elves": 20}),
            managym.PlayerConfig("B", {"Mountain": 20, "Gray Ogre": 20}),
        ]
    )
    batch = encode_policy_batch(
        space, [_acting(env) for env in (naming_root, leaf, search, ordinary)]
    )
    rows = ObservationSelection(space, tuple((batch, i) for i in range(4)))
    return (
        space,
        batch,
        {key: torch.from_numpy(rows.project(key)) for key in rows.fields},
    )


@pytest.mark.parametrize("film", [False, True])
@pytest.mark.parametrize("attention", [False, True])
@pytest.mark.parametrize("width", [16, 64])
def test_legal_row_scoring_preserves_mixed_logits_gradients_and_preparation(
    naming_root: managym.Env,
    film: bool,
    attention: bool,
    width: int,
) -> None:
    torch.set_num_threads(1)
    torch.manual_seed(243)
    space, batch, obs = _mixed_naming_batch(naming_root)
    config = ModelConfig(
        hidden_dim=width,
        world=managym.WORLD_SETUP,
        policy_film=film,
        attention_on=attention,
    )
    model = ActorCritic(space, config).eval()
    if model.policy_film is not None:
        with torch.no_grad():
            model.policy_film.weight.fill_(0.01)
    reference = DenseActionReference(space, config).eval()
    reference.load_state_dict(model.state_dict())
    targets = obs["actions_valid"].argmax(-1)
    actual, values = model.forward_distribution(device_input(model, batch))
    assert reference.semantic_cards is not None
    with patch.object(
        reference.semantic_cards,
        "definitions",
        side_effect=lambda programs: packed_definitions(
            reference.semantic_cards, programs.rows
        ),
    ):
        expected, expected_values = reference.forward_distribution(batch, obs)
    torch.testing.assert_close(actual, expected, atol=2e-6, rtol=2e-5)
    torch.testing.assert_close(values, expected_values, atol=2e-6, rtol=2e-5)
    for net, logits, critic in (
        (model, actual, values),
        (reference, expected, expected_values),
    ):
        (
            torch.nn.functional.cross_entropy(logits, targets) + critic.square().mean()
        ).backward()
    for (name, value), (refname, refvalue) in zip(
        model.named_parameters(), reference.named_parameters(), strict=True
    ):
        assert name == refname
        if value.grad is None:
            assert refvalue.grad is None
        else:
            torch.testing.assert_close(
                value.grad, refvalue.grad, atol=2e-6, rtol=3e-4, msg=name
            )
    with torch.no_grad(), PolicyInference(model) as scope:
        prepared = scope.prepare(batch)
        direct = model(device_input(model, batch))
        cached = model(prepared)
        for left, right in zip(direct, cached, strict=True):
            torch.testing.assert_close(left, right, atol=0, rtol=0)


def test_equal_rule_names_learn_opposite_public_preferences(
    naming_root: managym.Env,
) -> None:
    """A bounded model fixture, not new card definitions or a strength experiment.

    Supervised targets name the publicly disclosed card. Equalize two installed
    programs at the encoder boundary: the names, native admission and real game
    definitions are untouched. A program-only state cannot solve this pair, so
    this holds for models that add names onto definitions (checkpoints written
    before `definition_names`); fresh models keep names on candidates only.
    """
    torch.set_num_threads(1)
    torch.manual_seed(243)
    space = ObservationSpace()
    leaf = naming_root.clone_env()
    _name_path(leaf, "Gray Ogre")
    raw = leaf.observation_for_player(0)
    offers = raw.action_space.actions
    model = ActorCritic(
        space,
        ModelConfig(
            hidden_dim=16,
            world=managym.WORLD_SETUP,
            attention_on=False,
            policy_film=True,
            definition_names=True,
        ),
    ).eval()
    # Both names share one leaf prompt; choices are its offer rows.
    ogre = next(
        i for i, action in enumerate(offers) if action.description == "Name Gray Ogre"
    )
    peer = next(
        i
        for i, action in enumerate(offers)
        if i != ogre
        and action.name_definition is not None
        and action.name_definition != offers[ogre].name_definition
    )
    choices = [ogre, peer]
    definitions: list[int] = []
    for choice in choices:
        definition = offers[choice].name_definition
        assert definition is not None
        definitions.append(definition + 1)
    encoder = model.semantic_cards
    assert encoder is not None
    program_rows = encoder.definition_rows[torch.tensor(definitions)] - 1
    with torch.no_grad():
        encoder.tokens[program_rows[1]] = encoder.tokens[program_rows[0]]
        encoder.lengths[program_rows[1]] = encoder.lengths[program_rows[0]]

    def paired(*, disclosed: bool = True) -> Prepared[np.ndarray]:
        """Two copies of the prompt; when `disclosed`, each opponent decklist
        lists one of the two names (four main, four total) and nothing else."""
        prepared = model.prepare(encode_policy_batch(space, [raw, raw]))
        rows = np.zeros_like(prepared.deck_rows)
        counts = np.zeros_like(prepared.deck_counts)
        if disclosed:
            lookup = model._admission_spec().tables
            for row, definition in enumerate(definitions):
                rows[row, 1, 0] = lookup.rows(np.array(definition))
                counts[row, 1, 0] = np.array([4, 4, 0, 0], np.float32) / 60
        return replace(prepared, deck_rows=rows, deck_counts=counts)

    # Fit a two-example linear probe through the policy's existing final head.
    # This is a deterministic representability check, not SGD convergence or
    # sample-efficiency evidence. Nonzero FiLM exposes public context to actions.
    assert model.policy_film is not None
    with torch.no_grad():
        model.policy_film.weight.normal_(0, 0.5)
    with patch.object(
        model.name_candidates,
        "public_definitions",
        side_effect=lambda programs: programs,
    ):
        indistinguishable, _ = model(device_input(model, paired()))
        torch.testing.assert_close(
            indistinguishable[0], indistinguishable[1], atol=2e-6, rtol=1e-6
        )
    features: list[torch.Tensor] = []

    def retain_features(
        module: torch.nn.Module, args: tuple[torch.Tensor, ...]
    ) -> None:
        features.append(args[0].detach())

    hook = model.policy_head[-1].register_forward_pre_hook(retain_features)
    before, _ = model(device_input(model, paired()))
    hook.remove()
    count = len(offers)
    encoded = features[0].reshape(2, count, -1)
    differences = (encoded[:, choices[0]] - encoded[:, choices[1]]).double()
    target_margins = torch.tensor([0.001, -0.001], dtype=torch.float64)
    # ReLU features include exact zero columns. Rank-revealing QR (the CPU
    # default gelsy driver) can report rank zero for this underdetermined matrix
    # on Linux LAPACK. SVD handles zero columns without losing the rank-2 signal.
    fit = torch.linalg.lstsq(differences, target_margins, driver="gelsd")
    assert fit.rank == 2
    assert fit.singular_values[-1] / fit.singular_values[0] > 1e-6
    fitted = fit.solution
    torch.testing.assert_close(
        differences @ fitted, target_margins, atol=1e-10, rtol=1e-8
    )
    # Gradients also reach both public identity and executable program inputs.
    loss = torch.nn.functional.cross_entropy(before[:, choices], torch.arange(2))
    loss.backward()
    assert model.name_candidates.embedding.weight.grad is not None
    assert model.name_candidates.embedding.weight.grad.abs().sum() > 0
    assert encoder.token_embedding.weight.grad is not None
    assert encoder.token_embedding.weight.grad.abs().sum() > 0
    with torch.no_grad():
        model.policy_head[-1].weight.copy_(fitted[None].float())
    logits, _ = model(device_input(model, paired()))
    assert torch.equal(logits[:, choices].argmax(-1), torch.arange(2))
    assert (logits.softmax(-1)[:, :count] > 0).all()
    # Moving choices retains learned identity, not ordinal preferences.
    order = list(range(count))[::-1]
    with reorder_offers(raw, order):
        moved, _ = model(device_input(model, paired()))
    torch.testing.assert_close(moved[:, :count], logits[:, order], atol=2e-6, rtol=1e-5)
    # Closed information is the native zero decklist projection; both states
    # then have exactly the same observable evidence. Packed GEMMs can round
    # identical rows differently by batch position, so only inputs are bitwise.
    closed = paired(disclosed=False)
    for name in (
        "agent_player",
        "opponent_player",
        "agent_cards",
        "opponent_cards",
        "permanents",
        "validity",
        "card_rows",
        "known_rows",
        "known_counts",
        "library_rows",
        "library_weights",
        "deck_rows",
        "deck_counts",
        "permanent_rows",
        "relation_features",
        "relation_valid",
        "relation_rows",
        "legal",
        "is_agent",
    ):
        value = getattr(closed, name)
        np.testing.assert_array_equal(value[0], value[1], err_msg=name)
    first = closed.legal_batches == 0
    np.testing.assert_array_equal(
        closed.action_features[first], closed.action_features[~first]
    )
    hidden, _ = model(device_input(model, closed))
    torch.testing.assert_close(hidden[0], hidden[1], atol=2e-6, rtol=1e-6)
