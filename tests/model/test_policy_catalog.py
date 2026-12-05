"""Explicit native catalog binding and shared encoder dimensions, not strength."""

from collections.abc import Iterator
from copy import deepcopy
from pathlib import Path
from typing import Literal

from naming_reference import packed_definitions
import numpy as np
import pytest
import torch

from manabot.backends.torch.checkpoint import load_checkpoint
from manabot.backends.torch.policy import ActorCritic
from manabot.backends.torch.semantic_cards import SemanticCardEncoder
from manabot.env.match import Match
from manabot.env.observation import ObservationSpace
from manabot.infra.config import ModelConfig
from manabot.model.interface import world_fields
from manabot.policy.catalog import CatalogTables
from manabot.semantic.learning import ContentPackBindingError
from manabot.semantic.policy_catalog import bind_policy_catalog
from manabot.sim.matchup import AuthoredMatchup
import managym
from tests.model.prepared_routes import program_input


@pytest.fixture
def one_torch_thread() -> Iterator[None]:
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield
    finally:
        torch.set_num_threads(previous)


@pytest.mark.usefixtures("one_torch_thread")
@pytest.mark.parametrize("selection", ["full", "reordered", "empty"])
@pytest.mark.parametrize("width", [16, 64])
def test_program_execution_preserves_values_and_parameter_gradients(
    selection: Literal["full", "reordered", "empty"],
    width: int,
) -> None:
    torch.manual_seed(243)
    # End programs before, on, and after 64-step chunk boundaries, with
    # a bounded number of tokens regardless of the live catalog's size.
    lengths = np.array([63, 129, 1, 65, 64, 128], dtype=np.int64)
    vocabulary = tuple((0, value) for value in range(1, 8))
    embedding_rows = len(vocabulary) + 1
    tokens = np.random.default_rng(243).integers(
        1, embedding_rows, size=(len(lengths), int(lengths.max())), dtype=np.int64
    )
    tokens[np.arange(tokens.shape[1]) >= lengths[:, None]] = 0
    catalog = CatalogTables(
        buffers={"tokens": tokens, "lengths": lengths},
        vocabulary=vocabulary,
        embedding_rows=embedding_rows,
    )
    # Chunked input-weight reductions change float32 summation order.
    encoder = SemanticCardEncoder(catalog, width).double()
    reference = deepcopy(encoder)
    rows = {
        "full": None,
        "reordered": torch.tensor([4, 2, 3]),
        "empty": torch.empty(0, dtype=torch.long),
    }[selection]
    actual = encoder.definitions(program_input(encoder, rows))
    expected = packed_definitions(reference, rows)
    torch.testing.assert_close(actual, expected, atol=1e-12, rtol=1e-10)
    if selection == "empty":
        assert not actual.any()
        return
    weights = torch.randn_like(actual)
    (actual * weights).sum().backward()
    (expected * weights).sum().backward()
    for (name, parameter), (refname, old) in zip(
        encoder.named_parameters(), reference.named_parameters(), strict=True
    ):
        assert name == refname
        torch.testing.assert_close(
            parameter.grad, old.grad, atol=1e-11, rtol=1e-9, msg=name
        )
    # Padding contributes no learning signal, even after long real programs.
    assert encoder.token_embedding.weight.grad is not None
    assert not encoder.token_embedding.weight.grad[0].any()


def test_catalog_uses_actual_native_ids_and_shared_encoder() -> None:
    key = "ur-lessons-vs-gw-allies"
    pack = bind_policy_catalog(key)
    encoder = SemanticCardEncoder(key, 8)
    shape = encoder.catalog_shape
    assert shape.definitions == pack.definition_count
    assert shape.unique_tokens == len(encoder.token_vocabulary)
    assert shape.expanded_tokens == int(encoder.lengths.sum())
    assert shape.padded_tokens == encoder.tokens.numel()
    assert encoder.token_embedding.num_embeddings == shape.unique_tokens + 1
    definitions = encoder.definitions(program_input(encoder))
    assert definitions.shape == (shape.definitions + 1, 8)
    for definition, row in pack.definition_row_by_card_def_id.items():
        assert (
            int(encoder.definition_rows[torch.tensor([definition + 1])][0]) == row + 1
        )
    definitions[1:].square().sum().backward()
    assert encoder.token_embedding.weight.grad is not None
    assert encoder.encoder.weight_ih_l0.grad is not None
    assert torch.isfinite(encoder.encoder.weight_ih_l0.grad).all()


def test_unknown_catalog_is_not_a_name_alias() -> None:
    with pytest.raises(ValueError, match="unsupported"):
        SemanticCardEncoder("simple-subset", 8)


def test_native_pool_digest_must_match_the_catalog(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pool = managym.content_pool("world")
    pool["content_digest"] = "0" * 64
    monkeypatch.setattr(managym, "content_pool", lambda key: pool)
    with pytest.raises(ContentPackBindingError, match="differs from the live pack"):
        SemanticCardEncoder("ur-lessons-vs-gw-allies", 8)


def test_every_registered_name_binds_the_one_world_catalog() -> None:
    world = bind_policy_catalog("world")
    assert world.definition_count == managym.CARD_DEFINITION_COUNT
    for key in ("ur-lessons-vs-gw-allies", "elemental-world-v2"):
        pack = bind_policy_catalog(key)
        assert pack.content_pack_hash == world.content_pack_hash
        assert pack.binding_hash == world.binding_hash


@pytest.mark.parametrize(
    "roles",
    [("l1_swift", "l1_heavy"), ("l2_swift", "l2_heavy"), ("ur_lessons", "gw_allies")],
)
def test_research_checkpoint_binds_common_catalog(
    roles: tuple[str, str], tmp_path: Path
) -> None:
    key = "mtg122-complexity-v1"
    roster = AuthoredMatchup(pack_key=key, role_a=roles[0], role_b=roles[1])
    space = ObservationSpace()
    torch.manual_seed(12251)
    agent = ActorCritic(
        space, ModelConfig(hidden_dim=8, num_attention_heads=2, world=key)
    )
    payload = {
        "model_state_dict": agent.state_dict(),
        "hypers": {
            "agent_hypers": agent.config.checkpoint_payload(),
            "observation_hypers": space.config.model_dump(),
        },
        **world_fields(space, agent.readings, Match(roster.match()).to_rust()),
    }
    path = tmp_path / "research.pt"
    torch.save(payload, path)
    loaded, _ = load_checkpoint(str(path))
    assert loaded.world_binding == payload["world_binding"]
    for name, tensor in agent.state_dict().items():
        assert torch.equal(tensor, loaded.state_dict()[name])
    catalog = bind_policy_catalog(key).catalog
    assert managym.catalog_token_value("Giant") in set(catalog.token_value.tolist())
