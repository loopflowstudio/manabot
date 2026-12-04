"""Carry a policy checkpoint to a world with more cards, for unscored use.

Prototype for MTG-349 (the supported answer is MTG-353). A checkpoint is
refused by any revision whose card set differs from its own, but only two
learned tables depend on the card set, and both are addressed by stable keys:

- `semantic_cards.token_embedding.weight`: one row per learning token and
  record name. The checkpoint's own `record_token_keys/rows` and
  `record_name_keys/rows` buffers name each row's key.
- `name_candidates.embedding.weight`: one row per naming-catalog name, in
  catalog order; the names of the writing revision must be supplied.

`adopt` builds the model on the installed catalog, copies every tensor whose
shape is unchanged, and moves the rows of those two tables to wherever their
keys now live. A token or name the checkpoint never saw gets the mean of the
rows it did learn. Catalog-derived buffers keep the installed catalog's values.

This bypasses `validate_checkpoint_world` on purpose. The result is not the
checkpoint: rules changed between revisions are not accounted for, and nothing
it plays is evidence about the original run. Never use it for a scored
evaluation, a replay or a frozen protocol.
"""

from __future__ import annotations

import json
from pathlib import Path

import torch
from torch import Tensor

from manabot.backends.torch.checkpoint import (
    ActorCritic,
    ModelConfig,
    ObservationConfig,
    ObservationSpace,
)
import managym

_TOKEN_TABLE = "semantic_cards.token_embedding.weight"
_NAME_TABLE = "name_candidates.embedding.weight"
_KEYED_TABLES = (
    ("semantic_cards.record_token_keys", "semantic_cards.record_token_rows"),
    ("semantic_cards.record_name_keys", "semantic_cards.record_name_rows"),
)


def _move_rows(old: Tensor, new: Tensor, moves: dict[int, int]) -> tuple[Tensor, int]:
    """`new` with each old row copied to its new position; unmatched rows take
    the mean of the old learned rows. Row 0 is padding in both tables.
    Returns the table and how many new rows had no old row."""
    out = old[1:].mean(dim=0).expand_as(new).clone()
    out[0] = old[0]
    for source, target in moves.items():
        out[target] = old[source]
    return out, new.shape[0] - 1 - len(set(moves.values()))


def _token_moves(old: dict[str, Tensor], new: dict[str, Tensor]) -> dict[int, int]:
    moves: dict[int, int] = {}
    for keys, rows in _KEYED_TABLES:
        current = dict(zip(new[keys].tolist(), new[rows].tolist(), strict=True))
        for key, row in zip(old[keys].tolist(), old[rows].tolist(), strict=True):
            if key in current:
                moves[row] = current[key]
    numbers = "semantic_cards.record_number_rows"
    for source, target in zip(old[numbers].tolist(), new[numbers].tolist(), strict=True):
        if source and target:
            moves[source] = target
    return moves


def adopt(checkpoint_path: Path, writer_names: list[str]) -> tuple[ActorCritic, ObservationSpace, dict[str, int]]:
    """The checkpoint's policy on the installed catalog, in eval mode.

    `writer_names` is `managym.naming_catalog()` names, in order, at the
    revision that wrote the checkpoint. Raises `ValueError` if any tensor other
    than the catalog-bound ones changed shape (an input layout change, which
    no remap repairs). The third value counts rows with no learned source.
    """
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    hypers = checkpoint["hypers"]
    space = ObservationSpace(ObservationConfig.from_checkpoint(hypers["observation_hypers"]))
    agent = ActorCritic(space, ModelConfig.from_checkpoint(hypers["agent_hypers"]))
    old: dict[str, Tensor] = checkpoint["model_state_dict"]
    new = agent.state_dict()
    if set(old) != set(new):
        raise ValueError(f"state tensors differ: {sorted(set(old) ^ set(new))}")
    learned = {name for name, _ in agent.named_parameters()}
    changed = {name for name in new if old[name].shape != new[name].shape}
    unexpected = (changed & learned) - {_TOKEN_TABLE, _NAME_TABLE}
    if unexpected:
        raise ValueError(f"learned tensors changed shape beyond the card tables: {sorted(unexpected)}")

    state = {name: old[name] for name in new if name not in changed}
    state.update({name: new[name] for name in changed - learned})
    state[_TOKEN_TABLE], new_tokens = _move_rows(old[_TOKEN_TABLE], new[_TOKEN_TABLE], _token_moves(old, new))
    current_names = {candidate.name: row + 1 for row, candidate in enumerate(managym.naming_catalog())}
    name_moves = {row + 1: current_names[name] for row, name in enumerate(writer_names) if name in current_names}
    state[_NAME_TABLE], new_names = _move_rows(old[_NAME_TABLE], new[_NAME_TABLE], name_moves)

    agent.load_state_dict(state)
    value_semantic = checkpoint.get("bc", {}).get("value_semantic")
    if value_semantic is not None:
        agent.value_semantic = value_semantic
    agent.eval()
    return agent, space, {"new_token_rows": new_tokens, "new_name_rows": new_names}


def read_writer_names(path: Path) -> list[str]:
    """Names from a JSON dump of the writing revision's naming catalog."""
    return [entry["name"] for entry in json.loads(path.read_text())]
