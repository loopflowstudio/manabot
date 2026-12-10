"""Bind a writer's expanded card programs and learned tables to the running world.

Runtime joins use the running vocabulary. Retired rows follow that vocabulary
so that a stored program can still read every vector it was trained with.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

import numpy as np

from manabot.model.writer_catalog import WriterCatalog
from manabot.policy.catalog import CatalogTables, catalog_tables
from manabot.policy.prepare import RecordNamespace, record_key
from manabot.semantic.learning import TOKEN_KINDS
import managym

if TYPE_CHECKING:
    from manabot.policy.checkpoint import PolicyCheckpoint


@dataclass(frozen=True)
class BindingReport:
    """What binding moved, for the load log; `changed_programs` counts stored
    programs that differ from the running catalog's spelling."""

    stored_programs: int
    changed_programs: int
    new_tokens: int
    new_names: int
    retired_keys: int
    renamed_keys: int

    def summary(self) -> str:
        return (
            f"{self.stored_programs} stored programs, {self.changed_programs} changed; "
            f"keys renamed {self.renamed_keys}, retired {self.retired_keys}; "
            f"{self.new_tokens} new token rows, {self.new_names} new name rows"
        )


@dataclass(frozen=True)
class RowBinding:
    """Writer row of each bound row, or -1 for a key the writer never learned.

    A new spelling can borrow another row's weights without its Adam history.
    """

    sources: np.ndarray
    weight_seeds: tuple[tuple[int, int], ...] = ()

    def weights(self, values: np.ndarray) -> np.ndarray:
        sources = self.sources.copy()
        for target, source in self.weight_seeds:
            sources[target] = source
        bound = values[sources]
        missing = sources < 0
        if missing.any():
            bound[missing] = values[1:].mean(axis=0)
        return bound

    def moments(self, values: np.ndarray) -> np.ndarray:
        bound = values[self.sources]
        bound[self.sources < 0] = 0
        return bound


def packed(kind: int, value: int) -> int:
    return int(record_key(kind, np.asarray(value)))


def catalog_key(kind: int, name: str) -> int:
    return packed(kind, managym.catalog_token_value(name))


def successors() -> dict[str, dict[int, int | None]]:
    tokens, records = managym.catalog_token_renames()
    families = {
        "record_token": tokens,
        "record_name": [
            (int(RecordNamespace[space.upper()]), old, new)
            for space, old, new in records
        ],
    }
    return {
        family: {
            catalog_key(kind, old): None if new is None else catalog_key(kind, new)
            for kind, old, new in entries
        }
        for family, entries in families.items()
    }


def renamed_name_texts() -> list[tuple[int, int]]:
    """Text token keys `(old, new)` of each renamed record name.

    A name is also emitted as text (a departed object's name in last known
    information). When the old spelling stays live as other text, such as the
    bare subtype `Ally` of the token now named `Ally Token` (CR 111.4), no
    token rename applies, so binding seeds the new text from the old."""
    _, records = managym.catalog_token_renames()
    text = TOKEN_KINDS["text"]
    return [
        (catalog_key(text, old), catalog_key(text, new))
        for space, old, new in records
        if space == "name" and new is not None
    ]


def named_rows(
    writer_rows: int, old: Sequence[str], current: Sequence[str]
) -> RowBinding:
    if len(old) + 1 != writer_rows or len(set(old)) != len(old):
        raise ValueError("writer names do not identify every learned row")
    missing = set(old).difference(current)
    if missing:
        raise ValueError(f"missing learned naming rows: {sorted(missing)}")
    indices = {name: i for i, name in enumerate(old, 1)}
    return RowBinding(np.array([0, *(indices.get(n, -1) for n in current)]))


def catalog_program_rows(
    stored: Sequence[str], current: Sequence[str], program_count: int
) -> dict[int, int]:
    """Join stored card programs to running rows by definition key."""
    if len(stored) != program_count or len(set(stored)) != len(stored):
        raise ValueError("writer catalog does not identify each stored program")
    now = {key: i for i, key in enumerate(current)}
    return {i: now[key] for i, key in enumerate(stored) if key in now}


def bind_catalog(
    checkpoint: PolicyCheckpoint, writer: WriterCatalog, current: WriterCatalog
) -> tuple[PolicyCheckpoint, BindingReport]:
    """Return the policy with current public joins and unchanged trained programs.

    `model_interface` has admitted the checkpoint’s catalog records."""
    catalog = catalog_tables(
        managym.WORLD_SETUP,
        records=True,
        decision_memory=bool(checkpoint.space.config.max_decision_records),
    )
    programs = catalog_program_rows(
        writer["definition_keys"],
        current["definition_keys"],
        len(checkpoint.buffers["semantic_cards.tokens"]),
    )
    bound, report = rebind(checkpoint, catalog, programs)
    name_param = "name_candidates.embedding.weight"
    if name_param not in bound.parameters:
        return bound, report
    stored_names = [item["name"] for item in writer["naming_catalog"]]
    names = [item["name"] for item in current["naming_catalog"]]
    params = dict(bound.parameters)
    rows = named_rows(len(params[name_param]), stored_names, names)
    params[name_param] = rows.weights(params[name_param])
    name_defs = np.array(
        [0]
        + [
            0 if item["definition"] is None else item["definition"] + 1
            for item in current["naming_catalog"]
        ],
        dtype=np.int64,
    )
    buffers = dict(bound.buffers)
    buffers["name_candidates.definitions"] = name_defs
    buffers["name_candidates.program_rows"] = buffers["semantic_cards.definition_rows"][
        name_defs
    ]
    return (
        replace(
            bound,
            parameters=params,
            buffers=buffers,
            row_bindings={**bound.row_bindings, name_param: rows},
        ),
        replace(report, new_names=int(np.count_nonzero(rows.sources < 0))),
    )


def bind_records(
    checkpoint: PolicyCheckpoint,
) -> tuple[PolicyCheckpoint, BindingReport]:
    """Rebind the record rows of a policy bound to exact decks.

    Its world binding fixed the card content, so the stored card programs must
    equal the running pack's; record names and runtime tokens are global
    vocabularies and are joined by key like any other learned row."""
    catalog = catalog_tables(
        checkpoint.model.world,
        records=True,
        decision_memory=bool(checkpoint.space.config.max_decision_records),
    )
    for name in ("tokens", "lengths", "definition_rows"):
        if not np.array_equal(
            checkpoint.buffers["semantic_cards." + name], catalog.buffers[name]
        ):
            raise ValueError(
                f"stored card programs differ from the running pack ({name})"
            )
    return rebind(checkpoint, catalog, None)


def rebind(
    checkpoint: PolicyCheckpoint,
    catalog: CatalogTables,
    programs: Mapping[int, int] | None,
) -> tuple[PolicyCheckpoint, BindingReport]:
    """Move learned token rows onto the running catalog's record and token keys.

    `programs` maps stored definition rows to running rows. Exact decks
    keep their definition ids and program order.
    Retired rows follow the running vocabulary so stored programs keep them."""
    buffers = catalog.buffers.copy()
    prefix = "semantic_cards."
    old = {
        k.removeprefix(prefix): v
        for k, v in checkpoint.buffers.items()
        if k.startswith(prefix)
    }
    params = dict(checkpoint.parameters)
    token_param = prefix + "token_embedding.weight"
    weights = params[token_param]
    rows, report = rebind_program_tokens(
        len(weights), old, buffers, catalog.embedding_rows, programs
    )
    params[token_param] = rows.weights(weights)
    result = dict(checkpoint.buffers)
    result.update({prefix + name: value for name, value in buffers.items()})
    return (
        replace(
            checkpoint,
            parameters=params,
            buffers=result,
            row_bindings={token_param: rows},
        ),
        report,
    )


def rebind_program_tokens(
    writer_rows: int,
    old: dict[str, np.ndarray],
    buffers: dict[str, np.ndarray],
    embedding_rows: int,
    programs: Mapping[int, int] | None,
) -> tuple[RowBinding, BindingReport]:
    """Update the program buffers in place and return the shared token row map."""
    # Index by runtime embedding row. Distinct token and record keys can
    # deliberately address the same embedding; both joins must agree.
    move = np.full(embedding_rows, -1, dtype=np.int64)
    move[0] = 0

    def assign(target: int, source: int) -> None:
        if not 0 < source < writer_rows or move[target] not in (-1, source):
            raise ValueError(
                f"ambiguous or invalid learned token row {source} for runtime row {target}"
            )
        move[target] = source

    retired = renamed = 0
    renames = successors()
    seeds: dict[int, int] = {}
    for family, changes in renames.items():
        keys, rows = family + "_keys", family + "_rows"
        if keys not in buffers:
            continue
        runtime = dict(zip(buffers[keys].tolist(), buffers[rows].tolist(), strict=True))
        writer_keys, learned_rows = old[keys].tolist(), old[rows].tolist()
        learned = dict(zip(writer_keys, learned_rows, strict=True))
        # Several old names can converge on a live key. Use the first learned
        # predecessor in table order if the writer has no row for the live key.
        preferred: dict[int, int] = {}
        for before, after in changes.items():
            if after is not None and before in learned and before not in runtime:
                preferred.setdefault(after, before)
        unexplained: list[int] = []
        for key, row in zip(writer_keys, learned_rows, strict=True):
            kind, value = divmod(key, 1 << 32)
            if family == "record_token" and kind == TOKEN_KINDS["definition_ref"]:
                if programs is not None:
                    if value not in programs:
                        raise ValueError(
                            f"missing referenced definition for writer row {value}"
                        )
                    key = packed(kind, programs[value])
                if key not in runtime:
                    # The definition still exists but no running card references it.
                    continue
            if key not in runtime:
                if key not in changes:
                    unexplained.append(key)
                    continue
                successor = changes[key]
                if (
                    successor is None
                    or successor in learned
                    or preferred[successor] != key
                ):
                    retired += 1
                    continue
                renamed += 1
                if successor not in runtime:
                    raise ValueError(f"missing successor {family} key {successor}")
                key = successor
            assign(runtime[key], row)
        if unexplained:
            listed = ", ".join(map(str, unexplained))
            raise ValueError(
                f"unexplained {family} key {listed}; classify it in managym/src/cards/token_renames.rs"
            )
        if family == "record_token":
            seeds = {
                runtime[after]: learned[before]
                for before, after in renamed_name_texts()
                if before in learned and after in runtime
            }
    for source, target in zip(
        old.get("record_number_rows", ()),
        buffers.get("record_number_rows", ()),
        strict=True,
    ):
        if target:
            assign(target, source)
    retained = np.flatnonzero(move != -1)
    writer_to_bound = np.full(writer_rows, -1, dtype=np.int64)
    writer_to_bound[move[retained]] = retained
    retired_rows = np.flatnonzero(writer_to_bound < 0)
    writer_to_bound[retired_rows] = np.arange(len(move), len(move) + len(retired_rows))
    # Stored programs keep their original row. Seed the new spelling only after
    # that mapping is fixed, and only if the writer never learned the new row.
    weight_seeds = tuple(
        (target, source) for target, source in seeds.items() if move[target] == -1
    )
    rows = RowBinding(np.concatenate((move, retired_rows)), weight_seeds)
    lengths = buffers["lengths"].copy()
    tokens = buffers["tokens"]
    width = max(tokens.shape[1], old["tokens"].shape[1])
    tokens = np.pad(tokens, ((0, 0), (0, width - tokens.shape[1])))
    changed = 0
    if programs is None:
        programs = {i: i for i in range(len(lengths))}
    for index, row in programs.items():
        length = int(old["lengths"][index])
        stored = old["tokens"][index, :length]
        if not 0 < length <= old["tokens"].shape[1] or np.any(
            (stored < 1) | (stored >= writer_rows)
        ):
            raise ValueError(f"invalid stored card program at row {index}")
        stored = writer_to_bound[stored]
        if not np.array_equal(tokens[row, : lengths[row]], stored):
            changed += 1
        tokens[row].fill(0)
        tokens[row, :length] = stored
        lengths[row] = length
    buffers.update(tokens=tokens, lengths=lengths)
    return rows, BindingReport(
        stored_programs=len(programs),
        changed_programs=changed,
        new_tokens=embedding_rows - len(retained) - len(weight_seeds),
        new_names=0,
        retired_keys=retired,
        renamed_keys=renamed,
    )
