"""Host lookup tables for encoding the running catalog and binding stored policies."""

from collections.abc import Sequence
from dataclasses import dataclass
from itertools import count

import numpy as np

from manabot.env.observation import ObservationSpace
from manabot.env.shared_effects import NUMBER_TOKEN_KINDS
from manabot.infra.config import ModelConfig
from manabot.policy.prepare import (
    Layout,
    RecordNamespace,
    Tables,
    object_ownership,
    record_key,
)
from manabot.semantic.learning import TOKEN_KINDS
from manabot.semantic.policy_catalog import bind_policy_catalog
import managym


@dataclass(frozen=True)
class _RecordTables:
    """Token-embedding rows of record ids: `names` by (namespace, value),
    `tokens` by (kind, value) over card tokens and appended ones, `numbers` by
    numeric token kind. `size` is the embedding's row count."""

    names: dict[tuple[int, int], int]
    tokens: dict[tuple[int, int], int]
    numbers: dict[int, int]
    size: int


def _record_tables(
    vocabulary: dict[tuple[int, int], int], *, decision_memory: bool
) -> _RecordTables:
    """Append runtime tokens and independent name rows after the card tokens.

    Record aliases share their program token's row, including granted and
    printed keywords.
    """
    tokens = dict(vocabulary)
    names: dict[tuple[int, int], int] = {}
    rows = count(len(vocabulary) + 1)  # Row zero is padding.

    def add_name(namespace: RecordNamespace, name: str, value: int, row: int) -> None:
        key = (int(namespace), value)
        if key in names:
            raise ValueError(f"record name {name!r} shares an id with another")
        names[key] = row

    for kind, _, value in managym.runtime_tokens():
        if (kind, value) not in tokens:
            tokens[kind, value] = next(rows)
    for space, name, value, kind, token in managym.record_vocabulary():
        if kind is None or token is None:
            row = next(rows)
        else:
            row = tokens[kind, token]
        add_name(RecordNamespace[space.upper()], name, value, row)
    if decision_memory:
        for name, value in managym.decision_memory_names():
            add_name(RecordNamespace.TOKEN, name, value, next(rows))
    numbers = {kind: next(rows) for kind in NUMBER_TOKEN_KINDS}
    return _RecordTables(names, tokens, numbers, next(rows))


def _sorted_keys(
    table: dict[tuple[int, int], int],
) -> tuple[np.ndarray, np.ndarray]:
    pairs = np.array(list(table), dtype=np.int64)
    keys = record_key(pairs[:, 0], pairs[:, 1])
    order = keys.argsort()
    return keys[order], np.asarray(list(table.values()))[order]


@dataclass(frozen=True)
class CatalogTables:
    buffers: dict[str, np.ndarray]
    vocabulary: tuple[tuple[int, int], ...]
    embedding_rows: int


def catalog_tables(
    pack_key: str, *, records: bool, decision_memory: bool, explicit_joins: bool = False
) -> CatalogTables:
    pack = bind_policy_catalog(pack_key)
    catalog = pack.catalog
    pairs = list(
        zip(map(int, catalog.token_kind), map(int, catalog.token_value), strict=True)
    )
    vocabulary = {pair: index + 1 for index, pair in enumerate(sorted(set(pairs)))}
    references = dict(
        zip(
            map(int, catalog.definition_ref_source_tokens),
            map(int, catalog.definition_ref_target_rows),
            strict=True,
        )
    )

    def definition_tokens(row: int, ancestors: tuple[int, ...] = ()) -> list[int]:
        start, stop = catalog.definition_offsets[row : row + 2]
        spans = [(int(start), int(stop))]
        for program in pack.program_rows(row):
            start, stop = catalog.program_offsets[program : program + 2]
            spans.append((int(start), int(stop)))
        tokens: list[int] = []
        for start, stop in spans:
            for offset in range(start, stop):
                tokens.append(vocabulary[pairs[offset]])
                # A referenced definition is inlined once per path. Meld
                # partners name each other, so a reference back to a definition
                # being written keeps only its reference token.
                target = references.get(offset)
                if target is not None and target not in (*ancestors, row):
                    tokens.extend(definition_tokens(target, (*ancestors, row)))
        return tokens

    # Structure, execution order, program boundaries and referenced token
    # definitions come from the checked catalog. Nothing is truncated.
    rows = [definition_tokens(row) for row in range(pack.definition_count)]
    width = max(map(len, rows))

    if explicit_joins:
        from managym._managym import _catalog_slices

        slices = sorted(_catalog_slices())
        slice_pairs = sorted({pair for _, tokens in slices for pair in tokens})
        for pair in slice_pairs:
            if pair not in vocabulary:
                vocabulary[pair] = len(vocabulary) + 1
        definition_ref = TOKEN_KINDS["definition_ref"]
        keys: list[list[int]] = []
        slice_rows: list[int] = []
        by_tokens: dict[tuple[int, ...], int] = {}
        for (definition, *coordinates), tokens in slices:
            row = pack.definition_row_by_card_def_id[definition]
            program: list[int] = []
            for kind, value in tokens:
                program.append(vocabulary[kind, value])
                if kind == definition_ref and value != row:
                    program.extend(rows[value])
            keys.append([row + 1, *coordinates])
            slice_rows.append(by_tokens.setdefault(tuple(program), len(by_tokens) + 1))
        slice_width = max(map(len, by_tokens), default=0)
        slice_buffers = {
            "slice_keys": np.asarray(keys, dtype=np.int64).reshape(-1, 5),
            "slice_rows": np.asarray(slice_rows, dtype=np.int64),
            "slice_tokens": np.asarray(
                [list(row) + [0] * (slice_width - len(row)) for row in by_tokens],
                dtype=np.int64,
            ).reshape(len(by_tokens), slice_width),
            "slice_lengths": np.asarray(list(map(len, by_tokens)), dtype=np.int64),
        }
    else:
        slice_buffers = {}

    tables = (
        _record_tables(vocabulary, decision_memory=decision_memory) if records else None
    )
    # Appended record rows follow the card tokens, whose rows are unchanged.
    buffers = {
        **slice_buffers,
        "tokens": np.asarray(
            [row + [0] * (width - len(row)) for row in rows], dtype=np.int64
        ),
        "lengths": np.asarray(list(map(len, rows)), dtype=np.int64),
    }
    lookup = np.full(max(pack.definition_row_by_card_def_id) + 2, -1, dtype=np.int64)
    lookup[0] = 0
    for definition, row in pack.definition_row_by_card_def_id.items():
        lookup[definition + 1] = row + 1
    buffers["definition_rows"] = lookup
    if tables is not None:
        for prefix, table in (
            ("record_name", tables.names),
            ("record_token", tables.tokens),
        ):
            buffers[f"{prefix}_keys"], buffers[f"{prefix}_rows"] = _sorted_keys(table)
        buffers["record_number_rows"] = np.asarray(
            [tables.numbers.get(kind, 0) for kind in range(max(tables.numbers) + 1)]
        )
    return CatalogTables(
        buffers,
        tuple(sorted(vocabulary)),
        tables.size if tables else len(vocabulary) + 1,
    )


def name_definitions(candidates: Sequence[managym.NameCandidate]) -> np.ndarray:
    """One-based definition joins for the unique public names. Zero denotes absence."""
    if not candidates or len({candidate.name for candidate in candidates}) != len(
        candidates
    ):
        raise ValueError("naming vocabulary must be nonempty and unique")
    return np.asarray(
        [0]
        + [
            candidate.definition + 1 if candidate.definition is not None else 0
            for candidate in candidates
        ],
        dtype=np.int64,
    )


def name_buffers(definitions: np.ndarray | None) -> dict[str, np.ndarray]:
    """Current naming joins for admission when the encoder learns no name rows."""
    names = name_definitions(managym.naming_catalog())
    buffers = {"name_candidates.definitions": names}
    if definitions is not None:
        buffers["name_candidates.program_rows"] = definitions[names]
    return buffers


@dataclass(frozen=True)
class PolicyBuffers:
    """Fresh lookup arrays before a backend registers them as model buffers."""

    catalog: CatalogTables | None
    definitions: np.ndarray
    program_rows: np.ndarray | None
    ownership: np.ndarray

    @property
    def token_rows(self) -> int:
        return self.catalog.embedding_rows if self.catalog is not None else 0

    def preparation_tables(self, layout: Layout) -> Tables:
        buffers = {
            "_is_agent_template": self.ownership,
            "name_candidates.definitions": self.definitions,
        }
        if self.catalog is not None:
            buffers.update(
                {
                    f"semantic_cards.{name}": value
                    for name, value in self.catalog.buffers.items()
                }
            )
        if self.program_rows is not None:
            buffers["name_candidates.program_rows"] = self.program_rows
        return Tables.from_buffers(buffers, layout)


def fresh_policy_tables(space: ObservationSpace, model: ModelConfig) -> PolicyBuffers:
    catalog = (
        catalog_tables(
            model.world,
            records=model.catalog_records(),
            explicit_joins=model.explicit_joins,
            decision_memory=bool(space.config.max_decision_records),
        )
        if model.world is not None
        else None
    )
    definitions = name_definitions(managym.naming_catalog())
    return PolicyBuffers(
        catalog,
        definitions,
        catalog.buffers["definition_rows"][definitions]
        if catalog is not None
        else None,
        object_ownership(
            space.config.max_cards_per_player, space.config.max_permanents_per_player
        )[None],
    )
