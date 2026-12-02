"""Join already prepared full-layout rows without repeating host preparation.

Flat object, frame, action, program, effect and decision-memory indexes are
rebased into the joined batch. Packed recurrent schedules are rebuilt from
their retained lengths; folded decision-memory trees are rejected. Catalog
programs are shared by rows of the same checkpoint.
"""

from dataclasses import fields, replace
from typing import Any, cast

import numpy as np

from manabot.policy.decision_memory import MemoryRows
from manabot.policy.prepare import (
    CatalogPrograms,
    EffectRoutes,
    FactPrograms,
    FactRoutes,
    FrameParents,
    Prepared,
    ProgramJoins,
    pack,
)


def _join_catalog_programs(
    programs: list[CatalogPrograms[np.ndarray] | None],
) -> CatalogPrograms[np.ndarray] | None:
    first = programs[0]
    if all(program is first for program in programs):
        return first
    if any(program is None for program in programs):
        raise ValueError("prepared catalog coverage differs")
    tokens: dict[int, np.ndarray] = {}
    for program in programs:
        assert program is not None
        start = 0
        for row, length in zip(program.rows, program.schedule.lengths, strict=True):
            end = start + length
            if int(row) not in tokens:
                tokens[int(row)] = program.tokens[program.schedule.unpack[start:end]]
            start = end
    rows = np.asarray(sorted(tokens), dtype=np.int64)
    sequences = [tokens[int(row)] for row in rows]
    schedule = pack([len(sequence) for sequence in sequences])
    flat = np.concatenate(sequences) if sequences else np.empty(0, dtype=np.int64)
    return CatalogPrograms(rows, flat[schedule.gather], schedule)


def concatenate(rows: list[Prepared[np.ndarray]]) -> Prepared[np.ndarray]:
    if not rows:
        raise ValueError("a prepared batch needs rows")
    first = rows[0]
    objects = first.validity.shape[1]
    frames = first.relation_features.shape[1]
    facts = first.facts.kinds.shape[1]
    shifted: list[Prepared[np.ndarray]] = []
    batch_offset = action_offset = frame_token_offset = 0
    for row in rows:
        if (
            row.batch < 1
            or row.binding != first.binding
            or row.validity.shape[1:] != first.validity.shape[1:]
            or row.relation_features.shape[1:] != first.relation_features.shape[1:]
            or row.facts.kinds.shape[1:] != first.facts.kinds.shape[1:]
            or row.legal.shape[1:] != first.legal.shape[1:]
            or row.packed_attention is not None
            or row.compact_attention is not None
            or row.facts.compact
            or row.attention_columns is not None
            or row.live_index is not None
            or row.bucket_needs is not None
            or row.guard is not None
        ):
            raise ValueError("batched inference requires one admitted full layout")
        shifted.append(
            replace(
                row,
                link_targets=tuple(
                    a + batch_offset * objects for a in row.link_targets
                ),
                relation_objects=tuple(
                    a + batch_offset * objects for a in row.relation_objects
                ),
                frame_indexes=row.frame_indexes + batch_offset * frames,
                relation_clause_tokens=None
                if row.relation_clause_tokens is None
                else np.where(
                    row.relation_clause_tokens > 0,
                    row.relation_clause_tokens + frame_token_offset,
                    0,
                ),
                frame_parents=tuple(
                    FrameParents(
                        level.parents + batch_offset * frames,
                        level.children + batch_offset * frames,
                    )
                    for level in row.frame_parents
                ),
                decision_frames=None
                if row.decision_frames is None
                else np.where(
                    row.decision_frames >= 0,
                    row.decision_frames + batch_offset * frames,
                    -1,
                ),
                action_frames=row.action_frames + batch_offset * frames,
                legal_batches=row.legal_batches + batch_offset,
                logit_positions=np.where(
                    row.legal, row.logit_positions + action_offset, 0
                ),
                focus=row.focus + batch_offset * objects,
                stack_targets=None
                if row.stack_targets is None
                else row.stack_targets + batch_offset * objects,
                facts=replace(
                    row.facts, targets=row.facts.targets + batch_offset * objects
                ),
                events=None
                if row.events is None
                else replace(
                    row.events, focus=row.events.focus + batch_offset * objects
                ),
            )
        )
        batch_offset += row.batch
        action_offset += len(row.legal_batches)
        if row.facts.programs is not None and row.facts.programs.joins is not None:
            frame_token_offset += len(row.facts.programs.joins.frame_facts)

    def join(values: list[Any]) -> Any:
        # All array leaves are NumPy; this local structural traversal preserves
        # the typed public Prepared tree and never interprets model inputs.
        value = values[0]
        if isinstance(value, np.ndarray):
            return np.concatenate(values, axis=0)
        if isinstance(value, tuple):
            return tuple(join([v[i] for v in values]) for i in range(len(value)))
        if value is None:
            if any(v is not None for v in values):
                raise ValueError("prepared optional layouts differ")
            return None
        return type(value)(
            **{
                f.name: join([getattr(v, f.name) for v in values])
                for f in fields(value)
            }
        )

    def rebuild(kind: type, values: list[Any], **joined: Any) -> Any:
        """Join every field of `kind` across `values`, except those given."""
        return kind(
            **{
                f.name: joined[f.name]
                if f.name in joined
                else join([getattr(v, f.name) for v in values])
                for f in fields(kind)
            }
        )

    program_rows: list[np.ndarray] = []
    numbers: list[np.ndarray] = []
    positions: list[np.ndarray] = []
    masks: list[np.ndarray] = []
    lengths: list[int] = []
    program_joins: list[ProgramJoins[np.ndarray]] = []
    batch_offset = token_offset = 0
    for row in rows:
        p = row.facts.programs
        size = row.batch * facts
        if p is not None:
            program_rows.append(p.rows + batch_offset * facts)
            numbers.append(p.numbers)
            positions.append(np.where(p.mask, p.positions + token_offset, 0))
            masks.append(p.mask)
            lengths.extend(p.schedule.lengths)
            if (joins := p.joins) is not None:
                program_joins.append(
                    replace(
                        joins,
                        frame_facts=joins.frame_facts + batch_offset * facts,
                        frames=joins.frames + batch_offset * frames,
                        reference_tokens=joins.reference_tokens + token_offset,
                        reference_objects=joins.reference_objects
                        + batch_offset * objects,
                    )
                )
            token_offset += len(p.rows)
        else:
            positions.append(np.zeros(size, np.int64))
            masks.append(np.zeros(size, bool))
        batch_offset += row.batch
    programs = (
        FactPrograms(
            rows=np.concatenate(program_rows),
            numbers=np.concatenate(numbers),
            positions=np.concatenate(positions),
            mask=np.concatenate(masks),
            schedule=pack(lengths),
            joins=rebuild(ProgramJoins, program_joins) if program_joins else None,
        )
        if program_rows
        else None
    )
    facts_joined = rebuild(
        FactRoutes, [row.facts for row in shifted], programs=programs, compact=False
    )
    frame_parents = tuple(
        rebuild(
            FrameParents,
            [
                row.frame_parents[depth]
                for row in shifted
                if depth < len(row.frame_parents)
            ],
        )
        for depth in range(max(len(row.frame_parents) for row in shifted))
    )
    decision_frames = (
        np.concatenate(
            [
                row.decision_frames
                if row.decision_frames is not None
                else np.full(row.batch, -1, np.int64)
                for row in shifted
            ]
        )
        if any(row.decision_frames is not None for row in shifted)
        else None
    )
    live_effects = [row.effects for row in rows if row.effects is not None]
    effects = None
    if live_effects:
        total = sum(len(e.numeric) for e in live_effects)
        effect_rows: list[EffectRoutes[np.ndarray]] = []
        lengths = []
        batch_offset = header_offset = detail_offset = 0
        for row in rows:
            e = row.effects
            if e is not None:
                local_headers = 3 * len(e.numeric)
                effect_rows.append(
                    replace(
                        e,
                        controller=e.controller + batch_offset * objects,
                        source_object=e.source_object + batch_offset * objects,
                        routes=e.routes + batch_offset * objects,
                        member_records=e.member_records + header_offset,
                        token_indexes=np.where(
                            e.token_indexes < local_headers,
                            e.token_indexes + 3 * header_offset,
                            e.token_indexes - local_headers + 3 * total + detail_offset,
                        ),
                    )
                )
                lengths.extend(e.schedule.lengths)
                header_offset += len(e.numeric)
                detail_offset += len(e.detail_rows)
            batch_offset += row.batch
        effects = rebuild(EffectRoutes, effect_rows, schedule=pack(lengths))
    memory_rows = [row.memory for row in rows]
    memory: MemoryRows[np.ndarray] | None = None
    if any(m is not None for m in memory_rows):
        if any(m is None for m in memory_rows):
            raise ValueError("prepared optional layouts differ")
        present = cast(list[MemoryRows[np.ndarray]], memory_rows)
        if any(m.fold is not None for m in present):
            raise ValueError("batched inference cannot join folded decision memory")
        shifted_memory: list[MemoryRows[np.ndarray]] = []
        batch_offset = record_offset = reference_offset = 0
        for row, m in zip(rows, present, strict=True):
            if len(m.lengths) != row.batch:
                raise ValueError("decision-memory lengths differ from batch size")
            shifted_memory.append(
                replace(
                    m,
                    detail_references=m.detail_references + reference_offset,
                    member_references=m.member_references + reference_offset,
                    member_groups=m.member_groups + record_offset * 3,
                    record_batches=m.record_batches + batch_offset,
                )
            )
            batch_offset += row.batch
            record_offset += len(m.numbers)
            reference_offset += len(m.reference_numbers)
        lengths = np.concatenate([m.lengths for m in present])
        nonempty = np.flatnonzero(lengths).astype(np.int64)
        memory = cast(
            MemoryRows[np.ndarray],
            rebuild(
                MemoryRows,
                shifted_memory,
                nonempty_batches=nonempty,
                schedule=pack(lengths[nonempty]),
                lengths=lengths,
                width=max(1, int(lengths.max(initial=0))),
                fold=None,
            ),
        )
    return cast(
        Prepared[np.ndarray],
        rebuild(
            Prepared,
            shifted,
            batch=sum(row.batch for row in rows),
            binding=first.binding,
            legal_support=all(row.legal_support for row in rows),
            frame_parents=frame_parents,
            decision_frames=decision_frames,
            programs=_join_catalog_programs([row.programs for row in rows]),
            slice_programs=_join_catalog_programs([row.slice_programs for row in rows]),
            facts=facts_joined,
            effects=effects,
            memory=memory,
        ),
    )
