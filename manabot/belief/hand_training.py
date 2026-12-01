"""Bounded journal replay and portable host/Adam state for hand co-training.

Each retained game owns its native rows. The archive stores one native batch
and one interned decision-memory archive per game so eviction releases both.
"""

from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass, field, replace
import json
from pathlib import Path
from time import perf_counter
from typing import Any, Protocol

import numpy as np
from pydantic import Field

from manabot.belief.deck_gameplay import JournalCursor
from manabot.belief.deck_hypothesis import sample_random_prefixes
from manabot.belief.hand_prediction import (
    HandBeliefTraining,
    HandConditions,
    HandInputs,
    hand_catalog,
    validate_target,
)
from manabot.belief.hand_trajectories import (
    HandTrajectory,
    HandTrajectoryRoot,
    extract_hand_trajectory,
)
from manabot.env.observation import ObservationSpace
from manabot.infra.files import atomic_output
from manabot.infra.identity import StrictModel
from manabot.policy.captured_observations import pack_observation, unpack_observation
from manabot.policy.checkpoint import read_safetensors, write_safetensors
from manabot.policy.spans import ObservationSelection
from manabot.training.state.optimizer import AdamState

HAND_WEIGHTS_FILE = "hand_belief.safetensors"
HAND_META_FILE = "hand_belief_meta.json"
HAND_OPTIMIZER_FILE = "hand_belief_optimizer.safetensors"
HAND_BUFFER_FILE = "hand_belief_buffer.npz"
HAND_CONTINUATION_FILES = (
    HAND_WEIGHTS_FILE,
    HAND_META_FILE,
    HAND_OPTIMIZER_FILE,
    HAND_BUFFER_FILE,
)


@dataclass
class HandTrainingData:
    config: HandBeliefTraining
    space: ObservationSpace
    rng: np.random.Generator
    buffer: deque[HandTrajectory]
    cursor: JournalCursor = field(default_factory=JournalCursor)
    steps: int = 0
    games_ingested: int = 0


@dataclass(frozen=True)
class HandTrainingBatch:
    observation: ObservationSelection
    row_indices: np.ndarray
    inputs: HandInputs  # one deck row per sampled root
    labels: np.ndarray  # [roots, cards] each root's hidden hand
    partial: np.ndarray  # [prefixes, cards] copies already drawn
    unseen: np.ndarray  # [prefixes, cards] remaining target copies
    hidden_sizes: np.ndarray  # [prefixes] original target sizes


class HandTrainingRecord(StrictModel):
    config: HandBeliefTraining
    cursor: JournalCursor
    rng: dict[str, Any]
    steps: int = Field(ge=0)
    games_ingested: int = Field(ge=0)


def sample_training_batch(
    roots: Sequence[HandTrajectoryRoot],
    rng: np.random.Generator,
    *,
    batch_size: int,
    prefixes_per_row: int,
    root_weights: np.ndarray | None = None,
) -> HandTrainingBatch:
    """Choose distinct decisions and expand their labels into random prefixes.

    `root_weights` ([roots], summing to one) sets each root's draw probability,
    for example to stratify by turn; omitted, roots are drawn uniformly.
    """
    eligible = len(roots) if root_weights is None else np.count_nonzero(root_weights)
    picks = rng.choice(
        len(roots), size=min(batch_size, eligible), replace=False, p=root_weights
    )
    sampled = [roots[i] for i in picks]
    rows = ObservationSelection.concatenate([root.observation for root in sampled])
    inputs = HandInputs.batch([root.conditions for root in sampled])
    labels = np.zeros(inputs.definition_ids.shape, dtype=np.int32)
    for row, root in zip(labels, sampled, strict=True):
        row[: root.target.size] = root.target
    row_indices, partial, unseen, hidden_sizes = sample_random_prefixes(
        labels, rng, prefixes_per_row=prefixes_per_row
    )
    return HandTrainingBatch(
        rows, row_indices, inputs, labels, partial, unseen, hidden_sizes
    )


def open_hand_training(
    config: HandBeliefTraining, space: ObservationSpace, *, seed: int
) -> HandTrainingData:
    return HandTrainingData(
        config,
        space,
        np.random.default_rng(seed + config.seed_offset),
        deque(maxlen=config.max_games_buffer),
    )


class HandTrainer(Protocol):
    data: HandTrainingData

    def fit(self, roots: Sequence[HandTrajectoryRoot], seed: int) -> float:
        """Fit the configured optimizer steps with a private framework RNG."""
        ...


def step_from_games(trainer: HandTrainer, games_dir: Path) -> dict[str, float | int]:
    """Retain journal targets and fit on the buffer once enough games have contributed."""
    data = trainer.data
    started = perf_counter()
    cursor, games = data.cursor.read_new_games(
        games_dir, max_games=data.config.max_games_per_update
    )
    ingested = 0
    overflows = 0
    for key, game, skip_trivial in games:
        trajectory = extract_hand_trajectory(
            game,
            data.space,
            game_key=key,
            skip_trivial=skip_trivial,
            rng=data.rng,
            roots_per_seat=data.config.roots_per_seat,
        )
        if trajectory is not None:
            overflows += trajectory.capacity_overflows
            if trajectory.roots:
                data.buffer.append(trajectory)
                ingested += 1
    data.cursor = cursor
    data.games_ingested += ingested
    metrics: dict[str, float | int] = {
        "hand_belief/games_ingested": data.games_ingested,
        "hand_belief/new_games": ingested,
        "hand_belief/buffer_games": len(data.buffer),
        "hand_belief/capacity_overflows": overflows,
    }
    if data.games_ingested >= data.config.warmup_games:
        roots = [root for game in data.buffer for root in game.roots]
        metrics["hand_belief/loss"] = trainer.fit(roots, int(data.rng.integers(2**63)))
        data.steps += data.config.steps_per_update
    metrics["hand_belief/steps"] = data.steps
    metrics["time/hand_belief"] = perf_counter() - started
    return metrics


def save_hand_buffer(buffer: deque[HandTrajectory], path: Path) -> None:
    arrays = {"games": np.array([game.game_key for game in buffer], dtype=str)}
    for i, game in enumerate(buffer):
        prefix = f"{i}/"
        rows = ObservationSelection.concatenate(
            [root.observation for root in game.roots]
        )
        arrays.update(
            {prefix + name: value for name, value in pack_observation(rows).items()}
        )
        arrays[prefix + "positions"] = np.array(
            [(root.decision_index, root.turn) for root in game.roots], dtype=np.int64
        )
        arrays[prefix + "overflows"] = np.array(game.capacity_overflows, dtype=np.int64)
        keys = sorted({key for root in game.roots for key in root.conditions.keys})
        columns = {key: j for j, key in enumerate(keys)}
        arrays[prefix + "keys"] = np.array(keys, dtype=str)
        arrays[prefix + "offsets"] = np.cumsum(
            [0, *(len(root.conditions.keys) for root in game.roots)], dtype=np.int64
        )
        arrays[prefix + "columns"] = np.array(
            [columns[key] for root in game.roots for key in root.conditions.keys],
            dtype=np.int32,
        )
        arrays[prefix + "counts"] = np.concatenate(
            [
                np.column_stack((root.conditions.counts, root.target))
                for root in game.roots
            ]
        )
    with atomic_output(path) as output:
        np.savez_compressed(output, **arrays)


def load_hand_buffer(path: Path, data: HandTrainingData) -> deque[HandTrajectory]:
    buffer: deque[HandTrajectory] = deque(maxlen=data.config.max_games_buffer)
    with np.load(path, allow_pickle=False) as archive:
        keys = archive["games"]
        catalog = hand_catalog().by_key
        if (
            keys.dtype.kind != "U"
            or keys.ndim != 1
            or len(keys) > data.config.max_games_buffer
            or len(set(keys)) != len(keys)
        ):
            raise ValueError("invalid hand buffer game keys")
        by_game: dict[str, list[str]] = {}
        for name in archive.files:
            by_game.setdefault(name.partition("/")[0], []).append(name)
        for i, key in enumerate(keys):
            prefix = f"{i}/"
            arrays = {
                name.removeprefix(prefix): archive[name] for name in by_game[str(i)]
            }
            counts = arrays.pop("counts")
            card_keys = arrays.pop("keys")
            offsets = arrays.pop("offsets")
            columns = arrays.pop("columns")
            positions = arrays.pop("positions")
            overflows = arrays.pop("overflows")
            rows = unpack_observation(arrays, data.space)
            n = len(rows.coordinates)
            if (
                not 0 < n <= 2 * data.config.roots_per_seat
                or positions.dtype != np.int64
                or positions.shape != (n, 2)
                or (positions < 0).any()
                or overflows.dtype != np.int64
                or overflows.shape != ()
                or overflows.item() < 0
                or counts.dtype != np.int32
                or columns.dtype != np.int32
                or columns.ndim != 1
                or counts.shape != (len(columns), 5)
                or offsets.dtype != np.int64
                or offsets.shape != (n + 1,)
                or offsets[0] != 0
                or offsets[-1] != len(columns)
                or (np.diff(offsets) <= 0).any()
                or card_keys.dtype.kind != "U"
                or card_keys.ndim != 1
                or card_keys.tolist() != sorted(set(card_keys.tolist()))
                or any(key not in catalog for key in card_keys)
                or (columns < 0).any()
                or (columns >= len(card_keys)).any()
                or (counts < 0).any()
                or (rows.memory is not None)
                != bool(data.space.config.max_decision_records)
            ):
                raise ValueError(f"invalid archived hand roots for game {key}")
            roots: list[HandTrajectoryRoot] = []
            for j, (start, stop) in enumerate(
                zip(offsets[:-1], offsets[1:], strict=True)
            ):
                card_columns = columns[start:stop]
                if (np.diff(card_columns) <= 0).any():
                    raise ValueError(f"invalid archived hand card axis for game {key}")
                target = counts[start:stop, 4]
                conditions = HandConditions(
                    tuple(card_keys[card_columns].tolist()),
                    counts[start:stop, :4],
                    int(target.sum()),
                )
                validate_target(conditions.available, target)
                if not conditions.hidden_size:
                    raise ValueError(f"empty archived hand target for game {key}")
                decision, turn = positions[j]
                roots.append(
                    HandTrajectoryRoot(
                        int(decision),
                        int(turn),
                        rows.select(slice(j, j + 1)),
                        conditions,
                        target,
                    )
                )
            buffer.append(HandTrajectory(str(key), tuple(roots), int(overflows.item())))
    return buffer


def save_hand_training(folder: Path, data: HandTrainingData, adam: AdamState) -> None:
    record = HandTrainingRecord(
        config=data.config,
        cursor=data.cursor,
        rng=data.rng.bit_generator.state,
        steps=data.steps,
        games_ingested=data.games_ingested,
    )
    (folder / HAND_META_FILE).write_text(record.model_dump_json(), encoding="utf-8")
    arrays = {"step": np.array(adam.step, dtype=np.int64)}
    arrays.update({f"exp_avg/{name}": value for name, value in adam.exp_avg.items()})
    arrays.update(
        {f"exp_avg_sq/{name}": value for name, value in adam.exp_avg_sq.items()}
    )
    write_safetensors(
        folder / HAND_OPTIMIZER_FILE,
        arrays,
        {"param_steps": json.dumps(adam.param_steps)},
    )
    save_hand_buffer(data.buffer, folder / HAND_BUFFER_FILE)


def read_hand_training(
    folder: Path, data: HandTrainingData
) -> tuple[HandTrainingData, AdamState]:
    record = HandTrainingRecord.model_validate_json(
        (folder / HAND_META_FILE).read_bytes()
    )
    if record.config != data.config:
        raise ValueError("saved hand training settings differ")
    rng = np.random.default_rng(0)
    rng.bit_generator.state = record.rng
    arrays, metadata = read_safetensors(folder / HAND_OPTIMIZER_FILE)
    step = arrays.pop("step")
    steps = json.loads(metadata["param_steps"])
    if (
        step.dtype != np.int64
        or step.shape != ()
        or step.item() != record.steps
        or not isinstance(steps, dict)
        or any(not name.startswith(("exp_avg/", "exp_avg_sq/")) for name in arrays)
    ):
        raise ValueError("invalid hand optimizer state")
    adam = AdamState(
        record.steps,
        steps,
        {
            name.split("/", 1)[1]: value
            for name, value in arrays.items()
            if name.startswith("exp_avg/")
        },
        {
            name.split("/", 1)[1]: value
            for name, value in arrays.items()
            if name.startswith("exp_avg_sq/")
        },
    )
    buffer = load_hand_buffer(folder / HAND_BUFFER_FILE, data)
    if len(buffer) != min(record.games_ingested, data.config.max_games_buffer):
        raise ValueError("hand buffer game count differs from saved ingestion count")
    return replace(
        data,
        rng=rng,
        buffer=buffer,
        cursor=record.cursor,
        steps=record.steps,
        games_ingested=record.games_ingested,
    ), adam
