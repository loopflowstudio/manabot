"""Fit the conditional hand predictor with a private MLX RNG and portable AdamW."""

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter
from typing import cast

import mlx.core as mx
import mlx.nn as nn
from mlx.optimizers import clip_grad_norm
from mlx.utils import tree_flatten
import numpy as np

from manabot.backends.mlx.checkpoint import canonical_groups
from manabot.backends.mlx.hand_prediction import (
    OpponentHandPredictor,
    assemble_hand_predictor,
    save_hand_predictor,
)
from manabot.backends.mlx.optimizer import Adam
from manabot.backends.mlx.policy import ObjectEncoder
from manabot.backends.mlx.runtime import Runtime, preserve_rng
from manabot.backends.mlx.state import capture_adam, restore_adam
from manabot.belief.hand_checkpoint import read_hand_checkpoint
from manabot.belief.hand_prediction import HandBeliefTraining
from manabot.belief.hand_training import (
    HAND_WEIGHTS_FILE,
    HandTrainingData,
    ingest_games,
    open_hand_training,
    read_hand_training,
    sample_training_batch,
    save_hand_training,
)
from manabot.belief.hand_trajectories import HandTrajectoryRoot
from manabot.env.observation import ObservationSpace
from manabot.infra.config import ModelConfig
from manabot.policy.prepare import Prepared


def hand_loss(
    model: OpponentHandPredictor,
    prepared: Prepared[np.ndarray],
    definition_ids: mx.array,
    counts: mx.array,
    partial: mx.array,
    unseen: mx.array,
    indices: mx.array,
    hidden_sizes: mx.array,
) -> mx.array:
    """Average next-card log scores across copies, weighted by full target size."""
    logp = model(prepared, definition_ids, counts, partial, indices)
    safe_logp = mx.where(unseen > 0, logp, 0.0)
    prefix_loss = -(unseen * safe_logp).sum(-1) / unseen.sum(-1)
    return (prefix_loss * hidden_sizes).sum() / hidden_sizes.sum()


def train_steps(
    model: OpponentHandPredictor,
    optimizer: Adam,
    roots: Sequence[HandTrajectoryRoot],
    rng: np.random.Generator,
    *,
    steps: int,
    batch_size: int = 16,
    prefixes_per_row: int = 2,
) -> float:
    """Update in place, leave the predictor in eval mode, and return mean CE per draw."""
    if not roots or min(steps, batch_size, prefixes_per_row) < 1:
        raise ValueError("hand training needs roots and positive training sizes")
    model.encoder.clear_cache()
    model.train()
    loss_and_grad = nn.value_and_grad(model, hand_loss)
    losses = []
    with mx.stream(model.encoder.inference_device):
        for _ in range(steps):
            batch = sample_training_batch(
                roots, rng, batch_size=batch_size, prefixes_per_row=prefixes_per_row
            )
            loss, gradients = loss_and_grad(
                model,
                model.prepare(batch.observation, batch.inputs.definition_ids),
                mx.array(batch.inputs.definition_ids),
                mx.array(batch.inputs.features, dtype=mx.float32),
                mx.array(batch.partial, dtype=mx.float32),
                mx.array(batch.unseen, dtype=mx.float32),
                mx.array(batch.row_indices),
                mx.array(batch.hidden_sizes),
            )
            clipped, _ = clip_grad_norm(gradients, 1.0)
            optimizer.update(model, clipped)
            mx.eval(model.trainable_parameters(), optimizer.state, loss)
            losses.append(loss.item())
    model.eval()
    return float(np.mean(losses))


@dataclass
class HandPredictionTrainer:
    data: HandTrainingData
    model: OpponentHandPredictor
    optimizer: Adam


def create_hand_prediction_trainer(
    config: HandBeliefTraining,
    space: ObservationSpace,
    model: ModelConfig,
    *,
    seed: int,
    device: str,
) -> HandPredictionTrainer:
    data = open_hand_training(config, space, seed=seed)
    with preserve_rng(), mx.stream(mx.cpu):
        mx.random.seed(seed + config.seed_offset)
        encoder = cast(
            ObjectEncoder,
            Runtime("float32").create_policy(
                space, config.encoder_config(model), object_encoder=True
            ),
        )
        encoder.to(device)
        predictor = OpponentHandPredictor(encoder)
        mx.eval(predictor.parameters())
    optimizer = Adam(config.learning_rate, eps=1e-8, weight_decay=config.weight_decay)
    return HandPredictionTrainer(data, predictor, optimizer)


def step_from_games(
    trainer: HandPredictionTrainer, games_dir: Path
) -> dict[str, float | int]:
    """Ingest completed games and update the predictor after its warmup."""
    started = perf_counter()
    data = trainer.data
    metrics: dict[str, float | int] = {**ingest_games(data, games_dir)}
    cfg = data.config
    if data.games_ingested >= cfg.warmup_games:
        with preserve_rng():
            mx.random.seed(int(data.rng.integers(2**63)))
            loss = train_steps(
                trainer.model,
                trainer.optimizer,
                data.buffer.roots,
                data.rng,
                steps=cfg.steps_per_update,
                batch_size=cfg.batch_size,
                prefixes_per_row=cfg.prefixes_per_row,
            )
        data.steps += cfg.steps_per_update
        metrics["hand_belief/loss"] = loss
    metrics["hand_belief/steps"] = data.steps
    metrics["time/hand_belief"] = perf_counter() - started
    return metrics


def checkpoint_groups(native: dict[str, mx.array]) -> dict[str, tuple[str, ...]]:
    # The checkpoint uses unprefixed encoder names, while the optimizer tree
    # wraps that policy under encoder. Map the leaves before packing QKV.
    paths = {name.removeprefix("encoder."): name for name in native}
    return {
        name: tuple(paths[leaf] for leaf in leaves)
        for name, leaves in canonical_groups(paths).items()
    }


def publish_checkpoint(trainer: HandPredictionTrainer, path: Path) -> None:
    if not path.exists():
        save_hand_predictor(trainer.model, path)


def save_trainer_state(trainer: HandPredictionTrainer, folder: Path) -> None:
    save_hand_predictor(trainer.model, folder / HAND_WEIGHTS_FILE)
    native = dict(tree_flatten(trainer.model.trainable_parameters()))
    adam = capture_adam(
        trainer.optimizer, native, checkpoint_groups(native), step=trainer.data.steps
    )
    save_hand_training(folder, trainer.data, adam)


def restore_trainer_state(trainer: HandPredictionTrainer, folder: Path) -> None:
    data, adam = read_hand_training(folder, trainer.data)
    encoder = trainer.model.encoder
    with preserve_rng():
        model = assemble_hand_predictor(
            read_hand_checkpoint(folder / HAND_WEIGHTS_FILE), device="cpu"
        )
    if (
        model.encoder.config != encoder.config
        or model.observation_space.config != encoder.observation_space.config
        or model.encoder.readings != encoder.readings
    ):
        raise ValueError("saved hand predictor encoder or readings differ")
    native = dict(tree_flatten(trainer.model.trainable_parameters()))
    restore_adam(trainer.optimizer, native, checkpoint_groups(native), adam)
    trainer.model.update(model.parameters())
    trainer.data = data
