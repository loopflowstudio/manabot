"""Fit the hand predictor offline or after self-play's independent policy update."""

from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from manabot.backends.torch.arrays import device_of
from manabot.backends.torch.hand_prediction import (
    OpponentHandPredictor,
    assemble_hand_predictor,
    save_hand_predictor,
)
from manabot.backends.torch.policy import ObjectEncoder
from manabot.backends.torch.runtime import preserve_rng
from manabot.backends.torch.state import capture_adam, restore_adam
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
from manabot.policy.checkpoint import canonical_name


def train_steps(
    model: OpponentHandPredictor,
    optimizer: torch.optim.Optimizer,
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
    device = device_of(model)
    model.encoder.clear_cache()
    model.train()
    losses = torch.zeros((), device=device)
    for _ in range(steps):
        batch = sample_training_batch(
            roots, rng, batch_size=batch_size, prefixes_per_row=prefixes_per_row
        )
        prepared = model.prepare(batch.observation, batch.inputs.definition_ids)
        definition_ids = torch.as_tensor(batch.inputs.definition_ids, device=device)
        counts = torch.as_tensor(
            batch.inputs.features, device=device, dtype=torch.float32
        )
        prefix = torch.as_tensor(batch.partial, device=device, dtype=torch.float32)
        remaining = torch.as_tensor(batch.unseen, device=device, dtype=torch.float32)
        indices = torch.as_tensor(batch.row_indices, device=device)
        hidden_sizes = torch.as_tensor(batch.hidden_sizes, device=device)
        # Average the log score over every ground-truth next card conditional
        # on the sampled prefix, then weight each prefix by the full target
        # size to give each hidden hand card equal weight. Gradients flow
        # through the viewer encoder and the hand head.
        optimizer.zero_grad(set_to_none=True)
        logp = model(prepared, definition_ids, counts, prefix, indices)
        safe_logp = torch.where(remaining > 0, logp, 0.0)
        prefix_loss = -(remaining * safe_logp).sum(-1) / remaining.sum(-1)
        loss = (prefix_loss * hidden_sizes).sum() / hidden_sizes.sum()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        losses += loss.detach()
    model.eval()
    return float(losses.item()) / steps


@dataclass
class HandPredictionTrainer:
    data: HandTrainingData
    model: OpponentHandPredictor
    optimizer: torch.optim.AdamW


@contextmanager
def private_rng(device: str, seed: int) -> Iterator[None]:
    with preserve_rng(device):
        torch.random.default_generator.manual_seed(seed)
        if device == "mps":
            torch.mps.manual_seed(seed)
        elif device == "cuda":
            torch.cuda.manual_seed(seed)
        yield


def create_hand_prediction_trainer(
    config: HandBeliefTraining,
    space: ObservationSpace,
    model: ModelConfig,
    *,
    seed: int,
    device: str,
) -> HandPredictionTrainer:
    data = open_hand_training(config, space, seed=seed)
    with private_rng("cpu", seed + config.seed_offset):
        predictor = OpponentHandPredictor(
            ObjectEncoder(space, config.encoder_config(model))
        ).to(device)
    optimizer = torch.optim.AdamW(
        predictor.parameters(),
        lr=config.learning_rate,
        weight_decay=config.weight_decay,
    )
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
        with private_rng(device_of(trainer.model).type, int(data.rng.integers(2**63))):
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


def optimized_parameters(model: OpponentHandPredictor) -> dict[str, torch.Tensor]:
    return {
        canonical_name(name.removeprefix("encoder.")): param
        for name, param in model.named_parameters()
        if param.requires_grad
    }


def publish_checkpoint(trainer: HandPredictionTrainer, path: Path) -> None:
    if not path.exists():
        save_hand_predictor(trainer.model, path)


def save_trainer_state(trainer: HandPredictionTrainer, folder: Path) -> None:
    save_hand_predictor(trainer.model, folder / HAND_WEIGHTS_FILE)
    adam = capture_adam(
        trainer.optimizer, optimized_parameters(trainer.model), step=trainer.data.steps
    )
    save_hand_training(folder, trainer.data, adam)


def restore_trainer_state(trainer: HandPredictionTrainer, folder: Path) -> None:
    data, adam = read_hand_training(folder, trainer.data)
    with preserve_rng("cpu"):
        model = assemble_hand_predictor(
            read_hand_checkpoint(folder / HAND_WEIGHTS_FILE)
        )
    encoder = trainer.model.encoder
    if (
        model.encoder.config != encoder.config
        or model.observation_space.config != encoder.observation_space.config
        or model.encoder.readings != encoder.readings
    ):
        raise ValueError("saved hand predictor encoder or readings differ")
    restore_adam(trainer.optimizer, optimized_parameters(trainer.model), adam)
    trainer.model.load_state_dict(model.state_dict(), strict=True)
    trainer.data = data
