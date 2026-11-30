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
    load_hand_predictor,
    save_hand_predictor,
)
from manabot.backends.torch.policy import ActorCritic
from manabot.backends.torch.runtime import preserve_rng
from manabot.backends.torch.state import capture_adam, restore_adam
from manabot.belief.deck_hypothesis import sample_random_prefixes
from manabot.belief.hand_prediction import HandBeliefTraining, HandConditions
from manabot.belief.hand_training import (
    HAND_WEIGHTS_FILE,
    HandTrainingData,
    ingest_games,
    open_hand_training,
    read_hand_training,
    save_hand_training,
)
from manabot.belief.hand_trajectories import HandTrajectoryRoot
from manabot.env.observation import ObservationSpace
from manabot.infra.config import ModelConfig
from manabot.policy.checkpoint import canonical_name
from manabot.policy.spans import ObservationSelection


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
    """Update predictor and optimizer in place. Return mean cross-entropy per draw."""
    if not roots or min(steps, batch_size, prefixes_per_row) < 1:
        raise ValueError("hand training needs roots and positive training sizes")
    device = device_of(model)
    model.train()
    losses = torch.zeros((), device=device)
    for _ in range(steps):
        sampled = [
            roots[i]
            for i in rng.choice(
                len(roots), size=min(batch_size, len(roots)), replace=False
            )
        ]
        rows = ObservationSelection.concatenate([root.observation for root in sampled])
        prepared = model.prepare(rows)
        labels = np.stack([root.target for root in sampled])
        row_idx, partial, unseen, _ = sample_random_prefixes(
            labels, rng, prefixes_per_row=prefixes_per_row
        )
        conditions = HandConditions.batch([root.conditions for root in sampled])
        counts = torch.as_tensor(
            conditions.features[row_idx], device=device, dtype=torch.float32
        )
        prefix = torch.as_tensor(partial, device=device, dtype=torch.float32)
        remaining = torch.as_tensor(unseen, device=device, dtype=torch.float32)
        indices = torch.as_tensor(row_idx, device=device)
        # Average the log score over every ground-truth next card conditional
        # on the sampled prefix. Gradients flow through both the viewer encoder
        # and the hand head, with no connection to any playing policy.
        optimizer.zero_grad(set_to_none=True)
        logp = model(prepared, counts, prefix, indices)
        safe_logp = torch.where(remaining > 0, logp, 0.0)
        loss = (-(remaining * safe_logp).sum(-1) / remaining.sum(-1)).mean()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        losses += loss.detach()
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
            ActorCritic(space, config.encoder_config(model)), data.cards
        ).to(device)
    optimizer = torch.optim.AdamW(
        (p for p in predictor.parameters() if p.requires_grad),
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
        model = load_hand_predictor(folder / HAND_WEIGHTS_FILE, data.fmt)
    encoder = trainer.model.encoder
    if (
        model.encoder.config != encoder.config
        or model.observation_space.config != encoder.observation_space.config
        or model.encoder.readings != encoder.readings
    ):
        raise ValueError("saved hand predictor encoder or readings differ")
    restore_adam(trainer.optimizer, optimized_parameters(trainer.model), adam)
    trainer.model.load_state_dict(model.state_dict(), strict=True)
    encoder.clear_cache()
    trainer.data = data
