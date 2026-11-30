"""Optimize exact residual mass with a soft next-card auxiliary target."""

from collections.abc import Callable, Sequence
from dataclasses import dataclass
import math
import time
from typing import Literal

import numpy as np
import torch

from manabot.backends.torch.deck_completion import DeckCompleter
from manabot.belief.deck_belief import DeckAxis
from manabot.belief.deck_completion import completion_capacities


@dataclass(frozen=True, slots=True)
class DeckCompletionBatch:
    known: np.ndarray
    residual: np.ndarray
    capacities: np.ndarray

    def __len__(self) -> int:
        return len(self.known)


@dataclass(frozen=True, slots=True)
class DeckCompleterFit:
    step: int
    validation_nats: float
    seconds: float


def uniform_deck_examples(
    decks: np.ndarray,
    axis: DeckAxis,
) -> Callable[[np.random.Generator, int], DeckCompletionBatch]:
    """Draw training decks and uniformly reveal a prefix with a live residual."""
    shuffles = tuple(np.repeat(np.arange(decks.shape[1]), deck) for deck in decks)

    def sample(rng: np.random.Generator, count: int) -> DeckCompletionBatch:
        rows = rng.integers(len(decks), size=count)
        known = np.stack(
            [
                np.bincount(
                    rng.choice(
                        shuffles[i], size=rng.integers(len(shuffles[i])), replace=False
                    ),
                    minlength=decks.shape[1],
                )
                for i in rows
            ]
        )
        return completion_batch(axis, decks[rows], known)

    return sample


def completion_batch(
    axis: DeckAxis, decks: np.ndarray, known: np.ndarray
) -> DeckCompletionBatch:
    """Apply the format's copy budget to uniform main-deck prefixes."""
    taken = np.zeros((len(known), axis.width), dtype=np.int32)
    taken[:, axis.columns] = known
    residual = decks - known
    cap = max(axis.format.min_cards, int(decks.sum(1).max()))
    capacities = completion_capacities(axis, taken, residual.sum(1), cap)
    return DeckCompletionBatch(known, residual, capacities)


def tensor_batch(
    model: DeckCompleter, batch: DeckCompletionBatch
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    return (
        model.tensor_counts(batch.known),
        model.tensor_counts(batch.residual),
        model.tensor_counts(batch.capacities),
    )


@torch.inference_mode()
def validation_nats(
    model: DeckCompleter, examples: Sequence[DeckCompletionBatch]
) -> float:
    """Mean ordered-draw NLL; denominator is the number of unknown copies."""
    loss = 0.0
    cards = 0
    for batch in examples:
        known, residual, cap = tensor_batch(model, batch)
        log_mass, _ = model(known, residual, cap)
        remaining = residual.sum(1)
        log_orders = (remaining + 1).double().lgamma() - (
            residual + 1
        ).double().lgamma().sum(1)
        loss += float((log_orders - log_mass).sum())
        cards += int(remaining.sum())
    if cards == 0:
        raise ValueError("validation needs unknown deck copies")
    return loss / cards


def fit_deck_completer(
    model: DeckCompleter,
    examples: Callable[[np.random.Generator, int], DeckCompletionBatch],
    validation: Sequence[DeckCompletionBatch],
    *,
    encoder: Literal["scratch", "frozen"] = "scratch",
    steps: int = 1000,
    batch_size: int = 64,
    learning_rate: float = 0.001,
    weight_decay: float = 0.01,
    seed: int = 0,
    check: Callable[[int, float], None] | None = None,
) -> DeckCompleterFit:
    """Update model in place, restoring the parameters with lowest validation NLL.

    The frozen arm receives a model initialized with the already admitted
    encoder weights. Its embedding table is constant across training steps.
    """
    if steps < 1 or batch_size < 1:
        raise ValueError("deck completer fit needs a positive step and batch count")
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    model.train()
    frozen = encoder == "frozen"
    model.card_encoder.requires_grad_(not frozen)
    optimizer = torch.optim.AdamW(
        [parameter for parameter in model.parameters() if parameter.requires_grad],
        lr=learning_rate,
        weight_decay=weight_decay,
    )
    best: dict[str, torch.Tensor] = {}
    best_step = 0
    best_nats = math.inf
    validation_every = max(1, steps // 10)
    started = time.perf_counter()
    for step in range(1, steps + 1):
        if frozen and model.embedding_cache is None:
            with torch.no_grad():
                model.embedding_cache = model.embeddings()
        batch = examples(rng, batch_size)
        known, residual, cap = tensor_batch(model, batch)
        log_mass, next_logs = model(known, residual, cap, predict_next=True)
        assert next_logs is not None
        remaining = residual.sum(1)
        main_nll = -log_mass.sum() / remaining.sum().clamp_min(1)
        # Every nonempty residual gives one soft target, normalized by its copies.
        targets = residual / remaining[:, None].clamp_min(1)
        next_nll = -(targets * torch.where(residual > 0, next_logs, 0)).sum() / (
            remaining > 0
        ).sum().clamp_min(1)
        loss = main_nll + 0.1 * next_nll
        if not torch.isfinite(loss):
            raise ValueError("the deck completer cannot score a training example")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

        if step % validation_every == 0 or step == steps:
            nats = validation_nats(model.eval(), validation)
            if check is not None:
                check(step, nats)
            if nats < best_nats:
                best_nats = nats
                best_step = step
                best = {
                    name: param.detach().clone()
                    for name, param in model.named_parameters()
                }
            model.train()
    if not best:
        raise ValueError("the deck completer cannot score its validation examples")
    with torch.no_grad():
        for name, param in model.named_parameters():
            param.copy_(best[name])
    model.eval()
    return DeckCompleterFit(best_step, best_nats, time.perf_counter() - started)
