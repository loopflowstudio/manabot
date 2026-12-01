"""Decoupled MLX live-gameplay and stream trainer for `OpponentDeckHypothesizer`.

Mirrors `manabot.backends.torch.deck_hypothesis_fit` with portable cross-backend
continuation files (`deck_belief.safetensors`, `deck_belief_meta.json`,
`deck_belief_optimizer.safetensors`, `deck_belief_buffer.npz`) and isolated MLX
RNG (`preserve_rng`) so RL policy weights remain bit-identical when enabled.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import json
from pathlib import Path
from time import perf_counter

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from mlx.utils import tree_flatten, tree_unflatten
import numpy as np

from manabot.backends.mlx import arrays
from manabot.backends.mlx.deck_hypothesis import (
    OpponentDeckHypothesizer,
    load_deck_hypothesizer,
    mlx_to_canonical_name,
    save_deck_hypothesizer,
)
from manabot.backends.mlx.runtime import preserve_rng
from manabot.belief.deck_belief import Format, FormatCards, format_cards
from manabot.belief.deck_gameplay import (
    DeckGameplayContext,
    GameTrajectory,
    JournalCursor,
    extract_game_trajectory,
)
from manabot.belief.deck_hypothesis import (
    BELIEF_BUFFER_FILE,
    BELIEF_META_FILE,
    BELIEF_OPTIMIZER_FILE,
    BELIEF_WEIGHTS_FILE,
    DeckBeliefTraining,
    DeckHypothesisBuffer,
    load_buffer_npz,
    sample_random_prefixes,
    save_buffer_npz,
)
from manabot.infra.files import atomic_output
from manabot.policy.checkpoint import decode_safetensors, encode_safetensors


def rao_blackwell_loss(
    model: OpponentDeckHypothesizer,
    revealed: mx.array,
    sampled: mx.array,
    unseen: mx.array,
    capacities: mx.array,
    r_weight: mx.array,
    *,
    gameplay: Sequence[DeckGameplayContext | None] | None = None,
    freq_weight: float = 0.05,
) -> tuple[mx.array, mx.array, mx.array]:
    """Compute exact Rao-Blackwellized multi-card loss + semantic frequency loss."""
    tables = model.card_tables()
    ctx_vec = model.encode_gameplay(gameplay, revealed.shape[0], tables[0])
    rem = mx.maximum(mx.sum(unseen, axis=-1), mx.array(1.0, dtype=unseen.dtype))
    logits = model.forward_logits(
        revealed, sampled, rem, capacities, gameplay_vec=ctx_vec, tables=tables
    )
    log_probs = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
    safe_lp = mx.where(unseen > 0, log_probs, mx.array(0.0, dtype=log_probs.dtype))
    target = unseen / rem[:, None]
    per_row = -mx.sum(target * safe_lp, axis=-1)
    deck_loss = mx.sum(per_row * r_weight) / mx.maximum(
        mx.sum(r_weight), mx.array(1.0, dtype=r_weight.dtype)
    )

    sem_freq_logp = tables[4]
    emp = model.empirical_distribution().astype(sem_freq_logp.dtype)
    freq_loss = -mx.sum(emp * sem_freq_logp)
    return deck_loss + freq_weight * freq_loss, deck_loss, freq_loss


@dataclass
class DeckHypothesisTrainer:
    """Self-contained MLX learner state for co-training `OpponentDeckHypothesizer`."""

    config: DeckBeliefTraining
    fmt: Format
    cards: FormatCards
    model: OpponentDeckHypothesizer
    optimizer: optim.AdamW
    buffer: DeckHypothesisBuffer
    cursor: JournalCursor
    rng: np.random.Generator
    seed: int
    device: str
    steps: int = 0
    games_ingested: int = 0
    last_loss: float = 0.0


def create_deck_hypothesis_trainer(
    config: DeckBeliefTraining,
    *,
    seed: int,
    device: str = "mps",
    fmt: Format | None = None,
) -> DeckHypothesisTrainer:
    resolved_fmt = config.build_format() if fmt is None else fmt
    cards = format_cards(resolved_fmt)
    private_seed = int(seed + config.seed_offset)
    rng = np.random.default_rng(private_seed)

    with preserve_rng(), mx.stream(arrays.mlx_device(device)):
        mx.random.seed(private_seed)
        model = OpponentDeckHypothesizer(
            resolved_fmt,
            sem_dim=config.sem_dim,
            card_dim=config.card_dim,
            hidden_dim=config.hidden_dim,
            context_dim=config.context_dim,
            dropout=config.dropout,
            card_dropout=config.card_dropout,
            context_dropout=config.context_dropout,
        )
        mx.eval(model.parameters())

    optimizer = optim.AdamW(
        learning_rate=config.learning_rate,
        weight_decay=config.weight_decay,
    )
    return DeckHypothesisTrainer(
        config=config,
        fmt=resolved_fmt,
        cards=cards,
        model=model,
        optimizer=optimizer,
        buffer=DeckHypothesisBuffer(max_games=config.max_games_buffer),
        cursor=JournalCursor(),
        rng=rng,
        seed=private_seed,
        device=device,
    )


def ingest_trajectories(
    trainer: DeckHypothesisTrainer,
    trajectories: Sequence[GameTrajectory],
) -> int:
    decks_to_record: list[np.ndarray] = []
    added = 0
    for traj in trajectories:
        trainer.buffer.append(traj)
        decks_to_record.append(traj.seat_decks[0])
        decks_to_record.append(traj.seat_decks[1])
        added += 1
    if decks_to_record:
        trainer.model.record_decks(np.stack(decks_to_record))
        trainer.games_ingested += added
    return added


def ingest_from_directory(
    trainer: DeckHypothesisTrainer,
    games_dir: Path,
    *,
    max_games: int | None = None,
) -> int:
    limit = trainer.config.max_games_per_update if max_games is None else max_games
    next_cursor, raw_games = trainer.cursor.read_new_games(games_dir, max_games=limit)
    trajectories: list[GameTrajectory] = []
    for game_key, game_inputs, skip_trivial in raw_games:
        traj = extract_game_trajectory(
            game_inputs,
            trainer.cards,
            game_key=game_key,
            roots_per_seat=trainer.config.roots_per_seat,
            skip_trivial=skip_trivial,
            rng=trainer.rng,
        )
        if traj is not None:
            trajectories.append(traj)
    trainer.cursor = next_cursor
    return ingest_trajectories(trainer, trajectories)


def _clip_grad_norm(gradients: dict[str, object], max_norm: float) -> dict[str, object]:
    flat = tree_flatten(gradients)
    sq_sum = sum((mx.sum(g.astype(mx.float32) ** 2) for _, g in flat), mx.array(0.0))
    total_norm = mx.sqrt(sq_sum)
    scale = mx.minimum(mx.array(1.0), mx.array(max_norm) / (total_norm + 1e-6))
    return tree_unflatten([(k, g * scale.astype(g.dtype)) for k, g in flat])


def train_steps(
    trainer: DeckHypothesisTrainer,
    *,
    steps: int | None = None,
) -> dict[str, float]:
    n_steps = trainer.config.steps_per_update if steps is None else steps
    if n_steps <= 0 or trainer.buffer.num_games == 0:
        return {}
    cfg = trainer.config
    deck_losses: list[float] = []
    freq_losses: list[float] = []

    def objective(
        model: OpponentDeckHypothesizer,
        rev_a: mx.array,
        samp_a: mx.array,
        unseen_a: mx.array,
        cap_a: mx.array,
        r_weight: mx.array,
        ctx_expanded: list[DeckGameplayContext | None],
    ) -> tuple[mx.array, tuple[mx.array, mx.array]]:
        total_l, d_l, f_l = rao_blackwell_loss(
            model, rev_a, samp_a, unseen_a, cap_a, r_weight, gameplay=ctx_expanded
        )
        return total_l, (d_l, f_l)

    loss_and_grad = nn.value_and_grad(trainer.model, objective)
    trainer.model.train()
    trainer.model.clear_caches()
    with preserve_rng(), mx.stream(arrays.mlx_device(trainer.device)):
        mx.random.seed(int(trainer.rng.integers(2**31 - 1)))
        for _ in range(n_steps):
            known_np, res_np, cap_np, ctx_rows = trainer.buffer.sample_batch(
                trainer.cards,
                trainer.rng,
                batch_size=cfg.batch_size,
                trajectory_fraction=cfg.trajectory_fraction,
            )
            row_idx, s_np, u_np, r_orig_np = sample_random_prefixes(
                res_np, trainer.rng, prefixes_per_row=cfg.prefixes_per_row
            )
            rev_a = mx.array(known_np[row_idx].astype(np.float32))
            samp_a = mx.array(s_np.astype(np.float32))
            unseen_a = mx.array(u_np.astype(np.float32))
            cap_a = mx.array((cap_np[row_idx] - s_np).astype(np.float32))
            r_weight = mx.array(r_orig_np, dtype=mx.float32)
            ctx_expanded = [ctx_rows[int(i)] for i in row_idx]

            (_, (d_loss, f_loss)), grads = loss_and_grad(
                trainer.model, rev_a, samp_a, unseen_a, cap_a, r_weight, ctx_expanded
            )
            clipped = _clip_grad_norm(grads, 2.0)
            trainer.optimizer.update(trainer.model, clipped)
            mx.eval(trainer.model.parameters(), trainer.optimizer.state, d_loss, f_loss)

            trainer.steps += 1
            deck_losses.append(float(d_loss.item()))
            freq_losses.append(float(f_loss.item()))

    trainer.model.eval()
    trainer.model.clear_caches()
    mean_deck = float(np.mean(deck_losses))
    mean_freq = float(np.mean(freq_losses))
    trainer.last_loss = mean_deck
    return {
        "deck_belief/loss": mean_deck,
        "deck_belief/freq_loss": mean_freq,
    }


def step_from_games(
    trainer: DeckHypothesisTrainer,
    games_dir: Path,
) -> dict[str, float | int]:
    started = perf_counter()
    ingested = ingest_from_directory(trainer, games_dir)
    metrics: dict[str, float | int] = {
        "deck_belief/games_ingested_step": ingested,
        "deck_belief/games_ingested": trainer.games_ingested,
        "deck_belief/buffer_games": trainer.buffer.num_games,
        "deck_belief/buffer_roots": trainer.buffer.num_roots,
        "deck_belief/steps": trainer.steps,
    }
    if trainer.games_ingested >= trainer.config.warmup_games:
        metrics.update(train_steps(trainer))
        metrics["deck_belief/steps"] = trainer.steps
    metrics["time/deck_belief"] = perf_counter() - started
    return metrics


def publish_checkpoint(
    trainer: DeckHypothesisTrainer,
    path: Path,
    *,
    fit_metrics: dict[str, float] | None = None,
) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    extra = {
        "steps": float(trainer.steps),
        "games_ingested": float(trainer.games_ingested),
        "last_loss": float(trainer.last_loss),
        **(fit_metrics or {}),
    }
    save_deck_hypothesizer(
        trainer.model,
        path,
        seen_games=trainer.games_ingested,
        seed=trainer.seed,
        fit_metrics=extra,
    )
    return path


def save_trainer_state(trainer: DeckHypothesisTrainer, folder: Path) -> None:
    """Export portable cross-backend continuation state into an Etude folder."""
    save_deck_hypothesizer(
        trainer.model,
        folder / BELIEF_WEIGHTS_FILE,
        seen_games=trainer.games_ingested,
        seed=trainer.seed,
    )
    meta = {
        "steps": trainer.steps,
        "games_ingested": trainer.games_ingested,
        "last_loss": trainer.last_loss,
        "cursor": trainer.cursor.model_dump(mode="json"),
        "rng": trainer.rng.bit_generator.state,
    }
    with atomic_output(folder / BELIEF_META_FILE) as handle:
        handle.write(json.dumps(meta, sort_keys=True).encode("utf-8"))

    # Portable AdamW moments keyed by canonical parameter name.
    opt_arrays: dict[str, np.ndarray] = {
        "step": np.asarray([trainer.steps], dtype=np.int64)
    }
    for key, value in tree_flatten(trainer.optimizer.state):
        if key.endswith(".m"):
            canonical = mlx_to_canonical_name(key[:-2])
            opt_arrays[f"m.{canonical}"] = np.asarray(
                arrays.to_numpy(value), dtype=np.float32, order="C"
            )
        elif key.endswith(".v"):
            canonical = mlx_to_canonical_name(key[:-2])
            opt_arrays[f"v.{canonical}"] = np.asarray(
                arrays.to_numpy(value), dtype=np.float32, order="C"
            )
    with atomic_output(folder / BELIEF_OPTIMIZER_FILE) as handle:
        handle.write(encode_safetensors(opt_arrays, {"optimizer": "adamw-v1"}))

    save_buffer_npz(
        trainer.buffer, trainer.model.num_cards, folder / BELIEF_BUFFER_FILE
    )


def restore_trainer_state(trainer: DeckHypothesisTrainer, folder: Path) -> None:
    """Restore portable cross-backend continuation state from an Etude folder."""
    weights_path = folder / BELIEF_WEIGHTS_FILE
    meta_path = folder / BELIEF_META_FILE
    opt_path = folder / BELIEF_OPTIMIZER_FILE
    buf_path = folder / BELIEF_BUFFER_FILE
    if not all(p.is_file() for p in (weights_path, meta_path, opt_path, buf_path)):
        raise ValueError("incomplete deck belief continuation state")

    restored_model = load_deck_hypothesizer(
        weights_path, trainer.fmt, device=trainer.device
    )
    trainer.model.update(restored_model.parameters())
    trainer.model._seen_copies = restored_model._seen_copies.copy()
    trainer.model._seen_decks_with_card = restored_model._seen_decks_with_card.copy()
    trainer.model._seen_total_copies = restored_model._seen_total_copies
    trainer.model._seen_total_decks = restored_model._seen_total_decks
    trainer.model.clear_caches()

    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    trainer.steps = int(meta["steps"])
    trainer.games_ingested = int(meta["games_ingested"])
    trainer.last_loss = float(meta["last_loss"])
    trainer.cursor = JournalCursor.model_validate(meta["cursor"])
    trainer.rng.bit_generator.state = meta["rng"]

    opt_arrays, _ = decode_safetensors(opt_path.read_bytes())
    step_val = int(opt_arrays["step"][0])
    # Rebuild MLX AdamW state dictionary cleanly.
    if step_val > 0:
        state_items: list[tuple[str, mx.array]] = [
            ("step", mx.array(step_val, dtype=mx.uint64)),
            (
                "learning_rate",
                mx.array(trainer.config.learning_rate, dtype=mx.float32),
            ),
        ]
        for mlx_name, current in tree_flatten(trainer.model.parameters()):
            canonical = mlx_to_canonical_name(mlx_name)
            m_arr = opt_arrays.get(f"m.{canonical}")
            v_arr = opt_arrays.get(f"v.{canonical}")
            if m_arr is not None and v_arr is not None:
                state_items.append(
                    (f"{mlx_name}.m", mx.array(m_arr, dtype=current.dtype))
                )
                state_items.append(
                    (f"{mlx_name}.v", mx.array(v_arr, dtype=current.dtype))
                )
            else:
                state_items.append((f"{mlx_name}.m", mx.zeros_like(current)))
                state_items.append((f"{mlx_name}.v", mx.zeros_like(current)))
        trainer.optimizer.state = tree_unflatten(state_items)
        mx.eval(trainer.model.parameters(), trainer.optimizer.state)
    else:
        trainer.optimizer.state = {}
        mx.eval(trainer.model.parameters())

    trainer.buffer = load_buffer_npz(
        buf_path, max_games=trainer.config.max_games_buffer
    )
