"""Decoupled live-gameplay and stream trainer for `OpponentDeckHypothesizer`.

Consumes completed closed-decklist games from `games/*.jsonl` (or pre-extracted
`GameTrajectory` streams), updates online empirical `CardFrequency` statistics,
maintains a bounded game-indexed replay buffer, and trains the hypothesizer with
Rao-Blackwellized random-order cross-entropy using its own optimizer and RNG.

Every Torch random draw runs inside a forked RNG seeded from the trainer's private
NumPy generator, so policy weights, EMA, and RL sampling remain bit-identical when
deck-belief co-training is enabled inside `self_play.step`.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass, field
import json
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np
import torch
from torch import Tensor, nn
from torch.nn import functional as F

from manabot.backends.torch import arrays
from manabot.backends.torch.deck_hypothesis import (
    OpponentDeckHypothesizer,
    load_deck_hypothesizer,
    save_deck_hypothesizer,
)
from manabot.belief.deck_belief import (
    Format,
    FormatCards,
    completion_capacities,
    format_cards,
)
from manabot.belief.deck_gameplay import (
    DeckGameplayContext,
    GameTrajectory,
    JournalCursor,
    extract_game_trajectory,
)
from manabot.belief.deck_hypothesis import DeckBeliefTraining
from manabot.infra.files import atomic_output

BELIEF_STATE_FILE = "deck_belief_state.pt"
BELIEF_META_FILE = "deck_belief_meta.json"
BELIEF_WEIGHTS_FILE = "deck_belief.safetensors"


def sample_random_prefixes(
    residuals: np.ndarray,
    rng: np.random.Generator,
    *,
    prefixes_per_row: int = 2,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Draw `prefixes_per_row` uniform random partial draws `S subset r` per row.

    Returns `(row_idx, sampled S, unseen U, original R)` with `S + U = r` and `|U| >= 1`.
    """
    n, num_cards = residuals.shape
    total_out = n * prefixes_per_row
    row_idx = np.repeat(np.arange(n, dtype=np.int64), prefixes_per_row)
    sampled = np.zeros((total_out, num_cards), dtype=np.int32)
    unseen = np.zeros((total_out, num_cards), dtype=np.int32)
    r_orig = np.zeros(total_out, dtype=np.float32)

    out_i = 0
    for i in range(n):
        row = residuals[i]
        nz = np.flatnonzero(row)
        expanded = np.repeat(nz, row[nz])
        r = len(expanded)
        for _ in range(prefixes_per_row):
            t = int(rng.integers(r))
            if t > 0:
                perm = rng.permutation(r)
                s_counts = np.bincount(expanded[perm[:t]], minlength=num_cards)
                sampled[out_i] = s_counts
                unseen[out_i] = row - s_counts
            else:
                unseen[out_i] = row
            r_orig[out_i] = float(r)
            out_i += 1
    return row_idx, sampled, unseen, r_orig


def rao_blackwell_loss(
    model: OpponentDeckHypothesizer,
    revealed: Tensor,
    sampled: Tensor,
    unseen: Tensor,
    capacities: Tensor,
    r_weight: Tensor,
    *,
    gameplay: Sequence[DeckGameplayContext | None] | None = None,
    freq_weight: float = 0.05,
) -> tuple[Tensor, Tensor, Tensor]:
    """Compute exact Rao-Blackwellized multi-card loss + semantic frequency loss.

    Returns `(total_loss, deck_loss, freq_loss)`.
    """
    tables = model.card_tables()
    ctx_vec = model.encode_gameplay(gameplay, len(revealed), tables[0])
    rem = unseen.sum(dim=-1).clamp_min(1.0)
    logits = model.forward_logits(
        revealed, sampled, rem, capacities, gameplay_vec=ctx_vec, tables=tables
    )
    log_probs = F.log_softmax(logits, dim=-1)
    safe_lp = torch.where(unseen > 0, log_probs, 0.0)
    target = unseen / rem[:, None]
    per_row = -(target * safe_lp).sum(dim=-1)
    deck_loss = (per_row * r_weight).sum() / r_weight.sum().clamp_min(1.0)

    sem_freq_logp = tables[4]
    emp = model.empirical_distribution().to(
        device=sem_freq_logp.device, dtype=sem_freq_logp.dtype
    )
    freq_loss = -(emp * sem_freq_logp).sum()
    return deck_loss + freq_weight * freq_loss, deck_loss, freq_loss


@dataclass
class DeckHypothesisBuffer:
    """Bounded game-indexed replay buffer over completed closed-decklist games."""

    max_games: int
    games: deque[GameTrajectory] = field(default_factory=deque)

    def append(self, trajectory: GameTrajectory) -> None:
        self.games.append(trajectory)
        while len(self.games) > self.max_games:
            self.games.popleft()

    @property
    def num_games(self) -> int:
        return len(self.games)

    @property
    def num_roots(self) -> int:
        return sum(len(g.roots) for g in self.games)

    def sample_batch(
        self,
        cards: FormatCards,
        rng: np.random.Generator,
        *,
        batch_size: int,
        trajectory_fraction: float,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[DeckGameplayContext | None]]:
        """Sample a mixed batch of live trajectory roots and uniform deck reveals.

        Games are sampled uniformly first so long games do not outweigh short ones.
        """
        if not self.games:
            raise ValueError("cannot sample from an empty deck hypothesis buffer")
        game_list = list(self.games)
        num_games = len(game_list)
        games_with_roots = [g for g in game_list if g.roots]

        n_traj = (
            min(batch_size, round(batch_size * trajectory_fraction))
            if games_with_roots
            else 0
        )
        n_unif = batch_size - n_traj
        num_cards = len(cards.keys)

        known_rows: list[np.ndarray] = []
        res_rows: list[np.ndarray] = []
        taken_rows: list[np.ndarray] = []
        ctx_rows: list[DeckGameplayContext | None] = []

        if n_traj > 0:
            pick_games = rng.integers(len(games_with_roots), size=n_traj)
            for g_idx in pick_games:
                game = games_with_roots[int(g_idx)]
                root = game.roots[int(rng.integers(len(game.roots)))]
                known_rows.append(root.known_main)
                res_rows.append(root.residual_main)
                taken_rows.append(root.known_main + root.known_sideboard)
                ctx_rows.append(root.gameplay)

        if n_unif > 0:
            pick_games = rng.integers(num_games, size=n_unif)
            pick_seats = rng.integers(2, size=n_unif)
            for g_idx, seat in zip(pick_games, pick_seats, strict=True):
                deck_vec = game_list[int(g_idx)].seat_decks[int(seat)]
                nz = np.flatnonzero(deck_vec)
                expanded = np.repeat(nz, deck_vec[nz])
                total = len(expanded)
                k = int(rng.integers(total)) if total > 1 else 0
                if k > 0:
                    chosen = rng.choice(expanded, size=k, replace=False)
                    k_vec = np.bincount(chosen, minlength=num_cards).astype(np.int32)
                else:
                    k_vec = np.zeros(num_cards, dtype=np.int32)
                known_rows.append(k_vec)
                res_rows.append(deck_vec - k_vec)
                taken_rows.append(k_vec)
                ctx_rows.append(None)

        known_np = np.stack(known_rows)
        res_np = np.stack(res_rows)
        taken_np = np.stack(taken_rows)
        cap_np = completion_capacities(cards, taken_np, res_np.sum(axis=1))
        return known_np, res_np, cap_np, ctx_rows


@dataclass
class DeckHypothesisTrainer:
    """Self-contained learner state for co-training `OpponentDeckHypothesizer`."""

    config: DeckBeliefTraining
    fmt: Format
    cards: FormatCards
    model: OpponentDeckHypothesizer
    optimizer: torch.optim.AdamW
    buffer: DeckHypothesisBuffer
    cursor: JournalCursor
    rng: np.random.Generator
    seed: int
    device: torch.device
    steps: int = 0
    games_ingested: int = 0
    last_loss: float = 0.0


def create_deck_hypothesis_trainer(
    config: DeckBeliefTraining,
    *,
    seed: int,
    device: str = "cpu",
    fmt: Format | None = None,
) -> DeckHypothesisTrainer:
    """Construct a fresh trainer with its own private RNG and optimizer."""
    resolved_fmt = config.build_format() if fmt is None else fmt
    cards = format_cards(resolved_fmt)
    torch_device = torch.device(device)
    private_seed = int(seed + config.seed_offset)
    rng = np.random.default_rng(private_seed)

    # Isolate model initialization RNG so caller/RL RNG state is never perturbed.
    devices = [torch_device] if torch_device.type == "cuda" else []
    with torch.random.fork_rng(devices=devices):
        torch.manual_seed(private_seed)
        model = OpponentDeckHypothesizer(
            resolved_fmt,
            sem_dim=config.sem_dim,
            card_dim=config.card_dim,
            hidden_dim=config.hidden_dim,
            context_dim=config.context_dim,
            dropout=config.dropout,
            card_dropout=config.card_dropout,
            context_dropout=config.context_dropout,
        ).to(torch_device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config.learning_rate,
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
        device=torch_device,
    )


def ingest_trajectories(
    trainer: DeckHypothesisTrainer,
    trajectories: Sequence[GameTrajectory],
) -> int:
    """Update online `CardFrequency` and replay buffer from extracted game trajectories."""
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
    """Tail newly completed closed games from `games_dir/*.jsonl` into the trainer."""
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


def train_steps(
    trainer: DeckHypothesisTrainer,
    *,
    steps: int | None = None,
) -> dict[str, float]:
    """Run decoupled Rao-Blackwellized gradient steps without touching global RNGs."""
    n_steps = trainer.config.steps_per_update if steps is None else steps
    if n_steps <= 0 or trainer.buffer.num_games == 0:
        return {}
    cfg = trainer.config
    device = trainer.device
    devices = [device] if device.type == "cuda" else []
    deck_losses: list[float] = []
    freq_losses: list[float] = []

    trainer.model.train()
    with torch.random.fork_rng(devices=devices):
        torch.manual_seed(int(trainer.rng.integers(2**31 - 1)))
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
            rev_t = arrays.from_numpy(known_np[row_idx].astype(np.float32), device)
            samp_t = arrays.from_numpy(s_np.astype(np.float32), device)
            unseen_t = arrays.from_numpy(u_np.astype(np.float32), device)
            cap_t = arrays.from_numpy(
                (cap_np[row_idx] - s_np).astype(np.float32), device
            )
            r_weight = arrays.from_numpy(r_orig_np, device)
            ctx_expanded = [ctx_rows[int(i)] for i in row_idx]

            total_loss, d_loss, f_loss = rao_blackwell_loss(
                trainer.model,
                rev_t,
                samp_t,
                unseen_t,
                cap_t,
                r_weight,
                gameplay=ctx_expanded,
            )
            trainer.optimizer.zero_grad(set_to_none=True)
            total_loss.backward()
            nn.utils.clip_grad_norm_(trainer.model.parameters(), 2.0)
            trainer.optimizer.step()

            trainer.steps += 1
            deck_losses.append(float(d_loss.item()))
            freq_losses.append(float(f_loss.item()))

    trainer.model.eval()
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
    """One self-play update's decoupled deck-belief ingestion and optimization step."""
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
    """Write a portable `OpponentDeckHypothesizer` checkpoint."""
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
    """Export complete trainer state into an Etude continuation folder."""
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
    payload: dict[str, Any] = {
        "optimizer": trainer.optimizer.state_dict(),
        "buffer": list(trainer.buffer.games),
    }
    with atomic_output(folder / BELIEF_STATE_FILE) as handle:
        torch.save(payload, handle)


def restore_trainer_state(trainer: DeckHypothesisTrainer, folder: Path) -> None:
    """Restore complete trainer state from an Etude continuation folder."""
    weights_path = folder / BELIEF_WEIGHTS_FILE
    meta_path = folder / BELIEF_META_FILE
    state_path = folder / BELIEF_STATE_FILE
    if not (weights_path.is_file() and meta_path.is_file() and state_path.is_file()):
        raise ValueError("incomplete deck belief continuation state")

    restored_model = load_deck_hypothesizer(
        weights_path, trainer.fmt, device=str(trainer.device)
    )
    trainer.model.load_state_dict(restored_model.state_dict(), strict=True)
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    trainer.steps = int(meta["steps"])
    trainer.games_ingested = int(meta["games_ingested"])
    trainer.last_loss = float(meta["last_loss"])
    trainer.cursor = JournalCursor.model_validate(meta["cursor"])
    trainer.rng.bit_generator.state = meta["rng"]

    payload = torch.load(state_path, map_location=trainer.device, weights_only=False)
    trainer.optimizer.load_state_dict(payload["optimizer"])
    trainer.buffer = DeckHypothesisBuffer(
        max_games=trainer.config.max_games_buffer,
        games=deque(payload["buffer"], maxlen=trainer.config.max_games_buffer),
    )
