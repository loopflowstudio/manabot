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

from collections.abc import Sequence
from dataclasses import dataclass
import json
import math
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch import Tensor, nn
from torch.nn import functional as F

from manabot.backends.torch import arrays
from manabot.backends.torch.deck_hypothesis import (
    MEMBER_DROPOUT,
    CardTables,
    OpponentDeckHypothesizer,
    load_deck_hypothesizer,
    save_deck_hypothesizer,
)
from manabot.backends.torch.deck_hypothesis_archetype import ArchetypeReadout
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
    ArchetypeSettings,
    DeckBeliefTraining,
    DeckHypothesisBuffer,
    MemberFormat,
    load_buffer_npz,
    sample_random_prefixes,
    save_buffer_npz,
)
from manabot.belief.deck_stats import COLOR_DIM, MACRO_START
from manabot.infra.files import atomic_output
from manabot.policy.checkpoint import decode_safetensors, encode_safetensors

STATS_WEIGHT = 0.25
BALANCE_WEIGHT = 0.01


@dataclass(frozen=True, slots=True)
class LossBreakdown:
    total: Tensor
    deck: Tensor
    freq: Tensor
    stats: Tensor
    color: Tensor
    macro: Tensor
    slot: Tensor
    balance: Tensor
    proto_entropy: Tensor  # entropy of mean prototype use, in nats


def ordered_loss_sum(
    model: OpponentDeckHypothesizer,
    revealed: Tensor,
    sampled: Tensor,
    unseen: Tensor,
    capacities: Tensor,
    r_weight: Tensor,
    *,
    gameplay: Sequence[DeckGameplayContext | None] | None,
    tables: CardTables,
    member: int | None,
) -> tuple[Tensor, ArchetypeReadout | None]:
    ctx_vec = model.encode_gameplay(gameplay, len(revealed), tables, member=member)
    rem = unseen.sum(dim=-1).clamp_min(1.0)
    logits, readout = model.forward_prediction(
        revealed,
        sampled,
        rem,
        capacities,
        gameplay_vec=ctx_vec,
        tables=tables,
        member=member,
    )
    log_probs = F.log_softmax(logits, dim=-1)
    safe_lp = torch.where(unseen > 0, log_probs, 0.0)
    target = unseen / rem[:, None]
    per_row = -(target * safe_lp).sum(dim=-1)
    return (per_row * r_weight).sum(), readout


def rao_blackwell_loss(
    model: OpponentDeckHypothesizer,
    revealed: Tensor,
    sampled: Tensor,
    unseen: Tensor,
    capacities: Tensor,
    r_weight: Tensor,
    *,
    gameplay: Sequence[DeckGameplayContext | None] | None = None,
    member: int | np.ndarray | None = None,
    freq_weight: float = 0.05,
    stats_weight: float = STATS_WEIGHT,
    balance_weight: float = BALANCE_WEIGHT,
) -> LossBreakdown:
    """Fit ordered draws and optional complete-deck profiles from the same trunk.

    Partition a mixed replay batch by member, sharing lookup tables, dropout
    draws and the original draw-weighted denominator across its partitions.
    The unseen suffix supervises the profiles but never enters the trunk.
    """
    tables = model.card_tables()
    if isinstance(member, np.ndarray):
        if member.shape != (len(revealed),) or not np.issubdtype(
            member.dtype, np.integer
        ):
            raise ValueError("expected one integer member per replay row")
        groups = [
            (int(idx), np.flatnonzero(member == idx)) for idx in np.unique(member)
        ]
    else:
        groups = [(member, None)]
    deck_sums: list[Tensor] = []
    readouts: list[ArchetypeReadout] = []
    profiles: list[Tensor] = []
    slots: list[Tensor] = []
    deck_sizes: list[Tensor] = []
    for idx, rows in groups:
        row_idx = (
            slice(None)
            if rows is None
            else torch.as_tensor(rows, device=revealed.device)
        )
        rev, samp, suffix = revealed[row_idx], sampled[row_idx], unseen[row_idx]
        deck_sum, readout = ordered_loss_sum(
            model,
            rev,
            samp,
            suffix,
            capacities[row_idx],
            r_weight[row_idx],
            gameplay=gameplay
            if rows is None or gameplay is None
            else [gameplay[i] for i in rows],
            tables=tables,
            member=idx,
        )
        deck_sums.append(deck_sum)
        if readout is not None:
            full_deck = rev + samp + suffix
            readouts.append(readout)
            profiles.append(full_deck @ model.deck_stats_table)
            if readout.log_slot_probs is not None:
                slots.append(full_deck @ model.card_slot_table)
            deck_sizes.append(full_deck.sum(dim=-1, keepdim=True))
    deck_sum = deck_sums[0] if len(deck_sums) == 1 else torch.stack(deck_sums).sum()
    deck_loss = deck_sum / r_weight.sum().clamp_min(1.0)

    sem_freq_logp = tables.sem_freq_logp
    emp = model.empirical_distribution().to(
        device=sem_freq_logp.device, dtype=sem_freq_logp.dtype
    )
    if model.member_mask is None:
        freq_loss = -(emp * sem_freq_logp).sum()
    else:
        # Dropout hides counts from the deck prediction, not supervision
        # for the shared semantic prior. Never fit that prior to empty members.
        safe_logp = torch.where(model.member_mask, sem_freq_logp, 0.0)
        per_member = -(emp * safe_logp).sum(dim=-1)
        seen = model.seen_total_copies > 0
        freq_loss = torch.where(seen, per_member, 0.0).sum() / seen.sum().clamp_min(1)
    total = deck_loss + freq_weight * freq_loss
    color = macro = slot = balance = entropy = deck_loss.new_zeros(())
    head = model.archetype_head
    if head is not None:
        full = torch.cat(profiles)
        pip_counts = full[:, :COLOR_DIM]
        pip_total = pip_counts.sum(dim=-1, keepdim=True)
        pip_target = pip_counts / pip_total.clamp_min(1e-6)
        pip_logits = torch.cat([r.pip_logits for r in readouts])
        color = F.kl_div(
            F.log_softmax(pip_logits, dim=-1), pip_target, reduction="sum"
        ) / (pip_total > 0).sum().clamp_min(1)
        if head.stats_head is not None:
            # Keep the same units as DeckStats.summarize, then standardize
            # around a mean computed only from the fitting population.
            full_sizes = torch.cat(deck_sizes)
            land = full[:, COLOR_DIM:MACRO_START]
            types = full[:, MACRO_START : MACRO_START + 2] / full_sizes.clamp_min(1)
            curve = full[:, MACRO_START + 2 :] / (full_sizes - land).clamp_min(1)
            target = (
                torch.cat((types, curve), dim=-1) - head.macro_mean
            ) / head.macro_scale
            prediction = torch.cat([r.macro for r in readouts if r.macro is not None])
            macro = F.mse_loss(prediction, target)
        if head.prototype_proj is not None:
            usage = torch.cat(
                [r.prototypes for r in readouts if r.prototypes is not None]
            )
            mean_usage = usage.mean(dim=0)
            entropy = -(mean_usage * mean_usage.clamp_min(1e-12).log()).sum()
            balance = math.log(usage.shape[-1]) - entropy
        if slots:
            counts = torch.cat(slots)
            target_slots = counts / counts.sum(dim=-1, keepdim=True).clamp_min(1e-6)
            predicted = torch.cat(
                [r.log_slot_probs for r in readouts if r.log_slot_probs is not None]
            )
            slot = F.kl_div(predicted, target_slots, reduction="batchmean")
        # At zero weight the readout has no auxiliary optimizer gradients,
        # including no AdamW decay on the unused stats decoder.
        stats = color + macro + slot if slots else color + macro
        if stats_weight:
            total = total + stats_weight * stats
        if balance_weight and head.prototype_proj is not None:
            total = total + balance_weight * balance
    else:
        stats = deck_loss.new_zeros(())
    return LossBreakdown(
        total, deck_loss, freq_loss, stats, color, macro, slot, balance, entropy
    )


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
    members: Sequence[MemberFormat] = (),
    member_dropout: float = MEMBER_DROPOUT,
    archetypes: ArchetypeSettings | None = None,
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
            members=members,
            member_dropout=member_dropout,
            archetypes=archetypes,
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
        buffer=DeckHypothesisBuffer(
            max_games=config.max_games_buffer,
            member_names=tuple(member.name for member in members),
        ),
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
    decks_by_member: dict[int, list[np.ndarray]] = {}
    for traj in trajectories:
        decks_by_member.setdefault(traj.member, []).extend(traj.seat_decks)
    for member, decks in decks_by_member.items():
        trainer.model.record_decks(np.stack(decks), member=member)
    for traj in trajectories:
        trainer.buffer.append(traj)
    added = len(trajectories)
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
    stats_weight: float = STATS_WEIGHT,
    balance_weight: float = BALANCE_WEIGHT,
    member_masks: np.ndarray | None = None,
    balance_members: bool = False,
    scheduler: torch.optim.lr_scheduler.LRScheduler | None = None,
) -> dict[str, float]:
    """Run decoupled Rao-Blackwellized gradient steps without touching global RNGs."""
    n_steps = trainer.config.steps_per_update if steps is None else steps
    if n_steps <= 0 or trainer.buffer.num_games == 0:
        return {}
    cfg = trainer.config
    device = trainer.device
    devices = [device] if device.type == "cuda" else []
    metrics = ["loss", "freq_loss"]
    if trainer.model.archetypes is not None:
        metrics += [
            "stats_loss",
            "color_loss",
            "macro_loss",
            "balance_loss",
            "proto_entropy",
        ]
    archetypes = trainer.model.archetypes
    slot_bridge = archetypes is not None and archetypes.bridge == "slot"
    if slot_bridge:
        metrics.append("slot_loss")
    step_readings: list[list[float]] = []

    trainer.model.train()
    with torch.random.fork_rng(devices=devices):
        torch.manual_seed(int(trainer.rng.integers(2**31 - 1)))
        for _ in range(n_steps):
            batch = trainer.buffer.sample_batch(
                trainer.cards,
                trainer.rng,
                batch_size=cfg.batch_size,
                trajectory_fraction=cfg.trajectory_fraction,
                member_masks=member_masks,
                balance_members=balance_members,
            )
            row_idx, s_np, u_np, r_orig_np = sample_random_prefixes(
                batch.residual, trainer.rng, prefixes_per_row=cfg.prefixes_per_row
            )
            rev_t = arrays.from_numpy(batch.known[row_idx].astype(np.float32), device)
            samp_t = arrays.from_numpy(s_np.astype(np.float32), device)
            unseen_t = arrays.from_numpy(u_np.astype(np.float32), device)
            cap_t = arrays.from_numpy(
                (batch.capacities[row_idx] - s_np).astype(np.float32), device
            )
            r_weight = arrays.from_numpy(r_orig_np, device)
            ctx_expanded = [batch.gameplay[int(i)] for i in row_idx]

            loss = rao_blackwell_loss(
                trainer.model,
                rev_t,
                samp_t,
                unseen_t,
                cap_t,
                r_weight,
                gameplay=ctx_expanded,
                stats_weight=stats_weight,
                balance_weight=balance_weight,
                member=batch.members[row_idx] if trainer.model.members else None,
            )
            trainer.optimizer.zero_grad(set_to_none=True)
            loss.total.backward()
            nn.utils.clip_grad_norm_(trainer.model.parameters(), 2.0)
            trainer.optimizer.step()
            if scheduler is not None:
                scheduler.step()

            trainer.steps += 1
            readings = [loss.deck, loss.freq]
            if trainer.model.archetypes is not None:
                readings += [
                    loss.stats,
                    loss.color,
                    loss.macro,
                    loss.balance,
                    loss.proto_entropy,
                ]
            if slot_bridge:
                readings.append(loss.slot)
            step_readings.append(torch.stack(readings).detach().tolist())

    trainer.model.eval()
    means = np.mean(step_readings, axis=0)
    trainer.last_loss = float(means[0])
    return {
        f"deck_belief/{key}": float(value)
        for key, value in zip(metrics, means, strict=True)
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
    """Export portable learner state into an Etude save folder."""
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
    for name, param in trainer.model.named_parameters():
        st = trainer.optimizer.state.get(param)
        if st and "exp_avg" in st and "exp_avg_sq" in st:
            opt_arrays[f"m.{name}"] = np.asarray(
                arrays.to_numpy(st["exp_avg"]), dtype=np.float32, order="C"
            )
            opt_arrays[f"v.{name}"] = np.asarray(
                arrays.to_numpy(st["exp_avg_sq"]), dtype=np.float32, order="C"
            )
    with atomic_output(folder / BELIEF_OPTIMIZER_FILE) as handle:
        handle.write(encode_safetensors(opt_arrays, {"optimizer": "adamw-v1"}))

    save_buffer_npz(
        trainer.buffer, trainer.model.num_cards, folder / BELIEF_BUFFER_FILE
    )


def restore_trainer_state(trainer: DeckHypothesisTrainer, folder: Path) -> None:
    """Restore portable learner state from an Etude save folder."""
    weights_path = folder / BELIEF_WEIGHTS_FILE
    meta_path = folder / BELIEF_META_FILE
    opt_path = folder / BELIEF_OPTIMIZER_FILE
    buf_path = folder / BELIEF_BUFFER_FILE
    if not all(p.is_file() for p in (weights_path, meta_path, opt_path, buf_path)):
        raise ValueError("incomplete deck belief continuation state")

    restored_model = load_deck_hypothesizer(
        weights_path, trainer.fmt, device=str(trainer.device)
    )
    if restored_model.members != trainer.model.members:
        raise ValueError("deck belief continuation members differ from the trainer")
    if restored_model.archetypes != trainer.model.archetypes:
        raise ValueError("deck belief continuation archetypes differ from the trainer")
    trainer.model.load_state_dict(restored_model.state_dict(), strict=True)
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    trainer.steps = int(meta["steps"])
    trainer.games_ingested = int(meta["games_ingested"])
    trainer.last_loss = float(meta["last_loss"])
    trainer.cursor = JournalCursor.model_validate(meta["cursor"])
    trainer.rng.bit_generator.state = meta["rng"]

    opt_arrays, _ = decode_safetensors(opt_path.read_bytes())
    step_val = int(opt_arrays["step"][0])
    trainer.optimizer.state.clear()
    if step_val > 0:
        for name, param in trainer.model.named_parameters():
            m_arr = opt_arrays.get(f"m.{name}")
            v_arr = opt_arrays.get(f"v.{name}")
            if m_arr is not None and v_arr is not None:
                trainer.optimizer.state[param] = {
                    "step": torch.tensor(float(step_val), dtype=torch.float32),
                    "exp_avg": torch.as_tensor(
                        m_arr, device=param.device, dtype=param.dtype
                    ).clone(),
                    "exp_avg_sq": torch.as_tensor(
                        v_arr, device=param.device, dtype=param.dtype
                    ).clone(),
                }
    trainer.buffer = load_buffer_npz(
        buf_path,
        max_games=trainer.config.max_games_buffer,
        member_names=trainer.buffer.member_names,
    )
