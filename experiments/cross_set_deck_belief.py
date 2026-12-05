"""Offline E0 deck completion on nested reveals from held-out Limited pools.

Each union arm sees only the other sets' training decks. Target-native and
exact-density references see only the target's training split. All arms score
the same shuffled physical copies in the original held-out split.
"""

from __future__ import annotations

import argparse
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from hashlib import sha256
import os
from pathlib import Path

import numpy as np
import torch

from manabot.backends.torch.deck_hypothesis import OpponentDeckHypothesizer
from manabot.backends.torch.deck_hypothesis_fit import (
    create_deck_hypothesis_trainer,
    train_steps,
)
from manabot.belief.deck_belief import (
    DeckEvidence,
    FormatCards,
    UniformDeckBelief,
    completion_capacities,
    format_cards,
    log_multinomial_orders,
)
from manabot.belief.deck_data import DeckExample, corpus_decks, reveal, reveal_at
from manabot.belief.deck_eval import paired_bootstrap_delta
from manabot.belief.deck_gameplay import GameTrajectory
from manabot.belief.deck_hypothesis import (
    DeckBeliefTraining,
    DeckHypothesisBuffer,
    MemberFormat,
    member_card_masks,
    member_format,
)
from manabot.belief.deck_mixture import MixtureDeckBelief, fit_archetype_mixture
from manabot.belief.deck_stats import COLOR_DIM, deck_stats
from manabot.data import load_manifest
from manabot.pools import PoolCorpus
import managym

ROOT = Path(__file__).resolve().parents[1]
CORPUS_PATHS = {
    "fdn": "experiments/data/mtg540/pools-v1/corpus.json",
    "vow": "experiments/data/vow/pools-v1/corpus.json",
    "fra": "experiments/data/fra/pools-v1/corpus.json",
    "tla": "experiments/data/mtg409/pools-v2/corpus.json",
}
SETS = tuple(CORPUS_PATHS)
REVEAL_COUNTS = (0, 4, 8, 12, 16, 20, 28)


@dataclass(frozen=True, slots=True)
class Population:
    cards: FormatCards
    train: tuple[DeckExample, ...]
    held_out: tuple[DeckExample, ...]


@dataclass(frozen=True, slots=True)
class RevealRows:
    pool_ids: tuple[str, ...]
    pairs: tuple[tuple[DeckEvidence, Mapping[str, int]], ...]
    known: np.ndarray
    residual: np.ndarray

    @property
    def remaining(self) -> np.ndarray:
        return self.residual.sum(axis=1)


def corpus_input_name(name: str) -> str:
    return f"{name}_pools.json"


def corpus_populations() -> dict[str, Population]:
    manifest = load_manifest()
    staged_inputs = os.environ.get("ETUDE_INPUTS_DIR")
    populations = {}
    for name, key in CORPUS_PATHS.items():
        path = (
            Path(staged_inputs) / corpus_input_name(name)
            if staged_inputs
            else ROOT / key
        )
        data = path.read_bytes()
        entry = manifest.files[key]
        if len(data) != entry.bytes or sha256(data).hexdigest() != entry.sha256:
            raise ValueError(f"{name} deck corpus does not match the manifest")
        corpus = PoolCorpus.model_validate_json(data)
        cards = format_cards(managym.format.Limited.of_boosters([name]))
        populations[name] = Population(
            cards, corpus_decks(corpus, "train"), corpus_decks(corpus, "held_out")
        )
    return populations


def smoke_populations() -> dict[str, Population]:
    """Build 48 train and 16 held-out legal decks per set without fetching data."""
    rng = np.random.default_rng(0)
    populations = {}
    for name in SETS:
        cards = format_cards(managym.format.Limited.of_boosters([name]))
        table = deck_stats(cards).table
        rows = []
        for i in range(64):
            colors = rng.choice(COLOR_DIM, size=2, replace=False)
            pips = table[:, :COLOR_DIM]
            eligible = (pips[:, colors].sum(axis=1) == pips.sum(axis=1)) & (
                table[:, COLOR_DIM] == 0
            )
            spells = rng.choice(np.flatnonzero(eligible), size=23, replace=False)
            main = {cards.names[j]: 1 for j in spells}
            main.update(
                {
                    ("Plains", "Island", "Swamp", "Mountain", "Forest")[color]: count
                    for color, count in zip(colors, (9, 8), strict=True)
                }
            )
            rows.append(DeckExample(f"{name}-smoke-{i}", main))
        populations[name] = Population(cards, tuple(rows[:48]), tuple(rows[48:]))
    return populations


def member_columns(cards: FormatCards, member: FormatCards) -> np.ndarray:
    index = {key: i for i, key in enumerate(cards.keys)}
    return np.asarray([index[key] for key in member.keys], dtype=np.int64)


def reveal_rows(
    examples: Sequence[DeckExample], cards: FormatCards
) -> dict[int, RevealRows]:
    rng = np.random.default_rng(0)
    shuffles = [reveal(example.main, rng) for example in examples]
    pool_ids = tuple(example.pool_id for example in examples)
    rows = {}
    for k in REVEAL_COUNTS:
        known, residual, pairs = [], [], []
        for shuffled in shuffles:
            row = reveal_at(shuffled, k)
            known.append(cards.counts(row.known_main))
            residual.append(cards.counts(row.residual))
            pairs.append(
                (
                    DeckEvidence(
                        cards.format_identity, len(shuffled), 0, row.known_main, {}
                    ),
                    row.residual,
                )
            )
        rows[k] = RevealRows(
            pool_ids,
            tuple(pairs),
            np.stack(known, dtype=np.int32),
            np.stack(residual, dtype=np.int32),
        )
    return rows


def fit_decks(
    cards: FormatCards,
    train: dict[str, tuple[DeckExample, ...]],
    *,
    seed: int,
    device: str,
    steps: int,
    smoke: bool,
    members: Sequence[MemberFormat] = (),
    pooled_masks: np.ndarray | None = None,
    unseen_member: int | None = None,
) -> OpponentDeckHypothesizer:
    n_decks = sum(len(examples) for examples in train.values())
    config = DeckBeliefTraining(
        max_games_buffer=n_decks,
        batch_size=16 if smoke else 128,
        sem_dim=8 if smoke else 64,
        card_dim=16 if smoke else 128,
        hidden_dim=32 if smoke else 512,
        context_dim=8 if smoke else 64,
        trajectory_fraction=0.0,
    )
    trainer = create_deck_hypothesis_trainer(
        config, seed=seed, fmt=cards.format, device=device, members=members
    )
    if pooled_masks is not None:
        trainer.buffer = DeckHypothesisBuffer(n_decks, member_names=tuple(train))
    names = tuple(member.name for member in members) if members else tuple(train)
    for member, name in enumerate(names):
        examples = train[name]
        if not examples:
            continue
        counts = np.stack([cards.counts(row.main) for row in examples], dtype=np.int32)
        trainer.model.record_decks(counts, member=member if members else None)
        for row, deck in zip(examples, counts, strict=True):
            # Offline rows have no gameplay or opposing seat. Record empirical
            # frequencies once, while either replay seat selects the same deck.
            trainer.buffer.append(GameTrajectory(row.pool_id, (deck, deck), (), member))
    if unseen_member is not None:
        assert trainer.model.seen_total_copies[unseen_member].item() == 0, (
            "zero-shot member has training copies"
        )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        trainer.optimizer, T_max=steps, eta_min=1e-4
    )
    train_steps(
        trainer,
        steps=steps,
        balance_members=bool(trainer.buffer.member_names),
        member_masks=pooled_masks,
        scheduler=scheduler,
    )
    return trainer.model


def score_model(
    model: OpponentDeckHypothesizer,
    rows: dict[int, RevealRows],
    cards: FormatCards,
    member: FormatCards,
    *,
    perms: int,
    member_index: int | None = None,
    pooled_mask: np.ndarray | None = None,
) -> np.ndarray:
    columns = member_columns(cards, member)
    losses = []
    for row in rows.values():
        known = np.zeros((len(row.pool_ids), len(cards.keys)), dtype=np.int32)
        residual = np.zeros_like(known)
        known[:, columns] = row.known
        residual[:, columns] = row.residual
        capacities = completion_capacities(cards, known, row.remaining)
        if pooled_mask is not None:
            capacities *= pooled_mask
        _, iwae = model.order_bound_losses(
            known, residual, capacities, perms=perms, seed=0, member=member_index
        )
        losses.append(iwae)
    return np.stack(losses)


def exact_scores(
    belief: UniformDeckBelief | MixtureDeckBelief, rows: dict[int, RevealRows]
) -> np.ndarray:
    return np.stack(
        [
            -belief.log_probabilities(row.pairs)
            + np.array(
                [log_multinomial_orders(tuple(r.values())) for _, r in row.pairs]
            )
            for row in rows.values()
        ]
    )


def print_scores(
    name: str,
    rows: dict[int, RevealRows],
    losses: dict[str, np.ndarray],
    *,
    target: bool,
) -> None:
    remaining = np.stack([row.remaining for row in rows.values()])
    print(
        f"\n{name.upper()} {'zero-shot' if target else 'in-distribution'} held-out nats/draw"
    )
    print(f"{'Arm':<16}" + "".join(f"{f'K={k}':>8}" for k in rows) + f"{'Pooled':>9}")
    for arm, loss in losses.items():
        per_k = loss.sum(axis=1) / remaining.sum(axis=1)
        print(
            f"{arm:<16}"
            + "".join(f"{x:8.3f}" for x in per_k)
            + f"{loss.sum() / remaining.sum():9.3f}"
        )
    if target:
        zero = rows[0]
        for arm, baseline in (("flat", "Uniform"), ("format", "flat")):
            delta = paired_bootstrap_delta(
                losses[arm][0], losses[baseline][0], zero.remaining, zero.pool_ids
            )
            lo, hi = delta.ci95
            print(
                f"{arm} − {baseline} at K=0: {delta.nats_per_draw:+.3f} [{lo:+.3f}, {hi:+.3f}]"
            )


def run(target: str, *, device: str, smoke: bool) -> None:
    populations = smoke_populations() if smoke else corpus_populations()
    union = format_cards(managym.format.Limited.of_boosters(list(SETS)))
    members = tuple(
        member_format(name, p.cards.format) for name, p in populations.items()
    )
    masks = member_card_masks(union.keys, members)
    target_index = tuple(populations).index(target)
    rows = {name: reveal_rows(p.held_out, p.cards) for name, p in populations.items()}
    train = {name: p.train if name != target else () for name, p in populations.items()}
    seeds = (0,) if smoke else (0, 1, 2, 3)
    steps, perms = (20, 2) if smoke else (4000, 8)
    scores: dict[str, dict[str, list[np.ndarray]]] = {
        name: {"flat": [], "format": []} for name in populations
    }
    native_scores = []
    native = populations[target]
    for seed in seeds:
        print(
            f"Fitting flat, format and {target}-native (seed {seed}, {steps} steps)",
            flush=True,
        )
        for arm in ("flat", "format"):
            model = fit_decks(
                union,
                train,
                seed=seed,
                device=device,
                steps=steps,
                smoke=smoke,
                members=members if arm == "format" else (),
                pooled_masks=masks if arm == "flat" else None,
                unseen_member=target_index if arm == "format" else None,
            )
            for i, (name, p) in enumerate(populations.items()):
                scores[name][arm].append(
                    score_model(
                        model,
                        rows[name],
                        union,
                        p.cards,
                        perms=perms,
                        member_index=i if arm == "format" else None,
                        pooled_mask=masks[i] if arm == "flat" else None,
                    )
                )
        model = fit_decks(
            native.cards,
            {target: native.train},
            seed=seed,
            device=device,
            steps=steps,
            smoke=smoke,
        )
        native_scores.append(
            score_model(model, rows[target], native.cards, native.cards, perms=perms)
        )
    exact = {
        "Uniform": UniformDeckBelief(native.cards.format),
        "EM (64)": MixtureDeckBelief(
            fit_archetype_mixture(
                np.stack([native.cards.counts(row.main) for row in native.train]),
                native.cards.keys,
                iterations=8 if smoke else 80,
            ),
            native.cards.format,
        ),
    }
    for name in (target, *(name for name in populations if name != target)):
        arm_losses = {}
        if name == target:
            arm_losses.update(
                {arm: exact_scores(belief, rows[name]) for arm, belief in exact.items()}
            )
            arm_losses[f"{target}-native"] = np.mean(native_scores, axis=0)
        arm_losses.update(
            {arm: np.mean(seeds, axis=0) for arm, seeds in scores[name].items()}
        )
        print_scores(name, rows[name], arm_losses, target=name == target)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--smoke", action="store_true", help="use bounded synthetic CPU decks"
    )
    parser.add_argument("--target", choices=SETS, default="tla")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    if args.smoke:
        torch.set_num_threads(1)
    run(args.target, device="cpu" if args.smoke else args.device, smoke=args.smoke)


if __name__ == "__main__":
    main()
