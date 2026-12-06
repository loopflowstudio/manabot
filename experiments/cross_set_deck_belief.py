"""Offline E0 deck completion on nested reveals from held-out Limited pools.

Each union arm fits the other sets' training decks. Capped development panels
select checkpoints before scoring the full target held-out split, with paired
reveals and sampled orders across arms and seeds.
"""

from __future__ import annotations

import argparse
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from decimal import Decimal
from hashlib import sha256
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Literal

from etude.jobs import TrainingJob
from etude.report import Report, Series, markdown_file
from etude.spec import Input, Variable
from etude.stopping import Stopped
from etude.train.tracking import TrainingRun, track
import numpy as np
from pydantic import Field
import torch

from manabot.backends.torch.deck_hypothesis import (
    MEMBER_DROPOUT,
    DrawLossSplit,
    OpponentDeckHypothesizer,
    OrderedDeckScores,
    infer_archetype,
    load_deck_hypothesizer,
    save_deck_hypothesizer,
)
from manabot.backends.torch.deck_hypothesis_archetype import ArchetypeLabels
from manabot.backends.torch.deck_hypothesis_fit import (
    BALANCE_WEIGHT,
    STATS_WEIGHT,
    DeckHypothesisTrainer,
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
from manabot.belief.deck_data import (
    DeckExample,
    corpus_decks,
    reveal,
    reveal_at,
    validation_ids,
)
from manabot.belief.deck_eval import paired_bootstrap_delta
from manabot.belief.deck_gameplay import GameTrajectory
from manabot.belief.deck_hypothesis import (
    ArchetypeSettings,
    DeckBeliefTraining,
    MemberFormat,
    member_format,
)
from manabot.belief.deck_mixture import MixtureDeckBelief, fit_archetype_mixture
from manabot.belief.deck_stats import (
    COLOR_DIM,
    MACRO_SCALES,
    MACRO_START,
    deck_stats,
    summarize,
)
from manabot.data import load_manifest
from manabot.experiment.setup import machine_setup
from manabot.infra.files import atomic_output
from manabot.infra.identity import StrictModel
from manabot.pools import PoolCorpus, salted_pool_ids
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
SEEDS = (0, 1, 2, 3)
ROTATION_ARMS = ("format", "color-bridge", "b1-slot", "b2-slot", "target-native")
READOUTS = {
    "color": ArchetypeSettings(color=True),
    "color-bridge": ArchetypeSettings(color=True, bridge="color"),
    "b1": ArchetypeSettings(prototypes=16),
    "b1-slot": ArchetypeSettings(prototypes=16, bridge="slot"),
    "b2": ArchetypeSettings(color=True, prototypes=8),
    "b2-slot": ArchetypeSettings(color=True, prototypes=8, bridge="slot"),
}
READOUTS["b2-slot-md50"] = READOUTS["b2-slot"]


@dataclass(frozen=True, slots=True)
class Population:
    cards: FormatCards
    train: tuple[DeckExample, ...]
    # Real corpora are staged whole. Materialize their held-out deck rows only
    # in the final scoring phase, never when selecting fits or development rows.
    corpus: PoolCorpus | tuple[DeckExample, ...]

    def held_out(self) -> tuple[DeckExample, ...]:
        return (
            corpus_decks(self.corpus, "held_out")
            if isinstance(self.corpus, PoolCorpus)
            else self.corpus
        )


class Config(StrictModel):
    targets: tuple[Literal["fdn", "vow", "fra", "tla"], ...] = Field(min_length=1)
    smoke: bool = False
    device: str = "cuda"
    threads: int = Field(default=1, gt=0)
    workers: Literal[1] = 1
    seeds: tuple[int, ...] = Field(default=(0,), min_length=1)
    steps: int = Field(default_factory=lambda data: 20 if data["smoke"] else 3000, gt=0)

    @property
    def milestones(self) -> tuple[int, ...]:
        interval = 10 if self.smoke else 1000
        return (*range(interval, self.steps, interval), self.steps)

    @property
    def perms(self) -> int:
        return 2 if self.smoke else 8


@dataclass(frozen=True, slots=True)
class RevealRows:
    pool_ids: tuple[str, ...]
    pairs: tuple[tuple[DeckEvidence, Mapping[str, int]], ...]
    known: np.ndarray
    residual: np.ndarray
    remaining: np.ndarray
    basic_draws: np.ndarray


def corpus_input_name(name: str) -> str:
    return f"{name}_pools.json"


def corpus_populations(staged_inputs: str | None) -> dict[str, Population]:
    manifest = load_manifest()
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
        populations[name] = Population(cards, corpus_decks(corpus, "train"), corpus)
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


def member_columns(keys: Sequence[str], member: FormatCards) -> np.ndarray:
    index = {key: i for i, key in enumerate(keys)}
    return np.asarray([index[key] for key in member.keys], dtype=np.int64)


def bind_counts(counts: np.ndarray, columns: np.ndarray, width: int) -> np.ndarray:
    bound = np.zeros((len(counts), width), dtype=counts.dtype)
    bound[:, columns] = counts
    return bound


def fold_splits(
    populations: Mapping[str, Population], target: str, *, smoke: bool
) -> tuple[dict[str, tuple[DeckExample, ...]], dict[str, tuple[DeckExample, ...]]]:
    fit, dev = {}, {}
    for name, population in populations.items():
        ids = [row.pool_id for row in population.train]
        if name == target == "tla":
            reserved = salted_pool_ids(
                ids, 6 if smoke else 900, salt="e0-tla-train-dev-v1"
            )
        else:
            reserved = validation_ids(ids)
        fit[name] = tuple(
            row for row in population.train if row.pool_id not in reserved
        )
        if reserved:
            dev[name] = tuple(
                row for row in population.train if row.pool_id in reserved
            )
    return fit, dev


def development_examples(
    dev: Mapping[str, tuple[DeckExample, ...]], target: str
) -> dict[str, tuple[DeckExample, ...]]:
    panels = {}
    for name, examples in dev.items():
        selected = salted_pool_ids(
            (row.pool_id for row in examples),
            300 if name == target == "tla" else 200,
            salt="e0-checkpoint-selection",
        )
        panels[name] = tuple(
            row
            for row in sorted(examples, key=lambda row: row.pool_id)
            if row.pool_id in selected
        )
    return panels


def source_profile(
    populations: Mapping[str, Population],
    train: Mapping[str, tuple[DeckExample, ...]],
) -> np.ndarray:
    """Use equal weight per seen set, matching member-balanced replay."""
    return np.mean(
        [
            summarize(
                deck_stats(p.cards),
                np.stack([p.cards.counts(row.main) for row in train[name]]),
            ).mean(axis=0)
            for name, p in populations.items()
            if train[name]
        ],
        axis=0,
    )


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
        suffix = np.stack(residual, dtype=np.int32)
        rows[k] = RevealRows(
            pool_ids,
            tuple(pairs),
            np.stack(known, dtype=np.int32),
            suffix,
            suffix.sum(axis=1),
            suffix @ cards.basics,
        )
    return rows


def prepare_fit(
    cards: FormatCards,
    train: dict[str, tuple[DeckExample, ...]],
    *,
    seed: int,
    device: str,
    smoke: bool,
    members: Sequence[MemberFormat] = (),
    member_dropout: float = MEMBER_DROPOUT,
    archetypes: ArchetypeSettings | None = None,
    source_mean: np.ndarray,
    unseen_member: int | None = None,
) -> DeckHypothesisTrainer:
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
        config,
        seed=seed,
        fmt=cards.format,
        device=device,
        members=members,
        member_dropout=member_dropout,
        archetypes=archetypes,
    )
    head = trainer.model.archetype_head
    if head is not None and head.macro_mean is not None:
        head.macro_mean.copy_(torch.from_numpy(source_mean[MACRO_START:]))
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
    return trainer


def score_model(
    model: OpponentDeckHypothesizer,
    rows: dict[int, RevealRows],
    member: FormatCards,
    *,
    perms: int,
    member_index: int | None = None,
) -> OrderedDeckScores:
    losses = [
        model.ordered_deck_scores(
            *bound_reveals(model, member, row),
            perms=perms,
            seed=0,
            member=member_index,
        )
        for row in rows.values()
    ]
    return OrderedDeckScores(
        np.stack([row.rb_nll for row in losses]),
        np.stack([row.iwae_nll for row in losses]),
        DrawLossSplit(
            np.stack([row.iwae_draws.basic for row in losses]),
            np.stack([row.iwae_draws.nonbasic for row in losses]),
        ),
        np.stack([row.order_kl for row in losses]),
        DrawLossSplit(
            np.stack([row.first_draw.basic for row in losses]),
            np.stack([row.first_draw.nonbasic for row in losses]),
        ),
    )


def bound_reveals(
    model: OpponentDeckHypothesizer, member: FormatCards, row: RevealRows
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    columns = member_columns(model.keys, member)
    return (
        bind_counts(row.known, columns, model.num_cards),
        bind_counts(row.residual, columns, model.num_cards),
        bind_counts(
            completion_capacities(member, row.known, row.remaining),
            columns,
            model.num_cards,
        ),
    )


def entropy(probs: np.ndarray) -> np.ndarray:
    return -(probs * np.log(probs.clip(min=1e-30))).sum(axis=-1)


def set_nmi(assignments: Sequence[np.ndarray], components: int) -> float:
    """Arithmetic-normalized MI between argmax prototype and set."""
    joint = np.stack([np.bincount(a, minlength=components) for a in assignments])
    joint = joint / joint.sum()
    sets, codes = joint.sum(axis=1), joint.sum(axis=0)
    mean_entropy = (entropy(sets) + entropy(codes)) / 2
    return (
        float(
            (entropy(sets) + entropy(codes) - entropy(joint.flatten())) / mean_entropy
        )
        if mean_entropy
        else 0.0
    )


def profile_kmeans_nmi(profiles: Mapping[str, np.ndarray], components: int) -> float:
    """Same code count and evaluation rows as prototypes, with true deck profiles."""
    features = np.concatenate(list(profiles.values())).astype(np.float64)
    x = np.concatenate(
        (features[:, :COLOR_DIM], features[:, MACRO_START:] / MACRO_SCALES), axis=1
    )
    centers = x[np.random.default_rng(0).choice(len(x), components, replace=False)]
    for _ in range(30):
        # Squared distance without materializing [rows, codes, stats].
        labels = (np.square(centers).sum(axis=1) - 2 * x @ centers.T).argmin(axis=1)
        updated = centers.copy()
        for i in range(components):
            selected = labels == i
            if selected.any():
                updated[i] = x[selected].mean(axis=0)
        if np.array_equal(updated, centers):
            break
        centers = updated
    labels = (np.square(centers).sum(axis=1) - 2 * x @ centers.T).argmin(axis=1)
    boundaries = np.cumsum([len(rows) for rows in profiles.values()])[:-1]
    return set_nmi(np.split(labels, boundaries), components)


def profile_r2(prediction: np.ndarray, truth: np.ndarray) -> float | None:
    error = np.square(prediction - truth).sum(dtype=np.float64)
    variation = np.square(truth - truth.mean(axis=0)).sum(dtype=np.float64)
    return float(1 - error / variation) if variation > 0 else None


def prototype_profiles(probs: np.ndarray, profiles: np.ndarray) -> np.ndarray:
    means = (probs.T @ profiles) / probs.sum(axis=0).clip(min=1e-30)[:, None]
    # Compare prototype-specific shifts, not the shared mean deck shape.
    return means - means.mean(axis=0)


def archetype_diagnostics(
    model: OpponentDeckHypothesizer,
    rows: Mapping[str, dict[int, RevealRows]],
    populations: Mapping[str, Population],
    *,
    source_mean: np.ndarray,
    target: str,
    truth: Mapping[str, np.ndarray],
    kmeans_nmi: Mapping[int, float],
) -> list[ReportRow]:
    columns = {
        name: member_columns(model.keys, p.cards) for name, p in populations.items()
    }
    stats = {name: deck_stats(p.cards) for name, p in populations.items()}
    report: list[ReportRow] = []
    for k in rows[target]:
        labels: dict[str, ArchetypeLabels] = {}
        for i, name in enumerate(populations):
            reveals = rows[name]
            row = reveals[k]
            labels[name] = infer_archetype(
                model,
                bind_counts(row.known, columns[name], model.num_cards),
                row.remaining,
                member=i,
            )
        for name, label in labels.items():
            # Eight pseudo-reveals shrink noisy prefixes without using target data.
            prefix = summarize(stats[name], rows[name][k].known)
            baseline = source_mean + (prefix - source_mean) * (k / (k + 8))
            color = slice(None, COLOR_DIM)
            row: ReportRow = {
                "set": name,
                "reveal": k,
                "pip_r2": profile_r2(label.pip_profile, truth[name][:, color]),
                "prefix_pip_r2": profile_r2(baseline[:, color], truth[name][:, color]),
            }
            if label.macro is not None:
                macro = slice(MACRO_START, None)
                row["macro_r2"] = profile_r2(label.macro, truth[name][:, macro])
                row["prefix_macro_r2"] = profile_r2(
                    baseline[:, macro], truth[name][:, macro]
                )
            report.append(row)
        weights = {
            name: label.prototypes
            for name, label in labels.items()
            if label.prototypes is not None
        }
        if weights:
            target_weights = weights[target]
            all_weights = np.concatenate(list(weights.values()))
            components = all_weights.shape[-1]
            nmi = set_nmi([w.argmax(axis=-1) for w in weights.values()], components)
            marginal = float(entropy(all_weights.mean(axis=0)))
            sharpness = float(entropy(all_weights).mean())
            # Ignore land here too, so near-constant land never drives a label measure.
            selected = [*range(COLOR_DIM), *range(MACRO_START, len(source_mean))]
            target_centers = prototype_profiles(
                target_weights, truth[target][:, selected]
            )
            source_centers = prototype_profiles(
                np.concatenate([w for name, w in weights.items() if name != target]),
                np.concatenate(
                    [v[:, selected] for name, v in truth.items() if name != target]
                ),
            )
            denom = np.linalg.norm(target_centers) * np.linalg.norm(source_centers)
            report.append(
                {
                    "set": "all",
                    "reveal": k,
                    "set_nmi": nmi,
                    "true_profile_kmeans_nmi": kmeans_nmi[components],
                    "marginal_entropy": marginal,
                    "effective_prototypes": float(np.exp(marginal)),
                    "mean_row_entropy": sharpness,
                    "cross_set_correlation": (
                        float((target_centers * source_centers).sum() / denom)
                        if denom
                        else None
                    ),
                }
            )
    return report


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


# These records cross the reporting boundary as JSON scalars. Raw matrices keep
# the common [reveal, pool] axes and use compressed numeric arrays instead.
type ReportRow = dict[str, str | int | float | None]
type ArmScores = dict[str, dict[int, OrderedDeckScores]]


def arm_names(target: str) -> tuple[str, ...]:
    return ("format", *READOUTS, "target-native") if target == "tla" else ROTATION_ARMS


def readout(
    score: OrderedDeckScores, rows: Mapping[int, RevealRows]
) -> list[ReportRow]:
    remaining = np.stack([row.remaining for row in rows.values()])
    basic = np.stack([row.basic_draws for row in rows.values()])
    nonbasic = remaining - basic
    result = []
    for k, select in [*zip(rows, range(len(rows))), ("pooled", slice(None))]:
        draws = int(remaining[select].sum())
        n_basic = int(basic[select].sum())
        n_nonbasic = int(nonbasic[select].sum())
        # The observed residual supplies the class mass for the very first
        # draw. Class-conditional CE divides by that expected draw count.
        first_basic = float((basic[select] / remaining[select]).sum())
        first_nonbasic = float((nonbasic[select] / remaining[select]).sum())
        ordered_basic = float(score.iwae_draws.basic[select].sum())
        ordered_nonbasic = float(score.iwae_draws.nonbasic[select].sum())
        result.append(
            {
                "reveal": k,
                "basic_draws": n_basic,
                "nonbasic_draws": n_nonbasic,
                "iwae_nats_per_draw": float(score.iwae_nll[select].sum() / draws),
                "rb_nats_per_draw": float(score.rb_nll[select].sum() / draws),
                "basic_nats_per_draw": ordered_basic / draws,
                "nonbasic_nats_per_draw": ordered_nonbasic / draws,
                "order_kl_nats_per_draw": float(score.order_kl[select].sum() / draws),
                "basic_nats_per_basic": ordered_basic / n_basic if n_basic else None,
                "nonbasic_nats_per_nonbasic": ordered_nonbasic / n_nonbasic
                if n_nonbasic
                else None,
                "first_draw_basic_ce": (
                    float(score.first_draw.basic[select].sum() / first_basic)
                    if first_basic
                    else None
                ),
                "first_draw_nonbasic_ce": (
                    float(score.first_draw.nonbasic[select].sum() / first_nonbasic)
                    if first_nonbasic
                    else None
                ),
            }
        )
    return result


def record_scores(
    path: Path,
    rows: Mapping[int, RevealRows],
    score: OrderedDeckScores,
) -> None:
    """Retain paired per-pool evidence for all published learned contrasts."""
    with atomic_output(path) as output:
        np.savez_compressed(
            output,
            reveals=np.array(tuple(rows)),
            pool_ids=np.array(rows[0].pool_ids),
            remaining=np.stack([row.remaining for row in rows.values()]),
            basic_draws=np.stack([row.basic_draws for row in rows.values()]),
            rb=score.rb_nll,
            iwae=score.iwae_nll,
            basic=score.iwae_draws.basic,
            nonbasic=score.iwae_draws.nonbasic,
            order_kl=score.order_kl,
            first_basic=score.first_draw.basic,
            first_nonbasic=score.first_draw.nonbasic,
        )


def guilds(rows: RevealRows, cards: FormatCards) -> np.ndarray:
    """Use the true top two positive pip colors, with stable WUBRG ties."""
    pips = rows.residual @ deck_stats(cards).table[:, :COLOR_DIM]
    top = np.argsort(-pips, axis=1, kind="stable")[:, :2]
    return np.asarray(
        [
            "".join("WUBRG"[i] for i in sorted(pair) if pips[row, i] > 0) or "colorless"
            for row, pair in enumerate(top)
        ]
    )


def contrasts(
    rows: Mapping[int, RevealRows],
    scores: ArmScores,
    cards: FormatCards,
) -> list[ReportRow]:
    remaining = np.stack([r.remaining for r in rows.values()])
    nonbasic = np.stack([r.remaining - r.basic_draws for r in rows.values()])
    ids = rows[0].pool_ids * len(rows)
    seeds = tuple(scores["format"])
    report: list[ReportRow] = []

    def compare(arm: str, baseline: str) -> None:
        if arm not in scores or baseline not in scores:
            return
        differences = [
            (scores[arm][seed].iwae_nll - scores[baseline][seed].iwae_nll).ravel()
            for seed in seeds
        ]
        by_seed = [(seed, diff) for seed, diff in zip(seeds, differences, strict=True)]
        for seed, diff in (*by_seed, ("mean", np.mean(differences, axis=0))):
            delta = paired_bootstrap_delta(diff, remaining.ravel(), ids)
            low, high = delta.ci95
            report.append(
                {
                    "arm": arm,
                    "baseline": baseline,
                    "seed": seed,
                    "reveal": "pooled",
                    "delta": delta.nats_per_draw,
                    "pool_ci_low": low,
                    "pool_ci_high": high,
                }
            )
            selection = seeds if seed == "mean" else (seed,)
            if baseline == "format" and "target-native" in scores:
                # Negative means better. The ratio is undefined if format is
                # already as good as or better than the target-trained model.
                gap = (
                    np.mean(
                        [
                            (
                                scores["format"][s].iwae_nll
                                - scores["target-native"][s].iwae_nll
                            ).sum()
                            for s in selection
                        ]
                    )
                    / remaining.sum()
                )
                if arm != "target-native":
                    report[-1]["native_gap_closed"] = (
                        float(-delta.nats_per_draw / gap) if gap > 0 else None
                    )
            if nonbasic.sum():
                nonbasic_diff = np.mean(
                    [
                        scores[arm][s].iwae_draws.nonbasic
                        - scores[baseline][s].iwae_draws.nonbasic
                        for s in selection
                    ],
                    axis=0,
                ).ravel()
                nonbasic_delta = paired_bootstrap_delta(
                    nonbasic_diff,
                    nonbasic.ravel(),
                    ids,
                )
                report[-1].update(
                    nonbasic_delta=nonbasic_delta.nats_per_draw,
                    nonbasic_pool_ci_low=nonbasic_delta.ci95[0],
                    nonbasic_pool_ci_high=nonbasic_delta.ci95[1],
                )

    for arm in scores:
        if arm != "format":
            compare(arm, "format")
    for arm, baseline in (
        ("b2", "b1"),
        ("color-bridge", "color"),
        ("b1-slot", "b1"),
        ("b2-slot", "b2"),
        ("b2-slot", "b1-slot"),
        ("b2-slot", "color-bridge"),
        ("b2-slot-md50", "b2-slot"),
    ):
        compare(arm, baseline)
    if "color" in scores and "b2" in scores:
        labels = guilds(rows[0], cards)
        for guild in np.unique(labels):
            use = labels == guild
            for seed in seeds:
                b2, color = scores["b2"][seed], scores["color"][seed]
                report.append(
                    {
                        "arm": "b2",
                        "baseline": "color",
                        "seed": seed,
                        "reveal": "pooled",
                        "guild": str(guild),
                        "pools": int(use.sum()),
                        "delta": float(
                            (b2.iwae_nll - color.iwae_nll)[:, use].sum()
                            / remaining[:, use].sum()
                        ),
                        "nonbasic_delta": (
                            float(
                                (b2.iwae_draws.nonbasic - color.iwae_draws.nonbasic)[
                                    :, use
                                ].sum()
                                / nonbasic[:, use].sum()
                            )
                            if nonbasic[:, use].sum()
                            else None
                        ),
                    }
                )
    return report


def publish_held_out(
    target: str,
    reveals: dict[int, RevealRows],
    cards: FormatCards,
    scores: ArmScores,
    exact: Mapping[str, np.ndarray],
    tracker: TrainingRun | None,
    progress: int,
) -> None:
    summary: list[ReportRow] = []
    remaining = np.stack([r.remaining for r in reveals.values()])
    print(f"\n{target.upper()} held-out IWAE nats/draw")
    print(
        f"{'Arm':<17}"
        + "".join(f"{f'K={k}':>8}" for k in reveals)
        + f"{'Pooled':>9} {'Basic':>9} {'Nonbasic':>9} {'Order KL':>9} {'CE basic':>9} {'CE other':>9}"
    )
    learned = {}
    display = dict(exact)
    for arm, seeds in scores.items():
        per_seed = [readout(score, reveals) for score in seeds.values()]
        for seed, entries in zip(seeds, per_seed, strict=True):
            summary.extend(
                {
                    "target": target,
                    "phase": "held-out",
                    "set": target,
                    "arm": arm,
                    "seed": seed,
                    **entry,
                }
                for entry in entries
            )
        learned[arm] = per_seed
        display[arm] = np.mean([s.iwae_nll for s in seeds.values()], axis=0)
    for arm, loss in display.items():
        per_k = loss.sum(axis=1) / remaining.sum(axis=1)
        line = (
            f"{arm:<17}"
            + "".join(f"{x:8.3f}" for x in per_k)
            + f"{loss.sum() / remaining.sum():9.3f}"
        )
        if arm in learned:
            for key in (
                "basic_nats_per_basic",
                "nonbasic_nats_per_nonbasic",
                "order_kl_nats_per_draw",
                "first_draw_basic_ce",
                "first_draw_nonbasic_ce",
            ):
                values = [
                    seed[-1][key] for seed in learned[arm] if seed[-1][key] is not None
                ]
                line += f"{np.mean(values):10.3f}" if values else f"{'—':>10}"
        else:
            summary.extend(
                {
                    "target": target,
                    "phase": "held-out",
                    "set": target,
                    "arm": arm,
                    "reveal": k,
                    "ordered_nats_per_draw": float(value),
                }
                for k, value in zip(reveals, per_k, strict=True)
            )
        print(line)
    deltas = contrasts(reveals, scores, cards)
    for delta in deltas:
        if "guild" in delta:
            print(
                f"{delta['guild']} B2 − color seed {delta['seed']}: {delta['delta']:+.3f} (n={delta['pools']})"
            )
        else:
            print(
                f"{delta['arm']} − {delta['baseline']} K={delta['reveal']} seed {delta['seed']}: "
                f"{delta['delta']:+.3f} [{delta['pool_ci_low']:+.3f}, {delta['pool_ci_high']:+.3f}]"
            )
    if tracker is not None:
        tracker.log(
            {
                f"eval/held_out_nats/{target}/{arm}": float(
                    display[arm].sum() / remaining.sum()
                )
                for arm in scores
            },
            fit_steps=progress,
        )
        tracker.log_table("eval/score_rows", summary, fit_steps=progress)
        tracker.log_table(
            "eval/paired_deltas",
            [
                {"target": target, "phase": "held-out", "set": target, **delta}
                for delta in deltas
            ],
            fit_steps=progress,
        )


def check_stop(tracker: TrainingRun | None) -> None:
    if tracker is not None and tracker.should_stop:
        raise Stopped()


def fit_checkpoints(
    config: Config,
    trainer: DeckHypothesisTrainer,
    paths: Mapping[int, Path],
    *,
    arm: str,
    seed: int,
    target: str,
    tracker: TrainingRun | None,
    progress: int,
) -> int:
    supervised = arm in READOUTS
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        trainer.optimizer, T_max=config.steps, eta_min=1e-4
    )
    for step, path in paths.items():
        metrics: dict[str, float] = {}
        n_steps = step - trainer.steps
        while trainer.steps < step:
            check_stop(tracker)
            count = min(200, step - trainer.steps)
            chunk = train_steps(
                trainer,
                steps=count,
                balance_members=arm != "target-native",
                scheduler=scheduler,
                stats_weight=STATS_WEIGHT if supervised else 0.0,
                balance_weight=BALANCE_WEIGHT if supervised else 0.0,
            )
            for name, value in chunk.items():
                metrics[name] = metrics.get(name, 0.0) + value * count / n_steps
            progress += count
        # Replay restores optimizer and scheduler state, not checkpoint bytes.
        # Etude records files in the run output by reference.
        if path.is_file():
            continue
        save_deck_hypothesizer(
            trainer.model,
            path,
            seen_games=trainer.buffer.num_games,
            seed=seed,
            fit_metrics=metrics,
        )
        if tracker is not None:
            tracker.log(
                {
                    **metrics,
                    "fit/target": target,
                    "fit/arm": arm,
                    "fit/seed": seed,
                    "fit/model_steps": step,
                },
                fit_steps=progress,
            )
            tracker.checkpoint(
                path,
                {"fit_steps": progress},
                role=f"{target}-{arm}-s{seed}",
                tags=(f"step-{step}",),
            )
    return progress


def select_checkpoint(
    paths: Mapping[int, Path],
    model_cards: FormatCards,
    dev_rows: Mapping[str, dict[int, RevealRows]],
    populations: Mapping[str, Population],
    *,
    arm: str,
    seed: int,
    target: str,
    config: Config,
    out: Path,
    tracker: TrainingRun | None,
) -> tuple[int, list[ReportRow]]:
    native = arm == "target-native"
    dev_perms = 2 if config.smoke else 4
    nats: dict[int, float] = {}
    readings: list[ReportRow] = []
    # TLA selects on target dev. Rotating union arms never see any target
    # dev; their native reference selects on its own in-domain dev.
    select_target = native or target == "tla"
    for step, checkpoint in paths.items():
        check_stop(tracker)
        model = None
        selected_loss = selected_draws = 0.0
        for i, (name, population) in enumerate(populations.items()):
            if native and name != target or not select_target and name == target:
                continue
            rows = dev_rows[name]
            path = out / f"step-{step}" / name / arm / f"seed-{seed}.npz"
            remaining = np.stack([row.remaining for row in rows.values()])
            if path.is_file():
                with np.load(path, allow_pickle=False) as saved:
                    losses = saved["iwae"]
            else:
                check_stop(tracker)
                if model is None:
                    model = load_deck_hypothesizer(
                        checkpoint, model_cards.format, device=config.device
                    )
                losses = np.stack(
                    [
                        model.order_bound_losses(
                            *bound_reveals(model, population.cards, row),
                            perms=dev_perms,
                            seed=0,
                            member=None if native else i,
                        )[1]
                        for row in rows.values()
                    ]
                )
                with atomic_output(path) as output:
                    np.savez_compressed(
                        output,
                        iwae=losses,
                        remaining=remaining,
                        reveals=np.array(tuple(rows)),
                        pool_ids=np.array(rows[0].pool_ids),
                    )
            draws = int(remaining.sum())
            nll = float(losses.sum())
            readings.append(
                {
                    "target": target,
                    "arm": arm,
                    "seed": seed,
                    "step": step,
                    "set": name,
                    "dev_iwae_nats_per_draw": nll / draws,
                    "pools": len(rows[0].pool_ids),
                }
            )
            if (name == target) == select_target:
                selected_loss += nll
                selected_draws += draws
        nats[step] = selected_loss / selected_draws
    selected = min(nats, key=lambda step: (nats[step], step))
    for row in readings:
        row["selected_step"] = selected
    print(
        f"{target} {arm} seed {seed} selected step {selected}: "
        f"{nats[selected]:.4f} dev IWAE nats/draw",
        flush=True,
    )
    return selected, readings


def run_fold(
    config: Config,
    target: str,
    populations: Mapping[str, Population],
    out: Path,
    tracker: TrainingRun | None,
    progress: int,
) -> int:
    union = format_cards(managym.format.Limited.of_boosters(list(SETS)))
    members = tuple(
        member_format(name, p.cards.format) for name, p in populations.items()
    )
    target_index = tuple(populations).index(target)
    fit, dev = fold_splits(populations, target, smoke=config.smoke)
    train = {name: examples if name != target else () for name, examples in fit.items()}
    mean = source_profile(populations, train)
    dev_rows = {
        name: reveal_rows(examples, populations[name].cards)
        for name, examples in development_examples(dev, target).items()
    }
    native = populations[target]
    selected_paths: dict[tuple[str, int], Path] = {}
    selection: list[ReportRow] = []
    for seed in config.seeds:
        for arm in arm_names(target):
            check_stop(tracker)
            is_native = arm == "target-native"
            cards = native.cards if is_native else union
            paths = {
                step: out / "models" / arm / f"seed-{seed}" / f"step-{step}.safetensors"
                for step in config.milestones
            }
            if paths[config.steps].is_file():
                print(f"Reusing {target} {arm} seed {seed} checkpoints", flush=True)
                progress += config.steps
            else:
                print(
                    f"Fitting {target} {arm} (seed {seed}, {config.steps} steps)",
                    flush=True,
                )
                trainer = prepare_fit(
                    cards,
                    {target: fit[target]} if is_native else train,
                    seed=seed,
                    device=config.device,
                    smoke=config.smoke,
                    members=() if is_native else members,
                    member_dropout=0.5 if arm == "b2-slot-md50" else MEMBER_DROPOUT,
                    archetypes=READOUTS.get(arm),
                    source_mean=mean,
                    unseen_member=None if is_native else target_index,
                )
                progress = fit_checkpoints(
                    config,
                    trainer,
                    paths,
                    arm=arm,
                    seed=seed,
                    target=target,
                    tracker=tracker,
                    progress=progress,
                )
                del trainer
            selected, readings = select_checkpoint(
                paths,
                cards,
                dev_rows,
                populations,
                arm=arm,
                seed=seed,
                target=target,
                config=config,
                out=out / "dev",
                tracker=tracker,
            )
            selected_paths[arm, seed] = paths[selected]
            selection.extend(readings)
    if tracker is not None:
        tracker.log_table("eval/checkpoint_selection", selection, fit_steps=progress)

    check_stop(tracker)
    held_out = reveal_rows(native.held_out(), native.cards)
    scores: ArmScores = {}
    # Source dev panels suffice for revealed-only transfer diagnostics. They
    # do not enter the final likelihood calculation on the target.
    diagnostic_rows = {**dev_rows, target: held_out}
    truth = {
        name: summarize(deck_stats(populations[name].cards), reveals[0].residual)
        for name, reveals in diagnostic_rows.items()
    }
    counts = {shape.prototypes for shape in READOUTS.values() if shape.prototypes}
    kmeans_nmi = {count: profile_kmeans_nmi(truth, count) for count in counts}
    diagnostics: list[ReportRow] = []
    for (arm, seed), path in selected_paths.items():
        check_stop(tracker)
        is_native = arm == "target-native"
        cards = native.cards if is_native else union
        model = load_deck_hypothesizer(path, cards.format, device=config.device)
        score = score_model(
            model,
            held_out,
            native.cards,
            perms=config.perms,
            member_index=None if is_native else target_index,
        )
        scores.setdefault(arm, {})[seed] = score
        record_scores(
            out / "held-out" / target / arm / f"seed-{seed}.npz", held_out, score
        )
        if arm in READOUTS:
            results = archetype_diagnostics(
                model,
                diagnostic_rows,
                populations,
                source_mean=mean,
                target=target,
                truth=truth,
                kmeans_nmi=kmeans_nmi,
            )
            diagnostics.extend(
                {"target": target, "arm": arm, "seed": seed, **row} for row in results
            )
            for row in results:
                if row["set"] in (target, "all"):
                    print(f"{target} {arm} seed {seed} revealed-only {row}")
        del model
    exact: dict[str, np.ndarray] = {}
    if target == "tla":
        references = {
            "Uniform": UniformDeckBelief(native.cards.format),
            "EM (64)": MixtureDeckBelief(
                fit_archetype_mixture(
                    np.stack([native.cards.counts(row.main) for row in native.train]),
                    native.cards.keys,
                    iterations=8 if config.smoke else 80,
                ),
                native.cards.format,
            ),
        }
        exact = {
            arm: exact_scores(belief, held_out) for arm, belief in references.items()
        }
        with atomic_output(out / "held-out" / target / "exact.npz") as output:
            np.savez_compressed(output, **exact)
    publish_held_out(target, held_out, native.cards, scores, exact, tracker, progress)
    if tracker is not None:
        tracker.log_table("eval/archetype_diagnostics", diagnostics, fit_steps=progress)
    return progress


def execute(config: Config, out: Path, tracker: TrainingRun | None = None) -> None:
    torch.set_num_threads(config.threads)
    populations = (
        smoke_populations()
        if config.smoke
        else corpus_populations(os.environ.get("ETUDE_INPUTS_DIR"))
    )
    progress = 0
    for target in config.targets:
        progress = run_fold(
            config, target, populations, out / target, tracker, progress
        )


def train(config: Config) -> None:
    with track(clocks=("fit_steps",), config=config, strict=True) as tracker:
        execute(config, tracker.out, tracker)


def training_jobs(revision: str | None = None) -> list[TrainingJob[Config]]:
    manifest = load_manifest()
    inputs = tuple(
        Input(
            name=corpus_input_name(name),
            key=f"sha256/{entry.sha256}",
            sha256=entry.sha256,
            size_bytes=entry.bytes,
            uri=(ROOT / path).as_uri(),
        )
        for name, path in CORPUS_PATHS.items()
        for entry in (manifest.files[path],)
    )
    return [
        TrainingJob(
            name=f"e0-{target}-s{seed}",
            train=train,
            config=Config(targets=(target,), seeds=(seed,)),
            smoke=Config(targets=(target,), seeds=(seed,), smoke=True, device="cpu"),
            seeds=(0,),
            repo=str(ROOT),
            revision=revision,
            setup=machine_setup(" --extra artifacts"),
            inputs=inputs,
            extras=("artifacts",),
            environment=tuple(
                Variable(name=key, value="1")
                for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS")
            ),
            max_hours=2.5 if target == "tla" else 1.5,
            max_usd=Decimal("0.75"),
            max_attempts=3,
        )
        for target in ("tla", "fdn", "vow", "fra")
        for seed in (SEEDS if target == "tla" else SEEDS[:2])
    ]


def report() -> Report:
    held_out = {
        target: Series(
            title=f"{target.upper()} held-out IWAE",
            unit="nats/draw",
            keys=tuple(
                f"eval/held_out_nats/{target}/{arm}" for arm in arm_names(target)
            ),
        )
        for target in reversed(SETS)
    }
    return Report(
        title="Can a deck prior recognize an archetype in a new set?",
        summary=(
            "Color information transferred to unseen TLA decks, but the revised "
            "bridge still needs a full held-out comparison of card likelihood."
        ),
        tier="experiment",
        verdict="open",
        tags=("belief", "deck-completion", "cross-set", "zero-shot", "tla"),
        revisit=(
            "Full held-out TLA results for the mass-conserving bridge",
            "Replication across optimizer seeds and held-out sets",
        ),
        lead=held_out["tla"].model_copy(
            update={
                "caption": "Held-out TLA loss tests whether better archetype guesses help predict the actual cards."
            }
        ),
        body=markdown_file("reports/cross_set_deck_belief.md"),
        clock="fit_steps",
        evals=(),
        perf=(),
        ml=(
            *held_out.values(),
            Series(
                title="Optimizer losses (successive fits)",
                keys=("deck_belief/loss", "deck_belief/freq_loss"),
            ),
            Series(
                title="Auxiliary readouts (successive fits)",
                keys=(
                    "deck_belief/stats_loss",
                    "deck_belief/color_loss",
                    "deck_belief/macro_loss",
                    "deck_belief/slot_loss",
                    "deck_belief/balance_loss",
                    "deck_belief/proto_entropy",
                ),
            ),
        ),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--smoke", action="store_true", help="use bounded synthetic CPU decks"
    )
    parser.add_argument("--target", choices=SETS, default="tla")
    parser.add_argument("--device", default="cuda")
    parser.add_argument(
        "--out", type=Path, help="keep results and reuse completed fits"
    )
    args = parser.parse_args()
    config = Config(
        targets=(args.target,),
        smoke=args.smoke,
        device="cpu" if args.smoke else args.device,
    )
    if args.out is not None:
        execute(config, args.out)
    else:
        with TemporaryDirectory(prefix="e0-deck-belief-") as out:
            execute(config, Path(out))


if __name__ == "__main__":
    main()
