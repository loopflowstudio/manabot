"""Compare TLA opponent-deck priors on frozen reveals and a closed decision."""

from __future__ import annotations

import argparse
from collections import Counter
from collections.abc import Mapping, Sequence
from decimal import Decimal
import json
from pathlib import Path
from typing import TYPE_CHECKING, Literal

from etude.jobs import TrainingJob, checkpoint_inputs_for
from etude.spec import Input
from etude.train.tracking import track
import numpy as np
from pydantic import Field

from experiments.tla_trophies import POOLS, ROOT, corpus_input, corpus_path, deck
from experiments.tla_trophies_kickstart import TEACHER
from manabot.belief.deck_belief import (
    DeckAxis,
    DeckBelief,
    FormatDeckBelief,
    deck_axis,
    deck_counts,
)
from manabot.belief.deck_data import (
    DeckSnapshot,
    DeckSnapshotPair,
    DeckSnapshotPlayer,
    collect_deck_snapshots,
    corpus_decks,
    read_deck_snapshots,
    reveal,
    reveal_at,
    validation_ids,
    write_deck_snapshots,
)
from manabot.belief.deck_fit import ScorableDeckBelief, score_deck_arm
from manabot.belief.deck_mixture import MixtureDeckBelief, fit_archetype_mixture
from manabot.belief.state import ViewerHistory
from manabot.data import file_entry, load_manifest
from manabot.infra.identity import StrictModel, file_sha256
from manabot.pools import Pool, PoolCorpus
from manabot.sim.search.deck_worlds import closed_flat_mc_scores
from manabot.verify.text_observation import keep_opening_hands
import managym
from managym.academy.card_faces import colors
from managym.decision import Observation, PublicCommitment

if TYPE_CHECKING:
    from manabot.backends.torch.deck_completion_fit import (
        DeckCompletionBatch,
        DeckExampleSource,
    )

REVEAL_COUNTS = (0, 4, 8, 12, 16, 20, 28)
DATA = ROOT / "experiments/data/deck_belief"
SNAPSHOTS = DATA / "snapshots.jsonl.gz"
COLLECTION_SEED = 0
type TrainingArm = Literal["uniform", "trajectory", "mix", "uniform-frozen"]
TRAINING_ARMS: tuple[TrainingArm, ...] = (
    "uniform",
    "trajectory",
    "mix",
    "uniform-frozen",
)


class TrainConfig(StrictModel):
    arm: TrainingArm
    steps: int = Field(default=3000, ge=1)
    batch_size: int = Field(default=64, ge=2, multiple_of=2)


def snapshot_inputs() -> tuple[Input, ...]:
    relative = str(SNAPSHOTS.relative_to(ROOT))
    entry = load_manifest().files.get(relative)
    if entry is None:
        if not SNAPSHOTS.is_file():
            return ()
        entry = file_entry(SNAPSHOTS)
    return (
        Input(
            name=SNAPSHOTS.name,
            key=f"sha256/{entry.sha256}",
            sha256=entry.sha256,
            size_bytes=entry.bytes,
            uri=SNAPSHOTS.as_uri(),
        ),
    )


def training_jobs(revision: str | None = None) -> list[TrainingJob]:
    pools = (corpus_input(),)
    snapshots = snapshot_inputs()
    return [
        TrainingJob(
            name=arm,
            train=train,
            config=TrainConfig(arm=arm),
            smoke=TrainConfig(arm=arm, steps=1, batch_size=4),
            inputs=(
                *pools,
                *(snapshots if arm in ("trajectory", "mix") else ()),
                *(
                    checkpoint_inputs_for(TEACHER, "teacher")
                    if arm == "uniform-frozen"
                    else ()
                ),
            ),
            seeds=(0, 1, 2),
            repo=str(ROOT),
            revision=revision,
            max_hours=0.5,
            max_usd=Decimal("0.80"),
            max_attempts=1,
        )
        for arm in TRAINING_ARMS
    ]


def uniform_validation(
    pools: Sequence[Pool], axis: DeckAxis, batch_size: int
) -> list[DeckCompletionBatch]:
    from manabot.backends.torch.deck_completion_fit import completion_batch

    rng = np.random.default_rng(0)
    deals = [reveal(pool.human_build, rng) for pool in pools]
    decks, _ = deck_counts([pool.human_build for pool in pools], axis.format)
    batches: list[DeckCompletionBatch] = []
    for size in (0, 12):
        known, _ = deck_counts(
            [reveal_at(cards, min(size, len(cards))).known_main for cards in deals],
            axis.format,
        )
        batches.extend(
            completion_batch(
                axis,
                decks[start : start + batch_size],
                known[start : start + batch_size],
            )
            for start in range(0, len(pools), batch_size)
        )
    return batches


def trajectory_examples(
    path: Path, pools: tuple[list[Pool], list[Pool]], axis: DeckAxis
) -> tuple[DeckExampleSource, DeckExampleSource]:
    from manabot.backends.torch.deck_completion_fit import snapshot_deck_examples

    fit_ids, val_ids = ({p.id for p in split} for split in pools)
    fit_rows: list[DeckSnapshot] = []
    validation_rows: list[DeckSnapshot] = []
    for row in read_deck_snapshots(path):
        seats = {row.target_pool_id, row.viewer_pool_id}
        if seats <= fit_ids:
            fit_rows.append(row)
        elif seats <= val_ids:
            validation_rows.append(row)
        else:
            raise ValueError(f"snapshot pair crosses corpus splits: {sorted(seats)}")

    def examples(
        split: Sequence[Pool], rows: Sequence[DeckSnapshot]
    ) -> DeckExampleSource:
        counts, _ = deck_counts([pool.human_build for pool in split], axis.format)
        return snapshot_deck_examples(
            rows,
            {pool.id: count for pool, count in zip(split, counts, strict=True)},
            axis,
        )

    return examples(pools[0], fit_rows), examples(pools[1], validation_rows)


def train(config: TrainConfig) -> None:
    import torch

    from manabot.backends.torch.checkpoint import load_checkpoint
    from manabot.backends.torch.deck_completion import (
        DeckCompleter,
        deck_completer_metadata,
        frozen_deck_completer,
        save_deck_completer,
    )
    from manabot.backends.torch.deck_completion_fit import (
        fit_deck_completer,
        mixed_deck_examples,
        uniform_deck_examples,
        validation_nats,
    )

    with track(clocks=["steps"], config=config) as run:
        torch.set_num_threads(2)
        torch.manual_seed(run.seed)
        path = run.input("pools.json")
        fit, validation = training_pools(PoolCorpus.read(path))
        fmt = managym.format.Limited.of_boosters(["tla"])
        axis = deck_axis(fmt)
        decks, _ = deck_counts([pool.human_build for pool in fit], fmt)
        uniform = uniform_deck_examples(decks, axis)
        uniform_checks = uniform_validation(validation, axis, config.batch_size)
        examples = uniform
        checks = uniform_checks
        if config.arm in ("trajectory", "mix"):
            try:
                snapshot_path = run.input(SNAPSHOTS.name)
            except ValueError as error:
                relative = SNAPSHOTS.relative_to(ROOT)
                raise ValueError(
                    f"missing {relative}. Run `uv run python -m experiments.deck_belief collect` "
                    f"or `uv run --extra artifacts python -m manabot.data fetch {relative}`."
                ) from error
            trajectory, validation_source = trajectory_examples(
                snapshot_path, (fit, validation), axis
            )
            examples = (
                trajectory
                if config.arm == "trajectory"
                else mixed_deck_examples(uniform, trajectory)
            )
            # Use the same distinct-state distribution as training. Fix the
            # draw across fits, with the same row count as the uniform check.
            rng = np.random.default_rng(0)
            trajectory_checks = [
                validation_source(rng, len(batch)) for batch in uniform_checks
            ]
            checks = (
                trajectory_checks
                if config.arm == "trajectory"
                else uniform_checks + trajectory_checks
            )

        encoder: Literal["scratch", "frozen"] = "scratch"
        if config.arm == "uniform-frozen":
            encoder = "frozen"
            teacher, _ = load_checkpoint(str(run.input("teacher")))
            model = frozen_deck_completer(fmt, teacher.semantic_cards, dropout=0.05)
        else:
            model = DeckCompleter(fmt, dropout=0.05)

        def check(step: int, nats: float) -> None:
            uniform_nats = (
                nats
                if checks is uniform_checks
                else validation_nats(model, uniform_checks)
            )
            run.log(
                {"validation/nats": nats, "validation/uniform_nats": uniform_nats},
                steps=step,
            )
            print(
                f"{config.arm}@{run.seed} step {step}: "
                f"{nats:.4f} validation nats/draw ({uniform_nats:.4f} uniform)",
                flush=True,
            )

        fit_result = fit_deck_completer(
            model,
            examples,
            checks,
            steps=config.steps,
            batch_size=config.batch_size,
            encoder=encoder,
            seed=run.seed,
            weight_decay=0.03,
            check=check,
        )
        metrics = {
            "validation_nats": fit_result.validation_nats,
            "uniform_validation_nats": validation_nats(model, uniform_checks),
            "best_step": float(fit_result.step),
            "fit_seconds": fit_result.seconds,
        }
        run.log(
            {f"fit/{key}": value for key, value in metrics.items()}, steps=config.steps
        )
        model.metadata = deck_completer_metadata(
            model,
            corpus_digest=file_sha256(path),
            encoder_arm=encoder,
            data_path="uniform" if encoder == "frozen" else config.arm,
            seed=run.seed,
            fit_metrics=metrics,
        )
        artifact = run.out / "deck-completer.safetensors"
        save_deck_completer(model, artifact)
        run.checkpoint(artifact, steps=config.steps, role="deck-completer")


def training_pools(corpus: PoolCorpus) -> tuple[list[Pool], list[Pool]]:
    train = [pool for pool in corpus.pools if pool.split == "train"]
    validation = validation_ids([pool.id for pool in train])
    return (
        [pool for pool in train if pool.id not in validation],
        [pool for pool in train if pool.id in validation],
    )


def snapshot_pairs(pools: Sequence[Pool]) -> list[DeckSnapshotPair]:
    """Use every target once, borrowing the first pool as the odd pool's viewer."""
    pairs: list[DeckSnapshotPair] = []
    for index in range(0, len(pools), 2):
        first = pools[index]
        has_partner = index + 1 < len(pools)
        second = pools[index + 1] if has_partner else pools[0]
        pairs.append(
            DeckSnapshotPair(
                (first.id, second.id),
                (deck(first).player(), deck(second).player()),
                (0, 1) if has_partner else (0,),
            )
        )
    return pairs


def heuristic_snapshot_players() -> tuple[DeckSnapshotPlayer, DeckSnapshotPlayer]:
    def player() -> DeckSnapshotPlayer:
        heuristic = managym.Heuristic(max_actions=64)

        def act(_env: managym.Env, obs: managym.Observation) -> int:
            return heuristic.select_action(obs)

        return act

    return (player(), player())


def collect(corpus: PoolCorpus, out: Path, *, corpus_digest: str) -> None:
    fit, validation = training_pools(corpus)
    rows: list[DeckSnapshot] = []
    timing: dict[str, object] = {
        "corpus_digest": corpus_digest,
        "seed": COLLECTION_SEED,
        "policy": "native heuristic",
        "managym": managym.__version__,
    }
    seed = COLLECTION_SEED
    for split, pools in (("fit", fit), ("validation", validation)):
        pairs = snapshot_pairs(pools)

        def progress(index: int) -> None:
            if index % 250 == 0:
                print(f"Collecting {split} games: {index}/{len(pairs)}", flush=True)

        result = collect_deck_snapshots(
            pairs, heuristic_snapshot_players, seed=seed, check=progress
        )
        seed += len(pairs)
        rows.extend(result.snapshots)
        print(
            f"{split}: {len(result.snapshots):,} snapshots in {result.seconds:.1f}s "
            f"({result.games} games, {result.errors} errors, {result.capped} capped)",
            flush=True,
        )
        timing[split] = {
            "seconds": result.seconds,
            "games": result.games,
            "errors": result.errors,
            "capped": result.capped,
            "snapshots": len(result.snapshots),
            "hidden_exile": sum(row.hidden_exile > 0 for row in result.snapshots),
            "targets": len({row.target_pool_id for row in result.snapshots}),
        }
    write_deck_snapshots(out, rows)
    sidecar = out.with_name("collection.json")
    sidecar.write_text(json.dumps(timing, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {out} and {sidecar}", flush=True)


def baselines(corpus: PoolCorpus) -> None:
    fmt = managym.format.Limited.of_boosters(["tla"])
    train = corpus_decks(corpus, "train")
    counts, keys = deck_counts([example.main for example in train], fmt)
    arms: dict[str, ScorableDeckBelief] = {"Uniform": FormatDeckBelief(fmt)}
    for components in (1, 64):
        mixture = fit_archetype_mixture(counts, keys, components=components)
        arms[f"EM ({components})"] = MixtureDeckBelief(mixture, fmt)

    rng = np.random.default_rng(0)
    shuffles = [
        reveal(example.main, rng) for example in corpus_decks(corpus, "held_out")
    ]
    print(f"Held-out nats per draw ({len(train):,} train, {len(shuffles):,} held out)")
    print(f"{'Known':>5}" + "".join(f"{name:>12}" for name in arms), flush=True)
    for known in REVEAL_COUNTS:
        # Every arm and reveal count sees prefixes of the same physical deals.
        reveals = [reveal_at(cards, known) for cards in shuffles]
        losses: list[str] = []
        for belief in arms.values():
            metrics = score_deck_arm(belief, reveals, samples=0)
            assert metrics.nats_per_draw is not None
            losses.append(f"{metrics.nats_per_draw:12.3f}")
        print(f"{known:5}" + "".join(losses), flush=True)

    show_closed_root(arms)


def show_closed_root(arms: Mapping[str, DeckBelief]) -> None:
    game = managym.Env(seed=42)
    players = [
        managym.authored_deck_setup("ur-lessons-vs-gw-allies", key)
        for key in ("ur_lessons", "gw_allies")
    ]
    obs, _ = game.reset(
        managym.GameSetup(players, decklists="closed", mana_payment=("auto", "auto"))
    )
    obs = keep_opening_hands(game, obs)
    # Play a land on each turn to reach cast/pass priority with a revealed Plains.
    for _ in range(3):
        play_land = next(
            index
            for index, offer in enumerate(obs.action_space.actions)
            if offer.action_type == managym.ActionEnum.PRIORITY_PLAY_LAND
        )
        obs = game.step(play_land)[0]

    viewer = obs.agent.player_index
    observation = Observation.from_json(game.semantic_observation_json(viewer))
    history = ViewerHistory.from_observation(observation)
    assert observation.decision is not None
    commitments = [
        PublicCommitment.from_payload(offer["public_commitment"])
        for offer in observation.decision.offers
    ]
    known = ", ".join(
        f"{count} {name}"
        for name, count in sorted(game.known_decklist(viewer).known_main.items())
    )
    print(f"\nClosed TLA root, turn {obs.turn.turn_number}, seat {viewer}")
    print(f"Known opponent main-deck cards: {known or 'none'}")

    definitions = {
        card["name"]: card
        for card in json.loads(managym.card_definitions_json())
        if not card["is_token"]
    }
    for arm, belief in arms.items():
        result = closed_flat_mc_scores(
            game, belief, history, decks=3, rollouts=4, seed=7
        )
        print(
            f"\n{arm} | ESS {result.ess:.2f} | {result.infeasible} infeasible | "
            f"{result.exhausted} exhausted | {result.simulations} rollouts, "
            f"{result.cap_hits} capped"
        )
        for index, sample in enumerate(result.batch.samples, start=1):
            lands = 0
            by_color: Counter[str] = Counter()
            for name, count in sample.deck.main.items():
                definition = definitions[name]
                if "Land" in definition["types"]["types"]:
                    lands += count
                else:
                    for color in colors(definition):
                        by_color[color] += count
            color_counts = " ".join(f"{color} {by_color[color]}" for color in "WUBRG")
            print(
                f"  Deck {index}: {lands} lands | nonland copies by color {color_counts}"
            )
        for commitment, score in zip(commitments, result.scores, strict=True):
            verb = commitment.kind.replace("_", " ").capitalize()
            action = f"{verb} {commitment.card}" if commitment.card else verb
            print(f"  {action}: {score:.3f}")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser(
        "baselines", help="score the three deck priors and show a closed root"
    )
    commands.add_parser(
        "collect", help="collect closed-game training and validation snapshots"
    )
    args = parser.parse_args(argv)
    path = corpus_path()
    if not path.is_file():
        parser.error(
            f"the trophy corpus {path} is missing. Fetch it with "
            f"`uv run --extra artifacts python -m manabot.data fetch {POOLS}`."
        )
    corpus = PoolCorpus.read(path)
    if args.command == "collect":
        collect(corpus, SNAPSHOTS, corpus_digest=file_sha256(path))
    else:
        baselines(corpus)


if __name__ == "__main__":
    main()
