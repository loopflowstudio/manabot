"""Compare TLA opponent-deck priors on frozen reveals and a closed decision."""

from __future__ import annotations

import argparse
from collections import Counter
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from decimal import Decimal
import json
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import perf_counter
from typing import TYPE_CHECKING, Literal

from etude.jobs import TrainingJob, checkpoint_inputs_for
from etude.spec import Input
from etude.storage import default_root
from etude.train.records import CheckpointRecord
from etude.train.tracking import track
import numpy as np
from pydantic import Field

from experiments.deck_belief_scores import (
    BASELINE,
    NAMED_CARDS,
    REVEAL_COUNTS,
    ROOT_BANDS,
    SAMPLE_COUNTS,
    DeckStatistics,
    HeldOutDeck,
    calibration_scores,
    density_tables,
    feasibility_at_root,
    known_bucket,
    uniform_rows,
)
from experiments.tla_trophies import POOLS, ROOT, corpus_input, corpus_path, deck
from experiments.tla_trophies_kickstart import TEACHER
from manabot.belief.deck_belief import (
    DeckAxis,
    DeckBelief,
    DeckEvidence,
    DeckFormat,
    FormatDeckBelief,
    deck_axis,
    deck_counts,
)
from manabot.belief.deck_completion import (
    LearnedDeckBelief,
    read_deck_completer_metadata,
)
from manabot.belief.deck_data import (
    DeckSnapshot,
    DeckSnapshotBatchPolicy,
    DeckSnapshotPair,
    DeckSnapshotRoot,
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
from manabot.infra.artifacts import StoredArtifact, materialize_artifact, verify_file
from manabot.infra.identity import StrictModel, file_sha256
from manabot.pools import Pool, PoolCorpus
from manabot.sim.search.deck_worlds import closed_flat_mc_scores
from manabot.verify.text_observation import keep_opening_hands
import managym
from managym.academy.card_faces import colors
from managym.decision import Observation, PublicCommitment
from managym.disclosure import DecklistDisclosure

if TYPE_CHECKING:
    from manabot.backends.torch.deck_completion_fit import (
        DeckCompletionBatch,
        DeckExampleSource,
    )

DATA = ROOT / "experiments/data/deck_belief"
SNAPSHOTS = DATA / "snapshots.jsonl.gz"
COLLECTION_SEED = 0
CHECKPOINT_NAME = "deck-completer.safetensors"
CALIBRATION_SEED_INDEX = 0
ROOT_WORLDS = 3
ROOT_ROLLOUTS = 4
ROOT_SEARCH_SEED = 7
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
        metadata = deck_completer_metadata(
            model,
            corpus_digest=file_sha256(path),
            encoder_arm=encoder,
            data_path="uniform" if encoder == "frozen" else config.arm,
            seed=run.seed,
            fit_metrics=metrics,
        )
        artifact = run.out / "deck-completer.safetensors"
        save_deck_completer(model, artifact, metadata)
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


class HeuristicSnapshotPolicy:
    """Keep independent heuristic state for both seats of one active game."""

    def __init__(self) -> None:
        self.heuristics = (
            managym.Heuristic(max_actions=64),
            managym.Heuristic(max_actions=64),
        )

    def reset(self) -> None:
        for heuristic in self.heuristics:
            heuristic.reset()

    def __call__(self, observations: Sequence[managym.Observation]) -> list[int]:
        (obs,) = observations
        return [self.heuristics[obs.agent.player_index].select_action(obs)]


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
    policy = HeuristicSnapshotPolicy()
    for split, pools in (("fit", fit), ("validation", validation)):
        pairs = snapshot_pairs(pools)

        def progress(index: int) -> None:
            policy.reset()
            if index % 250 == 0:
                print(f"Collecting {split} games: {index}/{len(pairs)}", flush=True)

        result = collect_deck_snapshots(pairs, policy, seed=seed, check=progress)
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


def training_deck_counts(
    corpus: PoolCorpus, fmt: DeckFormat
) -> tuple[np.ndarray, tuple[str, ...]]:
    return deck_counts([example.main for example in corpus_decks(corpus, "train")], fmt)


def baselines(corpus: PoolCorpus) -> None:
    fmt = managym.format.Limited.of_boosters(["tla"])
    counts, keys = training_deck_counts(corpus, fmt)
    arms: dict[str, ScorableDeckBelief] = {"Uniform": FormatDeckBelief(fmt)}
    for components in (1, 64):
        mixture = fit_archetype_mixture(counts, keys, components=components)
        arms[f"EM ({components})"] = MixtureDeckBelief(mixture, fmt)

    rng = np.random.default_rng(0)
    shuffles = [
        reveal(example.main, rng) for example in corpus_decks(corpus, "held_out")
    ]
    print(f"Held-out nats per draw ({len(counts):,} train, {len(shuffles):,} held out)")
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

    game, obs = authored_root("closed")
    show_closed_root(game, obs, arms, seed=ROOT_SEARCH_SEED)


def checkpoint_path(arm: TrainingArm, seed: int) -> Path:
    name = f"{arm}@{seed}"
    checkpoint = DATA / "checkpoints" / name / CHECKPOINT_NAME
    manifest = load_manifest()
    relative = checkpoint.relative_to(ROOT).as_posix()
    if checkpoint.is_file():
        entry = manifest.files.get(relative)
        if entry is None:
            raise ValueError(f"unregistered deck-completer checkpoint: {relative}")
        verify_file(checkpoint, entry.sha256, entry.bytes)
        return checkpoint

    run = default_root() / "deck-belief" / name
    receipt = run / "checkpoints/deck-completer.steps-3000.json"
    if not receipt.is_file():
        raise ValueError(
            f"missing deck-completer checkpoint {name}. Run "
            f"`uv run --extra artifacts python -m manabot.data fetch {relative}` "
            "or fit the corresponding local Etude job."
        )
    record = CheckpointRecord.model_validate_json(receipt.read_bytes())
    artifact = record.artifact
    if record.run != name or artifact.sha256 is None or artifact.size_bytes is None:
        raise ValueError(f"invalid Etude checkpoint receipt: {receipt}")
    local = run / "out" / CHECKPOINT_NAME
    verify_file(local, artifact.sha256, artifact.size_bytes)
    return local


def learned_arms(
    fmt: DeckFormat, corpus_digest: str, *, seeds: tuple[int, ...]
) -> tuple[dict[str, list[ScorableDeckBelief]], dict[str, list[dict[str, object]]]]:
    from manabot.backends.torch.deck_completion import load_deck_completer

    arms: dict[str, list[ScorableDeckBelief]] = {}
    fits: dict[str, list[dict[str, object]]] = {}
    for arm in TRAINING_ARMS:
        arms[arm], fits[arm] = [], []
        for seed in seeds:
            path = checkpoint_path(arm, seed)
            metadata = read_deck_completer_metadata(path)
            frozen = arm == "uniform-frozen"
            if (
                metadata.corpus_digest != corpus_digest
                or metadata.seed != seed
                or metadata.encoder_arm != ("frozen" if frozen else "scratch")
                or metadata.data_path != ("uniform" if frozen else arm)
            ):
                raise ValueError(f"{arm}@{seed} checkpoint belongs to another fit")
            arms[arm].append(LearnedDeckBelief(load_deck_completer(path, fmt), fmt))
            fits[arm].append(
                {
                    "run": f"deck-belief/{arm}@{seed}",
                    "seed": seed,
                    "sha256": file_sha256(path),
                    **metadata.fit_metrics,
                }
            )
    return arms, fits


@contextmanager
def w64_snapshot_policy() -> Iterator[DeckSnapshotBatchPolicy]:
    from manabot.backends.torch.checkpoint import load_checkpoint

    artifact = TEACHER.artifact
    assert artifact.sha256 is not None and artifact.size_bytes is not None
    path = materialize_artifact(
        StoredArtifact(
            uri=artifact.uri, sha256=artifact.sha256, bytes=artifact.size_bytes
        )
    )
    agent, space = load_checkpoint(str(path), live_tokens=True)
    with agent.inference_scope() as scope:

        def act(observations: Sequence[managym.Observation]) -> list[int]:
            batch = managym.encode_observation_batch(
                observations, space.layout, space.config.action_overflow
            )
            return scope.infer(batch).logits.argmax(axis=1).tolist()

        yield act


def held_out_games(
    pools: Sequence[Pool],
    decks: Mapping[str, managym.Deck],
    axis: DeckAxis,
    beliefs: Mapping[str, DeckBelief],
    *,
    policy_name: str,
    policy: DeckSnapshotBatchPolicy | None = None,
) -> tuple[list[HeldOutDeck], dict[str, object], dict[str, object]]:
    feasibility: dict[str, Counter[str]] = {name: Counter() for name in beliefs}
    feasibility_seconds = 0.0
    heuristic = None
    batch_size = 16
    if policy is None:
        heuristic = HeuristicSnapshotPolicy()
        policy = heuristic
        batch_size = 1

    def inspect(root: DeckSnapshotRoot) -> None:
        nonlocal feasibility_seconds
        start = perf_counter()
        feasibility_at_root(root, beliefs, feasibility)
        feasibility_seconds += perf_counter() - start

    def check(index: int) -> None:
        if heuristic is not None:
            heuristic.reset()
        if index % 32 == 0:
            print(f"  {policy_name} game {index}/{len(pairs)}", flush=True)

    pairs = snapshot_pairs(pools)
    collected = collect_deck_snapshots(
        pairs,
        policy,
        batch_size=batch_size,
        seed=COLLECTION_SEED,
        check=check,
        root_bands=ROOT_BANDS,
        inspect=inspect,
    )
    rows = []
    for row in collected.snapshots:
        if row.hidden_exile:
            continue
        deck = decks[row.target_pool_id]
        main, side = deck.main, deck.sideboard
        if any(n > main.get(name, 0) for name, n in row.known_main.items()) or any(
            n > side.get(name, 0) for name, n in row.known_sideboard.items()
        ):
            raise ValueError(f"invalid viewer evidence about pool {row.target_pool_id}")
        evidence = DeckEvidence(
            axis.format_identity,
            sum(main.values()),
            sum(side.values()),
            row.known_main,
            row.known_sideboard,
        )
        residual = dict(Counter(main) - Counter(row.known_main))
        rows.append(
            HeldOutDeck(
                row.target_pool_id, sum(row.known_main.values()), evidence, residual
            )
        )
    return (
        rows,
        {
            "seconds": collected.seconds,
            "feasibility_seconds": feasibility_seconds,
            "games": collected.games,
            "errors": collected.errors,
            "capped": collected.capped,
            "snapshots": len(collected.snapshots),
            "hidden_exile": len(collected.snapshots) - len(rows),
            "pools": len({row.target_pool_id for row in collected.snapshots}),
        },
        {name: dict(counts) for name, counts in feasibility.items()},
    )


def score_surface(
    arms: Mapping[str, Sequence[ScorableDeckBelief]],
    rows: list[HeldOutDeck],
    axis: DeckAxis,
    *,
    real_games: bool,
) -> dict[str, object]:
    from dataclasses import replace

    statistics = DeckStatistics.from_format(axis)
    buckets, pooled = density_tables(
        arms,
        [replace(row, known=known_bucket(row.known)) for row in rows]
        if real_games
        else rows,
    )
    calibration = {}
    for k in SAMPLE_COUNTS:
        by_pool: dict[str, HeldOutDeck] = {}
        for row in rows:
            if row.known == k and row.evidence.remaining_main:
                by_pool.setdefault(row.pool_id, row)
        seed_zero = {}
        for name, beliefs in arms.items():
            print(f"  Calibration {name} K={k}: {len(by_pool):,} roots", flush=True)
            if by_pool:
                seed_zero[name] = calibration_scores(
                    beliefs[CALIBRATION_SEED_INDEX],
                    list(by_pool.values()),
                    axis,
                    statistics,
                )
        calibration[k] = seed_zero
    return {"buckets": buckets, "pooled": pooled, "calibration": calibration}


def score(corpus: PoolCorpus, corpus_digest: str, out: Path) -> None:
    import torch

    torch.set_num_threads(1)
    collection = SNAPSHOTS.with_name("collection.json")
    if not collection.is_file():
        relative = collection.relative_to(ROOT)
        raise ValueError(
            f"missing {relative}. Run `uv run --extra artifacts python -m manabot.data "
            f"fetch {relative}` or collect the training snapshots."
        )
    training_collection = json.loads(collection.read_text(encoding="utf-8"))
    if training_collection["corpus_digest"] != corpus_digest:
        raise ValueError("training collection belongs to another trophy corpus")

    fmt = managym.format.Limited.of_boosters(["tla"])
    axis = deck_axis(fmt)
    arms, fits = learned_arms(fmt, corpus_digest, seeds=(0, 1, 2))
    started = perf_counter()
    counts, keys = training_deck_counts(corpus, fmt)
    mixture = fit_archetype_mixture(counts, keys)
    arms = {BASELINE: [MixtureDeckBelief(mixture, fmt)], **arms}
    baseline = {"fit_seconds": perf_counter() - started, "train_pools": len(counts)}
    beliefs = {name: models[CALIBRATION_SEED_INDEX] for name, models in arms.items()}
    pools = [pool for pool in corpus.pools if pool.split == "held_out"]
    decks = {pool.id: deck(pool) for pool in pools}
    print(f"Scoring uniform prefixes on {len(pools):,} held-out pools", flush=True)
    surfaces = {
        "uniform": score_surface(
            arms, uniform_rows(decks, axis), axis, real_games=False
        )
    }
    for name in ("heuristic", "w64"):
        print(f"Collecting {name} held-out closed games", flush=True)
        if name == "w64":
            with w64_snapshot_policy() as policy:
                rows, timing, feasibility = held_out_games(
                    pools, decks, axis, beliefs, policy_name=name, policy=policy
                )
        else:
            rows, timing, feasibility = held_out_games(
                pools, decks, axis, beliefs, policy_name=name
            )
        if timing["pools"] != len(pools):
            raise ValueError(
                f"{name} games did not cover every held-out pool: {timing}"
            )
        surfaces[name] = {
            **score_surface(arms, rows, axis, real_games=True),
            "collection": timing,
            "feasibility": feasibility,
        }
    result = {
        "corpus_sha256": corpus_digest,
        "teacher": TEACHER.artifact.sha256,
        "held_out_pools": len(pools),
        "named_cards": NAMED_CARDS,
        "training_collection": training_collection,
        "mixture": baseline,
        "fits": fits,
        "surfaces": surfaces,
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(
        mode="w", dir=out.parent, encoding="utf-8", delete=False
    ) as stream:
        staging = Path(stream.name)
        try:
            json.dump(result, stream, indent=2, allow_nan=False)
            stream.write("\n")
            stream.close()
            staging.replace(out)
        finally:
            staging.unlink(missing_ok=True)
    print(f"Wrote {out}", flush=True)


def authored_root(
    decklists: DecklistDisclosure,
) -> tuple[managym.Env, managym.Observation]:
    game = managym.Env(seed=42)
    players = [
        managym.authored_deck_setup("ur-lessons-vs-gw-allies", key)
        for key in ("ur_lessons", "gw_allies")
    ]
    obs, _ = game.reset(
        managym.GameSetup(players, decklists=decklists, mana_payment=("auto", "auto"))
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
    return game, obs


def root_commitments(observation: Observation) -> tuple[PublicCommitment, ...]:
    assert observation.decision is not None
    return tuple(
        PublicCommitment.from_payload(offer["public_commitment"])
        for offer in observation.decision.offers
    )


def show_action_scores(
    commitments: Sequence[PublicCommitment], scores: Sequence[float]
) -> None:
    for commitment, score in zip(commitments, scores, strict=True):
        verb = commitment.kind.replace("_", " ").capitalize()
        action = f"{verb} {commitment.card}" if commitment.card else verb
        print(f"  {action}: {score:.3f}")


def show_closed_root(
    game: managym.Env,
    obs: managym.Observation,
    arms: Mapping[str, DeckBelief],
    *,
    seed: int,
) -> None:
    viewer = obs.agent.player_index
    observation = Observation.from_json(game.semantic_observation_json(viewer))
    history = ViewerHistory.from_observation(observation)
    commitments = root_commitments(observation)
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
            game, belief, history, decks=ROOT_WORLDS, rollouts=ROOT_ROLLOUTS, seed=seed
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
        show_action_scores(commitments, result.scores)


def demo(corpus: PoolCorpus, corpus_digest: str, *, seed: int) -> None:
    if not 0 <= seed < 2**64:
        raise ValueError("--seed must be an unsigned 64-bit integer")
    fmt = managym.format.Limited.of_boosters(["tla"])
    learned, _ = learned_arms(fmt, corpus_digest, seeds=(0,))
    mixture = fit_archetype_mixture(*training_deck_counts(corpus, fmt))
    beliefs: dict[str, DeckBelief] = {
        "Uniform": FormatDeckBelief(fmt),
        BASELINE: MixtureDeckBelief(mixture, fmt),
        **{f"{name}@0": models[0] for name, models in learned.items()},
    }

    game, obs = authored_root("closed")
    show_closed_root(game, obs, beliefs, seed=seed)

    open_game, open_obs = authored_root("open")
    viewer = open_obs.agent.player_index
    observation = Observation.from_json(open_game.semantic_observation_json(viewer))
    scores, simulations, caps = open_game.flat_mc_scores(
        ROOT_WORLDS, ROOT_ROLLOUTS, seed
    )
    print(f"\nOpen-decklist ceiling | {simulations} rollouts, {caps} capped")
    show_action_scores(root_commitments(observation), scores)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser(
        "baselines", help="score the three deck priors and show a closed root"
    )
    commands.add_parser(
        "collect", help="collect closed-game training and validation snapshots"
    )
    scoring = commands.add_parser(
        "score", help="evaluate every belief on held-out TLA pools"
    )
    scoring.add_argument("--out", type=Path, default=DATA / "scores.json")
    demo_parser = commands.add_parser(
        "demo", help="compare closed deck beliefs with the open-decklist ceiling"
    )
    demo_parser.add_argument(
        "--seed",
        type=int,
        default=ROOT_SEARCH_SEED,
        help="deck sampling and rollout seed",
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
    elif args.command in ("score", "demo"):
        try:
            corpus_digest = file_sha256(path)
            if args.command == "score":
                score(corpus, corpus_digest, args.out)
            else:
                demo(corpus, corpus_digest, seed=args.seed)
        except ValueError as error:
            parser.error(str(error))
    else:
        baselines(corpus)


if __name__ == "__main__":
    main()
