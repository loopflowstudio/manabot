"""Fit and score a conditional opponent hand predictor on closed TLA games."""

import argparse
from collections.abc import Iterator
from dataclasses import dataclass
from itertools import batched
from pathlib import Path
from time import perf_counter
from typing import Literal

from etude.report import Report, markdown_file
import numpy as np
import torch

from experiments.deck_belief import play_and_record_closed_games, training_pools
from experiments.tla_frontier import OBSERVATION, SMALL, model as frontier_model
from experiments.tla_trophies import POOLS, ROOT, corpus_path
from manabot.backends.torch.hand_prediction import (
    HandEncoding,
    OpponentHandPredictor,
    load_hand_predictor,
    save_hand_predictor,
)
from manabot.backends.torch.hand_prediction_fit import train_steps
from manabot.backends.torch.policy import ObjectEncoder
from manabot.belief.deck_belief import (
    UniformDeckBelief,
    deck_evidence,
    format_cards,
)
from manabot.belief.deck_gameplay import JournalCursor, replay_closed_game
from manabot.belief.hand_prediction import (
    HandBeliefTraining,
    HandInputs,
    HandLikelihood,
    LearnedHandBelief,
    draw_hidden_hands,
    hand_catalog,
    hand_likelihood,
    physical_hand_nll,
)
from manabot.belief.hand_trajectories import (
    HandTrajectory,
    HandTrajectoryRoot,
    extract_hand_trajectory,
)
from manabot.belief.state import ViewerHistory
from manabot.env.observation import ObservationSpace
from manabot.infra.files import atomic_json
from manabot.policy.spans import ObservationSelection
from manabot.pools import PoolCorpus
from manabot.sim.search.deck_worlds import closed_flat_mc_scores, hypothesized_worlds
from manabot.verify.text_observation import keep_opening_hands
import managym
from managym.decision import DecisionFrame, Observation
from managym.recording import GameInputs

LIVE_DIR = ROOT / "experiments/data/hand_belief/live_run"
CHECKPOINT = "opponent-hand-predictor.safetensors"
TURNS = ("1–3", "4–6", "7+")


@dataclass(frozen=True)
class JournalTrajectory:
    game: GameInputs
    skip_trivial: bool
    trajectory: HandTrajectory


@dataclass(frozen=True)
class ScoredRoot:
    game_key: str
    bucket: str
    hidden_cards: int
    nll: tuple[float, float, float]
    exact: bool


def turn_bucket(turn: int) -> str:
    return TURNS[0 if turn <= 3 else 1 if turn <= 6 else 2]


def journal_roots(
    games_dir: Path,
    space: ObservationSpace,
    rng: np.random.Generator,
) -> Iterator[JournalTrajectory]:
    _, games = JournalCursor().read_new_games(games_dir)
    for key, game, skip_trivial in games:
        trajectory = extract_hand_trajectory(
            game, space, game_key=key, rng=rng, skip_trivial=skip_trivial
        )
        if trajectory is not None:
            yield JournalTrajectory(game, skip_trivial, trajectory)


@torch.no_grad()
def encode_roots(
    model: OpponentHandPredictor, roots: list[tuple[str, HandTrajectoryRoot]]
) -> HandEncoding:
    catalog = hand_catalog().by_key
    definition_ids = np.asarray(
        sorted(
            {
                catalog[key].definition_id
                for _, root in roots
                for key in root.conditions.keys
            }
        )
    )
    contexts = []
    definitions = None
    for chunk in batched(roots, 16):
        rows = ObservationSelection.concatenate([root.observation for _, root in chunk])
        encoded = model.encode_for_sampling(rows, definition_ids)
        contexts.append(encoded.context)
        # Every chunk covers the same scoring cards. Keep one catalog for all roots.
        if definitions is None:
            definitions = encoded.definitions
    if definitions is None:
        raise ValueError("hand scoring needs at least one root")
    return HandEncoding(torch.cat(contexts), definitions)


def shuffled_indices(
    roots: list[tuple[str, HandTrajectoryRoot]], rng: np.random.Generator
) -> np.ndarray:
    """Shuffle observations across games within each turn bucket."""
    shuffled = np.empty(len(roots), dtype=np.int64)
    game_keys = np.array([key for key, _ in roots])
    buckets = np.array([turn_bucket(root.turn) for _, root in roots])
    for bucket in TURNS:
        rows = np.flatnonzero(buckets == bucket)
        for i in rows:
            other_games = rows[game_keys[rows] != game_keys[i]]
            # A small smoke may have only one game in a late bucket.
            if not len(other_games):
                other_games = np.flatnonzero(game_keys != game_keys[i])
            shuffled[i] = rng.choice(other_games)
    return shuffled


def score_held_out(
    model: OpponentHandPredictor,
    games: list[JournalTrajectory],
    rng: np.random.Generator,
) -> tuple[list[ScoredRoot], int, int]:
    trajectories = [entry.trajectory for entry in games if entry.trajectory.roots]
    if len(trajectories) < 2:
        raise ValueError("hand scoring needs at least two held-out games with roots")
    roots = [(game.game_key, root) for game in trajectories for root in game.roots]
    encoded = encode_roots(model, roots)
    shuffled = shuffled_indices(roots, rng)
    scores = []
    drawn: dict[tuple[str, int], dict[str, int]] = {}
    for index, (key, root) in enumerate(roots):
        conditions = root.conditions
        available = conditions.available
        inputs = HandInputs.batch([conditions])

        def log_probabilities(row: int, partial: np.ndarray) -> np.ndarray:
            return model.next_card(
                encoded, np.full(len(partial), row, dtype=np.int64), inputs, partial
            )

        seed = int(rng.integers(2**63))

        def likelihood(row: int) -> HandLikelihood:
            return hand_likelihood(
                available,
                root.target,
                lambda partial: log_probabilities(row, partial),
                rng=np.random.default_rng(seed),
            )

        actual = likelihood(index)
        control = likelihood(int(shuffled[index]))
        size = conditions.hidden_size
        scores.append(
            ScoredRoot(
                key,
                turn_bucket(root.turn),
                size,
                (physical_hand_nll(available, root.target), actual.nll, control.nll),
                actual.exact,
            )
        )
        sampled = (
            draw_hidden_hands(
                available[None],
                np.array([size]),
                lambda _, partial: log_probabilities(index, partial),
                rng,
            )[0]
            + conditions.known_hand
        )
        drawn[key, root.decision_index] = dict(conditions.hand_counts(sampled))
    opened = materialized_count(games, drawn, rng)
    return scores, opened, len(drawn)


def materialized_count(
    games: list[JournalTrajectory],
    drawn: dict[tuple[str, int], dict[str, int]],
    rng: np.random.Generator,
) -> int:
    """Admit each scored root's sampled hand through the native engine."""
    opened = 0
    for entry in games:
        game = entry.game
        for index, env, obs, _ in replay_closed_game(
            game, skip_trivial=entry.skip_trivial
        ):
            draw = drawn.get((entry.trajectory.game_key, index))
            if draw is None:
                continue
            viewer = obs.agent.player_index
            opponent = game.players[1 - viewer]
            seed = int(rng.integers(2**63))
            try:
                branch = env.hypothesize_decklist(
                    env.known_decklist(viewer),
                    managym.Deck(opponent.decklist, opponent.sideboard),
                    seed,
                )
                world = branch.materialize_sampled_hand(
                    viewer, branch.hidden_hand_constraints_json(viewer), draw, seed
                )
            except managym.AgentError:
                continue
            if dict(world.hand_snapshot(1 - viewer).cards) != draw:
                raise ValueError("materialized world does not contain the sampled hand")
            opened += 1
    return opened


def score_table(
    rows: list[ScoredRoot], rng: np.random.Generator
) -> list[dict[str, object]]:
    table = []
    for bucket in ("all", *TURNS):
        blocks: dict[str, np.ndarray] = {}
        chosen = [row for row in rows if bucket == "all" or row.bucket == bucket]
        if not chosen:
            continue
        for row in chosen:
            block = blocks.setdefault(row.game_key, np.zeros(4))
            block += (row.hidden_cards, *row.nll)
        totals = np.stack(list(blocks.values()))
        n_games = len(totals)
        indices = rng.integers(n_games, size=(1_000, n_games))
        replicates = totals[indices].sum(axis=1)
        overall = totals.sum(axis=0)
        density = overall[1:] / overall[0]
        nll = replicates[:, 1:] / replicates[:, :1]
        deltas = nll[:, [1, 2, 1]] - nll[:, [0, 0, 2]]
        intervals = np.quantile(deltas, [0.025, 0.975], axis=0)
        physical, predictor, shuffled = density.tolist()
        table.append(
            {
                "turns": bucket,
                "games": n_games,
                "roots": len(chosen),
                "hidden_cards": int(overall[0]),
                "exact_roots": sum(row.exact for row in chosen),
                "physical": physical,
                "predictor": predictor,
                "shuffled": shuffled,
                "predictor_minus_physical": predictor - physical,
                "shuffled_minus_physical": shuffled - physical,
                "predictor_delta_95": intervals[:, 0].tolist(),
                "shuffled_delta_95": intervals[:, 1].tolist(),
                "predictor_minus_shuffled": predictor - shuffled,
                "predictor_minus_shuffled_95": intervals[:, 2].tolist(),
            }
        )
    return table


def live(
    corpus: PoolCorpus,
    *,
    games: int,
    steps: int,
    policy: Literal["heuristic", "w64"],
    device: str,
    seed: int,
    out: Path,
    held_out_games: int,
) -> None:
    started = perf_counter()
    torch.set_num_threads(2)
    torch.random.default_generator.manual_seed(seed)
    training_seed, evaluation_seed = np.random.SeedSequence(seed).spawn(2)
    train_rng = np.random.default_rng(training_seed)
    held_rng = np.random.default_rng(evaluation_seed)
    space = ObservationSpace(OBSERVATION)
    train_pools, _ = training_pools(corpus)
    held_pools = [pool for pool in corpus.pools if pool.split == "held_out"]
    if min(len(train_pools), len(held_pools)) < 2:
        raise ValueError("both closed-game splits need at least two pools")

    train_dir, held_dir = out / "train", out / "held_out"
    print(f"Playing {games} closed TLA games for training", flush=True)
    train_stats = play_and_record_closed_games(
        train_pools,
        train_dir / "games.jsonl",
        num_games=games,
        policy_kind=policy,
        seed=seed,
    )
    training_roots = []
    training_games = train_overflows = 0
    for entry in journal_roots(train_dir, space, train_rng):
        trajectory = entry.trajectory
        training_roots.extend(trajectory.roots)
        training_games += bool(trajectory.roots)
        train_overflows += trajectory.capacity_overflows
    root_count = len(training_roots)
    print(f"Fitting on {root_count} roots from {training_games} games", flush=True)
    settings = HandBeliefTraining()
    model = OpponentHandPredictor(
        ObjectEncoder(space, settings.encoder_config(frontier_model(SMALL)))
    ).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=settings.learning_rate,
        weight_decay=settings.weight_decay,
    )
    loss = train_steps(model, optimizer, training_roots, train_rng, steps=steps)
    del training_roots
    path = out / CHECKPOINT
    save_hand_predictor(model, path)
    model = load_hand_predictor(path, device=device)

    print(f"Playing {held_out_games} closed TLA games for scoring", flush=True)
    held_stats = play_and_record_closed_games(
        held_pools,
        held_dir / "games.jsonl",
        num_games=held_out_games,
        policy_kind=policy,
        seed=int(held_rng.integers(2**63)),
    )
    held = list(journal_roots(held_dir, space, held_rng))
    rows, opened, attempted = score_held_out(model, held, held_rng)
    table = score_table(rows, held_rng)
    print(
        f"Nats per unknown hand card ({sum(row.exact for row in rows)}/{len(rows)} roots exact)"
    )
    print(
        "Turns   Cards    Physical   Predictor   Shuffled   Predictor delta (95% interval)"
    )
    for row in table:
        low, high = row["predictor_delta_95"]
        print(
            f"{row['turns']:>5}  {row['hidden_cards']:>6}  {row['physical']:>10.4f}  "
            f"{row['predictor']:>10.4f}  {row['shuffled']:>9.4f}  "
            f"{row['predictor_minus_physical']:+.4f} [{low:+.4f}, {high:+.4f}]"
        )
    print(f"Materialized {opened}/{attempted} sampled hands")
    atomic_json(
        out / "hand_scores.json",
        {
            "seed": seed,
            "steps": steps,
            "device": device,
            "policy": policy,
            "train": train_stats,
            "held_out": held_stats,
            "training_roots": root_count,
            "capacity_overflows": {
                "train": train_overflows,
                "held_out": sum(entry.trajectory.capacity_overflows for entry in held),
            },
            "train_cross_entropy": loss,
            "seconds": perf_counter() - started,
            "scores": table,
            "worlds_materialized": opened,
            "worlds_attempted": attempted,
            "materialization_share": opened / attempted,
        },
    )


def show_counts(counts: dict[str, int]) -> str:
    return ", ".join(f"{count}× {name}" for name, count in sorted(counts.items()))


def demo(checkpoint: Path, seed: int, device: str) -> None:
    """Compare physical and predicted hands for the same three closed decks."""
    torch.set_num_threads(2)
    fmt = managym.format.Limited.of_boosters(["tla"])
    decks = UniformDeckBelief(fmt)
    basic_names = format_cards(fmt).padding_basics
    model = load_hand_predictor(checkpoint, device=device)
    hands = LearnedHandBelief(model)
    config = model.observation_space.config
    engine = managym.Env(
        seed=seed,
        decision_memory=bool(config.max_decision_records),
        decision_memory_include_own=config.decision_memory_include_own,
    )
    players = [
        managym.authored_deck_setup("ur-lessons-vs-gw-allies", key)
        for key in ("ur_lessons", "gw_allies")
    ]
    obs, _ = engine.reset(managym.GameSetup(players, decklists="closed"))
    obs = keep_opening_hands(engine, obs)
    viewer = obs.agent.player_index
    history = ViewerHistory.from_observation(
        Observation.from_json(engine.semantic_observation_json(viewer))
    )
    evidence = deck_evidence(engine, history, fmt)
    batch = decks.sample(evidence, count=3, seed=seed)
    physical = hypothesized_worlds(engine, batch, fmt, seed=seed)
    predicted = hypothesized_worlds(engine, batch, fmt, seed=seed, hands=hands)
    predicted_by_seed = {world.deal_seed: world for world in predicted.worlds}
    for index, world in enumerate(physical.worlds, 1):
        main = world.sample.deck.main
        basics = {name: count for name, count in main.items() if name in basic_names}
        print(f"World {index} · {sum(main.values())} cards, {len(main)} distinct")
        print(f"  Basics     {show_counts(basics) or 'none'}")
        print(
            f"  Physical   {show_counts(world.engine.hand_snapshot(1 - viewer).cards)}"
        )
        learned = predicted_by_seed.get(world.deal_seed)
        if learned is None:
            print("  Predictor  infeasible")
        else:
            counts = learned.engine.hand_snapshot(1 - viewer).cards
            arm = "Predictor" if learned.hand is not None else "Native deal"
            print(f"  {arm:<10} {show_counts(counts)}")
    print(
        f"Materialized {len(predicted.worlds) - predicted.native_worlds}/{len(batch.samples)} predicted hands"
    )

    baseline = closed_flat_mc_scores(
        engine, decks, history, decks=3, rollouts=2, seed=seed, max_steps=120
    )
    learned_scores = closed_flat_mc_scores(
        engine,
        decks,
        history,
        decks=3,
        rollouts=2,
        seed=seed,
        max_steps=120,
        hands=hands,
    )
    print("Physical  Predictor  Action")
    frame = DecisionFrame.from_json(engine.semantic_decision_frame_json())
    for prior, learned_score, offer in zip(
        baseline.scores, learned_scores.scores, frame.offers, strict=True
    ):
        card = (offer["public_commitment"] or {}).get("card", "")
        action = f"{offer['verb'].replace('_', ' ').capitalize()} {card}".strip()
        print(f"{prior:>8.3f}  {learned_score:>9.3f}  {action}")


def report() -> Report:
    return Report(
        title="What is the opponent still holding?",
        summary=(
            "With the true TLA deck known, learned hand beliefs beat a physical "
            "deal by 0.2367 nats per unknown card, mostly after turn six."
        ),
        tier="experiment",
        verdict="kept",
        tags=("tla", "belief", "hand-prediction", "hidden-information"),
        revisit=(
            "Replicate across seeds and learned opponents",
            "Paired search strength with both deck and hand beliefs",
            "Decision memory against the shuffled-observation control",
        ),
        body=markdown_file("reports/hand_belief.md"),
        evals=(),
        perf=(),
        ml=(),
    )


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser(
        "live", help="fit on closed games and score held-out hands"
    )
    run.add_argument("--games", type=int, default=1200)
    run.add_argument("--steps", type=int, default=2000)
    run.add_argument("--device", default="mps")
    run.add_argument("--policy", choices=("heuristic", "w64"), default="heuristic")
    run.add_argument("--seed", type=int, default=0)
    run.add_argument("--out", type=Path, default=LIVE_DIR)
    run.add_argument("--held-out-games", type=int, default=24)
    show = commands.add_parser("demo", help="show sampled hands and fixed-world scores")
    show.add_argument("--checkpoint", type=Path, default=LIVE_DIR / CHECKPOINT)
    show.add_argument("--seed", type=int, default=7)
    show.add_argument("--device", default="cpu")
    args = parser.parse_args(argv)
    if args.command == "demo":
        if not args.checkpoint.is_file():
            show.error(
                f"no hand predictor checkpoint at {args.checkpoint}; "
                "run `live` first or pass --checkpoint"
            )
        demo(args.checkpoint, args.seed, args.device)
        return
    if args.games < 1 or args.steps < 1 or args.held_out_games < 2:
        run.error(
            "request positive training games and steps and at least two held-out games"
        )
    path = corpus_path()
    if not path.is_file():
        parser.error(
            f"fetch the trophy corpus with `uv run --extra artifacts python -m manabot.data fetch {POOLS}`"
        )
    live(
        PoolCorpus.read(path),
        games=args.games,
        steps=args.steps,
        device=args.device,
        policy=args.policy,
        seed=args.seed,
        out=args.out,
        held_out_games=args.held_out_games,
    )


if __name__ == "__main__":
    main()
