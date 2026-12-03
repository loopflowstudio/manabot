#!/usr/bin/env python3
"""Probe credit assignment with a frozen local checkpoint."""

import argparse
from collections import Counter
from collections.abc import Iterator, Sequence
from contextlib import AbstractContextManager, nullcontext
from itertools import batched
from pathlib import Path

import numpy as np

from manabot.backends import resolve
from manabot.data import ROOT, fetch_data, load_manifest
from manabot.env.match import Match, Reward
from manabot.env.observation import ACTION_TYPE_DIM
from manabot.eval.agent_loader import torch_forward_context, validate_eval_precision
from manabot.eval.credit_assignment_probe import (
    BranchSummary,
    CreditRows,
    FilterReplay,
    PairedCredit,
    branch_credit,
    branch_summary,
    filter_replay,
    sample_roots,
)
from manabot.eval.policy_games import PolicyGame
from manabot.infra.config import MatchConfig, RewardConfig
from manabot.infra.files import atomic_json
from manabot.infra.identity import file_sha256
from manabot.model.world import validate_agent_decks
from manabot.policy.cast_timing import sampled_pass_timing
from manabot.policy.protocol import BackendPolicy
from manabot.recipes.tla_trophy_pools import (
    POOLS as TLA_POOLS,
    deck,
    read_playable_pools,
)
from manabot.training.decks import UniformDecks
from manabot.training.rollout.collection import close_collector, collect, open_collector
from manabot.training.rollout.numerics import CollectionSession
import managym

FDN_POOLS = "experiments/data/mtg540/pools-v1/corpus.json"


def arguments(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    verbs = parser.add_subparsers(dest="verb", required=True)
    replay = verbs.add_parser(
        "filter-replay",
        help="replay filters on one collected batch",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    branch = verbs.add_parser(
        "branch-probe",
        help="score paired cast and pass continuations",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    for sub in (replay, branch):
        sub.add_argument(
            "--checkpoint", required=True, type=Path, help="policy safetensors file"
        )
        sub.add_argument(
            "--out-dir", required=True, type=Path, help="where summary.json is written"
        )
        sub.add_argument(
            "--population",
            choices=("tla-fdn", "tla", "fdn", "elemental"),
            default="tla-fdn",
            help="held-out decks; must match the checkpoint's training decks",
        )
        sub.add_argument(
            "--backend", choices=("torch", "mlx"), default="torch", help="framework"
        )
        sub.add_argument(
            "--device", choices=("cpu", "mps"), help="cpu for torch, mps for mlx"
        )
        sub.add_argument(
            "--precision",
            choices=("float32", "bf16"),
            default="float32",
            help="bf16 requires mps",
        )
        sub.add_argument("--seed", type=int, default=67901, help="deal and play seed")
        sub.add_argument("--streams", type=int, default=4, help="parallel games")
    replay.add_argument(
        "--transitions", type=int, default=64, help="target rows per stream"
    )
    branch.add_argument(
        "--roots", type=int, default=12, help="cast-or-pass positions to branch"
    )
    branch.add_argument(
        "--rollouts", type=int, default=16, help="continuations per action, at least 2"
    )
    args = parser.parse_args(argv)
    if not args.checkpoint.is_file():
        parser.error(f"--checkpoint {args.checkpoint} is not a file")
    if args.streams < 1 or args.seed < 0:
        parser.error("--streams must be positive and --seed must be nonnegative")
    if args.verb == "filter-replay" and args.transitions < 1:
        parser.error("--transitions must be positive")
    if args.verb == "branch-probe" and (args.roots < 1 or args.rollouts < 2):
        parser.error("--roots must be positive and --rollouts must be at least two")
    args.device = args.device or ("mps" if args.backend == "mlx" else "cpu")
    if args.precision == "bf16" and args.device == "cpu":
        parser.error("bf16 requires --device mps")
    return args


def deck_populations(population: str) -> list[tuple[managym.Deck, ...]]:
    if population == "elemental":
        pack = "elemental-world-v2"
        return [
            tuple(
                managym.authored_deck_setup(pack, key).deck
                for key in managym.authored_deck_keys(pack)
            )
        ]
    paths = {"tla": [TLA_POOLS], "fdn": [FDN_POOLS], "tla-fdn": [TLA_POOLS, FDN_POOLS]}[
        population
    ]
    manifest = load_manifest()
    fetch_data(paths, manifest=manifest)
    groups = [
        tuple(
            deck(pool)
            for pool in read_playable_pools(
                ROOT / path, manifest.files[path].sha256, "held_out"
            )
        )
        for path in paths
    ]
    if any(len(decks) < 2 for decks in groups):
        raise ValueError(
            "each selected held-out population requires two playable decks"
        )
    return groups


def probe_games(
    groups: list[tuple[managym.PlayerConfig, ...]],
    policy: BackendPolicy,
    rng: np.random.Generator,
    count: int,
) -> Iterator[PolicyGame]:
    config = policy.observation_space.config
    for index in range(count):
        group = groups[index % len(groups)]
        a, b = rng.choice(len(group), size=2, replace=False)
        match = MatchConfig.from_players(
            group[a],
            group[b],
            decklists="closed",
            mana_floats=(config.mana_floats,) * 2,
            mana_payment=(config.mana_payment,) * 2,
        )
        yield PolicyGame(Match(match).to_rust(), int(rng.bit_generator.random_raw()))


def replay_batch(
    agent: BackendPolicy,
    source: UniformDecks,
    numerics: CollectionSession,
    precision_scope: AbstractContextManager[None],
    *,
    streams: int,
    transitions: int,
    seed: int,
) -> FilterReplay:
    collector = open_collector(
        agent.observation_space,
        Match(source.match_config()),
        Reward(RewardConfig()),
        deck_source=source,
        num_envs=streams,
        seed=seed,
        opponent_mode="self",
        batch_closure=(
            "complete-games"
            if agent.observation_space.config.policy_history_version == 1
            else "exact-quota"
        ),
        numerics=numerics,
    )
    try:
        batch = collect(collector, agent, transitions).as_trajectories()
    finally:
        close_collector(collector)
    if batch.clock_readings is None:
        raise ValueError("filter replay requires collected credit clocks")
    bootstrap = np.empty(len(batch.next_done), dtype=np.float32)
    with precision_scope:
        for start in range(0, len(bootstrap), streams):
            stop = min(start + streams, len(bootstrap))
            inputs = agent.prepare(
                batch.next_obs.select(slice(start, stop)), inference=True
            )
            _, bootstrap[start:stop] = agent.evaluate(inputs)
    action_types = batch.selected_action_types(ACTION_TYPE_DIM)
    return filter_replay(
        CreditRows(
            batch.rewards,
            batch.values,
            batch.dones,
            bootstrap,
            batch.clock_readings,
            action_types,
            batch.bootstrap_indexes(),
        ),
        sampled_pass_timing(batch.observation_selection, action_types),
    )


def measure_branches(
    policy: BackendPolicy,
    groups: list[tuple[managym.PlayerConfig, ...]],
    args: argparse.Namespace,
) -> tuple[dict[str, BranchSummary], dict[str, object]]:
    deal_rng, rollout_rng = (
        np.random.default_rng(seed)
        for seed in np.random.SeedSequence(args.seed).spawn(2)
    )
    games = probe_games(groups, policy, deal_rng, max(32, 2 * args.roots))
    roots, search_failures = sample_roots(
        policy, batched(games, args.streams), count=args.roots, rng=deal_rng
    )
    measured: list[PairedCredit] = []
    branch_failures: Counter[str] = Counter()
    for root in roots:
        result, failures = branch_credit(
            policy,
            root,
            rollout_rng.bit_generator.random_raw(args.rollouts).tolist(),
            rollout_rng.bit_generator.random_raw(args.rollouts).tolist(),
        )
        branch_failures.update(failures)
        if result is not None:
            measured.append(result)
    summary = branch_summary(measured)
    return summary, {
        "roots_requested": args.roots,
        "roots_sampled": len(roots),
        "rollouts_per_action": args.rollouts,
        "roots_without_paired_outcomes": len(roots) - len(measured),
        "roots_without_variance": len(roots)
        - summary["overall"]["roots_with_variance"],
        "root_search_failures": dict(search_failures),
        "branch_failures": dict(branch_failures),
    }


def table(
    columns: Sequence[str], rows: Iterator[Sequence[str | int | float | None]]
) -> None:
    def line(cells: Sequence[str | int | float | None]) -> str:
        return (
            "| "
            + " | ".join(
                format(cell, ".4f")
                if isinstance(cell, float)
                else "—"
                if cell is None
                else str(cell)
                for cell in cells
            )
            + " |"
        )

    print(line(columns))
    print(line(["---"] * len(columns)))
    for row in rows:
        print(line(row))


def main(argv: Sequence[str] | None = None) -> None:
    args = arguments(argv)
    if args.backend == "mlx":
        backend = resolve(
            "mlx", precision="bfloat16" if args.precision == "bf16" else "float32"
        )
        precision_scope: AbstractContextManager[None] = nullcontext()
        if args.device == "mps":
            validate_eval_precision("mlx", args.precision)
    else:
        import torch

        backend = resolve("torch")
        backend.configure_cpu_inference()
        validate_eval_precision(args.device, args.precision)
        precision_scope = torch_forward_context(
            args.precision, torch.device(args.device)
        )
    agent, _ = backend.load_policy(args.checkpoint)
    if agent.value_semantic == "win_logit":
        raise ValueError("credit assignment requires a signed-outcome critic")
    agent.to(args.device).eval()

    groups = deck_populations(args.population)
    source = UniformDecks(
        decks=tuple(deck for group in groups for deck in group),
        group_sizes=tuple(map(len, groups)) if len(groups) > 1 else (),
        sampling="uniform-independent-v1",
        decklists="closed",
    )
    try:
        validate_agent_decks(agent, source.players())
    except ValueError as error:
        raise SystemExit(
            f"--population {args.population}: {error}; "
            "choose the population the checkpoint was trained on"
        ) from error
    metadata: dict[str, object] = {
        "probe": args.verb,
        "checkpoint_sha256": file_sha256(args.checkpoint),
        "population": args.population,
        "backend": args.backend,
        "device": args.device,
        "precision": args.precision,
        "seed": args.seed,
        "streams": args.streams,
    }
    if args.verb == "filter-replay":
        replay = replay_batch(
            agent,
            source,
            backend.collection.CollectionSession(
                device=args.device, seed=args.seed, precision=args.precision
            ),
            precision_scope,
            streams=args.streams,
            transitions=args.transitions,
            seed=args.seed,
        )
        filters = ("global", "decoupled", "action_type", "within_round")
        table(
            [
                "trace",
                "adv_std",
                "advantage_scale",
                *(f"kept_{name}" for name in filters),
            ],
            (
                [
                    name,
                    row["advantage_std"],
                    row["advantage_scale"],
                    *(
                        row["filters"][kind]["overall"]["retention_rate"]
                        for kind in filters
                    ),
                ]
                for name, row in replay["traces"].items()
            ),
        )
        summary = {
            **metadata,
            "transitions": args.transitions,
            "deck_group_sizes": list(source.group_sizes),
            **replay,
        }
    else:
        with precision_scope, agent.inference_scope():
            results, counts = measure_branches(
                agent,
                [tuple(deck.player() for deck in group) for group in groups],
                args,
            )
        table(
            [
                "phase",
                "roots",
                "pairs",
                "Q(cast) - Q(pass)",
                "paired SE",
                "win delta (pp)",
                "paired SE (pp)",
            ],
            (
                [
                    name,
                    row["roots"],
                    row["paired_rollouts"],
                    row["q_cast_minus_pass"],
                    row["q_paired_se"],
                    row["win_probability_delta_pp"],
                    row["win_probability_paired_se_pp"],
                ]
                for name, row in results.items()
            ),
        )
        print()
        table(
            ["trace", "bias", "bias^2", "var", "mse", "sign_agree"],
            (
                [
                    name,
                    row["bias"],
                    row["bias_squared"],
                    row["variance"],
                    row["mse"],
                    row["sign_agreement"],
                ]
                for name, row in results["overall"]["traces"].items()
            ),
        )
        summary = {**metadata, **counts, "results": results}
    atomic_json(args.out_dir / "summary.json", summary)


if __name__ == "__main__":
    main()
