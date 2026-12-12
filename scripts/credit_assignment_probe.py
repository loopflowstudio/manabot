#!/usr/bin/env python3
"""Probe credit assignment with a frozen local checkpoint."""

import argparse
from collections import Counter
from collections.abc import Iterator, Sequence
from contextlib import AbstractContextManager, nullcontext
from itertools import batched
from pathlib import Path
from typing import Any

import numpy as np

from manabot.backends.torch.arrays import on_device, to_numpy
from manabot.backends.torch.checkpoint import BACKEND
from manabot.backends.torch.placement import torch_forward_context
from manabot.backends.torch.scene_policy import ScenePolicy
from manabot.env.match import Match, Reward
from manabot.env.observation import ACTION_TYPE_DIM
from manabot.eval.agent_loader import validate_eval_precision
from manabot.eval.credit_assignment_probe import (
    BranchSummary,
    CreditRows,
    FilterReplay,
    PairedCredit,
    ProbePolicy,
    branch_credit,
    branch_summary,
    filter_replay,
    sample_roots,
)
from manabot.eval.policy_games import PolicyGame
from manabot.eval.probe_decks import deck_populations
from manabot.infra.config import MatchConfig, RewardConfig
from manabot.infra.files import atomic_json
from manabot.infra.identity import file_sha256
from manabot.model.world import validate_agent_decks
from manabot.policy.cast_timing import sampled_pass_timing
from manabot.policy.game_input import PolicyRows, PolicySpace, decision_settings
from manabot.policy.prepare import Prepared
from manabot.scene.rows import SceneRows, SceneSpace
from manabot.training.decks import UniformDecks
from manabot.training.rollout.collection import (
    BatchClosure,
    close_collector,
    collect,
    open_collector,
    trajectory_boundaries,
)
from manabot.training.rollout.numerics import CollectionSession
import managym


class _SceneProbeAdapter:
    """Expose ScenePolicy through ProbePolicy with cached card-rule vectors."""

    def __init__(self, agent: ScenePolicy, space: SceneSpace) -> None:
        self._agent = agent
        self.observation_space: PolicySpace = space
        self._inference = agent.scene_inference()

    def prepare(
        self, obs: PolicyRows, *, inference: bool = False
    ) -> Prepared[np.ndarray]:
        assert isinstance(obs, SceneRows)
        return self._agent.prepare(obs, inference=inference)

    def evaluate(self, batch: Prepared[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
        device = self._agent.words.weight.device
        inputs = on_device(batch, device)
        logits, values = self._inference.forward_distribution(inputs)
        logits = logits.float().masked_fill(~inputs.legal, -1e8)
        return to_numpy(logits), to_numpy(values[:, 0].float())

    def inference_scope(self) -> AbstractContextManager[None]:
        return nullcontext()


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
            help="deck population admitted by the checkpoint",
        )
        sub.add_argument(
            "--device", choices=("cpu", "mps"), default="cpu", help="Torch device"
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
    replay.add_argument(
        "--batch-closure",
        choices=("auto", "complete-games", "exact-quota"),
        default="auto",
        help="batch closure mode (auto: complete-games for Scene/history v1, else exact-quota)",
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
    if args.precision == "bf16" and args.device == "cpu":
        parser.error("bf16 requires --device mps")
    return args


def probe_games(
    groups: list[tuple[managym.Deck, ...]],
    policy: ProbePolicy,
    rng: np.random.Generator,
    count: int,
) -> Iterator[PolicyGame]:
    settings = decision_settings(policy.observation_space)
    for index in range(count):
        group = groups[index % len(groups)]
        a, b = rng.choice(len(group), size=2, replace=False)
        match = MatchConfig.from_players(
            group[a].player(),
            group[b].player(),
            decklists="closed",
            mana_floats=(settings.mana_floats,) * 2,
            mana_payment=(settings.mana_payment,) * 2,
        )
        yield PolicyGame(Match(match).to_rust(), int(rng.bit_generator.random_raw()))


def replay_batch(
    agent: Any,
    probe: ProbePolicy,
    source: UniformDecks,
    numerics: CollectionSession,
    precision_scope: AbstractContextManager[None],
    *,
    streams: int,
    transitions: int,
    seed: int,
    batch_closure: BatchClosure,
) -> FilterReplay:
    collector = open_collector(
        probe.observation_space,
        Match(source.match_config()),
        Reward(RewardConfig()),
        deck_source=source,
        num_envs=streams,
        seed=seed,
        opponent_mode="self",
        batch_closure=batch_closure,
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
            inputs = probe.prepare(
                batch.next_obs.select(slice(start, stop)), inference=True
            )
            _, bootstrap[start:stop] = probe.evaluate(inputs)
    action_types = batch.selected_action_types(ACTION_TYPE_DIM)
    return filter_replay(
        CreditRows(
            batch.rewards,
            batch.values,
            trajectory_boundaries(batch),
            bootstrap,
            batch.clock_readings,
            action_types,
        ),
        sampled_pass_timing(batch.observation_selection, action_types),
    )


def measure_branches(
    policy: ProbePolicy,
    groups: list[tuple[managym.Deck, ...]],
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
    import torch

    args = arguments(argv)
    BACKEND.configure_cpu_inference()
    validate_eval_precision(args.device, args.precision)
    precision_scope = torch_forward_context(args.precision, torch.device(args.device))
    agent, space = BACKEND.load_policy(args.checkpoint)
    if agent.value_semantic == "win_logit":
        raise ValueError("credit assignment requires a signed-outcome critic")
    agent.to(args.device).eval()
    probe: ProbePolicy = (
        _SceneProbeAdapter(agent, space)
        if isinstance(agent, ScenePolicy) and isinstance(space, SceneSpace)
        else agent
    )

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
        raise SystemExit(f"--population {args.population}: {error}") from error
    metadata: dict[str, object] = {
        "probe": args.verb,
        "checkpoint_sha256": file_sha256(args.checkpoint),
        "population": args.population,
        "backend": "torch",
        "device": args.device,
        "precision": args.precision,
        "seed": args.seed,
        "streams": args.streams,
    }
    if args.verb == "filter-replay":
        if args.batch_closure == "auto":
            closure: BatchClosure = (
                "complete-games"
                if isinstance(space, SceneSpace)
                or space.config.policy_history_version == 1
                else "exact-quota"
            )
        else:
            closure = args.batch_closure
        replay = replay_batch(
            agent,
            probe,
            source,
            BACKEND.collection.CollectionSession(
                device=args.device, seed=args.seed, precision=args.precision
            ),
            precision_scope,
            streams=args.streams,
            transitions=args.transitions,
            seed=args.seed,
            batch_closure=closure,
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
            "batch_closure": closure,
            "transitions": args.transitions,
            "deck_group_sizes": list(source.group_sizes),
            **replay,
        }
    else:
        with precision_scope, probe.inference_scope():
            results, counts = measure_branches(probe, groups, args)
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
