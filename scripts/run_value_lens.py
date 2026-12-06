#!/usr/bin/env python3
"""Capture or re-score a held-out value lens root pack."""

import argparse
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Literal

import numpy as np

from manabot.backends.inference import load_evaluator
from manabot.data import ROOT, fetch_data, load_manifest
from manabot.eval.policy_games import PolicyGame
from manabot.eval.value_lens import (
    MAX_GAME_STEPS,
    RootPack,
    ValueLensReport,
    capture_stratified_roots,
    load_root_pack,
    run_split_half_rollouts,
    save_root_pack,
    score_critic_on_roots,
    summarize_value_lens,
)
from manabot.infra.identity import file_sha256
from manabot.model.world import validate_agent_decks
from manabot.policy.inference import PolicyEvaluator, V11Policy
from manabot.recipes.tla_trophy_pools import (
    POOLS as TLA_POOLS,
    deck,
    read_playable_pools,
)
import managym

FDN_POOLS = "experiments/data/mtg540/pools-v1/corpus.json"
PACK_NAME = "root-pack.json"


def _positive(raw: str) -> int:
    number = int(raw)
    if number < 1:
        raise argparse.ArgumentTypeError("must be positive")
    return number


def arguments(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    verbs = parser.add_subparsers(dest="verb", required=True)
    capture = verbs.add_parser("capture", help="play, branch, and cache held-out roots")
    score = verbs.add_parser("score", help="re-score an existing pack")
    for sub in (capture, score):
        sub.add_argument("--checkpoint", required=True, type=Path)
        sub.add_argument("--backend", choices=("torch", "mlx"), default="torch")
        sub.add_argument(
            "--device", choices=("cpu", "mps", "cuda"), help="Torch device"
        )
        sub.add_argument("--precision", choices=("float32", "bf16"))
        sub.add_argument("--streams", type=_positive, default=4)
    group = capture.add_mutually_exclusive_group()
    group.add_argument(
        "--population", choices=("tla", "fdn", "tla-fdn"), default="tla-fdn"
    )
    group.add_argument("--match", choices=("gray-ogre",))
    capture.add_argument("--out-dir", required=True, type=Path)
    capture.add_argument("--games", type=_positive, default=64)
    capture.add_argument(
        "--roots", type=_positive, help="default: one per available game"
    )
    capture.add_argument("--pilot", type=_positive, default=16)
    capture.add_argument("--half", type=_positive, default=16)
    capture.add_argument("--max-steps", type=_positive, default=MAX_GAME_STEPS)
    capture.add_argument("--seed", type=int, default=78801)
    score.add_argument("--cache", required=True, type=Path)
    score.add_argument(
        "--self-rollouts",
        action="store_true",
        help="replay scoring halves with the candidate",
    )
    args = parser.parse_args(argv)
    if not args.checkpoint.is_file():
        parser.error(f"checkpoint is not a file: {args.checkpoint}")
    if args.backend == "mlx" and args.device is not None:
        parser.error("--device selects a Torch device")
    if args.verb == "capture":
        args.roots = args.games if args.roots is None else args.roots
        if args.roots > args.games or args.seed < 0:
            parser.error(
                "--roots must not exceed --games and --seed must be nonnegative"
            )
    return args


def _held_out_groups(
    population: Literal["tla", "fdn", "tla-fdn"],
) -> list[tuple[managym.Deck, ...]]:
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
    if any(len(group) < 2 for group in groups):
        raise ValueError("each selected held-out population needs two playable decks")
    return groups


def _games(
    policy: PolicyEvaluator[V11Policy],
    args: argparse.Namespace,
    rng: np.random.Generator,
) -> Iterator[PolicyGame]:
    config = policy.policy.observation_space.config
    groups = [] if args.match else _held_out_groups(args.population)
    if groups:
        # Balance the budget without making set and progress-decile parity agree.
        schedule = rng.permutation(np.arange(args.games) % len(groups))
    else:
        ogres = managym.Deck({"Mountain": 8, "Gray Ogre": 8})
    for i in range(args.games):
        if groups:
            group = groups[schedule[i]]
            a, b = rng.choice(len(group), size=2, replace=False)
            players = (group[a].player(), group[b].player())
        else:
            players = (ogres.player(), ogres.player())
        validate_agent_decks(policy.policy, players)
        yield PolicyGame(
            managym.GameSetup(
                players,
                decklists="closed",
                mana_floats=(config.mana_floats,) * 2,
                mana_payment=(config.mana_payment,) * 2,
            ),
            int(rng.bit_generator.random_raw()),
        )


def _capture(policy: PolicyEvaluator[V11Policy], args: argparse.Namespace) -> RootPack:
    deal_seed, capture_seed, branch_seed = np.random.SeedSequence(args.seed).spawn(3)
    roots, failures = capture_stratified_roots(
        policy,
        _games(policy, args, np.random.default_rng(deal_seed)),
        count=args.roots,
        streams=args.streams,
        rng=np.random.default_rng(capture_seed),
        max_steps=args.max_steps,
    )
    print(f"Captured {len(roots)}/{args.roots} roots. Failed games: {dict(failures)}.")
    if not roots:
        raise ValueError("no completed held-out decisions to branch")
    seed = int(branch_seed.generate_state(1, np.uint64)[0])
    results = run_split_half_rollouts(
        policy,
        roots,
        pilot=args.pilot,
        half=args.half,
        streams=args.streams,
        seed=seed,
        max_steps=args.max_steps,
    )
    return RootPack(
        parent_sha256=file_sha256(args.checkpoint),
        seed=seed,
        max_steps=args.max_steps,
        roots=results,
    )


def _print_report(report: ValueLensReport) -> None:
    print(
        f"Critic reads {report.critic_reads}/{report.roots}. "
        f"Censored rollouts: {report.failed_pilot_rollouts}/{report.pilot_rollouts} pilot, "
        f"{report.failed_scoring_rollouts}/{report.scoring_rollouts} scoring."
    )
    print(
        "| slice | n | gap_mse | gap_mse_se | gap_rmse_pp | irreducible_var | "
        "bias_pp | corr | miss20_pct | sign_flip_pct |"
    )
    print("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for name, m in report.slices.items():
        print(
            f"| {name} | {m.n} | {m.gap_mse:.4f} | {m.gap_mse_se:.4f} | "
            f"{m.gap_rmse_pp:.1f} | {m.irreducible_var:.4f} | "
            f"{m.bias_pp:+.1f} | {m.corr:.3f} | {m.miss20_pct:.1f} | {m.sign_flip_pct:.1f} |"
        )


def main(argv: Sequence[str] | None = None) -> None:
    args = arguments(argv)
    target = "mlx" if args.backend == "mlx" else (args.device or "cpu")
    policy = load_evaluator(args.checkpoint, args.precision, device=target)
    if policy.policy.value_semantic != "signed_outcome":
        raise ValueError("value lens requires a signed-outcome critic")
    print(
        f"Checkpoint: {args.checkpoint} on {policy.execution.device} ({policy.execution.precision})"
    )
    if args.verb == "capture":
        pack = _capture(policy, args)
        path = args.out_dir / PACK_NAME
        save_root_pack(path, pack)
        print(f"Root pack: {path}")
    else:
        pack = load_root_pack(args.cache / PACK_NAME)
    print(f"Pilot and roots: parent {pack.parent_sha256}")
    roots = [row.root for row in pack.roots]
    results = pack.roots
    if args.verb == "score" and args.self_rollouts:
        scoring = run_split_half_rollouts(
            policy,
            roots,
            pilot=0,
            half=len(results[0].half_a),
            streams=args.streams,
            seed=pack.seed,
            max_steps=pack.max_steps,
        )
        results = tuple(
            rerun.model_copy(update={"pilot": parent.pilot})
            for parent, rerun in zip(results, scoring, strict=True)
        )
        print("Scoring continuations: candidate")
    else:
        print("Scoring continuations: parent")
    predictions = score_critic_on_roots(policy, roots, streams=args.streams)
    _print_report(summarize_value_lens(predictions, results))


if __name__ == "__main__":
    main()
