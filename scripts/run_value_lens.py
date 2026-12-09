#!/usr/bin/env python3
"""Capture or re-score a held-out value lens root pack."""

import argparse
from collections.abc import Sequence
from pathlib import Path

from manabot.backends.inference import load_evaluator
from manabot.eval.probe_decks import deck_populations
from manabot.eval.value_lens import (
    MAX_GAME_STEPS,
    LensCapture,
    ValueLensReport,
    capture_root_pack,
    load_root_pack,
    save_root_pack,
    score_root_pack,
)
from manabot.infra.identity import file_sha256
import managym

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
        pack = args.out_dir / PACK_NAME
        if args.out_dir.exists() and not args.out_dir.is_dir():
            parser.error(f"--out-dir is not a directory: {args.out_dir}")
        if pack.exists():
            parser.error(f"{pack} already holds a root pack; choose another --out-dir")
        args.roots = args.games if args.roots is None else args.roots
        if args.roots > args.games or args.seed < 0:
            parser.error(
                "--roots must not exceed --games and --seed must be nonnegative"
            )
    elif not (args.cache / PACK_NAME).is_file():
        parser.error(f"no root pack in --cache: {args.cache / PACK_NAME}")
    return args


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
            f"{m.bias_pp:{'+' if m.n else ''}.1f} | {m.corr:.3f} | {m.miss20_pct:.1f} | {m.sign_flip_pct:.1f} |"
        )


def main(argv: Sequence[str] | None = None) -> None:
    args = arguments(argv)
    target = "mlx" if args.backend == "mlx" else (args.device or "cpu")
    # Identify the bytes being loaded; the file may move during a long capture.
    parent_sha256 = file_sha256(args.checkpoint) if args.verb == "capture" else None
    policy = load_evaluator(args.checkpoint, args.precision, device=target)
    if policy.policy.value_semantic != "signed_outcome":
        raise ValueError("value lens requires a signed-outcome critic")
    print(
        f"Checkpoint: {args.checkpoint} on {policy.execution.device} ({policy.execution.precision})"
    )
    if args.verb == "capture":
        # Create the destination before spending the rollouts.
        args.out_dir.mkdir(parents=True, exist_ok=True)
        assert parent_sha256 is not None
        if args.match:
            ogre = managym.Deck({"Mountain": 8, "Gray Ogre": 8})
            groups = [(ogre, ogre)]
        else:
            groups = deck_populations(args.population)
        pack, failures = capture_root_pack(
            policy,
            parent_sha256,
            groups,
            LensCapture(
                games=args.games,
                roots=args.roots,
                streams=args.streams,
                pilot=args.pilot,
                half=args.half,
                max_steps=args.max_steps,
                seed=args.seed,
            ),
        )
        print(
            f"Captured {len(pack.roots)}/{args.roots} roots. Failed games: {dict(failures)}."
        )
        path = args.out_dir / PACK_NAME
        save_root_pack(path, pack)
        print(f"Root pack: {path}")
    else:
        pack = load_root_pack(args.cache / PACK_NAME)
    print(f"Pilot and roots: parent {pack.parent_sha256}")
    mode = "self" if args.verb == "score" and args.self_rollouts else "parent"
    print(f"Scoring continuations: {'candidate' if mode == 'self' else mode}")
    _print_report(
        score_root_pack(policy, pack, streams=args.streams, continuations=(mode,))[mode]
    )


if __name__ == "__main__":
    main()
