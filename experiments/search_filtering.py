"""Paired TLA games with frozen root gates and interior search policies.

Etude seats carry the actual allocation. Both search families evaluate the same
frozen model on batched physical worlds. Flat rollouts sample one continuation
at each ply. The tree expands
complete sibling groups and backs up the mirror policy at each chooser.
The game record, decision timings and score travel with each verified deal.
"""

from collections.abc import Callable
from contextlib import closing
from dataclasses import dataclass
from decimal import Decimal
from hashlib import sha256
from itertools import islice, product
import os
from pathlib import Path
import platform
import subprocess
from time import perf_counter
from typing import Literal
from uuid import uuid4

from etude.checkpoints import CheckpointRef
from etude.eval.records import Benchmark, CheckpointPlayer, Environment, Match, Seating
from etude.eval.result import Result, Row
from etude.jobs import EvalJob, ExperimentState
from etude.report import Matches, Matrix, Report, Score, markdown_file
import numpy as np
from pydantic import BaseModel, Field

from experiments.search_sweep import CHAMPION_CHECKPOINT, GPU_CHECKPOINT
from manabot.backends.inference import load_evaluator, select_device
from manabot.env.match import Match as EngineMatch
from manabot.eval.tla_trophy_deals import (
    Deal,
    held_out_deal,
    held_out_pairing,
    scoring_sources,
)
from manabot.experiment.setup import machine_setup
from manabot.infra.artifacts import verify_file
from manabot.infra.provenance import source_bundle_sha256
from manabot.model.world import validate_agent_setup
from manabot.policy.game_input import game_input
from manabot.policy.inference import InferenceLayout, PolicyEvaluator, V11Policy
from manabot.recipes.tla_trophy_pools import corpus_input, corpus_path
from manabot.sim.search.mirror_tree import mirror_tree
import managym
from managym.decision import DecisionFrame
from managym.policy import encode_policy_observations
from managym.recording import ScalarCapture, read_record
from managym.replay import walk
from managym.search import (
    FloatArray,
    Root,
    physical_search_worlds,
    policy_probabilities,
    regularized_update,
    restrict_prior,
    rollout_values,
    sample_search_target,
    worlds_for_rollouts,
)

type Interior = Literal["plain", "floor", "top2", "mass95", "sharp"]
type Gate = Literal["floor", "confidence", "none"]
ARENA = "tla-search-filtering"
INTERIORS: tuple[Interior, ...] = ("plain", "floor", "top2", "mass95", "sharp")


class FilteringDeal(Deal):
    # Etude reuses matches by identity, so each timing pass needs its own key.
    calibration: Literal[0, 1, 2] = Field(
        default=0, exclude_if=lambda value: value == 0
    )


class Arm(BaseModel, frozen=True, extra="forbid"):
    method: Literal["raw", "flat", "tree"]
    gate: Gate = "confidence"
    root_floor: float = 0
    interior: Interior = "plain"
    depth: int = 12
    budget: int = Field(default=32, gt=0)


RAW = Arm(method="raw", gate="none")
CONTROL = Arm(method="flat", gate="floor", root_floor=0.01)


def screen() -> dict[str, Arm]:
    return {
        "incumbent": CONTROL,
        "floor-gate-open": CONTROL.model_copy(update={"root_floor": 0}),
        "confidence-pruned": CONTROL.model_copy(update={"gate": "confidence"}),
        **{
            f"flat-{interior}-{depth}": Arm(
                method="flat", interior=interior, depth=depth
            )
            for interior, depth in product(INTERIORS, (12, 24))
        },
        "mirror-full": Arm(method="tree", gate="none", depth=24, budget=128),
        "mirror-top2": Arm(
            method="tree", gate="none", interior="top2", depth=24, budget=128
        ),
    }


def interior_prior(
    prior: FloatArray, rule: Literal["plain", "floor", "top2", "mass95"]
) -> FloatArray:
    if rule == "plain":
        return prior
    if rule == "floor":
        return restrict_prior(prior, 0.01)[0]
    order = np.argsort(-prior, kind="stable")
    n = 2 if rule == "top2" else 1 + int(np.searchsorted(prior[order].cumsum(), 0.95))
    weights = np.zeros_like(prior)
    weights[order[:n]] = prior[order[:n]]
    return weights / weights.sum()


def forward(
    model: PolicyEvaluator[V11Policy], batch: managym.ObservationBatch
) -> tuple[np.ndarray, np.ndarray]:
    return model.forward(model.prepare(batch))


def predict(
    model: PolicyEvaluator[V11Policy], obs: managym.Observation
) -> tuple[FloatArray, float]:
    batch = encode_policy_observations([obs], model.policy.observation_space.layout)
    logits, values = forward(model, batch)
    (prior,) = policy_probabilities(logits, [len(obs.action_space.actions)])
    if np.any(prior <= 0):
        raise ValueError("checkpoint cannot represent every legal root or leaf offer")
    return prior, float(values[0])


@dataclass(frozen=True)
class Choice:
    action: int
    reason: str
    branches: int = 0
    depth: int = 0
    commands: int = 0
    mean_leaf_ply: float = 0.0


def flat_choice(
    arm: Arm,
    env: managym.Env,
    prior: FloatArray,
    model: PolicyEvaluator[V11Policy],
    seed: int,
    check: Callable[[], None],
) -> Choice:
    restricted, actions = restrict_prior(prior, arm.root_floor)
    if arm.gate == "floor":
        if np.count_nonzero(prior >= 0.01) <= 1:
            return Choice(int(prior.argmax()), "floor-skip")
    elif arm.gate == "confidence" and prior.max() >= 0.98:
        return Choice(int(prior.argmax()), "confidence-skip")
    if len(actions) == 1:
        return Choice(actions[0], "single-retained")

    frame = DecisionFrame.from_json(env.semantic_decision_frame_json())
    samples = physical_search_worlds(
        env, frame, env.semantic_viewer_state_hash(frame.actor), seed=seed, check=check
    )
    worlds = list(islice(samples, worlds_for_rollouts(arm.budget, len(actions))))
    root = Root.from_physical_worlds(frame.actor, worlds, actions)

    def evaluate(batch: managym.ObservationBatch) -> tuple[np.ndarray, np.ndarray]:
        logits, values = forward(model, batch)
        if arm.interior == "sharp":
            return 2 * logits, values
        if arm.interior in ("floor", "top2", "mass95"):
            # Leave retained logits untouched so the rollout sampler renormalizes once.
            for row, p in zip(
                logits, policy_probabilities(logits, batch.action_counts), strict=True
            ):
                row[: len(p)][interior_prior(p, arm.interior) == 0] = -np.inf
        return logits, values

    (result,) = rollout_values(
        [root],
        evaluate,
        model.policy.observation_space.layout,
        depth=arm.depth,
        check=check,
    )
    q = np.full_like(prior, np.nan)
    q[actions] = result.pooled
    target = regularized_update(
        restricted, q, np.full_like(prior, 1 / len(prior)), alpha=0.02, beta=1
    )
    return Choice(
        sample_search_target(target, seed=seed),
        "search",
        result.commands.size,
        int(result.commands.max()),
        int(result.commands.sum()),
        float(result.commands.mean()),
    )


def choose(
    arm: Arm,
    model: PolicyEvaluator[V11Policy],
    env: managym.Env,
    obs: managym.Observation,
    seed: int,
) -> tuple[int, Row]:
    started = perf_counter()
    deadline = started + 120

    def check() -> None:
        if perf_counter() >= deadline:
            raise TimeoutError("search exceeded 120 seconds")

    prior, _ = predict(model, obs)
    if len(prior) == 1:
        choice = Choice(0, "forced")
    elif arm.method == "raw":
        choice = Choice(sample_search_target(prior, seed=seed), "raw")
    elif arm.method == "flat":
        choice = flat_choice(arm, env, prior, model, seed, check)
    else:
        frame = DecisionFrame.from_json(env.semantic_decision_frame_json())
        samples = physical_search_worlds(
            env,
            frame,
            env.semantic_viewer_state_hash(frame.actor),
            seed=seed,
            check=check,
        )
        worlds = [w.snapshot for w in islice(samples, 2)]

        def evaluate(
            batch: managym.ObservationBatch,
        ) -> tuple[list[FloatArray], np.ndarray]:
            logits, values = forward(model, batch)
            return policy_probabilities(logits, batch.action_counts), values

        def interior(p: FloatArray) -> FloatArray:
            if arm.interior == "plain":
                return p
            if arm.interior != "top2":
                raise ValueError("unknown mirror tree interior rule")
            if p.max() >= 0.98:
                weights = np.zeros_like(p)
                weights[p.argmax()] = 1
                return weights
            return interior_prior(p, "top2")

        tree = mirror_tree(
            worlds,
            prior,
            model.policy.observation_space.layout,
            evaluate,
            interior,
            depth=arm.depth,
            budget=arm.budget,
            seed=seed,
            restore=managym.RestoreOptions._rollout(),
            skip_trivial=worlds[0].skip_trivial,
            include_own=worlds[0].decision_memory_include_own,
            check=check,
        )
        choice = Choice(
            sample_search_target(tree.policy, seed=seed),
            "search",
            len(worlds) * len(prior),
            tree.deepest_ply,
            tree.commands,
            tree.mean_leaf_ply,
        )
    check()
    elapsed = perf_counter() - started
    return choice.action, {
        "seconds": elapsed,
        "reason": choice.reason,
        "branches": choice.branches,
        "deepest_ply": choice.depth,
        "mean_leaf_ply": choice.mean_leaf_ply,
        "simulated_commands": choice.commands,
        "offers": len(prior),
        "selected_prior": float(prior[choice.action]),
        "blind_spot": bool(
            len(prior) >= 3 and prior.max() < 0.98 and prior.min() < 0.01
        ),
    }


def play(match: Match[FilteringDeal]) -> Result:
    deal = FilteringDeal.model_validate(match.config)
    left, right = match.players
    if (
        not isinstance(left, CheckpointPlayer)
        or not isinstance(right, CheckpointPlayer)
        or left.checkpoint != right.checkpoint
    ):
        raise ValueError(
            "a filtering match requires the same frozen checkpoint in both seats"
        )
    ref = left.checkpoint
    if ref.artifact.sha256 is None or ref.artifact.size_bytes is None:
        raise ValueError("missing frozen checkpoint identity")
    verify_file(ref.path, ref.artifact.sha256, ref.artifact.size_bytes)
    device = select_device()
    policy = load_evaluator(
        ref.path,
        deal.precision,
        device=device,
        layout=InferenceLayout.fastest(device, attention_on=True, rows=2),
    )
    if (
        policy.policy.value_semantic != "signed_outcome"
        and policy.policy.config.value_kind != "categorical_wdl"
    ):
        raise ValueError("search requires signed outcome values")
    game = game_input(policy.policy.observation_space, seat_mana=True)
    pairing = held_out_pairing(deal, corpus_path(), corpus_input().sha256, arena=ARENA)
    arms = (Arm.model_validate(left.config), Arm.model_validate(right.config))
    out = Path(os.environ["ETUDE_OUTPUT_DIR"]) / "arena" / match.key / uuid4().hex
    out.mkdir(parents=True)
    plays: list[Row] = []
    decisions: list[Row] = []
    records: list[bytes] = []
    for leg in range(4):
        spec = pairing.matchup.match(leg).model_copy(
            update={
                "decklists": "open",
                "mana_payment": (game.settings.mana_payment,) * 2,
                "mana_floats": (game.settings.mana_floats,) * 2,
            }
        )
        setup = EngineMatch(spec).to_rust()
        validate_agent_setup(policy.policy, setup, allow_deck_repetition=True)
        options = dict(
            decision_memory=game.decision_memory,
            decision_memory_include_own=game.decision_memory_include_own,
        )
        env = managym.Env(seed=deal.seed, skip_trivial=True, **options)
        record = out / f"leg-{leg}.jsonl"
        counts = [0, 0]
        game_started = perf_counter()
        with closing(
            ScalarCapture(
                deal.seed, games_path=record, failure_directory=out, **options
            )
        ) as capture:
            obs, _ = capture.reset(env, setup)
            predict(policy, obs)  # Warm the root forward outside the decision clock.
            with capture.guard():
                for revision in range(pairing.max_commands):
                    actor = obs.agent.player_index
                    seat = actor ^ (leg % 2)
                    seed = int(
                        np.random.SeedSequence(
                            [deal.seed, actor, counts[actor]]
                        ).generate_state(1, dtype=np.uint64)[0]
                    )
                    counts[actor] += 1
                    action, stats = choose(arms[seat], policy, env, obs, seed)
                    decisions.append(
                        {
                            "seat": seat,
                            "game": leg,
                            "deal": deal.seed,
                            "revision": revision,
                            **stats,
                        }
                    )
                    obs, _, ended, truncated, _ = capture.step(env, action)
                    if truncated:
                        raise ValueError("game truncated")
                    if ended:
                        break
                else:
                    raise ValueError("game exceeded the Command limit")
        replay = walk(read_record(record))
        for _decision in replay:
            pass
        if (
            replay.stop is None
            or replay.stop.status != "complete"
            or replay.stop.winner != env.winner_index()
        ):
            raise ValueError(f"leg {leg} failed replay: {replay.stop}")
        blob = record.read_bytes()
        records.append(blob)
        game_seconds = perf_counter() - game_started
        for seat in (0, 1):
            score = (
                0.5
                if replay.stop.winner is None
                else float(replay.stop.winner == (seat ^ (leg % 2)))
            )
            plays.append(
                {
                    "seat": seat,
                    "game": leg,
                    "deal": deal.seed,
                    "score": score,
                    "game_seconds": game_seconds,
                    "arm": match.players[seat].name,
                    "opposing_arm": match.players[1 - seat].name,
                    "valid": True,
                    "replay_sha256": sha256(blob).hexdigest(),
                }
            )
    hardware = platform.machine()
    if platform.system() == "Darwin":
        hardware = subprocess.check_output(
            ["sysctl", "-n", "machdep.cpu.brand_string"], text=True
        ).strip()
    if device == "cuda":
        import torch

        hardware = torch.cuda.get_device_name()
    return Result(
        tables={"plays": plays, "decisions": decisions},
        blobs=records,
        execution={"device": device, "hardware": hardware, "precision": deal.precision},
    )


class Finalists(BaseModel, extra="forbid"):
    flat: str
    tree: Literal["mirror-full", "mirror-top2"]
    # Best filtered flat arm supplies one rule to compare at both horizons.
    interior: Literal["floor", "top2", "mass95", "sharp"]
    budgets: dict[str, int] = Field(strict=True)

    def comparisons(self) -> list[tuple[str, str]]:
        pairs = [(name, "raw") for name in ("incumbent", self.flat, self.tree)]
        pairs.extend(
            [
                (self.flat, "incumbent"),
                (self.tree, self.flat),
                (self.tree, "incumbent"),
                ("mirror-top2", "mirror-full"),
            ]
        )
        pairs.extend((f"flat-{self.interior}-{d}", f"flat-plain-{d}") for d in (12, 24))
        return pairs


def eval_jobs(state: ExperimentState) -> list[EvalJob]:
    from experiments.search_filtering import play

    checkpoint_name = os.environ.get("MANABOT_FILTER_CHECKPOINT", "width64")
    checkpoint: CheckpointRef = {
        "width64": GPU_CHECKPOINT,
        "champion": CHAMPION_CHECKPOINT,
    }[checkpoint_name]
    precision = "bf16" if checkpoint == CHAMPION_CHECKPOINT else "float32"
    arms = screen()
    selection = os.environ.get("MANABOT_FILTER_BUDGETS")
    timing = os.environ.get("MANABOT_FILTER_CALIBRATE", "0")
    if timing not in ("0", "initial", "1", "2") or (timing != "0" and not selection):
        raise ValueError("timing requires finalist budgets and an initial, 1 or 2 pass")
    calibration = 0 if timing == "initial" else int(timing)
    phase = "screen"
    indices = range(12, 16)
    pairs = [(name, "raw") for name in arms]
    arms["raw"] = RAW
    if selection:
        finalists = Finalists.model_validate_json(selection, strict=True)
        if finalists.flat not in arms or not finalists.flat.startswith("flat-"):
            raise ValueError("unknown full-support flat finalist")
        pairs = finalists.comparisons()
        names = {name for pair in pairs for name in pair} - {"incumbent", "raw"}
        if finalists.budgets.keys() != names:
            raise ValueError(f"expected calibrated budgets for {sorted(names)}")
        for name, budget in finalists.budgets.items():
            if budget < 1:
                raise ValueError(f"invalid allocation for {name}")
            arms[name] = arms[name].model_copy(update={"budget": budget})
        if timing != "0":
            phase = "initial" if timing == "initial" else "calibration"
            pairs = [(name, "raw") for name in sorted(names | {"incumbent"})]
        else:
            phase = "confirmation"
            indices = range(16, 28)
    players = {
        name: CheckpointPlayer(
            name=name, checkpoint=checkpoint, config=arm.model_dump()
        )
        for name, arm in arms.items()
    }
    seatings = tuple(
        Seating[FilteringDeal](
            name=f"{first} vs {second} on deal {i}",
            players=(players[first], players[second]),
            config=FilteringDeal.model_validate(
                held_out_deal(i, precision).model_dump() | {"calibration": calibration}
            ),
            games=1,
            tags=(phase, f"{checkpoint_name}-{phase}"),
        )
        for i, (first, second) in product(indices, pairs)
    )
    return [
        EvalJob(
            tournament=Benchmark(
                # Etude combines seatings by name within a tournament. The
                # same pairing and deal can have a new allocation each pass.
                name=(
                    ARENA
                    if phase == "screen" and checkpoint_name == "width64"
                    else f"{ARENA}-{checkpoint_name}-{phase}-{calibration}"
                ),
                seatings=seatings,
                environment=Environment(
                    name=ARENA,
                    files=source_bundle_sha256(
                        [
                            *scoring_sources(),
                            Path(__file__).resolve(),
                            Path(__file__).with_name("search_sweep.py"),
                        ]
                    ),
                    config={"pools": corpus_input().sha256, "decks": "open"},
                ),
            ),
            play=play,
            workers=1,
            inputs=(corpus_input(),),
            setup=machine_setup(" --extra artifacts --extra evaluation --extra mlx"),
            extras=("artifacts", "evaluation", "mlx"),
            max_hours=4,
            max_usd=Decimal("7"),
            max_attempts=1,
        )
    ]


def report() -> Report:
    return Report(
        title="Pruning sent mirror search deeper, but didn't make it better",
        summary=(
            "The full width-64 tree beat flat search directly at lower p95 latency, "
            "but cost more mean time on quiet blocks and didn't outperform flat against raw play."
        ),
        tier="experiment",
        verdict="deferred",
        tags=("search", "mirror-tree", "pruning", "latency", "tla"),
        revisit=(
            "uncontended GPU confirmation of confidence-skipped full tree",
            "root filtering at loose beta",
            "softer interior pruning",
        ),
        lead=Matrix(
            title="Width-64 search filtering on fresh deals",
            rows="arm",
            columns="opposing_arm",
            matches=Matches(tag="width64-confirmation"),
            caption="The full tree beat both flat controls directly, while the deeper top-two tree lost to the full tree.",
        ),
        body=markdown_file("reports/search_filtering.md"),
        evals=tuple(
            Matrix(
                title=f"{model} {title}",
                rows="arm",
                columns="opposing_arm",
                matches=Matches(tag=f"{checkpoint}-{phase}"),
            )
            for checkpoint, model in (
                ("width64", "Width 64"),
                ("champion", "Width 384"),
            )
            for phase, title in (
                ("screen", "fixed-budget screening"),
                ("confirmation", "fresh-deal confirmation"),
            )
        ),
        score=Score(
            table="plays", value="score", reference=0.5, unit="games", range=(0, 1)
        ),
        perf=(),
        ml=(),
    )
