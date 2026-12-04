"""Paired TLA games with frozen root gates and interior search policies.

Etude seats carry the actual allocation. Flat search uses the native physical
rollout evaluator. PUCT plugs the same frozen model into its leaf interface.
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
from time import perf_counter
from typing import Literal
from uuid import uuid4

from etude.checkpoints import CheckpointRef
from etude.eval.records import Benchmark, CheckpointPlayer, Environment, Match, Seating
from etude.eval.result import Result, Row
from etude.jobs import EvalJob, ExperimentState
from etude.report import Matches, Matrix, Report, Score
import numpy as np
from pydantic import BaseModel, Field

from experiments.search_sweep import CHAMPION_CHECKPOINT, GPU_CHECKPOINT
from manabot.backends.inference import PolicyEvaluator, load_evaluator, select_device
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
from manabot.recipes.tla_trophy_pools import corpus_input, corpus_path
from manabot.sim.search.branch import BranchSession
from manabot.sim.search.puct import LeafEvaluation, determinized_puct, mix_seed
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
type Gate = Literal["floor", "confidence"]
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


RAW = Arm(method="raw")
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
        "tree-plain": Arm(method="tree"),
        "tree-top2": Arm(method="tree", interior="top2"),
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
    model: PolicyEvaluator, batch: managym.ObservationBatch
) -> tuple[np.ndarray, np.ndarray]:
    return model.forward(model.policy.prepare(batch, inference=True))


def predict(
    model: PolicyEvaluator, obs: managym.Observation
) -> tuple[FloatArray, float]:
    batch = encode_policy_observations([obs], model.policy.observation_space.layout)
    logits, values = forward(model, batch)
    (prior,) = policy_probabilities(logits, [len(obs.action_space.actions)])
    if np.any(prior <= 0):
        raise ValueError("checkpoint cannot represent every legal root or leaf offer")
    return prior, float(values[0])


@dataclass(frozen=True)
class TreeEvaluator:
    model: PolicyEvaluator
    root: FloatArray
    interior: Literal["plain", "top2"]

    def root_priors(
        self, observation: managym.Observation | None, *, action_count: int
    ) -> FloatArray:
        if len(self.root) != action_count:
            raise ValueError("determinization changed root offers")
        return self.root

    def evaluate(
        self,
        env: managym.Env,
        observation: managym.Observation,
        *,
        root_player: int,
        node_player: int,
        seed: int,
        max_steps: int,
        branch_session: BranchSession | None = None,
    ) -> LeafEvaluation:
        prior, signed = predict(self.model, observation)
        value = signed if node_player == root_player else -signed
        return LeafEvaluation(interior_prior(prior, self.interior), (value + 1) / 2)


@dataclass(frozen=True)
class Choice:
    action: int
    reason: str
    branches: int = 0
    depth: int = 0
    commands: int = 0


def flat_choice(
    arm: Arm,
    env: managym.Env,
    prior: FloatArray,
    model: PolicyEvaluator,
    seed: int,
    check: Callable[[], None],
) -> Choice:
    restricted, actions = restrict_prior(prior, arm.root_floor)
    if arm.gate == "floor":
        if np.count_nonzero(prior >= 0.01) <= 1:
            return Choice(int(prior.argmax()), "floor-skip")
    elif prior.max() >= 0.98:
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
    )


def choose(
    arm: Arm,
    model: PolicyEvaluator,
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
        if arm.interior not in ("plain", "top2"):
            raise ValueError("unknown PUCT interior policy")
        tree = determinized_puct(
            env,
            simulations=arm.budget,
            worlds=2,
            seed=seed,
            root_observation=obs,
            evaluator=TreeEvaluator(model, prior, arm.interior),
            deadline=deadline,
        )
        leaders = np.flatnonzero(tree.visit_counts == tree.visit_counts.max())
        action = int(leaders[np.argmax(tree.q_values[leaders])])
        # One native Command per newly expanded node. World roots cost no Command.
        choice = Choice(
            action,
            "search",
            tree.simulations,
            tree.max_depth,
            tree.tree_nodes - tree.worlds,
        )
    check()
    elapsed = perf_counter() - started
    return choice.action, {
        "seconds": elapsed,
        "reason": choice.reason,
        "branches": choice.branches,
        "deepest_ply": choice.depth,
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
        ref.path, deal.precision, device=device, bucketed_shapes=True, live_tokens=True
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
                    seed = mix_seed(mix_seed(deal.seed, actor), counts[actor])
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
                    "arm": match.players[seat].name,
                    "opposing_arm": match.players[1 - seat].name,
                    "valid": True,
                    "replay_sha256": sha256(blob).hexdigest(),
                }
            )
    hardware: str = device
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
    tree: Literal["tree-plain", "tree-top2"]
    # Best filtered flat arm supplies one rule to compare at both horizons.
    interior: Literal["floor", "top2", "mass95", "sharp"]
    budgets: dict[str, int] = Field(strict=True)

    def comparisons(self) -> list[tuple[str, str]]:
        pairs = [(name, "raw") for name in ("incumbent", self.flat, self.tree)]
        pairs.extend(
            [
                (self.flat, "incumbent"),
                (self.tree, self.flat),
                ("tree-top2", "tree-plain"),
            ]
        )
        pairs.extend((f"flat-{self.interior}-{d}", f"flat-plain-{d}") for d in (12, 24))
        return pairs


def eval_jobs(state: ExperimentState) -> list[EvalJob]:
    from experiments.search_filtering import play

    checkpoint: CheckpointRef = {
        "width64": GPU_CHECKPOINT,
        "champion": CHAMPION_CHECKPOINT,
    }[os.environ.get("MANABOT_FILTER_CHECKPOINT", "width64")]
    precision = "bf16" if checkpoint == CHAMPION_CHECKPOINT else "float32"
    arms = screen()
    selection = os.environ.get("MANABOT_FILTER_BUDGETS")
    calibration = int(os.environ.get("MANABOT_FILTER_CALIBRATE", "0"))
    if calibration not in (0, 1, 2) or (calibration and not selection):
        raise ValueError("calibration requires finalist budgets and a pass of 1 or 2")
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
            if budget < (2 if arms[name].method == "tree" else 1):
                raise ValueError(f"invalid allocation for {name}")
            arms[name] = arms[name].model_copy(update={"budget": budget})
        if calibration:
            phase = "calibration"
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
            tags=(phase,),
        )
        for i, (first, second) in product(indices, pairs)
    )
    return [
        EvalJob(
            tournament=Benchmark(
                name=ARENA,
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
            setup=machine_setup(" --extra artifacts --extra evaluation"),
            extras=("artifacts", "evaluation"),
            max_hours=4,
            max_usd=Decimal("7"),
            max_attempts=1,
        )
    ]


def report() -> Report:
    return Report(
        evals=tuple(
            Matrix(
                title=title,
                rows="arm",
                columns="opposing_arm",
                matches=Matches(tag=phase),
            )
            for phase, title in (
                ("screen", "Fixed-budget screening"),
                ("confirmation", "Fresh-deal confirmation"),
            )
        ),
        score=Score(
            table="plays", value="score", reference=0.5, unit="games", range=(0, 1)
        ),
        perf=(),
        ml=(),
    )
