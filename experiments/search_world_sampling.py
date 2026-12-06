"""Open-deck TLA hidden-world study. Each Etude match owns a four-leg deal.

The first declaration measures each search on a common raw-policy trajectory.
After calibration, commit the matched counts for the screen, then the selected
contrast for fresh deals. Scoring uses the batched search from MTG-677.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Sequence
from contextlib import closing
from dataclasses import dataclass
from decimal import Decimal
from itertools import combinations, combinations_with_replacement, islice
import json
from math import comb, prod
import os
from pathlib import Path
from time import perf_counter
from typing import TYPE_CHECKING, Literal

from etude.checkpoints import CheckpointRef
from etude.eval.records import (
    Benchmark,
    CheckpointPlayer,
    Environment,
    Match,
    Seating,
    checkpoint_player,
)
from etude.eval.result import Result, Row
from etude.jobs import EvalJob, ExperimentState
from etude.records import ArtifactRef
from etude.report import Curve, Matches, Ranking, Report, Score, markdown_file
from etude.spec import Variable
import numpy as np
from pydantic import BaseModel

from manabot.env.match import Match as EngineMatch
from manabot.eval.tla_trophy_deals import (
    filtered_pool_pairing,
    held_out_deal,
    scoring_sources,
)
from manabot.experiment.setup import machine_setup
from manabot.infra.provenance import source_bundle_sha256
from manabot.recipes.tla_trophy_pools import corpus_input, playable
from manabot.sim.search.mirror_tree import mirror_tree
import managym
from managym.decision import DecisionFrame
from managym.recording import ScalarCapture
from managym.replay import RecordWalker
from managym.search import FloatArray, regularized_update

if TYPE_CHECKING:
    from manabot.sim.policy_provider import BaselineSession

Arm = Literal["flat", "strata", "independent", "tree", "refresh", "pass"]
Stage = Literal["calibration", "screen", "confirmation"]
INCUMBENT: dict[Arm, Arm] = {
    "strata": "flat",
    "independent": "flat",
    "refresh": "tree",
    "pass": "flat",
}
NOMINAL: dict[Arm, int] = {
    "flat": 16,
    "tree": 4,
    "strata": 16,
    "independent": 16,
    "refresh": 4,
    "pass": 16,
}
# Change candidate counts for a second timing pass if the first misses ±10%.
CALIBRATION = NOMINAL.copy()
# Commit matched counts and then the winning contrast before fresh play.
MATCHED: dict[Arm, int] = {"strata": 16, "independent": 16, "refresh": 2, "pass": 16}
FINALIST: Arm | None = "strata"
CONFIRMATION_DEALS = 32
ARENA = "search-world-sampling"
POLICY = CheckpointRef(
    experiment="tla_trophies_floor",
    job="tau-x2",
    seed=40902,
    name="out/policies/00001000-raw.safetensors",
    at={"updates": 1000},
    artifact=ArtifactRef(
        uri="r2://manabot/jobs/tla_trophies_floor/tau-x2@40902/out/policies/00001000-raw.safetensors",
        sha256="e99899b91d7a20a86ff69645dc094eb475894afb491b9eee5d08f84506a20bbd",
        size_bytes=5671666,
    ),
)


class Panel(BaseModel):
    index: int
    stage: Stage
    budgets: dict[Arm, int]


@dataclass(frozen=True)
class HandStratum:
    hand: dict[str, int]
    mass: float


def stratify(
    pool: Counter[str],
    known: Counter[str],
    size: int,
    count: int,
    rng: np.random.Generator,
) -> list[HandStratum]:
    """One representative per stratum, with independent libraries for spare draws."""
    cards = sorted(+pool)
    support = []
    for names in combinations_with_replacement(cards, size):
        hand = Counter(names)
        copies = prod(comb(pool[name], n) for name, n in hand.items())
        if copies:
            support.append((copies, dict(known + hand)))
    support.sort(key=lambda item: -item[0])
    total = comb(pool.total(), size)
    if not support or sum(copies for copies, _ in support) != total:
        raise ValueError("incomplete physical hand support")
    if len(support) > count:
        tail = support[count - 1 :]
        copies = np.array([n for n, _ in tail], dtype=np.float64)
        tail_mass = int(sum(n for n, _ in tail))
        selected = rng.choice(len(tail), p=copies / tail_mass)
        support = [*support[: count - 1], (tail_mass, tail[selected][1])]
    masses = np.array([n / total for n, _ in support])
    replicas = np.ones(len(support), dtype=int)
    for _ in range(count - len(support)):
        replicas[np.argmax(masses / replicas)] += 1
    return [
        HandStratum(hand, float(mass / n))
        for (_, hand), mass, n in zip(support, masses, replicas, strict=True)
        for _ in range(n)
    ]


def seed_from(rng: np.random.Generator) -> int:
    return int(rng.integers(2**63))


def pass_index(frame: DecisionFrame) -> int | None:
    return next(
        (
            i
            for i, offer in enumerate(frame.offers)
            if (offer.get("public_commitment") or {}).get("kind") == "pass_priority"
        ),
        None,
    )


def pass_worlds(
    previous: managym.GameSnapshot,
    env: managym.Env,
    frame: DecisionFrame,
    count: int,
    session: BaselineSession,
    rng: np.random.Generator,
    check: Callable[[], None],
) -> tuple[list[managym.GameSnapshot], list[float]]:
    """One-step importance sampling. Only hypothetical acting views reach inference."""
    from managym.policy import encode_policy_observations
    from managym.search import policy_probabilities

    current_hash = env.semantic_viewer_state_hash(frame.actor)
    survivors, observations, actions, scored = [], [], [], []
    for _ in range(count):
        check()
        branch = previous.restore()
        branch.determinize(seed_from(rng), frame.actor)
        offer = pass_index(
            DecisionFrame.from_json(branch.semantic_decision_frame_json())
        )
        if offer is None:
            continue
        before = branch.decision_observation()
        _, _, terminal, truncated, _ = branch.step(offer)
        if terminal or truncated or branch.current_agent_index() != frame.actor:
            continue
        if branch.semantic_viewer_state_hash(frame.actor) != current_hash:
            continue
        if (
            DecisionFrame.from_json(branch.semantic_decision_frame_json()).offers
            != frame.offers
        ):
            continue
        if len(before.action_space.actions) > 1:
            scored.append(len(survivors))
            observations.append(before)
            actions.append(offer)
        survivors.append(branch.snapshot())
    if not survivors:
        return [], []
    probabilities = np.ones(len(survivors))
    if observations:
        batch = encode_policy_observations(observations, session.observation_layout())
        logits, _ = session.evaluate(batch)
        priors = policy_probabilities(logits, batch.action_counts)
        probabilities[scored] = [p[a] for p, a in zip(priors, actions, strict=True)]
    return survivors, probabilities.tolist()


def refreshed_tree(
    worlds: Sequence[managym.GameSnapshot],
    prior: FloatArray,
    session: BaselineSession,
    rng: np.random.Generator,
    check: Callable[[], None],
) -> FloatArray:
    """Batch second-ply chance samples by interior information set before backup."""
    from managym.policy import encode_policy_observations
    from managym.search import Root, policy_probabilities, rollout_values

    viewer = worlds[0].acting_player
    values = np.empty((len(worlds), len(prior)))
    parents, observations, roots = [], [], []
    for i, world in enumerate(worlds):
        for action in range(len(prior)):
            check()
            child = world.restore()
            observation, _, terminal, truncated, _ = child.step(action)
            if truncated:
                raise ValueError("tree root action truncated")
            if terminal:
                winner = child.winner_index()
                values[i, action] = (
                    0 if winner is None else (1 if winner == viewer else -1)
                )
                continue
            actor = observation.agent.player_index
            snapshot = child.snapshot()
            other = snapshot.restore(
                managym.RestoreOptions.shuffle_libraries(seed_from(rng))
            )
            offers = range(child.action_count())
            roots.append(
                Root(
                    actor,
                    [snapshot, other.snapshot()],
                    [0.5, 0.5],
                    offers,
                    [[0] * len(offers)] * 2,
                )
            )
            observations.append(observation)
            parents.append((i, action, 1 if actor == viewer else -1))
    if roots:
        layout = session.observation_layout()
        batch = encode_policy_observations(observations, layout)
        logits, _ = session.evaluate(batch)
        priors = policy_probabilities(logits, batch.action_counts)
        leaves = rollout_values(roots, session.evaluate, layout, depth=1, check=check)
        for (i, a, sign), p, leaf in zip(parents, priors, leaves, strict=True):
            target = regularized_update(
                p, leaf.pooled, np.full_like(p, 1 / len(p)), alpha=0.02, beta=1
            )
            values[i, a] = sign * (target @ leaf.pooled)
    return values.mean(axis=0)


@dataclass
class Decision:
    action: int
    gap: float | None
    top: int
    seconds: float
    samples: int = 0
    unique: int = 0
    ess: float = 0
    hand_ess: float = 0
    pass_survivors: int | None = None
    zero_likelihoods: int | None = None
    equal_weight_gap: float | None = None


def search(
    env: managym.Env,
    obs: managym.Observation,
    session: BaselineSession,
    arm: Arm,
    count: int,
    seed: int,
    previous: managym.GameSnapshot | None,
) -> Decision:
    from managym.policy import encode_policy_observations
    from managym.search import (
        Root,
        physical_search_worlds,
        policy_probabilities,
        restrict_prior,
        rollout_values,
        sample_search_target,
    )

    started = perf_counter()

    def check() -> None:
        if perf_counter() - started > 120:
            raise TimeoutError("search exceeded 120 seconds")

    layout = session.observation_layout()
    batch = encode_policy_observations([obs], layout)
    logits, _ = session.evaluate(batch)
    (prior,) = policy_probabilities(logits, batch.action_counts)
    tree = arm in ("tree", "refresh")
    p, actions = restrict_prior(prior, 0 if tree else 0.01)
    if len(actions) == 1:
        return Decision(actions[0], None, actions[0], perf_counter() - started)
    frame = DecisionFrame.from_json(env.semantic_decision_frame_json())
    viewer = frame.actor
    rng = np.random.default_rng(seed ^ 0x4A6B)
    seeds = (
        np.random.default_rng(seed ^ 0x98BCDA)
        .integers(0, 2**63, size=(count, len(prior)))
        .tolist()
    )
    seeds = [[row[a] for a in actions] for row in seeds]
    worlds, weights = [], []
    survivors = zero_likelihoods = None
    if arm == "pass" and previous is not None and previous.acting_player != viewer:
        worlds, weights = pass_worlds(previous, env, frame, count, session, rng, check)
        survivors = len(worlds)
        zero_likelihoods = weights.count(0.0)
        if total := sum(weights):
            weights = [w / total for w in weights]
        else:
            worlds.clear()
    if arm == "strata":
        encoded = env.hidden_hand_constraints_json(viewer)
        c = json.loads(encoded)
        known = Counter(c["known_hand"])
        size = c["hand_size"] - known.total()
        if size <= 3 and not any(
            c.get(k) for k in ("foretold", "face_down_exile", "retained_selection")
        ):
            pool = Counter(c["pool"]) - known - Counter(c.get("known_library", {}))
            for row in stratify(pool, known, size, count, rng):
                branch = env.materialize_sampled_hand(
                    viewer, encoded, row.hand, seed_from(rng)
                )
                worlds.append(branch.snapshot())
                weights.append(row.mass)
    if not worlds:
        samples = physical_search_worlds(
            env, frame, env.semantic_viewer_state_hash(viewer), seed=seed, check=check
        )
        worlds = [w.snapshot for w in islice(samples, count)]
        weights = [1 / count] * count
    roots = [Root(viewer, worlds, weights, actions, seeds[: len(worlds)])]
    unweighted = None
    if arm == "tree":

        def evaluate(
            batch: managym.ObservationBatch,
        ) -> tuple[list[FloatArray], np.ndarray]:
            logits, estimates = session.evaluate(batch)
            return policy_probabilities(logits, batch.action_counts), estimates

        q = mirror_tree(
            worlds,
            p,
            layout,
            evaluate,
            lambda x: x,
            depth=2,
            budget=2**63 - 1,
            seed=seed,
            skip_trivial=True,
            include_own=worlds[0].decision_memory_include_own,
            restore=managym.RestoreOptions.exact(),
            check=check,
        ).action_values
    elif arm == "refresh":
        q = refreshed_tree(worlds, p, session, rng, check)
    else:
        if arm == "independent":
            roots = []
            for j, a in enumerate(actions):
                shuffled = [
                    s.restore(managym.RestoreOptions.shuffle_libraries(seed_from(rng)))
                    for s in worlds
                ]
                roots.append(
                    Root(viewer, shuffled, weights, [a], [[row[j]] for row in seeds])
                )
        leaves = rollout_values(roots, session.evaluate, layout, depth=12, check=check)
        q = np.full_like(prior, np.nan)
        q[actions] = np.concatenate([leaf.pooled for leaf in leaves])
        if survivors and survivors != zero_likelihoods:
            unweighted = np.full_like(prior, np.nan)
            unweighted[actions] = leaves[0].values.mean(axis=0)
    target = regularized_update(p, q, np.full_like(p, 1 / len(p)), alpha=0.02, beta=1)
    chosen = sample_search_target(target, seed=seed)
    check()
    elapsed = perf_counter() - started
    # Count only simulated hands, after stopping the decision clock.
    hand_mass: Counter[tuple[tuple[str, int], ...]] = Counter()
    for snapshot, weight in zip(worlds, weights, strict=True):
        cards = snapshot.restore().hand_snapshot(1 - viewer).cards
        hand_mass[tuple(sorted(cards.items()))] += weight
    a, b = sorted(actions, key=lambda a: -p[a])[:2]
    return Decision(
        chosen,
        float(q[a] - q[b]),
        int(target.argmax()),
        elapsed,
        len(worlds),
        len(hand_mass),
        float(1 / np.dot(weights, weights)),
        1 / sum(w * w for w in hand_mass.values()),
        survivors,
        zero_likelihoods,
        None if unweighted is None else float(unweighted[a] - unweighted[b]),
    )


def play(match: Match[Panel]) -> Result:
    """One complete crossed block, with a native record for every leg."""
    from manabot.sim.policy_provider import BaselineFactory, BaselineSession
    from managym.policy import PolicySpec, encode_policy_observations
    from managym.search import policy_probabilities, sample_search_target

    panel = Panel.model_validate(match.config)
    player = match.players[0]
    if not isinstance(player, CheckpointPlayer):
        raise ValueError("width-64 screen needs the pinned trophy checkpoint")
    deal = held_out_deal(panel.index)
    pairing = filtered_pool_pairing(deal, playable("held_out"), corpus_input().sha256)
    matchup = pairing.matchup.model_copy(update={"decklists": "open"})
    candidate_arm = next(iter(panel.budgets))
    calibration = panel.stage == "calibration"
    base = INCUMBENT.get(candidate_arm, "flat")
    spec = PolicySpec("manabot", str(player.checkpoint.path))
    factory = BaselineFactory(spec)
    output = Path(os.environ["ETUDE_OUTPUT_DIR"]) / match.key
    output.mkdir(parents=True, exist_ok=True)
    games: list[Row] = []
    timings: list[Row] = []
    variances: list[Row] = []
    with closing(BaselineSession(spec, seed=0)) as session:
        layout = session.observation_layout()
        for leg in range(4):
            setup = EngineMatch(matchup.match(leg)).to_rust()
            factory.admit(setup)
            env = managym.Env(seed=deal.seed, skip_trivial=True)
            capture = ScalarCapture(deal.seed, record_in_memory=True)
            candidate = leg % 2
            probed = set()
            previous = None
            snapshot_cost = [0.0, 0.0]
            passer = None
            obs, _ = capture.reset(env, setup)
            try:
                for ordinal in range(10_000):
                    actor = int(obs.agent.player_index)
                    search_seed = (deal.seed << 32) + ((leg % 2) << 24) + ordinal
                    frame = DecisionFrame.from_json(env.semantic_decision_frame_json())
                    is_pass = passer is not None and passer != actor
                    previous_for_search = previous if is_pass else None
                    constraints = json.loads(env.hidden_hand_constraints_json(actor))
                    hidden = constraints["hand_size"] - sum(
                        constraints["known_hand"].values()
                    )
                    turn = obs.turn.turn_number
                    if calibration:
                        arms = tuple(panel.budgets)
                        batch = encode_policy_observations([obs], layout)
                        logits, _ = session.evaluate(batch)
                        action = sample_search_target(
                            policy_probabilities(logits, batch.action_counts)[0],
                            seed=search_seed,
                        )
                    else:
                        arms = (candidate_arm if actor == candidate else base,)
                    # Alternate timing order to balance warm caches. Replicates
                    # use a separate seed stream from the live action choice.
                    for arm in arms[::-1] if ordinal % 2 else arms:
                        count = panel.budgets.get(arm, NOMINAL[arm])
                        bucket = arm, min(hidden, 4), is_pass, turn >= 7
                        repeats = 4 if calibration and bucket not in probed else 1
                        gaps: list[float] = []
                        modes: list[int] = []
                        for repeat in range(repeats):
                            decision = search(
                                env,
                                obs,
                                session,
                                arm,
                                count,
                                search_seed + (repeat << 48),
                                previous_for_search,
                            )
                            timings.append(
                                {
                                    "arm": arm,
                                    "seat": int(not calibration and arm == base),
                                    "stage": panel.stage,
                                    "worlds": count,
                                    "deal": panel.index,
                                    "leg": leg,
                                    "decision": ordinal,
                                    "turn": turn,
                                    "hidden": hidden,
                                    "after_pass": is_pass,
                                    "repeat": repeat,
                                    "top": decision.top,
                                    "gap": decision.gap,
                                    "seconds": decision.seconds
                                    + (snapshot_cost[actor] if arm == "pass" else 0),
                                    "samples": decision.samples,
                                    "unique_hands": decision.unique,
                                    "ess": decision.ess,
                                    "hand_ess": decision.hand_ess,
                                    "pass_survivors": decision.pass_survivors,
                                    "zero_likelihoods": decision.zero_likelihoods,
                                    "equal_weight_gap": decision.equal_weight_gap,
                                }
                            )
                            if not calibration:
                                action = decision.action
                            if decision.gap is None:
                                break
                            gaps.append(decision.gap)
                            modes.append(decision.top)
                            probed.add(bucket)
                        if len(gaps) > 1:
                            variances.append(
                                {
                                    "seat": 0,
                                    "arm": arm,
                                    "deal": panel.index,
                                    "leg": leg,
                                    "decision": ordinal,
                                    "hidden": hidden,
                                    "turn": turn,
                                    "after_pass": is_pass,
                                    "variance": float(np.var(gaps, ddof=1)),
                                    "disagreement": sum(
                                        a != b for a, b in combinations(modes, 2)
                                    )
                                    / comb(len(modes), 2),
                                }
                            )
                    # Only public pass evidence authorizes conditioning the next root.
                    previous = None
                    snapshot_cost[actor] = 0.0
                    passer = actor if pass_index(frame) == action else None
                    if (
                        "pass" in panel.budgets
                        and passer is not None
                        and (calibration or actor != candidate)
                    ):
                        started = perf_counter()
                        previous = env.snapshot()
                        snapshot_cost[1 - actor] += perf_counter() - started
                    obs, _, ended, truncated, _ = capture.step(env, action)
                    if truncated:
                        raise ValueError("game truncated")
                    if ended:
                        break
                else:
                    raise ValueError("game exceeded 10,000 decisions")
                record = capture.snapshot()
                walker = RecordWalker(record)
                for _ in walker.run():
                    pass
                if (
                    walker.stop is None
                    or walker.stop.status != "complete"
                    or walker.stop.winner != env.winner_index()
                ):
                    raise ValueError(
                        f"deal {panel.index} leg {leg} replay: {walker.stop}"
                    )
                winner = env.winner_index()
                games.append(
                    {
                        "seat": 0,
                        "arm": "raw" if calibration else candidate_arm,
                        "leg": leg,
                        "deal": panel.index,
                        "stage": panel.stage,
                        "score": None
                        if panel.stage == "calibration"
                        else (0.5 if winner is None else float(winner == candidate)),
                        "winner": winner,
                        "decisions": ordinal + 1,
                    }
                )
            finally:
                path = output / f"leg-{leg}.json"
                path.write_text(capture.snapshot().model_dump_json(by_alias=True))
                capture.close()
    summary = []
    for arm in panel.budgets.keys() | {base}:
        roots = [r for r in timings if r["arm"] == arm and r["repeat"] == 0]
        if not roots:
            continue
        seconds = np.array([r["seconds"] for r in roots], dtype=float)
        searched = np.array([bool(r["samples"]) for r in roots])
        summary.append(
            {
                "arm": arm,
                "seat": int(not calibration and arm == base),
                "roots": len(roots),
                "total_seconds": float(seconds.sum()),
                "p95_seconds": float(np.quantile(seconds, 0.95)),
                "searched_seconds": float(seconds[searched].mean())
                if searched.any()
                else None,
                "skip_rate": float(1 - searched.mean()),
            }
        )
    return Result(
        tables={
            "games": games,
            "decisions": timings,
            "timing": summary,
            **({"variance": variances} if variances else {}),
        },
        execution={"evaluator": session.runner_identity},
    )


def eval_jobs(state: ExperimentState) -> list[EvalJob]:
    from experiments.search_world_sampling import play

    stage: Stage
    if FINALIST is not None:
        stage = "confirmation"
        budgets = {FINALIST: MATCHED[FINALIST]}
        indices = range(240, 240 + CONFIRMATION_DEALS)
    elif MATCHED:
        stage = "screen"
        budgets = MATCHED
        indices = range(200, 204)
    else:
        stage = "calibration"
        budgets = CALIBRATION
        indices = range(200, 204)
    reference = checkpoint_player(POLICY)

    def seat(name: Arm, worlds: int) -> CheckpointPlayer:
        return reference.model_copy(
            update={"name": name, "config": {"arm": name, "worlds": worlds}}
        )

    seatings = []
    if stage == "calibration":
        seatings = [
            Seating(
                name=f"calibration {i}",
                games=1,
                players=(reference, reference),
                config=Panel(index=i, stage=stage, budgets=budgets),
                tags=(stage,),
            )
            for i in indices
        ]
    else:
        for arm, count in budgets.items():
            for i in indices:
                seatings.append(
                    Seating(
                        name=f"{stage} {arm} {i}",
                        games=1,
                        players=(
                            seat(arm, count),
                            seat(INCUMBENT[arm], NOMINAL[INCUMBENT[arm]]),
                        ),
                        config=Panel(index=i, stage=stage, budgets={arm: count}),
                        tags=(stage, arm),
                    )
                )
    environment = Environment(
        name=ARENA,
        files=source_bundle_sha256([*scoring_sources(), Path(__file__).resolve()]),
        config={"pools": corpus_input().sha256, "decklists": "open"},
    )
    return [
        EvalJob(
            play=play,
            workers=1,
            tournament=Benchmark(
                name=f"{ARENA}-{stage}-{environment.identity[:12]}",
                environment=environment,
                seatings=tuple(seatings),
            ),
            inputs=(corpus_input(),),
            setup=machine_setup(" --extra artifacts --extra evaluation --extra mlx"),
            extras=("artifacts", "evaluation", "mlx"),
            max_hours=8,
            max_usd=Decimal(14),
            max_attempts=1,
            # One slot of a packed machine; both arms share this limit. Eager
            # CUDA forwards avoid the compiled bucketed-batch guard failure (c59c67).
            environment=(
                Variable(name="OMP_NUM_THREADS", value="1"),
                Variable(name="MKL_NUM_THREADS", value="1"),
                Variable(name="MANABOT_TORCH_COMPILE", value="0"),
            ),
        )
    ]


def report() -> Report:
    return Report(
        title="Sample physical deals and share library order across moves",
        summary=(
            "Shared library order cut root value-gap variance by 21% at the same cost, "
            "while exact hand strata scored 51.6% but made value gaps noisier with small hidden hands."
        ),
        tier="experiment",
        verdict="kept",
        tags=("search", "world-sampling", "belief", "tla"),
        revisit=(
            "hand strata with multiple tail draws",
            "selective library refresh",
            "multi-action or learned opponent belief",
        ),
        lead=Ranking(
            title="Exact hand strata against uniform physical deals",
            by="arm",
            matches=Matches(tag="confirmation"),
            caption="Exact hand strata scored 51.6% over 32 fresh deals without establishing a strength gain.",
        ),
        body=markdown_file("reports/search_world_sampling.md"),
        score=Score(table="games", value="score", reference=0.5, unit="games"),
        evals=(
            Curve(
                title="Calibration time per decision",
                split="arm",
                matches=Matches(tag="calibration"),
                score=Score(
                    table="timing",
                    value="total_seconds",
                    per="roots",
                    unit="seconds per decision",
                ),
            ),
            *[
                Ranking(
                    title=f"{stage.title()} score", by="arm", matches=Matches(tag=stage)
                )
                for stage in ("screen", "confirmation")
            ],
        ),
    )
