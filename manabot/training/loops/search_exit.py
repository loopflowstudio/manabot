"""Train on closed-deck Expert Iteration targets, optionally interleaved with RL.

Only the teacher receives the opponent's submitted deck. The student and the
rollout policy both see ordinary acting-viewer observations.
"""

from collections.abc import Callable
from contextlib import nullcontext
from dataclasses import dataclass, field, replace
from itertools import islice
from pathlib import Path
from time import perf_counter

from etude.train.tracking import TrainingRun
import numpy as np
from pydantic import BaseModel, ConfigDict, Field, model_validator
import torch

from manabot.backends.torch import rl, runtime
from manabot.backends.torch.arrays import to_numpy
from manabot.backends.torch.compile import eager_forward
from manabot.backends.torch.learner import Learner, update_ema
from manabot.backends.torch.policy import ActorCritic
from manabot.env.match import Match
from manabot.infra.config import MatchConfig
from manabot.infra.profiler import Profiler
from manabot.sim.search.local_update_receipt import LocalSearchConfig
from manabot.training.learning import DampedPolicyLearning
from manabot.training.loops.self_play import (
    Counts,
    SelfPlay,
    collection_layout,
    resource_metrics,
    root_match,
    run_training,
)
from manabot.training.state.game_errors import (
    GameAttempt,
    GameErrorLimit,
    GameErrorState,
    GameOutcome,
    RecordAttempt,
    settle,
)
from manabot.training.updates.search_target import (
    SearchTarget,
    SearchTargetLearning,
    search_policy,
    search_target_quality,
    update_search_target_iteration,
)
import managym
from managym.decision import DecisionFrame
from managym.search import (
    Root,
    SearchError,
    physical_search_worlds,
    policy_probabilities,
    restrict_prior,
    rollout_values,
)


class SearchExit(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    self_play: SelfPlay
    search: LocalSearchConfig
    target_learning: SearchTargetLearning = SearchTargetLearning()
    # None collects just the initial cohort, for whole-game throughput cells.
    batch_roots: int | None = Field(default=2048, ge=1)
    search_streams: int = Field(default=64, ge=1)
    hybrid_rl_steps: int = Field(default=0, ge=0)

    @model_validator(mode="after")
    def admit_teacher(self) -> "SearchExit":
        base = self.self_play
        disclosure = (
            base.deck_source.decklists
            if base.deck_source is not None
            else root_match(base).decklists
        )
        if disclosure != "closed":
            raise ValueError("ExIt needs closed-deck games")
        model = base.model
        if (
            model is None
            or model.value_kind != "scalar"
            or model.decision_memory != "none"
        ):
            raise ValueError("ExIt requires a non-recurrent v11 scalar policy")
        if not isinstance(base.learning, DampedPolicyLearning):
            raise ValueError("ExIt shares the damped-policy Adam schedule")
        if self.search.full_probability == 0:
            raise ValueError("ExIt needs a positive probability of searching")
        if base.behavior != "current-self" or base.learning_seats != "both":
            raise ValueError("ExIt collects from the current policy in both seats")
        if base.deck_schedule is not None or base.matchup_curriculum != "fixed":
            raise ValueError(
                "ExIt uses the same fixed deck source for search and self-play"
            )
        if (
            base.snapshot is not None
            or base.learning.kickstart is not None
            or base.deck_belief is not None
            or base.hand_belief is not None
            or base.learner_transitions is not None
        ):
            raise ValueError(
                "ExIt uses only the shared damped-policy optimizer and schedule"
            )
        return self


def search_exit(
    settings: SearchExit,
    run: TrainingRun,
    *,
    updates: int,
    max_training_seconds: float | None = None,
) -> Path:
    """Finish and save each generation before switching objectives or stopping."""
    settings = SearchExit.model_validate(settings.model_dump())
    return run_training(
        settings.self_play,
        run,
        updates=updates,
        max_training_seconds=max_training_seconds,
        search_exit=settings,
    )


@dataclass(frozen=True)
class SearchCollection:
    targets: list[SearchTarget]
    games: int
    decisions: int
    contested: int
    searched: int
    fallbacks: int
    root_position_sum: float
    game_errors: GameErrorState
    phases: dict[str, float]


@dataclass
class GameTrace:
    setup: managym.GameSetup
    seed: int
    started: float = field(default_factory=perf_counter)
    actions: list[int] = field(default_factory=list)
    pending: list[SearchTarget] = field(default_factory=list)


def search_root(
    snapshot: managym.GameSnapshot,
    setup: managym.GameSetup,
    actions: list[int],
    search: LocalSearchConfig,
    seed: int,
    check: Callable[[], None],
) -> Root:
    engine = snapshot.restore()
    live_frame = DecisionFrame.from_json(engine.semantic_decision_frame_json())
    viewer = live_frame.actor
    hidden = engine.hypothesize_decklist(
        engine.known_decklist(viewer), setup[1 - viewer].deck, seed
    )
    frame = DecisionFrame.from_json(hidden.semantic_decision_frame_json())
    if frame.actor != viewer or frame.offers != live_frame.offers:
        raise SearchError("exit_offer_mismatch", "Hypothesis changed the live offers.")
    samples = list(
        islice(
            physical_search_worlds(
                hidden,
                frame,
                hidden.semantic_viewer_state_hash(viewer),
                seed=seed,
                check=check,
            ),
            max(2, search.world_count(len(actions))),
        )
    )
    return Root.from_physical_worlds(viewer, samples, actions)


def _settle_game(
    settings: SelfPlay,
    state: GameErrorState,
    record_attempt: RecordAttempt | None,
    game: GameTrace,
    slot: int,
    actor: int,
    outcome: GameOutcome,
    info: dict,
) -> GameErrorState:
    policy = settings.game_errors
    if policy is None:
        if outcome != "completed":
            raise RuntimeError(f"ExIt game did not complete: {outcome}")
        return state
    setup = game.setup
    complete = outcome == "completed"
    attempt = GameAttempt(
        stream=slot,
        seed=game.seed,
        seat=actor,
        matchup=MatchConfig.from_players(
            setup[0],
            setup[1],
            decklists="closed",
            mana_floats=setup.mana_floats,
            mana_payment=setup.mana_payment,
        ),
        outcome=outcome,
        actions=game.actions,
        error_class=info.get("game_error_class", outcome) if not complete else None,
        error=info.get("game_error", outcome) if not complete else None,
        frame_json=info.get("game_error_frame"),
        native_trace=info.get("game_error_trace"),
        observation=settings.observation,
        valid_samples=len(game.pending) if complete else 0,
        discarded_samples=0 if complete else len(game.pending),
        seconds=perf_counter() - game.started,
    )
    state = (
        record_attempt(state, attempt)
        if record_attempt
        else settle(state, attempt, policy)
    )
    if state.stop_reason:
        raise GameErrorLimit(state.stop_reason)
    return state


@torch.no_grad()
def collect_search_targets(
    settings: SearchExit,
    learner: Learner[ActorCritic],
    rng: np.random.Generator,
    *,
    seed: int,
    check: Callable[[], None],
    game_errors: GameErrorState | None = None,
    record_attempt: RecordAttempt | None = None,
) -> SearchCollection:
    """Stop admitting games at the root quota, but search live games to the end."""
    base, search = settings.self_play, settings.search
    agent = learner.agent
    layout = agent.observation_space.layout
    profiler = Profiler()
    errors = game_errors if game_errors is not None else GameErrorState()
    size = settings.search_streams
    active = [True] * size
    buffers = {
        "rewards": np.zeros(size, dtype=np.float64),
        "terminated": np.zeros(size, dtype=np.uint8),
        "truncated": np.zeros(size, dtype=np.uint8),
    }
    targets: list[SearchTarget] = []
    pending = games = decisions = contested = searched = fallbacks = 0
    root_position_sum = 0.0

    with profiler.track("collection"):
        vector = managym.VectorEnv(
            size,
            seed=seed,
            threads=min(size, base.workers),
            decision_events=layout.policy_history,
        )
        vector.set_observation_layout(buffers, layout, base.observation.action_overflow)
        if (source := base.deck_source) is not None:
            vector.set_training_decks(
                source.players(),
                distinct=source.sampling == "uniform-distinct-v1",
                group_sizes=source.group_sizes or None,
            )
        vector.reset_all_into_buffers(Match(root_match(base)).to_rust())

        traces = [
            GameTrace(setup, game_seed)
            for setup, game_seed in zip(
                vector.current_player_configs(),
                vector.current_game_seeds(),
                strict=True,
            )
        ]
        with agent.inference_scope(layout=collection_layout(base)) as inference:

            def evaluate(
                batch: managym.ObservationBatch,
                *,
                clip_value: bool = True,
            ) -> tuple[np.ndarray, np.ndarray]:
                with (
                    profiler.track("forward"),
                    eager_forward() if batch.batch_size == 1 else nullcontext(),
                    learner.forward_precision(),
                ):
                    prepared = inference.prepare(batch)
                    logits, scores = agent(prepared)
                    rl.require(
                        (torch.isfinite(logits) | ~prepared.legal).all(-1)
                        & torch.isfinite(scores),
                        "nonfinite_search_forward",
                        logits=logits,
                        value=scores,
                    )
                    # The scalar head is unconstrained; continuation outcomes are signed.
                    scores = scores.float()
                    return to_numpy(logits), to_numpy(
                        scores.clamp(-1, 1) if clip_value else scores
                    )

            while any(active):
                check()
                all_rows = vector.observation_rows()
                live = [i for i, enabled in enumerate(active) if enabled]
                rows = [all_rows[i] for i in live]
                first = rows[0][0]
                batch = (
                    first
                    if first.batch_size == len(rows)
                    and all(
                        source is first and row == i
                        for i, (source, row) in enumerate(rows)
                    )
                    else first.gather(rows)
                )
                logits, raw_values = evaluate(batch, clip_value=False)
                priors = policy_probabilities(logits, batch.action_counts)
                choices = [0] * size
                selected = []
                mask = [False] * size
                for slot, prior, raw_value in zip(
                    live, priors, raw_values, strict=True
                ):
                    choices[slot] = int(rng.choice(len(prior), p=prior))
                    _, actions = restrict_prior(prior, search.prior_floor)
                    if len(actions) >= 2 and prior.max() < 0.98:
                        contested += 1
                        if rng.random() < search.full_probability:
                            mask[slot] = True
                            selected.append(
                                (
                                    slot,
                                    prior,
                                    actions,
                                    float(raw_value),
                                    int(rng.integers(2**63)),
                                )
                            )
                prepared_roots = []
                requests = []
                if selected:
                    with profiler.track("determinization"):
                        snapshots = vector.snapshot_slots(mask)
                        for slot, prior, actions, raw_value, local_seed in selected:
                            snapshot = snapshots[slot]
                            assert snapshot is not None
                            try:
                                root = search_root(
                                    snapshot,
                                    traces[slot].setup,
                                    actions,
                                    search,
                                    local_seed,
                                    check,
                                )
                            except (
                                managym.InfeasibleHypothesis,
                                managym.SamplingExhausted,
                                managym.AgentError,
                                SearchError,
                            ):
                                fallbacks += 1
                            else:
                                prepared_roots.append(root)
                                requests.append((slot, prior, actions, raw_value))
                    if prepared_roots:
                        with profiler.track("rollouts"):
                            scores = rollout_values(
                                prepared_roots,
                                evaluate,
                                layout,
                                depth=search.depth,
                                threads=base.workers,
                                forward_rows=512,
                                action_overflow=base.observation.action_overflow,
                                check=check,
                                profiler=profiler,
                            )
                        compact = first.gather(
                            [all_rows[slot] for slot, _, _, _ in requests]
                        )
                        for row, (
                            (slot, prior, actions, raw_value),
                            root,
                            result,
                        ) in enumerate(
                            zip(requests, prepared_roots, scores, strict=True)
                        ):
                            policy = search_policy(
                                prior,
                                actions,
                                result.pooled,
                                alpha=search.alpha,
                                beta=search.beta,
                            )
                            action = actions[int(rng.choice(len(actions), p=policy))]
                            choices[slot] = action
                            traces[slot].pending.append(
                                SearchTarget(
                                    (compact, row),
                                    root.viewer,
                                    prior,
                                    actions,
                                    result.values,
                                    action,
                                    raw_value,
                                    decision_index=len(traces[slot].actions),
                                )
                            )
                        pending += len(requests)
                        searched += len(requests)

                with profiler.track("live_step"):
                    actors = vector.current_agent_indices()
                    if base.game_errors is None:
                        vector.step_into_buffers(choices, active)
                    else:
                        vector.step_isolated_into_buffers(
                            choices, active, base.game_errors.recover_capacity
                        )
                decisions += len(live)
                finished = []
                infos = (
                    vector.get_last_info()
                    if base.game_errors is not None
                    else [{}] * size
                )
                winners = vector.winner_indices()
                for slot in live:
                    game = traces[slot]
                    game.actions.append(choices[slot])
                    info = infos[slot]
                    outcome: GameOutcome
                    if "game_error" in info:
                        outcome = (
                            "resource_limit"
                            if info.get("game_error_kind") == "resource_limit"
                            else "engine_error"
                        )
                    elif buffers["truncated"][slot]:
                        outcome = "truncated"
                    elif buffers["terminated"][slot]:
                        outcome = "completed"
                    elif (
                        base.game_errors is not None
                        and len(game.actions) >= base.game_errors.max_game_actions
                    ):
                        outcome = "action_limit"
                    else:
                        continue
                    errors = _settle_game(
                        base,
                        errors,
                        record_attempt,
                        game,
                        slot,
                        actors[slot],
                        outcome,
                        info,
                    )
                    pending -= len(game.pending)
                    if outcome == "completed":
                        games += 1
                        root_position_sum += sum(
                            target.decision_index for target in game.pending
                        ) / len(game.actions)
                        winner = winners[slot]
                        targets.extend(
                            replace(
                                target,
                                outcome=0
                                if winner < 0
                                else 1
                                if winner == target.viewer
                                else -1,
                            )
                            for target in game.pending
                        )
                    game.pending.clear()
                    active[slot] = False
                    finished.append(slot)
                if (
                    finished
                    and settings.batch_roots is not None
                    and len(targets) + pending < settings.batch_roots
                ):
                    loads = [managym.SlotLoad.fresh(slot) for slot in finished]
                    vector.load_slots_into_buffers(loads)
                    setups, seeds = (
                        vector.current_player_configs(),
                        vector.current_game_seeds(),
                    )
                    for slot in finished:
                        active[slot] = True
                        traces[slot] = GameTrace(setups[slot], seeds[slot])
        runtime.synchronize(base.device)
    return SearchCollection(
        targets,
        games,
        decisions,
        contested,
        searched,
        fallbacks,
        root_position_sum,
        errors,
        profiler.flame_seconds(),
    )


def search_exit_step(
    settings: SearchExit,
    learner: Learner[ActorCritic],
    ema: ActorCritic | None,
    counts: Counts,
    rng: np.random.Generator,
    *,
    seed: int,
    check: Callable[[], None],
    game_errors: GameErrorState,
    record_attempt: RecordAttempt | None = None,
    label_entropy_betas: tuple[float, ...] = (),
) -> tuple[dict[str, float | int], GameErrorState]:
    """One generation mutates the shared Adam, EMA and cumulative clocks."""
    base = settings.self_play
    learning = base.learning
    assert isinstance(learning, DampedPolicyLearning)
    collection = collect_search_targets(
        settings,
        learner,
        rng,
        seed=seed,
        check=check,
        game_errors=game_errors,
        record_attempt=record_attempt,
    )
    started = perf_counter()
    rate, _ = learning.model_copy(update={"warmup_updates": 0}).rates(
        counts.updates + 1, learner_transitions=counts.learner_transitions
    )
    target_learning = settings.target_learning
    if settings.hybrid_rl_steps:
        target_learning = target_learning.model_copy(update={"value_coef": 0.0})
    metrics = update_search_target_iteration(
        learner,
        collection.targets,
        target_learning,
        rng,
        alpha=settings.search.alpha,
        learning_rate=rate,
        max_grad_norm=learning.max_grad_norm,
        minibatch_rows=learning.minibatch_rows or learner.minibatch_rows,
        layout=collection_layout(base),
        warmup_steps=learning.warmup_updates if counts.updates == 0 else 0,
    )
    if ema is not None:
        assert learning.ema is not None
        decay = learning.ema
        if learning.ema_warmup:
            decay = min(decay, (1 + counts.updates) / (10 + counts.updates))
        update_ema(ema, learner.agent, decay)
    runtime.synchronize(base.device)
    phases = collection.phases | {"time/learning": perf_counter() - started}
    active_seconds = phases["time/collection"] + phases["time/learning"]
    counts.training_seconds += active_seconds
    counts.updates += 1
    counts.learner_transitions += len(collection.targets)
    counts.games += collection.games
    counts.environment_decisions += collection.decisions
    counts.optimizer_updates += int(metrics["optimizer_steps"])
    counts.optimizer_exposures += int(metrics["optimizer_exposures"])
    row = (
        phases
        | {f"coordinates/{name}": value for name, value in counts.coordinates().items()}
        | resource_metrics(base.device)
        | {f"exit/{name}": value for name, value in metrics.items()}
        | {
            "exit/roots": len(collection.targets),
            "exit/contested": collection.contested,
            "exit/searched": collection.searched,
            "exit/search_fallbacks": collection.fallbacks,
            "exit/games": collection.games,
        }
    )
    runtime.reset_peak_memory(base.device)
    if label_entropy_betas:
        quality = search_target_quality(
            collection.targets,
            alpha=settings.search.alpha,
            beta=settings.search.beta,
            target_beta=target_learning.target_beta,
            entropy_betas=label_entropy_betas,
        )
        attempts = collection.searched + collection.fallbacks
        row |= {
            **{f"labels/{name}": value for name, value in quality.items()},
            "labels/reproducible_overrides_per_second": (
                quality["reproducible_overrides"] / active_seconds
            ),
            "labels/rollouts_per_root": (
                sum(target.values.size for target in collection.targets)
                / len(collection.targets)
            ),
            "throughput/search_skip_rate": 1 - attempts / collection.contested,
            "throughput/search_fallback_rate": collection.fallbacks / attempts,
            "throughput/retained_roots_per_second": len(collection.targets)
            / active_seconds,
            "throughput/searched_roots_per_collection_second": (
                collection.searched / phases["time/collection"]
            ),
            "throughput/decisions_per_second": collection.decisions / active_seconds,
            "throughput/games_per_hour": 3600 * collection.games / active_seconds,
            "throughput/roots_per_game": len(collection.targets) / collection.games,
            "labels/mean_root_position": (
                collection.root_position_sum / len(collection.targets)
            ),
        }
    return row, collection.game_errors
