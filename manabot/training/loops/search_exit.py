"""Train on closed-deck Expert Iteration targets, optionally interleaved with RL.

Only the teacher receives the opponent's submitted deck. The student and the
rollout policy both see ordinary acting-viewer observations.
"""

from collections.abc import Callable, Sequence
from contextlib import closing, nullcontext
from dataclasses import dataclass, field, replace
from functools import partial
from pathlib import Path
from time import perf_counter
from typing import Literal

from etude.train.tracking import TrainingRun
import numpy as np
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator
import torch

from manabot.backends.torch import rl, runtime
from manabot.backends.torch.arrays import on_device, to_numpy
from manabot.backends.torch.compile import eager_forward
from manabot.backends.torch.learner import Learner, update_ema
from manabot.backends.torch.policy import ActorCritic, PolicyInference
from manabot.backends.torch.scene_policy import (
    SceneInference,
    ScenePolicy,
    fixed_inference,
)
from manabot.env.match import Match
from manabot.infra.config import MatchConfig
from manabot.infra.profiler import Profiler
from manabot.policy.game_input import PolicySpace, rollout_format
from manabot.policy.spans import BatchRow, ObservationSelection
from manabot.scene.rows import SceneReadFailure, SceneRow, SceneRows, SceneSpace
from manabot.sim.search.decision_bucket import (
    SEARCH_GATES,
    DecisionBucket,
    classify_decision,
)
from manabot.sim.search.flat_mirror import turn_reader
from manabot.training.learning import DampedPolicyLearning, ema_decay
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
    UnreadableAttempt,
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
from managym.search import (
    _ROLLOUT_SEED_SALT,
    _WORLD_SEED_SALT,
    FORWARD_ROWS,
    Evaluate,
    FloatArray,
    RolloutValues,
    Root,
    SearchBudget,
    _RolloutVectorCache,
    policy_probabilities,
    restrict_prior,
    rollout_values,
    truncated_action_slots,
    truncated_row_slots,
)

type ExitPolicy = ActorCritic | ScenePolicy
type SearchBatch = managym.ObservationBatch | SceneRows


class SearchTeacher(SearchBudget, BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)

    rollouts: int | None = Field(default=None, ge=1, strict=True)
    worlds: int | None = Field(default=2, ge=1, strict=True)
    depth: int = Field(default=2, ge=1)
    turn_horizon: int | None = Field(default=None, ge=1)
    gate: str = "all"
    prior_floor: float = Field(default=0.01, ge=0, le=1)
    alpha: float = Field(default=0.02, ge=0)
    beta: float = Field(default=0.02, gt=0)
    rollout_mana_payment: managym.ManaPayment | None = "auto"

    @field_validator("gate")
    @classmethod
    def known_gate(cls, gate: str) -> str:
        if gate not in SEARCH_GATES:
            raise ValueError(f"Unknown search gate: {gate}")
        return gate

    def world_count(self, searched_actions: int) -> int:
        # Split-half targets need a world on both sides.
        return max(2, super().world_count(searched_actions))


class SearchExit(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    self_play: SelfPlay
    teacher: SearchTeacher
    search_probability: float = Field(default=1, gt=0, le=1)
    target_learning: SearchTargetLearning = SearchTargetLearning()
    # None collects just the initial cohort, for whole-game throughput cells.
    batch_roots: int | None = Field(default=2048, ge=1)
    search_streams: int = Field(default=64, ge=1)
    forward_rows: int = Field(default=FORWARD_ROWS, ge=1)
    hybrid_rl_steps: int = Field(default=0, ge=0)

    @model_validator(mode="after")
    def admit_teacher(self) -> "SearchExit":
        base = self.self_play
        if base.deck_source is not None:
            disclosure = base.deck_source.decklists
        else:
            match = root_match(base)
            disclosure = match.decklists
            if match.mana_payment != ("manual", "manual"):
                raise ValueError("ExIt requires manual mana payment in both seats")
        if disclosure != "closed":
            raise ValueError("ExIt needs closed-deck games")
        model = base.model
        # Scene critics are always scalar and history-free.
        if base.scene is None and (
            model is None
            or model.value_kind != "scalar"
            or model.decision_memory != "none"
        ):
            raise ValueError("ExIt requires a Scene or non-recurrent v11 scalar policy")
        if not isinstance(base.learning, DampedPolicyLearning):
            raise ValueError("ExIt shares the damped-policy Adam schedule")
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
    return run_training(
        settings, run, updates=updates, max_training_seconds=max_training_seconds
    )


@dataclass(frozen=True)
class SearchCollection:
    targets: list[SearchTarget]
    games: int
    decisions: int
    contested: int
    searched: int
    fallbacks: int
    gate_skipped: int
    root_prefix_overflows: int
    searched_prefix_overflows: int
    rollout_truncated_decisions: int
    root_position_sum: float
    game_errors: GameErrorState
    phases: dict[str, float]
    card_vector_hits: int = 0
    card_vector_misses: int = 0


@dataclass
class GameTrace:
    setup: managym.GameSetup
    seed: int
    started: float = field(default_factory=perf_counter)
    actions: list[int] = field(default_factory=list)
    pending: list[SearchTarget] = field(default_factory=list)


def _action_overflow(base: SelfPlay) -> Literal["error", "first-legal"]:
    if base.decisions is not None:
        return base.decisions.action_overflow
    return base.v11_observation.action_overflow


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
            detail = info.get("game_error", "")
            raise RuntimeError(f"ExIt game did not complete: {outcome} {detail}")
        return state
    setup = game.setup
    complete = outcome == "completed"
    # Scene replays read `scene_settings`; v11 keeps its encoder configuration.
    observation = settings.v11_observation if settings.scene is None else None
    make_attempt: Callable[..., GameAttempt] = GameAttempt
    if outcome == "unreadable":
        assert settings.scene is not None and settings.decisions is not None
        make_attempt = partial(
            UnreadableAttempt,
            unreadable_site=info["unreadable_site"],
            scene_settings=settings.decisions,
            card_frames=settings.scene.card_frames,
        )
    attempt = make_attempt(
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
        observation=observation,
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


@dataclass(frozen=True)
class SelectedRoot:
    slot: int
    row: int
    actions: list[int]
    prior: FloatArray
    raw_value: float
    seed: int
    bucket: DecisionBucket | None
    prefix_overflow: bool


@dataclass(frozen=True)
class SearchSelection:
    batch: SearchBatch | None  # readable live slots in order
    actions: list[int]
    roots: list[SelectedRoot]
    contested: int
    gate_skipped: int
    prefix_overflows: int
    unreadable: dict[int, SceneReadFailure]  # Scene decisions the engine refused


def evaluate_search_batch(
    learner: Learner[ExitPolicy],
    inference: PolicyInference | SceneInference,
    profiler: Profiler,
    batch: SearchBatch,
    *,
    clip_value: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    if isinstance(batch, SceneRows):
        assert isinstance(inference, SceneInference)
        device = inference.policy.words.weight.device
        cuda_timing = profiler.enabled and device.type == "cuda"
        with profiler.track("forward"), learner.forward_precision():
            with profiler.track("prepare"):
                inputs = on_device(
                    inference.policy.prepare(batch, inference=True), device
                )
            with profiler.track("model_and_check"):
                if cuda_timing:
                    stream = torch.cuda.current_stream(device)
                    model_start = torch.cuda.Event(enable_timing=True)
                    model_end = torch.cuda.Event(enable_timing=True)
                    model_start.record(stream)
                logits, values = inference.forward_distribution(inputs)
                logits = logits.float().masked_fill(~inputs.legal, -torch.inf)
                scores = values[:, 0].float()
                if cuda_timing:
                    model_end.record(stream)
            with profiler.track("readback"):
                output = to_numpy(torch.cat((logits, scores[:, None]), dim=1))
                policy, value = output[:, :-1], output[:, -1]
                legal = (
                    np.arange(policy.shape[1])
                    < np.asarray(batch.action_counts)[:, None]
                )
                ok = (np.isfinite(policy) | ~legal).all(axis=1) & np.isfinite(value)
                if not ok.all():
                    raise rl.NumericalError(
                        "nonfinite_search_forward",
                        {
                            "logits": logits,
                            "value": scores,
                            "failed": torch.from_numpy(~ok),
                        },
                    )
                if clip_value:
                    np.clip(value, -1, 1, out=value)
        if cuda_timing:
            profiler.record("cuda_model", model_start.elapsed_time(model_end) / 1000.0)
        return policy, value
    assert isinstance(inference, PolicyInference)
    with (
        profiler.track("forward"),
        eager_forward() if batch.batch_size == 1 else nullcontext(),
        learner.forward_precision(),
    ):
        with profiler.track("prepare"):
            prepared = inference.prepare(batch)
        cuda_timing = profiler.enabled and inference.device.type == "cuda"
        with profiler.track("model_and_check"):
            if cuda_timing:
                stream = torch.cuda.current_stream(inference.device)
                model_start = torch.cuda.Event(enable_timing=True)
                model_end = torch.cuda.Event(enable_timing=True)
                model_start.record(stream)
            logits, scores = learner.agent(prepared)
            if cuda_timing:
                model_end.record(stream)
        with profiler.track("readback"):
            output = to_numpy(
                torch.cat((logits.float(), scores.float()[:, None]), dim=1)
            )
            policy, value = output[:, :-1], output[:, -1]
            legal = (
                np.arange(policy.shape[1]) < np.asarray(batch.action_counts)[:, None]
            )
            ok = (np.isfinite(policy) | ~legal).all(axis=1) & np.isfinite(value)
            if not ok.all():
                raise rl.NumericalError(
                    "nonfinite_search_forward",
                    {
                        "logits": logits,
                        "value": scores,
                        "failed": torch.from_numpy(~ok),
                    },
                )
            # The scalar head is unconstrained; continuation outcomes are signed.
            if clip_value:
                np.clip(value, -1, 1, out=value)
        if cuda_timing:
            profiler.record("cuda_model", model_start.elapsed_time(model_end) / 1000.0)
        return policy, value


def select_search_roots(
    settings: SearchExit,
    vector: managym.VectorEnv,
    active: list[bool],
    space: PolicySpace,
    evaluate_raw: Evaluate,
    rng: np.random.Generator,
    profiler: Profiler,
) -> SearchSelection:
    """Draw raw actions and apply the teacher gate before snapshotting any root."""
    teacher = settings.teacher
    overflow = _action_overflow(settings.self_play)
    first_legal = overflow == "first-legal"
    live = [slot for slot, enabled in enumerate(active) if enabled]
    actions = [0] * len(active)
    unreadable: dict[int, SceneReadFailure] = {}
    overflows: set[int] = set()
    if isinstance(space, SceneSpace):
        batch, unreadable = space.read_slots(vector, active, overflow)
        live = [slot for slot in live if slot not in unreadable]
        if not live:
            return SearchSelection(None, actions, [], 0, 0, 0, unreadable)
        if first_legal:
            readable = [
                enabled and slot not in unreadable
                for slot, enabled in enumerate(active)
            ]
            overflows = set(truncated_row_slots(vector, batch, readable))
    else:
        rows = vector.observation_rows()
        batch = ObservationSelection(space, tuple(rows[slot] for slot in live)).batch
        if first_legal:
            capacity = batch.layout.limits.actions
            overflows = set(truncated_action_slots(vector, rows, active, capacity))
    logits, raw_values = evaluate_raw(batch)
    counts = batch.action_counts
    priors = policy_probabilities(logits, counts)
    contested = 0
    candidates = []
    for row, (slot, prior) in enumerate(zip(live, priors, strict=True)):
        actions[slot] = int(rng.choice(len(prior), p=prior))
        _, retained = restrict_prior(prior, teacher.prior_floor)
        if len(retained) < 2 or prior.max() >= 0.98:
            continue
        contested += 1
        if rng.random() < settings.search_probability:
            candidates.append(
                SelectedRoot(
                    slot,
                    row,
                    retained,
                    prior.copy(),  # The target outlives this wave's padded policy batch.
                    float(raw_values[row]),
                    int(rng.integers(2**63)),
                    None,
                    slot in overflows,
                )
            )

    roots = candidates
    if candidates and (teacher.gate != "all" or teacher.turn_horizon is not None):
        with profiler.track("gate"):
            mask = [False] * len(active)
            for candidate in candidates:
                mask[candidate.slot] = True
            observations = vector.decision_observations(mask)
            gate = SEARCH_GATES[teacher.gate]
            roots = []
            for candidate in candidates:
                obs = observations[candidate.slot]
                assert obs is not None
                bucket = classify_decision(
                    obs,
                    retained_offers=len(candidate.actions),
                    max_prior=float(candidate.prior.max()),
                )
                if gate(bucket):
                    roots.append(replace(candidate, bucket=bucket))
    return SearchSelection(
        batch,
        actions,
        roots,
        contested,
        len(candidates) - len(roots),
        len(overflows),
        unreadable,
    )


@dataclass(frozen=True)
class DeterminizedRoot:
    decision: SelectedRoot
    root: Root


def determinize_search_roots(
    vector: managym.VectorEnv,
    traces: Sequence[GameTrace],
    selected: Sequence[SelectedRoot],
    world_count: Callable[[int], int],
    profiler: Profiler,
    check: Callable[[], None],
) -> list[DeterminizedRoot]:
    if not selected:
        return []
    roots = []
    with profiler.track("determinization"):
        actors = vector.current_agent_indices()
        requests = []
        for decision in selected:
            slot = decision.slot
            viewer = actors[slot]
            if viewer not in (0, 1):
                raise managym.AgentError(f"selected slot {slot} has no current actor")
            world_rng = np.random.default_rng(decision.seed ^ _WORLD_SEED_SALT)
            requests.append(
                (
                    slot,
                    traces[slot].setup[1 - viewer].deck,
                    decision.seed,
                    world_rng.integers(
                        0, 2**63, size=world_count(len(decision.actions))
                    ).tolist(),
                )
            )
        check()
        samples = vector._sample_closed_deck_worlds(requests)
        check()
        for decision, sample in zip(selected, samples, strict=True):
            if sample is not None:
                viewer, offer_count, snapshots = sample
                # Draw for all native offers before taking the retained prefix.
                rollout_rng = np.random.default_rng(decision.seed ^ _ROLLOUT_SEED_SALT)
                branch_seeds = rollout_rng.integers(
                    0, 2**63, size=(len(snapshots), offer_count)
                )[:, decision.actions].tolist()
                root = Root(
                    viewer,
                    snapshots,
                    [1 / len(snapshots)] * len(snapshots),
                    decision.actions,
                    branch_seeds,
                )
                roots.append(DeterminizedRoot(decision, root))
    return roots


def score_search_roots(
    base: SelfPlay,
    teacher: SearchTeacher,
    roots: Sequence[DeterminizedRoot],
    evaluate: Evaluate,
    layout: managym.ObservationLayout | SceneSpace,
    profiler: Profiler,
    check: Callable[[], None],
    *,
    forward_rows: int = FORWARD_ROWS,
    vector_cache: _RolloutVectorCache | None = None,
) -> list[RolloutValues]:
    if not roots:
        return []
    limits = None
    if teacher.turn_horizon is not None:
        limits = []
        for item in roots:
            bucket = item.decision.bucket
            assert bucket is not None
            limits.append(bucket.turn_number + teacher.turn_horizon)

    # Keep each root's worlds together for split-half targets. The locked
    # teacher fits a single root under this budget at the recipe's action cap.
    max_wave_slots = max(2048, 2 * forward_rows)
    results = []
    # Scene rows carry their turns.
    reader = (
        turn_reader(layout)
        if limits is not None and isinstance(layout, managym.ObservationLayout)
        else None
    )
    with profiler.track("rollouts"):
        start = 0
        while start < len(roots):
            stop = start
            slots = 0
            while stop < len(roots):
                root = roots[stop].root
                branches = len(root.worlds) * len(root.actions)
                if stop > start and slots + branches > max_wave_slots:
                    break
                slots += branches
                stop += 1
            results.extend(
                rollout_values(
                    [item.root for item in roots[start:stop]],
                    evaluate,
                    layout,
                    depth=teacher.depth,
                    threads=base.workers,
                    forward_rows=forward_rows,
                    action_overflow=_action_overflow(base),
                    check=check,
                    profiler=profiler,
                    _turn_limits=limits[start:stop] if limits is not None else None,
                    _read_turns=reader,
                    _rollout_mana_payment=teacher.rollout_mana_payment,
                    _vector_cache=vector_cache,
                )
            )
            start = stop
    return results


def start_search_games(
    base: SelfPlay,
    layout: managym.ObservationLayout | SceneSpace,
    size: int,
    seed: int,
) -> tuple[managym.VectorEnv, list[GameTrace], dict[str, np.ndarray]]:
    buffers = {
        "rewards": np.zeros(size, dtype=np.float64),
        "terminated": np.zeros(size, dtype=np.uint8),
        "truncated": np.zeros(size, dtype=np.uint8),
    }
    vector = managym.VectorEnv(
        size,
        seed=seed,
        threads=min(size, base.workers),
        decision_events=isinstance(layout, managym.ObservationLayout)
        and layout.policy_history,
    )
    if isinstance(layout, managym.ObservationLayout):
        vector.set_observation_layout(
            buffers, layout, base.v11_observation.action_overflow
        )
    else:
        layout.register(vector, buffers)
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
            vector.current_player_configs(), vector.current_game_seeds(), strict=True
        )
    ]
    return vector, traces, buffers


def step_search_games(
    base: SelfPlay,
    vector: managym.VectorEnv,
    actions: list[int],
    active: list[bool],
) -> list[dict]:
    if base.game_errors is None:
        vector.step_into_buffers(actions, active)
        return [{}] * len(active)
    vector.step_isolated_into_buffers(
        actions, active, base.game_errors.recover_capacity
    )
    return vector.get_last_info()


def search_game_outcome(
    base: SelfPlay,
    buffers: dict[str, np.ndarray],
    slot: int,
    info: dict,
    action_count: int,
) -> GameOutcome | None:
    if "game_error" in info:
        return (
            "resource_limit"
            if info.get("game_error_kind") == "resource_limit"
            else "engine_error"
        )
    if buffers["truncated"][slot]:
        return "truncated"
    if buffers["terminated"][slot]:
        return "completed"
    if (
        base.game_errors is not None
        and action_count >= base.game_errors.max_game_actions
    ):
        return "action_limit"
    return None


@torch.no_grad()
def collect_search_targets(
    settings: SearchExit,
    learner: Learner[ExitPolicy],
    rng: np.random.Generator,
    *,
    seed: int,
    check: Callable[[], None],
    game_errors: GameErrorState | None = None,
    record_attempt: RecordAttempt | None = None,
) -> SearchCollection:
    """Collect completed labels, draining live games after reaching the quota."""
    base, teacher = settings.self_play, settings.teacher
    agent = learner.agent
    space = agent.observation_space
    layout = rollout_format(space)
    profiler = Profiler()
    errors = game_errors if game_errors is not None else GameErrorState()
    size = settings.search_streams
    active = [True] * size
    targets: list[SearchTarget] = []
    games = decisions = contested = searched = fallbacks = 0
    gate_skipped = root_overflows = searched_overflows = rollout_overflows = 0
    root_position_sum = 0.0

    with profiler.track("collection"):
        vector, traces, buffers = start_search_games(base, layout, size, seed)
        scope = (
            closing(fixed_inference(agent, learner.device, learner.precision))
            if isinstance(agent, ScenePolicy)
            else agent.inference_scope(layout=collection_layout(base))
        )
        # The scope closes here, before the update steps the cached weights.
        card_vector_hits = 0
        card_vector_misses = 0
        with scope as inference, _RolloutVectorCache() as rollout_vectors:
            evaluate = partial(evaluate_search_batch, learner, inference, profiler)
            evaluate_raw = partial(evaluate, clip_value=False)
            while any(active):
                check()
                selected = select_search_roots(
                    settings, vector, active, space, evaluate_raw, rng, profiler
                )
                if selected.unreadable:
                    mask = [slot in selected.unreadable for slot in range(size)]
                    frames = vector.semantic_decision_frames_json(mask)
                    actors = vector.current_agent_indices()
                    for slot, failure in selected.unreadable.items():
                        game = traces[slot]
                        errors = _settle_game(
                            base,
                            errors,
                            record_attempt,
                            game,
                            slot,
                            actors[slot],
                            "unreadable",
                            {
                                "game_error_class": managym.AgentError.__name__,
                                "game_error": failure.message,
                                "game_error_frame": frames[slot],
                                "unreadable_site": failure.site,
                            },
                        )
                        game.pending.clear()
                        active[slot] = False
                live = [i for i, enabled in enumerate(active) if enabled]
                if not live:
                    continue
                roots = determinize_search_roots(
                    vector, traces, selected.roots, teacher.world_count, profiler, check
                )
                scores = score_search_roots(
                    base,
                    teacher,
                    roots,
                    evaluate,
                    layout,
                    profiler,
                    check,
                    forward_rows=settings.forward_rows,
                    vector_cache=rollout_vectors,
                )
                actions = selected.actions
                contested += selected.contested
                gate_skipped += selected.gate_skipped
                root_overflows += selected.prefix_overflows
                fallbacks += len(selected.roots) - len(roots)
                searched += len(roots)
                if roots:
                    batch = selected.batch
                    assert batch is not None
                    observations: list[BatchRow] | list[SceneRow]
                    if isinstance(batch, SceneRows):
                        observations = [
                            batch.scenes[item.decision.row] for item in roots
                        ]
                    else:
                        compact = batch.gather(
                            [(batch, item.decision.row) for item in roots]
                        )
                        observations = [(compact, row) for row in range(len(roots))]
                    for item, result, observation in zip(
                        roots, scores, observations, strict=True
                    ):
                        decision, root = item.decision, item.root
                        game = traces[decision.slot]
                        policy = search_policy(
                            decision.prior,
                            decision.actions,
                            result.pooled,
                            alpha=teacher.alpha,
                            beta=teacher.beta,
                        )
                        action = decision.actions[
                            int(rng.choice(len(policy), p=policy))
                        ]
                        actions[decision.slot] = action
                        game.pending.append(
                            SearchTarget(
                                prior=decision.prior,
                                actions=decision.actions,
                                values=result.values,
                                raw_value=decision.raw_value,
                                observation=observation,
                                viewer=root.viewer,
                                played_action=action,
                                decision_index=len(game.actions),
                            )
                        )
                        searched_overflows += decision.prefix_overflow
                        rollout_overflows += result.truncated_decisions

                with profiler.track("live_step"):
                    actors = vector.current_agent_indices()
                    infos = step_search_games(base, vector, actions, active)
                decisions += len(live)
                finished = []
                winners = vector.winner_indices()
                for slot in live:
                    game = traces[slot]
                    game.actions.append(actions[slot])
                    info = infos[slot]
                    outcome = search_game_outcome(
                        base, buffers, slot, info, len(game.actions)
                    )
                    if outcome is None:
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
                        # Refill only streams that moved the quota. A generation
                        # with no usable labels drains its initial cohort.
                        if game.pending:
                            finished.append(slot)
                    game.pending.clear()
                    active[slot] = False
                if (
                    finished
                    and settings.batch_roots is not None
                    and len(targets) + sum(len(game.pending) for game in traces)
                    < settings.batch_roots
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
            if isinstance(inference, SceneInference):
                card_vector_hits = inference.card_vector_hits
                card_vector_misses = inference.card_vector_misses
        runtime.synchronize(base.device)
    return SearchCollection(
        targets,
        games,
        decisions,
        contested,
        searched,
        fallbacks,
        gate_skipped,
        root_overflows,
        searched_overflows,
        rollout_overflows,
        root_position_sum,
        errors,
        profiler.flame_seconds(),
        card_vector_hits,
        card_vector_misses,
    )


def search_exit_step(
    settings: SearchExit,
    learner: Learner[ExitPolicy],
    ema: ExitPolicy | None,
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
    targets = collection.targets
    teacher = settings.teacher
    target_learning = settings.target_learning
    metrics = {}
    if targets:
        rate, _ = learning.model_copy(update={"warmup_updates": 0}).rates(
            counts.updates + 1, learner_transitions=counts.learner_transitions
        )
        if settings.hybrid_rl_steps:
            target_learning = target_learning.model_copy(update={"value_coef": 0.0})
        metrics = update_search_target_iteration(
            learner,
            targets,
            target_learning,
            rng,
            alpha=teacher.alpha,
            learning_rate=rate,
            max_grad_norm=learning.max_grad_norm,
            minibatch_rows=learning.minibatch_rows or learner.minibatch_rows,
            layout=collection_layout(base),
            warmup_steps=learning.warmup_updates
            if counts.optimizer_updates == 0
            else 0,
        )
        if ema is not None:
            update_ema(ema, learner.agent, ema_decay(learning, counts.ema_updates()))
        runtime.synchronize(base.device)
        counts.optimizer_updates += int(metrics["optimizer_steps"])
        counts.optimizer_exposures += int(metrics["optimizer_exposures"])
    phases = collection.phases | {"time/learning": perf_counter() - started}
    active_seconds = phases["time/collection"] + phases["time/learning"]
    counts.training_seconds += active_seconds
    counts.updates += 1
    counts.learner_transitions += len(collection.targets)
    counts.games += collection.games
    counts.environment_decisions += collection.decisions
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
            "exit/gate_skipped": collection.gate_skipped,
            "exit/root_prefix_overflows": collection.root_prefix_overflows,
            "exit/searched_prefix_overflows": collection.searched_prefix_overflows,
            "exit/rollout_truncated_decisions": collection.rollout_truncated_decisions,
            "exit/games": collection.games,
        }
    )
    lookups = collection.card_vector_hits + collection.card_vector_misses
    if lookups > 0:
        row["perf/card_vector_cache_hit_rate"] = collection.card_vector_hits / lookups
        row["perf/card_vector_cache_misses"] = collection.card_vector_misses
    runtime.reset_peak_memory(base.device)
    if targets:
        quality = search_target_quality(
            collection.targets,
            alpha=teacher.alpha,
            target_beta=target_learning.target_beta,
            entropy_betas=label_entropy_betas,
        )
        attempts = collection.searched + collection.fallbacks
        selected = attempts + collection.gate_skipped
        row |= {
            **{f"labels/{name}": value for name, value in quality.items()},
            "labels/reproducible_overrides_per_second": (
                quality["reproducible_overrides"] / active_seconds
            ),
            "labels/rollouts_per_root": (
                sum(target.values.size for target in collection.targets)
                / len(collection.targets)
            ),
            "throughput/search_skip_rate": 1 - selected / collection.contested,
            "throughput/gate_skip_rate": collection.gate_skipped / selected,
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
