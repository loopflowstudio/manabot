"""Self-play learning with Etude owning run identity, saves and stopping.

`SelfPlay` describes the learning problem; `Counts` is the cumulative work
registered with the run. `step` collects and learns in place. `self_play`
saves canonical weights, Adam, EMA and counts, then publishes immutable
policies for evaluation. Snapshot runs also save root recipes and scheduler RNG.

Fresh streams at starting update u use run seed s + 10000 + u, framework
sampling s + u, and minibatches s + 20000 + u. A host continuation
reinstalls the saved streams and RNGs.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import ExitStack, contextmanager, nullcontext
from copy import deepcopy
from dataclasses import asdict, dataclass
from functools import partial
import math
import os
from pathlib import Path
import random
from shutil import which
from statistics import fmean
import subprocess
from tempfile import TemporaryDirectory
from threading import Event, Thread
from time import perf_counter
from typing import TYPE_CHECKING, Annotated, Any, Literal, Protocol
from urllib.parse import quote
from uuid import uuid4

from etude.records import RUNNING_HOURS, Clock, RunRecord
from etude.stopping import Stopped
from etude.train.records import Time
from etude.train.state import RestoredState, SavedState, read_state
from etude.train.tracking import TrainingRun
import numpy as np
import psutil
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    TypeAdapter,
    ValidationError,
    model_validator,
)

from manabot.backends.torch import (
    deck_hypothesis_fit,
    hand_prediction_fit,
    rl,
    runtime,
    state,
)
from manabot.backends.torch.checkpoint import (
    load_policy,
    save_policy,
    seed as seed_torch,
)
from manabot.backends.torch.collection import CollectionSession
from manabot.backends.torch.learner import Learner, update_ema
from manabot.backends.torch.policy import ActorCritic
from manabot.backends.torch.rollout import AdmittedRollout
from manabot.backends.torch.scene_policy import ScenePolicy
from manabot.belief.deck_hypothesis import DeckBeliefTraining
from manabot.belief.hand_prediction import HandBeliefTraining
from manabot.env.decision_settings import DecisionSettings
from manabot.env.failures import CaptureScope, capture_scope
from manabot.env.match import Match, Reward
from manabot.env.observation import ObservationSpace, policy_input_mismatch
from manabot.infra.config import (
    MatchConfig,
    ModelConfig,
    ObservationConfig,
    RewardConfig,
)
from manabot.infra.identity import canonical_sha256
from manabot.infra.run_settings import RunSettings
from manabot.model.world import (
    validate_agent_decks,
    validate_agent_setup,
)
from manabot.policy.checkpoint import PolicyCheckpoint
from manabot.policy.inference import InferenceLayout
from manabot.scene.checkpoint import (
    SceneCheckpoint,
    read_scene_checkpoint,
    scene_metadata,
)
from manabot.scene.config import SceneConfig
from manabot.scene.rows import SceneSpace
from manabot.sim.heuristic import HEURISTIC_VERSION
from manabot.training.combat_probe import combat_probe
from manabot.training.corpus import (
    log_corpus_outcomes,
    log_corpus_setup,
)
from manabot.training.deck_schedule import (
    DeckSchedule,
    active_group_weights,
    active_stage,
    classify_cohort_rows,
)
from manabot.training.decks import UniformDecks
from manabot.training.learning import (
    BatchClosure,
    DampedPolicyLearning,
    Learning,
    Precision,
    ema_decay,
)
from manabot.training.progress_probe import (
    baseline_update,
    probe_stage,
    run_progress_probe,
)
from manabot.training.rollout.collection import (
    Collector,
    CollectorSnapshot,
    OperationScope,
    RolloutBatch,
    close_collector,
    collect,
    no_operation,
    open_weighted_collector,
    set_group_weights,
    take_batch_deck_groups,
    take_deck_exposure,
)
from manabot.training.rollout.matchups import Curriculum, elemental_roster
from manabot.training.rollout.snapshot_vector import (
    SnapshotVector,
    SnapshotVectorFactory,
)
from manabot.training.rollout.snapshots import (
    CapturePredicate,
    SnapshotBank,
    SnapshotBankState,
    SnapshotConfig,
    SnapshotScorer,
)
from manabot.training.state.continuation import (
    RestoredContinuation,
    admit_save_format,
    continuation_inputs,
    export_continuation,
    restore_continuation,
    restore_host_rng,
    resume_decisions,
    resume_observation,
)
from manabot.training.state.game_errors import (
    GameAttempt,
    GameErrorLedger,
    GameErrorLimit,
    GameErrorPolicy,
    GameErrorState,
    RecordAttempt,
    append_attempt,
    open_ledger,
)
from manabot.training.state.incidents import save_incident
from manabot.training.state.learner_checkpoint import (
    AdmittedLearner,
    export_learner_milestone,
    learner_fork_error,
    read_pretrained_learner,
    restore_pretrained_learner,
)
from manabot.training.state.policy_sources import (
    admit_policies,
    learner_digest,
    policy_path,
)
from manabot.training.state.run_record import (
    TrainingAdmission,
    record_directory,
    require_recovery,
    snapshot_requirements,
    stage_state,
    training_admission,
    write_run_record,
)
from manabot.training.state.training_setup import (
    AdmittedSetup,
    Behavior,
    admitted_setup,
    resume_setup,
    setup_payload,
)
from manabot.training.update_metrics import (
    PROGRESS_PROBE_TABLE,
    MetricRow,
    complete_game_rates,
    metric_row,
    phase_seconds,
    throughput_rates,
    time_since,
)
from manabot.training.updates.damped_policy import update_damped_iteration
from manabot.training.updates.ppo import update_iteration
from manabot.training.updates.selection import UpdateDiagnostics
from manabot.training.updates.targets import BatchTargets, compute_batch_targets
import managym

if TYPE_CHECKING:
    from manabot.training.loops.search_exit import SearchExit

# Offsets that separate a run seed's random streams (see the module docstring).
COLLECTION_SEED = 10_000
MINIBATCH_SEED = 20_000
CLOCKS = [
    "updates",
    Clock(
        name="learner_transitions", kind="step", meaning="collected learner transitions"
    ),
    Time("training_seconds", "active collection and learning seconds"),
]


# ---------------------------------------------------------------------------
# Settings


class SelfPlay(BaseModel):
    """What one self-play loop plays, how it learns and where it runs.

    Validation checks the configured match or deck source, observation and
    model against the installed runtime and the collector and learner.
    """

    model_config = ConfigDict(extra="forbid")

    # Settings recorded before the world label was removed carry it; ignored.
    world: str | None = Field(default=None, exclude_if=lambda value: value is None)
    match: MatchConfig | None = None
    deck_source: UniformDecks | None = None
    deck_schedule: DeckSchedule | None = None
    scene: SceneConfig | None = None
    # v11 runs record `observation`; Scene runs record `decisions`.
    observation: ObservationConfig | None = Field(
        default_factory=lambda data: (
            ObservationConfig() if data.get("scene") is None else None
        ),
        exclude_if=lambda value: value is None,
    )
    decisions: DecisionSettings | None = Field(
        default_factory=lambda data: (
            None if data.get("scene") is None else DecisionSettings()
        ),
        exclude_if=lambda value: value is None,
    )
    model: ModelConfig | None = Field(
        default_factory=lambda data: ModelConfig() if data["scene"] is None else None,
    )
    learning: Learning | DampedPolicyLearning
    behavior: Behavior = "current-self"
    streams: int = Field(default=4, ge=2)
    transitions: int = Field(default=256, ge=1)
    games_per_stream: int | None = Field(default=None, ge=1)
    learning_seats: Literal["one", "both"] = "both"
    batch_closure: BatchClosure = "complete-games"
    matchup_curriculum: Curriculum = "fixed"
    snapshot: SnapshotConfig | None = None
    game_errors: GameErrorPolicy | None = None
    # Recording, diagnostics and statistics; excluded from the learner identity.
    run_settings: RunSettings = Field(default_factory=RunSettings)
    device: Literal["cpu", "mps", "cuda"] = "cpu"
    precision: Precision = "float32"
    workers: int = Field(default=1, ge=1)
    threads: int = Field(default=1, ge=1)
    # Rows per forward in collection, bootstrap and learning. They bound how
    # many decision-memory prefixes are materialized at once, independently of
    # streams and of the optimizer's logical minibatch; None sets no row limit.
    # Damped-policy Scene learning also splits by graph size (see `Learner`).
    collection_rows: int | None = Field(default=None, ge=1)
    bootstrap_rows: int | None = Field(default=None, ge=1)
    learner_rows: int | None = Field(default=None, ge=1)
    # A published policy contributes weights. A learner milestone also carries
    # EMA and Adam, with an exact model and policy input contract.
    pretrained: Path | None = None
    # Frozen published checkpoint used as the kickstarting teacher. Independent
    # of `model` (student width, depth and architecture may differ); admitted
    # against this run's observation space and decks.
    teacher: Path | None = None
    # Stop after the update that reaches this many learner decisions; `updates`
    # stays a safety ceiling. Requires the damped decision schedule.
    learner_transitions: int | None = Field(default=None, ge=1)
    # Checkpoint at absolute updates 0, n, 2n, …; a continued run keeps the grid.
    checkpoint_every: int | None = Field(default=None, ge=1)
    checkpoint_every_seconds: float | None = Field(
        default=None, gt=0, allow_inf_nan=False
    )
    checkpoint_weights: Literal["ema", "raw"] = "ema"
    # Keep Adam state so a run can fork after the rolling save advances.
    checkpoint_learner: bool = True
    # Optional decoupled opponent-deck hypothesizer co-trained from recorded closed games.
    deck_belief: DeckBeliefTraining | None = None
    hand_belief: HandBeliefTraining | None = None

    @model_validator(mode="before")
    @classmethod
    def drop_execution_shapes(cls, data: Any) -> Any:
        # compatibility: remove in 0.4.0 (self-play execution shapes)
        # Saved settings chose shapes the loop now derives from the device.
        if isinstance(data, dict):
            return {
                key: value
                for key, value in data.items()
                if key not in ("bucketed_shapes", "live_tokens")
            }
        return data

    @model_validator(mode="before")
    @classmethod
    def scene_decisions(cls, data: Any) -> Any:
        # compatibility: remove in 0.4.0 (retire-v11-flat)
        # Scene runs were given, and recorded, their decisions as `observation`.
        if (
            not isinstance(data, dict)
            or data.get("scene") is None
            or data.get("observation") is None
        ):
            return data
        if data.get("decisions") is not None:
            raise ValueError("Scene takes decisions, not observation")
        return data | {
            "decisions": DecisionSettings.for_scene(data["observation"]),
            "observation": None,
        }

    @model_validator(mode="after")
    def valid_settings(self) -> "SelfPlay":
        model = self.model
        if (model is None) == (self.scene is None):
            raise ValueError("self-play requires exactly one policy architecture")
        if isinstance(self.learning, Learning) and self.learning.horizon is None:
            raise ValueError("PPO self-play requires a learning horizon")
        if (self.match is None) == (self.deck_source is None):
            raise ValueError("self-play needs exactly one match or deck source")
        if self.deck_schedule is not None and (
            self.deck_source is None
            or self.deck_source.sampling != "uniform-independent-v1"
            or len(self.deck_source.group_sizes) != len(self.deck_schedule.groups)
        ):
            raise ValueError(
                "deck_schedule requires an independent deck source with matching groups"
            )
        if (
            model is not None
            and model.value_kind == "categorical_wdl"
            and not isinstance(self.learning, DampedPolicyLearning)
        ):
            raise ValueError("categorical outcome training requires damped_policy")
        if model is not None and model.belief_count_buckets:
            raise ValueError("self-play does not produce belief inputs")
        if self.precision == "tf32" and self.device != "cuda":
            raise ValueError("precision tf32 requires CUDA")
        if self.precision == "bf16" and self.device == "cpu":
            raise ValueError("precision bf16 requires CUDA or MPS")
        if self.workers > self.streams:
            raise ValueError("producer count cannot exceed streams")
        if self.snapshot is not None and self.learning_seats != "both":
            raise ValueError("snapshot collection requires both learning seats")
        if self.learning_seats == "both" and self.behavior == "random":
            raise ValueError("both learning seats require self-play")
        if self.batch_closure == "exact-quota":
            if self.games_per_stream is not None:
                raise ValueError("games_per_stream requires complete games")
            if self.snapshot is not None:
                raise ValueError("snapshot collection requires complete games")
            if (
                model is not None
                and model.recent_events
                and self.learning_seats == "both"
            ):
                raise ValueError(
                    "recent_events with both learning seats requires complete games "
                    "(exact quota cut reads carry no event history)"
                )
            if self.game_errors is not None and not self.game_errors.recover_capacity:
                raise ValueError(
                    "exact quota with game_errors requires recover_capacity=True"
                )
        if self.behavior == "ema-self" and self.learning.ema is None:
            raise ValueError("ema-self behavior requires an EMA rate")
        if self.matchup_curriculum == "elemental-uniform":
            if self.behavior != "current-self":
                raise ValueError("elemental-uniform requires current-self")
            elemental_roster(Match(root_match(self)))
            if model is None or model.world != "elemental-world-v2":
                raise ValueError(
                    "elemental-uniform requires complete Elemental policy input"
                )
        elif self.matchup_curriculum != "fixed":
            width = 12 if self.matchup_curriculum == "mirrors-balanced" else 4
            if self.streams % width or self.behavior != "current-self":
                raise ValueError(
                    "balanced matchups require current-self and complete stream strata"
                )
        if self.deck_source is not None:
            if self.behavior != "current-self" or self.matchup_curriculum != "fixed":
                raise ValueError(
                    "a deck source requires current-self and no curriculum"
                )
            self.deck_source.check()
            if model is not None and model.world != managym.WORLD_SETUP:
                raise ValueError(
                    "a deck source requires the complete world policy vocabulary"
                )
        if model is None:
            if self.observation is not None or self.decisions is None:
                raise ValueError("Scene takes decisions, not observation")
        else:
            observation = self.observation
            if observation is None or self.decisions is not None:
                raise ValueError("v11 takes observation, not decisions")
            if model.recent_events and (
                model.world is None or not 1 <= observation.max_events <= 32
            ):
                raise ValueError("recent events require a world and 1..32 event rows")
            memory = (
                observation.max_decision_records,
                observation.max_decision_reference_details,
                observation.max_decision_references,
                observation.max_decision_members,
            )
            if model.decision_memory != "none" and not all(memory):
                raise ValueError(
                    "decision memory requires all four decision capacities"
                )
            if memory[0] and None in (
                self.collection_rows,
                self.bootstrap_rows,
                self.learner_rows,
            ):
                raise ValueError(
                    "decision-memory collection requires explicit collection_rows, "
                    "bootstrap_rows and learner_rows"
                )
        if self.learner_transitions is not None and (
            not isinstance(self.learning, DampedPolicyLearning)
            or self.learning.decision_schedule is None
        ):
            raise ValueError(
                "a learner-decision target requires its damped decision schedule"
            )
        kickstart = (
            self.learning.kickstart
            if isinstance(self.learning, DampedPolicyLearning)
            else None
        )
        if self.scene is not None and self.teacher is not None:
            raise ValueError("Scene training does not support a teacher checkpoint")
        if self.teacher is not None and kickstart is None:
            raise ValueError(
                "teacher checkpoint requires DampedPolicyLearning with kickstart"
            )
        if (
            kickstart is not None
            and (kickstart.policy_weight > 0 or kickstart.value_weight > 0)
            and self.teacher is None
        ):
            raise ValueError(
                "kickstarting with positive teacher weight requires a teacher checkpoint"
            )
        source = self.deck_source or self.match
        assert source is not None
        for name, belief in (
            ("deck_belief", self.deck_belief),
            ("hand_belief", self.hand_belief),
        ):
            if belief is None:
                continue
            if source.decklists == "open":
                raise ValueError(f"{name} co-training requires closed-decklist games")
            if not self.run_settings.record_games:
                raise ValueError(
                    f"{name} co-training requires run_settings.record_games > 0"
                )
        if self.scene is not None:
            if self.deck_belief is not None or self.hand_belief is not None:
                raise ValueError("Scene training has no belief co-training")
        else:
            assert model is not None
            if self.hand_belief is not None:
                self.hand_belief.encoder_config(model)
            self.observation = self.v11_observation.model_copy(
                update={"policy_history_version": int(model.recent_events)}
            )
        return self

    @property
    def v11_model(self) -> ModelConfig:
        assert self.model is not None
        return self.model

    @property
    def v11_observation(self) -> ObservationConfig:
        assert self.observation is not None
        return self.observation

    @property
    def scene_space(self) -> SceneSpace:
        assert self.scene is not None and self.decisions is not None
        return SceneSpace(self.decisions, self.scene.card_frames)


def root_match(settings: SelfPlay) -> MatchConfig:
    """The authored match, or a deck source's representative opening pair."""
    if settings.deck_source is not None:
        return settings.deck_source.match_config()
    if settings.match is None:
        raise ValueError("self-play needs a match or a deck source")
    return settings.match


def is_checkpoint(settings: SelfPlay, update: int) -> bool:
    return (
        settings.checkpoint_every is not None
        and update % settings.checkpoint_every == 0
    )


def collection_layout(settings: SelfPlay) -> InferenceLayout | None:
    """The table's batched layout; the run collects and learns its rows under it.

    Scene rows have their own layout.
    """
    if settings.scene is not None:
        return None
    return InferenceLayout.fastest(
        settings.device,
        settings.v11_model.attention_on,
        rows=settings.streams,
    )


def self_play_collector(
    settings: SelfPlay,
    *,
    seed: int,
    start: int,
    record_attempt: RecordAttempt | None = None,
    operation: OperationScope = no_operation,
    snapshot: CollectorSnapshot | None = None,
    snapshot_vector: SnapshotVector | SnapshotVectorFactory | None = None,
    snapshot_bank: SnapshotBank | None = None,
    snapshot_state: SnapshotBankState | None = None,
    snapshot_scorer: SnapshotScorer | None = None,
    capture_predicate: CapturePredicate | None = None,
) -> Collector:
    """Open saved native roots or seed new streams from the run seed and update.

    The caller closes it with `close_collector`. `record_attempt` persists
    each settled game when `game_errors` is set.
    """
    if snapshot_bank is not None:
        if snapshot_bank.config != settings.snapshot:
            raise ValueError("snapshot bank differs from self-play settings")
        if snapshot_scorer is not None and snapshot_scorer is not snapshot_bank.scorer:
            raise ValueError("supplied snapshot bank already defines its scorer")
        snapshot_scorer = snapshot_bank.scorer
    if settings.snapshot is None:
        if snapshot_scorer is not None or capture_predicate is not None:
            raise ValueError(
                "snapshot_scorer and capture_predicate require snapshot settings"
            )
    elif snapshot_scorer is None:
        if settings.snapshot.signal == "action_value_spread":
            raise ValueError(
                "self-play collects no action values for action_value_spread; supply a custom scorer"
            )
        if (
            settings.snapshot.signal == "wdl_entropy"
            and (settings.scene or settings.v11_model).value_kind != "categorical_wdl"
        ):
            raise ValueError(
                "wdl_entropy requires a categorical_wdl critic or a custom scorer"
            )
    if snapshot_state is not None:
        if settings.snapshot is None:
            raise ValueError("resuming a snapshot bank requires its snapshot settings")
        snapshot_bank = SnapshotBank.from_state(
            settings.snapshot, snapshot_state, scorer=snapshot_scorer
        )
    elif settings.snapshot is not None and snapshot_bank is None:
        snapshot_bank = SnapshotBank(settings.snapshot, scorer=snapshot_scorer)
    schedule = settings.deck_schedule
    collector = open_weighted_collector(
        settings.scene_space
        if settings.scene is not None
        else ObservationSpace(settings.v11_observation),
        Match(root_match(settings)),
        Reward(RewardConfig()),
        num_envs=settings.streams,
        execution_rows=settings.collection_rows,
        seed=seed + COLLECTION_SEED + start,
        opponent_mode="random" if settings.behavior == "random" else "self",
        game_errors=settings.game_errors,
        record_attempt=record_attempt,
        operation=operation,
        deck_source=settings.deck_source,
        group_weights=active_group_weights(schedule, start + 1) if schedule else None,
        same_group_prob=schedule.same_group_prob if schedule else 0.0,
        snapshot=snapshot,
        snapshot_vector=snapshot_vector,
        snapshot_bank=snapshot_bank,
        capture_predicate=capture_predicate,
        workers=settings.workers,
        numerics=CollectionSession(
            device=settings.device,
            seed=seed + COLLECTION_SEED + start,
            precision=settings.precision,
            layout=collection_layout(settings),
        ),
        learning_seats=settings.learning_seats,
        batch_closure=settings.batch_closure,
        games_per_stream=settings.games_per_stream,
        matchup_curriculum=settings.matchup_curriculum,
    )

    collector.profiler.enabled = True
    return collector


# ---------------------------------------------------------------------------
# Cumulative work, saved by Etude alongside the continuation tensors


class Counts(BaseModel):
    """Cumulative completed work, changed in place so Etude saves this object.

    The saved model, learning settings, producing run and setup digest bind recovery.
    """

    updates: int = 0
    training_seconds: float = 0.0
    games: int = 0
    environment_decisions: int = 0
    learner_transitions: int = 0
    idle_stream_steps: int = 0
    optimizer_updates: int = 0
    optimizer_exposures: int = 0
    # Updates the restored parent EMA already averaged over; set only by a warm fork.
    ema_update_offset: int | None = Field(
        default=None, ge=0, exclude_if=lambda value: value is None
    )
    # compatibility: remove in 0.4.0 (implicit training saves)
    # Before the admitted setup carried the contract, counts held the readings.
    readings: dict[str, list[str]] | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    model: dict[str, Any] | None = None
    learning: dict[str, object] | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    inputs_sha256: str | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    producing_run: str | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    snapshot_bank: SnapshotBankState | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    teacher_sha256: str | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    search_exit_sha256: str | None = Field(
        default=None, exclude_if=lambda value: value is None
    )

    def coordinates(self) -> dict[str, int | float]:
        """Cumulative work published in policy files and update metrics."""
        return self.model_dump(
            exclude={
                "readings",
                "model",
                "learning",
                "inputs_sha256",
                "producing_run",
                "snapshot_bank",
                "teacher_sha256",
                "search_exit_sha256",
                "ema_update_offset",
            }
        )

    def ema_updates(self) -> int:
        """Updates the EMA has lived through, including a forked parent's."""
        return self.updates + (self.ema_update_offset or 0)


def clocks(counts: Counts) -> dict[str, float]:
    """CLOCKS coordinates other than `updates`, which `run.steps` sets for rows."""
    return {
        "learner_transitions": counts.learner_transitions,
        "training_seconds": counts.training_seconds,
    }


def behavior(
    settings: SelfPlay,
    learner: Learner[ActorCritic | ScenePolicy],
    ema: ActorCritic | ScenePolicy | None,
) -> ActorCritic | ScenePolicy:
    """The EMA plays for ema-self; otherwise the raw learner plays."""
    if settings.behavior == "ema-self":
        assert ema is not None
        return ema
    return learner.agent


def load_published_policy(
    settings: SelfPlay,
    space: ObservationSpace,
    *,
    role: Literal["pretrained", "teacher"],
    source: Path | PolicyCheckpoint,
) -> ActorCritic:
    """Load a checkpoint that can read the run's observations and decks."""
    with runtime.preserve_rng(settings.device):
        policy, published_space = load_policy(source)
    if isinstance(policy, ScenePolicy):
        raise ValueError(f"{role} checkpoint uses Scene; this run requires v11")
    if mismatch := policy_input_mismatch(published_space, space):
        raise ValueError(f"{role} policy has another observation config ({mismatch})")
    validate_policy_decks(settings, policy)
    return policy


def validate_policy_decks(
    settings: SelfPlay, policy: ActorCritic | ScenePolicy
) -> None:
    if settings.deck_source is not None:
        validate_agent_decks(policy, settings.deck_source.players())
    else:
        validate_agent_setup(policy, Match(root_match(settings)).to_rust())


def teacher_policy(
    settings: SelfPlay, space: ObservationSpace | SceneSpace
) -> ActorCritic:
    """The frozen teacher can use its own architecture for distillation."""
    assert settings.teacher is not None
    assert isinstance(space, ObservationSpace)
    teacher = load_published_policy(
        settings, space, role="teacher", source=settings.teacher
    )
    kickstart = (
        settings.learning.kickstart
        if isinstance(settings.learning, DampedPolicyLearning)
        else None
    )
    if (
        kickstart is not None
        and kickstart.value_weight > 0
        and settings.v11_model.value_kind == "categorical_wdl"
        and teacher.config.value_kind != "categorical_wdl"
    ):
        raise ValueError(
            "teacher value distillation for a categorical_wdl student requires "
            "a categorical_wdl teacher"
        )
    return runtime.prepare_teacher(teacher, settings.device)


def kickstart_active(settings: SelfPlay, counts: Counts) -> bool:
    """Whether the next update (`counts.updates + 1`) needs teacher inference."""
    if (
        settings.teacher is None
        or not isinstance(settings.learning, DampedPolicyLearning)
        or settings.learning.kickstart is None
    ):
        return False
    policy_weight, value_weight = settings.learning.kickstart.weights(
        counts.updates + 1, learner_transitions=counts.learner_transitions
    )
    return policy_weight > 0.0 or value_weight > 0.0


def resume_teacher(saved: str | None, current: str | None, *, updates: int) -> None:
    """Check the admitted teacher against the saved run."""
    if updates > 0:
        if saved is not None and current is None:
            raise ValueError(
                "resumed kickstarted run requires its saved teacher checkpoint"
            )
        if saved is None and current is not None:
            raise ValueError(
                "cannot add a kickstarting teacher when resuming a non-kickstarted run"
            )
        if saved is not None and current is not None and saved != current:
            raise ValueError(
                "resumed teacher checkpoint differs from the saved run "
                f"({saved[:12]} -> {current[:12]})"
            )


def create(
    settings: SelfPlay,
    *,
    seed: int,
    fork: AdmittedLearner | None = None,
) -> tuple[Learner[ActorCritic | ScenePolicy], ActorCritic | ScenePolicy | None]:
    """Fresh weights from `seed` (or the pretrained policy), EMA a copy, fresh Adam."""
    agent: ActorCritic | ScenePolicy
    source = fork.checkpoint if fork is not None else settings.pretrained
    if settings.scene is not None:
        space = settings.scene_space
        seed_torch(seed)
        try:
            if isinstance(source, Path):
                record = scene_metadata(source)
                if record is None:
                    raise ValueError("pretrained checkpoint must use the Scene input")
                source = read_scene_checkpoint(source, record)
            assert source is None or isinstance(source, SceneCheckpoint)
            agent = runtime.create_scene_policy(
                space, settings.scene, pretrained=source
            )
            if source is not None:
                validate_policy_decks(settings, agent)
        except (KeyError, TypeError, ValueError) as error:
            if fork is None:
                raise
            raise learner_fork_error(fork.source, error) from error
    else:
        space = ObservationSpace(settings.v11_observation)
        assert source is None or isinstance(source, (Path, PolicyCheckpoint))
        published = (
            load_published_policy(settings, space, role="pretrained", source=source)
            if source is not None
            else None
        )
        seed_torch(seed)
        agent = runtime.create_policy(
            space,
            settings.v11_model,
            pretrained=published,
        )
    learner = Learner(
        agent,
        settings.device,
        minibatch_rows=settings.streams,
        precision=settings.precision,
        execution_rows=settings.learner_rows,
        bootstrap_rows=settings.bootstrap_rows,
    )
    ema = deepcopy(learner.agent) if settings.learning.ema is not None else None
    return learner, ema


def resume_model(saved: ModelConfig, model: ModelConfig) -> None:
    changed = [
        f"{key}: {getattr(saved, key)!r} -> {getattr(model, key)!r}"
        for key in ModelConfig.model_fields
        if getattr(saved, key) != getattr(model, key)
    ]
    if changed:
        raise ValueError(
            f"resumed model settings differ from the saved run ({', '.join(changed)}); "
            "resume with the run's model settings or from the revision "
            "that started the run"
        )


def resume_learning(saved: dict[str, object], current: dict[str, object]) -> None:
    message = (
        "resumed learning settings differ from the saved run; "
        "resume with the run's learning settings or from the revision "
        "that started the run"
    )
    try:
        recorded = TypeAdapter(
            Annotated[Learning | DampedPolicyLearning, Field(discriminator="gradient")]
        ).validate_python(saved)
    except ValidationError as error:
        raise ValueError(message) from error
    if recorded.model_dump(mode="json") != current:
        raise ValueError(message)


def write_policy(
    model: ActorCritic | ScenePolicy,
    settings: SelfPlay,
    counts: Counts,
    path: Path,
    weights: Literal["raw", "ema"],
    *,
    seed: int,
) -> Path:
    if path.exists():
        return path
    temporary = path.with_name(f".{path.name}.tmp")
    players = (
        None
        if settings.deck_source is not None
        else Match(root_match(settings)).to_rust()
    )
    averaging = {
        "clock": "collect-update-iteration",
        "iteration": counts.updates,
        "rate": settings.learning.ema,
        "warmup": settings.learning.ema_warmup,
    }
    # A fresh model constructed for admission must not draw from the loop's RNG.
    with runtime.preserve_rng(settings.device):
        save_policy(
            model,
            model.observation_space,
            temporary,
            player_configs=players,
            extra={
                "weights": weights,
                "update": counts.updates,
                "counts": counts.coordinates(),
                "seed": seed,
                "value_semantic": "signed_outcome",
                "averaging": averaging if weights == "ema" else None,
            },
        )
        load_policy(temporary)
    os.replace(temporary, path)
    return path


def write_milestone(
    settings: SelfPlay,
    run: RunLocation,
    learner: Learner[ActorCritic | ScenePolicy],
    ema: ActorCritic | ScenePolicy | None,
    counts: Counts,
    *,
    setup: AdmittedSetup,
    deck_belief: deck_hypothesis_fit.DeckHypothesisTrainer | None = None,
    hand_belief: hand_prediction_fit.HandPredictionTrainer | None = None,
) -> Path:
    """Write milestone files and return the policy Etude should publish for evaluation."""
    raw = run.out / policy_path(counts.updates, "raw")
    raw.parent.mkdir(parents=True, exist_ok=True)
    name = f"{counts.updates:08d}"
    path = write_policy(
        learner.agent,
        settings,
        counts,
        raw,
        "raw",
        seed=run.seed,
    )
    if ema is not None:
        ema_path = write_policy(
            ema,
            settings,
            counts,
            run.out / policy_path(counts.updates, "ema"),
            "ema",
            seed=run.seed,
        )
        if settings.checkpoint_weights == "ema":
            path = ema_path
    if settings.checkpoint_learner:
        export_learner_milestone(
            run.out / policy_path(counts.updates, "learner"),
            raw_policy=raw,
            learner=learner,
            ema=ema,
            settings=settings,
            counts=counts,
            setup=setup,
        )
    if deck_belief is not None:
        belief_path = run.out / "beliefs" / f"{name}.safetensors"
        deck_hypothesis_fit.publish_checkpoint(deck_belief, belief_path)
    if hand_belief is not None:
        hand_path = run.out / "hands" / f"{name}.safetensors"
        hand_prediction_fit.publish_checkpoint(hand_belief, hand_path)
    return path


def publish(
    settings: SelfPlay,
    run: TrainingRun,
    learner: Learner[ActorCritic | ScenePolicy],
    ema: ActorCritic | ScenePolicy | None,
    counts: Counts,
    *,
    setup: AdmittedSetup,
    deck_belief: deck_hypothesis_fit.DeckHypothesisTrainer | None = None,
    hand_belief: hand_prediction_fit.HandPredictionTrainer | None = None,
) -> Path:
    path = write_milestone(
        settings,
        run,
        learner,
        ema,
        counts,
        setup=setup,
        deck_belief=deck_belief,
        hand_belief=hand_belief,
    )
    run.checkpoint(path, updates=counts.updates, **clocks(counts))
    return path


# ---------------------------------------------------------------------------
# Observe-only progress probe


def probe_weights(
    settings: SelfPlay,
    learner: Learner[ActorCritic | ScenePolicy],
    ema: ActorCritic | ScenePolicy | None,
) -> tuple[Literal["raw", "ema"], ActorCritic | ScenePolicy]:
    """The checkpoint weights the probe scores, raw until an EMA exists."""
    if settings.checkpoint_weights == "ema" and ema is not None:
        return "ema", ema
    return "raw", learner.agent


def save_probe_baseline(
    settings: SelfPlay,
    run: RunLocation,
    learner: Learner[ActorCritic | ScenePolicy],
    ema: ActorCritic | ScenePolicy | None,
    counts: Counts,
) -> Path:
    """Write the weights the probe scores as an unregistered policy milestone."""
    weights, model = probe_weights(settings, learner, ema)
    path = run.out / policy_path(counts.updates, weights)
    path.parent.mkdir(parents=True, exist_ok=True)
    return write_policy(model, settings, counts, path, weights, seed=run.seed)


@dataclass(frozen=True)
class ProbeBaseline:
    """A stage's baseline policy, held so its compiled forward is reused."""

    update: int
    policy: ActorCritic | ScenePolicy


def probe_progress(
    settings: SelfPlay,
    run: RunLocation,
    learner: Learner[ActorCritic | ScenePolicy],
    ema: ActorCritic | ScenePolicy | None,
    counts: Counts,
    held: ProbeBaseline | None,
) -> tuple[MetricRow, list[dict[str, str | int | float]], ProbeBaseline]:
    """Play the current weights against the stage's first and the native heuristic.

    Returns the update row's scalars, the probe table's rows and the baseline to
    pass to the next probe. Training's generators, weights and `training_seconds`
    are left as they were.
    """
    started = perf_counter()
    weights, candidate = probe_weights(settings, learner, ema)
    stage, start = probe_stage(settings.deck_schedule, counts.updates)
    found = baseline_update(run.out, weights, start, counts.updates)
    if found is None:
        # Enabled mid-stage: this probe's weights become the stage baseline.
        save_probe_baseline(settings, run, learner, ema, counts)
        found = counts.updates
    with runtime.preserve_rng(settings.device):
        if held is None or held.update != found:
            policy, _ = load_policy(run.out / policy_path(found, weights))
            held = ProbeBaseline(found, policy.to(settings.device).eval())
        table = run_progress_probe(
            candidate,
            held.policy,
            CollectionSession(
                device=settings.device,
                seed=run.seed,
                precision=settings.precision,
                layout=collection_layout(settings),
            ),
            schedule=settings.deck_schedule,
            source=settings.deck_source,
            match=settings.match,
            update=counts.updates,
            deals=settings.run_settings.progress_probe_deals,
            slots=settings.streams,
            workers=settings.workers,
            execution_rows=settings.collection_rows,
        )
    runtime.synchronize(settings.device)
    # Keep the probe out of the next update's peak.
    runtime.reset_peak_memory(settings.device)
    position = {"stage": stage, "stage_start_update": found + 1}
    row: MetricRow = {f"progress_probe/{key}": value for key, value in position.items()}
    for cell in table:
        prefix = f"progress_probe/{cell['cohort']}/{cell['opponent']}"
        row |= {
            f"{prefix}/{key}": value
            for key, value in cell.items()
            if key not in ("cohort", "opponent")
        }
    row["time/progress_probe"] = perf_counter() - started
    versions = {"heuristic_version": HEURISTIC_VERSION}
    return row, [cell | position | versions for cell in table], held


# ---------------------------------------------------------------------------
# One update


def learn(
    settings: SelfPlay,
    learner: Learner[ActorCritic | ScenePolicy],
    ema: ActorCritic | ScenePolicy | None,
    counts: Counts,
    batch: RolloutBatch,
    rng: np.random.Generator,
    *,
    targets: BatchTargets | None = None,
    teacher: ActorCritic | None = None,
    row_cohorts: np.ndarray | None = None,
) -> UpdateDiagnostics:
    """Learn from one batch in place: the update its learning record selects, then EMA.

    The update made is `counts.updates + 1`. Damped-policy schedules read that
    absolute iteration; PPO schedules read `counts.updates / learning.horizon`.
    Both keep the recipe horizon when a launch extends its target.
    """
    if isinstance(settings.learning, DampedPolicyLearning):
        metrics = update_damped_iteration(
            learner,
            batch,
            settings.learning,
            counts.updates + 1,
            bootstrap_agent=behavior(settings, learner, ema),
            teacher=teacher,
            targets=targets,
            learner_transitions=counts.learner_transitions,
            row_cohorts=row_cohorts,
        )
    else:
        assert settings.learning.horizon is not None
        metrics = update_iteration(
            learner,
            batch,
            settings.learning,
            counts.updates / settings.learning.horizon,
            rng,
            iteration=counts.updates + 1,
            bootstrap_agent=behavior(settings, learner, ema),
            targets=targets,
            row_cohorts=row_cohorts,
        )
    if ema is not None and metrics.get("skipped") != "zero sample weight":
        update_ema(
            ema, learner.agent, ema_decay(settings.learning, counts.ema_updates())
        )
    return metrics


def step(
    settings: SelfPlay,
    learner: Learner[ActorCritic | ScenePolicy],
    ema: ActorCritic | ScenePolicy | None,
    collector: Collector,
    counts: Counts,
    rng: np.random.Generator,
    *,
    out: Path,
    settings_digest: str | None = None,
    teacher: ActorCritic | None = None,
    deck_belief: deck_hypothesis_fit.DeckHypothesisTrainer | None = None,
    hand_belief: hand_prediction_fit.HandPredictionTrainer | None = None,
) -> dict[str, object]:
    """Collect one batch, learn from it, and return its metric row; update learner, EMA and counts in place.

    The collector and learner profilers are the one phase measurement: their
    per-update deltas are the row's `time/` keys, and `time/collection` plus
    `time/learning` is the update's active training time. A numerical failure
    leaves a bounded incident under `out` before it propagates.
    """
    device = settings.device
    stats = collector.stats
    skipped, taps = stats.skipped_decisions, stats.priority_taps
    fresh_rows = stats.fresh_learner_transitions
    snapshot_before = asdict(stats.snapshot) if stats.snapshot is not None else {}
    bank = collector.snapshot_bank
    games, decisions, transitions, idle = (
        stats.games,
        stats.micro_steps,
        stats.learner_transitions,
        stats.idle_stream_steps,
    )
    before = phase_seconds(collector.profiler, learner.profiler)
    batch: RolloutBatch | None = None
    try:
        policy = behavior(settings, learner, ema)
        with bank.begin_batch() if bank is not None else nullcontext() as plan:
            with collector.operation("collection") as collection:
                batch = collect(
                    collector, policy, settings.transitions, snapshot_plan=plan
                )
                collection.progress(stats.micro_steps - decisions)
            runtime.synchronize(device)
            row_cohorts = None
            if settings.deck_schedule is not None:
                deck_groups = take_batch_deck_groups(collector)
                assert deck_groups is not None
                row_cohorts = classify_cohort_rows(
                    settings.deck_schedule, counts.updates + 1, deck_groups.ravel()
                )
            with collector.operation("learning"), learner.profiler.track("Learning"):
                targets = None
                if plan is not None:
                    targets = compute_batch_targets(
                        learner,
                        AdmittedRollout(learner.agent, batch),
                        settings.learning,
                        policy,
                    )
                    assert plan.receipt is not None
                    prepared = plan.bank.prepare_commit(plan.receipt, targets.signals)
                metrics = learn(
                    settings,
                    learner,
                    ema,
                    counts,
                    batch,
                    rng,
                    targets=targets,
                    row_cohorts=row_cohorts,
                    **({"teacher": teacher} if teacher is not None else {}),
                )
                if (
                    isinstance(learner.agent, ActorCritic)
                    and settings.v11_model.decision_memory != "none"
                ):
                    metrics["decision_memory"] = learner.agent.memory_gates()
                runtime.synchronize(device)
                if plan is not None:
                    plan.bank.publish(prepared)
                    counts.snapshot_bank = plan.bank.state()
    except rl.NumericalError as error:
        try:
            save_incident(
                out / "numerical-incident" / uuid4().hex,
                error,
                learner,
                ema,
                counts,
                collector,
                batch,
                rng,
                out=out,
                settings_digest=settings_digest or learner_digest(settings),
            )
        except Exception as capture_error:
            error.add_note(f"incident capture failed: {capture_error}")
        raise
    phases = time_since(before, phase_seconds(collector.profiler, learner.profiler))
    # The collector's totals are this attempt's; counts span every attempt.
    counts.updates += 1
    seconds = phases["time/collection"] + phases["time/learning"]
    counts.training_seconds += seconds
    counts.games += stats.games - games
    counts.environment_decisions += stats.micro_steps - decisions
    counts.learner_transitions += stats.learner_transitions - transitions
    counts.idle_stream_steps += stats.idle_stream_steps - idle
    counts.optimizer_updates += metrics.get("numerical", {}).get("optimizer_steps", 0)
    counts.optimizer_exposures += metrics.get("optimizer_exposures", 0)
    probe: dict[str, float | int] = {}
    every = settings.run_settings.combat_probe_every
    # The probe edits v11 observation columns.
    if settings.scene is None and every and counts.updates % every == 0:
        with collector.operation("combat_probe"), learner.forward_precision():
            started = perf_counter()
            probe = combat_probe(
                learner.agent,
                batch,
                limit=settings.run_settings.combat_probe_rows,
                execution_rows=settings.bootstrap_rows,
            )
            runtime.synchronize(device)
            probe["time/combat_probe"] = perf_counter() - started
    completed_games = stats.games - games
    rates: dict[str, float] = throughput_rates(
        games=completed_games,
        rows=batch.actions.size,
        taps=stats.priority_taps - taps,
        decisions=stats.micro_steps - decisions,
        seconds=seconds,
    )
    if settings.learning_seats == "both" and settings.batch_closure == "complete-games":
        rates.update(
            complete_game_rates(
                games=completed_games,
                fresh_rows=stats.fresh_learner_transitions - fresh_rows,
                skips=stats.skipped_decisions - skipped,
            )
        )
    if stats.snapshot is not None:
        rates.update(
            {
                f"snapshot/{key}": value - snapshot_before[key]
                for key, value in asdict(stats.snapshot).items()
            }
        )
    belief_metrics: dict[str, object] = {}
    if deck_belief is not None:
        with collector.operation("deck_belief"):
            belief_metrics = deck_hypothesis_fit.step_from_games(
                deck_belief, out / "games"
            )
    if hand_belief is not None:
        with collector.operation("hand_belief"):
            belief_metrics.update(
                hand_prediction_fit.step_from_games(hand_belief, out / "games")
            )
    row = (
        metric_row(metrics)
        | rates
        | {f"coordinates/{k}": v for k, v in counts.coordinates().items()}
        | phases
        | probe
        | belief_metrics
        | resource_metrics(device)
        | {
            "execution/backend": "torch",
            "execution/device": learner.agent.device_type,
            "execution/precision": settings.precision,
        }
    )
    if (schedule := settings.deck_schedule) is not None:
        row["deck_schedule/stage"] = active_stage(schedule, counts.updates)
        pairs, decisions_by_group = take_deck_exposure(collector)
        groups = [quote(group, safe="") for group in schedule.groups]
        starts = [0] * len(groups)
        for (first, second), count in pairs.items():
            starts[first] += count
            starts[second] += count
        for index, (group, weight) in enumerate(
            zip(groups, active_group_weights(schedule, counts.updates), strict=True)
        ):
            row[f"deck_schedule/weight/{group}"] = weight
            row[f"deck_schedule/started/{group}"] = starts[index]
            row[f"deck_schedule/decisions/{group}"] = decisions_by_group[index]
        for first, a in enumerate(groups):
            for second, b in enumerate(groups):
                row[f"deck_schedule/pairs/{a}/{b}"] = pairs[first, second]
    # The next window includes work between updates, including checkpoints.
    runtime.reset_peak_memory(device)
    return row


def resource_metrics(device: str) -> dict[str, float | int]:
    """Sample process RSS/load and device memory without resetting counters.

    Peak VRAM measures the CUDA allocator's reserved bytes since startup or
    the preceding update's reset.
    """
    values: dict[str, float | int] = {
        "coordinates/rss_bytes": psutil.Process().memory_info().rss,
        "coordinates/host_load_1m": os.getloadavg()[0],
        **runtime.memory_metrics(device),
    }
    if (peak := runtime.vram_peak_bytes(device)) is not None:
        values["coordinates/vram_peak_bytes"] = peak
    return values


@contextmanager
def sample_resources(device: str) -> Iterator[dict[str, float | int]]:
    """Sample this process tree's RSS and shared GPU utilization during a cell."""
    process = psutil.Process()
    stop = Event()
    gpu_samples: list[float] = []
    nvidia_smi = which("nvidia-smi") if device == "cuda" else None
    result: dict[str, float | int] = {}

    def rss() -> int:
        total = process.memory_info().rss
        for child in process.children(recursive=True):
            try:
                total += child.memory_info().rss
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                continue
        return total

    peak = rss()

    def sample() -> None:
        nonlocal peak
        while not stop.is_set():
            peak = max(peak, rss())
            if nvidia_smi:
                try:
                    output = subprocess.check_output(
                        [
                            nvidia_smi,
                            "--query-gpu=utilization.gpu",
                            "--format=csv,noheader,nounits",
                        ],
                        text=True,
                        stderr=subprocess.DEVNULL,
                        timeout=1,
                    )
                    gpu_samples.append(float(output.splitlines()[0]))
                except (OSError, subprocess.SubprocessError, IndexError, ValueError):
                    pass
            stop.wait(0.5)

    thread = Thread(target=sample, name="training-resource-sampler")
    thread.start()
    try:
        yield result
    finally:
        stop.set()
        thread.join()
        result["peak_process_tree_rss_bytes"] = max(peak, rss())
        if device == "cuda":
            result["gpu_utilization_samples"] = len(gpu_samples)
            if gpu_samples:
                result["shared_gpu_utilization_mean_pct"] = fmean(gpu_samples)


# ---------------------------------------------------------------------------
# Running on a device and recording game failures


@contextmanager
def device_settings(settings: SelfPlay) -> Iterator[None]:
    """Use the framework device and precision for this loop's lifetime."""
    with runtime.scoped(settings.threads, settings.precision, settings.device):
        yield


def game_ledger(
    out: Path, policy: GameErrorPolicy
) -> tuple[GameErrorLedger, GameErrorState]:
    """This attempt's append-only ledger and the state earlier attempts settled.

    Raises `GameErrorLimit` when an earlier attempt already crossed the limit.
    """
    directory = out / "game-attempts"
    directory.mkdir(parents=True, exist_ok=True)
    earlier = sorted(directory.glob("*.jsonl"))
    ledger, errors = open_ledger(
        directory / f"{len(earlier):04d}.jsonl",
        policy,
        parents=[str(path) for path in earlier],
    )
    if errors.stop_reason:
        raise GameErrorLimit(errors.stop_reason)
    return ledger, errors


# ---------------------------------------------------------------------------
# The loop


class RunLocation(Protocol):
    @property
    def out(self) -> Path: ...
    @property
    def seed(self) -> int: ...


@dataclass(frozen=True)
class FreshRun:
    out: Path
    seed: int


@contextmanager
def game_attempts(
    settings: SelfPlay,
    run: RunLocation,
    counts: Counts,
) -> Iterator[tuple[CaptureScope, RecordAttempt | None, GameErrorState]]:
    """Share one append-only error ledger and failure scope across game sources."""
    failures = CaptureScope(
        run.out / "failures",
        lambda: {"seed": run.seed, "update": counts.updates, "out": str(run.out)},
        settings=settings.run_settings,
    )
    record_attempt: RecordAttempt | None = None
    errors = GameErrorState()
    if settings.game_errors is not None:
        ledger, errors = game_ledger(run.out, settings.game_errors)

        def record_attempt(
            errors: GameErrorState, attempt: GameAttempt
        ) -> GameErrorState:
            return append_attempt(ledger, errors, attempt, failures.context())

    with capture_scope(failures):
        yield failures, record_attempt, errors


@contextmanager
def self_play_games(
    settings: SelfPlay,
    run: RunLocation,
    counts: Counts,
    *,
    snapshot: CollectorSnapshot | None = None,
    snapshot_vector: SnapshotVector | SnapshotVectorFactory | None = None,
    snapshot_bank: SnapshotBank | None = None,
    snapshot_scorer: SnapshotScorer | None = None,
    capture_predicate: CapturePredicate | None = None,
) -> Iterator[Collector]:
    """Scope native streams, append-only game ledgers and failure capture."""
    with game_attempts(settings, run, counts) as (failures, record_attempt, errors):
        collector = self_play_collector(
            settings,
            seed=run.seed,
            start=counts.updates,
            record_attempt=record_attempt,
            operation=failures.operation,
            snapshot_state=counts.snapshot_bank,
            snapshot_scorer=snapshot_scorer,
            snapshot=snapshot,
            snapshot_vector=snapshot_vector,
            snapshot_bank=snapshot_bank,
            capture_predicate=capture_predicate,
        )
        collector.game_error_state = errors
        try:
            sampling_seed = run.seed + counts.updates
            random.seed(sampling_seed)
            np.random.seed(sampling_seed)
            seed_torch(sampling_seed, deterministic=True)
            yield collector
        finally:
            close_collector(collector)


def resume_training(
    settings: SelfPlay,
    run: TrainingRun,
    learner: Learner[ActorCritic | ScenePolicy],
    ema: ActorCritic | ScenePolicy | None,
    *,
    teacher_sha256: str | None = None,
    setup: AdmittedSetup | None = None,
    admission: TrainingAdmission | None = None,
    selected_folder: Path | None = None,
    inherited_staging: Path | None = None,
    deck_belief: deck_hypothesis_fit.DeckHypothesisTrainer | None = None,
    hand_belief: hand_prediction_fit.HandPredictionTrainer | None = None,
    search_exit_sha256: str | None = None,
) -> tuple[Counts, RestoredContinuation | None]:
    """Register the counts and admit saved tensors before opening the collector."""
    counts = Counts()
    restored: RestoredContinuation | None = None
    model = (
        asdict(settings.scene)
        if settings.scene is not None
        else settings.v11_model.checkpoint_payload()
    )
    learning = settings.learning.model_dump(mode="json")
    agent = learner.agent
    if admission is not None:
        assert setup is not None
        admitted = admission.settings
        if admitted.get("scene") != settings.scene:
            raise ValueError("saved Scene architecture differs from this run")
        if settings.scene is None:
            if "model" not in admitted:
                raise ValueError("saved v11 training attempt has no model")
            resume_model(
                ModelConfig.from_checkpoint(admitted["model"]), settings.v11_model
            )
        if settings.decisions is None:
            resume_observation(
                ObservationConfig.from_checkpoint(admitted["observation"]),
                settings.v11_observation,
            )
        else:
            resume_decisions(admitted, settings.decisions)
        resume_learning(admitted["learning"], learning)
        resume_setup(
            admission.inputs,
            setup,
            agent.observation_space,
            legacy_match=admitted.get("match"),
        )

    def restore(folder: Path) -> None:
        nonlocal restored
        if selected_folder is not None and folder != selected_folder:
            raise ValueError("the selected self-play save changed during admission")
        if inherited_staging is not None:
            folder = stage_state(folder, inherited_staging)
        # Etude restored Counts before entering this callback. Compare against
        # the record beside the exact tensors being loaded, including staged saves.
        saved = RestoredState(
            folder, SavedState.model_validate_json((folder / "state.json").read_bytes())
        )
        admit_save_format(saved)
        # compatibility: remove in 0.4.0 (implicit training saves)
        if counts.learning is None and counts.updates > 0:
            written_by = saved.record.commit or "unknown"
            raise ValueError(
                "the save predates recorded learning settings; "
                f"resume from the revision that started the run ({written_by})"
            )
        if counts.model is not None:
            if settings.scene is None:
                resume_model(
                    ModelConfig.from_checkpoint(counts.model), settings.v11_model
                )
            elif "width" in counts.model:
                if SceneConfig(**counts.model) != settings.scene:
                    raise ValueError("saved Scene architecture differs from this run")
            # compatibility: remove in 0.4.0 (Scene v11 model companion)
            # Early Scene saves carried a v11 model in counts. The attempt
            # above binds their Scene configuration, and restore checks tensors.
        resume_teacher(counts.teacher_sha256, teacher_sha256, updates=counts.updates)
        if counts.learning is not None:
            resume_learning(counts.learning, learning)
        if counts.search_exit_sha256 != search_exit_sha256:
            raise ValueError("resumed ExIt settings differ from the saved run")
        restored = restore_continuation(
            saved,
            learner=learner,
            ema=ema,
            counts=counts,
            settings=settings,
            setup=setup,
        )
        if deck_belief is not None:
            deck_hypothesis_fit.restore_trainer_state(deck_belief, folder)
        if hand_belief is not None:
            hand_prediction_fit.restore_trainer_state(hand_belief, folder)

    def unopened_export(folder: Path) -> None:
        raise RuntimeError("cannot export self-play before opening the collector")

    run.resume(export=unopened_export, restore=restore, extra=counts)
    if restored is None:
        require_recovery(run.out, None, admission, producing_run=run.address)
    if inherited_staging is not None and restored is None:
        raise ValueError("continued self-play requires the inherited save")
    if selected_folder is not None and restored is None:
        raise ValueError("the selected self-play save disappeared during admission")
    counts.model = model
    counts.learning = learning
    counts.teacher_sha256 = teacher_sha256
    counts.search_exit_sha256 = search_exit_sha256
    return counts, restored


def deck_trainer(
    settings: SelfPlay, *, seed: int
) -> deck_hypothesis_fit.DeckHypothesisTrainer | None:
    if settings.deck_belief is None:
        return None
    return deck_hypothesis_fit.create_deck_hypothesis_trainer(
        settings.deck_belief, seed=seed, device=settings.device
    )


def hand_trainer(
    settings: SelfPlay, learner: Learner[ActorCritic | ScenePolicy], *, seed: int
) -> hand_prediction_fit.HandPredictionTrainer | None:
    if settings.hand_belief is None:
        return None
    assert isinstance(learner.agent, ActorCritic)
    return hand_prediction_fit.create_hand_prediction_trainer(
        settings.hand_belief,
        learner.agent.observation_space,
        settings.v11_model,
        seed=seed,
        device=settings.device,
    )


def self_play(
    settings: SelfPlay,
    run: TrainingRun,
    *,
    updates: int,
    max_training_seconds: float | None = None,
    kind: str | None = None,
    recipe: str | None = None,
    snapshot_vector: SnapshotVector | SnapshotVectorFactory | None = None,
    snapshot_bank: SnapshotBank | None = None,
    snapshot_scorer: SnapshotScorer | None = None,
    capture_predicate: CapturePredicate | None = None,
) -> Path:
    """Train to the update target or active-time limit. A bank seeds a fresh run.

    Resume uses the saved roots and scheduler with the supplied runtime scorer.
    The collector releases cached handles before closing its vector.
    """
    return run_training(
        settings,
        run,
        updates=updates,
        max_training_seconds=max_training_seconds,
        kind=kind,
        recipe=recipe,
        snapshot_vector=snapshot_vector,
        snapshot_bank=snapshot_bank,
        snapshot_scorer=snapshot_scorer,
        capture_predicate=capture_predicate,
    )


def run_training(
    config: SelfPlay | SearchExit,
    run: TrainingRun,
    *,
    updates: int,
    max_training_seconds: float | None,
    kind: str | None = None,
    recipe: str | None = None,
    snapshot_vector: SnapshotVector | SnapshotVectorFactory | None = None,
    snapshot_bank: SnapshotBank | None = None,
    snapshot_scorer: SnapshotScorer | None = None,
    capture_predicate: CapturePredicate | None = None,
) -> Path:
    """Own Etude recovery, optimizer and publication for both update schedules."""
    # Recipes use model_copy, which skips validation. Admit the whole objective once.
    config = type(config).model_validate(config.model_dump())
    if isinstance(config, SelfPlay):
        settings, search_exit = config, None
    else:
        settings, search_exit = config.self_play, config
    runtime.admit_execution(settings.device)
    if updates < 1:
        raise ValueError("updates must be positive")
    if max_training_seconds is not None and (
        not math.isfinite(max_training_seconds) or max_training_seconds <= 0
    ):
        raise ValueError("max_training_seconds must be positive and finite")
    search_digest = (
        canonical_sha256(
            search_exit.model_dump(mode="json", exclude={"self_play", "forward_rows"})
        )
        if search_exit is not None
        else None
    )
    has_rl = search_exit is None or search_exit.hybrid_rl_steps > 0
    rl_settings = settings
    if search_exit is not None and has_rl:
        learning = settings.learning
        assert isinstance(learning, DampedPolicyLearning)
        # The first ExIt generation has already warmed the shared Adam.
        rl_settings = settings.model_copy(
            update={"learning": learning.model_copy(update={"warmup_updates": 0})}
        )
    declaration = RunRecord.read(run.files.root)
    address = declaration.id if declaration is not None else None
    admission = training_admission(record_directory(run.out, address))
    saved = read_state(run.out / "state")
    require_recovery(run.out, saved, admission, producing_run=run.address)
    saved_inputs = admission.inputs if admission is not None else None
    if saved is not None:
        header = admit_save_format(saved)
        if admission is None:
            saved_inputs = continuation_inputs(
                header, (saved.record.extra or {}).get("inputs_sha256")
            )
    continuation = (
        declaration.continues if admission is None and declaration is not None else None
    )
    state_staging = (
        TemporaryDirectory(prefix=".state-", dir=run.out)
        if continuation is not None
        else nullcontext()
    )
    with (
        state_staging as staging,
        device_settings(settings),
        admit_policies(settings, out=run.out, inputs=saved_inputs) as policies,
    ):
        loading = policies.loading_settings(settings)
        settings_digest = learner_digest(settings, policies=policies)
        fork = read_pretrained_learner(policies.pretrained, settings=settings)
        learner, ema = create(
            loading,
            seed=run.seed,
            fork=fork,
        )
        setup = admitted_setup(settings, learner.agent, policies.references())
        belief_trainer = deck_trainer(settings, seed=run.seed)
        hands = hand_trainer(settings, learner, seed=run.seed)
        teacher = (
            teacher_policy(loading, learner.agent.observation_space)
            if policies.teacher is not None
            else None
        )
        counts, restored = resume_training(
            settings,
            run,
            learner,
            ema,
            teacher_sha256=policies.teacher.sha256 if policies.teacher else None,
            setup=setup,
            admission=admission,
            selected_folder=saved.path if saved is not None else None,
            inherited_staging=Path(staging) / "save" if staging is not None else None,
            deck_belief=belief_trainer,
            hand_belief=hands,
            search_exit_sha256=search_digest,
        )
        learning_fork = None
        if restored is None:
            learning_fork = restore_pretrained_learner(
                fork,
                learner=learner,
                ema=ema,
                counts=counts,
            )
        del fork
        if teacher is not None and not kickstart_active(settings, counts):
            teacher = None

        publish_milestone = partial(
            publish,
            settings,
            run,
            learner,
            ema,
            counts,
            setup=setup,
            deck_belief=belief_trainer,
            hand_belief=hands,
        )

        coordinates = {"updates": counts.updates, **clocks(counts)}
        if settings.scene is not None:
            run.log(
                {
                    "model/parameters": learner.agent.parameter_count,
                    "model/feedforward_dim": settings.scene.feedforward_dim,
                },
                **coordinates,
            )
        elif coordinates.keys() - {clock.name for clock in run.clocks}:
            # An implicit track declares clocks on use. Record the starting
            # position without advancing the first step or publishing a policy.
            run.log(**coordinates)
        target = run.until("updates", default=updates)
        if target < 0 or not float(target).is_integer():
            raise ValueError("steps requires whole positions and a whole target")
        rng = np.random.default_rng(run.seed + MINIBATCH_SEED + counts.updates)
        with ExitStack() as games:
            snapshot = restored.host.collector if restored is not None else None
            if restored is not None and (snapshot is not None) != has_rl:
                raise ValueError("saved on-policy streams differ from this run")
            if has_rl:
                collector = games.enter_context(
                    self_play_games(
                        settings,
                        run,
                        counts,
                        snapshot=snapshot,
                        snapshot_vector=snapshot_vector,
                        snapshot_bank=snapshot_bank,
                        snapshot_scorer=snapshot_scorer,
                        capture_predicate=capture_predicate,
                    )
                )
                numerics = collector.numerics
                errors, record_attempt = (
                    collector.game_error_state,
                    collector.record_attempt,
                )
            else:
                collector = None
                _, record_attempt, errors = games.enter_context(
                    game_attempts(settings, run, counts)
                )
                numerics = CollectionSession(
                    device=settings.device,
                    seed=run.seed + COLLECTION_SEED + counts.updates,
                    precision=settings.precision,
                    layout=collection_layout(settings),
                )
            if restored is not None:
                restore_host_rng(restored.host, rng)
                if restored.sampling is not None:
                    state.restore_sampling(numerics, restored.sampling)

            write_run_record(
                settings,
                run,
                collector,
                policies=policies,
                setup=setup,
                settings_digest=settings_digest,
                start_update=counts.updates,
                target_updates=int(target),
                layout=numerics.layout,
                address=address,
                kind=kind,
                recipe=recipe,
                restored_folder=restored.folder if restored is not None else None,
                continuation=continuation,
                learning_fork=learning_fork,
                snapshot=snapshot_requirements(
                    collector,
                    vector=snapshot_vector,
                    bank=snapshot_bank,
                    scorer=snapshot_scorer,
                    capture_predicate=capture_predicate,
                ),
            )
            counts.inputs_sha256 = canonical_sha256(setup_payload(setup))
            counts.producing_run = run.address
            counts.readings = None
            if counts.updates == 0 or is_checkpoint(settings, counts.updates):
                publish_milestone()
            if counts.updates == 0 and collector is not None:
                log_corpus_setup(
                    run,
                    collector,
                    behavior=settings.behavior,
                    curriculum=settings.matchup_curriculum,
                    parent=setup["pretrained"],
                    teacher=setup["teacher"],
                    updates=0,
                    **clocks(counts),
                )

            def export(folder: Path) -> None:
                if hands is not None:
                    hand_prediction_fit.save_trainer_state(hands, folder)
                export_continuation(
                    folder,
                    learner=learner,
                    ema=ema,
                    counts=counts,
                    settings=settings,
                    collector=collector,
                    numerics=numerics,
                    rng=rng,
                    setup=setup,
                )
                if belief_trainer is not None:
                    deck_hypothesis_fit.save_trainer_state(belief_trainer, folder)

            run.save(export=export)
            if (
                max_training_seconds is not None
                and counts.training_seconds >= max_training_seconds
            ):
                return publish_milestone()
            first_update = counts.updates + 1

            def check_stop() -> None:
                if run.should_stop:
                    raise Stopped()

            # Etude saves on its own cadence and update target. Time-bounded
            # runs can end on any completed update, which must be recoverable.
            save_options = (
                {"save_every": 1}
                if max_training_seconds is not None or search_exit is not None
                else {}
            )
            probe_every = settings.run_settings.progress_probe_every
            probe_baseline: ProbeBaseline | None = None
            interval = settings.checkpoint_every_seconds
            for update in run.steps("updates", to=updates, **save_options):
                previous_seconds = counts.training_seconds
                if (
                    probe_every
                    and probe_stage(settings.deck_schedule, update)[1] == update
                ):
                    # The stage's baseline is the weights it starts from.
                    save_probe_baseline(settings, run, learner, ema, counts)
                search_update = search_exit is not None and (
                    (update - 1) % (1 + search_exit.hybrid_rl_steps) == 0
                )
                row: dict[str, object]
                if search_exit is not None and search_update:
                    from manabot.training.loops.search_exit import search_exit_step

                    metrics, errors = search_exit_step(
                        search_exit,
                        learner,
                        ema,
                        counts,
                        rng,
                        seed=run.seed + COLLECTION_SEED + update - 1,
                        check=check_stop,
                        game_errors=errors,
                        record_attempt=record_attempt,
                    )
                    row = dict(metrics)
                    if collector is not None:
                        collector.game_error_state = errors
                else:
                    assert collector is not None
                    row = step(
                        rl_settings,
                        learner,
                        ema,
                        collector,
                        counts,
                        rng,
                        out=run.out,
                        settings_digest=settings_digest,
                        **({"teacher": teacher} if teacher is not None else {}),
                        **(
                            {"deck_belief": belief_trainer}
                            if belief_trainer is not None
                            else {}
                        ),
                        **({"hand_belief": hands} if hands is not None else {}),
                    )
                    errors = collector.game_error_state
                if teacher is not None and not kickstart_active(settings, counts):
                    teacher = None
                if update == first_update and restored is not None:
                    if restored.sampling_reseeded:
                        row["run/sampling_reseeded"] = 1
                if kind is not None:
                    row["run/kind"] = kind
                if recipe is not None:
                    row["run/recipe"] = recipe
                probe_table: list[dict[str, str | int | float]] = []
                if probe_every and not search_update and update % probe_every == 0:
                    assert collector is not None
                    with collector.operation("progress_probe"):
                        scalars, probe_table, probe_baseline = probe_progress(
                            settings, run, learner, ema, counts, probe_baseline
                        )
                    row |= scalars
                row["coordinates/wall_seconds"] = 3600 * run.at(RUNNING_HOURS)
                run.log(row, **clocks(counts))
                if probe_table:
                    run.log_table(PROGRESS_PROBE_TABLE, probe_table, **clocks(counts))
                if collector is not None and not search_update:
                    log_corpus_outcomes(run, collector, **clocks(counts))
                if (schedule := settings.deck_schedule) is not None:
                    assert collector is not None
                    # Export opens settled slots for the next update.
                    set_group_weights(
                        collector, active_group_weights(schedule, update + 1)
                    )
                run.save()
                if is_checkpoint(settings, update) or (
                    interval is not None
                    and counts.training_seconds // interval
                    > previous_seconds // interval
                ):
                    publish_milestone()
                if (
                    max_training_seconds is not None
                    and counts.training_seconds >= max_training_seconds
                ):
                    break
                if (
                    settings.learner_transitions is not None
                    and counts.learner_transitions >= settings.learner_transitions
                ):
                    break
            else:
                if settings.learner_transitions is not None:
                    raise RuntimeError(
                        "update safety ceiling reached before learner-decision target"
                    )
        return publish_milestone()


@dataclass(frozen=True)
class FreshIteration:
    """Live policies and measurements at the first portable milestone."""

    raw: ActorCritic | ScenePolicy
    ema: ActorCritic | ScenePolicy | None
    counts: Counts
    metrics: dict[str, object]
    checkpoint: Path


def fresh_iteration(settings: SelfPlay, *, seed: int, out: Path) -> FreshIteration:
    """Run one ordinary collect/update iteration and export it into a new directory."""
    settings = SelfPlay.model_validate(settings.model_dump())
    runtime.admit_execution(settings.device)
    out.mkdir(parents=True, exist_ok=False)
    run = FreshRun(out, seed)
    counts = Counts()
    with (
        device_settings(settings),
        admit_policies(settings, out=out) as policies,
    ):
        loading = policies.loading_settings(settings)
        settings_digest = learner_digest(settings, policies=policies)
        counts.teacher_sha256 = policies.teacher.sha256 if policies.teacher else None
        fork = read_pretrained_learner(policies.pretrained, settings=settings)
        learner, ema = create(
            loading,
            seed=seed,
            fork=fork,
        )
        setup = admitted_setup(settings, learner.agent, policies.references())
        learning_fork = restore_pretrained_learner(
            fork,
            learner=learner,
            ema=ema,
            counts=counts,
        )
        del fork
        belief_trainer = deck_trainer(settings, seed=seed)
        hands = hand_trainer(settings, learner, seed=seed)
        teacher = (
            teacher_policy(loading, learner.agent.observation_space)
            if policies.teacher is not None
            else None
        )
        if teacher is not None and not kickstart_active(settings, counts):
            teacher = None
        rng = np.random.default_rng(seed + MINIBATCH_SEED)
        with self_play_games(settings, run, counts) as collector:
            write_run_record(
                settings,
                run,
                collector,
                policies=policies,
                setup=setup,
                settings_digest=settings_digest,
                start_update=counts.updates,
                target_updates=1,
                layout=collector.numerics.layout,
                learning_fork=learning_fork,
            )
            row = step(
                settings,
                learner,
                ema,
                collector,
                counts,
                rng,
                out=out,
                settings_digest=settings_digest,
                deck_belief=belief_trainer,
                **({"teacher": teacher} if teacher is not None else {}),
                **({"hand_belief": hands} if hands is not None else {}),
            )
        checkpoint = write_milestone(
            settings,
            run,
            learner,
            ema,
            counts,
            setup=setup,
            deck_belief=belief_trainer,
            hand_belief=hands,
        )
    return FreshIteration(learner.agent, ema, counts, row, checkpoint)
