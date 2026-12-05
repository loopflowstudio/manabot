"""Admit local checkpoints and bind game players to worker-resident policies.

The policy cache owns verified host inputs and resident forwards. Each seat
keeps its own sampling options and uses the seed supplied by the arena.
"""

from collections import OrderedDict
from collections.abc import Callable, Collection, Mapping
from dataclasses import dataclass
from functools import lru_cache, partial
import json
from pathlib import Path
from time import perf_counter
from typing import Any, Literal

from etude.checkpoints import CheckpointRef
from etude.eval.records import CheckpointPlayer, Code, Match as EtudeMatch, Player
import numpy as np

from manabot.env.env import Env
from manabot.env.match import Match
from manabot.eval.agent_loader import (
    EvalTarget,
    clear_backend_cache,
    load_with_precision,
    select_device,
)
from manabot.infra.config import MatchConfig
from manabot.infra.identity import canonical_sha256, file_sha256
from manabot.infra.profiler import ForwardMetrics, Profiler
from manabot.infra.provenance import arena_source_sha256, runtime_fingerprints
from manabot.model.world import validate_setup_binding
from manabot.policy.checkpoint import UnsupportedPolicy, read_container, read_metadata
from manabot.policy.game_input import PolicySpace, v11_decision_rows
from manabot.policy.inference import (
    Evaluator,
    InferenceExecution,
    InferenceLayout,
    PolicyRows,
)
from manabot.policy.prepare import Prepared
from manabot.scene.checkpoint import read_scene_checkpoint, scene_family
from manabot.scene.rows import SceneSpace
from manabot.sim.agent import GameChoice, GamePlayer
from manabot.sim.anchors import RandomMatchupPlayer, ScriptedGreedyPlayer
from manabot.sim.heuristic import HeuristicPlayer, require_heuristic_version
from manabot.sim.players import CodePlayer, build_code_player
from manabot.sim.registration import (
    ETUDE_SAMPLER_SPEC,
    EvalPrecision,
    PlayerRegistration,
    SearchSemantics,
    etude_compute_class,
)
from manabot.sim.search.local_update_receipt import LocalSearchConfig
import managym


@dataclass(frozen=True)
class CheckpointInputs:
    """Admitted host metadata for a checkpoint, without its weights."""

    space: PolicySpace
    world_binding: Mapping[str, Any]
    sha256: str
    size_bytes: int
    writer_revision: str | None
    stored_programs: int
    parameter_count: int
    check_rows: Callable[[PolicyRows], None] | None = None

    def admit(self, match: MatchConfig, *, allow_deck_repetition: bool) -> None:
        validate_setup_binding(
            self.world_binding,
            Match(match).to_rust(),
            allow_deck_repetition=allow_deck_repetition,
        )


def read_checkpoint_inputs(ref: CheckpointRef) -> CheckpointInputs:
    path = ref.path
    digest = file_sha256(path)
    size_bytes = path.stat().st_size
    if ref.artifact.sha256 != digest or ref.artifact.size_bytes != size_bytes:
        raise ValueError("checkpoint differs from its recorded bytes")
    record = read_metadata(path)
    if scene_family(record):
        scene = read_scene_checkpoint(path, record)
        return CheckpointInputs(
            space=scene.space,
            world_binding=scene.world_binding,
            sha256=digest,
            size_bytes=size_bytes,
            writer_revision=(record.get("source") or {}).get("commit"),
            stored_programs=0,
            parameter_count=sum(int(p.size) for p in scene.parameters.values()),
        )
    checkpoint = read_container(path)
    return CheckpointInputs(
        space=checkpoint.space,
        world_binding=json.loads(checkpoint.metadata["world_binding"]),
        sha256=digest,
        size_bytes=size_bytes,
        writer_revision=checkpoint.writer_revision,
        stored_programs=checkpoint.stored_programs,
        parameter_count=sum(int(p.size) for p in checkpoint.parameters.values()),
    )


type CheckpointReader = Callable[[CheckpointRef], CheckpointInputs]
type LoadPolicy = Callable[[CheckpointRef, EvalPrecision], Evaluator]
type PolicyKey = tuple[str, EvalPrecision]


class UnadmittedPolicyRows(UnsupportedPolicy):
    """A subset of a forward's decisions is incompatible with its policy input."""

    def __init__(self, rows: tuple[int, ...], message: str) -> None:
        self.rows = rows
        super().__init__(message)


class ForwardError(RuntimeError):
    def __init__(self, checkpoint: str, message: str) -> None:
        self.checkpoint = checkpoint
        super().__init__(checkpoint, message)

    def __str__(self) -> str:
        return str(self.args[1])


def checkpoint_digest(ref: CheckpointRef) -> str:
    digest = ref.artifact.sha256
    if digest is None or ref.artifact.size_bytes is None:
        raise ValueError("checkpoint requires a recorded digest and size")
    return digest


@dataclass(frozen=True)
class VerifiedCheckpoint:
    inputs: CheckpointInputs
    file_identity: tuple[int, int, int, int]


@dataclass
class ResidentPolicy:
    """A seat's binding to weights whose lifetime belongs to the cache."""

    evaluator: Evaluator | None
    inputs: CheckpointInputs
    key: PolicyKey

    @property
    def active(self) -> Evaluator:
        assert self.evaluator is not None, "an active policy was evicted"
        return self.evaluator

    def __call__(self, inputs: Prepared[np.ndarray]) -> np.ndarray:
        return self.active(inputs)

    @property
    def execution(self) -> InferenceExecution:
        return self.active.execution

    def prepare(self, batch: PolicyRows) -> Prepared[np.ndarray]:
        if self.inputs.check_rows is not None:
            self.inputs.check_rows(batch)
        return self.active.prepare(batch)


class PolicyCache:
    """Bound verified host inputs and resident forwards in a single worker.

    Forward residency is keyed by content digest and precision. Each local
    path must pass size and digest verification before it can supply weights.
    """

    def __init__(
        self,
        load: LoadPolicy,
        capacity: int = 4,
        on_evict: Callable[[], None] | None = None,
        *,
        profiler: Profiler | None = None,
        metrics: ForwardMetrics | None = None,
        read: CheckpointReader | None = None,
    ) -> None:
        if capacity < 1:
            raise ValueError("policy cache capacity must be at least 1")
        self._load = load
        self._read = read
        self._capacity = capacity
        self._on_evict = on_evict
        self.profiler = profiler
        self.metrics = metrics
        self._inputs: OrderedDict[Path, VerifiedCheckpoint] = OrderedDict()
        self._forwards: OrderedDict[PolicyKey, ResidentPolicy] = OrderedDict()
        self._input_capacity = capacity
        self.loads = 0
        self.load_seconds = 0.0

    @property
    def capacity(self) -> int:
        return self._capacity

    def reserve_inputs(self, slots: int) -> None:
        # A later, smaller vector can still reuse checkpoints from a larger batch.
        self._input_capacity = max(self.capacity, len(self._inputs), 2 * slots)

    def resident_keys(self) -> set[PolicyKey]:
        return set(self._forwards)

    def read(self, ref: CheckpointRef) -> CheckpointInputs:
        """Reuse verified inputs while the local file and receipt still agree."""
        digest = checkpoint_digest(ref)
        size = ref.artifact.size_bytes
        path = ref.path
        stat = path.stat()
        if stat.st_size != size:
            raise ValueError("checkpoint differs from its recorded bytes")
        identity = (stat.st_dev, stat.st_ino, stat.st_mtime_ns, stat.st_ctime_ns)
        cached = self._inputs.get(path)
        if (
            cached is not None
            and cached.file_identity == identity
            and cached.inputs.sha256 == digest
            and cached.inputs.size_bytes == size
        ):
            self._inputs.move_to_end(path)
            return cached.inputs

        started = perf_counter()
        try:
            inputs = (self._read or read_checkpoint_inputs)(ref)
            self._inputs[path] = VerifiedCheckpoint(inputs, identity)
            self._inputs.move_to_end(path)
            if len(self._inputs) > self._input_capacity:
                self._inputs.popitem(last=False)
            return inputs
        finally:
            self.load_seconds += perf_counter() - started

    def forward(
        self,
        ref: CheckpointRef,
        precision: EvalPrecision,
        *,
        active: Collection[PolicyKey] = (),
    ) -> ResidentPolicy:
        """Get a verified forward, evicting the oldest idle policy if full."""
        inputs = self.read(ref)
        key = (inputs.sha256, precision)
        cached = self._forwards.get(key)
        if cached is not None:
            self._forwards.move_to_end(key)
            return cached

        started = perf_counter()
        try:
            if len(self._forwards) == self.capacity:
                idle = next((key for key in self._forwards if key not in active), None)
                if idle is None:
                    raise ValueError("all resident policies are active")
                # Settled seats and their tracebacks can outlive the cache entry.
                self._forwards.pop(idle).evaluator = None
                if self._on_evict is not None:
                    self._on_evict()
            resident = ResidentPolicy(self._load(ref, precision), inputs, key)
            self._forwards[key] = resident
            self.loads += 1
            return resident
        finally:
            self.load_seconds += perf_counter() - started


def policy_cache(
    device: EvalTarget,
    capacity: int = 4,
    *,
    layout: InferenceLayout | None = None,
    profile_inference: bool = False,
) -> PolicyCache:
    profiler = Profiler() if profile_inference else None
    metrics = ForwardMetrics() if profile_inference else None
    return PolicyCache(
        partial(
            load_with_precision,
            device=device,
            layout=layout,
            profiler=profiler,
            metrics=metrics,
        ),
        capacity=capacity,
        on_evict=partial(clear_backend_cache, device),
        profiler=profiler,
        metrics=metrics,
    )


# A worker keeps one device's cache across assignments.
_worker_policies = lru_cache(maxsize=1)(policy_cache)


def resident_policies(device: EvalTarget | None = None) -> PolicyCache:
    return _worker_policies(device if device is not None else select_device())


def match_checkpoints(match: EtudeMatch) -> tuple[Path, ...]:
    """Return the distinct checkpoint paths seated in the match."""
    return tuple(
        dict.fromkeys(
            Path(player.checkpoint.path)
            for player in match.players
            if isinstance(player, CheckpointPlayer)
        )
    )


def policies_for_match(match: EtudeMatch) -> PolicyCache:
    return resident_policies(select_device(checkpoints=match_checkpoints(match)))


@dataclass(frozen=True)
class Sampler:
    """One checkpoint seat, with independent action sampling in scalar or vector play."""

    checkpoint_key: str
    policy: ResidentPolicy
    deterministic: bool = False
    allow_deck_repetition: bool = False
    # Memory ablation: the policy sees the live board with an empty decision log.
    blank_decision_memory: bool = False
    search: LocalSearchConfig | None = None

    def sample(self, logits: np.ndarray, legal: np.ndarray, seed: int) -> int:
        return sample_action(logits, legal, seed, deterministic=self.deterministic)

    @property
    def space(self) -> PolicySpace:
        return self.policy.inputs.space

    def admit(self, match: MatchConfig) -> None:
        self.policy.inputs.admit(
            match, allow_deck_repetition=self.allow_deck_repetition
        )

    def choose(self, env: Env, obs: managym.Observation, seed: int) -> int:
        space = self.space
        rows = (
            space.decision_rows(
                env._engine, obs, blank_decision_memory=self.blank_decision_memory
            )
            if isinstance(space, SceneSpace)
            else v11_decision_rows(
                env.obs_space or space,
                obs,
                blank_decision_memory=self.blank_decision_memory,
            )
        )
        batch = self.policy.prepare(rows)
        logits = checked_logits(self.policy(batch), batch)
        return self.sample(logits[0], batch.legal[0], seed)

    def open_game(self, seed: int) -> GameChoice:
        return self.choose


def sample_action(
    logits: np.ndarray, legal: np.ndarray, seed: int, *, deterministic: bool = False
) -> int:
    slots = np.flatnonzero(legal)
    if deterministic:
        return int(slots[logits[slots].argmax()])
    weights = np.exp(logits[slots].astype(np.float64) - logits[slots].max())
    return int(np.random.default_rng(seed).choice(slots, p=weights / weights.sum()))


def checked_logits(logits: np.ndarray, batch: Prepared[np.ndarray]) -> np.ndarray:
    logits = np.asarray(logits, dtype=np.float32)
    if logits.shape != batch.legal.shape or not np.isfinite(logits[batch.legal]).all():
        raise ValueError("forward returned malformed legal logits")
    return logits


def code_choice(player: CodePlayer) -> GameChoice:
    def choose(env: Env, obs: managym.Observation, seed: int) -> int:
        return player.act(env, obs)

    return choose


@dataclass(frozen=True)
class CodeSeat:
    factory: Callable[[int], CodePlayer]
    space: None = None

    def admit(self, match: MatchConfig) -> None:
        pass

    def open_game(self, seed: int) -> GameChoice:
        return code_choice(self.factory(seed))


@dataclass(frozen=True)
class NativeHeuristic:
    max_actions: int | None
    space: None = None

    def __post_init__(self) -> None:
        if self.max_actions is not None and (
            type(self.max_actions) is not int or not 0 < self.max_actions < 2**32
        ):
            raise ValueError("heuristic max_actions must be a positive u32")

    def admit(self, match: MatchConfig) -> None:
        pass

    @property
    def player_policy(self) -> str:
        return (
            "heuristic" if self.max_actions is None else f"heuristic:{self.max_actions}"
        )

    def open_game(self, seed: int) -> GameChoice:
        return code_choice(HeuristicPlayer(max_actions=self.max_actions))


def blank_decision_memory(player: CheckpointPlayer) -> bool:
    """Whether the seat declares the memory ablation; only a literal true enables it."""
    blank = player.config.get("blank_decision_memory", False)
    if not isinstance(blank, bool):
        raise ValueError("blank_decision_memory must be a boolean")
    return blank


def checkpoint_player_spec(player: CheckpointPlayer) -> Mapping[str, object]:
    registration = player.config.get("registration")
    spec = registration.get("player_spec") if isinstance(registration, dict) else None
    return spec if isinstance(spec, dict) else {}


def checkpoint_sampler(player: CheckpointPlayer, forward: ResidentPolicy) -> Sampler:
    """Seat a checkpoint; a `local_update` config makes it a pooled-search seat."""
    spec = checkpoint_player_spec(player)
    blank = blank_decision_memory(player)
    if blank and isinstance(forward.inputs.space, SceneSpace):
        raise ValueError("Scene does not support decision-memory ablation")
    search = None
    if "local_update" in player.config:
        if not forward.active.supports_search:
            raise ValueError(
                "local-update seats require observation-only signed values"
            )
        search = LocalSearchConfig.model_validate(player.config["local_update"])
    return Sampler(
        checkpoint_key=player.checkpoint.key,
        policy=forward,
        deterministic=bool(spec.get("deterministic", False)),
        allow_deck_repetition=bool(spec.get("allow_deck_repetition", False)),
        blank_decision_memory=blank,
        search=search,
    )


def code_seat(player: Player) -> CodeSeat | NativeHeuristic:
    """Seat a code player by name; a retained registration blob still seats one."""
    if not isinstance(player, Code):
        raise TypeError(f"unsupported Manabot player {type(player).__name__}")
    if "registration" in player.config:
        registration = PlayerRegistration.model_validate(player.config["registration"])
        return CodeSeat(lambda seed: build_code_player(registration, seed=seed))
    if player.name == "random":
        return CodeSeat(lambda seed: RandomMatchupPlayer(seed=seed))
    if player.name == "scripted_greedy":
        return CodeSeat(lambda seed: ScriptedGreedyPlayer())
    if player.name != "heuristic":
        raise TypeError(f"Code player {player.name} has no Manabot builder")
    require_heuristic_version(player.config.get("version"))
    return NativeHeuristic(player.config.get("max_actions"))


def seat_kind(player: Player) -> str:
    """The player kind a seat runs, as `OBSERVATION_ONLY_KINDS` names it."""
    if isinstance(player, CheckpointPlayer):
        return "local_update" if "local_update" in player.config else "checkpoint"
    if isinstance(player, Code) and "registration" in player.config:
        return str(player.config["registration"]["player_spec"]["kind"])
    return player.name if isinstance(player, Code) else type(player).__name__


def scalar_players(
    match: EtudeMatch,
    *,
    precision: EvalPrecision = "float32",
    policies: PolicyCache | None = None,
) -> list[GamePlayer]:
    """Verify each checkpoint before loading and keep all seated policies active."""
    if any(
        isinstance(player, CheckpointPlayer) and "local_update" in player.config
        for player in match.players
    ):
        raise ValueError("local-update pairing seats require play_pairings")
    refs = [
        player.checkpoint
        for player in match.players
        if isinstance(player, CheckpointPlayer)
    ]
    if not refs:
        return [code_seat(player) for player in match.players]
    if policies is None:
        policies = policies_for_match(match)
    active = {(policies.read(ref).sha256, precision) for ref in refs}
    seated: list[GamePlayer] = []
    for player in match.players:
        if isinstance(player, CheckpointPlayer):
            ref = player.checkpoint
            forward = policies.forward(ref, precision, active=active)
            seated.append(checkpoint_sampler(player, forward))
        else:
            seated.append(code_seat(player))
    return seated


@lru_cache(maxsize=1)
def pooled_search_source_sha256() -> str:
    search_source = Path(managym.__file__).with_name("search.py")
    return canonical_sha256((arena_source_sha256(), file_sha256(search_source)))


def registration(
    player: CheckpointPlayer,
    *,
    name: str,
    match: MatchConfig,
    content_suite: str,
    role: Literal["anchor", "incumbent", "challenger"],
    precision: EvalPrecision = "float32",
    read: CheckpointReader = read_checkpoint_inputs,
) -> PlayerRegistration:
    """Admit local checkpoint bytes and its world without importing a framework.

    A seat declaring `blank_decision_memory` registers the same bytes as a
    distinct memory-ablation player.
    """
    checkpoint = read(player.checkpoint)
    checkpoint.admit(match, allow_deck_repetition=True)
    runtime = runtime_fingerprints(
        match_config=match, observation_space=checkpoint.space
    )
    player_spec = dict(ETUDE_SAMPLER_SPEC)
    search_semantics = None
    search_seed = None
    blank = blank_decision_memory(player)
    if blank and isinstance(checkpoint.space, SceneSpace):
        raise ValueError("Scene does not support decision-memory ablation")
    if "local_update" in player.config:
        if isinstance(checkpoint.space, SceneSpace):
            raise ValueError("Search does not support Scene checkpoints.")
        config = LocalSearchConfig.model_validate(player.config["local_update"])
        if blank:
            raise ValueError("local-update seats cannot blank decision memory")
        player_spec = {
            "kind": "local_update",
            "config": config.model_dump(),
            "implementation_source_sha256": pooled_search_source_sha256(),
        }
        search_semantics = SearchSemantics(
            root_prior="two-kl-local-update/v1",
            leaf_evaluator="frozen-viewer-policy-signed-value/v1",
        )
        search_seed = "local-policy-seed-times-1000003-plus-call-mod-2pow63/v1"
    elif blank:
        player_spec["blank_decision_memory"] = True
    return PlayerRegistration(
        player_id=name,
        display_name=player.name,
        role=role,
        content_suite=content_suite,
        information_boundary="acting-viewer",
        observation_abi_sha256=runtime["observation_abi_sha256"],
        action_abi_sha256=runtime["action_abi_sha256"],
        matchup_sha256=runtime["matchup_sha256"],
        player_seed_derivation_id="arena-pair-deal-player-v1",
        compute_class_id=etude_compute_class(precision),
        runner_kind="checkpoint",
        player_spec=player_spec,
        search_semantics=search_semantics,
        search_call_seed_derivation_id=search_seed,
        checkpoint_sha256=checkpoint.sha256,
        writer_revision=checkpoint.writer_revision,
        stored_programs=checkpoint.stored_programs,
        checkpoint_bytes=checkpoint.size_bytes,
        parameter_count=checkpoint.parameter_count,
        training_seed=None,
        artifact_id=f"etude/{checkpoint.sha256}",
    )


def etude_registration(
    player: PlayerRegistration, *, precision: EvalPrecision = "float32"
) -> PlayerRegistration:
    """An execution copy naming the Etude sampler, leaving retained bytes alone."""
    if player.runner_kind == "code":
        return player
    return PlayerRegistration.model_validate(
        {
            **player.model_dump(),
            "compute_class_id": etude_compute_class(precision),
            "player_spec": dict(ETUDE_SAMPLER_SPEC),
        }
    )
