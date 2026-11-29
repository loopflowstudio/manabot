from __future__ import annotations

from collections.abc import Mapping, Sequence
from enum import IntEnum
import os
from typing import (
    Any,
    Dict,
    List,
    Literal,
    NotRequired,
    Optional,
    Tuple,
    TypedDict,
    overload,
)

import numpy as np
from typing_extensions import deprecated

from managym.disclosure import DecklistDisclosure, DecklistSampling

from . import format as format
from .decision_group import (
    Choice,
    Decision,
    DecisionAddress,
    DecisionPreview,
)
from .statistics import GameStatistics

NATIVE_ALLOCATOR: Literal["system", "mimalloc"]
ALLOCATION_COUNTING: bool

ManaPayment = Literal["auto", "manual"]
ManaFloats = Literal["off", "usable", "all"]

class ObservationValueLayout(TypedDict):
    kind: Literal[
        "id",
        "reference",
        "category",
        "flag",
        "count",
        "number",
        "mana",
        "rank",
        "position",
        "selector",
        "tagged",
    ]
    scale: NotRequired[int]
    size: NotRequired[int]
    encoding: str
    range: str

class ObservationColumnLayout(ObservationValueLayout):
    index: int

class ObservationArrayLayout(TypedDict):
    axes: list[str]
    shape: list[int | None]
    dtype: Literal["float32", "int32"]
    columns: dict[str, ObservationColumnLayout]
    row_kinds: dict[int, str]
    # Each row kind's name (facts), for readers that look kinds up by name.
    row_kind_names: dict[str, int]
    program_token_kinds: NotRequired[dict[int, int]]
    element: NotRequired[ObservationValueLayout]

class ObservationLayout:
    def __init__(
        self,
        *,
        policy_input_version: int = 11,
        policy_history: bool = False,
        max_cards_per_player: int = 60,
        max_permanents_per_player: int = 40,
        max_stack_objects: int = 32,
        max_actions: int = 512,
        max_focus_objects: int = 2,
        max_events: int = 32,
        max_facts: int = 512,
        max_decision_records: int = 0,
        max_decision_references: int = 0,
        max_decision_reference_details: int = 0,
        max_decision_members: int = 0,
    ) -> None: ...
    @property
    def arrays(self) -> dict[str, ObservationArrayLayout]: ...
    @property
    def csr_fact_divisors(self) -> dict[int, int]: ...
    @property
    def csr_fields(self) -> dict[str, list[tuple[str, str, int]]]: ...
    @property
    def shapes(self) -> dict[str, tuple[int, ...]]: ...
    @property
    def axis_buffers(self) -> dict[str, list[tuple[str, int]]]: ...
    @property
    def object_references(self) -> dict[str, list[tuple[int | None, int]]]:
        """Deprecated; removed with dense observation admission in 0.3.0."""
        ...
    @property
    def dtypes(self) -> dict[str, str]: ...
    def allocate(self, *leading_dims: int) -> dict[str, np.ndarray]: ...
    def axis_extents(
        self, obs: Mapping[str, np.ndarray], *, omit_decision_memory: bool = False
    ) -> dict[str, np.ndarray] | None:
        """Deprecated; use `ObservationBatch` offsets for v11 observations. Removed in 0.3.0.

        Per-item occupied and referenced row extents, or None on a layout mismatch.

        Keep the buffers stable until return. With omit_decision_memory, memory
        arrays may be absent. Present arrays must have their declared shapes.
        """

def observation_layout(
    *,
    policy_history: bool = False,
    turn_state: bool = True,
    legacy: bool = False,
    decision_memory: bool = False,
) -> dict[str, ObservationArrayLayout]:
    """Column names, value encodings and fixed extents of each encoded array.

    Keys match `encode_observation_into` and the vector env buffers; a None extent
    is a caller-selected capacity. `policy_history` selects the public history
    rows of `events` instead of raw events; `turn_state` adds
    `player_turn_state` and `card_turn_state` (inputs v10 and v11); `legacy`
    selects the deprecated v9/v10 object rows (removed in 0.3.0) instead of
    input v11's one-token rows and `stack`. Seats are viewer-relative.
    No game or buffer is created.
    """

class PoolDefinition(TypedDict):
    card_def_id: int
    key: str | None
    scryfall_id: str | None
    registry_name: str
    eligibility: Literal["eligible", "unsupported"]
    reason: str | None

class ContentPool(TypedDict):
    content_digest: str
    definitions: list[PoolDefinition]

def content_pool(name: str) -> ContentPool:
    """The world pool (``"world"``, the only pool): every catalog card and its support."""

class TokenDefinition(TypedDict):
    key: str
    name: str
    power: int | None
    toughness: int | None
    colors: list[str]
    types: list[str]
    supertypes: list[str]
    subtypes: list[str]
    keywords: list[str]
    text_box: str

def token_definitions() -> list[TokenDefinition]:
    """Catalog token keys and their printed characteristics. Colors use W/U/B/R/G."""

class WorldIdentity(TypedDict):
    card_digest: str

def world_identity() -> WorldIdentity:
    """The digest of the installed world's cards."""

def set_cards(sets: Sequence[str]) -> list[PoolDefinition]:
    """World pool rows for cards printed in ``sets``, including reprints."""

def unsupported_cards(names: list[str]) -> list[str]:
    """Distinct names the current world does not support for deck entry."""

class CatalogTokens(TypedDict):
    content_digest: str
    keys: list[str | None]
    registry_names: list[str]
    token_kind: list[int]
    token_value: list[int]
    definition_offsets: list[int]
    program_offsets: list[int]
    definition_program_offsets: list[int]
    definition_program_rows: list[int]
    definition_ref_source_tokens: list[int]
    definition_ref_target_rows: list[int]

LearningCatalog = CatalogTokens  # Deprecated spelling, removed in 0.3.0.

def catalog_tokens() -> CatalogTokens:
    """Printed rules spans for cards, tokens and back faces, indexed by CardDefId.

    Runtime-only program symbols come from ``record_vocabulary()``.
    """

def card_definitions_json() -> str:
    """Every catalog definition as the JSON its catalog tokens serialize."""

def catalog_token_value(name: str) -> int:
    """The catalog's stable token value for a Rust or printed name."""

def catalog_token_renames() -> tuple[
    list[tuple[int, str, str | None]], list[tuple[str, str, str | None]]
]:
    """Historical catalog tokens and record names with their optional successors."""

def record_vocabulary() -> list[tuple[str, str, int, int | None, int | None]]:
    """Every name fact/shared-effect encoders hash and runtime-only program
    tokens, as `(namespace, name, value, token_kind, token_value)`.

    When present, `(token_kind, token_value)` is the learning token shared with
    printed card text or appended for runtime-only program symbols. Namespaces:
    `token`, `name`, `restriction`."""

@deprecated("use catalog_tokens; removed in 0.3.0")
def learning_catalog() -> CatalogTokens: ...
@deprecated("use catalog_token_value; removed in 0.3.0")
def learning_token_value(name: str) -> int: ...
@deprecated("use record_vocabulary; removed in 0.3.0")
def learning_record_names() -> list[tuple[str, str, int, int | None, int | None]]: ...

class PreparedPossibleWorldMaterializer:
    @property
    def viewer(self) -> int: ...
    @property
    def space_identity(self) -> str: ...
    @property
    def support_size(self) -> int: ...
    @property
    def max_batch_size(self) -> int: ...
    @property
    def construction_count(self) -> int: ...
    def diagnostics_json(self) -> str: ...
    def materialize_indexes(
        self,
        world_indexes: List[int],
        seeds: List[int],
        refresh_opponent_commitment: bool = False,
    ) -> List[Env]: ...

class DecisionCapture:
    def to_json(self) -> str: ...

class GameStateEdit:
    @staticmethod
    def create_token(
        key: str, controller: int, *, ready: bool = True, tapped: bool = False
    ) -> GameStateEdit: ...
    @staticmethod
    def move_to_battlefield(
        player: int,
        name: str,
        zone: Literal["library", "hand", "graveyard", "exile"] | None = None,
        *,
        controller: int | None = None,
        ready: bool = True,
        tapped: bool = False,
        attached_to: int | None = None,
    ) -> GameStateEdit: ...
    @staticmethod
    def move_permanent(
        permanent: int,
        to: Literal["graveyard", "exile", "library_bottom"] = "graveyard",
    ) -> GameStateEdit: ...
    @staticmethod
    def set_tapped(permanent: int, tapped: bool) -> GameStateEdit: ...
    @staticmethod
    def set_damage(permanent: int, damage: int) -> GameStateEdit: ...
    @staticmethod
    def set_counters(permanent: int, kind: str, count: int) -> GameStateEdit: ...
    @staticmethod
    def set_life(player: int, life: int) -> GameStateEdit: ...
    def __eq__(self, other: object) -> bool: ...
    def __hash__(self) -> int: ...

class GameSnapshot:
    @property
    def acting_player(self) -> int | None: ...
    @property
    def seed(self) -> int: ...
    @property
    def state_digest(self) -> str: ...
    def restore(self, options: RestoreOptions | None = None) -> Env: ...
    def metadata(self) -> SnapshotMetadata: ...
    def to_replay_json(self) -> str: ...
    @staticmethod
    def from_replay_json(raw: str) -> GameSnapshot: ...

class RestoreOptions:
    @property
    def forced_first_action(self) -> int | None: ...
    def __init__(self) -> None: ...
    @staticmethod
    def exact(
        *,
        reseed: int | None = None,
        enable_decision_memory: bool | None = None,
        forced_first_action: int | None = None,
        game_state_edits: Sequence[GameStateEdit] | None = None,
    ) -> RestoreOptions: ...
    @staticmethod
    def shuffle_libraries(
        seed: int,
        *,
        enable_decision_memory: bool | None = None,
        forced_first_action: int | None = None,
        game_state_edits: Sequence[GameStateEdit] | None = None,
    ) -> RestoreOptions: ...
    @staticmethod
    def determinize(
        viewer: int,
        seed: int,
        *,
        enable_decision_memory: bool | None = None,
        forced_first_action: int | None = None,
        game_state_edits: Sequence[GameStateEdit] | None = None,
    ) -> RestoreOptions: ...

class SnapshotMetadata:
    @property
    def turn(self) -> int: ...
    @property
    def phase(self) -> PhaseEnum: ...
    @property
    def life(self) -> list[int]: ...
    @property
    def board_counts(self) -> list[int]: ...
    @property
    def stack_len(self) -> int: ...
    @property
    def action_count(self) -> int: ...
    @property
    def action_kind(self) -> ActionSpaceEnum | None: ...
    @property
    def acting_player(self) -> int | None: ...
    @property
    def terminal(self) -> bool: ...
    @property
    def active_card_defs(self) -> list[int]: ...

class Env:
    def snapshot(self) -> GameSnapshot: ...
    def edit_game_state(self, edits: Sequence[GameStateEdit]) -> Observation: ...
    def __init__(
        self,
        seed: int = 0,
        skip_trivial: bool = True,
        enable_profiler: bool = False,
        enable_behavior_tracking: bool = False,
        *,
        decision_memory_include_own: bool = False,
        decision_memory: bool = False,
        player_policies: tuple[str, str] | None = None,
    ) -> None: ...
    def reset(
        self, player_configs: GameSetup | list[PlayerConfig]
    ) -> Tuple[Observation, Dict[str, Any]]: ...
    def enable_statistics(self) -> None: ...
    def statistics(self) -> GameStatistics | None: ...
    def take_statistics(self) -> list[GameStatistics]: ...
    def enable_profiler(self) -> None: ...
    def enable_exposure_capture(self) -> None: ...
    def enable_card_capture(self) -> None: ...
    def card_capture_json(self) -> str: ...
    def enable_choice_capture(self) -> None: ...
    def committed_choices(self) -> list[tuple[int, int]]: ...
    def set_seed(self, seed: int) -> None: ...
    def step(
        self, action: int | None = None
    ) -> Tuple[Observation, float, bool, bool, Dict[str, Any]]: ...
    def decision_surface(self) -> DecisionSurface: ...
    @deprecated("use Env.decision / Env.preview / Env.submit; removed in 0.3.0")
    def compound_offers(self) -> DecisionSurface: ...
    @deprecated("use Env.decision / Env.preview / Env.submit; removed in 0.3.0")
    def compound_commands_json(
        self, offers: DecisionSurface, submission_json: str
    ) -> str: ...
    @deprecated("use Env.decision / Env.preview / Env.submit; removed in 0.3.0")
    def structured_offers(self) -> DecisionSurface: ...
    @deprecated("use Env.decision_surface or Env.decision; removed in 0.3.0")
    def structured_search_offers(self) -> DecisionSurface: ...
    def search_context_json(self, include_witness: bool = True) -> str: ...
    def search_witness_json(self) -> str: ...
    @deprecated("use Env.decision / Env.preview / Env.submit; removed in 0.3.0")
    def step_structured(
        self, offers: DecisionSurface, submission_json: str
    ) -> Tuple[Observation, float, bool, bool, Dict[str, Any], int]: ...
    @deprecated("use Env.submit; removed in 0.3.0")
    def step_legacy_submission(
        self, offers: DecisionSurface, submission_json: str
    ) -> Tuple[Observation, float, bool, bool, Dict[str, Any], int]: ...
    # Read-only automatic payment plan (managym.payment).
    def payment_preview_json(
        self, viewer: int, revision: int, fingerprint: str, action_index: int
    ) -> str: ...
    @deprecated("use Env.preview; removed in 0.3.0")
    def combat_preview_json(
        self, viewer: int, revision: int, fingerprint: str, plan_json: str
    ) -> str: ...
    # Unified interactive decision surface over sequential Actions (managym.decision_group).
    def decision(self, viewer: int | None = None) -> Decision | None: ...
    def preview(
        self, choice: Choice, *, at: DecisionAddress | None = None
    ) -> DecisionPreview: ...
    def submit(
        self, choice: Choice, *, at: DecisionAddress | None = None
    ) -> Tuple[Observation, float, bool, bool, Dict[str, Any]]: ...
    # Shared semantic decision contract (managym.decision). JSON mirrors of
    # DecisionFrame / composite Observation / {receipt, observation}.
    def semantic_decision_frame_json(self) -> str: ...
    def player_controls_json(self) -> str: ...
    def public_schedule_json(self) -> str: ...
    def permanent_details_json(self, viewer: int) -> str: ...
    def decision_context_json(self, viewer: int) -> str: ...
    def decision_offer_subjects_json(self, viewer: int) -> str: ...
    def enable_presentation(self) -> None: ...
    def presentation_facts_json(self, viewer: int) -> str: ...
    def take_presentation_positions(self) -> list[Env]: ...
    def presentation_subjects_json(self) -> str: ...
    def semantic_observation_json(self, viewer: int) -> str: ...
    def semantic_viewer_state_hash(self, viewer: int) -> str: ...
    def capture_decision(
        self, viewer: int, history_capacity: int = 0
    ) -> DecisionCapture: ...
    def execute_captured_command_json(
        self, capture: DecisionCapture, command_json: str
    ) -> str: ...
    def hand_snapshot(self, player: int) -> HandSnapshot:
        """Detached authoritative hand contents for a native seat; requires reset."""
    def observation_for_player(self, player_index: int) -> Observation: ...
    def execute_semantic_command_json(self, command_json: str) -> str: ...
    def known_decklist(self, viewer: int) -> KnownDecklist:
        """Return the opponent deck facts proven to this viewer at the current position."""
    def hypothesize_decklist(self, known: KnownDecklist, deck: Deck, seed: int) -> Env:
        """Deal an isolated branch from the viewer's proposed opponent deck."""
    def hidden_hand_constraints_json(self, viewer: int) -> str: ...
    def rollout_pool(
        self, worlds: int, rollouts: int, seed: int, max_steps: int = 2000
    ) -> RolloutPool: ...
    def possible_world_space_json(self, viewer: int) -> str: ...
    def prepare_possible_world_materializer(
        self,
        viewer: int,
        expected_space_identity: str,
        max_batch_size: int,
    ) -> PreparedPossibleWorldMaterializer: ...
    def possible_world_support_json(
        self, viewer: int, space_identity: str, query_json: str
    ) -> str: ...
    def possible_world_space_construction_count(self) -> int: ...
    def materialize_sampled_hand(
        self,
        viewer: int,
        constraints_json: str,
        hand: dict[str, int],
        seed: int,
    ) -> Env: ...
    def materialize_possible_world(
        self,
        viewer: int,
        space_identity: str,
        world_index: int,
        seed: int,
        refresh_opponent_commitment: bool = False,
    ) -> "Env": ...
    def state_digest(self) -> str: ...
    def info(self) -> Dict[str, Any]: ...
    def content_pack_manifest(self) -> Dict[str, Any]: ...
    def skip_trivial_count(self) -> int: ...
    def export_profile_baseline(self) -> str: ...
    def compare_profile(self, baseline: str) -> str: ...
    def clone_env(self) -> "Env": ...
    def current_agent_index(self) -> Optional[int]: ...
    def is_game_over(self) -> bool: ...
    def winner_index(self) -> Optional[int]: ...
    def action_count(self) -> int: ...
    # Scenario / state-injection helpers — test & measurement harnesses only
    # (manabot/verify/competency.py). Bypass the rules engine: no events,
    # no triggers, no costs. Inject at a priority decision, then call
    # scenario_refresh() once.
    def scenario_naming_vocabulary(self) -> list[NameCandidate]:
        """Republish a pending name decision with the checked-in test vocabulary."""
        ...
    def scenario_set_life(self, player: int, life: int) -> None: ...
    def scenario_clear_hand(self, player: int) -> None: ...
    def scenario_force_card_in_hand(self, player: int, name: str) -> None: ...
    def scenario_force_battlefield(
        self, player: int, name: str, ready: bool = True
    ) -> int: ...
    def scenario_refresh(self) -> Observation: ...
    def determinize(self, seed: int, perspective: Optional[int] = None) -> None: ...
    def random_playout(self, seed: int, max_steps: int = 2000) -> Optional[int]: ...
    def reseed_rollout(self, seed: int) -> None: ...
    def random_action_index(self) -> int: ...
    def flat_mc_scores(
        self, worlds: int, rollouts: int, seed: int, max_steps: int = 2000
    ) -> Tuple[List[float], int, int]: ...
    def flat_mc_scores_for_worlds(
        self,
        viewer: int,
        space_identity: str,
        world_indexes: List[int],
        world_seeds: List[int],
        rollouts: int,
        max_steps: int = 2000,
    ) -> Tuple[List[float], int, int]: ...
    def decision_memory_counts(self) -> list[list[int]]:
        """Record/detail/reference/member counts for each viewer, transport only."""
        ...
    def encode_observation(
        self,
        obs: Observation,
        max_facts: int | None = None,
    ) -> Dict[str, np.ndarray]:
        """Deprecated: arrays at native default capacities; removal in 0.3.0."""
    def encode_observation_into(
        self,
        obs: Observation,
        out: Dict[str, np.ndarray],
        action_overflow: str = "error",
    ) -> None:
        """Deprecated alias of `managym.encode_observation_into`; removal in 0.3.0."""

class DecisionSurface:
    def projection_json(self) -> str: ...

@deprecated("use DecisionSurface; removed in 0.3.0")
class StructuredOfferSet(DecisionSurface): ...

class SelectedBranchRuntime:
    def __init__(self, match_id: str, audit: bool = False) -> None: ...
    @property
    def driver_id(self) -> str: ...
    def fork_exact(self, source: Env, site: str) -> Env: ...
    def determinize(self, branch: Env, seed: int, perspective: int) -> None: ...
    def reseed_rollout(self, branch: Env, seed: int) -> None: ...
    def sample_policy_index(self, branch: Env) -> int: ...
    def apply_policy_choice(
        self,
        branch: Env,
        site: str,
        policy_index: int,
        preconditions_json: Optional[str] = None,
    ) -> Tuple[Observation, float, bool, bool, Dict[str, Any], str]: ...
    def record_leaf_playout(self, hit_cap: bool = False) -> None: ...
    def snapshot_json(self) -> str: ...

class HandSnapshot:
    """Privileged, detached hand counts at one native seat's game/revision boundary."""

    @property
    def player(self) -> int: ...
    @property
    def game_id(self) -> int: ...
    @property
    def seed(self) -> int: ...
    @property
    def revision(self) -> int: ...
    @property
    def cards(self) -> dict[str, int]: ...

class ObservationRead:
    """Identity of a viewer-safe encoded row at one native seat's read boundary."""

    @property
    def slot(self) -> int: ...
    @property
    def player(self) -> int: ...
    @property
    def game_id(self) -> int: ...
    @property
    def seed(self) -> int: ...
    @property
    def revision(self) -> int: ...

class RolloutPool:
    @property
    def num_slots(self) -> int: ...
    @property
    def num_actions(self) -> int: ...
    @property
    def active_count(self) -> int: ...
    @property
    def hero_index(self) -> int: ...
    def acting_players(self) -> list[int]: ...
    def root_actions(self) -> list[int]: ...
    def set_observation_layout(
        self, layout: ObservationLayout, action_overflow: str = "error"
    ) -> None: ...
    def encode_active_batch(self) -> tuple[list[int], ObservationBatch]: ...
    def step_active_batch(
        self, actions: Sequence[int]
    ) -> tuple[list[int], ObservationBatch]: ...
    def set_buffers(
        self,
        buffers: dict[str, np.ndarray],
        capacity: int,
        *,
        layout: ObservationLayout | None = None,
    ) -> None:
        """Deprecated; use `set_observation_layout` with `encode_active_batch`/`step_active_batch`. Removed in 0.3.0."""
        ...
    def encode_active(self) -> list[int]: ...
    def step_active(self, actions: Sequence[int]) -> list[int]: ...
    def finish_random(self) -> int: ...
    def scores(self) -> tuple[list[float], int, int]: ...

class ObservationBatch:
    """Immutable v11 values and native-endian int32 offsets, grouped by observation."""
    @property
    def layout(self) -> ObservationLayout: ...
    @property
    def batch_size(self) -> int: ...
    @property
    def action_counts(self) -> list[int]: ...
    def gather(
        self, rows: Sequence[tuple[ObservationBatch, int]]
    ) -> ObservationBatch: ...
    def blank_decision_memory(self) -> ObservationBatch: ...
    def tables(self) -> dict[str, tuple[bool, bytes, bytes]]:
        """Seat grouping, offsets and live values for each table. Masks derive from spans."""
        ...

class SlotLoad:
    @property
    def slot(self) -> int: ...
    @property
    def uses_slot_setup(self) -> bool: ...
    def with_slot(self, slot: int) -> SlotLoad: ...
    @property
    def branch_root(self) -> tuple[GameSnapshot, RestoreOptions] | None: ...
    @staticmethod
    def fresh(
        slot: int,
        player_configs: GameSetup | list[PlayerConfig] | None = None,
        *,
        seed: int | None = None,
        player_policies: tuple[str, str] | None = None,
    ) -> SlotLoad: ...
    @staticmethod
    def snapshot(
        slot: int, snapshot: GameSnapshot, options: RestoreOptions | None = None
    ) -> SlotLoad: ...

class SlotLoadResult:
    def with_slot(self, slot: int) -> SlotLoadResult: ...
    @property
    def slot(self) -> int: ...
    @property
    def generation(self) -> int: ...
    @property
    def seed(self) -> int: ...
    @property
    def acting_player(self) -> int | None: ...
    @property
    def terminal(self) -> bool: ...
    @property
    def source_digest(self) -> str | None: ...

class VectorEnv:
    def enable_statistics(self) -> None: ...
    def statistics(self) -> list[GameStatistics | None]: ...
    def take_statistics(self) -> list[GameStatistics]: ...
    def __init__(
        self,
        num_envs: int,
        seed: int = 0,
        skip_trivial: bool = True,
        opponent_policy: Literal["none", "random", "heuristic"] | None = None,
        seed_stride: int | None = None,
        *,
        decision_memory_include_own: bool = False,
        decision_memory: bool = False,
        decision_events: bool = False,
        player_policies: tuple[str, str] | None = None,
    ) -> None: ...
    def reset_all(
        self, player_configs: GameSetup | list[PlayerConfig]
    ) -> List[Tuple[Observation, Dict[str, Any]]]: ...
    def step(
        self, actions: List[int]
    ) -> List[Tuple[Observation, float, bool, bool, Dict[str, Any]]]: ...
    def step_observation_batch(
        self,
        actions: Sequence[int],
        layout: ObservationLayout,
        action_overflow: str = "error",
    ) -> tuple[ObservationBatch, list[float], list[bool], list[bool]]: ...
    def set_observation_layout(
        self,
        state: dict[str, np.ndarray],
        layout: ObservationLayout,
        action_overflow: str = "error",
    ) -> None: ...
    def observation_rows(self) -> list[tuple[ObservationBatch, int]]: ...
    def observations_for_players(
        self, players: Sequence[int | None]
    ) -> tuple[list[ObservationRead], ObservationBatch]: ...
    def set_buffers(
        self,
        buffers: Dict[str, np.ndarray],
        action_overflow: str = "error",
        *,
        layout: ObservationLayout | None = None,
    ) -> None:
        """Deprecated; use `set_observation_layout` for v11 observations. Removed in 0.3.0."""
        ...
    def scenario_naming_vocabulary_into_buffers(self) -> None: ...
    def reset_all_into_buffers(
        self, player_configs: GameSetup | list[PlayerConfig]
    ) -> None: ...
    def reset_each_into_buffers(
        self,
        player_configs: list[GameSetup | list[PlayerConfig]],
        *,
        seeds: list[int] | None = None,
        player_policies: list[tuple[str, str]] | None = None,
        isolated: bool = False,
    ) -> None:
        """Deal each setup at its supplied seed, or at the stream's next seed."""
        ...
    def step_into_buffers(
        self, actions: list[int], active: list[bool] | None = None
    ) -> None: ...
    def step_isolated_into_buffers(
        self, actions: list[int], active: list[bool], recover_capacity: bool = False
    ) -> None: ...
    def buffered_call_timings(self) -> tuple[float, float]:
        """Cumulative (stepping_seconds, encoding_seconds) of buffered calls."""
    def semantic_decision_frames_json(
        self, active: list[bool] | None = None
    ) -> list[str | None]: ...
    def record_games(self, active: list[bool]) -> None: ...
    def state_digests(self, active: list[bool] | None = None) -> list[str | None]: ...
    def decision_observations(self, active: list[bool]) -> list[Observation | None]:
        """Detached chooser views. Opt into last-step events with decision_events."""
    def next_fresh_seeds(self) -> list[int]: ...
    def snapshot_slots(self, mask: Sequence[bool]) -> list[GameSnapshot | None]: ...
    def slot_metadata(self, mask: Sequence[bool]) -> list[SnapshotMetadata | None]: ...
    @staticmethod
    def _load_shard_buffers(
        batches: Sequence[tuple[VectorEnv, Sequence[SlotLoad]]],
        *,
        isolated: bool = False,
    ) -> list[list[SlotLoadResult]]: ...
    def load_slots_into_buffers(
        self, requests: Sequence[SlotLoad], *, isolated: bool = False
    ) -> list[SlotLoadResult]: ...
    def current_player_policies(self) -> list[tuple[str, str]]: ...
    def current_game_seeds(self) -> list[int]: ...
    def decision_memory_cursors(self) -> list[list[list[int]]]:
        """Per-viewer record/detail/reference/member counts and tail revision."""
        ...

    def decision_memory_counts(self) -> list[list[list[int]]]:
        """Per-stream, per-viewer counts; generations authorize prefix reuse."""
        ...
    def current_game_generations(self) -> list[int]:
        """Opaque process-local game identities; every reset or replacement changes them."""
    def write_observations_for_players(
        self,
        players: Sequence[int | None],
        buffers: dict[str, np.ndarray],
        action_overflow: Literal["error", "first-legal"] = "error",
        *,
        layout: ObservationLayout,
    ) -> list[ObservationRead]:
        """Write selected fixed-seat views in slot order; discard all output rows after an error."""
    def hand_snapshots(self, players: list[int]) -> list[HandSnapshot]:
        """Read one native seat per slot, including hands in parked terminal games."""
    def current_action_summaries(self) -> list[tuple[int, str]]: ...
    def set_uniform_roster(self, roster: Sequence[PlayerConfig]) -> None: ...
    def set_training_decks(
        self, decks: Sequence[PlayerConfig], distinct: bool = True
    ) -> None: ...
    def current_player_configs(self) -> list[GameSetup]:
        """Current games with resolved open/closed disclosure, never mixed."""
    def current_matchup_indices(self) -> list[tuple[int, int]]: ...
    def current_agent_indices(self) -> list[int]: ...
    def reset_seeds_into_buffers(self, seeds: list[int]) -> None: ...
    def skip_trivial_counts(self) -> List[int]: ...
    def get_last_info(self) -> List[Dict[str, Any]]: ...
    def enable_profiler(self) -> None: ...
    def enable_exposure_capture(self) -> None: ...
    def take_exposure(self) -> list[list[str]]: ...
    def current_exposure(self, active: Sequence[bool] | None = None) -> list[str]: ...

class PlayerConfig:
    """A seat's setup; ``decklist``/``sideboard`` read ``deck`` under receipt names."""

    def __init__(
        self,
        name: str,
        decklist: Dict[str, int],
        sideboard: Optional[Dict[str, int]] = None,
        world: str | None = None,
        disclosure: DecklistDisclosure | None = None,
    ) -> None: ...
    name: str
    world: str | None
    """``WORLD_SETUP`` submits the deck to the world (reset admits it); ``None``
    runs it as given. Any other value raises: content packs are retired."""
    # Deprecated per-seat hint, removed in 0.3.0; use GameSetup.decklists.
    disclosure: DecklistDisclosure
    @property
    def deck(self) -> Deck: ...
    @property
    def decklist(self) -> Dict[str, int]: ...
    @property
    def sideboard(self) -> Dict[str, int]: ...

class Deck:
    """Main-deck and sideboard counts; identity derives from this content alone.

    Validates as a Pydantic field and serializes as ``{"decklist", "sideboard"}``.
    """

    def __init__(
        self, main: dict[str, int], sideboard: dict[str, int] | None = None
    ) -> None: ...
    @property
    def main(self) -> dict[str, int]: ...
    @property
    def sideboard(self) -> dict[str, int]: ...
    @property
    def identity(self) -> str: ...
    def player(self) -> PlayerConfig:
        """A seat named by the deck's identity, submitted to the world (``WORLD_SETUP``)."""
    def to_dict(self) -> dict[str, Any]: ...
    @staticmethod
    def from_dict(value: Any) -> Deck: ...
    def __hash__(self) -> int: ...

class KnownDecklist:
    """Proven opponent deck counts bound to one viewer and observation."""

    @property
    def viewer(self) -> int: ...
    @property
    def opponent(self) -> int: ...
    @property
    def main_size(self) -> int: ...
    @property
    def sideboard_size(self) -> int: ...
    @property
    def known_main(self) -> dict[str, int]: ...
    @property
    def known_sideboard(self) -> dict[str, int]: ...
    @property
    def complete(self) -> bool: ...
    def to_dict(self) -> dict[str, Any]: ...
    @staticmethod
    def from_dict(value: Any) -> KnownDecklist: ...

class DeckIssue:
    @property
    def line(self) -> int | None: ...
    @property
    def section(self) -> Literal["main", "sideboard"] | None: ...
    @property
    def card_name(self) -> str | None: ...
    @property
    def code(self) -> str: ...
    @property
    def message(self) -> str: ...
    def to_dict(self) -> dict[str, Any]: ...

class DeckEntry:
    @property
    def line(self) -> int: ...
    @property
    def section(self) -> Literal["main", "sideboard"]: ...
    @property
    def count(self) -> int: ...
    @property
    def name(self) -> str: ...
    @property
    def card_def_id(self) -> int | None: ...
    @property
    def key(self) -> str | None: ...
    def to_dict(self) -> dict[str, Any]: ...

class Decklist:
    """One counted-lines-v1 document: exact source, filename, entries and issues.

    Construction parses; names resolve when the decklist is admitted.
    """

    def __init__(self, source: str, filename: str = "deck.txt") -> None: ...
    @staticmethod
    def read(path: str | os.PathLike[str], filename: str | None = None) -> Decklist:
        """Bounded UTF-8 read keeping BOM/newline bytes; ``ValueError`` on bad files."""
    @property
    def dialect(self) -> str: ...
    @property
    def source(self) -> str: ...
    @property
    def filename(self) -> str: ...
    @property
    def entries(self) -> list[DeckEntry]: ...
    @property
    def issues(self) -> list[DeckIssue]: ...
    def validate_deck(self, deck: Deck) -> None:
        """Raise ``ValueError`` unless this source re-admits to exactly ``deck``
        in the installed world."""
    def to_dict(self) -> dict[str, Any]: ...
    @staticmethod
    def from_dict(value: Any) -> Decklist: ...

class DeckImport:
    @property
    def decklist(self) -> Decklist: ...
    @property
    def deck(self) -> Deck: ...
    def to_dict(self) -> dict[str, Any]: ...

class DeckImportError(ValueError):
    decklists: dict[str, Decklist]

MAX_DECKLIST_BYTES: int
DEVELOPMENT_RULESET: str
# `PlayerConfig.world` value that submits a deck to the installed world.
WORLD_SETUP: str

def admit_decklists(decklists: list[tuple[str, Decklist]]) -> list[DeckImport]:
    """Admit every decklist against the installed world or raise
    ``DeckImportError`` keyed by label."""

def check_decks(decks: list[Deck]) -> list[list[DeckIssue]]:
    """Each deck's construction and eligibility issues in the installed world, in
    order; an empty list admits. Allocates no game; game creation admits again."""

def authored_deck_setup(setup: str, deck_key: str) -> PlayerConfig:
    """One authored deck as a fixed setup; ``setup`` is a preset or its ``pack_key``."""

def authored_deck_keys(setup: str) -> list[str]:
    """The deck keys of an authored setup, named by preset or ``pack_key``."""

class ZoneEnum(IntEnum):
    LIBRARY = 0
    HAND = 1
    BATTLEFIELD = 2
    GRAVEYARD = 3
    STACK = 4
    EXILE = 5
    COMMAND = 6

class PhaseEnum(IntEnum):
    BEGINNING = 0
    PRECOMBAT_MAIN = 1
    COMBAT = 2
    POSTCOMBAT_MAIN = 3
    ENDING = 4

class StepEnum(IntEnum):
    BEGINNING_UNTAP = 0
    BEGINNING_UPKEEP = 1
    BEGINNING_DRAW = 2
    PRECOMBAT_MAIN_STEP = 3
    COMBAT_BEGIN = 4
    COMBAT_DECLARE_ATTACKERS = 5
    COMBAT_DECLARE_BLOCKERS = 6
    COMBAT_DAMAGE = 7
    COMBAT_END = 8
    POSTCOMBAT_MAIN_STEP = 9
    ENDING_END = 10
    ENDING_CLEANUP = 11
    # Appended as 12 to preserve Observation JSON discriminants; reorder before COMBAT_DAMAGE in 0.3.0.
    COMBAT_FIRST_STRIKE_DAMAGE = 12

class ActionEnum(IntEnum):
    PRIORITY_PLAY_LAND = 0
    PRIORITY_CAST_SPELL = 1
    PRIORITY_PASS_PRIORITY = 2
    DECLARE_ATTACKER = 3
    DECLARE_BLOCKER = 4
    CHOOSE_TARGET = 5
    PRIORITY_ACTIVATE_ABILITY = 6
    SCRY_KEEP = 7
    SCRY_BOTTOM = 8
    SELECT_CARD = 9
    DECLINE_CHOICE = 10
    PAY_COST = 11
    CHOOSE_MODE = 12
    TAP_FOR_COST = 13
    LEARN_TAKE_LESSON = 14
    LEARN_DISCARD = 15
    CHOOSE_TRIGGER = 16

class ActionSpaceEnum(IntEnum):
    GAME_OVER = 0
    PRIORITY = 1
    DECLARE_ATTACKER = 2
    DECLARE_BLOCKER = 3
    CHOOSE_TARGET = 4
    SCRY = 5
    LOOK_AND_SELECT = 6
    PAY_OR_NOT = 7
    MODAL = 8
    LEARN = 9
    WATERBEND = 10
    DISCARD = 11
    LEGEND_RULE = 12
    ORDER_TRIGGERS = 13

class StackObjectKindEnum(IntEnum):
    SPELL = 0
    ACTIVATED_ABILITY = 1
    TRIGGERED_ABILITY = 2

class StackTargetKindEnum(IntEnum):
    PLAYER = 0
    PERMANENT = 1
    STACK_OBJECT = 2
    CARD = 3

class EventTypeEnum(IntEnum):
    CARD_MOVED = 0
    DAMAGE_DEALT = 1
    LIFE_CHANGED = 2
    SPELL_CAST = 3
    SPELL_RESOLVED = 4
    SPELL_COUNTERED = 5
    ABILITY_TRIGGERED = 6
    COMBAT_ATTACKERS_DECLARED = 7
    BLOCKERS_DECLARED = 8
    COMBAT_DAMAGE_DEALT = 9
    PERMANENTS_DIED = 10
    TURN_STARTED = 11
    CARD_REVEALED = 12
    ABILITY_COUNTERED = 13

class EventEntityKindEnum(IntEnum):
    NONE = 0
    CARD = 1
    PERMANENT = 2
    PLAYER = 3
    OBJECT = 4
    DEFINITION = 5

class ManaCost:
    hybrid: List[tuple[int, int]]
    cost: List[int]
    mana_value: int
    # Number of {X} symbols; mana_value counts none of them (CR 202.3e).
    x: int

class CardTypes:
    is_castable: bool
    is_permanent: bool
    is_non_land_permanent: bool
    is_non_creature_permanent: bool
    is_spell: bool
    is_creature: bool
    is_land: bool
    is_planeswalker: bool
    is_enchantment: bool
    is_artifact: bool
    is_kindred: bool
    is_battle: bool

class Keywords:
    flying: bool
    reach: bool
    haste: bool
    flash: bool
    vigilance: bool
    trample: bool
    first_strike: bool
    double_strike: bool
    deathtouch: bool
    lifelink: bool
    defender: bool
    menace: bool
    hexproof: bool
    indestructible: bool
    changeling: bool

class Player:
    player_index: int
    id: int
    is_active: bool
    is_agent: bool
    life: int
    zone_counts: List[int]
    graveyard_lessons: int
    known_hand: Dict[int, int]
    known_library: Dict[int, int]
    # Decklist counts by definition id; None when the viewer's opponent has a
    # closed decklist. Unseen counts the library, plus an opponent's hand and
    # face-down foretold cards; remaining counts sideboard copies outside the game.
    main_counts: Optional[Dict[int, int]]
    unseen_counts: Optional[Dict[int, int]]
    sideboard_counts: Optional[Dict[int, int]]
    remaining_sideboard_counts: Optional[Dict[int, int]]
    keeps_red_mana: bool
    counters: dict[str, int]
    hexproof: bool
    no_maximum_hand_size: bool
    # What this player has done this turn.
    turn_history: PlayerTurnHistory
    # Spells this player cast this turn.
    spells_cast: int
    # Extra turns this player will take after this one (CR 500.7).
    extra_turns: int
    # Additional combat phases still to come this turn (active player only).
    additional_combats: int
    combat_mana: int
    mana: tuple[int, int, int, int, int, int]
    lesson_mana: tuple[int, int, int, int, int, int]
    restricted_mana: List[RestrictedMana]
    pooled_mana_classes: list[PooledManaClass]
    spent_graveyard_types: list[tuple[int, str]]
    hand_only_until: Optional[int]
    # Continuous effects on this player, in timestamp order.
    effects: list[ContinuousEffect]

class PlayerTurnHistory:
    """What one player has done this turn."""

    attacked: bool
    permanents_sacrificed: int
    land_entered: bool
    cards_drawn: int
    # Bending kinds done this turn: bits water 1, earth 2, fire 4, air 8.
    bent: int
    # Life lost this turn (CR 119.3).
    life_gains: int
    mana_spent_casting: int
    life_gained: int
    creatures_died: int
    permanents_left: int
    nonland_permanents_left: int
    warped_this_turn: bool
    loyalty_abilities_activated: int
    life_lost: int

class RestrictedMana:
    spells: List[str]
    abilities: List[str]
    # Spendable on anything but casting nonartifact spells (Powerstone).
    except_nonartifact_spells: bool
    mana: tuple[int, int, int, int, int, int]

class PooledManaClass:
    """One pooled class with a spend effect or non-step expiry."""

    combat: bool
    expiry: str
    restriction: str | None
    effect: str | None
    mana: tuple[int, int, int, int, int, int]
    program: list[tuple[int, int]]

class CastPermission:
    player_id: int
    cost: Optional[ManaCost]
    this_turn: bool
    through_next_turn: bool
    own_turn_only: bool
    after_turn: Optional[int]
    source_permanent_id: Optional[int]
    flash: bool
    any_mana: bool
    waterbend: bool
    foretold: bool
    flashback: bool
    follows_source_controller: bool
    on_adventure: bool
    prepared: bool
    face_down: bool
    # "You may play": a land face may be played; otherwise only spells are cast.
    play_lands: bool
    condition: Optional[str]

class ObservationCharacteristics:
    """Viewer-safe characteristics. P/T and keywords are effective on the battlefield.

    Rules text and mana cost describe the definition; this is not the full
    layered rules view. Values are read-only snapshots of the native record.
    """

    name: str
    text_box: str
    power: int
    toughness: int
    printed_loyalty: int | None
    is_legendary: bool
    is_ally: bool
    is_lesson: bool
    ward_cost: int
    ward_life: int
    ward_program: list[tuple[int, int]]
    kicker_cost: int
    card_types: CardTypes
    keywords: Keywords
    mana_cost: ManaCost

class Card:
    """A visible card outside the battlefield and stack.

    Flat characteristic accessors are deprecated aliases, removed in 0.3.0.
    """

    characteristics: ObservationCharacteristics

    zone: ZoneEnum
    owner_id: int
    id: int
    registry_key: int
    name: str
    text_box: str
    power: int
    toughness: int
    is_token: bool
    is_legendary: bool
    is_ally: bool
    is_lesson: bool
    ward_cost: int
    kicker_cost: int
    card_types: CardTypes
    keywords: Keywords
    mana_cost: ManaCost
    face_down: bool
    cast_permissions: list[CastPermission]
    cast_permission: Optional[CastPermission]
    x: Optional[int]
    # A graveyard card put there from the battlefield this turn (input v10).
    from_battlefield_this_turn: bool
    # A graveyard card put there from any zone this turn (input v11).
    put_into_graveyard_this_turn: bool
    # Counters on the card off the battlefield ("with a stash counter on it").
    counters: dict[str, int]

class SideboardCard:
    candidate_id: int
    owner_id: int
    registry_key: int
    name: str

class ContinuousEffect:
    """One continuous-effect record on a player or permanent (CR 611, 613)."""

    program: list[tuple[int, int]]
    description: str | None

    # Modification variant: ModifyPt, SetBasePt, AddKeywords, AddSubtypes,
    # BecomeCreature, Nonlegendary, LoseAllAbilities, Firebending,
    # CantBeBlocked, CantBlock, ExileIfWouldDie, KeepUnspentMana or
    # NoMaximumHandSize.
    modification: str
    power: int | None
    toughness: int | None
    amount: int | None
    keywords: list[str]
    subtypes: list[str]
    color: str | None
    # EndOfTurn or Indefinite.
    duration: str
    source_registry_key: int | None
    # The source's printed name (public: the spell or ability resolved).
    source_name: str | None
    timestamp: int

class EffectObject:
    object_id: int | None
    incarnation: int | None

class EffectMembership:
    target: EffectObject
    order: int

class SharedEffect:
    effect: ContinuousEffect
    controller_id: int
    source: EffectObject | None
    members: list[EffectMembership]

class CopyEffect:
    """The copy effect that made a permanent a copy (CR 707.2)."""

    # The printed definition at the root of the copy chain, and its name.
    registry_key: int
    name: str
    # Exceptions in its copiable values (CR 707.9b), in application order.
    exceptions: list[ContinuousEffect]

class Permanent:
    @property
    def mana_value(self) -> int: ...
    characteristics: ObservationCharacteristics
    # Underlying object identity; live/normalized observations always have it.
    object_id: int | None
    owner_id: int
    is_token: bool
    colors: list[str] | None
    keyword_counter_timestamps: dict[str, int]
    transforms: int
    id: int
    registry_key: int
    controller_id: int
    tapped: bool
    damage: int
    is_summoning_sick: bool
    plus1_counters: int
    cant_be_blocked_this_turn: bool
    # Derived characteristic aliases warn; removed in 0.3.0.
    power: int
    toughness: int
    is_animated: bool
    has_exile_link: bool
    exile_if_dies_this_turn: bool
    attacking: bool
    blocked: bool
    entry_controller_id: int | None
    first_strike_participant: bool
    exhausted_abilities: int
    attacked_permanent: int | None
    loyalty_activated_this_turn: bool
    once_each_turn_used: int
    granted_firebending: int
    chosen: str | None
    temp_subtypes: List[str]
    # Effective keywords (printed + until-EOT grants).
    keywords: Keywords
    # Counters other than +1/+1 by kind (stun, fire, double_strike, quest, finality, conqueror, lore, minus_one_minus_one, age, ice, ...).
    counters: dict[str, int]
    # Permanent id this Aura or Equipment is attached to.
    attached_to: int | None
    # Name and creature types set by an effect; None while printed ones apply.
    name: str | None
    creature_types: List[str] | None
    is_granted_land: bool
    blocking: int | None
    hexproof_from: list[str]
    protection_from: list[str]
    abilities_lost: bool
    # Face down (CR 708.2); a face-up copy of a manifest is nameless, not face down.
    face_down: bool
    combat_damage_to_players: list[int]
    damaged_permanents: list[int]
    ability_resolutions: list[tuple[int, int]]
    used_abilities: list[int]
    entered_this_turn: bool
    attacked_this_turn: bool
    dealt_damage_this_turn: bool
    # Continuous effects on this permanent, in timestamp order.
    effects: list[ContinuousEffect]
    # Its timestamp (CR 613.7d/e) when an attachment renewed it; None while
    # it is `id`, its entering timestamp.
    timestamp: int | None
    # The copy effect that made it a copy; None for an original.
    copy: CopyEffect | None
    @property
    @deprecated("use characteristics and object_id/owner_id/is_token; removed in 0.3.0")
    def card(self) -> Card | None: ...

class Turn:
    creature_died_this_turn: bool
    turn_number: int
    phase: PhaseEnum
    step: StepEnum
    active_player_id: int
    agent_player_id: int

class Action:
    action_type: ActionEnum
    focus: List[int]
    declared: bool | None
    description: str | None
    mode_index: int | None
    name_definition: int | None
    name_index: int | None
    # First and last vocabulary rows of a naming group choice.
    name_group: tuple[int, int] | None
    ability_index: int | None
    continuation_index: int | None
    # The tap pays part of the cost itself (convoke, improvise, waterbend)
    # rather than making mana; both are TAP_FOR_COST.
    pays_directly: bool
    # True for fixed-source mana taps and mana-producing activated abilities.
    is_mana_ability: bool
    # mode_index is an announced number (X, a replicate count, a payment's X)
    # rather than an option index.
    # The printed spell cast: 0 front face, 1 Adventure, 2 Omen.
    spell_profile: int
    route_mana_value: int | None
    quota_type: int | None
    # The permission a play uses (play_route_code); None for an ordinary hand play.
    play_route: int | None
    announces_x: bool
    division_amount: int | None

class ActionSpace:
    action_space_type: ActionSpaceEnum
    actions: List[Action]
    focus: List[int]

class StackTarget:
    kind: StackTargetKindEnum
    player_id: int | None
    permanent_id: int | None
    stack_object_id: int | None
    card_id: int | None

class StackObject:
    combat_damage_to_players: list[int]
    mana_spent: int
    source_power: int | None
    paid_amount: int | None
    ability_resolutions: int
    # Spells own characteristics; abilities own only their source reference.
    characteristics: ObservationCharacteristics | None
    object_id: int | None
    owner_id: int | None
    is_copy: bool | None
    effective_mana_value: int | None
    announced_x: int | None
    description: str | None
    stack_object_id: int
    kind: StackObjectKindEnum
    controller_id: int
    source_card_registry_key: int
    source_permanent_id: int | None
    chosen_mode: int | None
    ability_index: int | None
    targets: List[StackTarget]
    # The announced value of X (0 when none).
    x: int
    # Keywords a static grants this spell on the stack.
    granted_keywords: Keywords | None
    @property
    def cast_from_graveyard(self) -> bool: ...
    # Whether a spell's kicker cost was paid.
    kicked: bool
    # A spell cast from a prepared copy; its stack copies are not.
    @property
    def from_prepared(self) -> bool: ...
    # A spell cast with flashback (exiled as it leaves the stack).
    @property
    def flashback(self) -> bool: ...
    @property
    @deprecated("use characteristics and object_id/owner_id/is_copy; removed in 0.3.0")
    def card(self) -> Card | None: ...

class EventData:
    event_type: EventTypeEnum
    source_kind: EventEntityKindEnum
    source_id: int
    target_kind: EventEntityKindEnum
    target_id: int
    amount: int
    controller_id: int

class Observation:
    decklists_closed: bool
    shared_effects: list[SharedEffect] | None
    continuation: list[ContinuationFrame]

    @staticmethod
    def from_json(
        text: str, *, continuation_json: str | None = None
    ) -> Observation: ...
    def continuation_json(self) -> str: ...
    def decision_memory_json(self) -> str: ...
    game_over: bool
    won: bool
    turn: Turn
    action_space: ActionSpace
    agent: Player
    agent_cards: List[Card]
    agent_sideboard: List[SideboardCard]
    agent_permanents: List[Permanent]
    opponent: Player
    opponent_cards: List[Card]
    opponent_permanents: List[Permanent]
    stack_objects: List[StackObject]
    recent_events: List[EventData]

    # Deprecated input v9/v10 card rows (removed in 0.3.0).
    def legacy_card_lists(self) -> tuple[list[Card], list[Card]]: ...
    def validate(self) -> bool: ...
    def toJSON(self) -> str: ...

class AgentError(RuntimeError): ...

class InfeasibleHypothesis(AgentError):
    """No deal of the proposed deck fits the known cards and hidden slots."""

class SamplingExhausted(AgentError):
    """The sampler exhausted its attempts to satisfy retained commitments."""

class ObservationCapacity(ValueError):
    """An observation does not fit its buffers (message
    ``observation capacity exceeded: <field> <actual> > <capacity>``)."""

__version__: str
# Deprecated: the label of the last numbered world; removed in 0.3.0.
WORLD_VERSION: str
MAX_DECISION_CODE: int
CARD_DEFINITION_COUNT: int
# Most options one naming prompt offers; larger scopes publish groups first.
NAME_BRANCHING: int

class VisibleReference:
    object: int | None
    definition: int | None
    player: int | None

class ClauseTarget:
    legal_at_resolution_start: bool | None
    reference: VisibleReference
    clause: int
    division: int

class ContinuationFrame:
    effect_execution: list[tuple[int, int]]
    effect_execution_references: list[VisibleReference]
    effect_execution_description: str | None
    effect_execution_summary: list[str]
    program: list[tuple[int, int]]
    program_description: str | None
    remembered: list[VisibleReference]
    inherited_from: VisibleReference | None
    attackers: str | None
    trigger_damage: int
    source_transforms: int
    kind: int
    decision: int
    parent: int | None
    controller: int
    source: VisibleReference
    mode: int | None
    ability: int | None
    kicked: bool
    # The printed spell an announcement casts: 0 front face, 1 Adventure, 2 Omen.
    spell_profile: int
    active_clause: int | None
    targets: list[ClauseTarget]
    context: VisibleReference | None
    sacrifice: VisibleReference | None
    cost: list[int] | None
    hybrid: list[list[int]]
    lesson: bool
    waterbend: bool
    can_decline: bool
    mana_outputs: list[ManaOutput]
    triggering_amount: int
    resolutions_this_turn: int
    x: int
    division_remaining: int
    granted_keywords: list[bool]
    delayed_frequency: int | None
    this_turn: bool
    until_next_turn: bool

def validate_observation_json(text: str, *, schema_version: int = 8) -> None: ...
def parse_continuation_frames_json(text: str) -> list[ContinuationFrame]: ...

class ManaOutput:
    mode: int
    mana: list[int]
    lesson: list[int]

class NameCandidate:
    def __init__(self, name: str, definition: int | None = None) -> None: ...
    @property
    def name(self) -> str: ...
    @property
    def definition(self) -> int | None: ...

def naming_catalog() -> list[NameCandidate]: ...
def policy_action_count(
    count: int, capacity: int, action_overflow: str = "error"
) -> int:
    """How many of `count` legal actions a policy of `capacity` slots reads.

    More actions than slots raises `ObservationCapacity` unless
    `action_overflow="first-legal"`, which keeps the first `capacity`.
    """
    ...

def encode_observation_into(
    obs: Observation,
    layout: ObservationLayout,
    out: Dict[str, np.ndarray],
    action_overflow: str = "error",
) -> None:
    """Deprecated; use `encode_observation_batch` for v11 observations. Removed in 0.3.0.

    Write any observation (live, restored or a viewer projection) into out.

    The supplied layout determines every buffer key, shape and dtype. The whole buffer
    contract is checked before encoding: a missing array, wrong shape or
    non-contiguous or read-only array raises `ValueError` and a wrong dtype or
    non-NumPy value `TypeError`, whatever the observation holds, and nothing
    is written. Only then does an observation that does not fit raise
    `ObservationCapacity`. More legal actions than slots is an overflow unless
    `action_overflow="first-legal"`.
    """
    ...

def encode_observation_batch(
    envs: Sequence[Env | Observation],
    layout: ObservationLayout,
    action_overflow: str = "error",
) -> ObservationBatch: ...
def encode_observations_into(
    envs: Sequence[Env],
    layout: ObservationLayout,
    buffers: Dict[str, np.ndarray],
    capacity: int,
) -> list[int]:
    """Deprecated; use `encode_observation_batch` for v11 observations. Removed in 0.3.0.

    Write each env's acting-player view into rows 0..len(envs) of buffers.

    Buffers come from `ObservationSpace.allocate(capacity)`; later rows are
    untouched. Returns each row's legal-action count. Shape, dtype and
    writability failures raise before any write; an observation exceeding a
    capacity (every legal action must fit) raises `ObservationCapacity`,
    leaving earlier rows written.
    """
    ...

def input_v10_state(obs: Observation) -> str | None:
    """The state only policy input v10 holds that `obs` needs, if any."""
    ...

def unrepresentable_state(obs: Observation) -> str | None:
    """State in `obs` that no policy input version can represent, if any."""
    ...

class CardPool:
    """The cards available to a build: supported names and positive counts."""
    def __init__(self, cards: dict[str, int]) -> None: ...
    @staticmethod
    def from_counts(counts: np.ndarray) -> CardPool:
        """A pool from int counts of shape ``[cards]`` over the card axis."""
    @property
    def cards(self) -> dict[str, int]: ...
    @property
    def counts(self) -> np.ndarray:
        """Int32 counts of shape ``[cards]``, indexed by ``card_def_id``."""

class Heuristic:
    """Stateful, viewer-safe native opponent; reset between independent games."""

    def __init__(self, max_actions: int | None = None) -> None: ...
    def select_action(self, observation: Observation) -> int: ...
    def reset(self) -> None: ...

class GameSetup(Sequence[PlayerConfig]):
    @property
    def players(self) -> tuple[PlayerConfig, ...]: ...
    @property
    def decklists(self) -> DecklistSampling: ...
    @property
    def mana_payment(self) -> tuple[ManaPayment, ManaPayment]: ...
    @property
    def mana_floats(self) -> tuple[ManaFloats, ManaFloats]: ...
    def __init__(
        self,
        players: Sequence[PlayerConfig],
        *,
        decklists: DecklistSampling | None = None,
        mana_floats: tuple[ManaFloats, ManaFloats] | None = None,
        mana_payment: tuple[ManaPayment, ManaPayment] | None = None,
    ) -> None: ...
    def __len__(self) -> int: ...
    @overload
    def __getitem__(self, index: int) -> PlayerConfig: ...
    @overload
    def __getitem__(self, index: slice) -> GameSetup: ...

def resolve_decklists(
    player_configs: GameSetup | list[PlayerConfig], seed: int
) -> DecklistDisclosure: ...
