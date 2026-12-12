from __future__ import annotations

from collections.abc import Iterable, Sequence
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

# compatibility: remove in 0.4.0 (retire-v11-flat)
# Deprecated: v11 flat policy input, removed in 0.4.0.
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

# compatibility: remove in 0.4.0 (retire-v11-flat)
# Deprecated: v11 flat policy input, removed in 0.4.0.
class ObservationColumnLayout(ObservationValueLayout):
    index: int

# compatibility: remove in 0.4.0 (retire-v11-flat)
# Deprecated: v11 flat policy input, removed in 0.4.0.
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

# compatibility: remove in 0.4.0 (retire-v11-flat)
# Deprecated: v11 flat policy input, removed in 0.4.0.
class ObservationLimits:
    def __init__(
        self,
        *,
        cards_per_player: int = 60,
        permanents_per_player: int = 256,
        stack_objects: int = 32,
        actions: int = 512,
        events: int = 32,
        facts: int = 2048,
        relations: int = 1024,
        effects: int = 128,
        effect_details: int = 4096,
        effect_members: int = 2048,
        decision_records: int = 0,
        decision_references: int = 0,
        decision_reference_details: int = 0,
        decision_members: int = 0,
    ) -> None: ...
    @property
    def cards_per_player(self) -> int: ...
    @property
    def permanents_per_player(self) -> int: ...
    @property
    def stack_objects(self) -> int: ...
    @property
    def actions(self) -> int: ...
    @property
    def events(self) -> int: ...
    @property
    def facts(self) -> int: ...
    @property
    def relations(self) -> int: ...
    @property
    def effects(self) -> int: ...
    @property
    def effect_details(self) -> int: ...
    @property
    def effect_members(self) -> int: ...
    @property
    def decision_records(self) -> int: ...
    @property
    def decision_references(self) -> int: ...
    @property
    def decision_reference_details(self) -> int: ...
    @property
    def decision_members(self) -> int: ...
    def as_dict(self) -> dict[str, int]: ...

# compatibility: remove in 0.4.0 (retire-v11-flat)
# Deprecated: v11 flat policy input, removed in 0.4.0.
class ObservationLayout:
    def __init__(
        self,
        *,
        policy_input_version: int = 11,
        policy_history: bool = False,
        focus_objects: int | None = None,
        limits: ObservationLimits | None = None,
        max_cards_per_player: int | None = None,
        max_permanents_per_player: int | None = None,
        max_stack_objects: int | None = None,
        max_actions: int | None = None,
        max_focus_objects: int | None = None,
        max_events: int | None = None,
        max_facts: int | None = None,
        max_decision_records: int | None = None,
        max_decision_references: int | None = None,
        max_decision_reference_details: int | None = None,
        max_decision_members: int | None = None,
    ) -> None: ...
    @property
    def limits(self) -> ObservationLimits: ...
    @property
    def focus_objects(self) -> int: ...
    @property
    def policy_history(self) -> bool: ...
    def accepts_shape(
        self, key: str, shape: Sequence[int], *, column_prefix: bool = False
    ) -> bool: ...
    def accepts_layout(self, other: ObservationLayout) -> bool: ...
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
    def dtypes(self) -> dict[str, str]: ...

# compatibility: remove in 0.4.0 (retire-v11-flat)
# Deprecated: v11 flat policy input, removed in 0.4.0.
def observation_layout(
    *,
    policy_history: bool = False,
    decision_memory: bool = False,
) -> dict[str, ObservationArrayLayout]:
    """Column names, value encodings and fixed extents of each encoded array.

    Variable extents are caller-selected capacities. Seats are viewer-relative.
    `policy_history` selects public history in the events table.
    No game or buffer is created.
    """

class PoolDefinition(TypedDict):
    card_def_id: int
    key: str | None
    scryfall_id: str | None
    registry_name: str
    # Native pool rows always include both fields.
    kind: NotRequired[Literal["card", "back_face", "meld_result", "token", "emblem"]]
    fixture: NotRequired[bool]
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

def catalog_tokens() -> CatalogTokens:
    """Printed rules spans for cards, tokens and back faces, indexed by CardDefId.

    Together with ``runtime_tokens()`` these form the program-token vocabulary.
    """

def runtime_tokens() -> list[tuple[int, str, int]]:
    """Runtime program symbols as (kind, name, value), including record aliases."""

# compatibility: remove in 0.4.0 (retire-v11-flat)
# Deprecated: v11 flat policy input, removed in 0.4.0.
def decision_memory_names() -> list[tuple[str, int]]:
    """Decision-memory names and their stable hashes in the token namespace."""

def card_definitions_json() -> str:
    """Every catalog definition as the JSON its catalog tokens serialize."""

def definitions_digest(names: Iterable[str]) -> str: ...

def catalog_token_value(name: str) -> int:
    """The catalog's stable token value for a Rust or printed name."""

def catalog_token_renames() -> tuple[
    list[tuple[int, str, str | None]], list[tuple[str, str, str | None]]
]:
    """Historical catalog tokens and record names with their optional successors."""

# compatibility: remove in 0.4.0 (retire-v11-flat)
# Deprecated: v11 flat policy input, removed in 0.4.0.
def record_vocabulary() -> list[tuple[str, str, int, int | None, int | None]]:
    """Names hashed by fact and shared-effect encoders, as
    `(namespace, name, value, token_kind, token_value)`.

    When present, `(token_kind, token_value)` aliases an existing program token.
    Namespaces:
    `token`, `name`, `restriction`."""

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
    @staticmethod
    def clear_hand(player: int) -> GameStateEdit: ...
    @staticmethod
    def move_card(
        player: int,
        name: str,
        to: Literal["hand", "graveyard", "exile", "library_bottom"] = "hand",
        zone: Literal["library", "hand", "graveyard", "exile"] | None = None,
    ) -> GameStateEdit: ...
    def __eq__(self, other: object) -> bool: ...
    def __hash__(self) -> int: ...

class GameSnapshot:
    @property
    def acting_player(self) -> int | None: ...
    @property
    def seed(self) -> int: ...
    @property
    def state_digest(self) -> str: ...
    @property
    def skip_trivial(self) -> bool: ...
    @property
    def decision_memory_enabled(self) -> bool: ...
    @property
    def decision_memory_include_own(self) -> bool: ...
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
    def _rollout(*, mana_payment: ManaPayment | None = None) -> RestoreOptions: ...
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
    def disable_profiler(self) -> None: ...
    @property
    def profiler_enabled(self) -> bool: ...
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
    def search_context_json(self, include_witness: bool = True) -> str: ...
    def search_witness_json(self) -> str: ...
    # Read-only automatic payment plan (managym.payment).
    def payment_preview_json(
        self, viewer: int, revision: int, fingerprint: str, action_index: int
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
    def _decision_board(self, viewer: int) -> Observation: ...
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
    def decision_observation(self) -> Observation:
        """Read the acting viewer's current observation with the latest viewer events."""
    def observation_for_player(self, player_index: int) -> Observation: ...
    def execute_semantic_command_json(self, command_json: str) -> str: ...
    def known_decklist(self, viewer: int) -> KnownDecklist:
        """Return the opponent deck facts proven to this viewer at the current position."""
    def hidden_slot_classes(self, viewer: int) -> list[HiddenSlotClass]:
        """Return viewer-safe hidden-slot class requirements not covered by ``known_decklist(viewer)``."""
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
    # (manabot/env/target_practice.py). Bypass the rules engine: no events,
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
    def flat_mc_scores_fixed_world(
        self, rollouts: int, seed: int, max_steps: int = 2000
    ) -> Tuple[List[float], int, int]:
        """Score the current world without re-dealing its hidden cards."""
    def flat_mc_scores_for_worlds(
        self,
        viewer: int,
        space_identity: str,
        world_indexes: List[int],
        world_seeds: List[int],
        rollouts: int,
        max_steps: int = 2000,
    ) -> Tuple[List[float], int, int]: ...
    def decision_memory_enabled(self) -> bool:
        """Whether the current game captures decision memory."""
    def decision_memory_include_own(self) -> bool:
        """Whether that capture includes the viewing player's own choices."""
    def decision_memory_counts(self) -> list[list[int]]:
        """Record/detail/reference/member counts for each viewer, transport only."""
        ...

class DecisionSurface:
    def projection_json(self) -> str: ...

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

# compatibility: remove in 0.4.0 (retire-v11-flat)
# Deprecated: v11 flat policy input, removed in 0.4.0.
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
    # compatibility: remove in 0.4.0 (retire-v11-flat)
    # Deprecated: v11 flat policy input, removed in 0.4.0.
    def set_observation_layout(
        self, layout: ObservationLayout, action_overflow: str = "error"
    ) -> None: ...
    # compatibility: remove in 0.4.0 (retire-v11-flat)
    # Deprecated: v11 flat policy input, removed in 0.4.0.
    def encode_active_batch(self) -> tuple[list[int], ObservationBatch]: ...
    # compatibility: remove in 0.4.0 (retire-v11-flat)
    # Deprecated: v11 flat policy input, removed in 0.4.0.
    def step_active_batch(
        self, actions: Sequence[int]
    ) -> tuple[list[int], ObservationBatch]: ...
    def finish_random(self) -> int: ...
    def scores(self) -> tuple[list[float], int, int]: ...

# compatibility: remove in 0.4.0 (retire-v11-flat)
# Deprecated: v11 flat policy input, removed in 0.4.0.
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
    def to_bytes(self) -> bytes: ...
    @staticmethod
    def from_bytes(data: bytes) -> ObservationBatch: ...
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
        seed_stride: int | None = None,
        *,
        decision_memory_include_own: bool = False,
        decision_memory: bool = False,
        decision_events: bool = False,
        player_policies: tuple[str, str] | None = None,
        threads: int = 1,
    ) -> None: ...
    def reset_all(
        self, player_configs: GameSetup | list[PlayerConfig]
    ) -> List[Tuple[Observation, Dict[str, Any]]]: ...
    def step(
        self, actions: List[int]
    ) -> List[Tuple[Observation, float, bool, bool, Dict[str, Any]]]: ...
    # compatibility: remove in 0.4.0 (retire-v11-flat)
    # Deprecated: v11 flat policy input, removed in 0.4.0.
    def step_observation_batch(
        self,
        actions: Sequence[int],
        layout: ObservationLayout,
        action_overflow: str = "error",
    ) -> tuple[ObservationBatch, list[float], list[bool], list[bool]]: ...
    # compatibility: remove in 0.4.0 (retire-v11-flat)
    # Deprecated: v11 flat policy input, removed in 0.4.0.
    def set_observation_layout(
        self,
        state: dict[str, np.ndarray],
        layout: ObservationLayout,
        action_overflow: str = "error",
    ) -> None: ...
    # compatibility: remove in 0.4.0 (retire-v11-flat)
    # Deprecated: v11 flat policy input, removed in 0.4.0.
    def observation_rows(self) -> list[tuple[ObservationBatch, int]]: ...
    # compatibility: remove in 0.4.0 (retire-v11-flat)
    # Deprecated: v11 flat policy input, removed in 0.4.0.
    def observations_for_players(
        self, players: Sequence[int | None]
    ) -> tuple[list[ObservationRead], ObservationBatch]: ...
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
    def load_slots_into_buffers(
        self, requests: Sequence[SlotLoad], *, isolated: bool = False
    ) -> list[SlotLoadResult]: ...
    def current_player_policies(self) -> list[tuple[str, str]]: ...
    def current_game_seeds(self) -> list[int]: ...
    # compatibility: remove in 0.4.0 (retire-v11-flat)
    # Deprecated: v11 flat policy input, removed in 0.4.0.
    def decision_memory_cursors(self) -> list[list[list[int]]]:
        """Per-viewer record/detail/reference/member counts and tail revision."""
        ...

    # compatibility: remove in 0.4.0 (retire-v11-flat)
    # Deprecated: v11 flat policy input, removed in 0.4.0.
    def decision_memory_counts(self) -> list[list[list[int]]]:
        """Per-stream, per-viewer counts; generations authorize prefix reuse."""
        ...
    def current_game_generations(self) -> list[int]:
        """Opaque process-local game identities; every reset or replacement changes them."""
    def hand_snapshots(self, players: list[int]) -> list[HandSnapshot]:
        """Read one native seat per slot, including hands in parked terminal games."""
    def current_action_summaries(self) -> list[tuple[int, str]]: ...
    def set_uniform_roster(self, roster: Sequence[PlayerConfig]) -> None: ...
    def set_training_decks(
        self,
        decks: Sequence[PlayerConfig],
        distinct: bool = True,
        *,
        group_sizes: Sequence[int] | None = None,
        group_weights: Sequence[float] | None = None,
        same_group_prob: float = 0.0,
    ) -> None: ...
    def set_group_weights(self, weights: Sequence[float]) -> None: ...
    def current_player_configs(self) -> list[GameSetup]:
        """Current games with resolved open/closed disclosure, never mixed."""
    def current_matchup_indices(self) -> list[tuple[int, int]]: ...
    def current_agent_indices(self) -> list[int]: ...
    def winner_indices(self) -> list[int]: ...
    def reset_seeds_into_buffers(self, seeds: list[int]) -> None: ...
    def skip_trivial_counts(self) -> List[int]: ...
    def get_last_info(self) -> List[Dict[str, Any]]: ...
    def enable_profiler(self) -> None: ...
    def disable_profiler(self) -> None: ...
    @property
    def profiler_enabled(self) -> bool: ...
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
    ) -> None: ...
    name: str
    world: str | None
    """``WORLD_SETUP`` submits the deck to the world (reset admits it); ``None``
    runs it as given. Any other value raises: content packs are retired."""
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

class HiddenSlotClass:
    """One viewer-safe class requirement over hidden opponent slots beyond ``KnownDecklist``."""

    @property
    def kind(self) -> str: ...
    @property
    def candidates(self) -> list[str]: ...
    @property
    def count(self) -> int: ...
    def to_dict(self) -> dict[str, Any]: ...
    @staticmethod
    def from_dict(value: Any) -> HiddenSlotClass: ...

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
    COMBAT_FIRST_STRIKE_DAMAGE = 7
    COMBAT_DAMAGE = 8
    COMBAT_END = 9
    POSTCOMBAT_MAIN_STEP = 10
    ENDING_END = 11
    ENDING_CLEANUP = 12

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
    monocolored_hybrid: list[int]
    # W/U/B/R/G pips payable with their color or two life.
    phyrexian: list[int]
    # Pips payable with any mana or two life.
    phyrexian_any: int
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
    split_second: bool
    daybound: bool
    nightbound: bool
    storied: bool
    shroud: bool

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
    enduring_story: bool
    speed: int
    # What this player has done this turn.
    turn_history: PlayerTurnHistory
    noncombat_damage_taken_last_turn: int
    # Spells this player cast this turn.
    spells_cast: int
    spells_cast_last_turn: int
    # Extra turns this player will take after this one (CR 500.7).
    extra_turns: int
    # Extra turns this player has begun this game (CR 500.7).
    extra_turns_begun: int
    # Whether this player has cast a spell in an earlier turn of the game.
    cast_in_earlier_turn: bool
    # Additional combat phases still to come this turn (active player only).
    additional_combats: int
    # Additional upkeep steps still to come this turn (active player only).
    additional_upkeep_steps: int
    # Additional end steps still to come this turn (active player only).
    additional_end_steps: int
    combat_mana: int
    mana: tuple[int, int, int, int, int, int]
    lesson_mana: tuple[int, int, int, int, int, int]
    restricted_mana: List[RestrictedMana]
    pooled_mana_classes: list[PooledManaClass]
    spent_graveyard_types: list[tuple[int, str]]
    # Each source that dealt this player combat damage this turn, as it was
    # then: its shown definition's registry key and whether it was legendary.
    combat_damage_sources: list[tuple[Optional[int], bool]]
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
    exhaust_abilities_activated: int
    speed_trigger_fired: bool
    cards_discarded: int
    cards_from_library_to_graveyard: int
    scried: bool
    surveilled: bool
    proliferated: bool
    flipped_coin: bool
    plays_outside_hand: int
    cards_left_graveyard: int
    cards_put_into_exile: int
    tokens_created: int
    dilemmas_faced: int
    permanents_returned_to_hand: int
    plus_one_counters_put_on_creatures: int
    counters_put_on_creatures: int
    searched_library: bool
    noncombat_damage_taken: int
    combat_damage_taken: int
    equip_abilities_activated: int
    max_attack_batch_power: int
    combat_phases: int
    end_steps: int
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
    harmonize: bool
    on_adventure: bool
    prepared: bool
    face_down: bool
    # "You may play": a land face may be played; otherwise only spells are cast.
    play_lands: bool
    # Casting with it pays life equal to mana value rather than the mana cost.
    pay_life: bool
    # This turn the permitted player put a lore counter on the permanent that granted it.
    put_lore_counter_on_source: bool
    # Ends as the permitted player's next end step begins.
    until_your_next_end_step: bool
    # Playing a card through this grant ends the rest of its group.
    one_of: bool
    condition: Optional[str]
    # Added to the cost of a spell cast with it; `cost` does not include it.
    cost_increase: Optional[ManaCost]
    # A land played with it enters tapped.
    lands_enter_tapped: bool
    # Its card was exiled by warp.
    warped: bool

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
    """A visible card outside the battlefield and stack."""

    characteristics: ObservationCharacteristics

    zone: ZoneEnum
    owner_id: int
    id: int
    registry_key: int
    is_token: bool
    face_down: bool
    cast_permissions: list[CastPermission]
    x: Optional[int]
    # A graveyard card put there from the battlefield this turn (input v10).
    from_battlefield_this_turn: bool
    # A graveyard card put there from any zone this turn (input v11).
    put_into_graveyard_this_turn: bool
    # A graveyard card discarded into the graveyard this turn.
    discarded_this_turn: bool
    # A recorded draw still in hand this turn, visible to viewers who share the owner's information.
    # Open decklists record draws only when a card in the roster reads draw history.
    drawn_this_turn: bool
    # Counters on the card off the battlefield ("with a stash counter on it").
    counters: dict[str, int]
    chosen_creature_type: Optional[str]
    # Effective colors when a global effect adds one (Painter's Servant).
    colors: Optional[list[str]]

class SideboardCard:
    candidate_id: int
    owner_id: int
    registry_key: int
    name: str

class ContinuousEffect:
    """One continuous-effect record on a player or permanent (CR 611, 613)."""

    program: list[tuple[int, int]]
    description: str | None

    # Rule name, including the inner kind of a restriction or replacement
    # (e.g. ModifyPt, CantBlock, GraveyardInstead, ModifyDamage).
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
    # Effective colors when a layer changes the copiable colors. An empty list means colorless.
    colors: list[str] | None
    keyword_counter_timestamps: dict[str, int]
    back_face_up: bool | None
    transforms: int
    id: int
    registry_key: int
    controller_id: int
    tapped: bool
    damage: int
    is_summoning_sick: bool
    plus1_counters: int
    cant_be_blocked_this_turn: bool
    is_animated: bool
    has_exile_link: bool
    exile_if_dies_this_turn: bool
    attacking: bool
    blocked: bool
    entry_controller_id: int | None
    first_strike_participant: bool
    dealt_combat_damage: bool
    exhausted_abilities: int
    power_up_activations: int
    phased_out: bool
    # Designations held, by lowercase name (harnessed, suspected, prepared).
    designations: list[str]
    # Class level; 0 is level 1 or not a Class.
    class_level: int
    # Modes a modal trigger already chose on this permanent.
    chosen_modes: list[int]
    attacked_permanent: int | None
    loyalty_activated_this_turn: bool
    counters_put_this_turn: list[str]
    once_each_turn_used: int
    granted_firebending: int
    chosen: str | None
    temp_subtypes: List[str]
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
    landwalk: list[str]
    protection_from: list[str]
    abilities_lost: bool
    remaining_activated_abilities: list[str]
    # Face down (CR 708.2); a face-up copy of a manifest is nameless, not face down.
    face_down: bool
    combat_damage_to_players: list[int]
    damaged_permanents: list[int]
    crewed_vehicles: list[int]
    chosen_permanents: list[int]
    ability_resolutions: list[tuple[int, int]]
    activation_resolutions: list[tuple[int, int]]
    used_abilities: list[int]
    entered_this_turn: bool
    attacked_this_turn: bool
    kicked: bool
    dealt_damage_this_turn: bool
    # Continuous effects on this permanent, in timestamp order.
    effects: list[ContinuousEffect]
    # Its timestamp (CR 613.7d/e) when an attachment renewed it; None while
    # it is `id`, its entering timestamp.
    timestamp: int | None
    # The copy effect that made it a copy; None for an original.
    copy: CopyEffect | None

class Turn:
    creature_died_this_turn: bool
    # "day", "night", or None while it is neither (CR 732.1).
    day_night: str | None
    turn_number: int
    phase: PhaseEnum
    step: StepEnum
    active_player_id: int
    agent_player_id: int
    last_turn_player_id: int | None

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
    name_group_artifact_only: bool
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
    # The player or permanent id a Sneak spell enters attacking.
    @property
    def sneak_defender(self) -> int | None: ...
    # A prepare spell, including copies of a prepare spell.
    @property
    def from_prepared(self) -> bool: ...
    # A spell cast with flashback (exiled as it leaves the stack).
    @property
    def flashback(self) -> bool: ...
    # The creature type chosen as the spell was cast.
    @property
    def chosen_creature_type(self) -> Optional[str]: ...
    # Effective colors when a global effect adds one (Painter's Servant).
    @property
    def colors(self) -> Optional[list[str]]: ...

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

class UnfundedMana:
    cost: list[int]
    hybrid: list[list[int]]
    phyrexian: list[int]
    phyrexian_any: int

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
    phyrexian: list[int]
    phyrexian_any: int
    mana_remaining: UnfundedMana | None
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

# compatibility: remove in 0.4.0 (retire-v11-flat)
# Deprecated: v11 flat policy input, removed in 0.4.0.
def encode_observation_batch(
    envs: Sequence[Env | Observation],
    layout: ObservationLayout,
    action_overflow: str = "error",
) -> ObservationBatch: ...
# compatibility: remove in 0.4.0 (retire-v11-flat)
# Deprecated: v11 flat policy input, removed in 0.4.0.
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
