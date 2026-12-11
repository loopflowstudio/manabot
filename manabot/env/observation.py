"""The policy input: named arrays, their shapes and the columns the model reads.

Native code owns the policy input. `managym.encode_observation_batch` and the
vector env encode packed `managym.ObservationBatch` rows against a resolved
`managym.ObservationLayout`, and
`managym.observation_layout()` publishes its schema: array names, axes, fixed
extents, dtypes, named columns and row-kind maps. Nothing here is a second copy
of that layout:

- `ObservationSpace` is one `ObservationConfig` plus `space.layout`
  (`managym.ObservationLayout` at the config's input version, history, memory
  and capacities), from which `shapes` and `dtypes` come;
- `encode_policy_batch(space, observations)` encodes viewer projections;
- the column constants below (`PERMANENT_DEFINITION_INDEX`, `FACT_VALUE_INDEX`,
  ...) and fact kinds are looked up by name in the native layout at import, so
  a renamed native column fails the import instead of being read from the
  wrong place.

Every batch is encoded under the layout the caller's space supplies, never a
native default.
"""

from collections.abc import Sequence
from typing import Any, ItemsView, KeysView, ValuesView
import warnings

import gymnasium as gym
import numpy as np
from typing_extensions import deprecated

from manabot.infra.config import V11_REMOVAL, ObservationConfig
import managym

# Many modules import the enum mirrors from here; managym.enums owns them.
from managym.enums import (  # noqa: F401
    ActionEnum,
    ActionSpaceEnum,
    EventEntityKindEnum,
    EventTypeEnum,
    PhaseEnum,
    StepEnum,
    ZoneEnum,
)

__all__ = [
    "ObservationSpace",
    "column",
    "columns",
    "column_names",
    "width",
    "encode_policy_batch",
]

# Input v11 with public history and decision memory: every array a v11
# reader can meet.
# compatibility: remove in 0.4.0 (retire-v11-flat)
with warnings.catch_warnings(action="ignore", category=DeprecationWarning):
    V11_LAYOUT = managym.observation_layout(policy_history=True, decision_memory=True)


# Unpublished spellings for manabot's own v11 readers; calling them does not warn.
def v11_column(array: str, name: str) -> int:
    return V11_LAYOUT[array]["columns"][name]["index"]


def v11_columns(array: str, *names: str) -> list[int]:
    return [v11_column(array, name) for name in names]


def v11_column_names(array: str) -> list[str]:
    return list(V11_LAYOUT[array]["columns"])


def v11_width(array: str) -> int:
    return len(V11_LAYOUT[array]["columns"])


# compatibility: remove in 0.4.0 (retire-v11-flat)
@deprecated(V11_REMOVAL, stacklevel=1)
def column(array: str, name: str) -> int:
    """Index of the named native column of `array` in input v11."""
    return v11_column(array, name)


# compatibility: remove in 0.4.0 (retire-v11-flat)
@deprecated(V11_REMOVAL, stacklevel=1)
def columns(array: str, *names: str) -> list[int]:
    """Indexes of the named native columns of `array`, in the order given."""
    return v11_columns(array, *names)


# compatibility: remove in 0.4.0 (retire-v11-flat)
@deprecated(V11_REMOVAL, stacklevel=1)
def column_names(array: str) -> list[str]:
    """The native column names of `array` in input v11, in column order."""
    return v11_column_names(array)


# compatibility: remove in 0.4.0 (retire-v11-flat)
@deprecated(V11_REMOVAL, stacklevel=1)
def width(array: str) -> int:
    """Feature width of `array` in input v11."""
    return v11_width(array)


# Column constants manabot reads, by native column name. Add one only for a
# column the model, preparation or a test reads.

# Action rows: one-hot family, declaration, mode/ability selectors,
# continuation join, validity, then appended columns.
ACTION_TYPE_DIM = v11_column("actions", "declared")
ACTION_DECLARED_INDEX = v11_column("actions", "declared")
ACTION_MODE_INDEX = v11_column("actions", "mode")
ACTION_ABILITY_INDEX = v11_column("actions", "ability")
ACTION_CONTINUATION_INDEX = v11_column("actions", "continuation")
ACTION_VALID_INDEX = v11_column("actions", "valid")
# In v11 this flag marks taps that directly pay a cost (convoke, improvise,
# waterbend). Its position preserves the saved 22-column prefix.
ACTION_PAYS_DIRECTLY_INDEX = v11_column("actions", "pays_directly")
MAX_ACTION_SELECTOR = (1 << 24) - 1
# Name candidate columns: name row + 1, definition + 1, then the first and
# last name rows (+ 1) of a naming group choice.
NAME_DIM = v11_width("name_candidates")

# Mana restricted to spending on Lesson, Shrine and Ally spells: three blocks
# of W/U/B/R/G/C.
PLAYER_RESTRICTED_INDEX = v11_column("agent_player", "restricted_lesson_white")
PLAYER_NO_MAXIMUM_HAND_SIZE_INDEX = v11_column("agent_player", "no_maximum_hand_size")
PLAYER_DIM = v11_width("agent_player")
# Cast-permission terms follow the original printed characteristics.
CARD_PERMISSION_INDEX = v11_column("agent_cards", "permission")
CARD_DIM = v11_width("agent_cards")

PERMANENT_DEFINITION_INDEX = v11_column("agent_permanents", "definition")
PERMANENT_ONCE_EACH_TURN_INDEX = v11_column("agent_permanents", "once_each_turn_used")
# Object index + 1 of the attachment's host and of the attacker this creature
# blocks: joins, never numeric features.
PERMANENT_ATTACHED_INDEX = v11_column("agent_permanents", "attached_to")
PERMANENT_BLOCKING_INDEX = v11_column("agent_permanents", "blocking")
# Rank of its timestamp among the observation's timestamps.
PERMANENT_TIMESTAMP_INDEX = v11_column("agent_permanents", "timestamp")
PERMANENT_MANA_VALUE_INDEX = v11_column("agent_permanents", "mana_value")
PERMANENT_DIM = v11_width("agent_permanents")
# Permanent columns that hold object links (joins), in model parameter order.
PERMANENT_LINK_INDEXES = (
    PERMANENT_ATTACHED_INDEX,
    PERMANENT_BLOCKING_INDEX,
    v11_column("agent_permanents", "attacked_permanent"),
)

# Input v11 stack rows, top first: one per spell or ability.
STACK_IS_MINE_INDEX = v11_column("stack", "is_mine")
STACK_DEFINITION_INDEX = v11_column("stack", "definition")
STACK_SOURCE_INDEX = v11_column("stack", "source")  # object index + 1: a join
STACK_DIM = v11_width("stack")

RELATION_DIM = v11_width("relations")
RELATION_VALID_INDEX = v11_column("relations", "valid")
RELATION_ELIGIBILITY_INDEX = v11_column("relations", "legal_at_resolution_start")
RELATION_X_INDEX = v11_column("relations", "x")
# A waiting delayed trigger ends this turn.
RELATION_THIS_TURN_INDEX = v11_column("relations", "this_turn")

# Fact rows: one open-vocabulary fact about a player or permanent, joined to
# it like relation references. Ids are learning-token values split into 16-bit
# halves (exact in float32).
FACT_OBJECT_INDEX = v11_column("facts", "object")
FACT_KIND_INDEX = v11_column("facts", "kind")
FACT_ID_INDEX = v11_column("facts", "id_high")  # high, low
# High, low: a keyword, subtype or color an effect names.
FACT_DETAIL_INDEX = v11_column("facts", "detail_high")
# Amounts / 10: count, power or N; then toughness.
FACT_VALUE_INDEX = v11_column("facts", "value")
# 1 until end of turn, 2 indefinite, 3 while controlling source, 4 until your
# next turn.
FACT_DURATION_INDEX = v11_column("facts", "duration")
FACT_ORDER_INDEX = v11_column("facts", "timestamp")  # timestamp rank (1-based)
FACT_SOURCE_INDEX = v11_column("facts", "source_definition")  # definition + 1
FACT_VALID_INDEX = v11_column("facts", "valid")
FACT_DIM = v11_width("facts")
# Fact kinds by native name (`observation_encoder::FactKind`).
_FACT_KINDS: dict[str, int] = V11_LAYOUT["facts"]["row_kind_names"]
FACT_COUNTER = _FACT_KINDS["counter"]
FACT_SET_NAME = _FACT_KINDS["set_name"]
NAME_ID_KINDS = (FACT_SET_NAME, _FACT_KINDS["chosen_name"])
FACT_ABILITY_RESOLUTION = _FACT_KINDS["ability_resolution"]
FACT_TRIGGERING_AMOUNT = _FACT_KINDS["triggering_amount"]
FACT_USED_ABILITY = _FACT_KINDS["used_ability"]
FACT_COPY = _FACT_KINDS["copy"]
FACT_COPY_EXCEPTION = _FACT_KINDS["copy_exception"]
FACT_TRANSFORMS = _FACT_KINDS["transforms"]
FACT_COMBAT_RESTRICTION = _FACT_KINDS["combat_restriction"]
FACT_EFFECT_PROGRAM = _FACT_KINDS["effect_program"]
FACT_CONTINUATION_PROGRAM = _FACT_KINDS["continuation_program"]
FACT_COMBAT_DAMAGE_SOURCE = _FACT_KINDS["combat_damage_source"]
# Largest kind; sizes the model's fact-kind embedding.
FACT_KINDS = max(_FACT_KINDS.values())
# Reserved and never written: continuous-effect records are shared-effect
# rows. Preparation still names it among the kinds whose detail is a name.
FACT_EFFECT = 6
# The id of an effect program that states a player's pooled mana with a
# spend effect or combat expiry (native `observation_encoder::POOLED_MANA`).
POOLED_MANA = "PooledMana"
# The id of an effect program that states a permanent's ward price when the
# ward-cost column cannot, as "Ward—Pay 7 life." (native `observation_encoder::WARD`).
WARD = "Ward"

# Decklist rows: definition id + 1, then main, unseen, sideboard and
# remaining-sideboard counts. A closed opponent's rows are all zero.
DECKLIST_DIM = v11_width("decklists")
# Input v10/v11 turn state. `player_turn_state` has one row per seat, agent
# first: life lost this turn / 20, spells cast this turn / 10, then mana that
# can't be spent to cast nonartifact spells by W/U/B/R/G/C / 10.
# `card_turn_state` aligns with the seats' card rows: 1 for a graveyard card
# put there from the battlefield this turn.
TURN_STATE_LIFE_LOST_INDEX = v11_column("player_turn_state", "life_lost")
TURN_STATE_SPELLS_CAST_INDEX = v11_column("player_turn_state", "spells_cast")
TURN_STATE_NONARTIFACT_MANA_INDEX = v11_column(
    "player_turn_state", "nonartifact_mana_white"
)
TURN_STATE_DIM = v11_width("player_turn_state")


# compatibility: remove in 0.4.0 (retire-v11-flat)
@deprecated(V11_REMOVAL, stacklevel=1)
class ObservationSpace(gym.spaces.Space):
    """One `ObservationConfig` and the native layout of its policy input.

    `shapes` and `dtypes` come from the configured native `layout`.
    Construction refuses a configuration whose decision-memory
    capacities are incomplete. The space writes nothing; `encode_policy_batch` encodes.
    """

    def __init__(self, config: ObservationConfig | None = None) -> None:
        super().__init__(shape=None, dtype=None)
        config = config or ObservationConfig()
        self.config = config
        self.layout = managym.ObservationLayout(
            policy_input_version=config.policy_input_version,
            policy_history=config.policy_history_version == 1,
            limits=config.limits,
            focus_objects=config.max_focus_objects,
        )
        self.shapes = self.layout.shapes
        self.axis_buffers = self.layout.axis_buffers
        # Checkpoints record str() of each NumPy scalar type.
        self.dtypes = {
            key: np.dtype(dtype).type for key, dtype in self.layout.dtypes.items()
        }
        self.spaces = gym.spaces.Dict(
            {
                name: gym.spaces.Box(
                    low=-np.inf, high=np.inf, shape=shape, dtype=np.float32
                )
                for name, shape in self.shapes.items()
            }
        )

    def __reduce__(self) -> tuple[type, tuple[ObservationConfig]]:
        return ObservationSpace, (self.config,)

    def sample(self, mask: Any = None) -> dict[str, np.ndarray]:
        return self.spaces.sample()

    def __getitem__(self, key: str) -> gym.spaces.Space:
        return self.spaces[key]

    def keys(self) -> KeysView:
        return self.spaces.keys()

    def values(self) -> ValuesView:
        return self.spaces.values()

    def items(self) -> ItemsView:
        return self.spaces.items()

    def __eq__(self, other: object) -> bool:
        return (
            isinstance(other, ObservationSpace)
            and self.keys() == other.keys()
            and all(space == other[name] for name, space in self.items())
        )


def policy_input_mismatch(
    policy: ObservationSpace, rows: ObservationSpace, *, seat_mana: bool = True
) -> str | None:
    """Name the first layout or decision field that prevents policy admission."""
    reader, producer = policy.config, rows.config
    if not policy.layout.accepts_layout(rows.layout):
        for field in (
            "max_cards_per_player",
            "max_permanents_per_player",
            "max_stack_objects",
            "max_focus_objects",
            "policy_history_version",
        ):
            if getattr(reader, field) != getattr(producer, field):
                return field
        if (reader.max_decision_records > 0) != (producer.max_decision_records > 0):
            return "max_decision_records (decision-memory presence)"
        return "native observation layout"

    fields = ("max_actions", "action_overflow", "decision_memory_include_own")
    if seat_mana:
        fields += ("mana_payment", "mana_floats")
    for field in fields:
        if getattr(reader, field) != getattr(producer, field):
            return field
    return None


def shared_space(
    first: ObservationSpace, *others: ObservationSpace, seat_mana: bool
) -> ObservationSpace:
    """One encoder every seat's policy admits: `first` widened to each seat's row budgets.

    Object strides and the decision contract must already agree
    (`policy_input_mismatch`); only row budgets differ, and a policy reads rows
    encoded at a larger budget. `seat_mana=False` when each seat's mana settings
    travel in its `MatchConfig` rather than the shared encoder.
    """
    limits = first.layout.limits.as_dict()
    for other in others:
        if mismatch := policy_input_mismatch(other, first, seat_mana=seat_mana):
            raise ValueError(f"players have different observation layouts ({mismatch})")
        for name, count in other.layout.limits.as_dict().items():
            limits[name] = max(limits[name], count)
    wider = {
        f"max_{name}": count
        for name, count in limits.items()
        if count > getattr(first.layout.limits, name)
    }
    return ObservationSpace(first.config.model_copy(update=wider)) if wider else first


def step_buffers(n: int) -> dict[str, np.ndarray]:
    """Per-stream outcomes the native vector writes beside its observation rows."""
    return {
        "rewards": np.zeros(n, dtype=np.float64),
        "terminated": np.zeros(n, dtype=np.uint8),
        "truncated": np.zeros(n, dtype=np.uint8),
    }


# compatibility: remove in 0.4.0 (retire-v11-flat)
@deprecated(V11_REMOVAL, stacklevel=1)
def encode_policy_batch(
    space: ObservationSpace,
    observations: Sequence[managym.Observation],
    *,
    blank_decision_memory: bool = False,
) -> managym.ObservationBatch:
    """Encode viewer projections in order using the checkpoint's capacity and overflow policy."""
    batch = managym.encode_observation_batch(
        observations, space.layout, space.config.action_overflow
    )
    return batch.blank_decision_memory() if blank_decision_memory else batch
