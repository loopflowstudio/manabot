"""Explicit Python representation of the experience protocol-v1 wire boundary.

Rust owns the protocol types (``managym/src/experience.rs``) and generates the
canonical JSON Schema in ``protocol/experience-v1.schema.json``. These Pydantic
models give Python an equally explicit runtime representation and are checked
against that generated schema in tests. Academy speaks them over its transport;
manabot records protocol-v1 frames in its replay and teacher evidence, so the
models live here, below both packages.
"""

from enum import Enum
from typing import Annotated, Literal, TypeAlias

from pydantic import BaseModel, ConfigDict, Field, model_validator

PROTOCOL_VERSION: Literal[1] = 1
# Frames whose content predates versioned content identity carry this content
# hash. Live play and recorded evidence both depend on the exact string.
UNVERSIONED_CONTENT_HASH = "legacy-content-unversioned"

UInt8: TypeAlias = Annotated[int, Field(ge=0, le=2**8 - 1)]
UInt16: TypeAlias = Annotated[int, Field(ge=0, le=2**16 - 1)]
UInt32: TypeAlias = Annotated[int, Field(ge=0, le=2**32 - 1)]
UInt64: TypeAlias = Annotated[int, Field(ge=0, le=2**64 - 1)]
Int32: TypeAlias = Annotated[int, Field(ge=-(2**31), le=2**31 - 1)]


class ProtocolModel(BaseModel):
    """Closed wire object: unknown fields are protocol drift, not sidecars."""

    model_config = ConfigDict(extra="forbid")


class ObjectRenderId(ProtocolModel):
    entity: UInt32
    incarnation: UInt32


class ObjectSubject(ProtocolModel):
    kind: Literal["object"]
    id: ObjectRenderId


class StackSubject(ProtocolModel):
    kind: Literal["stack"]
    id: UInt64


class PlayerSubject(ProtocolModel):
    kind: Literal["player"]
    id: UInt8


SubjectRef: TypeAlias = Annotated[
    ObjectSubject | StackSubject | PlayerSubject,
    Field(discriminator="kind"),
]


class OfferVerb(str, Enum):
    CAST = "cast"
    PLAY_LAND = "play_land"
    ACTIVATE = "activate"
    PASS_PRIORITY = "pass_priority"
    DECLARE_ATTACKERS = "declare_attackers"
    DECLARE_BLOCKERS = "declare_blockers"
    CHOOSE = "choose"
    PAY = "pay"
    SPECIAL = "special"


class SubjectCandidateValue(ProtocolModel):
    kind: Literal["subject"]
    subject: SubjectRef


class ModeCandidateValue(ProtocolModel):
    kind: Literal["mode"]
    key: str


class PaymentPlanCandidateValue(ProtocolModel):
    kind: Literal["payment_plan"]
    id: str


class BooleanCandidateValue(ProtocolModel):
    kind: Literal["boolean"]
    value: bool


# compatibility: remove in 0.4.0 (experience-v1 compound choice fields)
CandidateValue: TypeAlias = Annotated[
    SubjectCandidateValue
    | ModeCandidateValue
    | PaymentPlanCandidateValue
    | BooleanCandidateValue,
    Field(discriminator="kind"),
]


# compatibility: remove in 0.4.0 (experience-v1 compound choice fields)
class Candidate(ProtocolModel):
    id: UInt32
    value: CandidateValue
    label: str
    help: str | None
    preview: str | None


# compatibility: remove in 0.4.0 (experience-v1 compound choice fields)
class CandidateSource(ProtocolModel):
    id: UInt32
    depends_on: list[UInt16]
    initial: list[Candidate] | None


class SelectChoiceStep(ProtocolModel):
    kind: Literal["select"]
    role: UInt16
    label: str
    candidates: CandidateSource
    min: UInt16
    max: UInt16
    ordered: bool
    distinct: bool


class NumberChoiceStep(ProtocolModel):
    kind: Literal["number"]
    role: UInt16
    label: str
    min: Int32
    max: Int32


class AssignChoiceStep(ProtocolModel):
    kind: Literal["assign"]
    role: UInt16
    label: str
    sources: CandidateSource
    destinations: CandidateSource
    min_per_source: UInt16
    max_per_source: UInt16


class OrderChoiceStep(ProtocolModel):
    kind: Literal["order"]
    role: UInt16
    label: str
    candidates: CandidateSource


class PaymentChoiceStep(ProtocolModel):
    kind: Literal["payment"]
    role: UInt16
    label: str
    plans: CandidateSource
    allow_auto: bool


# compatibility: remove in 0.4.0 (experience-v1 compound choice fields)
ChoiceStep: TypeAlias = Annotated[
    SelectChoiceStep
    | NumberChoiceStep
    | AssignChoiceStep
    | OrderChoiceStep
    | PaymentChoiceStep,
    Field(discriminator="kind"),
]


class DecisionObjectView(ProtocolModel):
    entity_id: UInt32
    subject: SubjectRef
    display_id: UInt32
    label: str


class DecisionTargetView(ProtocolModel):
    clause: UInt32
    object: DecisionObjectView


class PaidView(ProtocolModel):
    """One object's payment toward the pending cost, and what remains of it."""

    phrase: str
    object: DecisionObjectView | None = Field(
        default=None, exclude_if=lambda value: value is None
    )


class KeepTargetView(ProtocolModel):
    target: DecisionObjectView | None


class RetargetStackView(ProtocolModel):
    kind: Literal["stack"]
    id: UInt64
    label: str


class RetargetCopyView(ProtocolModel):
    kind: Literal["copy"]
    label: str
    original: UInt64 | None = Field(
        default=None, exclude_if=lambda value: value is None
    )


RetargetSubjectView: TypeAlias = Annotated[
    RetargetStackView | RetargetCopyView, Field(discriminator="kind")
]


class RetargetView(ProtocolModel):
    subject: RetargetSubjectView
    chosen: list[DecisionObjectView | None]
    keep: KeepTargetView | None = Field(
        default=None, exclude_if=lambda value: value is None
    )


class ManaProgressView(ProtocolModel):
    model_config = ConfigDict(frozen=True, strict=True)

    remaining: str
    floating: str


class DecisionContextView(ProtocolModel):
    pending: list[str] = Field(default_factory=list, exclude_if=lambda value: not value)
    recent_facts: list[str]
    actor: UInt8
    stage: str
    instruction: str
    source: DecisionObjectView | None
    targets: list[DecisionTargetView]
    reserved_sacrifice: DecisionObjectView | None
    mana_cost: str | None
    mana_progress: ManaProgressView | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    life_cost: int | None = Field(default=None, exclude_if=lambda value: value is None)
    chosen_mode: UInt32 | None
    # The spell or activated ability `source` names is being announced, so it
    # is on the stack by the rules (CR 601.2a, 602.2a) while its costs are paid.
    announcing: Literal["spell", "activated_ability"] | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    # Contributions paid or reserved for the pending cost, in chosen order.
    paid: list[PaidView] = Field(
        default_factory=list, exclude_if=lambda value: not value
    )
    copy_order: list[DecisionObjectView] = Field(
        default_factory=list, exclude_if=lambda value: not value
    )
    retarget: RetargetView | None = Field(
        default=None, exclude_if=lambda value: value is None
    )


class OfferSubjectView(ProtocolModel):
    role: str
    object: DecisionObjectView


class InteractionOffer(ProtocolModel):
    subjects: list[OfferSubjectView] = Field(
        default_factory=list, exclude_if=lambda value: not value
    )
    # Live in-zone copies folded into this offer (omitted when empty); folded
    # sideboard LearnTakeLesson copies stay engine-internal for lowering.
    aliases: list[SubjectRef] = Field(
        default_factory=list, exclude_if=lambda value: not value
    )
    id: UInt32
    actor: UInt8
    verb: OfferVerb
    source: SubjectRef | None
    label: str
    help: str | None
    choices: list[ChoiceStep]
    confirm_label: str
    action_type: str
    focus: list[UInt32]


class CandidatesChoiceAnswer(ProtocolModel):
    kind: Literal["candidates"]
    role: UInt16
    candidates: list[UInt32]


class NumberChoiceAnswer(ProtocolModel):
    kind: Literal["number"]
    role: UInt16
    value: Int32


class AssignmentsChoiceAnswer(ProtocolModel):
    kind: Literal["assignments"]
    role: UInt16
    pairs: list[tuple[UInt32, UInt32]]


class OrderChoiceAnswer(ProtocolModel):
    kind: Literal["order"]
    role: UInt16
    candidates: list[UInt32]


class PaymentChoiceAnswer(ProtocolModel):
    kind: Literal["payment"]
    role: UInt16
    plan: str


# compatibility: remove in 0.4.0 (experience-v1 compound choice fields)
ChoiceAnswer: TypeAlias = Annotated[
    CandidatesChoiceAnswer
    | NumberChoiceAnswer
    | AssignmentsChoiceAnswer
    | OrderChoiceAnswer
    | PaymentChoiceAnswer,
    Field(discriminator="kind"),
]


class Command(ProtocolModel):
    command_id: str
    match_id: str
    expected_revision: UInt64
    prompt_id: UInt64
    offer_id: UInt32
    answers: list[ChoiceAnswer]


class PromptView(ProtocolModel):
    id: UInt64
    actor: UInt8
    kind: str
    title: str
    instruction: str


class AuthorityStatus(str, Enum):
    READY = "ready"
    THINKING = "thinking"
    RESOLVING = "resolving"
    RECONNECTING = "reconnecting"
    GAME_OVER = "game_over"


class LegacyCardTypesView(ProtocolModel):
    is_creature: bool
    is_land: bool
    is_spell: bool
    is_artifact: bool
    is_enchantment: bool
    is_planeswalker: bool
    is_battle: bool


class LegacyCastPermissionView(ProtocolModel):
    player_id: UInt32
    cost: str | None = Field(default=None, exclude_if=lambda value: value is None)
    this_turn: bool = Field(default=False, exclude_if=lambda value: not value)
    through_next_turn: bool = Field(default=False, exclude_if=lambda value: not value)
    own_turn_only: bool = Field(default=False, exclude_if=lambda value: not value)
    after_turn: UInt32 | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    source_permanent_id: UInt32 | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    flash: bool = Field(default=False, exclude_if=lambda value: not value)
    any_mana: bool = Field(default=False, exclude_if=lambda value: not value)
    waterbend: bool = Field(default=False, exclude_if=lambda value: not value)
    foretold: bool = Field(default=False, exclude_if=lambda value: not value)
    flashback: bool = Field(default=False, exclude_if=lambda value: not value)
    follows_source_controller: bool = Field(
        default=False, exclude_if=lambda value: not value
    )
    harmonize: bool = Field(default=False, exclude_if=lambda value: not value)
    on_adventure: bool = Field(default=False, exclude_if=lambda value: not value)
    prepared: bool = Field(default=False, exclude_if=lambda value: not value)
    face_down: bool = Field(default=False, exclude_if=lambda value: not value)
    play_lands: bool = Field(default=False, exclude_if=lambda value: not value)
    pay_life: bool = Field(default=False, exclude_if=lambda value: not value)
    put_lore_counter_on_source: bool = Field(
        default=False, exclude_if=lambda value: not value
    )
    until_your_next_end_step: bool = Field(
        default=False, exclude_if=lambda value: not value
    )
    one_of: bool = Field(default=False, exclude_if=lambda value: not value)
    condition: str | None = Field(default=None, exclude_if=lambda value: value is None)
    cost_increase: str | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    lands_enter_tapped: bool = Field(default=False, exclude_if=lambda value: not value)
    warped: bool = Field(default=False, exclude_if=lambda value: not value)


class LegacyRestrictedManaView(ProtocolModel):
    except_nonartifact_spells: bool = Field(
        default=False, exclude_if=lambda value: not value
    )
    spells: list[str] = Field(default_factory=list, exclude_if=lambda value: not value)
    abilities: list[str] = Field(
        default_factory=list, exclude_if=lambda value: not value
    )
    mana: tuple[Int32, Int32, Int32, Int32, Int32, Int32]


class PlayerTurnHistoryView(ProtocolModel):
    attacked: bool = Field(default=False, exclude_if=lambda value: not value)
    permanents_sacrificed: UInt32 = Field(default=0, exclude_if=lambda value: not value)
    land_entered: bool = Field(default=False, exclude_if=lambda value: not value)
    cards_drawn: UInt32 = Field(default=0, exclude_if=lambda value: not value)
    bent: UInt32 = Field(default=0, exclude_if=lambda value: not value)
    life_gains: UInt32 = Field(default=0, exclude_if=lambda value: not value)
    mana_spent_casting: UInt32 = Field(default=0, exclude_if=lambda value: not value)
    life_gained: UInt32 = Field(default=0, exclude_if=lambda value: not value)
    creatures_died: UInt32 = Field(default=0, exclude_if=lambda value: not value)
    permanents_left: UInt32 = Field(default=0, exclude_if=lambda value: not value)
    nonland_permanents_left: UInt32 = Field(
        default=0, exclude_if=lambda value: not value
    )
    warped_this_turn: bool = Field(default=False, exclude_if=lambda value: not value)
    loyalty_abilities_activated: UInt32 = Field(
        default=0, exclude_if=lambda value: not value
    )
    speed_trigger_fired: bool = Field(default=False, exclude_if=lambda value: not value)
    exhaust_abilities_activated: UInt32 = Field(
        default=0, exclude_if=lambda value: not value
    )
    cards_discarded: UInt32 = Field(default=0, exclude_if=lambda value: not value)
    cards_from_library_to_graveyard: UInt32 = Field(
        default=0, exclude_if=lambda value: not value
    )
    scried: bool = Field(default=False, exclude_if=lambda value: not value)
    surveilled: bool = Field(default=False, exclude_if=lambda value: not value)
    flipped_coin: bool = Field(default=False, exclude_if=lambda value: not value)
    plays_outside_hand: UInt32 = Field(default=0, exclude_if=lambda value: not value)
    cards_left_graveyard: UInt32 = Field(default=0, exclude_if=lambda value: not value)
    cards_put_into_exile: UInt32 = Field(default=0, exclude_if=lambda value: not value)
    tokens_created: UInt32 = Field(default=0, exclude_if=lambda value: not value)
    dilemmas_faced: UInt32 = Field(default=0, exclude_if=lambda value: not value)
    permanents_returned_to_hand: UInt32 = Field(
        default=0, exclude_if=lambda value: not value
    )
    proliferated: bool = Field(default=False, exclude_if=lambda value: not value)
    counters_put_on_creatures: UInt32 = Field(
        default=0, exclude_if=lambda value: not value
    )
    plus_one_counters_put_on_creatures: UInt32 = Field(
        default=0, exclude_if=lambda value: not value
    )
    searched_library: bool = Field(default=False, exclude_if=lambda value: not value)
    noncombat_damage_taken: UInt32 = Field(
        default=0, exclude_if=lambda value: not value
    )
    combat_damage_taken: UInt32 = Field(default=0, exclude_if=lambda value: not value)
    equip_abilities_activated: UInt32 = Field(
        default=0, exclude_if=lambda value: not value
    )
    max_attack_batch_power: UInt32 = Field(
        default=0, exclude_if=lambda value: not value
    )
    combat_phases: UInt32 = Field(default=0, exclude_if=lambda value: not value)
    end_steps: UInt32 = Field(default=0, exclude_if=lambda value: not value)
    life_lost: UInt32 = Field(default=0, exclude_if=lambda value: not value)


class LegacyCardView(ProtocolModel):
    printed_loyalty: Int32 | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    text_box: str = Field(default="", exclude_if=lambda value: not value)
    id: UInt32
    registry_key: UInt32
    definition_key: str | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    name: str
    zone: str
    owner_id: UInt32
    power: Int32
    toughness: Int32
    mana_value: Int32
    types: LegacyCardTypesView
    face_down: bool = Field(default=False, exclude_if=lambda value: not value)
    drawn_this_turn: bool = Field(default=False, exclude_if=lambda value: not value)
    put_into_graveyard_this_turn: bool = Field(default=False, exclude_if=lambda value: not value)
    from_battlefield_this_turn: bool = Field(default=False, exclude_if=lambda value: not value)
    discarded_this_turn: bool = Field(default=False, exclude_if=lambda value: not value)
    cast_permissions: list[LegacyCastPermissionView] = Field(
        default_factory=list, exclude_if=lambda value: not value
    )
    cast_permission: LegacyCastPermissionView | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    x: Int32 | None = Field(default=None, exclude_if=lambda value: value is None)
    counters: dict[str, Int32] = Field(
        default_factory=dict, exclude_if=lambda value: not value
    )
    chosen_creature_type: str | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    # Effective colors when a global effect adds one (CR 613.1e).
    colors: list[str] | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    effects: list["ContinuousEffectView"] = Field(
        default_factory=list, exclude_if=lambda value: not value
    )


class ContinuousEffectView(ProtocolModel):
    """One continuous-effect record on a permanent or player (CR 611, 613)."""

    modification: str
    description: str | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    power: Int32 | None = Field(default=None, exclude_if=lambda value: value is None)
    toughness: Int32 | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    amount: Int32 | None = Field(default=None, exclude_if=lambda value: value is None)
    keywords: list[str] = Field(
        default_factory=list, exclude_if=lambda value: not value
    )
    subtypes: list[str] = Field(
        default_factory=list, exclude_if=lambda value: not value
    )
    color: str | None = Field(default=None, exclude_if=lambda value: value is None)
    duration: str
    source: str | None = Field(default=None, exclude_if=lambda value: value is None)
    timestamp: UInt32


class CopyView(ProtocolModel):
    """A copy effect: the printed card it copies and its exceptions (CR 707.9b)."""

    name: str
    exceptions: list[ContinuousEffectView] = Field(
        default_factory=list, exclude_if=lambda value: not value
    )


class AbilityGrantView(ProtocolModel):
    effect_timestamp: UInt32 | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    source: str | None = Field(default=None, exclude_if=lambda value: value is None)
    counter: bool = Field(default=False, exclude_if=lambda value: not value)


class KeywordAbilityView(ProtocolModel):
    source: str | None = Field(default=None, exclude_if=lambda value: value is None)
    effect_timestamp: UInt32 | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    label: str
    granted: bool = Field(default=False, exclude_if=lambda value: not value)


class PermanentRestriction(str, Enum):
    CANT_BE_BLOCKED = "cant_be_blocked"
    CANT_BLOCK = "cant_block"
    CANT_ATTACK_OR_BLOCK = "cant_attack_or_block"
    DOESNT_UNTAP = "doesnt_untap"
    MUST_ATTACK = "must_attack"
    CANT_ATTACK_ALONE = "cant_attack_alone"
    CANT_ATTACK = "cant_attack"
    CANT_BECOME_UNTAPPED = "cant_become_untapped"
    MIN_BLOCKERS = "min_blockers"
    CANT_HAVE_COUNTERS_PUT_ON_IT = "cant_have_counters_put_on_it"
    CANT_BE_SACRIFICED = "cant_be_sacrificed"
    CANT_BE_BEAMED_UP = "cant_be_beamed_up"


class RestrictionView(ProtocolModel):
    kind: PermanentRestriction
    source: str | None = Field(default=None, exclude_if=lambda value: value is None)
    amount: UInt32 | None = Field(default=None, exclude_if=lambda value: value is None)


class LegacyPermanentView(ProtocolModel):
    # Effective colors when a layer changes the copiable colors. An empty list means colorless.
    colors: list[str] | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    definition_key: str | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    printed_loyalty: Int32 | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    keyword_grants: dict[str, AbilityGrantView] | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    keyword_abilities: list[KeywordAbilityView] = Field(
        default_factory=list, exclude_if=lambda value: not value
    )
    remaining_activated_abilities: list[KeywordAbilityView] = Field(
        default_factory=list, exclude_if=lambda value: not value
    )
    attacks_despite_defender: bool = Field(
        default=False, exclude_if=lambda value: not value
    )
    restrictions: list[RestrictionView] = Field(
        default_factory=list, exclude_if=lambda value: not value
    )
    types: LegacyCardTypesView | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    is_token: bool | None = Field(default=None, exclude_if=lambda value: value is None)
    chosen: str | None = Field(default=None, exclude_if=lambda value: value is None)
    temp_subtypes: list[str] = Field(
        default_factory=list, exclude_if=lambda value: not value
    )
    exile_if_dies_this_turn: bool = Field(
        default=False, exclude_if=lambda value: not value
    )
    transforms: UInt32 = Field(default=0, exclude_if=lambda value: not value)
    back_face_up: bool | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    exhausted_abilities: UInt32 = Field(default=0, exclude_if=lambda value: not value)
    power_up_activations: UInt32 = Field(default=0, exclude_if=lambda value: not value)
    phased_out: bool = Field(default=False, exclude_if=lambda value: not value)
    designations: list[str] = Field(
        default_factory=list, exclude_if=lambda value: not value
    )
    class_level: UInt8 = Field(default=0, exclude_if=lambda value: not value)
    chosen_modes: list[UInt32] = Field(
        default_factory=list, exclude_if=lambda value: not value
    )
    loyalty_activated_this_turn: bool = Field(
        default=False, exclude_if=lambda value: not value
    )
    once_each_turn_used: UInt32 = Field(default=0, exclude_if=lambda value: not value)
    granted_firebending: UInt32 = Field(default=0, exclude_if=lambda value: not value)
    text_box: str = Field(default="", exclude_if=lambda value: not value)
    id: UInt32
    name: str | None
    controller_id: UInt32
    tapped: bool
    damage: Int32
    summoning_sick: bool
    power: Int32 | None
    toughness: Int32 | None
    base_power: Int32 | None
    base_toughness: Int32 | None
    plus1_counters: UInt32
    counters: dict[str, UInt32] = Field(
        default_factory=dict, exclude_if=lambda value: not value
    )
    counters_put_this_turn: list[str] = Field(
        default_factory=list,
        exclude_if=lambda value: not value,
        description="Counter kinds its controller put on it this turn (CR 122.6).",
    )
    attached_to: UInt32 | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    creature_types: list[str] | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    is_granted_land: bool = Field(default=False, exclude_if=lambda value: not value)
    blocked: bool = Field(default=False, exclude_if=lambda value: not value)
    entry_controller_id: UInt32 | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    first_strike_participant: bool = Field(
        default=False, exclude_if=lambda value: not value
    )
    dealt_combat_damage: bool = Field(default=False, exclude_if=lambda value: not value)
    attacking: bool = Field(default=False, exclude_if=lambda value: not value)
    attacked_permanent: UInt32 | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    blocking: UInt32 | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    hexproof_from: list[str] = Field(
        default_factory=list, exclude_if=lambda value: not value
    )
    protection_from: list[str] = Field(
        default_factory=list, exclude_if=lambda value: not value
    )
    abilities_lost: bool = Field(default=False, exclude_if=lambda value: not value)
    face_down: bool = Field(default=False, exclude_if=lambda value: not value)
    keywords: list[str] = Field(
        default_factory=list, exclude_if=lambda value: not value
    )
    combat_damage_to_players: list[UInt8] = Field(
        default_factory=list, exclude_if=lambda value: not value
    )
    damaged_permanents: list[UInt32] = Field(
        default_factory=list, exclude_if=lambda value: not value
    )
    crewed_vehicles: list[UInt32] = Field(
        default_factory=list, exclude_if=lambda value: not value
    )
    chosen_permanents: list[UInt32] = Field(
        default_factory=list, exclude_if=lambda value: not value
    )
    ability_resolutions: list[tuple[UInt32, UInt32]] = Field(
        default_factory=list, exclude_if=lambda value: not value
    )
    activation_resolutions: list[tuple[UInt32, UInt32]] = Field(
        default_factory=list, exclude_if=lambda value: not value
    )
    used_abilities: list[UInt32] = Field(
        default_factory=list, exclude_if=lambda value: not value
    )
    attacked_this_turn: bool = Field(default=False, exclude_if=lambda value: not value)
    kicked: bool = Field(default=False, exclude_if=lambda value: not value)
    cast_with: str | None = Field(default=None, exclude_if=lambda value: value is None)
    entered_this_turn: bool = Field(default=False, exclude_if=lambda value: not value)
    dealt_damage_this_turn: bool = Field(
        default=False, exclude_if=lambda value: not value
    )
    effects: list[ContinuousEffectView] = Field(
        default_factory=list, exclude_if=lambda value: not value
    )
    copy_of: CopyView | None = Field(
        default=None, exclude_if=lambda value: value is None
    )


class SideboardCardView(ProtocolModel):
    text_box: str = Field(default="", exclude_if=lambda value: not value)
    candidate_id: UInt32
    owner_id: UInt32
    registry_key: UInt32
    name: str


class PooledManaView(ProtocolModel):
    mana: tuple[Int32, Int32, Int32, Int32, Int32, Int32]
    effect: str | None = Field(default=None, exclude_if=lambda value: value is None)
    restriction: str | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    combat: bool
    expiry: Literal["step", "end_of_combat", "end_of_turn"] = Field(
        default="step", exclude_if=lambda value: value == "step"
    )


class LegacyPlayerView(ProtocolModel):
    pooled_mana_classes: list[PooledManaView] = Field(
        default_factory=list, exclude_if=lambda value: not value
    )

    mana: tuple[Int32, Int32, Int32, Int32, Int32, Int32] | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    lesson_mana: tuple[Int32, Int32, Int32, Int32, Int32, Int32] | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    restricted_mana: list[LegacyRestrictedManaView] = Field(
        default_factory=list, exclude_if=lambda value: not value
    )
    spent_graveyard_types: list[tuple[UInt32, str]] = Field(
        default_factory=list, exclude_if=lambda value: not value
    )
    combat_damage_sources: list[tuple[UInt32 | None, bool]] = Field(
        default_factory=list, exclude_if=lambda value: not value
    )
    hand_only_until: UInt32 | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    no_maximum_hand_size: bool = Field(
        default=False, exclude_if=lambda value: not value
    )
    enduring_story: bool = Field(default=False, exclude_if=lambda value: not value)
    speed: UInt8 = Field(default=0, exclude_if=lambda value: not value)
    combat_mana: Int32 | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    inspected: list[LegacyCardView] = Field(
        default_factory=list, exclude_if=lambda value: not value
    )
    player_index: UInt8
    id: UInt32
    is_active: bool
    is_agent: bool
    counters: dict[str, Int32] = Field(
        default_factory=dict, exclude_if=lambda value: not value
    )
    life: Int32
    zone_counts: dict[str, UInt32]
    library_count: UInt32
    known_hand: dict[str, UInt32] = Field(
        default_factory=dict, exclude_if=lambda value: not value
    )
    known_library: dict[str, UInt32] = Field(
        default_factory=dict, exclude_if=lambda value: not value
    )
    # Decklist counts, present only when the frame's viewer knows this
    # player's decklist. Absent means hidden; {} means known and empty.
    main_counts: dict[str, UInt32] | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    unseen_counts: dict[str, UInt32] | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    sideboard_counts: dict[str, UInt32] | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    remaining_sideboard_counts: dict[str, UInt32] | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    sideboard: list[SideboardCardView] = Field(
        default_factory=list, exclude_if=lambda value: not value
    )
    hand_hidden_count: UInt32 | None = Field(
        default=None,
        exclude_if=lambda value: value is None,
    )
    keeps_red_mana: bool = Field(default=False, exclude_if=lambda value: not value)
    turn_history: PlayerTurnHistoryView = Field(
        default_factory=PlayerTurnHistoryView,
        exclude_if=lambda value: value == PlayerTurnHistoryView(),
    )
    noncombat_damage_taken_last_turn: UInt32 = Field(
        default=0, exclude_if=lambda value: not value
    )
    spells_cast: UInt32 = Field(default=0, exclude_if=lambda value: not value)
    spells_cast_last_turn: UInt32 = Field(default=0, exclude_if=lambda value: not value)
    extra_turns: UInt32 = Field(default=0, exclude_if=lambda value: not value)
    extra_turns_begun: UInt32 = Field(default=0, exclude_if=lambda value: not value)
    cast_in_earlier_turn: bool = Field(default=False, exclude_if=lambda value: not value)
    additional_combats: UInt32 = Field(default=0, exclude_if=lambda value: not value)
    additional_upkeep_steps: UInt32 = Field(
        default=0, exclude_if=lambda value: not value
    )
    additional_end_steps: UInt32 = Field(default=0, exclude_if=lambda value: not value)
    hexproof: bool = Field(default=False, exclude_if=lambda value: not value)
    no_maximum_hand_size: bool = Field(
        default=False, exclude_if=lambda value: not value
    )
    enduring_story: bool = Field(default=False, exclude_if=lambda value: not value)
    speed: UInt8 = Field(default=0, exclude_if=lambda value: not value)
    effects: list[ContinuousEffectView] = Field(
        default_factory=list, exclude_if=lambda value: not value
    )
    hand: list[LegacyCardView]
    graveyard: list[LegacyCardView]
    command: list[LegacyCardView] = Field(
        default_factory=list, exclude_if=lambda value: not value
    )
    exile: list[LegacyCardView]
    stack: list[LegacyCardView]
    battlefield: list[LegacyPermanentView]


class LegacyTurnView(ProtocolModel):
    creature_died_this_turn: bool = Field(
        default=False, exclude_if=lambda value: not value
    )
    day_night: Literal["day", "night"] | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    turn_number: UInt32
    phase: str
    step: str
    active_player_id: UInt32
    agent_player_id: UInt32
    last_turn_player_id: UInt32 | None = Field(
        default=None, exclude_if=lambda value: value is None
    )


class StackEntryView(ProtocolModel):
    mana_spent: UInt32 = Field(default=0, exclude_if=lambda value: not value)
    combat_damage_to_players: list[UInt8] = Field(
        default_factory=list, exclude_if=lambda value: not value
    )
    ability_resolutions: UInt32 = Field(default=0, exclude_if=lambda value: not value)
    id: UInt64
    kind: str
    controller: UInt8
    label: str
    # A spell's object id: the `id` of its card in the owner's `stack` list.
    object_id: UInt32 | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    source_permanent: UInt32 | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    # An ability's source while that exact appearance is in a public zone,
    # a spell on the stack included: the `id` the board draws for it.
    source_object: UInt32 | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    ability_index: UInt32 | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    chosen_mode: UInt32 | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    # What the spell or ability targets, in the order chosen.
    targets: list[SubjectRef] = Field(
        default_factory=list, exclude_if=lambda value: not value
    )
    x: UInt32 | None = Field(default=None, exclude_if=lambda value: value is None)
    # The player or permanent a Sneak spell enters attacking (CR 702.190b).
    sneak_defender: SubjectRef | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    # A prepare spell, including copies of a prepare spell.
    from_prepared: bool = Field(default=False, exclude_if=lambda value: not value)
    # A spell cast with flashback, exiled as it leaves the stack.
    flashback: bool = Field(default=False, exclude_if=lambda value: not value)
    # The keyword whose alternative cost paid for the spell, such as `Harmonize`.
    cast_with: str | None = Field(default=None, exclude_if=lambda value: value is None)
    # The creature type chosen as the spell was cast.
    chosen_creature_type: str | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    # Effective colors when a global effect adds one (CR 613.1e).
    colors: list[str] | None = Field(
        default=None, exclude_if=lambda value: value is None
    )


class PlayerControlView(ProtocolModel):
    player: UInt8
    controller: UInt8
    whole_turn: bool
    active: bool
    effective: bool


class CombatView(ProtocolModel):
    player_index: UInt32
    attackers: str | None = Field(default=None, exclude_if=lambda value: value is None)
    followed_by_main: bool = Field(default=False, exclude_if=lambda value: not value)
    after_main: bool = Field(default=False, exclude_if=lambda value: not value)


class ScheduleView(ProtocolModel):
    """Committed native scheduling, in execution order within each domain."""

    extra_turns: list[UInt32]
    resume_with: UInt32 | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    current_combat: CombatView | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    additional_combats: list[CombatView]
    additional_upkeep_steps: UInt32 = Field(
        default=0, exclude_if=lambda value: not value
    )
    additional_end_steps: UInt32 = Field(default=0, exclude_if=lambda value: not value)


class LegacyHeroObservation(ProtocolModel):
    schedule: ScheduleView | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    player_controls: list[PlayerControlView] | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    stack_objects: list[StackEntryView] | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    decision_context: DecisionContextView | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    definition_names: dict[str, str] = Field(
        default_factory=dict, exclude_if=lambda value: not value
    )
    game_over: bool
    won: bool
    turn: LegacyTurnView
    agent: LegacyPlayerView
    opponent: LegacyPlayerView

    @model_validator(mode="after")
    def validate_context_owner(self) -> "LegacyHeroObservation":
        if (
            self.decision_context is not None
            and self.decision_context.actor != self.agent.player_index
            and (
                self.decision_context.pending
                or self.decision_context.source is not None
                or self.decision_context.targets
                or self.decision_context.reserved_sacrifice is not None
                or self.decision_context.mana_cost is not None
                or self.decision_context.mana_progress is not None
                or self.decision_context.life_cost is not None
                or self.decision_context.chosen_mode is not None
                or self.decision_context.announcing is not None
                or self.decision_context.paid
                or self.decision_context.copy_order
                or self.decision_context.retarget is not None
            )
        ):
            raise ValueError("decision context is not oriented to its acting viewer")
        return self


class StopsConfig(ProtocolModel):
    my: list[str]
    opponent: list[str]
    stop_on_stack: bool
    auto_pass: bool


class DeckNames(ProtocolModel):
    hero: str
    villain: str


class AssetPackReference(ProtocolModel):
    id: str
    version: str
    manifest_sha256: str


class ExperienceFrame(ProtocolModel):
    protocol: Literal[1]
    match_id: str
    revision: UInt64
    frame_hash: str
    content_hash: str
    asset_manifest_hash: str
    status: AuthorityStatus
    prompt: PromptView | None
    projection: LegacyHeroObservation
    offers: list[InteractionOffer]
    winner: UInt8 | None
    action_space: str
    stops: StopsConfig
    deck_names: DeckNames | None = Field(
        default=None,
        exclude_if=lambda value: value is None,
    )
    asset_pack: AssetPackReference | None = Field(
        default=None,
        exclude_if=lambda value: value is None,
    )
    log: list[str] | None = Field(
        default=None,
        exclude_if=lambda value: value is None,
    )
    auto_passed: UInt32 | None = Field(
        default=None,
        exclude_if=lambda value: value is None,
    )


class PresentationImportance(str, Enum):
    AMBIENT = "ambient"
    NORMAL = "normal"
    EMPHASIZED = "emphasized"
    CRITICAL = "critical"


class CastPresentation(ProtocolModel):
    kind: Literal["cast"]
    object: ObjectRenderId
    controller: UInt8
    stack: UInt64


class TargetedPresentation(ProtocolModel):
    kind: Literal["targeted"]
    source: SubjectRef
    target: SubjectRef


class ResolvedPresentation(ProtocolModel):
    kind: Literal["resolved"]
    stack: UInt64


class DamagePresentation(ProtocolModel):
    kind: Literal["damage"]
    source: SubjectRef | None
    target: SubjectRef
    amount: Int32


class DestroyedPresentation(ProtocolModel):
    kind: Literal["destroyed"]
    objects: list[ObjectRenderId]


class DiedPresentation(ProtocolModel):
    kind: Literal["died"]
    objects: list[ObjectRenderId]


class AttackGroupPresentation(ProtocolModel):
    kind: Literal["attack_group"]
    attackers: list[ObjectRenderId]
    defender: SubjectRef


class BlockedPresentation(ProtocolModel):
    kind: Literal["blocked"]
    attacker: ObjectRenderId
    blockers: list[ObjectRenderId]


class TurnStartedPresentation(ProtocolModel):
    kind: Literal["turn_started"]
    player: UInt8
    turn_number: UInt32


class LandPlayedPresentation(ProtocolModel):
    kind: Literal["land_played"]
    object: ObjectRenderId
    player: UInt8


class DrewPresentation(ProtocolModel):
    kind: Literal["drew"]
    player: UInt8
    object: ObjectRenderId | None = Field(default=None, exclude_if=lambda v: v is None)


class MillSkippedPresentation(ProtocolModel):
    kind: Literal["mill_skipped"]
    player: UInt8
    count: UInt32


class MilledPresentation(ProtocolModel):
    kind: Literal["milled"]
    player: UInt8
    objects: list[ObjectRenderId]


class DiscardedPresentation(ProtocolModel):
    kind: Literal["discarded"]
    objects: list[ObjectRenderId]
    player: UInt8


class RevealedPresentation(ProtocolModel):
    kind: Literal["revealed"]
    cards: list[str]
    player: UInt8


class ActivatedPresentation(ProtocolModel):
    kind: Literal["activated"]
    source: ObjectRenderId
    controller: UInt8
    stack: UInt64


class TriggeredPresentation(ProtocolModel):
    kind: Literal["triggered"]
    source: ObjectRenderId
    controller: UInt8
    stack: UInt64


class AbilityResolvedPresentation(ProtocolModel):
    kind: Literal["ability_resolved"]
    source: ObjectRenderId
    stack: UInt64


class CounteredPresentation(ProtocolModel):
    kind: Literal["countered"]
    stack: UInt64


class PassedPresentation(ProtocolModel):
    kind: Literal["passed"]
    player: UInt8


class CountersPresentation(ProtocolModel):
    kind: Literal["counters"]
    object: ObjectRenderId
    counter: str
    count: Int32
    total: Int32


class SearchedPresentation(ProtocolModel):
    kind: Literal["searched"]
    player: UInt8


class LookedPresentation(ProtocolModel):
    kind: Literal["looked"]
    player: UInt8
    action: Literal["scry", "surveil"]


class SacrificedPresentation(ProtocolModel):
    kind: Literal["sacrificed"]
    objects: list[ObjectRenderId]
    player: UInt8


class LostPresentation(ProtocolModel):
    kind: Literal["lost"]
    player: UInt8


class LifePresentation(ProtocolModel):
    kind: Literal["life"]
    player: UInt8
    amount: Int32
    total: Int32


class ExiledPresentation(ProtocolModel):
    kind: Literal["exiled"]
    objects: list[ObjectRenderId]


class DayNightPresentation(ProtocolModel):
    kind: Literal["day_night"]
    to: Literal["day", "night"]


class TokenCreatedPresentation(ProtocolModel):
    kind: Literal["token_created"]
    objects: list[ObjectRenderId]
    player: UInt8


class PtChangedPresentation(ProtocolModel):
    kind: Literal["pt_changed"]
    objects: list[ObjectRenderId]
    power: Int32
    toughness: Int32


class ControlChangedPresentation(ProtocolModel):
    kind: Literal["control_changed"]
    object: ObjectRenderId
    controller: UInt8
    returned: bool


PresentationKind: TypeAlias = Annotated[
    CastPresentation
    | TargetedPresentation
    | ResolvedPresentation
    | DamagePresentation
    | DestroyedPresentation
    | DiedPresentation
    | AttackGroupPresentation
    | BlockedPresentation
    | TurnStartedPresentation
    | LandPlayedPresentation
    | DrewPresentation
    | MillSkippedPresentation
    | MilledPresentation
    | DiscardedPresentation
    | RevealedPresentation
    | ActivatedPresentation
    | TriggeredPresentation
    | AbilityResolvedPresentation
    | CounteredPresentation
    | PassedPresentation
    | CountersPresentation
    | SearchedPresentation
    | LookedPresentation
    | SacrificedPresentation
    | LostPresentation
    | LifePresentation
    | ExiledPresentation
    | DayNightPresentation
    | TokenCreatedPresentation
    | PtChangedPresentation
    | ControlChangedPresentation,
    Field(discriminator="kind"),
]

PresentationRule: TypeAlias = Literal[
    "draw_step",
    "cleanup",
    "lethal_damage",
    "zero_toughness",
    "zero_loyalty",
    "zero_defense",
    "legend_rule",
    "unattached_aura",
    "role_rule",
    "zero_life",
    "empty_library",
    "poison",
    "illegal_targets",
]


class PresentationLabels(ProtocolModel):
    objects: dict[str, str] = Field(default_factory=dict, exclude_if=lambda v: not v)
    stacks: dict[str, str] = Field(default_factory=dict, exclude_if=lambda v: not v)
    object_keys: dict[str, str] = Field(default_factory=dict, exclude_if=lambda v: not v)
    stack_keys: dict[str, str] = Field(default_factory=dict, exclude_if=lambda v: not v)


class PresentationEvent(ProtocolModel):
    labels: PresentationLabels | None = Field(
        default=None, exclude_if=lambda v: v is None
    )
    seq: UInt64
    from_revision: UInt64
    to_revision: UInt64
    caused_by: str | None
    group: UInt64
    importance: PresentationImportance
    suggested_ms: UInt32
    sound: str | None
    kind: PresentationKind
    cause: UInt64 | None = Field(default=None, exclude_if=lambda value: value is None)
    rule: PresentationRule | None = Field(
        default=None, exclude_if=lambda value: value is None
    )


class CommandReceipt(ProtocolModel):
    command_id: str
    actor: UInt8
    accepted_at: UInt64
    resulting_revision: UInt64
    resulting_frame_hash: str


class RecoveryReason(str, Enum):
    INITIAL_CONNECT = "initial_connect"
    EXPLICIT_RESYNC = "explicit_resync"
    REVISION_GAP = "revision_gap"
    RECONNECT = "reconnect"
    DUPLICATE_COMMAND = "duplicate_command"
    STALE_COMMAND = "stale_command"
    AUTHORITY_RESTART = "authority_restart"


class RecoveryEnvelope(ProtocolModel):
    protocol: Literal[1]
    engine_version: str
    content_hash: str
    asset_manifest_hash: str
    reason: RecoveryReason
    frame: ExperienceFrame
    presentation_cursor: UInt64
    presentation_tail: list[PresentationEvent]
    accepted_commands: list[CommandReceipt]
    replay_cursor: UInt64
    checkpoint: str | None


class ProtocolV1ConformanceBundle(ProtocolModel):
    recovery: RecoveryEnvelope
    command: Command
