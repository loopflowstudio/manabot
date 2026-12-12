//! Rust-owned wire types for the protocol-v1 Python adapter.
//!
//! These types intentionally describe the narrow experience boundary, not
//! `GameState` or the learning observation ABI. The current frame projection
//! remains the legacy hero observation while the semantic table projection is
//! developed; that transitional shape is named explicitly below.

use std::collections::BTreeMap;

use schemars::JsonSchema;
use serde::{de, Deserialize, Deserializer, Serialize};

use crate::state::ability::DayNight;
use crate::state::player::is_zero_speed;

macro_rules! numeric_id {
    ($name:ident, $inner:ty) => {
        #[derive(
            Clone,
            Copy,
            Debug,
            Deserialize,
            Eq,
            Hash,
            JsonSchema,
            Ord,
            PartialEq,
            PartialOrd,
            Serialize,
        )]
        #[serde(transparent)]
        pub struct $name(pub $inner);
    };
}

macro_rules! string_id {
    ($name:ident) => {
        #[derive(
            Clone, Debug, Deserialize, Eq, Hash, JsonSchema, Ord, PartialEq, PartialOrd, Serialize,
        )]
        #[serde(transparent)]
        pub struct $name(pub String);
    };
}

/// A nullable wire value whose key must still be present.
///
/// Serde otherwise treats a missing ``Option`` field as ``None``, and schemars
/// marks it optional. This transparent wrapper keeps null on the wire while
/// making presence part of the generated contract.
#[derive(Clone, Debug, Deserialize, JsonSchema, Serialize)]
#[serde(transparent)]
#[schemars(transparent)]
pub struct RequiredNullable<T>(pub Option<T>);

impl<T> RequiredNullable<T> {
    pub fn as_ref(&self) -> Option<&T> {
        self.0.as_ref()
    }
}

fn deserialize_required_nullable<'de, D, T>(
    deserializer: D,
) -> Result<RequiredNullable<T>, D::Error>
where
    D: Deserializer<'de>,
    T: Deserialize<'de>,
{
    Option::<T>::deserialize(deserializer).map(RequiredNullable)
}

/// The only version accepted by this module and its generated schema.
#[derive(Clone, Copy, Debug, Eq, Hash, JsonSchema, Ord, PartialEq, PartialOrd, Serialize)]
#[serde(transparent)]
#[schemars(transparent)]
pub struct ProtocolVersion(#[schemars(range(min = 1, max = 1))] pub u16);

impl<'de> Deserialize<'de> for ProtocolVersion {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        let version = u16::deserialize(deserializer)?;
        if version == 1 {
            Ok(Self(version))
        } else {
            Err(de::Error::custom(format!(
                "unsupported experience protocol version {version}"
            )))
        }
    }
}

numeric_id!(Revision, u64);
numeric_id!(PromptId, u64);
numeric_id!(OfferId, u32);
numeric_id!(CandidateId, u32);
numeric_id!(CandidateSourceId, u32);
numeric_id!(RoleId, u16);
numeric_id!(PlayerId, u8);
numeric_id!(StackRenderId, u64);
numeric_id!(PresentationSeq, u64);
numeric_id!(PresentationCursor, u64);
numeric_id!(PresentationGroupId, u64);
numeric_id!(ReplayCursor, u64);

string_id!(MatchId);
string_id!(CommandId);
string_id!(ContentHash);
string_id!(AssetManifestHash);
string_id!(FrameHash);
string_id!(CheckpointId);
string_id!(PaymentPlanId);

#[derive(Clone, Copy, Debug, Deserialize, Eq, Hash, JsonSchema, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct ObjectRenderId {
    pub entity: u32,
    pub incarnation: u32,
}

#[derive(Clone, Copy, Debug, Deserialize, Eq, Hash, JsonSchema, PartialEq, Serialize)]
#[serde(deny_unknown_fields, tag = "kind", rename_all = "snake_case")]
pub enum SubjectRef {
    Object { id: ObjectRenderId },
    Stack { id: StackRenderId },
    Player { id: PlayerId },
}

#[derive(Clone, Copy, Debug, Deserialize, Eq, JsonSchema, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum OfferVerb {
    Cast,
    PlayLand,
    Activate,
    PassPriority,
    DeclareAttackers,
    DeclareBlockers,
    Choose,
    Pay,
    Special,
}

// compatibility: remove in 0.4.0 (experience-v1 compound choice fields)
#[derive(Clone, Debug, Deserialize, JsonSchema, Serialize)]
#[serde(deny_unknown_fields, tag = "kind", rename_all = "snake_case")]
pub enum CandidateValue {
    Subject { subject: SubjectRef },
    Mode { key: String },
    PaymentPlan { id: PaymentPlanId },
    Boolean { value: bool },
}

// compatibility: remove in 0.4.0 (experience-v1 compound choice fields)
#[derive(Clone, Debug, Deserialize, JsonSchema, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Candidate {
    pub id: CandidateId,
    pub value: CandidateValue,
    pub label: String,
    #[serde(deserialize_with = "deserialize_required_nullable")]
    pub help: RequiredNullable<String>,
    #[serde(deserialize_with = "deserialize_required_nullable")]
    pub preview: RequiredNullable<String>,
}

// compatibility: remove in 0.4.0 (experience-v1 compound choice fields)
#[derive(Clone, Debug, Deserialize, JsonSchema, Serialize)]
#[serde(deny_unknown_fields)]
pub struct CandidateSource {
    pub id: CandidateSourceId,
    pub depends_on: Vec<RoleId>,
    #[serde(deserialize_with = "deserialize_required_nullable")]
    pub initial: RequiredNullable<Vec<Candidate>>,
}

// compatibility: remove in 0.4.0 (experience-v1 compound choice fields)
#[derive(Clone, Debug, Deserialize, JsonSchema, Serialize)]
#[serde(deny_unknown_fields, tag = "kind", rename_all = "snake_case")]
pub enum ChoiceStep {
    Select {
        role: RoleId,
        label: String,
        candidates: CandidateSource,
        min: u16,
        max: u16,
        ordered: bool,
        distinct: bool,
    },
    Number {
        role: RoleId,
        label: String,
        min: i32,
        max: i32,
    },
    Assign {
        role: RoleId,
        label: String,
        sources: CandidateSource,
        destinations: CandidateSource,
        min_per_source: u16,
        max_per_source: u16,
    },
    Order {
        role: RoleId,
        label: String,
        candidates: CandidateSource,
    },
    Payment {
        role: RoleId,
        label: String,
        plans: CandidateSource,
        allow_auto: bool,
    },
}

#[derive(Clone, Debug, Deserialize, JsonSchema, Serialize)]
#[serde(deny_unknown_fields)]
pub struct InteractionOffer {
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub subjects: Vec<OfferSubjectView>,
    /// Live in-zone copies folded into this offer, omitted when empty.
    /// Outside-game sideboard copies stay engine-internal for lowering.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub aliases: Vec<SubjectRef>,
    pub id: OfferId,
    pub actor: PlayerId,
    pub verb: OfferVerb,
    #[serde(deserialize_with = "deserialize_required_nullable")]
    pub source: RequiredNullable<SubjectRef>,
    pub label: String,
    #[serde(deserialize_with = "deserialize_required_nullable")]
    pub help: RequiredNullable<String>,
    pub choices: Vec<ChoiceStep>,
    pub confirm_label: String,
    /// Transitional bridge to today's positional engine action.
    pub action_type: String,
    /// Transitional direct-manipulation focus IDs for the current table.
    pub focus: Vec<u32>,
}

// compatibility: remove in 0.4.0 (experience-v1 compound choice fields)
#[derive(Clone, Debug, Deserialize, JsonSchema, Serialize)]
#[serde(deny_unknown_fields, tag = "kind", rename_all = "snake_case")]
pub enum ChoiceAnswer {
    Candidates {
        role: RoleId,
        candidates: Vec<CandidateId>,
    },
    Number {
        role: RoleId,
        value: i32,
    },
    Assignments {
        role: RoleId,
        pairs: Vec<(CandidateId, CandidateId)>,
    },
    Order {
        role: RoleId,
        candidates: Vec<CandidateId>,
    },
    Payment {
        role: RoleId,
        plan: PaymentPlanId,
    },
}

#[derive(Clone, Debug, Deserialize, JsonSchema, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Command {
    pub command_id: CommandId,
    pub match_id: MatchId,
    pub expected_revision: Revision,
    pub prompt_id: PromptId,
    pub offer_id: OfferId,
    pub answers: Vec<ChoiceAnswer>,
}

#[derive(Clone, Debug, Deserialize, JsonSchema, Serialize)]
#[serde(deny_unknown_fields)]
pub struct PromptView {
    pub id: PromptId,
    pub actor: PlayerId,
    pub kind: String,
    pub title: String,
    pub instruction: String,
}

#[derive(Clone, Copy, Debug, Deserialize, JsonSchema, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum AuthorityStatus {
    Ready,
    Thinking,
    Resolving,
    Reconnecting,
    GameOver,
}

#[derive(Clone, Debug, Deserialize, JsonSchema, Serialize)]
#[serde(deny_unknown_fields)]
pub struct LegacyCardTypesView {
    pub is_creature: bool,
    pub is_land: bool,
    pub is_spell: bool,
    pub is_artifact: bool,
    pub is_enchantment: bool,
    pub is_planeswalker: bool,
    pub is_battle: bool,
}

#[derive(Clone, Debug, Deserialize, JsonSchema, Serialize)]
#[serde(deny_unknown_fields)]
pub struct LegacyCardView {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub printed_loyalty: Option<i32>,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub text_box: String,
    pub id: u32,
    pub registry_key: u32,
    /// Stable catalog key for the visible printed face.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub definition_key: Option<String>,
    pub name: String,
    pub zone: String,
    pub owner_id: u32,
    pub power: i32,
    pub toughness: i32,
    pub mana_value: i32,
    pub types: LegacyCardTypesView,
    /// Foretold and face down in exile; only its owner's views list it.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub face_down: bool,
    /// A recorded draw visible to this hand card's viewer.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub drawn_this_turn: bool,
    /// This card entered the graveyard this turn.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub put_into_graveyard_this_turn: bool,
    /// This card entered the graveyard from the battlefield this turn.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub from_battlefield_this_turn: bool,
    /// This card was discarded into the graveyard this turn.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub discarded_this_turn: bool,
    /// The permission to play this card from its current zone, when it has one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cast_permission: Option<LegacyCastPermissionView>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub cast_permissions: Vec<LegacyCastPermissionView>,
    /// The value of X announced for this spell on the stack.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub x: Option<i32>,
    /// Counters on the card off the battlefield ("with a stash counter on it").
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub counters: BTreeMap<String, i32>,
    /// The creature type an emblem was created with.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub chosen_creature_type: Option<String>,
    /// Effective colors when a global effect adds one (CR 613.1e).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub colors: Option<Vec<String>>,
    /// Public continuous effects on the card off the battlefield (CR 611.2c), such as
    /// the haste a suspended creature will have.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub effects: Vec<ContinuousEffectView>,
}

/// A public permission to play a card in its current zone. Only set terms are present.
#[derive(Clone, Debug, Deserialize, JsonSchema, Serialize)]
#[serde(deny_unknown_fields)]
pub struct LegacyCastPermissionView {
    pub player_id: u32,
    /// Mana symbols paid to cast it, such as `{2}`; absent for a land play.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cost: Option<String>,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub this_turn: bool,
    /// Ends in the cleanup step of the permitted player's next turn.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub through_next_turn: bool,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub own_turn_only: bool,
    /// Usable only on a turn numbered after this one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub after_turn: Option<u32>,
    /// The public permanent sustaining this grant.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source_permanent_id: Option<u32>,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub flash: bool,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub any_mana: bool,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub waterbend: bool,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub foretold: bool,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub follows_source_controller: bool,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub flashback: bool,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub harmonize: bool,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub on_adventure: bool,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub prepared: bool,
    /// Face down in exile without Foretell.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub face_down: bool,
    /// A land face may be played with it ("you may play"); otherwise it casts spells only.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub play_lands: bool,
    /// Casting a spell with it pays life equal to the spell's mana value rather than its mana cost.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub pay_life: bool,
    /// This turn the permitted player put a lore counter on the permanent that granted it.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub put_lore_counter_on_source: bool,
    /// Ends as the permitted player's next end step begins.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub until_your_next_end_step: bool,
    /// Playing a card through this grant ends the rest of its group.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub one_of: bool,
    /// What must hold for the player to use it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub condition: Option<String>,
    /// Mana symbols added to the cost of a spell cast with it; `cost` excludes them.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cost_increase: Option<String>,
    /// A land played with it enters tapped.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub lands_enter_tapped: bool,
    /// Its card was exiled by warp.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub warped: bool,
}

/// Mana spendable only on spells with one of `spells`' subtypes or abilities
/// of sources with one of `abilities`' subtypes; W/U/B/R/G/C amounts.
#[derive(Clone, Debug, Deserialize, JsonSchema, Serialize)]
#[serde(deny_unknown_fields)]
pub struct LegacyRestrictedManaView {
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub except_nonartifact_spells: bool,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub spells: Vec<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub abilities: Vec<String>,
    pub mana: [i32; 6],
}

/// One continuous-effect record on a permanent or player (CR 611, 613).
#[derive(Clone, Debug, Deserialize, JsonSchema, Serialize)]
#[serde(deny_unknown_fields)]
pub struct ContinuousEffectView {
    /// The rule variant, including the inner name of a restriction or replacement.
    pub modification: String,
    /// Display text for the rule.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub description: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub power: Option<i32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub toughness: Option<i32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub amount: Option<i32>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub keywords: Vec<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub subtypes: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub color: Option<String>,
    /// `EndOfTurn` or `Indefinite`.
    pub duration: String,
    /// The source's printed name.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source: Option<String>,
    /// Timestamp order (CR 613.7).
    pub timestamp: u32,
}

#[derive(Clone, Debug, Default, PartialEq, Eq, Deserialize, JsonSchema, Serialize)]
#[serde(deny_unknown_fields)]
pub struct AbilityGrantView {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub effect_timestamp: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source: Option<String>,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub counter: bool,
}

#[derive(Clone, Debug, PartialEq, Eq, Deserialize, JsonSchema, Serialize)]
#[serde(deny_unknown_fields)]
pub struct KeywordAbilityView {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub effect_timestamp: Option<u32>,
    pub label: String,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub granted: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize, JsonSchema, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum PermanentRestriction {
    CantBeBlocked,
    CantBlock,
    CantAttackOrBlock,
    DoesntUntap,
    MustAttack,
    CantAttackAlone,
    CantAttack,
    CantBecomeUntapped,
    MinBlockers,
    CantHaveCountersPutOnIt,
    CantBeSacrificed,
    CantBeBeamedUp,
}

#[derive(Clone, Debug, PartialEq, Eq, Deserialize, JsonSchema, Serialize)]
#[serde(deny_unknown_fields)]
pub struct RestrictionView {
    pub kind: PermanentRestriction,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub amount: Option<u32>,
}

#[derive(Clone, Debug, Default, Deserialize, JsonSchema, Serialize)]
pub struct PermanentDetails {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub keyword_grants: Option<std::collections::BTreeMap<String, AbilityGrantView>>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub keyword_abilities: Vec<KeywordAbilityView>,
    /// Activated abilities still had after losing abilities (CR 613.1f);
    /// absent while the printed ones apply or nothing survives.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub remaining_activated_abilities: Vec<KeywordAbilityView>,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub attacks_despite_defender: bool,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub restrictions: Vec<RestrictionView>,
}

#[derive(Clone, Debug, Deserialize, JsonSchema, Serialize)]
#[serde(deny_unknown_fields)]
pub struct LegacyPermanentView {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub printed_loyalty: Option<i32>,
    #[serde(flatten)]
    pub details: PermanentDetails,
    #[serde(default, skip_serializing_if = "crate::state::is_zero")]
    pub transforms: u32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub back_face_up: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub types: Option<LegacyCardTypesView>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub is_token: Option<bool>,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub exile_if_dies_this_turn: bool,
    /// Effective colors when a layer changes the copiable colors. An empty list means colorless.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub colors: Option<Vec<String>>,
    /// Exhaust abilities this object has used (CR 702.177a).
    #[serde(default, skip_serializing_if = "crate::state::is_zero")]
    pub exhausted_abilities: u32,
    /// Power-up activations this object has used.
    #[serde(default, skip_serializing_if = "crate::state::is_zero")]
    pub power_up_activations: u32,
    /// Phased out (CR 110.5, 702.26).
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub phased_out: bool,
    /// Designations held (CR 701.60, 701.64, 723.3), by lowercase name.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub designations: Vec<String>,
    /// Class level (CR 717.2d); `0` is level 1 or not a Class.
    #[serde(default, skip_serializing_if = "crate::state::is_zero")]
    pub class_level: u8,
    /// Modes a modal trigger already chose on this permanent.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub chosen_modes: Vec<usize>,
    /// "Once each turn" abilities this object has used this turn.
    #[serde(default, skip_serializing_if = "crate::state::is_zero")]
    pub once_each_turn_used: u32,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub loyalty_activated_this_turn: bool,
    /// Cast with an optional additional cost such as kicker (CR 118.8).
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub kicked: bool,
    /// The keyword whose alternative cost paid for the cast, such as `Sneak`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cast_with: Option<String>,
    /// Firebending granted until end of turn.
    #[serde(default, skip_serializing_if = "crate::state::is_zero")]
    pub granted_firebending: u32,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub temp_subtypes: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub chosen: Option<String>,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub text_box: String,
    pub id: u32,
    /// Stable catalog key for the visible printed face.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub definition_key: Option<String>,
    #[serde(deserialize_with = "deserialize_required_nullable")]
    pub name: RequiredNullable<String>,
    pub controller_id: u32,
    pub tapped: bool,
    pub damage: i32,
    pub summoning_sick: bool,
    #[serde(deserialize_with = "deserialize_required_nullable")]
    pub power: RequiredNullable<i32>,
    #[serde(deserialize_with = "deserialize_required_nullable")]
    pub toughness: RequiredNullable<i32>,
    #[serde(deserialize_with = "deserialize_required_nullable")]
    pub base_power: RequiredNullable<i32>,
    #[serde(deserialize_with = "deserialize_required_nullable")]
    pub base_toughness: RequiredNullable<i32>,
    pub plus1_counters: u32,
    /// Counters other than +1/+1, by kind (`stun`, `fire`, `double_strike`).
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub counters: BTreeMap<String, u32>,
    /// Counter kinds its controller put on it this turn (CR 122.6).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub counters_put_this_turn: Vec<String>,
    /// The permanent or player this Aura or Equipment is attached to (CR 303.4).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub attached_to: Option<u32>,
    /// Creature types set by an effect (Honest Work); `name` is then the set name.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub creature_types: Option<Vec<String>>,
    /// A land only through an effect.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub is_granted_land: bool,
    /// Attacking in the current combat.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub attacking: bool,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub first_strike_participant: bool,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub dealt_combat_damage: bool,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub blocked: bool,
    /// Public player ID of the controller this permanent entered under (CR 110.2), omitted while unchanged.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub entry_controller_id: Option<u32>,
    /// The attacking permanent this one blocks.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub blocking: Option<u32>,
    /// The permanent this creature is attacking.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub attacked_permanent: Option<u32>,
    /// It has lost all abilities.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub abilities_lost: bool,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub hexproof_from: Vec<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub protection_from: Vec<String>,
    /// Face down (CR 708.2).
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub face_down: bool,
    /// Keywords it has after continuous effects, in keyword declaration order.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub keywords: Vec<String>,
    /// Activated abilities (indices in its ability list) whose limit is spent.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub used_abilities: Vec<u32>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub combat_damage_to_players: Vec<u8>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub damaged_permanents: Vec<u32>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub crewed_vehicles: Vec<u32>,
    /// The permanents this one chose, for its linked abilities.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub chosen_permanents: Vec<u32>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub ability_resolutions: Vec<(u32, u32)>,
    /// Resolutions this turn of counted activated abilities, by activated-ability index.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub activation_resolutions: Vec<(u32, u32)>,
    /// It was dealt damage this turn.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub dealt_damage_this_turn: bool,
    /// It entered the battlefield during this turn.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub entered_this_turn: bool,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub attacked_this_turn: bool,
    /// Continuous effects on it, in timestamp order.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub effects: Vec<ContinuousEffectView>,
    /// The copy effect that made it a copy (CR 707.2).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub copy_of: Option<CopyView>,
}

/// A copy effect: the printed card it copies and the exceptions that are
/// part of its copiable values (CR 707.9b), in application order.
#[derive(Clone, Debug, Deserialize, JsonSchema, Serialize)]
#[serde(deny_unknown_fields)]
pub struct CopyView {
    pub name: String,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub exceptions: Vec<ContinuousEffectView>,
}

#[derive(Clone, Debug, Deserialize, JsonSchema, Serialize)]
#[serde(deny_unknown_fields)]
pub struct SideboardCardView {
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub text_box: String,
    pub candidate_id: u32,
    pub owner_id: u32,
    pub registry_key: u32,
    pub name: String,
}

#[derive(Clone, Debug, Deserialize, JsonSchema, Serialize)]
#[serde(deny_unknown_fields)]
pub struct PooledManaView {
    pub mana: [i32; 6],
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub effect: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub restriction: Option<String>,
    pub combat: bool,
    #[serde(
        default = "crate::agent::observation::default_mana_expiry",
        skip_serializing_if = "crate::agent::observation::is_step_mana_expiry"
    )]
    pub expiry: String,
}

#[derive(Clone, Debug, Deserialize, JsonSchema, Serialize)]
#[serde(deny_unknown_fields)]
pub struct LegacyPlayerView {
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub pooled_mana_classes: Vec<PooledManaView>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mana: Option<[i32; 6]>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub lesson_mana: Option<[i32; 6]>,
    /// `lesson_mana` split by restriction class.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub restricted_mana: Vec<LegacyRestrictedManaView>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub spent_graveyard_types: Vec<(u32, String)>,
    /// Each source that dealt this player combat damage this turn, as it was
    /// then: its shown definition's registry key and whether it was legendary.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub combat_damage_sources: Vec<(Option<u32>, bool)>,
    /// Player id whose next turn ends this player's hand-only casting.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub hand_only_until: Option<u32>,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub no_maximum_hand_size: bool,
    /// The enduring story designation (CR 702.195a).
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub enduring_story: bool,
    /// Speed (CR 702.179); `0` is no speed.
    #[serde(default, skip_serializing_if = "is_zero_speed")]
    pub speed: u8,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub hexproof: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub combat_mana: Option<i32>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub inspected: Vec<LegacyCardView>,
    pub player_index: u8,
    pub id: u32,
    pub is_active: bool,
    pub is_agent: bool,
    pub life: i32,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub counters: BTreeMap<String, i32>,
    pub zone_counts: BTreeMap<String, u32>,
    pub library_count: u32,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub known_hand: BTreeMap<String, u32>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub known_library: BTreeMap<String, u32>,
    /// Decklist counts by definition, present only when this frame's viewer
    /// knows the player's decklist (its own, or an open opponent's). Absent
    /// means hidden; an empty map means known and empty.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub main_counts: Option<BTreeMap<String, u32>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub unseen_counts: Option<BTreeMap<String, u32>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sideboard_counts: Option<BTreeMap<String, u32>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub remaining_sideboard_counts: Option<BTreeMap<String, u32>>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub sideboard: Vec<SideboardCardView>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub hand_hidden_count: Option<u32>,
    /// Unspent red mana stays until end of turn.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub keeps_red_mana: bool,
    /// What this player has done this turn.
    #[serde(default, skip_serializing_if = "crate::state::is_zero")]
    pub turn_history: crate::flow::turn::PlayerTurnHistory,
    #[serde(default, skip_serializing_if = "crate::state::is_zero")]
    pub noncombat_damage_taken_last_turn: u32,
    /// Spells this player cast this turn.
    #[serde(default, skip_serializing_if = "crate::state::is_zero")]
    pub spells_cast: u32,
    /// Spells this player cast during the preceding turn.
    #[serde(default, skip_serializing_if = "crate::state::is_zero")]
    pub spells_cast_last_turn: u32,
    /// Extra turns this player will take after this one.
    #[serde(default, skip_serializing_if = "crate::state::is_zero")]
    pub extra_turns: u32,
    /// Extra turns this player has begun this game.
    #[serde(default, skip_serializing_if = "crate::state::is_zero")]
    pub extra_turns_begun: u32,
    /// Whether this player has cast a spell in an earlier turn of the game.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub cast_in_earlier_turn: bool,
    /// Additional combat phases still to come this turn.
    #[serde(default, skip_serializing_if = "crate::state::is_zero")]
    pub additional_combats: u32,
    /// Additional upkeep steps still to come this turn.
    #[serde(default, skip_serializing_if = "crate::state::is_zero")]
    pub additional_upkeep_steps: u32,
    /// Additional end steps still to come this turn.
    #[serde(default, skip_serializing_if = "crate::state::is_zero")]
    pub additional_end_steps: u32,
    /// Continuous effects on this player, in timestamp order.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub effects: Vec<ContinuousEffectView>,
    pub hand: Vec<LegacyCardView>,
    pub graveyard: Vec<LegacyCardView>,
    pub exile: Vec<LegacyCardView>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub command: Vec<LegacyCardView>,
    pub stack: Vec<LegacyCardView>,
    pub battlefield: Vec<LegacyPermanentView>,
}

// The wire shape of `DayNight` in experience frames: `"day"` or `"night"`,
// its observation name (CR 732.1). Schema only; serde goes through
// `day_night_wire`.
#[derive(JsonSchema)]
#[schemars(inline)]
#[serde(rename_all = "lowercase")]
#[allow(dead_code)]
enum DayNightWire {
    Day,
    Night,
}

/// Serde for [`DayNight`] by its observation name.
mod day_night_wire {
    use super::DayNight;
    use serde::{de, Deserialize, Deserializer, Serializer};

    pub fn serialize<S: Serializer>(value: &DayNight, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.serialize_str(value.name())
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(deserializer: D) -> Result<DayNight, D::Error> {
        let name = String::deserialize(deserializer)?;
        DayNight::from_name(&name)
            .ok_or_else(|| de::Error::custom(format!("unknown day_night {name:?}")))
    }

    pub mod option {
        use super::DayNight;
        use serde::{Deserializer, Serializer};

        pub fn serialize<S: Serializer>(
            value: &Option<DayNight>,
            serializer: S,
        ) -> Result<S::Ok, S::Error> {
            match value {
                Some(value) => super::serialize(value, serializer),
                None => serializer.serialize_none(),
            }
        }

        pub fn deserialize<'de, D: Deserializer<'de>>(
            deserializer: D,
        ) -> Result<Option<DayNight>, D::Error> {
            crate::agent::observation_json::day_night(deserializer)
        }
    }
}

#[derive(Clone, Debug, Deserialize, JsonSchema, Serialize)]
#[serde(deny_unknown_fields)]
pub struct LegacyTurnView {
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub creature_died_this_turn: bool,
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        with = "day_night_wire::option"
    )]
    #[schemars(with = "Option<DayNightWire>")]
    pub day_night: Option<DayNight>,
    pub turn_number: u32,
    pub phase: String,
    pub step: String,
    pub active_player_id: u32,
    pub agent_player_id: u32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub last_turn_player_id: Option<u32>,
}

#[derive(Clone, Debug, Deserialize, JsonSchema, Serialize)]
#[serde(deny_unknown_fields)]
pub struct OfferSubjectView {
    pub role: String,
    pub object: DecisionObjectView,
}

#[derive(Clone, Debug, Deserialize, JsonSchema, Serialize)]
#[serde(deny_unknown_fields)]
pub struct DecisionTargetView {
    pub clause: u32,
    pub object: DecisionObjectView,
}

#[derive(Clone, Debug, Deserialize, JsonSchema, Serialize)]
#[serde(deny_unknown_fields)]
pub struct StackEntryView {
    #[serde(default, skip_serializing_if = "crate::state::is_zero")]
    pub mana_spent: u32,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub combat_damage_to_players: Vec<u8>,
    #[serde(default, skip_serializing_if = "crate::state::is_zero")]
    pub ability_resolutions: u32,
    pub id: u64,
    pub kind: String,
    pub controller: u8,
    pub label: String,
    /// A spell's object id: the `id` of its card in the owner's `stack` list.
    /// Omitted for abilities and in frames recorded before it was carried.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub object_id: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source_permanent: Option<u32>,
    /// The `id` the board draws for an ability's source while that exact
    /// appearance is in a public zone, a spell on the stack included. Omitted once
    /// it has left, for spells, and in frames recorded before it was carried.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source_object: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ability_index: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub chosen_mode: Option<u32>,
    /// What the spell or ability targets, in the order chosen. A target the
    /// viewer cannot name as a public object, stack entry or player is left out.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub targets: Vec<SubjectRef>,
    /// The announced value of X, when one was announced above zero.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub x: Option<u32>,
    /// A prepare spell, including copies of a prepare spell.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub from_prepared: bool,
    /// A spell cast with flashback, exiled as it leaves the stack.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub flashback: bool,
    /// The keyword whose alternative cost paid for the spell, such as `Harmonize`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cast_with: Option<String>,
    /// The creature type chosen as the spell was cast.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub chosen_creature_type: Option<String>,
    /// Effective colors when a global effect adds one (CR 613.1e).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub colors: Option<Vec<String>>,
    /// The defender a sneaked creature spell will enter attacking.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sneak_defender: Option<SubjectRef>,
}

/// Current mana not covered by the pool, alongside all floating mana.
#[derive(Clone, Debug, Deserialize, JsonSchema, Serialize)]
#[serde(deny_unknown_fields)]
pub struct ManaProgressView {
    pub remaining: String,
    pub floating: String,
}

/// Read-only explanation of the current native continuation. This adds no
/// choices, forecasts, or local transaction state to the experience contract.
#[derive(Clone, Debug, Deserialize, JsonSchema, Serialize)]
#[serde(deny_unknown_fields)]
pub struct DecisionContextView {
    /// Native pending execution, omitted on older recorded projections.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub pending: Vec<String>,
    pub recent_facts: Vec<String>,
    pub actor: u8,
    pub stage: String,
    pub instruction: String,
    #[serde(deserialize_with = "deserialize_required_nullable")]
    pub source: RequiredNullable<DecisionObjectView>,
    pub targets: Vec<DecisionTargetView>,
    #[serde(deserialize_with = "deserialize_required_nullable")]
    pub reserved_sacrifice: RequiredNullable<DecisionObjectView>,
    #[serde(deserialize_with = "deserialize_required_nullable")]
    pub mana_cost: RequiredNullable<String>,
    /// The balance after eligible floating mana, without spending it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mana_progress: Option<ManaProgressView>,
    /// Life the pending payment costs.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub life_cost: Option<u32>,
    #[serde(deserialize_with = "deserialize_required_nullable")]
    pub chosen_mode: RequiredNullable<u32>,
    /// `source` is a spell (`spell`) or an activated ability
    /// (`activated_ability`) the actor is announcing. By the rules it is on
    /// the stack (CR 601.2a, 602.2a); the engine holds it in its zone until
    /// the announced costs are paid. Omitted otherwise and on older frames.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub announcing: Option<String>,
    /// Contributions paid or reserved for the pending cost, in chosen order.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub paid: Vec<PaidView>,
    /// Targets of committed spell copies, in resolution order.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub copy_order: Vec<DecisionObjectView>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub retarget: Option<RetargetView>,
}

/// Slot order comes from the suspended target assignment. A target without a
/// visible live reference still occupies its slot.
#[derive(Clone, Debug, Deserialize, JsonSchema, Serialize)]
#[serde(deny_unknown_fields)]
pub struct RetargetView {
    pub subject: RetargetSubjectView,
    pub chosen: Vec<Option<DecisionObjectView>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub keep: Option<KeepTargetView>,
}

/// The object whose targets are changing. A copy receives its own stack ID
/// only when it is published.
#[derive(Clone, Debug, Deserialize, JsonSchema, Serialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum RetargetSubjectView {
    Stack {
        id: StackRenderId,
        label: String,
    },
    Copy {
        label: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        original: Option<StackRenderId>,
    },
}

/// Present when the next slot has a Keep offer, even if its target has left.
#[derive(Clone, Debug, Deserialize, JsonSchema, Serialize)]
#[serde(deny_unknown_fields)]
pub struct KeepTargetView {
    #[serde(deserialize_with = "deserialize_required_nullable")]
    pub target: RequiredNullable<DecisionObjectView>,
}

/// One object's payment toward the pending cost: "sacrificed Gray Ogre to
/// bargain". `object` is that object as it is now (a permanent still on the
/// battlefield, the card in a graveyard or exile), absent when nothing the
/// viewer can see remains of it.
#[derive(Clone, Debug, Deserialize, JsonSchema, Serialize)]
#[serde(deny_unknown_fields)]
pub struct PaidView {
    pub phrase: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub object: Option<DecisionObjectView>,
}

#[derive(Clone, Debug, Deserialize, JsonSchema, Serialize)]
#[serde(deny_unknown_fields)]
pub struct DecisionObjectView {
    pub entity_id: u32,
    pub subject: SubjectRef,
    pub display_id: u32,
    pub label: String,
}

/// Public player-control effects in creation order. Effective distinguishes
/// the last-created active effect from another whose interval also runs now.
#[derive(Clone, Debug, Deserialize, JsonSchema, Serialize)]
#[serde(deny_unknown_fields)]
pub struct PlayerControlView {
    pub player: u8,
    pub controller: u8,
    pub whole_turn: bool,
    pub active: bool,
    pub effective: bool,
}

/// Public committed scheduling only; absent on historical projections that
/// did not record it. Order is execution order, independently in each domain.
#[derive(Clone, Debug, Deserialize, JsonSchema, Serialize)]
#[serde(deny_unknown_fields)]
pub struct ScheduleView {
    pub extra_turns: Vec<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub resume_with: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub current_combat: Option<CombatView>,
    pub additional_combats: Vec<CombatView>,
    /// Additional upkeep steps to follow the current one (CR 500.9).
    #[serde(default, skip_serializing_if = "crate::state::is_zero")]
    pub additional_upkeep_steps: u32,
    /// Additional end steps to follow the current one (CR 500.9).
    #[serde(default, skip_serializing_if = "crate::state::is_zero")]
    pub additional_end_steps: u32,
}

#[derive(Clone, Debug, Deserialize, JsonSchema, Serialize)]
#[serde(deny_unknown_fields)]
pub struct CombatView {
    pub player_index: u32,
    /// Rules-derived predicate description. Absent means no extra restriction;
    /// ordinary native attack legality still applies.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub attackers: Option<String>,
    /// An additional main phase follows this combat phase.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub followed_by_main: bool,
    /// Pending: it begins when the current main phase ends, with no main
    /// phase between it and the next combat.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub after_main: bool,
}

#[derive(Clone, Debug, Deserialize, JsonSchema, Serialize)]
#[serde(deny_unknown_fields)]
pub struct LegacyHeroObservation {
    /// Absent in historical frames; present empty means no scheduled control.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub player_controls: Option<Vec<PlayerControlView>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub schedule: Option<ScheduleView>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stack_objects: Option<Vec<StackEntryView>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub decision_context: Option<DecisionContextView>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub definition_names: BTreeMap<String, String>,
    pub game_over: bool,
    pub won: bool,
    pub turn: LegacyTurnView,
    pub agent: LegacyPlayerView,
    pub opponent: LegacyPlayerView,
}

impl LegacyHeroObservation {
    /// Cross-viewer explanations may contain public ownership and kind, but
    /// never the other player's private continuation or selected objects.
    pub fn exposes_other_private_context(&self) -> bool {
        self.decision_context.as_ref().is_some_and(|context| {
            context.actor != self.agent.player_index
                && (!context.pending.is_empty()
                    || context.source.0.is_some()
                    || !context.targets.is_empty()
                    || context.reserved_sacrifice.0.is_some()
                    || !context.paid.is_empty()
                    || !context.copy_order.is_empty()
                    || context.retarget.is_some()
                    || context.mana_cost.0.is_some()
                    || context.mana_progress.is_some()
                    || context.chosen_mode.0.is_some())
        })
    }
}

#[derive(Clone, Debug, Deserialize, JsonSchema, Serialize)]
#[serde(deny_unknown_fields)]
pub struct StopsConfig {
    pub my: Vec<String>,
    pub opponent: Vec<String>,
    pub stop_on_stack: bool,
    pub auto_pass: bool,
}

#[derive(Clone, Debug, Deserialize, JsonSchema, Serialize)]
#[serde(deny_unknown_fields)]
pub struct DeckNames {
    pub hero: String,
    pub villain: String,
}

/// Exact installed presentation pack for an authored matchup.
///
/// Custom and legacy games have no pack reference, while curated games bind
/// the human-facing assets to the same manifest digest carried by the frame.
#[derive(Clone, Debug, Deserialize, JsonSchema, Serialize)]
#[serde(deny_unknown_fields)]
pub struct AssetPackReference {
    pub id: String,
    pub version: String,
    pub manifest_sha256: String,
}

#[derive(Clone, Debug, Deserialize, JsonSchema, Serialize)]
#[serde(deny_unknown_fields)]
pub struct ExperienceFrame {
    pub protocol: ProtocolVersion,
    pub match_id: MatchId,
    pub revision: Revision,
    pub frame_hash: FrameHash,
    pub content_hash: ContentHash,
    pub asset_manifest_hash: AssetManifestHash,
    pub status: AuthorityStatus,
    #[serde(deserialize_with = "deserialize_required_nullable")]
    pub prompt: RequiredNullable<PromptView>,
    pub projection: LegacyHeroObservation,
    pub offers: Vec<InteractionOffer>,
    #[serde(deserialize_with = "deserialize_required_nullable")]
    pub winner: RequiredNullable<PlayerId>,
    pub action_space: String,
    pub stops: StopsConfig,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub deck_names: Option<DeckNames>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub asset_pack: Option<AssetPackReference>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub log: Option<Vec<String>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub auto_passed: Option<u32>,
}

#[derive(Clone, Copy, Debug, Deserialize, JsonSchema, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum PresentationImportance {
    Ambient,
    Normal,
    Emphasized,
    Critical,
}

/// Viewer-safe semantic presentation payload shared by Rust, Python, and the
/// TypeScript table. Rules code produces these facts; clients may choose
/// timing and composition but never reconstruct them from frame differences.
#[derive(Clone, Debug, Deserialize, JsonSchema, Serialize)]
#[serde(deny_unknown_fields, tag = "kind", rename_all = "snake_case")]
pub enum PresentationKind {
    Cast {
        object: ObjectRenderId,
        controller: PlayerId,
        stack: StackRenderId,
    },
    Targeted {
        source: SubjectRef,
        target: SubjectRef,
    },
    Resolved {
        stack: StackRenderId,
    },
    Damage {
        #[serde(deserialize_with = "deserialize_required_nullable")]
        source: RequiredNullable<SubjectRef>,
        target: SubjectRef,
        amount: i32,
    },
    Destroyed {
        objects: Vec<ObjectRenderId>,
    },
    Died {
        objects: Vec<ObjectRenderId>,
    },
    AttackGroup {
        attackers: Vec<ObjectRenderId>,
        defender: SubjectRef,
    },
    Blocked {
        attacker: ObjectRenderId,
        blockers: Vec<ObjectRenderId>,
    },
    TurnStarted {
        player: PlayerId,
        turn_number: u32,
    },
    /// A land played from hand (CR 305.1), named as the permanent it became.
    LandPlayed {
        object: ObjectRenderId,
        player: PlayerId,
    },
    /// The card is named only for a viewer who saw it enter the hand.
    Drew {
        player: PlayerId,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        object: Option<ObjectRenderId>,
    },
    /// An optional mill skipped because the library was too short (CR 701.17b).
    MillSkipped {
        player: PlayerId,
        count: u32,
    },
    /// Cards a player milled (CR 701.17a), named as the graveyard objects
    /// they became.
    Milled {
        player: PlayerId,
        objects: Vec<ObjectRenderId>,
    },
    /// Cards a player discarded (CR 701.9a), named as the graveyard objects
    /// they became.
    Discarded {
        objects: Vec<ObjectRenderId>,
        player: PlayerId,
    },
    /// Cards a player revealed (CR 701.20a), by name in reveal order: a card
    /// revealed into a hand or from outside the game has no public object, so
    /// its name is all a viewer learns.
    Revealed {
        cards: Vec<String>,
        player: PlayerId,
    },
    /// An activated ability put on the stack (CR 602.2) from `source`.
    Activated {
        source: ObjectRenderId,
        controller: PlayerId,
        stack: StackRenderId,
    },
    /// A triggered ability put on the stack (CR 603.3) from `source`.
    Triggered {
        source: ObjectRenderId,
        controller: PlayerId,
        stack: StackRenderId,
    },
    /// An activated or triggered ability began to resolve (CR 608.2).
    AbilityResolved {
        source: ObjectRenderId,
        stack: StackRenderId,
    },
    /// A spell or ability left the stack without resolving (CR 701.6a, 608.2b).
    Countered {
        stack: StackRenderId,
    },
    /// A player passed priority (CR 117.3d).
    Passed {
        player: PlayerId,
    },
    /// Counters put on a permanent (CR 122.6); `total` is its count after.
    Counters {
        object: ObjectRenderId,
        counter: String,
        count: i32,
        total: i32,
    },
    /// A player searched their library (CR 701.23).
    Searched {
        player: PlayerId,
    },
    /// A player scried (CR 701.22) or surveilled (CR 701.25).
    Looked {
        player: PlayerId,
        action: LookAction,
    },
    /// Permanents a player sacrificed (CR 701.21a).
    Sacrificed {
        objects: Vec<ObjectRenderId>,
        player: PlayerId,
    },
    /// A player lost the game (CR 104.3).
    Lost {
        player: PlayerId,
    },
    /// A player's life total changed other than by damage (CR 119.3,
    /// 119.4): `amount` is signed (positive gained, negative lost) and
    /// `total` the life total after.
    Life {
        player: PlayerId,
        amount: i32,
        total: i32,
    },
    /// Permanents or cards exiled face up (CR 406.1).
    Exiled {
        objects: Vec<ObjectRenderId>,
    },
    /// It became day or night (CR 732.2).
    DayNight {
        #[serde(with = "day_night_wire")]
        #[schemars(with = "DayNightWire")]
        to: DayNight,
    },
    /// Tokens created on the battlefield (CR 111.1).
    TokenCreated {
        objects: Vec<ObjectRenderId>,
        player: PlayerId,
    },
    /// One or more permanents' power and/or toughness were modified by a
    /// resolving spell or ability (CR 613.4c).
    PtChanged {
        objects: Vec<ObjectRenderId>,
        power: i32,
        toughness: i32,
    },
    /// Control of a battlefield permanent changed (CR 108.4, 613.1b);
    /// `returned` is true when an expiring control effect handed it back.
    ControlChanged {
        object: ObjectRenderId,
        controller: PlayerId,
        returned: bool,
    },
}

/// Which library-looking keyword action `PresentationKind::Looked` tells.
#[derive(Clone, Copy, Debug, Deserialize, JsonSchema, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum LookAction {
    Scry,
    Surveil,
}

/// The state-based, turn-based, or resolution rule (CR 704.5, 504, 514,
/// 608.2b) that did what an event tells, when no player chose it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize, JsonSchema, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum PresentationRule {
    DrawStep,
    Cleanup,
    LethalDamage,
    ZeroToughness,
    ZeroLoyalty,
    ZeroDefense,
    LegendRule,
    UnattachedAura,
    RoleRule,
    ZeroLife,
    EmptyLibrary,
    Poison,
    IllegalTargets,
}

#[derive(Clone, Debug, Default, Deserialize, JsonSchema, Serialize)]
#[serde(deny_unknown_fields)]
pub struct PresentationLabels {
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub objects: BTreeMap<String, String>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub stacks: BTreeMap<String, String>,
    /// The catalog definitions whose art and printed face the object labels show.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub object_keys: BTreeMap<String, String>,
    /// The catalog definitions whose art and printed face the stack labels show.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub stack_keys: BTreeMap<String, String>,
}

#[derive(Clone, Debug, Deserialize, JsonSchema, Serialize)]
#[serde(deny_unknown_fields)]
pub struct PresentationEvent {
    pub seq: PresentationSeq,
    pub from_revision: Revision,
    pub to_revision: Revision,
    #[serde(deserialize_with = "deserialize_required_nullable")]
    pub caused_by: RequiredNullable<CommandId>,
    pub group: PresentationGroupId,
    pub importance: PresentationImportance,
    pub suggested_ms: u32,
    #[serde(deserialize_with = "deserialize_required_nullable")]
    pub sound: RequiredNullable<String>,
    pub kind: PresentationKind,
    /// The earlier event on this viewer's track this one follows from;
    /// absent for a move or a turn heading. `group` is its root.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cause: Option<PresentationSeq>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rule: Option<PresentationRule>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub labels: Option<PresentationLabels>,
}

#[derive(Clone, Debug, Deserialize, JsonSchema, Serialize)]
#[serde(deny_unknown_fields)]
pub struct CommandReceipt {
    pub command_id: CommandId,
    pub actor: PlayerId,
    pub accepted_at: Revision,
    pub resulting_revision: Revision,
    pub resulting_frame_hash: FrameHash,
}

#[derive(Clone, Copy, Debug, Deserialize, JsonSchema, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum RecoveryReason {
    InitialConnect,
    ExplicitResync,
    RevisionGap,
    Reconnect,
    DuplicateCommand,
    StaleCommand,
    AuthorityRestart,
}

#[derive(Clone, Debug, Deserialize, JsonSchema, Serialize)]
#[serde(deny_unknown_fields)]
pub struct RecoveryEnvelope {
    pub protocol: ProtocolVersion,
    pub engine_version: String,
    pub content_hash: ContentHash,
    pub asset_manifest_hash: AssetManifestHash,
    pub reason: RecoveryReason,
    pub frame: ExperienceFrame,
    /// Sequence address of the first event in `presentation_tail`. For an
    /// empty tail this is the authority's next presentation sequence.
    pub presentation_cursor: PresentationCursor,
    pub presentation_tail: Vec<PresentationEvent>,
    pub accepted_commands: Vec<CommandReceipt>,
    pub replay_cursor: ReplayCursor,
    #[serde(deserialize_with = "deserialize_required_nullable")]
    pub checkpoint: RequiredNullable<CheckpointId>,
}

/// Shared executable fixture: one recovery frame and the command selected
/// from that exact prompt. Keeping this root intentionally small makes the
/// current certification claim precise.
#[derive(Clone, Debug, Deserialize, JsonSchema, Serialize)]
#[serde(deny_unknown_fields)]
pub struct ProtocolV1ConformanceBundle {
    pub recovery: RecoveryEnvelope,
    pub command: Command,
}
