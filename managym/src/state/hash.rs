//! Versioned deterministic hashing for mutable match state.
//!
//! V16 projects identities that were bare rows to their slot alone, including
//! CardMoved's successor. Its captured departure is also omitted from that old
//! event shape. Two states differing only in those appearances' generations
//! can therefore hash alike, as before the identity split; a future hash
//! version must encode the complete identities rather than these projections.

use std::{collections::BTreeSet, fmt};

use rand::RngCore;
use serde::Serialize;

use crate::{
    agent::action::ActionSpace,
    cards::content_pack::{default_content_pack, ContentPack},
    flow::{
        combat::CombatState,
        game::{Game, GameState, PendingChoice},
        turn::TurnState,
    },
    state::{
        ability::{AbilityKey, AbilitySet, AbilitySlot},
        card::CardDefId,
        game_object::{
            ObjectId, ObjectVec, PermanentId, PermanentLki, PermanentVec, PlayerId, PublicId,
        },
        predicate::GraveyardArrival,
    },
};

mod card_keys;
pub(crate) use card_keys::CardKeys;

/// Canonical encoding and identity contract used by [`GameState::deterministic_hash`].
///
/// Increment this when changing the encoding of existing state values or the
/// digest algorithm. Adding or removing state can keep the version when the
/// encoding is byte-identical for states that do not use that state.
pub const MATCH_STATE_HASH_VERSION: u32 = 61;

/// A versioned BLAKE3 digest of canonical mutable match state.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct MatchStateHash {
    version: u32,
    digest: [u8; 32],
}

impl MatchStateHash {
    pub const fn version(self) -> u32 {
        self.version
    }

    pub const fn as_bytes(&self) -> &[u8; 32] {
        &self.digest
    }

    pub fn to_hex(self) -> String {
        blake3::Hash::from(self.digest).to_hex().to_string()
    }
}

impl fmt::Display for MatchStateHash {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "v{}:{}", self.version, self.to_hex())
    }
}

#[derive(Serialize)]
struct CanonicalCard {
    /// A token's or spell copy's characteristics, which can differ from its
    /// registered source definition. They carry `is_token: true`, which
    /// encodes the object being no card rather than a row fact.
    copied_characteristics: Option<super::card::ObjectDefinition>,
    #[serde(skip_serializing_if = "Option::is_none")]
    copy: Option<super::effect::CopyEffect>,
    object_id: PublicId,
    definition_id: CardDefId,
    /// The printing behind a face-down, melded or entry-copy form, which the
    /// shown `definition_id` does not name. Omitted on ordinary objects.
    #[serde(skip_serializing_if = "Option::is_none")]
    backing_definition_id: Option<CardDefId>,
    #[serde(skip_serializing_if = "Option::is_none")]
    masked_copy_definition_id: Option<CardDefId>,
    /// A transformed object's front face (CR 712.6d). Omitted on its front.
    #[serde(skip_serializing_if = "Option::is_none")]
    front_definition_id: Option<CardDefId>,
    owner: PlayerId,
}

#[derive(Serialize)]
struct CanonicalTurn<'a> {
    #[serde(skip_serializing_if = "<[_]>::is_empty")]
    player_controls: &'a [crate::flow::turn::PlayerControl],
    active_player: PlayerId,
    turn_number: u32,
    lands_played: u32,
    #[serde(flatten)]
    casts: &'a crate::flow::turn::TurnCasts,
    #[serde(skip_serializing_if = "crate::flow::turn::DamageHistory::is_empty")]
    damage_pairs: &'a crate::flow::turn::DamageHistory,
    #[serde(skip_serializing_if = "<[_]>::is_empty")]
    combat_hit_sources: &'a [crate::flow::turn::CombatHitSource],
    #[serde(
        skip_serializing_if = "<[_]>::is_empty",
        serialize_with = "crate::state::game_object::exact"
    )]
    attacks_this_turn: &'a [(ObjectId, u32)],
    #[serde(
        skip_serializing_if = "<[_]>::is_empty",
        serialize_with = "crate::state::game_object::exact"
    )]
    crewed_this_turn: &'a [(ObjectId, ObjectId)],
    #[serde(
        skip_serializing_if = "<[_]>::is_empty",
        serialize_with = "crate::state::game_object::exact"
    )]
    counters_put_this_turn: &'a [(ObjectId, PlayerId, crate::state::permanent::CounterKind)],

    history: [crate::flow::turn::PlayerTurnHistory; 2],
    #[serde(
        skip_serializing_if = "<[_]>::is_empty",
        serialize_with = "crate::state::game_object::exact"
    )]
    graveyard_arrivals: &'a [(ObjectId, GraveyardArrival)],
    #[serde(
        skip_serializing_if = "<[_]>::is_empty",
        serialize_with = "crate::state::game_object::exact"
    )]
    drawn_this_turn: &'a [ObjectId],
    #[serde(
        skip_serializing_if = "<[_]>::is_empty",
        serialize_with = "crate::state::game_object::exact"
    )]
    entered_this_turn: &'a [(ObjectId, PlayerId)],
    #[serde(skip_serializing_if = "Vec::is_empty")]
    #[serde(serialize_with = "crate::state::game_object::exact")]
    ability_triggers_this_turn: Vec<(ObjectId, (CardDefId, usize), u32)>,
    #[serde(serialize_with = "crate::state::game_object::exact")]
    ability_resolutions_this_turn: Vec<(ObjectId, (CardDefId, usize), u32)>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    acquired_ability_triggers: Vec<(AbilityKey, u32)>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    acquired_ability_resolutions: Vec<(AbilityKey, u32)>,
    #[serde(skip_serializing_if = "<[_]>::is_empty")]
    extra_turns: &'a [crate::flow::turn::ExtraTurn],
    #[serde(skip_serializing_if = "Option::is_none")]
    beginning: Option<&'a crate::flow::turn::ExtraTurn>,
    #[serde(skip_serializing_if = "Option::is_none")]
    resume_with: Option<PlayerId>,
    #[serde(skip_serializing_if = "<[_]>::is_empty")]
    additional_combats: &'a [crate::flow::turn::AdditionalCombat],
    #[serde(skip_serializing_if = "crate::state::is_zero")]
    additional_end_steps: u32,
    #[serde(skip_serializing_if = "crate::state::is_zero")]
    additional_upkeep_steps: u32,
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    in_additional_upkeep: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    combat_attackers: Option<crate::state::predicate::CardPredicate>,
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    combat_followed_by_main: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    extra_main_resume: Option<(u8, u8)>,
    #[serde(skip_serializing_if = "Option::is_none")]
    day_night: Option<crate::state::ability::DayNight>,
    current_phase: usize,
    current_step: usize,
    step_initialized: bool,
    turn_based_actions_complete: bool,
    cleanup_priority: bool,
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    active_drew_this_step: bool,
}

impl<'a> From<&'a TurnState> for CanonicalTurn<'a> {
    fn from(turn: &'a TurnState) -> Self {
        let counts = |map: &crate::flow::turn::TurnAbilityCounts| {
            let mut printed = Vec::new();
            let mut acquired = Vec::new();
            for (&key, count) in map.iter() {
                match (key.set, key.slot) {
                    (AbilitySet::Printed(face), AbilitySlot::Triggered(index)) => {
                        printed.push((key.source, (face, index), count))
                    }
                    _ => acquired.push((key, count)),
                }
            }
            (printed, acquired)
        };
        let (ability_triggers_this_turn, acquired_ability_triggers) =
            counts(&turn.ability_uses_this_turn);
        let (ability_resolutions_this_turn, acquired_ability_resolutions) =
            counts(&turn.ability_resolutions_this_turn);
        Self {
            player_controls: &turn.player_controls,
            active_player: turn.active_player,
            turn_number: turn.turn_number,
            lands_played: turn.lands_played,
            casts: &turn.casts,
            damage_pairs: &turn.damage_pairs,
            combat_hit_sources: &turn.combat_hit_sources,
            attacks_this_turn: &turn.attacks_this_turn,
            crewed_this_turn: &turn.crewed_this_turn,
            counters_put_this_turn: &turn.counters_put_this_turn,

            history: turn.history,
            graveyard_arrivals: &turn.graveyard_arrivals,
            drawn_this_turn: &turn.drawn_this_turn,
            entered_this_turn: &turn.entered_this_turn,
            ability_triggers_this_turn,
            ability_resolutions_this_turn,
            acquired_ability_triggers,
            acquired_ability_resolutions,
            extra_turns: &turn.extra_turns,
            beginning: turn.beginning.as_deref(),
            resume_with: turn.resume_with,
            additional_combats: &turn.additional_combats,
            additional_end_steps: turn.additional_end_steps,
            additional_upkeep_steps: turn.additional_upkeep_steps,
            in_additional_upkeep: turn.in_additional_upkeep,
            combat_attackers: turn.combat_attackers.as_deref().cloned(),
            combat_followed_by_main: turn.combat_followed_by_main,
            extra_main_resume: turn.extra_main_resume,
            day_night: turn.day_night,
            current_phase: turn.current_phase,
            current_step: turn.current_step,
            step_initialized: turn.step_initialized,
            turn_based_actions_complete: turn.turn_based_actions_complete,
            cleanup_priority: turn.cleanup_priority,
            active_drew_this_step: turn.active_drew_this_step,
        }
    }
}

#[derive(Serialize)]
struct CanonicalCombat {
    #[serde(skip_serializing_if = "Vec::is_empty")]
    first_strikers: Vec<PermanentId>,
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    regular_damage_step: bool,
    attackers: Vec<PermanentId>,
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    attacker_removed: bool,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    orphaned_blockers: Vec<PermanentId>,
    /// Omitted when every attacker attacks a player, preserving v31 player-only hashes.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    non_player_defenders: Vec<(PermanentId, Option<crate::flow::combat::AttackTarget>)>,
    attacker_to_blockers: Vec<(PermanentId, Vec<PermanentId>)>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    blocked: Vec<PermanentId>,
    #[serde(skip_serializing_if = "Option::is_none")]
    already_attacking: Option<usize>,
    attackers_to_declare: Vec<PermanentId>,
    blockers_to_declare: Vec<PermanentId>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    declined_attackers: Vec<PermanentId>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    declined_blockers: Vec<PermanentId>,
    #[serde(skip_serializing_if = "BTreeSet::is_empty")]
    detached_declarers: BTreeSet<PermanentId>,
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    attack_tax_charged: bool,
}

impl From<&CombatState> for CanonicalCombat {
    fn from(combat: &CombatState) -> Self {
        Self {
            first_strikers: combat.first_strikers.clone(),
            regular_damage_step: combat.regular_damage_step,
            attackers: combat.attackers().collect(),
            attacker_removed: combat.attacker_removed,
            orphaned_blockers: combat.orphaned_blockers.clone(),
            non_player_defenders: combat
                .attack_targets
                .iter()
                .copied()
                .filter(|(_, t)| !matches!(t, Some(crate::flow::combat::AttackTarget::Player(_))))
                .collect(),
            blocked: combat.blocked.clone(),
            attacker_to_blockers: combat
                .attacker_to_blockers
                .iter()
                .map(|(&attacker, blockers)| (attacker, blockers.clone()))
                .collect(),
            already_attacking: (combat.already_attacking != 0).then_some(combat.already_attacking),
            attackers_to_declare: combat.attackers_to_declare.clone(),
            blockers_to_declare: combat.blockers_to_declare.clone(),
            declined_attackers: combat.declined_attackers.clone(),
            declined_blockers: combat.declined_blockers.clone(),
            detached_declarers: combat.detached_declarers.clone(),
            attack_tax_charged: combat.attack_tax_charged,
        }
    }
}

#[derive(Serialize)]
struct CanonicalMatchState<'a> {
    procedure: &'a crate::flow::game::GameProcedure,
    #[serde(skip_serializing_if = "crate::state::player::DecklistDisclosure::is_open")]
    disclosure: crate::state::player::DecklistDisclosure,
    hash_contract_version: u32,
    content_schema_version: u32,
    #[serde(rename = "cards")]
    objects: Vec<CanonicalCard>,
    permanents: &'a PermanentVec<Option<crate::state::permanent::Permanent>>,
    #[serde(rename = "card_to_permanent")]
    object_to_permanent: &'a ObjectVec<Option<PermanentId>>,
    object_incarnations: Vec<u32>,
    #[serde(serialize_with = "crate::state::game_object::exact")]
    object_lki: Vec<(ObjectId, &'a PermanentLki)>,
    /// Omitted when empty: no spell has left the stack.
    #[serde(
        serialize_with = "crate::state::game_object::exact",
        skip_serializing_if = "Vec::is_empty"
    )]
    spell_lki: Vec<(ObjectId, &'a crate::state::stack_object::SpellLki)>,
    players: &'a [crate::state::player::Player; 2],
    zones: &'a crate::state::zone::ZoneManager,
    #[serde(skip_serializing_if = "Option::is_none")]
    library_top_exposure: Option<&'a [super::knowledge::LibraryExposure; 2]>,
    // The pending operation and current tops already encode the unchanged
    // case. Only the seats whose new top must stay hidden add state.
    #[serde(skip_serializing_if = "Option::is_none")]
    library_top_announcement: Option<u8>,
    turn: CanonicalTurn<'a>,
    priority: &'a crate::flow::priority::PriorityState,
    stack_objects: &'a [crate::state::stack_object::StackObject],
    combat: Option<CanonicalCombat>,
    events: &'a crate::flow::event::EventLedger,
    pending_events: &'a [crate::flow::event::GameEvent],
    observation_events: &'a [crate::flow::event::GameEvent],
    pending_triggers: &'a [crate::flow::trigger::PendingTrigger],
    trigger_placement: Option<&'a crate::flow::trigger::TriggerPlacement>,
    delayed_triggers: &'a [crate::flow::trigger::DelayedTrigger],
    exile_links: &'a [crate::flow::trigger::ExileLink],
    /// Omitted when empty, keeping hashes of states without them unchanged.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    #[serde(serialize_with = "crate::state::game_object::exact")]
    object_counters: Vec<(ObjectId, &'a crate::state::permanent::Counters)>,
    effects: &'a [crate::state::effect::ContinuousEffect],
    /// Omitted when empty, keeping hashes of states without grants unchanged.
    #[serde(skip_serializing_if = "crate::flow::cast_permission::CastPermissions::is_empty")]
    cast_permissions: &'a crate::flow::cast_permission::CastPermissions,
    suspended_decision: &'a Option<crate::flow::decision::SuspendedResolution>,
    #[serde(skip_serializing_if = "Option::is_none")]
    cast_caller: Option<&'a crate::flow::decision::SuspendedResolution>,
    trigger_enqueue_counter: u64,
    rng_probe: [u64; 8],
    allocation_watermark: u32,
}

impl<'a> CanonicalMatchState<'a> {
    fn new(state: &'a GameState, content: &ContentPack) -> Self {
        // Keep this exhaustive: adding a mutable GameState field must break the
        // build until its canonical representation is deliberately chosen.
        let GameState {
            procedure,
            disclosure,
            // Immutable roster facts already occur in the v16 object rows.
            cards: _,
            // Sampling history has no effect on ordinary rules execution.
            library_order_pins: _,
            library_top_exposure,
            library_top_announcement,
            objects,
            permanents,
            object_to_permanent,
            object_lki,
            spell_lki,
            players,
            zones,
            turn,
            priority,
            stack_objects,
            combat,
            events,
            pending_events,
            observation_events,
            pending_triggers,
            trigger_placement,
            delayed_triggers,
            exile_links,
            object_counters,
            effects,
            cast_permissions,
            suspended_decision,
            cast_caller,
            trigger_enqueue_counter,
            rng,
            id_gen,
        } = state;

        let objects = objects
            .iter()
            .map(|object| CanonicalCard {
                copied_characteristics: (!object.is_card()).then(|| content.object_row(object)),
                copy: object
                    .copy()
                    .or(object.masked_copy().map(|(_, copy)| copy))
                    .cloned(),
                object_id: object.id,
                definition_id: object.definition_id,
                backing_definition_id: object.backing().map(|(id, _)| *id),
                masked_copy_definition_id: object.masked_copy().map(|(id, _)| id),
                front_definition_id: object
                    .form_faces()
                    .filter(|faces| faces.back_up)
                    .map(|faces| faces.front.0),
                owner: object.owner,
            })
            .collect();
        let spell_lki = spell_lki
            .iter()
            .map(|(&object, lki)| (object, lki))
            .collect();
        let object_lki = object_lki
            .iter()
            .map(|(&object_ref, lki)| (object_ref, lki))
            .collect();
        let mut rng = rng.clone();
        let mut rng_probe = [0_u64; 8];
        for value in &mut rng_probe {
            *value = rng.next_u64();
        }

        Self {
            procedure,
            disclosure: *disclosure,
            hash_contract_version: MATCH_STATE_HASH_VERSION,
            content_schema_version: content.schema_version,
            objects,
            permanents,
            object_to_permanent,
            object_incarnations: zones.generations().collect(),
            object_lki,
            spell_lki,
            players,
            zones,
            library_top_exposure: library_top_exposure.as_deref(),
            library_top_announcement: library_top_announcement
                .as_ref()
                .and_then(|announcement| announcement.changed()),
            turn: CanonicalTurn::from(turn),
            priority,
            stack_objects,
            combat: combat.as_deref().map(CanonicalCombat::from),
            events,
            pending_events,
            observation_events,
            pending_triggers,
            trigger_placement: trigger_placement.as_deref(),
            delayed_triggers,
            exile_links,
            object_counters: object_counters
                .iter()
                .map(|(&id, counters)| (id, counters))
                .collect(),
            effects: effects.as_slice(),
            cast_permissions,
            suspended_decision,
            cast_caller: cast_caller.as_deref(),
            trigger_enqueue_counter: *trigger_enqueue_counter,
            rng_probe,
            allocation_watermark: id_gen.watermark(),
        }
    }
}

impl GameState {
    /// Canonical logical JSON with numeric definition IDs for in-process comparisons.
    pub(crate) fn deterministic_hash_value(&self) -> serde_json::Value {
        serde_json::to_value(CanonicalMatchState::new(self, default_content_pack()))
            .expect("canonical match state contains only serializable values")
    }

    /// Hash mutable match facts and the definitions they reference.
    ///
    /// Canonicalization uses fixed struct field order, semantic vector order,
    /// and sorted entries from ordered maps. It never observes allocations,
    /// definition allocation identity or formatting output.
    pub fn deterministic_hash(&self) -> MatchStateHash {
        self.deterministic_hash_over(default_content_pack())
    }

    /// Resolve this state's runtime definition IDs through `content`.
    pub fn deterministic_hash_over(&self, content: &ContentPack) -> MatchStateHash {
        let canonical = CanonicalMatchState::new(self, content);
        let digest = CardKeys::new(content)
            .digest(&canonical)
            .expect("canonical match state contains only serializable values");
        MatchStateHash {
            version: MATCH_STATE_HASH_VERSION,
            digest: *digest.as_bytes(),
        }
    }
}

impl Game {
    pub(crate) fn state_digest_over(&self, content: &ContentPack) -> String {
        state_digest(
            &self.state,
            content,
            self.action_space(),
            self.pending_choice.as_ref(),
            self.skip_trivial,
            self.skip_trivial_count,
        )
    }
}

/// Stable-key identity for a match and its current decision surface.
pub(crate) fn state_digest(
    state: &GameState,
    content: &ContentPack,
    actions: Option<&ActionSpace>,
    pending: Option<&PendingChoice>,
    skip_trivial: bool,
    skipped: usize,
) -> String {
    let surface = (
        CanonicalMatchState::new(state, content),
        actions,
        pending,
        skip_trivial,
        skipped,
    );
    CardKeys::new(content)
        .digest(&surface)
        .expect("canonical decision surface contains only serializable values")
        .to_hex()
        .to_string()
}

/// Turn-history counts above this compare alike in a loop fingerprint: no
/// card asks for an occurrence or amount this high, and a mandatory loop
/// passes every lower threshold before it is watched.
const LOOP_COUNT_SATURATION: u64 = 16;

impl GameState {
    /// CR 104.4b: the rules-relevant state a mandatory loop returns to,
    /// sampled after stabilization. The canonical match state, without what
    /// every repetition advances on its own: life and poison totals (the loop
    /// watch tracks their progress itself), the event logs, priority
    /// bookkeeping, identity and timestamp allocation, stack objects' ids,
    /// and turn-history counts past [`LOOP_COUNT_SATURATION`]. Anything a
    /// finite chain uses up (other counters, objects, cards, mana) stays in.
    pub(crate) fn loop_fingerprint(&self) -> u64 {
        use serde_json::Value;

        fn saturate(value: &mut Value) {
            match value {
                Value::Number(number) => {
                    if number.as_u64().is_some_and(|n| n > LOOP_COUNT_SATURATION) {
                        *value = Value::from(LOOP_COUNT_SATURATION);
                    }
                }
                Value::Array(items) => items.iter_mut().for_each(saturate),
                Value::Object(fields) => fields.values_mut().for_each(saturate),
                _ => {}
            }
        }

        let mut canonical = self.deterministic_hash_value();
        let state = canonical
            .as_object_mut()
            .expect("canonical match state is an object");
        for key in [
            "events",
            "pending_events",
            "observation_events",
            "priority",
            "trigger_enqueue_counter",
            "allocation_watermark",
        ] {
            state.remove(key);
        }
        if let Some(Value::Array(players)) = state.get_mut("players") {
            for player in players {
                let Some(player) = player.as_object_mut() else {
                    continue;
                };
                player.remove("life");
                // Poison is a total the watch tracks itself, like life; any
                // other player counter is used up and stays.
                if let Some(Value::Object(counters)) = player.get_mut("counters") {
                    counters.remove("poison");
                    if counters.is_empty() {
                        player.remove("counters");
                    }
                }
            }
        }
        // A stack object's id is its allocation order, renumbered each cycle.
        // Each entry is `{variant: body}`; the id lives in the body.
        // Stabilization already emptied `pending_triggers` and `trigger_placement`.
        if let Some(Value::Array(stack)) = state.get_mut("stack_objects") {
            for entry in stack {
                if let Some(variant) = entry.as_object_mut() {
                    for body in variant.values_mut() {
                        if let Some(fields) = body.as_object_mut() {
                            fields.remove("id");
                        }
                    }
                }
            }
        }
        if let Some(Value::Object(turn)) = state.get_mut("turn") {
            if let Some(history) = turn.get_mut("history") {
                saturate(history);
            }
            // Printed entries store the source and slot separately; acquired
            // entries store a key. Only the trailing count saturates.
            for (key, count_index) in [
                ("ability_triggers_this_turn", 2),
                ("ability_resolutions_this_turn", 2),
                ("acquired_ability_triggers", 1),
                ("acquired_ability_resolutions", 1),
            ] {
                if let Some(Value::Array(entries)) = turn.get_mut(key) {
                    for entry in entries {
                        if let Some(count) = entry.get_mut(count_index) {
                            saturate(count);
                        }
                    }
                }
            }
        }
        let bytes = serde_json::to_vec(&canonical).expect("canonical match state serializes");
        let digest = blake3::hash(&bytes);
        u64::from_le_bytes(digest.as_bytes()[..8].try_into().expect("eight bytes"))
    }
}
