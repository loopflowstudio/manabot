//! Rebuild a decision from one viewer's external referee projection.
//! Quiet placement has no past rules events. Unseen cards form one seeded
//! completion of the deck rosters, not a claim about the referee's deal.

use super::history_reads::PlayerHistoryFact;
use std::{
    collections::{BTreeMap, BTreeSet},
    sync::Arc,
};

use rand::seq::SliceRandom;
use serde::{Deserialize, Serialize};

mod ability_match;
mod projection;

use ability_match::AbilityRef;

use crate::{
    agent::action::{ActionSpace, AgentError},
    cards::content_pack::default_content_pack,
    flow::{
        combat::{AttackTarget, CombatState, DeclarationKind},
        decision::{
            Decision, EffectFrame, FrameCompletion, ResolutionTarget, SelectionOrigin,
            SuspendedResolution,
        },
        game::{Game, GameProcedure},
        opening::OpeningHands,
        proposed_event::ZoneEntry,
        trigger::{PendingTrigger, TriggerId},
        turn::{StepKind, TurnState, PHASE_STEPS},
    },
    state::{
        ability::{
            Effect, InlineTrigger, Modes, ObjectSelector, PaymentCost, PlayerSelector,
            TriggerCarrier,
        },
        card::{
            CardDefId, CardType, CardTypes, Keyword, Keywords, PrintedCharacteristics, Restriction,
        },
        effect::{Affected, ContinuousEffect, EffectDuration, Modification},
        game_object::{
            AbilitySource, AttachmentTarget, Object, ObjectId, ObjectKind, PermanentId, PlayerId,
            PublicId, Target,
        },
        mana::{Color, Mana},
        permanent::{CounterKind, Counters},
        player::GameSetup,
        stack_object::{
            ActivatedAbilityOnStack, SpellOnStack, StackObject, TriggeredAbilityOnStack,
        },
        zone::ZoneType,
    },
};

const MAX_CARDS: usize = 4096;
const MAX_VALUE: i32 = 100_000;

fn invalid(detail: impl std::fmt::Display) -> AgentError {
    AgentError(format!("external position: {detail}"))
}

fn seat(index: usize) -> Result<PlayerId, AgentError> {
    (index < 2)
        .then_some(PlayerId(index))
        .ok_or_else(|| invalid(format!("unknown seat {index}")))
}

#[derive(Clone, Copy, Deserialize, Serialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
enum RefKind {
    Card,
    Player,
    Stack,
}

#[derive(Clone, Copy, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct Ref {
    kind: RefKind,
    id: u32,
}

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct Seat {
    id: usize,
    life: i32,
    poison: i32,
    hand_size: usize,
    library_size: usize,
    lands_played: u32,
    mana_pool: Vec<u8>,
    cards_drawn: u32,
    spells_cast: u32,
    life_gained: u32,
    life_lost: u32,
}

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct Card {
    id: u32,
    name: Option<String>,
    owner: usize,
    controller: usize,
    zone: ZoneType,
    token: bool,
    face_down: bool,
    tapped: bool,
    summoning_sick: bool,
    damage: i32,
    counters: BTreeMap<String, i32>,
    attached_to: Option<Ref>,
    power: Option<i32>,
    toughness: Option<i32>,
    color_mask: u8,
    types: String,
    keywords: Vec<String>,
    entered_this_turn: bool,
    attacked_this_turn: bool,
    dealt_damage_this_turn: bool,
    dealt_combat_damage_this_turn: bool,
}

#[derive(Clone, Copy, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
enum StackKind {
    Spell,
    Ability,
    Trigger,
}

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct StackItem {
    id: u32,
    kind: StackKind,
    controller: Option<usize>,
    source: Option<Ref>,
    announced: Announced,
    ability: Option<AbilityRef>,
}

#[derive(Default, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct Announced {
    target_groups: Vec<Vec<Ref>>,
    kicked: bool,
    x: Option<u8>,
    modes: Vec<usize>,
}

fn valid_modes(rule: Option<&Modes>, announced: &Announced) -> bool {
    let Some(rule) = rule else {
        return announced.modes.is_empty();
    };
    if let Some(fixed) = rule.fixed_for(announced.kicked) {
        return announced.modes == fixed;
    }
    announced.modes.len() >= rule.min
        && announced.modes.iter().all(|&mode| mode < rule.modes.len())
        && announced.modes.iter().collect::<BTreeSet<_>>().len() == announced.modes.len()
        && (rule.up_to.is_some() || announced.modes.len() == 1)
}

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct WaitingTrigger {
    source: Option<Ref>,
    ability: AbilityRef,
    target_groups: Vec<TargetGroup>,
    mode_count: Option<usize>,
}

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct Attack {
    attacker: Ref,
    defender: Ref,
    blockers: Vec<Ref>,
    blocked: bool,
}

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct ExternalPosition {
    viewer: usize,
    turn: u32,
    phase: Option<String>,
    active_player: Option<usize>,
    priority_player: Option<usize>,
    seats: [Seat; 2],
    cards: Vec<Card>,
    stack: Vec<StackItem>,
    resolving: Option<StackItem>,
    combat: Vec<Attack>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pending_triggers: Vec<WaitingTrigger>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct MenuOption {
    #[serde(rename = "kind")]
    _kind: String,
    source: Option<Ref>,
    target: Option<Ref>,
    name: Option<String>,
    #[serde(rename = "target_groups")]
    _target_groups: Vec<TargetGroup>,
    ability: Option<AbilityRef>,
    #[serde(rename = "cast_route")]
    _cast_route: Option<String>,
}

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct TargetGroup {
    #[serde(rename = "min")]
    _min: usize,
    #[serde(rename = "max")]
    _max: usize,
    #[serde(rename = "candidates")]
    _candidates: Vec<Ref>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ExternalDecision {
    #[serde(rename = "type")]
    kind: String,
    position: ExternalPosition,
    method: String,
    options: Vec<MenuOption>,
    min: usize,
    max: usize,
    trigger_confirmation: Option<TriggerConfirmation>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct TriggerConfirmation {
    // A free choice to search the controller's library has no mana price.
    mana: Option<String>,
}

/// Public IDs are what the observation uses for action focus. Native
/// references are only valid within the reconstructed position.
#[derive(Debug, Default)]
pub struct PositionIdMap {
    cards: BTreeMap<u32, (ObjectId, Option<PermanentId>)>,
    stack: BTreeMap<u32, (PublicId, Option<ObjectId>)>,
    activation_offers: BTreeMap<u32, u32>,
}

#[derive(Debug, Default)]
#[cfg_attr(feature = "python", pyo3::pyclass(get_all, frozen))]
pub struct PositionLoss {
    pub opaque_stack_ids: Vec<u32>,
    pub truncated: bool,
}

/// Placement receipts for the occurrences supplied by the referee.
#[derive(Clone, Debug)]
pub(crate) struct ExternalTriggerBatch {
    count: u64,
    placed: Vec<(u32, u32)>,
}

impl ExternalTriggerBatch {
    pub(crate) fn record(&mut self, occurrence: TriggerId, stack: PublicId) {
        if occurrence.0 < self.count {
            self.placed.push((occurrence.0 as u32, stack.0));
        }
    }

    #[cfg(feature = "python")]
    pub(crate) fn finished(&self, game: &Game) -> Option<Vec<(u32, u32)>> {
        let waiting = game
            .state
            .trigger_placement
            .as_ref()
            .is_some_and(|placement| {
                placement
                    .remaining
                    .iter()
                    .chain(&placement.placing)
                    .any(|trigger| trigger.id.0 < self.count)
            });
        (!waiting).then(|| self.placed.clone())
    }
}

pub type PositionPublicIds = BTreeMap<&'static str, BTreeMap<u32, u32>>;

impl PositionIdMap {
    pub fn public_ids(&self, game: &Game) -> PositionPublicIds {
        BTreeMap::from([
            ("activation_offer", self.activation_offers.clone()),
            (
                "card",
                self.cards
                    .iter()
                    .map(|(&id, &(object, _))| (id, game.observed_object_id(object).0))
                    .collect(),
            ),
            (
                "permanent",
                self.cards
                    .iter()
                    .filter_map(|(&id, &(_, permanent))| {
                        Some((id, game.state.permanents[permanent?].as_ref()?.id.0))
                    })
                    .collect(),
            ),
            (
                "stack",
                self.stack
                    .iter()
                    .map(|(&id, &(stack, _))| (id, stack.0))
                    .collect(),
            ),
        ])
    }

    fn card(&self, reference: Ref) -> Result<(ObjectId, Option<PermanentId>), AgentError> {
        if reference.kind == RefKind::Card {
            if let Some(&location) = self.cards.get(&reference.id) {
                return Ok(location);
            }
        }
        Err(invalid(format!("unknown card reference {}", reference.id)))
    }

    fn permanent(&self, reference: Ref) -> Result<PermanentId, AgentError> {
        self.card(reference)?
            .1
            .ok_or_else(|| invalid(format!("card {} is not a permanent", reference.id)))
    }

    fn target(&self, game: &Game, reference: Ref) -> Result<Target, AgentError> {
        match reference.kind {
            RefKind::Player => Ok(Target::Player(seat(reference.id as usize)?)),
            RefKind::Stack => {
                let &(id, spell) = self
                    .stack
                    .get(&reference.id)
                    .ok_or_else(|| invalid(format!("unknown stack reference {}", reference.id)))?;
                Ok(spell.map_or(Target::StackAbility(id), Target::StackSpell))
            }
            RefKind::Card => {
                let (object, permanent) = self.card(reference)?;
                match game.state.zones.zone_of(object) {
                    Some(ZoneType::Graveyard) => Ok(Target::GraveyardCard(object)),
                    Some(ZoneType::Exile) => Ok(Target::ExiledCard(object)),
                    Some(ZoneType::Stack) => Ok(Target::StackSpell(object)),
                    _ => Ok(Target::Permanent(
                        permanent.ok_or_else(|| invalid("unsupported target zone"))?,
                    )),
                }
            }
        }
    }
}

const FORGE_STEPS: &[(StepKind, &str)] = &[
    (StepKind::Untap, "UNTAP"),
    (StepKind::Upkeep, "UPKEEP"),
    (StepKind::Draw, "DRAW"),
    (StepKind::Main, "MAIN1"),
    (StepKind::BeginningOfCombat, "COMBAT_BEGIN"),
    (StepKind::DeclareAttackers, "COMBAT_DECLARE_ATTACKERS"),
    (StepKind::DeclareBlockers, "COMBAT_DECLARE_BLOCKERS"),
    (
        StepKind::FirstStrikeCombatDamage,
        "COMBAT_FIRST_STRIKE_DAMAGE",
    ),
    (StepKind::CombatDamage, "COMBAT_DAMAGE"),
    (StepKind::EndOfCombat, "COMBAT_END"),
    (StepKind::PostcombatMain, "MAIN2"),
    (StepKind::End, "END_OF_TURN"),
    (StepKind::Cleanup, "CLEANUP"),
];

fn phase_step(phase: &str) -> Result<(usize, usize), AgentError> {
    let step = FORGE_STEPS
        .iter()
        .find(|(_, name)| *name == phase)
        .map(|(step, _)| *step);
    let step = step.map(|step| {
        if step == StepKind::FirstStrikeCombatDamage {
            StepKind::CombatDamage
        } else {
            step
        }
    });
    PHASE_STEPS
        .iter()
        .enumerate()
        .find_map(|(phase, steps)| {
            steps
                .iter()
                .position(|step_kind| Some(*step_kind) == step)
                .map(|step| (phase, step))
        })
        .ok_or_else(|| invalid(format!("unknown phase {phase}")))
}

fn normalized(label: &str) -> String {
    label.to_ascii_lowercase().replace(' ', "_")
}

fn counters(values: &BTreeMap<String, i32>) -> Result<Counters, AgentError> {
    let mut result = Counters::default();
    for (label, &value) in values {
        if !(0..=MAX_VALUE).contains(&value) {
            return Err(invalid(format!("counter {label} is out of range")));
        }
        let name = normalized(label);
        let kind = match label.as_str() {
            "+1/+1" => Some(CounterKind::PlusOnePlusOne),
            "-1/-1" => Some(CounterKind::MinusOneMinusOne),
            _ => CounterKind::ALL
                .into_iter()
                .find(|kind| kind.name() == name),
        }
        .ok_or_else(|| invalid(format!("unknown counter {label}")))?;
        result.change(kind, value);
    }
    Ok(result)
}

fn keywords(card: &Card) -> Keywords {
    let mut result = Keywords::default();
    for label in &card.keywords {
        if let Some(keyword) = Keyword::named(&normalized(label)) {
            result.insert(keyword);
        }
    }
    result
}

fn take_named(
    roster: &mut BTreeMap<String, Vec<ObjectId>>,
    name: &str,
) -> Result<ObjectId, AgentError> {
    roster.get_mut(name).and_then(Vec::pop).ok_or_else(|| {
        invalid(format!(
            "more copies of {name:?} are visible than are in the roster"
        ))
    })
}

impl Game {
    pub fn from_external_position(
        decision: ExternalDecision,
        setup: &GameSetup,
        seed: u64,
    ) -> Result<(Self, PositionIdMap, PositionLoss), AgentError> {
        let ExternalDecision {
            kind,
            position,
            method,
            options,
            min,
            max,
            trigger_confirmation,
        } = decision;
        let viewer = seat(position.viewer)?;
        if kind != "decision"
            || setup.players.len() != 2
            || position.cards.len() > MAX_CARDS
            || position.stack.len() > MAX_CARDS
            || position.combat.len() > MAX_CARDS
            || position.pending_triggers.len() > MAX_CARDS
            || options.len() > MAX_CARDS
            || min > max
            || max > MAX_CARDS
            || position.turn > MAX_VALUE as u32
        {
            return Err(invalid("invalid decision bounds"));
        }

        let content = default_content_pack();
        for config in &setup.players {
            let mut total = 0usize;
            for (name, &count) in config.deck.main.iter().chain(&config.deck.sideboard) {
                total = total.saturating_add(count);
                if count == 0 || total > MAX_CARDS || content.definition_id(name).is_none() {
                    return Err(invalid(format!("invalid roster entry {count} {name}")));
                }
            }
        }

        let opening = matches!(method.as_str(), "mulliganKeepHand" | "tuckCardsViaMulligan");
        let active =
            position
                .active_player
                .map(seat)
                .transpose()?
                .or(if method == "mulliganKeepHand" {
                    options
                        .first()
                        .and_then(|option| option.target)
                        .filter(|reference| reference.kind == RefKind::Player)
                        .map(|reference| seat(reference.id as usize))
                        .transpose()?
                } else {
                    None
                });
        let priority = position.priority_player.map(seat).transpose()?;
        if method == "chooseSpellAbilityToPlay" && priority != Some(viewer) {
            return Err(invalid("viewer does not hold priority"));
        }
        let mut game = Self::undealt(setup, seed, false);
        game.state.priority_mut().holder = priority.unwrap_or(viewer);
        game.state.turn = TurnState::new(active.unwrap_or(viewer));
        game.state.turn.turn_number = position.turn;
        if opening {
            let bottom = method == "tuckCardsViaMulligan";
            if min != max || min > 7 || (bottom && min == 0) {
                return Err(invalid("invalid London mulligan count"));
            }
            game.state.procedure =
                GameProcedure::OpeningHands(OpeningHands::external(viewer, min as u8, bottom));
        } else {
            let phase = position
                .phase
                .as_deref()
                .ok_or_else(|| invalid("missing phase"))?;
            if active.is_none() || position.turn == 0 {
                return Err(invalid("missing active turn"));
            }
            (game.state.turn.current_phase, game.state.turn.current_step) = phase_step(phase)?;
            game.state.procedure = GameProcedure::Playing;
            game.state.turn.step_initialized = true;
            game.state.turn.turn_based_actions_complete =
                !matches!(method.as_str(), "declareAttackers" | "declareBlockers");
            game.state.turn.cleanup_priority =
                method == "chooseSpellAbilityToPlay" && phase == "CLEANUP";
            if game.state.turn.current_phase == 2 {
                game.state.combat = Some(Box::default());
            }
        }

        let mut roster = [BTreeMap::new(), BTreeMap::new()];
        for (owner, pool) in roster.iter_mut().enumerate() {
            for &object in game
                .state
                .zones
                .zone_objects(ZoneType::Library, PlayerId(owner))
                .iter()
            {
                pool.entry(game.state[object].name.clone())
                    .or_insert_with(Vec::new)
                    .push(object);
            }
        }
        let mut map = PositionIdMap::default();
        for card in &position.cards {
            let owner = seat(card.owner)?;
            let controller = seat(card.controller)?;
            if map.cards.contains_key(&card.id)
                || card.zone == ZoneType::Library
                || (card.zone == ZoneType::Hand && owner != viewer)
            {
                return Err(invalid(format!("unexpected visible card {}", card.id)));
            }
            let name = card
                .name
                .as_deref()
                .filter(|_| !card.face_down)
                .ok_or_else(|| invalid("face-down or anonymous card is not modeled"))?;
            if [card.power, card.toughness, Some(card.damage)]
                .into_iter()
                .flatten()
                .any(|v| !(-MAX_VALUE..=MAX_VALUE).contains(&v))
            {
                return Err(invalid(format!("characteristics out of range on {name}")));
            }
            let object = if card.token {
                game.external_token(card, name, owner)?
            } else {
                take_named(&mut roster[owner.0], name)?
            };
            let permanent = if card.zone == ZoneType::Battlefield {
                let id = game.place_injected_permanent(
                    object,
                    controller,
                    ZoneEntry {
                        tapped: card.tapped,
                        ..Default::default()
                    },
                    position
                        .turn
                        .saturating_sub(u32::from(!card.entered_this_turn)),
                    card.summoning_sick,
                );
                let permanent = game.state.permanents[id]
                    .as_mut()
                    .ok_or_else(|| invalid("permanent was not installed"))?;
                permanent.damage = card.damage;
                permanent.counters = counters(&card.counters)?;
                if card.damage > 0 {
                    permanent.history.record_taken();
                }
                if card.dealt_combat_damage_this_turn {
                    permanent.history.record_dealt_combat();
                    if game
                        .pool_history_reads
                        .reads(super::history_reads::HistoryReads::SOURCE_DAMAGE)
                    {
                        permanent.history.record_dealt_ever();
                    }
                }
                if card.attacked_this_turn {
                    game.state.turn.record_attack(object);
                    game.state
                        .record_player(controller, PlayerHistoryFact::Attacked)
                        .attacked = true;
                }
                if card.entered_this_turn {
                    game.state.record_entered(object, controller);
                    if content
                        .definition(game.state[object].definition_id)
                        .is_some_and(|definition| definition.printed.types.is_land())
                    {
                        game.state
                            .record_player(controller, PlayerHistoryFact::LandEntered)
                            .land_entered = true;
                    }
                }
                Some(id)
            } else {
                game.state.place_object(object, owner, card.zone);
                if !card.counters.is_empty() {
                    game.state
                        .object_counters
                        .insert(object, counters(&card.counters)?);
                }
                None
            };
            map.cards.insert(card.id, (object, permanent));
        }

        // The top cards in an active scry/surveil prompt are visible, but the
        // rest of the library is not. Bind just those disclosed copies.
        let mut looked = Vec::new();
        if matches!(method.as_str(), "arrangeForScry" | "arrangeForSurveil") {
            for option in &options {
                let (
                    Some(Ref {
                        kind: RefKind::Card,
                        id,
                    }),
                    Some(name),
                ) = (option.source, option.name.as_deref())
                else {
                    return Err(invalid("library choice without a named card"));
                };
                let object = take_named(&mut roster[viewer.0], name)?;
                if map.cards.insert(id, (object, None)).is_some() {
                    return Err(invalid("duplicate inspected card"));
                }
                looked.push(object);
            }
        } else if matches!(
            method.as_str(),
            "chooseCardsToDiscardFrom" | "choosePermanentsToSacrifice"
        ) {
            for option in &options {
                looked.push(
                    map.card(
                        option
                            .source
                            .ok_or_else(|| invalid("selection without a source"))?,
                    )?
                    .0,
                );
            }
        }

        let mut seen_seats = [false; 2];
        for wire in position.seats {
            let player = seat(wire.id)?;
            if std::mem::replace(&mut seen_seats[player.0], true) {
                return Err(invalid("duplicate seat"));
            }
            game.install_external_seat(
                player,
                viewer,
                wire,
                std::mem::take(&mut roster[player.0]),
                &looked,
                &method,
            )?;
        }

        for card in &position.cards {
            let Some(host) = card.attached_to else {
                continue;
            };
            let id = map.permanent(Ref {
                kind: RefKind::Card,
                id: card.id,
            })?;
            let target = match host.kind {
                RefKind::Player => AttachmentTarget::of_player(seat(host.id as usize)?),
                _ => {
                    map.permanent(host)?;
                    AttachmentTarget::Permanent(map.card(host)?.0)
                }
            };
            game.state.permanents[id]
                .as_mut()
                .ok_or_else(|| invalid("attachment is not a permanent"))?
                .attached_to = Some(target);
        }
        game.install_external_residuals(&position.cards, &map)?;
        let mut loss = PositionLoss {
            truncated: position.resolving.is_some(),
            ..Default::default()
        };
        if let Some(item) = position
            .resolving
            .as_ref()
            .filter(|item| item.kind == StackKind::Spell)
        {
            let source = map
                .card(
                    item.source
                        .ok_or_else(|| invalid("missing resolving spell card"))?,
                )?
                .0;
            if game.state.zones.zone_of(source) != Some(ZoneType::Stack) {
                return Err(invalid("resolving spell card is outside the stack zone"));
            }
            // Account for the physical copy without re-queuing the resolution or
            // making the still-resolving card available as a graveyard target.
            game.state.zones.remove_object(source);
        }
        game.install_external_stack(&position.stack, &mut map, &mut loss)?;
        game.install_external_combat(position.combat, &map)?;
        if matches!(
            position.phase.as_deref(),
            Some("COMBAT_DAMAGE" | "COMBAT_FIRST_STRIKE_DAMAGE")
        ) {
            let first_strikers = game.first_strikers().collect();
            let combat = game.state.combat.get_or_insert_default();
            combat.first_strikers = first_strikers;
            combat.regular_damage_step = position.phase.as_deref() == Some("COMBAT_DAMAGE")
                && !combat.first_strikers.is_empty();
            if position.phase.as_deref() == Some("COMBAT_FIRST_STRIKE_DAMAGE")
                && combat.first_strikers.is_empty()
            {
                return Err(invalid("first-strike damage has no visible first striker"));
            }
        }
        game.refresh_control();
        game.sync_enduring_story();
        game.sync_start_your_engines();

        if method == "chooseSpellAbilityToPlay" {
            for (index, option) in options.iter().enumerate() {
                if let Some(ability_index) = game.external_activation_offer(option, &map) {
                    map.activation_offers
                        .insert(index as u32, ability_index as u32);
                }
            }
        }
        let space = if matches!(
            method.as_str(),
            "orderAndPlaySimultaneousSa"
                | "orderSimultaneousSa"
                | "playTrigger"
                | "chooseTargetsFor"
                | "chooseModeForAbility"
        ) {
            game.install_external_triggers(&position.pending_triggers, &map, viewer)?;
            game.flush_triggers()
                .ok_or_else(|| invalid("no pending trigger decision"))?
        } else {
            if !position.pending_triggers.is_empty() {
                return Err(invalid("unexpected pending trigger batch"));
            }
            if method == "confirmTrigger" {
                game.external_trigger_confirmation(
                    position.resolving.as_ref(),
                    trigger_confirmation.as_ref(),
                    &map,
                    viewer,
                )?
            } else {
                game.external_action_space(&method, viewer, min, max, looked)?
            }
        };
        game.refresh_visible_cards();
        if space.actions.is_empty() || space.player != Some(viewer) {
            return Err(invalid(format!(
                "{method} did not produce a decision for seat {}",
                viewer.0
            )));
        }
        game.publish_action_space(space);
        game.assert_stack_consistent();
        Ok((game, map, loss))
    }

    fn external_trigger_confirmation(
        &mut self,
        resolving: Option<&StackItem>,
        confirmation: Option<&TriggerConfirmation>,
        map: &PositionIdMap,
        viewer: PlayerId,
    ) -> Result<ActionSpace, AgentError> {
        let unmatched = || invalid("unmatched trigger confirmation");
        let item = resolving
            .filter(|item| item.kind == StackKind::Trigger && item.controller == Some(viewer.0))
            .ok_or_else(unmatched)?;
        let confirmation = confirmation.ok_or_else(unmatched)?;
        let source = map
            .card(item.source.ok_or_else(unmatched)?)
            .map_err(|_| unmatched())?
            .0;
        let definition_id = self.state.source_base(source).0;
        let (face, index) = item
            .resolved_slot(definition_id, self.state.zones.zone_of(source))
            .ok_or_else(unmatched)?;
        let rule = face.abilities[index].trigger_rule();
        if rule.intervening_if.is_some() {
            return Err(unmatched());
        }
        let program = rule.program.selected(&item.announced.modes);
        // The wrapper asks before its body starts. A target clause only binds
        // the already-announced targets, so its first instruction is still at
        // the start of resolution.
        let first = match program.first() {
            Some(Effect::TargetClause { effects, .. }) => effects.first(),
            first => first,
        };
        let effect = match (confirmation.mana.as_deref(), first) {
            (Some(mana), Some(effect @ Effect::OptionalPayment { cost, .. }))
                if matches!(&**cost, PaymentCost::Mana(cost)
                    if ability_match::mana_matches(mana, cost)) =>
            {
                effect
            }
            (None, Some(effect @ Effect::ChooseOne { options }))
                if matches!(
                    options.as_slice(),
                    [yes, no] if no.is_empty()
                        && matches!(yes.as_slice(), [Effect::SelectObjects {
                            from: ObjectSelector::Zone(ZoneType::Library), ..
                        }])
                ) =>
            {
                effect
            }
            _ => return Err(unmatched()),
        };
        let identity = AbilitySource::exact(source);
        let x = i32::from(item.announced.x.unwrap_or_default());
        let mut frame = EffectFrame {
            source_identity: Some(identity),
            ability_face: Some(definition_id),
            kicked: item.announced.kicked,
            x,
            completion: FrameCompletion::Continue,
            ..EffectFrame::new(viewer, Vec::new())
        };
        let requirements = rule.target_requirements(Some(&item.announced.modes));
        match (
            requirements.as_ref(),
            item.announced.target_groups.as_slice(),
        ) {
            ([], []) => (),
            ([requirement], [group])
                if requirement.relation.is_none() && requirement.together.is_none() =>
            {
                let [reference] = group.as_slice() else {
                    return Err(unmatched());
                };
                let target = map.target(self, *reference).map_err(|_| unmatched())?;
                let targeting = self.targeting_source(viewer, source);
                if !self.target_fits_clause(
                    target,
                    requirement,
                    &targeting,
                    identity,
                    None,
                    x,
                    &frame.spent,
                    false,
                ) {
                    return Err(unmatched());
                }
                frame.targets.push(ResolutionTarget {
                    target,
                    requirement: 0,
                    legal: true,
                    division: 0,
                });
            }
            _ => return Err(unmatched()),
        }
        let decision = self
            .execute_frame_effect(effect, &mut frame)
            .ok_or_else(unmatched)?;
        *self.state.suspended_decision_mut() = Some(SuspendedResolution { frame, decision });
        self.suspended_decision_action_space().ok_or_else(unmatched)
    }

    fn install_external_triggers(
        &mut self,
        waiting: &[WaitingTrigger],
        map: &PositionIdMap,
        viewer: PlayerId,
    ) -> Result<(), AgentError> {
        let unmatched = || invalid("unmatched pending trigger");
        let mut pending = Vec::with_capacity(waiting.len());
        for (index, trigger) in waiting.iter().enumerate() {
            let source = map.card(trigger.source.ok_or_else(unmatched)?)?.0;
            let zone = self.state.zones.zone_of(source).ok_or_else(unmatched)?;
            let definition_id = self.state.source_base(source).0;
            let face = &default_content_pack()
                .definition(definition_id)
                .ok_or_else(unmatched)?
                .printed;
            if trigger.ability.target_group_count != trigger.target_groups.len() {
                return Err(unmatched());
            }
            let ability_index = trigger
                .ability
                .pending_trigger(face, trigger.mode_count, zone)
                .ok_or_else(unmatched)?;
            pending.push(PendingTrigger::new(
                TriggerId(index as u64),
                viewer,
                AbilitySource::exact(source),
                ability_index,
            ));
        }
        let count = pending.len() as u64;
        *self.state.trigger_enqueue_counter_mut() = count;
        *self.state.pending_triggers_mut() = pending;
        self.external_trigger_batch = Some(Box::new(ExternalTriggerBatch {
            count,
            placed: Vec::with_capacity(waiting.len()),
        }));
        Ok(())
    }

    fn external_activation_offer(&self, option: &MenuOption, map: &PositionIdMap) -> Option<usize> {
        let (object, permanent) = map.card(option.source?).ok()?;
        let face = self.state.object(object).ok()?;
        let zone = self.state.zones.zone_of(object)?;
        let identity = option.ability.as_ref()?;
        let index = identity.activation_offer(face, zone)?;
        // Layer effects may grant or remove abilities and shift the action's index.
        if let Some(id) = permanent {
            let view = self.layer_view(id);
            let effective = view.activated_abilities.get(index)?;
            let printed = &face.activated_abilities[index];
            if effective.acquired.is_some()
                || effective.effects != printed.effects
                || effective.costs != printed.costs
                || effective.zone != printed.zone
                || !identity.cost.as_ref()?.matches(effective)
            {
                return None;
            }
        }
        Some(index)
    }

    fn install_external_seat(
        &mut self,
        player: PlayerId,
        viewer: PlayerId,
        wire: Seat,
        remaining: BTreeMap<String, Vec<ObjectId>>,
        looked: &[ObjectId],
        method: &str,
    ) -> Result<(), AgentError> {
        let history = self.state.record_players(
            player,
            &[
                PlayerHistoryFact::CardsDrawn,
                PlayerHistoryFact::LifeLost,
                PlayerHistoryFact::LifeGained,
            ],
        );
        history.cards_drawn = wire.cards_drawn;
        history.life_lost = wire.life_lost;
        history.life_gained = wire.life_gained;
        self.state.turn.casts_mut().unidentified[player.0] = wire.spells_cast;
        if self.active_player() == player {
            self.state.turn.lands_played = wire.lands_played;
        }
        if wire.mana_pool.len() > MAX_CARDS
            || !(0..=MAX_VALUE).contains(&wire.poison)
            || !(-MAX_VALUE..=MAX_VALUE).contains(&wire.life)
            || [
                wire.cards_drawn,
                wire.lands_played,
                wire.spells_cast,
                wire.life_gained,
                wire.life_lost,
            ]
            .into_iter()
            .any(|count| count > MAX_VALUE as u32)
        {
            return Err(invalid("seat values out of range"));
        }
        let mut mana = Mana::default();
        for mask in wire.mana_pool {
            let index = match mask {
                0 | 32 => Color::Colorless as usize,
                1 | 2 | 4 | 8 | 16 => mask.trailing_zeros() as usize,
                _ => return Err(invalid(format!("unknown mana color {mask}"))),
            };
            mana.mana[index] = mana.mana[index]
                .checked_add(1)
                .ok_or_else(|| invalid("mana pool overflow"))?;
        }
        let state = &mut *self.state;
        let seat = &mut state.players[player.0];
        seat.life = wire.life;
        seat.counters.change(CounterKind::Poison, wire.poison);
        seat.mana_pool.add(&mana, None);

        let mut library: Vec<_> = remaining.into_values().flatten().collect();
        library.shuffle(&mut state.rng);
        let mut hand = state.zones.zone_objects(ZoneType::Hand, player).to_vec();
        let hidden = wire
            .hand_size
            .checked_sub(hand.len())
            .ok_or_else(|| invalid("visible hand exceeds hand size"))?;
        if player == viewer {
            if hidden != 0 {
                return Err(invalid("viewer's hand is incomplete"));
            }
            if matches!(method, "arrangeForScry" | "arrangeForSurveil") {
                library.extend(looked.iter().rev().copied());
            }
        }
        if wire.library_size.checked_add(hidden) != Some(library.len()) {
            return Err(invalid(format!(
                "seat {} roster does not account for its hand and library",
                player.0
            )));
        }
        hand.extend(library.split_off(wire.library_size));
        state.reassign_hidden(player, hand, library);
        Ok(())
    }

    fn external_token(
        &mut self,
        card: &Card,
        name: &str,
        owner: PlayerId,
    ) -> Result<ObjectId, AgentError> {
        let content = default_content_pack();
        let (type_line, subtypes) = card.types.split_once(" - ").unwrap_or((&card.types, ""));
        let printed_types = CardTypes::new(type_line.split_whitespace().filter_map(|name| {
            serde_json::from_value::<CardType>(serde_json::Value::String(name.to_owned())).ok()
        }));
        if printed_types.types.is_empty() {
            return Err(invalid(format!("unknown token type line {:?}", card.types)));
        }
        let wanted_colors = Color::COLORS
            .into_iter()
            .filter(|color| color.bit() & card.color_mask != 0)
            .collect();
        let wanted_subtypes = subtypes
            .split_whitespace()
            .map(str::to_owned)
            .collect::<Vec<_>>();
        let name_matches =
            |printed: &str| printed.trim_end_matches(" Token") == name.trim_end_matches(" Token");
        let mut candidates = content.definitions().filter(|definition| {
            let printed = &definition.printed;
            definition.kind == ObjectKind::Token
                && name_matches(&printed.name)
                && printed.types == printed_types
                && printed.subtypes == wanted_subtypes
                && printed.color_override.as_ref() == Some(&wanted_colors)
        });
        if let Some(definition) = candidates.next() {
            if candidates.next().is_none() {
                return self
                    .prepare_token(definition.key, owner, None)
                    .ok_or_else(|| invalid("catalog token could not be placed"));
            }
        }
        let (power, toughness) = match (card.power, card.toughness) {
            // The wire only has layer-computed P/T. Strip the counters we
            // install below to avoid baking them into the fallback printing.
            (Some(p), Some(t)) => {
                let cs = counters(&card.counters)?;
                let n = cs.get(CounterKind::PlusOnePlusOne) - cs.get(CounterKind::MinusOneMinusOne);
                (Some(p - n), Some(t - n))
            }
            _ => (None, None),
        };
        let printed = PrintedCharacteristics {
            name: name.to_owned(),
            types: printed_types,
            subtypes: wanted_subtypes,
            color_override: Some(wanted_colors),
            power,
            toughness,
            keywords: keywords(card),
            ..Default::default()
        };
        let id = self.state.id_gen_mut().next_id();
        Ok(self.add_object(Object::from_definition(
            id,
            owner,
            CardDefId::ANONYMOUS,
            Arc::new(printed),
            ObjectKind::Token,
        )))
    }

    fn install_external_residuals(
        &mut self,
        cards: &[Card],
        map: &PositionIdMap,
    ) -> Result<(), AgentError> {
        let mut residuals = Vec::new();
        let board = self.layer_board();
        for card in cards
            .iter()
            .filter(|card| card.zone == ZoneType::Battlefield)
        {
            let (object, Some(permanent)) = map.card(Ref {
                kind: RefKind::Card,
                id: card.id,
            })?
            else {
                return Err(invalid("missing permanent for residual effect"));
            };
            let view = board.view(permanent);
            let wanted = keywords(card);
            let added = wanted.without(view.keywords);
            let removed = view.keywords.without(wanted);
            let controller = seat(card.controller)?;
            let mut push = |modification| residuals.push((object, controller, modification));
            if let (Some(p), Some(t)) = (card.power, card.toughness) {
                if !view.is_creature() {
                    push(Modification::BecomeCreature);
                }
                if p != view.power || t != view.toughness {
                    push(Modification::ModifyPt {
                        power: p - view.power,
                        toughness: t - view.toughness,
                    });
                }
            }
            if added.iter().next().is_some() {
                push(Modification::AddKeywords(added));
            }
            if removed.iter().next().is_some() {
                push(Modification::LoseKeywords(removed));
            }
            for label in &card.keywords {
                match label.trim_end_matches('.').to_ascii_lowercase().as_str() {
                    "can't be blocked" => {
                        push(Modification::Restriction(Restriction::CantBeBlocked))
                    }
                    "can't block" => push(Modification::Restriction(Restriction::CantBlock)),
                    _ => (),
                }
            }
        }
        let records: Vec<_> = residuals
            .into_iter()
            .map(|(object, controller, modification)| ContinuousEffect {
                timestamp: self.state.id_gen_mut().next_timestamp(),
                source: None,
                source_object: None,
                controller,
                affected: Affected::Object(object),
                modification,
                duration: EffectDuration::EndOfTurn,
            })
            .collect();
        self.push_effects(records);
        Ok(())
    }

    fn install_external_stack(
        &mut self,
        stack: &[StackItem],
        map: &mut PositionIdMap,
        loss: &mut PositionLoss,
    ) -> Result<(), AgentError> {
        let mut spells = BTreeSet::new();
        for item in stack.iter().rev() {
            let spell = if item.kind == StackKind::Spell {
                let source = map
                    .card(
                        item.source
                            .ok_or_else(|| invalid("stack spell is not visible"))?,
                    )?
                    .0;
                if self.state.zones.zone_of(source) != Some(ZoneType::Stack)
                    || !spells.insert(source)
                {
                    return Err(invalid("stack entry has no unique spell card"));
                }
                Some(source)
            } else {
                None
            };
            if map
                .stack
                .insert(item.id, (self.state.id_gen_mut().next_id(), spell))
                .is_some()
            {
                return Err(invalid("duplicate stack id"));
            }
        }
        if self
            .state
            .players
            .iter()
            .map(|p| {
                self.state
                    .zones
                    .zone_objects(ZoneType::Stack, PlayerId(p.index))
                    .len()
            })
            .sum::<usize>()
            != spells.len()
        {
            return Err(invalid("stack zone contains a card with no stack entry"));
        }

        // Forge iterates top first and managym pops from the end.
        for item in stack.iter().rev() {
            let controller = seat(
                item.controller
                    .ok_or_else(|| invalid("missing stack controller"))?,
            )?;
            let (id, spell) = map.stack[&item.id];
            let source = spell
                .or_else(|| {
                    item.source
                        .and_then(|reference| map.card(reference).ok().map(|row| row.0))
                })
                .unwrap_or_else(|| {
                    // A token may have ceased to exist or the source may be
                    // hidden. Keep the ability targetable without exposing a card.
                    let id = self.state.id_gen_mut().next_id();
                    self.add_object(Object::from_definition(
                        id,
                        controller,
                        CardDefId::ANONYMOUS,
                        Arc::new(PrintedCharacteristics::default()),
                        ObjectKind::Token,
                    ))
                });
            let announced = &item.announced;
            let mut targets = Vec::new();
            let mut target_req_indices = Vec::new();
            for (index, group) in announced.target_groups.iter().enumerate() {
                for &reference in group {
                    targets.push(map.target(self, reference)?);
                    target_req_indices.push(index);
                }
            }
            let (source_definition_id, source_base) = self.state.source_base(source);
            let x = announced.x.unwrap_or_default();
            let resolved =
                item.resolved_slot(source_definition_id, self.state.zones.zone_of(source));
            if item.kind != StackKind::Spell && resolved.is_none() {
                loss.opaque_stack_ids.push(item.id);
            }
            let object = match item.kind {
                StackKind::Spell => {
                    let spell = &self.state[source];
                    if !valid_modes(spell.spell_modes(), announced) {
                        return Err(invalid("stack spell has unmatched modes"));
                    }
                    let requirements = spell.target_requirements_for_modes(&announced.modes);
                    if requirements.len() != announced.target_groups.len()
                        || requirements
                            .iter()
                            .any(|requirement| requirement.division.is_some())
                    {
                        return Err(invalid("stack spell has unmatched target clauses"));
                    }
                    StackObject::Spell(SpellOnStack {
                        leave_stack: Default::default(),
                        cast_from: ZoneType::Hand,
                        from_prepared: false,
                        profile: Default::default(),
                        id,
                        object: source,
                        controller,
                        source_definition_id,
                        answers: managym_state::stack_object::TargetAnswers {
                            chosen: targets,
                            clauses: target_req_indices,
                            divisions: Vec::new(),
                        },
                        kicked: announced.kicked,
                        x,
                        replicate: 0,
                        storm: 0,
                        casualty: Vec::new(),
                        conspire: 0,
                        chosen_modes: announced.modes.clone(),
                        spent: Default::default(),
                        extra_entry_counters: None,
                        sneak_defender: None,
                    })
                }
                StackKind::Ability => {
                    let ability = resolved.map(|(face, index)| &face.activated_abilities[index]);
                    StackObject::ActivatedAbility(ActivatedAbilityOnStack {
                        effects: ability.map_or_else(Vec::new, |ability| ability.effects.clone()),
                        copiable_ability: None,
                        program: ability.is_none(),
                        cant_be_copied: ability.is_some_and(|ability| ability.cant_be_copied),
                        source_transforms: 0,
                        inherited_from: None,
                        id,
                        controller,
                        source_definition_id,
                        source_object: source,
                        ability_index: resolved.map_or(0, |(_, index)| index),
                        answers: managym_state::stack_object::TargetAnswers {
                            chosen: targets,
                            clauses: target_req_indices,
                            divisions: Vec::new(),
                        },
                        attached: None,
                        x: i32::from(x),
                        linked_set: None,
                        loyalty_change: ability
                            .and_then(|ability| ability.loyalty_cost())
                            .map(|cost| cost.counter_change(i32::from(x))),
                        acquired: None,
                        paid: Default::default(),
                    })
                }
                StackKind::Trigger => {
                    let index = resolved.map(|(_, index)| index);
                    StackObject::TriggeredAbility(TriggeredAbilityOnStack {
                        source_face: (source_definition_id == CardDefId::ANONYMOUS).then(|| {
                            self.state.object(source).map_or_else(
                                |_| Arc::new(source_base.clone()),
                                Object::copiable_definition,
                            )
                        }),
                        program: index.is_none(),
                        follows_departure: false,
                        triggering_amount: 0,
                        remembered: Vec::new(),
                        source_transforms: 0,
                        id,
                        controller,
                        source_identity: Some(AbilitySource::exact(source)),
                        source_lki: None,
                        source_definition_id: Some(source_definition_id),
                        ability_index: index.unwrap_or_default(),
                        answers: managym_state::stack_object::TargetAnswers {
                            chosen: targets,
                            clauses: target_req_indices,
                            divisions: Vec::new(),
                        },
                        context: None,
                        departed: None,
                        player: None,
                        kicked: announced.kicked,
                        x: i32::from(x),
                        spent: Default::default(),
                        chosen_modes: index.map_or_else(Vec::new, |_| announced.modes.clone()),
                        inline: index.is_none().then(|| {
                            Box::new(InlineTrigger::new(
                                TriggerCarrier::Delayed,
                                Vec::<Effect>::new(),
                            ))
                        }),
                        inherited_from: None,
                        acquired: None,
                    })
                }
            };
            self.state.stack_objects_mut().push(object);
        }
        Ok(())
    }

    fn install_external_combat(
        &mut self,
        attacks: Vec<Attack>,
        map: &PositionIdMap,
    ) -> Result<(), AgentError> {
        if attacks.is_empty() {
            return Ok(());
        }
        if self.state.combat.is_none() {
            return Err(invalid("combat rows outside a combat phase"));
        }
        let mut combat = CombatState::default();
        for attack in attacks {
            let attacker = map.permanent(attack.attacker)?;
            let defender = match attack.defender.kind {
                RefKind::Player => AttackTarget::Player(seat(attack.defender.id as usize)?),
                _ => {
                    map.permanent(attack.defender)?;
                    AttackTarget::Permanent(map.card(attack.defender)?.0)
                }
            };
            let blockers = attack
                .blockers
                .into_iter()
                .map(|blocker| map.permanent(blocker))
                .collect::<Result<Vec<_>, _>>()?;
            if combat
                .attacker_to_blockers
                .insert(attacker, blockers)
                .is_some()
            {
                return Err(invalid("duplicate combat attacker"));
            }
            combat.attack_targets.push((attacker, Some(defender)));
            if attack.blocked {
                combat.blocked.push(attacker);
            }
            self.state.permanents[attacker]
                .as_mut()
                .ok_or_else(|| invalid("attacker is not a permanent"))?
                .attacking = true;
        }
        combat.already_attacking = combat.attack_targets.len();
        self.state.combat = Some(Box::new(combat));
        Ok(())
    }

    fn external_action_space(
        &mut self,
        method: &str,
        viewer: PlayerId,
        min: usize,
        max: usize,
        looked: Vec<ObjectId>,
    ) -> Result<ActionSpace, AgentError> {
        let space = match method {
            "chooseSpellAbilityToPlay" => return Ok(self.priority_action_space(viewer)),
            "mulliganKeepHand" | "tuckCardsViaMulligan" => self.opening_actions(),
            "declareAttackers" => {
                if self.active_player() != viewer
                    || self.state.turn.current_step != 1
                    || self.state.turn.current_phase != 2
                {
                    return Err(invalid(
                        "attacker declaration outside the viewer's attack step",
                    ));
                }
                let eligible = self.eligible_attackers(viewer);
                self.state
                    .combat
                    .get_or_insert_default()
                    .attackers_to_declare = eligible;
                self.state
                    .next_declarer(DeclarationKind::Attackers)
                    .map(|attacker| {
                        self.declare_attacker_action_space(
                            viewer,
                            attacker,
                            &mut Default::default(),
                        )
                    })
            }
            "declareBlockers" => {
                if self.active_player() == viewer
                    || self.state.turn.current_step != 2
                    || self.state.turn.current_phase != 2
                {
                    return Err(invalid(
                        "blocker declaration outside the viewer's block step",
                    ));
                }
                let eligible = self.eligible_blockers(viewer);
                self.state
                    .combat
                    .get_or_insert_default()
                    .blockers_to_declare = eligible;
                self.state
                    .next_declarer(DeclarationKind::Blockers)
                    .map(|blocker| self.declare_blocker_action_space(viewer, blocker))
            }
            "arrangeForScry"
            | "arrangeForSurveil"
            | "chooseCardsToDiscardToMaximumHandSize"
            | "chooseCardsToDiscardFrom"
            | "choosePermanentsToSacrifice" => {
                self.suspend_rule_decision(match method {
                    "arrangeForScry" => Decision::Scry {
                        player: viewer,
                        remaining: looked.clone(),
                        looked,
                        top: Vec::new(),
                        bottom: Vec::new(),
                    },
                    "arrangeForSurveil" => Decision::Surveil {
                        player: viewer,
                        looked,
                        graveyard: Vec::new(),
                    },
                    "chooseCardsToDiscardToMaximumHandSize" => {
                        if min == 0
                            || min != max
                            || max > self.state.zones.zone_objects(ZoneType::Hand, viewer).len()
                        {
                            return Err(invalid("invalid cleanup discard count"));
                        }
                        Decision::Discard {
                            player: viewer,
                            remaining: min,
                            selected: Vec::new(),
                        }
                    }
                    _ => {
                        if max > looked.len()
                            || looked.iter().copied().collect::<BTreeSet<_>>().len() != looked.len()
                        {
                            return Err(invalid("invalid selection menu"));
                        }
                        let (origin, zone, effect) = if method == "chooseCardsToDiscardFrom" {
                            (
                                SelectionOrigin::Hand,
                                ZoneType::Hand,
                                Effect::DiscardCards {
                                    what: ObjectSelector::Selected,
                                },
                            )
                        } else {
                            (
                                SelectionOrigin::Other,
                                ZoneType::Battlefield,
                                Effect::Sacrifice {
                                    who: PlayerSelector::You,
                                    what: ObjectSelector::Selected,
                                    optional: false,
                                    exploit: false,
                                },
                            )
                        };
                        if looked
                            .iter()
                            .any(|&object| self.state.zones.zone_of(object) != Some(zone))
                        {
                            return Err(invalid("selection candidate in wrong zone"));
                        }
                        Decision::SelectObjects {
                            origin,
                            player: viewer,
                            from: None,
                            pool: looked.clone(),
                            look: None,
                            candidates: looked,
                            selected: Vec::new(),
                            max_total_mana_value: None,
                            slots: None,
                            min,
                            max,
                            may: false,
                            distinct_names: false,
                            effects: vec![effect],
                            if_declined: Vec::new(),
                            walk: None,
                        }
                    }
                });
                self.suspended_decision_action_space()
            }
            _ => return Err(invalid(format!("unsupported decision {method}"))),
        };
        space.ok_or_else(|| invalid(format!("no native decision for {method}")))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        agent::{
            action::{Action, ActionSpaceKind},
            observation::Observation,
        },
        state::player::{DecklistMode, ManaPayment, PlayerConfig},
    };
    use managym_cards as _;

    fn setup() -> GameSetup {
        let deck = BTreeMap::from_iter(
            [
                ("Forest", 17),
                ("Llanowar Elves", 4),
                ("Dwynen's Elite", 4),
                ("Elvish Archdruid", 4),
                ("Elfsworn Giant", 4),
                ("Beast-Kin Ranger", 4),
                ("Giant Growth", 3),
            ]
            .map(|(name, count)| (name.to_owned(), count)),
        );
        GameSetup {
            decklists: DecklistMode::Closed,
            mana_payment: [ManaPayment::Auto; 2],
            ..GameSetup::from(vec![
                PlayerConfig::new("A", deck.clone()),
                PlayerConfig::new("B", deck),
            ])
        }
    }

    fn fixture() -> BTreeMap<String, ExternalDecision> {
        serde_json::from_str(include_str!("../../tests/fixtures/forge_positions.json")).unwrap()
    }

    fn pass_both_players(game: &mut Game) {
        for _ in 0..2 {
            let pass = game
                .action_space()
                .unwrap()
                .actions
                .iter()
                .position(|action| matches!(action, Action::PassPriority { .. }))
                .unwrap();
            game.step(pass).unwrap();
        }
    }

    #[test]
    fn captured_forge_decisions_are_native_and_viewer_safe() {
        for (name, decision) in fixture() {
            let viewer = PlayerId(decision.position.viewer);
            let mana = decision.position.seats[viewer.0].mana_pool.len();
            let (game, ids, _) = Game::from_external_position(decision, &setup(), 42)
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let space = game.action_space().unwrap();
            assert_eq!(space.player, Some(viewer), "{name}");
            assert_eq!(
                game.state.players[viewer.0]
                    .mana_pool
                    .mana()
                    .mana
                    .iter()
                    .map(|&n| usize::from(n))
                    .sum::<usize>(),
                mana
            );
            assert!(!game.state.disclosure.is_open());
            let public = ids.public_ids(&game);
            assert!(!public["card"].is_empty());
            Observation::try_new(&game, []).unwrap();
            match name.as_str() {
                "opening" => {
                    assert_eq!(space.kind, ActionSpaceKind::Modal);
                    assert_eq!(space.actions.len(), 2);
                }
                "declareAttackers" => {
                    assert_eq!(space.kind, ActionSpaceKind::DeclareAttacker);
                    assert!(space.actions.iter().any(|action| matches!(
                        action,
                        Action::DeclareAttacker {
                            attack: Some(_),
                            ..
                        }
                    )));
                    assert!(
                        game.state.effects.as_slice().is_empty(),
                        "the native lord already gives +1/+1"
                    );
                }
                "declareBlockers" => {
                    assert_eq!(space.kind, ActionSpaceKind::DeclareBlocker);
                    let option = space
                        .actions
                        .iter()
                        .position(|action| {
                            matches!(action,
                                Action::DeclareBlocker { attacker: Some(attacker), .. }
                                if *attacker == ids.cards[&47].1.unwrap()
                            )
                        })
                        .expect("block the captured attacker");
                    let mut game = game;
                    game.step(option).unwrap();
                    let combat = game.state.combat.as_ref().unwrap();
                    assert_eq!(
                        combat.attacker_to_blockers[&ids.cards[&47].1.unwrap()],
                        [ids.cards[&5].1.unwrap()]
                    );
                }
                "stack" => {
                    assert_eq!(space.kind, ActionSpaceKind::Priority);
                    assert!(
                        matches!(&game.state.stack_objects[..], [StackObject::Spell(spell)] if spell.object == ids.cards[&6].0)
                    );
                    assert_eq!(public["stack"].len(), 1);
                }
                other => panic!("unexpected fixture {other}"),
            }
        }
    }

    #[test]
    fn borrowed_permanent_activates_only_for_its_controller_after_rebuild() {
        use Action::ActivateAbility;

        let mut setup = setup();
        let mut decision = fixture().remove("stack").unwrap();
        decision.position.stack.clear();
        let source = decision
            .position
            .cards
            .iter_mut()
            .find(|card| card.id == 6)
            .unwrap();
        let controller = PlayerId(0);
        let owner = PlayerId(1);
        let deck = &mut setup.players[owner.0].deck.main;
        *deck.get_mut(source.name.as_ref().unwrap()).unwrap() -= 1;
        deck.insert("Watery Grasp".into(), 1);
        source.name = Some("Watery Grasp".into());
        source.types = "Enchantment - Aura".into();
        source.color_mask = 2;
        source.zone = ZoneType::Battlefield;
        source.owner = owner.0;
        source.controller = controller.0;
        source.attached_to = Some(Ref {
            kind: RefKind::Card,
            id: 2,
        });
        for seat in &mut decision.position.seats {
            seat.mana_pool = vec![32; 5];
        }
        decision.position.seats[controller.0].library_size += 1;
        decision.position.seats[owner.0].library_size -= 1;

        let (mut game, ids, _) = Game::from_external_position(decision, &setup, 42).unwrap();
        let aura = ids.cards[&6].1.unwrap();
        let is_aura_activation = |action: &Action| matches!(action, ActivateAbility { permanent, .. } if *permanent == aura);
        let space = game.action_space().unwrap();
        assert_eq!(space.player, Some(owner));
        assert!(!space.actions.iter().any(is_aura_activation));
        let pass = space
            .actions
            .iter()
            .position(|action| matches!(action, Action::PassPriority { .. }))
            .unwrap();
        game.step(pass).unwrap();

        let space = game.action_space().unwrap();
        assert_eq!(space.player, Some(controller));
        let activate = space.actions.iter().position(is_aura_activation).unwrap();
        game.step(activate).unwrap();
    }

    #[test]
    fn residual_effects_follow_native_counters_and_lord() {
        let mut decision = fixture().remove("declareAttackers").unwrap();
        let creature = decision
            .position
            .cards
            .iter_mut()
            .find(|card| card.id == 2)
            .unwrap();
        creature.power = Some(7);
        creature.toughness = Some(7);
        creature.counters.insert("+1/+1".into(), 1);
        creature.keywords.push("Trample".into());
        decision.position.seats[0].mana_pool = vec![16, 32];
        let (game, ids, _) = Game::from_external_position(decision, &setup(), 42).unwrap();
        let id = ids.cards[&2].1.unwrap();
        let view = game.characteristics(id);
        assert_eq!((view.power, view.toughness), (7, 7));
        assert!(view.keywords.has(Keyword::Trample));
        assert_eq!(
            game.state.players[0].mana_pool.mana().mana,
            [0, 0, 0, 0, 1, 1]
        );
        let effects = game.state.effects.as_slice();
        assert_eq!(effects.len(), 2);
        assert!(matches!(
            effects[0].modification,
            Modification::ModifyPt {
                power: 3,
                toughness: 3
            }
        ));
        assert!(effects
            .iter()
            .all(|effect| effect.duration == EffectDuration::EndOfTurn));
    }

    #[test]
    fn targeted_stack_spell_and_attachment_use_exact_appearances() {
        let mut setup = setup();
        let mut decision = fixture().remove("stack").unwrap();
        let spell = decision
            .position
            .cards
            .iter_mut()
            .find(|card| card.zone == ZoneType::Stack)
            .unwrap();
        spell.name = Some("Giant Growth".into());
        decision.position.stack[0].announced.target_groups = vec![vec![Ref {
            kind: RefKind::Card,
            id: 2,
        }]];

        let aura = decision
            .position
            .cards
            .iter_mut()
            .find(|card| {
                card.owner == 0
                    && card.zone == ZoneType::Battlefield
                    && card.name.as_deref() == Some("Forest")
            })
            .unwrap();
        aura.name = Some("Pacifism".into());
        aura.attached_to = Some(Ref {
            kind: RefKind::Card,
            id: 2,
        });
        let aura_id = aura.id;
        *setup.players[0].deck.main.get_mut("Forest").unwrap() -= 1;
        setup.players[0].deck.main.insert("Pacifism".into(), 1);

        let (game, ids, _) = Game::from_external_position(decision, &setup, 42).unwrap();
        let (target, permanent) = ids.cards[&2];
        let pacifism = game.state.permanents[ids.cards[&aura_id].1.unwrap()]
            .as_ref()
            .unwrap();
        assert_eq!(pacifism.attached_object(), Some(target));
        assert!(!game
            .eligible_attackers(PlayerId(0))
            .contains(&permanent.unwrap()));
        assert_eq!(
            game.state.stack_objects[0].targets(),
            &[Target::Permanent(permanent.unwrap())]
        );
        Observation::try_new(&game, []).unwrap();
    }

    #[test]
    fn rebuilt_spells_resolve_their_announced_clauses_and_modes() {
        let creature = Ref {
            kind: RefKind::Card,
            id: 2,
        };
        let equipment = Ref {
            kind: RefKind::Card,
            id: 38,
        };
        for (name, target_groups, modes, equipment_zone) in [
            (
                "Fiery Annihilation",
                vec![vec![creature], vec![equipment]],
                Vec::new(),
                ZoneType::Exile,
            ),
            (
                "Fiery Annihilation",
                vec![vec![creature], Vec::new()],
                Vec::new(),
                ZoneType::Battlefield,
            ),
            (
                "Abrade",
                vec![vec![equipment]],
                vec![1],
                ZoneType::Graveyard,
            ),
        ] {
            let mut setup = setup();
            let mut decision = fixture().remove("stack").unwrap();
            let deck = &mut setup.players[0].deck.main;
            *deck.get_mut("Forest").unwrap() -= 1;
            *deck.get_mut("Elvish Archdruid").unwrap() -= 1;
            deck.insert("Goldvein Pick".into(), 1);
            deck.insert(name.into(), 1);
            for card in &mut decision.position.cards {
                if card.zone == ZoneType::Stack {
                    card.name = Some(name.into());
                } else if card.id == equipment.id {
                    card.name = Some("Goldvein Pick".into());
                    card.attached_to = Some(creature);
                }
            }
            decision.position.stack[0].announced = Announced {
                target_groups,
                modes,
                ..Default::default()
            };

            let (mut game, _, loss) = Game::from_external_position(decision, &setup, 42).unwrap();
            assert!(loss.opaque_stack_ids.is_empty());
            pass_both_players(&mut game);
            assert!(game.state.stack_objects.is_empty());
            assert!(
                game.state
                    .zones
                    .zone_objects(equipment_zone, PlayerId(0))
                    .iter()
                    .any(|&object| game.state[object].name == "Goldvein Pick"),
                "{name}"
            );
        }
    }

    #[test]
    fn external_position_orders_and_targets_waiting_triggers() {
        let make = || {
            let mut decision = fixture().remove("stack").unwrap();
            let mut setup = setup();
            decision.method = "orderAndPlaySimultaneousSa".into();
            decision.options.clear();
            for (id, name) in [(68, "Felidar Savior"), (71, "Vampire Spawn")] {
                let card = decision
                    .position
                    .cards
                    .iter_mut()
                    .find(|card| card.id == id)
                    .unwrap();
                card.name = Some(name.into());
                card.types = "Creature".into();
                card.power = Some(2);
                card.toughness = Some(3);
                setup.players[1].deck.main.insert(name.into(), 1);
            }
            *setup.players[1].deck.main.get_mut("Forest").unwrap() -= 2;
            decision.position.pending_triggers = serde_json::from_value(serde_json::json!([
                {
                    "source": {"kind": "card", "id": 71},
                    "ability": {"kind": "trigger", "printed": true, "trigger_mode": "enters",
                        "target_group_count": 0},
                    "target_groups": [],
                    "mode_count": null,
                },
                {
                    "source": {"kind": "card", "id": 68},
                    "ability": {"kind": "trigger", "printed": true, "trigger_mode": "enters",
                        "target_group_count": 1},
                    "target_groups": [{"min": 0, "max": 2, "candidates": [{"kind": "card", "id": 71}]}],
                    "mode_count": null,
                }
            ])).unwrap();
            (decision, setup)
        };
        let (decision, setup) = make();
        let (mut game, ids, _) = Game::from_external_position(decision, &setup, 42).unwrap();
        let order = game.action_space().unwrap();
        assert_eq!(order.kind, ActionSpaceKind::OrderTriggers);
        assert!(matches!(
            order.actions[1],
            Action::ChooseTrigger {
                trigger_id: TriggerId(1),
                ..
            }
        ));
        game.step(1).unwrap();
        let targets = game.action_space().unwrap();
        assert_eq!(targets.kind, ActionSpaceKind::ChooseTarget);
        let choose_creature = targets
            .actions
            .iter()
            .position(|action| matches!(action, Action::ChooseTarget { .. }))
            .unwrap();
        game.step(choose_creature).unwrap();
        let [_, felidar, spawn] = game.state.stack_objects.as_slice() else {
            panic!("the chosen trigger and then the forced trigger should be stacked");
        };
        assert_eq!(
            game.external_trigger_batch.as_ref().unwrap().placed,
            [(1, felidar.id().0), (0, spawn.id().0)]
        );
        assert_eq!(
            felidar.targets(),
            [Target::Permanent(ids.cards[&71].1.unwrap())]
        );
        assert!(spawn.targets().is_empty());

        let (mut decision, setup) = make();
        decision.position.pending_triggers[0].ability.printed = false;
        assert_eq!(
            Game::from_external_position(decision, &setup, 42)
                .unwrap_err()
                .0,
            "external position: unmatched pending trigger"
        );
    }

    #[test]
    fn resolving_discard_spends_the_root_choice_once() {
        let mut setup = setup();
        let mut decision = fixture().remove("stack").unwrap();
        let deck = &mut setup.players[0].deck.main;
        *deck.get_mut("Elvish Archdruid").unwrap() -= 1;
        deck.insert("Pilfer".into(), 1);
        let spell = decision
            .position
            .cards
            .iter_mut()
            .find(|card| card.zone == ZoneType::Stack)
            .unwrap();
        spell.name = Some("Pilfer".into());
        decision.position.resolving = decision.position.stack.pop();
        decision.method = "chooseCardsToDiscardFrom".into();
        decision.min = 1;
        decision.max = 1;
        decision.options = [52, 59]
            .into_iter()
            .map(|id| MenuOption {
                _kind: "card".into(),
                source: Some(Ref {
                    kind: RefKind::Card,
                    id,
                }),
                target: None,
                name: None,
                _target_groups: Vec::new(),
                ability: None,
                _cast_route: None,
            })
            .collect();
        let chooser = PlayerId(decision.position.viewer);
        let (mut game, ids, loss) = Game::from_external_position(decision, &setup, 42).unwrap();
        assert!(loss.truncated);
        assert!(ids.stack.is_empty());
        let hand = game.state.zones.size(ZoneType::Hand, chooser);
        let space = game.action_space().unwrap();
        let pick = space.actions.iter().position(
            |action| matches!(action, Action::SelectCard { object, .. } if *object == ids.cards[&59].0),
        ).unwrap();
        game.step(pick).unwrap();
        assert_eq!(game.action_space().unwrap().kind, ActionSpaceKind::Priority);
        assert_eq!(game.state.zones.size(ZoneType::Hand, chooser), hand - 1);
        assert!(game.state.stack_objects.is_empty());
    }

    #[test]
    fn invalid_hidden_inventory_and_bad_references_fail_before_publication() {
        let mut decision = fixture().remove("opening").unwrap();
        decision.position.seats[1].hand_size += 1;
        assert!(Game::from_external_position(decision, &setup(), 42)
            .unwrap_err()
            .0
            .contains("roster"));
        let mut decision = fixture().remove("declareBlockers").unwrap();
        decision.position.combat[0].attacker.id = 1000;
        assert!(Game::from_external_position(decision, &setup(), 42)
            .unwrap_err()
            .0
            .contains("unknown card"));
    }

    #[test]
    fn printed_stack_abilities_resolve_and_granted_triggers_stay_opaque() {
        for (name, identity, targets, index, life_after) in [
            (
                "Goblin Bombardment",
                serde_json::json!({
                    "kind": "ability", "printed": true, "cost": {"mana": "", "tap": false},
                    "target_group_count": 1,
                }),
                vec![vec![Ref {
                    kind: RefKind::Player,
                    id: 1,
                }]],
                Some(0),
                [20, 19],
            ),
            (
                "Vampire Spawn",
                serde_json::json!({
                    "kind": "trigger", "printed": true, "trigger_mode": "enters",
                    "target_group_count": 0,
                }),
                Vec::new(),
                Some(0),
                [22, 18],
            ),
            (
                "Dreadwing Scavenger",
                serde_json::json!({
                    "kind": "trigger", "printed": true, "trigger_mode": "Attacks",
                    "target_group_count": 0,
                }),
                Vec::new(),
                Some(1),
                [20, 20],
            ),
            (
                "Vampire Spawn",
                serde_json::json!({
                    "kind": "trigger", "printed": false, "trigger_mode": "enters",
                    "target_group_count": 0,
                }),
                Vec::new(),
                None,
                [20, 20],
            ),
            (
                "Earth Kingdom General",
                serde_json::json!({
                    "kind": "trigger", "printed": true, "trigger_mode": "CounterAddedOnce",
                    "target_group_count": 0,
                }),
                Vec::new(),
                None,
                [20, 20],
            ),
            (
                "Koh, the Face Stealer",
                serde_json::json!({
                    "kind": "ability", "printed": true, "cost": {"mana": "", "tap": false},
                    "target_group_count": 0,
                }),
                Vec::new(),
                None,
                [20, 20],
            ),
        ] {
            let mut setup = setup();
            let mut decision = fixture().remove("stack").unwrap();
            let source = decision
                .position
                .cards
                .iter_mut()
                .find(|card| card.id == 6)
                .unwrap();
            *setup.players[0]
                .deck
                .main
                .get_mut(source.name.as_ref().unwrap())
                .unwrap() -= 1;
            setup.players[0].deck.main.insert(name.into(), 1);
            source.name = Some(name.into());
            let identity: AbilityRef = serde_json::from_value(identity).unwrap();
            source.zone = ZoneType::Battlefield;
            let item = &mut decision.position.stack[0];
            let item_id = item.id;
            item.kind = identity.kind;
            item.ability = Some(identity);
            item.announced.target_groups = targets;

            let (mut game, _, loss) = Game::from_external_position(decision, &setup, 42).unwrap();
            let expected_opaque = index.is_none().then_some(item_id);
            assert_eq!(loss.opaque_stack_ids, expected_opaque.as_slice(), "{name}");
            if let Some(index) = index {
                let observation = Observation::try_new(&game, []).unwrap();
                assert_eq!(
                    observation.stack_objects.last().unwrap().ability_index,
                    Some(index)
                );
            }
            pass_both_players(&mut game);
            if name == "Dreadwing Scavenger" {
                let space = game.action_space().unwrap();
                assert_eq!(space.kind, ActionSpaceKind::Discard);
                assert_eq!(space.player, Some(PlayerId(0)));
                let discard = space
                    .actions
                    .iter()
                    .position(|action| matches!(action, Action::SelectCard { .. }))
                    .unwrap();
                game.step(discard).unwrap();
            }
            assert!(game.state.stack_objects.is_empty(), "{name} did not finish");
            assert_eq!(
                game.state
                    .players
                    .iter()
                    .map(|player| player.life)
                    .collect::<Vec<_>>(),
                life_after
            );
        }
    }

    #[test]
    fn printed_crew_and_prowess_rebuild_their_effects() {
        for (name, kind, printed, crew, expected_power) in [
            ("Tundra Tank", StackKind::Ability, true, Some(1), 4),
            ("Tundra Tank", StackKind::Ability, true, Some(2), 0),
            ("Ty Lee, Chi Blocker", StackKind::Trigger, true, None, 3),
            ("Ty Lee, Chi Blocker", StackKind::Trigger, false, None, 2),
        ] {
            let mut setup = setup();
            let mut decision = fixture().remove("stack").unwrap();
            let source = decision
                .position
                .cards
                .iter_mut()
                .find(|card| card.id == 6)
                .unwrap();
            *setup.players[0]
                .deck
                .main
                .get_mut(source.name.as_ref().unwrap())
                .unwrap() -= 1;
            setup.players[0].deck.main.insert(name.into(), 1);
            source.name = Some(name.into());
            source.zone = ZoneType::Battlefield;
            let item = &mut decision.position.stack[0];
            item.kind = kind;
            item.ability = Some(serde_json::from_value(serde_json::json!({
                "kind": kind,
                "printed": printed,
                "trigger_mode": (kind == StackKind::Trigger).then_some("Prowess"),
                "cost": crew.map(|crew| serde_json::json!({"mana": "", "tap": false, "crew": crew})),
                "target_group_count": 0,
            })).unwrap());

            let (mut game, ids, loss) = Game::from_external_position(decision, &setup, 42).unwrap();
            assert_eq!(
                loss.opaque_stack_ids.is_empty(),
                matches!(expected_power, 3 | 4),
                "{name}"
            );
            pass_both_players(&mut game);
            let view = game.layer_view(ids.cards[&6].1.unwrap());
            assert_eq!(view.is_creature(), expected_power > 0, "{name}");
            if view.is_creature() {
                assert_eq!(view.power, expected_power, "{name}");
            }
        }
    }

    #[test]
    fn batch_attack_and_guarded_leave_triggers_round_trip_and_resolve() {
        for (name, mode) in [
            ("Teo, Spirited Glider", "AttackersDeclared"),
            ("Suki, Courageous Rescuer", "leaves"),
        ] {
            let mut setup = setup();
            let mut decision = fixture().remove("stack").unwrap();
            decision.position.stack.clear();
            let source = decision
                .position
                .cards
                .iter_mut()
                .find(|card| card.id == 6)
                .unwrap();
            let deck = &mut setup.players[0].deck.main;
            *deck.get_mut(source.name.as_ref().unwrap()).unwrap() -= 1;
            deck.insert(name.into(), 1);
            source.name = Some(name.into());
            source.zone = ZoneType::Battlefield;
            let teo = mode == "AttackersDeclared";
            if teo {
                source.keywords.push("Flying".into());
            }

            let controller = PlayerId(0);
            let (mut live, ids, _) = Game::from_external_position(decision, &setup, 42).unwrap();
            if teo {
                live.emit_trigger_event(crate::flow::event::GameEvent::AttackersDeclared {
                    player: controller,
                    attackers: vec![ids.cards[&6].1.unwrap()],
                    permanent_defenders: None,
                    total_power: 1,
                    earlier_max_power: 0,
                });
            } else {
                let _ = live.move_object(ids.cards[&2].0, ZoneType::Graveyard);
            }
            live.collect_waiting_triggers();
            assert!(live.flush_triggers().is_none());
            let [StackObject::TriggeredAbility(original)] = live.state.stack_objects.as_slice()
            else {
                panic!("{name} must put its printed trigger on the live stack");
            };
            let projected = ExternalDecision::from_game(&live).unwrap();
            let item = &projected.position.stack[0];
            assert_eq!(
                item.ability.as_ref().unwrap().trigger_mode.as_deref(),
                Some(mode),
                "{name}"
            );
            let (mut rebuilt, _, loss) =
                Game::from_external_position(projected, &setup, 42).unwrap();
            assert!(loss.opaque_stack_ids.is_empty(), "{name}");
            let [StackObject::TriggeredAbility(rebuilt_trigger)] =
                rebuilt.state.stack_objects.as_slice()
            else {
                panic!("{name} must have a rebuilt trigger");
            };
            assert_eq!(rebuilt_trigger.ability_index, original.ability_index);

            let library = rebuilt.state.zones.size(ZoneType::Library, controller);
            let battlefield = rebuilt.state.zones.size(ZoneType::Battlefield, controller);
            pass_both_players(&mut rebuilt);
            if teo {
                let discard = rebuilt.action_space().unwrap();
                assert_eq!(discard.kind, ActionSpaceKind::Discard);
                assert_eq!(discard.player, Some(controller));
                assert_eq!(
                    rebuilt.state.zones.size(ZoneType::Library, controller),
                    library - 1
                );
            } else {
                assert_eq!(
                    rebuilt.state.zones.size(ZoneType::Battlefield, controller),
                    battlefield + 1
                );
            }
        }
    }

    #[test]
    fn opaque_trigger_from_an_uncatalogued_token_has_observable_source() {
        let mut decision = fixture().remove("stack").unwrap();
        let source = decision
            .position
            .cards
            .iter_mut()
            .find(|card| card.id == 2)
            .unwrap();
        source.name = Some("Uncatalogued Elf".into());
        source.token = true;
        decision.position.seats[source.owner].library_size += 1;
        decision.position.stack.insert(
            0,
            StackItem {
                id: 999,
                kind: StackKind::Trigger,
                controller: Some(source.controller),
                source: Some(Ref {
                    kind: RefKind::Card,
                    id: source.id,
                }),
                announced: Announced::default(),
                ability: None,
            },
        );
        let (game, _, loss) = Game::from_external_position(decision, &setup(), 42).unwrap();
        let observation = Observation::try_new(&game, []).unwrap();
        assert_eq!(observation.stack_objects.len(), 2);
        assert_eq!(loss.opaque_stack_ids, [999]);
    }

    #[test]
    fn external_stack_ability_survives_a_missing_source() {
        let mut decision = fixture().remove("stack").unwrap();
        for (id, kind) in [(998, StackKind::Ability), (999, StackKind::Trigger)] {
            decision.position.stack.insert(
                0,
                StackItem {
                    id,
                    kind,
                    controller: Some(0),
                    source: None,
                    announced: Announced::default(),
                    ability: None,
                },
            );
        }
        let (game, _, loss) = Game::from_external_position(decision, &setup(), 42).unwrap();
        assert_eq!(loss.opaque_stack_ids, [998, 999]);
        assert_eq!(
            Observation::try_new(&game, []).unwrap().stack_objects.len(),
            3
        );
    }

    #[test]
    fn departed_external_token_target_has_no_catalog_definition() {
        let mut decision = fixture().remove("stack").unwrap();
        let viewer = PlayerId(decision.position.viewer);
        let card = decision
            .position
            .cards
            .iter_mut()
            .find(|card| card.id == 2)
            .unwrap();
        card.name = Some("Uncatalogued Elf".into());
        card.token = true;
        decision.position.seats[card.owner].library_size += 1;
        let (mut game, ids, _) = Game::from_external_position(decision, &setup(), 42).unwrap();
        let object = ids.cards[&2].0;
        let permanent = game.state.permanent_of(object).unwrap();
        game.move_object(object, ZoneType::Graveyard);

        assert_eq!(
            game.departed_permanent_lki(permanent)
                .unwrap()
                .definition_id,
            CardDefId::ANONYMOUS
        );
        let target = game.target_reference(Target::Permanent(permanent), viewer);
        assert_eq!(target.object, None);
        assert_eq!(target.definition, None);
    }

    #[test]
    fn external_token_in_library_is_omitted_from_definition_counts() {
        use crate::agent::{
            observation_encoder::{encode_rows, ObservationEncoderConfig},
            observation_layout::observation_layout,
            observation_rows::PackedRows,
        };

        let mut setup = setup();
        setup.decklists = DecklistMode::Open;
        let mut decision = fixture().remove("stack").unwrap();
        let token = decision
            .position
            .cards
            .iter_mut()
            .find(|card| card.id == 2)
            .unwrap();
        token.name = Some("Uncatalogued Elf".into());
        token.token = true;
        let owner = PlayerId(token.owner);
        decision.position.seats[owner.0].library_size += 1;
        let (mut game, ids, _) = Game::from_external_position(decision, &setup, 42).unwrap();
        let token = game.move_object(ids.cards[&2].0, ZoneType::Library);

        for inspected in [false, true] {
            if inspected {
                game.reveal_library_objects(owner, &[token]);
            }
            let observation = Observation::try_new(&game, []).unwrap();
            let player = [&observation.agent, &observation.opponent]
                .into_iter()
                .find(|player| player.player_index as usize == owner.0)
                .unwrap();
            let anonymous = CardDefId::ANONYMOUS.0;
            assert!(player.known_library.values().all(|&id| id != anonymous));
            assert!(!player
                .unseen_counts
                .as_ref()
                .unwrap()
                .contains_key(&anonymous));
            let mut rows = PackedRows::new(&observation_layout(false));
            encode_rows(
                &observation,
                &ObservationEncoderConfig::default(),
                &mut rows,
            )
            .unwrap();
        }
    }

    #[test]
    fn projection_rejects_a_departed_combat_defender_instead_of_following_its_card() {
        let decision = fixture().remove("declareBlockers").unwrap();
        let viewer = PlayerId(decision.position.viewer);
        let (mut game, ids, _) = Game::from_external_position(decision, &setup(), 42).unwrap();
        let defender = ids.cards[&5].0;
        let arrival = game.move_object(defender, ZoneType::Graveyard);
        assert_ne!(defender, arrival);
        assert!(game.state.object(arrival).is_ok());
        game.state.combat.as_mut().unwrap().attack_targets[0].1 =
            Some(AttackTarget::Permanent(defender));

        assert_eq!(
            ExternalPosition::from_game(&game, viewer).err().unwrap().0,
            "external position: combat defender is not current (Stale)"
        );
    }

    #[test]
    fn scry_binds_only_inspected_library_cards() {
        let mut decision = fixture().remove("stack").unwrap();
        decision.method = "arrangeForScry".into();
        decision.options = [("Forest", 200), ("Giant Growth", 201)]
            .into_iter()
            .map(|(name, id)| MenuOption {
                _kind: "card".into(),
                source: Some(Ref {
                    kind: RefKind::Card,
                    id,
                }),
                target: None,
                name: Some(name.into()),
                _target_groups: Vec::new(),
                ability: None,
                _cast_route: None,
            })
            .collect();
        decision.min = 0;
        decision.max = 2;
        let (game, ids, _) = Game::from_external_position(decision, &setup(), 42).unwrap();
        assert_eq!(
            game.state.zones.top(ZoneType::Library, PlayerId(1)),
            Some(ids.cards[&200].0)
        );
        assert!(
            matches!(game.action_space().unwrap().actions[0], Action::ScryCard { object, .. } if object == ids.cards[&200].0)
        );
        Observation::try_new(&game, []).unwrap();
    }

    #[test]
    fn native_round_trip_retains_opening_and_main_phase_offers() {
        for seed in [7, 28, 42] {
            let setup = setup();
            let mut live = Game::new(setup.clone(), seed, false);
            for _ in 0..24 {
                let space = live.action_space().unwrap();
                if matches!(
                    space.kind,
                    ActionSpaceKind::Modal | ActionSpaceKind::Priority
                ) {
                    let exported = ExternalDecision::from_game(&live).unwrap();
                    let (rebuilt, ids, _) =
                        Game::from_external_position(exported, &setup, 0).unwrap();
                    let expected = Observation::try_new(&live, []).unwrap();
                    let actual = Observation::try_new(&rebuilt, []).unwrap();
                    assert_round_trip(&expected, &actual, &ids.public_ids(&rebuilt));
                }
                let ix = space
                    .actions
                    .iter()
                    .position(|action| {
                        matches!(
                            action,
                            Action::ChooseMode { mode: 0, .. } | Action::PlayLand { .. }
                        )
                    })
                    .or_else(|| {
                        space.actions.iter().position(|action| {
                            matches!(
                                action,
                                Action::PassPriority { .. }
                                    | Action::Decline { .. }
                                    | Action::DeclareAttacker { attack: None, .. }
                                    | Action::DeclareBlocker { attacker: None, .. }
                            )
                        })
                    })
                    .expect("opening, land, or pass");
                live.step(ix).unwrap();
            }
        }
    }

    fn assert_round_trip(
        expected: &Observation,
        actual: &Observation,
        ids: &BTreeMap<&str, BTreeMap<u32, u32>>,
    ) {
        // Identity and provenance are deliberately local. The two projections
        // do not share private deal, known-card history, or past events.
        assert_eq!(actual.turn.turn_number, expected.turn.turn_number);
        assert_eq!(actual.turn.phase, expected.turn.phase);
        assert_eq!(actual.turn.step, expected.turn.step);
        assert_eq!(actual.turn.active_player_id, expected.turn.active_player_id);
        assert_eq!(actual.turn.agent_player_id, expected.turn.agent_player_id);
        for (expected, actual) in [
            (&expected.agent, &actual.agent),
            (&expected.opponent, &actual.opponent),
        ] {
            assert_eq!(actual.life, expected.life);
            assert_eq!(actual.mana, expected.mana);
            assert_eq!(actual.zone_counts, expected.zone_counts);
            assert_eq!(actual.spells_cast, expected.spells_cast);
            assert_eq!(
                actual.turn_history.cards_drawn,
                expected.turn_history.cards_drawn
            );
        }
        assert_eq!(
            actual.action_space.action_space_type,
            expected.action_space.action_space_type
        );

        // Indistinguishable copies can fold to different representatives.
        // Compare the offered meaning rather than the arbitrary member id.
        let options = |observation: &Observation| {
            observation
                .action_space
                .actions
                .iter()
                .map(|action| {
                    let printing = action.focus.first().and_then(|&focus| {
                        observation
                            .agent_cards
                            .iter()
                            .find(|card| card.id == focus)
                            .map(|card| card.registry_key)
                    });
                    (action.action_type as i32, action.mode_index, printing)
                })
                .collect::<BTreeSet<_>>()
        };
        assert_eq!(options(actual), options(expected));
        let visible_types = |observation: &Observation| {
            let mut cards: Vec<_> = observation
                .agent_cards
                .iter()
                .chain(&observation.opponent_cards)
                .map(|card| (card.zone as u8, card.registry_key))
                .collect();
            cards.sort_unstable();
            cards
        };
        assert_eq!(visible_types(actual), visible_types(expected));
        assert!(ids["card"].len() >= actual.agent_cards.len());
        assert!(actual.recent_events.is_empty());
    }
}
