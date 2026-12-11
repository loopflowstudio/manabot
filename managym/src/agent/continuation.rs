//! Current stack and unfinished decisions, projected once from rules authority.
//! References link only to exact, visible incarnations. Tensor rows and portable
//! text evidence consume these same facts; no strings or JSON enter encoding.

#[cfg(test)]
use crate::state::permission::{PlayDuration, PlayTerms};

use super::observation_layout::relation;
use super::{
    observation_encoder::{check_capacity, ObservationEncodeError},
    observation_rows::{Cell, RowWriter, Table},
};

use crate::flow::decision_group::LibraryEnd as OrderedEnd;
use crate::state::ability::LibraryEnd;
use serde::{Deserialize, Serialize};

use crate::{
    agent::{
        action::AgentError,
        observation::{spell_profile_code, KeywordData, KEYWORD_COUNT},
    },
    flow::{
        decision::{Decision, EffectFrame, ManaProduction, ResolutionRef, SuspendedResolution},
        game::{ActivationSource, DivisionParent, Game, PendingChoice},
        payment::{CostComponent, Operation},
        selection_sampling::VisibleObjects,
        trigger::{DelayedTrigger, DelayedTriggerEvent},
        turn::PhaseKind,
    },
    state::{
        ability::{
            single_mode, Actor, DamageRecipientFilter, DelayedExpiry, DelayedFrequency, Effect,
            Per, Program, SpellTargetFilter, TriggerCarrier, TriggerCondition, TriggerRuleBody,
            TriggerSubject, TurnStep,
        },
        card::CardDefId,
        game_object::{ObjectId, PlayerId, PublicId, Target},
        mana::ManaCost,
        payment::{How, PaymentReceipt, Toward},
        predicate::CardPredicate,
        stack_object::StackObject,
        zone::ZoneType,
    },
};

/// Relation row width, with columns named by `observation_layout::relation`.
/// Overflow is an admission error, never truncation. Zero is padding/absence
/// for selectors. Granted keywords follow `Keyword::ALL` order.
pub const RELATION_DIM: usize = relation::WIDTH;
const _: () = assert!(relation::THIS_TURN == relation::FLYING + KEYWORD_COUNT);

/// Stable continuation frame kinds used by the viewer projection.
pub(crate) mod kind {
    pub(crate) const SPELL: u8 = 1;
    pub(crate) const ACTIVATED_ABILITY: u8 = 2;
    pub(crate) const TRIGGERED_ABILITY: u8 = 3;
    pub(crate) const ANNOUNCEMENT: u8 = 4;
    pub(crate) const RESOLUTION: u8 = 5;
    pub(crate) const OBLIGATION: u8 = 6;
    pub(crate) const WAITING_TRIGGER: u8 = 7;
    pub(crate) const PLACING_TRIGGER: u8 = 8;
    pub(crate) const TRIGGER_PLACEMENT: u8 = 9;
    pub(crate) const DELAYED_TRIGGER: u8 = 10;
    pub(crate) const SCHEDULED_TURN: u8 = 11;
    pub(crate) const ADDITIONAL_COMBAT: u8 = 12;
    pub(crate) const PLAYER_CONTROL: u8 = 13;
    pub(crate) const DELEGATED_DECISION: u8 = 14;
    pub(crate) const OPENING: u8 = 15;
}

pub(crate) mod obligation {
    pub(crate) const PAYMENT: u8 = 1;
    pub(crate) const MANA_UPFRONT: u8 = 2;
    pub(crate) const CHOOSE_OBJECT: u8 = 4;
    pub(crate) const SCRY: u8 = 8;
    pub(crate) const DISCARD_FROM_REVEALED_HAND: u8 = 16;
    pub(crate) const EXILE_LINKED: u8 = 18;
    pub(crate) const DISTRIBUTE_COUNTERS: u8 = 19;
    pub(crate) const SURVEIL: u8 = 22;
    pub(crate) const ORDER_LIBRARY_BOTTOM: u8 = 23;
    // Retired code 26 means "choose a permanent to exile" in saved rows.
    pub(crate) const ORDER_LIBRARY_TOP: u8 = 27;
    pub(crate) const ASSIGN_COMBAT_DAMAGE: u8 = 32;
    pub(crate) const ORDER_SPELL_COPIES: u8 = 40;
    pub(crate) const ANNOUNCE_HYBRID: u8 = 41;
    pub(crate) const PROLIFERATE: u8 = 42;
    pub(crate) const EACH_PLAYER_MAY: u8 = 43;
    pub(crate) const ATTACH_ON_ENTRY: u8 = 44;
    /// A turn in an "each player chooses" walk (`SelectObjects` with a walk):
    /// what the chosen objects suffer (exile, sacrifice, keep) is the
    /// resolving effect's, not the code's.
    pub(crate) const EACH_PLAYER_CHOOSES: u8 = 45;
    pub const BEHOLD: u8 = 46;
    pub const CHOOSE_CONNIVER: u8 = 47;
}

pub(crate) mod opening {
    pub(crate) const KEEP_OR_MULLIGAN: u8 = 1;
    pub(crate) const KEPT: u8 = 2;
    pub(crate) const WAITING: u8 = 3;
    pub(crate) const BOTTOM: u8 = 4;
    pub(crate) const ENTRY: u8 = 5;
    pub(crate) const EXILE: u8 = 6;
}

/// Highest opening-hands code a capture may carry.
pub const MAX_OPENING_CODE: u8 = opening::EXILE;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "python", pyo3::pyclass(get_all, frozen))]
#[serde(deny_unknown_fields)]
pub struct VisibleReference {
    pub object: Option<i32>,
    pub definition: Option<u32>,
    pub player: Option<usize>,
}

impl VisibleReference {
    pub(crate) fn definition(definition: Option<CardDefId>) -> Self {
        Self {
            definition: definition.and_then(CardDefId::catalog_id).map(|id| id.0),
            ..Self::default()
        }
    }

    pub(crate) fn player(player: usize) -> Self {
        Self {
            player: Some(player),
            ..Self::default()
        }
    }
}

/// A target's exact viewer reference. A stack entry carries its own ID;
/// its source remains available independently through the entry.
pub(crate) struct VisibleTarget<'a> {
    pub(crate) reference: VisibleReference,
    pub(crate) stack: Option<&'a StackObject>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "python", pyo3::pyclass(get_all, frozen))]
#[serde(deny_unknown_fields)]
pub struct ClauseTarget {
    pub reference: VisibleReference,
    pub clause: usize,
    /// Retained CR 608.2b result, not current presence. Missing historical data is unknown.
    #[serde(default)]
    pub legal_at_resolution_start: Option<bool>,
    /// Announced divided share (CR 601.2d, 602.2b); zero when undivided.
    #[serde(default, skip_serializing_if = "crate::state::is_zero")]
    pub division: i32,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "python", pyo3::pyclass(get_all, frozen))]
#[serde(deny_unknown_fields)]
pub struct ManaOutput {
    pub mode: usize,
    pub mana: [u8; 6],
    /// Spend-restricted output by color, whatever its restriction.
    pub lesson: [u8; 6],
}

/// Public stack entries precede the viewer's private announcement/resolution
/// frames; public waiting delayed triggers follow them. Parent indices retain
/// interrupted payment relationships.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "python", pyo3::pyclass(get_all, frozen))]
#[serde(deny_unknown_fields)]
pub struct ContinuationFrame {
    /// Complete originating program when no catalog join can identify it.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub program: Vec<(u16, i32)>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub program_description: Option<String>,
    /// Effect execution tokens, a separate ordered occurrence from the source program.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub effect_execution: Vec<(u16, i32)>,
    /// Kind-10 relation rows link the one-based slots in effect execution tokens.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub effect_execution_references: Vec<VisibleReference>,
    /// Every retained fact as `name: value` text. Filled only by
    /// decision context and capture. Policy observations leave it absent.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub effect_execution_description: Option<String>,
    /// Plain-language pending work for the same viewer-safe Academy decision,
    /// filled with `effect_execution_description`.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub effect_execution_summary: Vec<String>,
    /// Viewer-safe exact subjects retained by a delayed ability, separate from event context.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub remembered: Vec<VisibleReference>,
    /// Source's captured ability lender, retained after source departure.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub inherited_from: Option<VisibleReference>,
    /// The public attacker restriction of a scheduled/current extra combat.
    /// Its token is a fact; its readable form comes from the rules predicate.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub attackers: Option<String>,
    /// Amount actually dealt in the damage event that fired this trigger.
    #[serde(default, skip_serializing_if = "crate::state::is_zero")]
    pub trigger_damage: i32,
    /// Transform count captured for this ability's source (CR 701.27g).
    #[serde(default, skip_serializing_if = "crate::state::is_zero")]
    pub source_transforms: u32,
    /// 1 spell, 2 activated stack ability, 3 triggered stack ability,
    /// 4 announcement, 5 resolution, 6 obligation, 7 waiting trigger,
    /// 8 trigger being placed, 9 two-pass placement cursor, 10 waiting
    /// delayed trigger (CR 603.7; `decision` names its event, see
    /// [`delayed_event_code`]), 11 scheduled turn, 12 additional combat (decision: 1 when an extra main follows, 2 for consecutive combats after a main),
    /// 13 player control (context: controlled player, decision: 1 combat/2 turn,
    /// mode: 0 pending/1 active; creation order), 14 delegated decision
    /// (controller: chooser, context: player whose decision it is), 15 opening hands.
    pub kind: u8,
    /// Kind 6: the obligation's `decision_code`. Kinds 7 and 8: trigger
    /// ordering class (1 ordinary, 2 ability-triggered). Kind 9: placement
    /// group plus one. Kind 10: delayed event code. Zero otherwise.
    pub decision: u8,
    pub parent: Option<usize>,
    pub controller: usize,
    pub source: VisibleReference,
    pub mode: Option<usize>,
    pub ability: Option<usize>,
    pub kicked: bool,
    /// The printed spell an announcement casts, as `spell_profile_code`.
    #[serde(default, skip_serializing_if = "crate::state::is_zero")]
    pub spell_profile: u8,
    pub active_clause: Option<usize>,
    pub targets: Vec<ClauseTarget>,
    pub context: Option<VisibleReference>,
    pub sacrifice: Option<VisibleReference>,
    pub cost: Option<[u8; 7]>,
    pub hybrid: Vec<[u8; 2]>,
    #[serde(default, skip_serializing_if = "crate::state::is_zero")]
    pub phyrexian: [u8; 5],
    #[serde(default, skip_serializing_if = "crate::state::is_zero")]
    pub phyrexian_any: u8,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mana_remaining: Option<UnfundedMana>,
    /// The payment has a purpose (a cast spell or an activation), so some
    /// spend-restricted mana may pay it. Named for the first restriction.
    pub lesson: bool,
    pub waterbend: bool,
    pub can_decline: bool,
    pub mana_outputs: Vec<ManaOutput>,
    pub resolutions_this_turn: u32,
    #[serde(default, skip_serializing_if = "crate::state::is_zero")]
    pub triggering_amount: i32,
    /// The announced value of X (CR 107.3) of the spell or ability this frame
    /// casts, activates or resolves; zero when it has none.
    #[serde(default, skip_serializing_if = "crate::state::is_zero")]
    pub x: i32,
    /// Remaining division budget to distribute across the active clause's
    /// unassigned targets (CR 601.2d, 602.2b); zero outside `DivideAmount`.
    #[serde(default, skip_serializing_if = "crate::state::is_zero")]
    pub division_remaining: i32,
    /// Keywords a static grants this spell on the stack (a Lesson's lifelink),
    /// in `Keyword::ALL` order.
    #[serde(default, skip_serializing_if = "crate::state::is_zero")]
    pub granted_keywords: [bool; KEYWORD_COUNT],
    /// Waiting frequency: 1 once, 2 each match. Missing historical data is unknown.
    /// Encoded as a kind-9 relation row with the code in `relation::DECISION`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub delayed_frequency: Option<u8>,
    /// A waiting delayed trigger that ends in this turn's cleanup step.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub this_turn: bool,
    /// A waiting delayed trigger that ends as its controller's next turn begins.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub until_next_turn: bool,
}

/// A concrete payment's pips not covered by its payer's pool.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "python", pyo3::pyclass(get_all, frozen))]
#[serde(deny_unknown_fields)]
pub struct UnfundedMana {
    pub cost: [u8; 7],
    pub hybrid: Vec<[u8; 2]>,
    #[serde(default, skip_serializing_if = "crate::state::is_zero")]
    pub phyrexian: [u8; 5],
    #[serde(default, skip_serializing_if = "crate::state::is_zero")]
    pub phyrexian_any: u8,
}

pub const MAX_DELAYED_EVENT_CODE: u8 = 10;

/// A waiting delayed trigger's event as its frame's `decision`: 1 the watched
/// object dies, 2 it dies or is exiled, 3 any creature dies, 4 the end
/// step, 5 its controller casts a matching spell, 6 upkeep,
/// 7 its controller's end step, 8 a `TriggerCondition` watcher, 9 its controller
/// taps a matching permanent for mana, 10 its controller's end step on their
/// next turn. Frequency is projected separately.
pub fn delayed_event_code(event: &DelayedTriggerEvent) -> u8 {
    match event {
        DelayedTriggerEvent::Leaves {
            or_exiled: false, ..
        } => 1,
        DelayedTriggerEvent::Leaves {
            or_exiled: true, ..
        } => 2,
        DelayedTriggerEvent::Whenever(condition) => whenever_event_code(condition),
        DelayedTriggerEvent::OnTurn { condition, .. } => match whenever_event_code(condition) {
            7 => 10,
            code => code,
        },
    }
}

/// Frozen v11 policy inputs distinguish the watchers that cards print most.
fn whenever_event_code(condition: &TriggerCondition) -> u8 {
    if condition.mana_tap().is_some() {
        return 9;
    }
    match condition {
        TriggerCondition::Dies {
            subject:
                TriggerSubject::Matching {
                    whose,
                    predicate,
                    another: false,
                },
            per: Per::Object,
        } if whose.is_any() && **predicate == CardPredicate::creature() => 3,
        TriggerCondition::BeginningOf {
            step: TurnStep::End,
            whose,
            attached_controller: false,
        } => match whose {
            Actor::You => 7,
            _ => 4,
        },
        TriggerCondition::BeginningOf {
            step: TurnStep::Upkeep,
            whose: Actor::AnyPlayer,
            attached_controller: false,
        } => 6,
        TriggerCondition::Casts {
            who: Actor::You,
            nth: None,
            targets: SpellTargetFilter::Any,
            owner: Actor::AnyPlayer,
            cast_from: None,
            cast_outside_hand: false,
            not_owned_by_caster: false,
            ..
        } => 5,
        _ => 8,
    }
}

/// A rules program as a frame shows it: its learning tokens and text, or
/// nothing for no instructions.
#[derive(Debug, PartialEq, Eq)]
pub(crate) struct ProgramProjection {
    pub(crate) tokens: Vec<(u16, i32)>,
    pub(crate) description: Option<String>,
}

impl ProgramProjection {
    pub(crate) fn of(effects: &[crate::state::ability::Effect]) -> Self {
        if effects.is_empty() {
            return Self {
                tokens: Vec::new(),
                description: None,
            };
        }
        Self {
            tokens: crate::cards::tokens::rules_tokens(
                &effects,
                crate::cards::content_pack::default_content_pack(),
            )
            .expect("rules program tokens"),
            description: Some(super::ability_description::effects_description(effects)),
        }
    }
    pub(crate) fn of_trigger(body: &TriggerRuleBody) -> Self {
        if let (None, Program::Effects(effects)) = (&body.intervening_if, &body.program) {
            return Self::of(effects);
        }
        Self {
            tokens: crate::cards::tokens::rules_tokens(
                body,
                crate::cards::content_pack::default_content_pack(),
            )
            .expect("rules trigger program tokens"),
            description: Some(super::ability_description::trigger_body_description(body)),
        }
    }
}

/// The last captured effect program in this viewer's append-only frame list.
#[derive(Default)]
struct FramePrograms<'a> {
    previous: Option<(&'a [Effect], usize)>,
}

impl<'a> FramePrograms<'a> {
    fn write(
        &mut self,
        effects: &'a [Effect],
        frames: &[ContinuationFrame],
        next: &mut ContinuationFrame,
    ) {
        if effects.is_empty() {
            return;
        }
        if let Some((_, index)) = self.previous.filter(|(previous, _)| *previous == effects) {
            next.program = frames[index].program.clone();
            next.program_description = frames[index].program_description.clone();
        } else {
            next.program(effects);
            self.previous = Some((effects, frames.len()));
        }
    }
}

impl ContinuationFrame {
    pub(super) fn ability_definition(&self) -> Option<i32> {
        self.inherited_from
            .and_then(|donor| donor.definition)
            .or(self.source.definition)
            .map(|definition| definition as i32)
    }

    /// v11 can join one printed mode by index. Several modes need their selected program.
    fn spell_modes(
        &mut self,
        spell: &crate::state::card::PrintedCharacteristics,
        chosen: &[usize],
    ) {
        self.mode = single_mode(chosen);
        if chosen.len() > 1 {
            self.program(&spell.spell_effects_for_modes(chosen));
        }
    }

    fn program(&mut self, effects: &[crate::state::ability::Effect]) {
        let ProgramProjection {
            tokens,
            description,
        } = ProgramProjection::of(effects);
        self.program = tokens;
        self.program_description = description;
    }
    fn cost(&mut self, cost: &ManaCost) {
        self.cost = Some(cost.cost);
        self.phyrexian = cost.phyrexian;
        self.phyrexian_any = cost.phyrexian_any;
        self.hybrid = cost
            .hybrid
            .iter()
            .map(|pair| [pair[0] as u8, pair[1] as u8])
            .collect();
        self.hybrid.extend(
            cost.monocolored_hybrid()
                .iter()
                .map(|&color| [crate::state::mana::Color::Generic as u8, color as u8]),
        );
        self.lesson = !cost.purpose.is_resolving();
    }
}

/// The damage that fired a "whenever this deals damage" trigger, or zero for
/// any other trigger.
fn trigger_damage(event: TriggerCarrier<&TriggerCondition>, amount: i32) -> i32 {
    match event {
        TriggerCarrier::Condition(condition)
            if matches!(
                condition.leaf(),
                TriggerCondition::DealsDamage {
                    source: TriggerSubject::This,
                    to: DamageRecipientFilter::Any,
                    per: Per::Batch,
                    min_amount: None,
                    ..
                }
            ) =>
        {
            amount
        }
        _ => 0,
    }
}

/// The receipt a stack object carries, when its frame shows any of it
/// (`effect_execution::receipt_matters`).
pub(super) fn stack_receipt(object: &StackObject) -> Option<&PaymentReceipt> {
    let spent = match object {
        StackObject::Spell(spell) => &spell.spent,
        StackObject::TriggeredAbility(ability) => &ability.spent,
        StackObject::ActivatedAbility(ability) => &ability.paid,
    };
    super::effect_execution::receipt_matters(
        spent,
        object.source_definition_id(),
        object.source_object(),
    )
    .then_some(spent)
}

impl<'a> VisibleObjects<'a> {
    pub(crate) fn reference(&self, object: ObjectId) -> VisibleReference {
        let (game, viewer) = (self.game, self.viewer);
        if game.state.live(object).is_none() {
            if let Some(card) = game.state.card_id(object).filter(|card| {
                let owner = game.state.cards[*card].owner;
                game.outside_game_card(owner, object).is_some()
                    && (owner == viewer || game.revealed_outside_game().contains(&object))
            }) {
                let card = &game.state.cards[card];
                return VisibleReference {
                    object: Some(card.public_id.0 as i32),
                    definition: Some(card.definition.0),
                    player: None,
                };
            }
            return VisibleReference {
                definition: game
                    .object_lki(object)
                    .and_then(|lki| lki.definition_id.catalog_id())
                    .map(|id| id.0),
                ..VisibleReference::default()
            };
        }
        let record = &game.state[object];
        let zone = game.state.zones.zone_of(object);
        // Ordinary visibility needs no walk of retained event batches. Only
        // otherwise hidden objects need the prospective-entry permission.
        let visible = matches!(
            zone,
            Some(ZoneType::Battlefield | ZoneType::Graveyard | ZoneType::Stack | ZoneType::Command)
        ) || match zone {
            Some(ZoneType::Exile) => !game.hides_face_down_exile(object, viewer),
            Some(ZoneType::Hand) => {
                game.shares_information(viewer, record.owner)
                    || self.opponent_hand().contains(&object)
            }
            Some(ZoneType::Library) => self.library(record.owner).binary_search(&object).is_ok(),
            _ => false,
        };
        if !visible && self.public().binary_search(&object).is_err() {
            return VisibleReference::default();
        }
        let permanent = game
            .state
            .permanent_of(object)
            .and_then(|id| game.state.permanents[id].as_ref());
        // A face-down spell is named by its stack entry, and only its
        // controller may look at the card (CR 708.4, 708.5).
        let spell = game
            .spell_on_stack(object)
            .filter(|_| record.is_face_down());
        VisibleReference {
            object: Some(
                permanent
                    .map(|p| p.id)
                    .or(spell.map(|spell| spell.id))
                    .unwrap_or(record.id)
                    .0 as i32,
            ),
            definition: permanent
                .map_or_else(
                    || match spell {
                        Some(spell) if game.shares_information(viewer, spell.controller) => {
                            record.retained_base().0.catalog_id()
                        }
                        _ => record.definition_id.catalog_id(),
                    },
                    |p| game.observed_permanent_definition(viewer, p),
                )
                .map(|id| id.0),
            player: None,
        }
    }

    /// Use the observed object ID (including a face-down alias) for a visible focus row.
    pub(crate) fn focus_id(&self, object: ObjectId) -> Option<PublicId> {
        self.reference(object)
            .object
            .map(|_| self.game.observed_object_id(object))
    }

    /// A resolving ability keeps its stack row after its source leaves view (CR 113.7a).
    pub(crate) fn source_focus(&self, source: Option<ObjectId>) -> Option<PublicId> {
        source.and_then(|object| {
            self.focus_id(object)
                .or_else(|| self.game.resolving_abilities().next_back())
        })
    }

    pub(crate) fn object_reference(&self, object_id: ObjectId) -> VisibleReference {
        self.game
            .state
            .live(object_id)
            .map(|object| self.reference(object))
            .unwrap_or_default()
    }

    pub(crate) fn target(&self, target: Target) -> VisibleTarget<'a> {
        let game = self.game;
        let stack = if matches!(target, Target::StackSpell(_) | Target::StackAbility(_)) {
            game.stack_index_of(target)
                .map(|index| &game.state.stack_objects[index])
        } else {
            None
        };
        let reference = match target {
            Target::Player(player) => VisibleReference::player(player.0),
            // A departed permanent keeps its public definition (CR 603.10a).
            Target::Permanent(id) => match game.permanent_object(id) {
                Some(object) => self.reference(object),
                None => VisibleReference::definition(
                    game.departed_permanent_lki(id).map(|lki| lki.definition_id),
                ),
            },
            Target::StackSpell(_) | Target::StackAbility(_) => match stack {
                Some(entry) => VisibleReference {
                    object: Some(entry.id().0 as i32),
                    definition: entry
                        .source_definition_id()
                        .and_then(|id| id.catalog_id())
                        .map(|id| id.0),
                    player: None,
                },
                // A departed spell keeps its public definition (CR 608.2h).
                None => VisibleReference::definition(match target {
                    Target::StackSpell(object) => game
                        .state
                        .spell_lki
                        .get(&object)
                        .map(|spell| spell.definition_id),
                    _ => None,
                }),
            },
            Target::GraveyardCard(object) | Target::ExiledCard(object) => self.reference(object),
        };
        VisibleTarget { reference, stack }
    }
}

impl Game {
    fn project_payment_cost(
        &self,
        frame: &mut ContinuationFrame,
        payer: PlayerId,
        cost: &ManaCost,
    ) {
        frame.cost(cost);
        let remaining = self.unfunded_mana(payer, cost);
        frame.mana_remaining = Some(UnfundedMana {
            cost: remaining.cost,
            phyrexian: remaining.phyrexian,
            phyrexian_any: remaining.phyrexian_any,
            hybrid: remaining
                .hybrid
                .iter()
                .map(|pair| pair.map(|c| c as u8))
                .collect(),
        });
    }

    /// Whether retained inputs can recover an activation from catalog joins.
    /// Execution always consumes the captured effects, regardless of this answer.
    pub(crate) fn activation_catalog_program(
        &self,
        object: ObjectId,
        face: crate::state::card::CardDefId,
        inherited: Option<crate::state::card::CardDefId>,
        index: usize,
        grant: Option<crate::state::card::AbilityGrant>,
        effects: &[crate::state::ability::Effect],
    ) -> bool {
        let definition = if let Some(attachment) = grant.and_then(|grant| grant.attachment) {
            self.state
                .object(attachment.grantor)
                .ok()
                .and_then(|source| source.attached_grants().nth(attachment.index))
        } else {
            self.source_face(object, face).and_then(|source| {
                source.activated_abilities.get(index).or_else(|| {
                    crate::cards::content_pack::default_content_pack()
                        .definition(inherited?)?
                        .activated_abilities
                        .get(index.checked_sub(source.activated_abilities.len())?)
                })
            })
        };
        definition.is_some_and(|definition| definition.effects == effects)
    }
    pub(crate) fn visible_reference(&self, object: ObjectId, viewer: PlayerId) -> VisibleReference {
        self.visible_objects(viewer).reference(object)
    }

    pub(crate) fn object_reference(&self, object: ObjectId, viewer: PlayerId) -> VisibleReference {
        self.visible_objects(viewer).object_reference(object)
    }

    pub(crate) fn sees_printing(&self, object: ObjectId, viewer: PlayerId) -> bool {
        let reference = self.visible_reference(object, viewer);
        // A face-up copy of a nameless permanent still has a physical printing.
        // A face-down permanent's public identity alone reveals no printing.
        reference.definition.is_some()
            || (reference.object.is_some() && !self.state[object].is_face_down())
    }

    fn activation_reference(&self, source: ActivationSource, viewer: PlayerId) -> VisibleReference {
        match source {
            ActivationSource::Permanent(permanent) => {
                self.target_reference(Target::Permanent(permanent), viewer)
            }
            ActivationSource::Card(card) => {
                self.object_reference(self.state.object_of(card), viewer)
            }
        }
    }

    pub(crate) fn target_reference(&self, target: Target, viewer: PlayerId) -> VisibleReference {
        self.visible_target(target, viewer).reference
    }

    pub(crate) fn visible_target(&self, target: Target, viewer: PlayerId) -> VisibleTarget<'_> {
        self.visible_objects(viewer).target(target)
    }

    fn clause_targets(
        &self,
        targets: &[Target],
        clauses: &[usize],
        divisions: &[i32],
        viewer: PlayerId,
    ) -> Vec<ClauseTarget> {
        targets
            .iter()
            .enumerate()
            .map(|(index, target)| ClauseTarget {
                reference: self.target_reference(*target, viewer),
                clause: clauses.get(index).copied().unwrap_or(0),
                legal_at_resolution_start: None,
                division: divisions.get(index).copied().unwrap_or(0),
            })
            .collect()
    }

    /// The native observation owns the result. Nonacting viewers receive only
    /// public stack facts, never another player's announced private choices.
    pub fn continuation_frames(&self, viewer: PlayerId) -> Vec<ContinuationFrame> {
        self.build_continuation_frames(viewer, false)
    }

    pub(crate) fn build_continuation_frames(
        &self,
        viewer: PlayerId,
        text: bool,
    ) -> Vec<ContinuationFrame> {
        self.try_build_continuation_frames(viewer, text)
            .expect("valid continuation state")
    }

    pub(crate) fn try_build_continuation_frames(
        &self,
        viewer: PlayerId,
        text: bool,
    ) -> Result<Vec<ContinuationFrame>, AgentError> {
        // Same top-to-bottom ordering as Observation.stack_objects.
        let mut frames = Vec::new();
        let mut programs = FramePrograms::default();
        if let Some(opening) = self.state.opening() {
            frames.extend(opening.frames());
        }
        for object in self.state.stack_objects.iter().rev() {
            frames.push(self.stack_frame(object, viewer, &frames, &mut programs));
        }
        if self.action_space().and_then(|s| s.player) == Some(viewer) && !self.is_game_over() {
            self.append_private_frames(viewer, &mut frames, &mut programs)?;
        }
        frames.extend(
            self.state
                .delayed_triggers
                .iter()
                .map(|trigger| self.delayed_trigger_frame(trigger, viewer)),
        );
        // Scheduled phases/turns are public. Newest insertions happen first;
        // mode is the ordinal, not a raw object identity. A resume turn is
        // retained after queued extra turns, and current combat uses mode 0.
        // An extra turn's program is what its creator arranged for that turn.
        for (index, (player, during)) in self
            .state
            .turn
            .extra_turns
            .iter()
            .rev()
            .map(|turn| (turn.player, turn.during.as_slice()))
            .chain(self.state.turn.resume_with.map(|player| (player, &[][..])))
            .enumerate()
        {
            let program = ProgramProjection::of(during);
            frames.push(ContinuationFrame {
                kind: kind::SCHEDULED_TURN,
                controller: player.0,
                mode: Some(index),
                program: program.tokens,
                program_description: program.description,
                ..Default::default()
            });
        }
        // Consecutive combats after a main phase resume the turn elsewhere
        // than the next main phase (bit 2).
        let consecutive = self.state.turn.current_phase_kind() == PhaseKind::Combat
            && !self.state.turn.combat_followed_by_main
            && self.state.turn.extra_main_resume.is_some();
        if self.state.turn.combat_attackers.is_some()
            || self.state.turn.combat_followed_by_main
            || consecutive
        {
            frames.push(ContinuationFrame {
                kind: kind::ADDITIONAL_COMBAT,
                controller: self.active_player().0,
                decision: u8::from(self.state.turn.combat_followed_by_main)
                    | u8::from(consecutive) << 1,
                mode: Some(0),
                attackers: self.state.turn.combat_attackers.as_ref().map(|attackers| {
                    super::ability_description::predicate_description(attackers, "creatures")
                }),
                ..Default::default()
            });
        }
        for (index, combat) in self.state.turn.additional_combats.iter().rev().enumerate() {
            frames.push(ContinuationFrame {
                kind: kind::ADDITIONAL_COMBAT,
                controller: self.active_player().0,
                decision: u8::from(combat.followed_by_main) | u8::from(combat.after_main) << 1,
                mode: Some(index + 1),
                attackers: combat.attackers.as_ref().map(|predicate| {
                    super::ability_description::predicate_description(predicate, "creatures")
                }),
                ..Default::default()
            });
        }
        for control in &self.state.turn.player_controls {
            frames.push(ContinuationFrame {
                kind: kind::PLAYER_CONTROL,
                controller: control.controller.0,
                context: Some(VisibleReference {
                    player: Some(control.player.0),
                    ..Default::default()
                }),
                decision: match control.duration {
                    crate::state::ability::PlayerControlDuration::NextCombat => 1,
                    crate::state::ability::PlayerControlDuration::NextTurn => 2,
                },
                mode: Some(usize::from(control.active)),
                ..Default::default()
            });
        }
        if let Some((controller, action)) = self
            .action_space()
            .filter(|_| !self.is_game_over())
            .and_then(|space| space.player.zip(space.actions.first()))
        {
            if action.player() != controller {
                frames.push(ContinuationFrame {
                    kind: kind::DELEGATED_DECISION,
                    controller: controller.0,
                    context: Some(VisibleReference {
                        player: Some(action.player().0),
                        ..Default::default()
                    }),
                    ..Default::default()
                });
            }
        }
        self.project_effect_execution(viewer, &mut frames, text)?;
        Ok(frames)
    }

    /// A waiting delayed trigger is public: its source, controller, event,
    /// watched object or remembered context, and whether it lasts this turn.
    fn delayed_trigger_frame(
        &self,
        trigger: &DelayedTrigger,
        viewer: PlayerId,
    ) -> ContinuationFrame {
        let mut source = trigger
            .source_ref()
            .map(|r| self.visible_reference(r, viewer))
            .unwrap_or_default();
        source.definition = source.definition.or_else(|| {
            self.observed_source_definition(trigger.source_object())
                .map(|definition| definition.0)
        });
        let context = match &trigger.event {
            DelayedTriggerEvent::Leaves { watched, .. } => {
                Some(self.visible_reference(*watched, viewer))
            }
            DelayedTriggerEvent::Whenever(_) | DelayedTriggerEvent::OnTurn { .. } => None,
        };
        let mut frame = ContinuationFrame {
            remembered: self.remembered_references(&trigger.remembered, viewer),
            kind: kind::DELAYED_TRIGGER,
            decision: delayed_event_code(&trigger.event),
            controller: trigger.controller.0,
            source,
            context,
            delayed_frequency: Some(match trigger.frequency {
                DelayedFrequency::Once => 1,
                DelayedFrequency::EachMatch => 2,
            }),
            this_turn: trigger.expiry == DelayedExpiry::ThisTurn,
            until_next_turn: trigger.expiry == DelayedExpiry::UntilYourNextTurn,
            x: trigger.x,
            ..ContinuationFrame::default()
        };
        let program = trigger.effects.projection();
        frame.program = program.tokens.clone();
        frame.program_description = program.description.clone();
        if let Some((_, predicate)) = trigger.is_mana_trigger() {
            let mut predicate_program = crate::cards::tokens::rules_tokens(
                predicate,
                crate::cards::content_pack::default_content_pack(),
            )
            .expect("delayed mana trigger predicate");
            predicate_program.append(&mut frame.program);
            frame.program = predicate_program;
            if let Some(description) = &mut frame.program_description {
                let permanent = super::ability_description::with_indefinite_article(
                    &super::ability_description::predicate_description(predicate, "permanent"),
                );
                *description = format!("Whenever you tap {permanent} for mana, {description}");
            }
        }
        frame
    }

    fn remembered_references(
        &self,
        objects: &[crate::state::binding::ObjectBinding],
        viewer: PlayerId,
    ) -> Vec<VisibleReference> {
        objects
            .iter()
            .map(|binding| self.visible_reference(binding.object, viewer))
            .collect()
    }

    pub(super) fn viewer_pending_triggers(
        &self,
        viewer: PlayerId,
    ) -> impl Iterator<Item = &crate::flow::trigger::PendingTrigger> {
        self.state
            .trigger_placement
            .iter()
            .flat_map(|placement| placement.remaining.iter().chain(placement.placing.iter()))
            .filter(move |trigger| self.decision_controller(trigger.controller) == viewer)
    }

    /// The acting viewer's announcement, resolution and placement frames.
    fn append_private_frames<'a>(
        &'a self,
        viewer: PlayerId,
        frames: &mut Vec<ContinuationFrame>,
        programs: &mut FramePrograms<'a>,
    ) -> Result<(), AgentError> {
        let mut parent = None;
        if let Some(caller) = &self.state.cast_caller {
            self.append_suspended_frames(caller, viewer, frames, programs, None);
            parent = frames.len().checked_sub(1);
        }
        if let Some(pending) = &self.pending_choice {
            let mut announcement = self.announcement_frame(pending, viewer)?;
            announcement.parent = parent;
            frames.push(announcement);
            parent = frames.len().checked_sub(1);
        }
        if let Some(suspended) = &self.state.suspended_decision {
            self.append_suspended_frames(suspended, viewer, frames, programs, parent);
        }
        if let Some(placement) = &self.state.trigger_placement {
            let parent = frames.len();
            frames.push(ContinuationFrame {
                kind: kind::TRIGGER_PLACEMENT,
                decision: placement.group + 1,
                controller: placement.controller().0,
                ..ContinuationFrame::default()
            });
            for trigger in self.viewer_pending_triggers(viewer) {
                let placing = placement
                    .placing
                    .as_ref()
                    .is_some_and(|placing| placing.id == trigger.id);
                let mut active_clause = trigger.targets.clause;
                if placing
                    && matches!(
                        &self.pending_choice,
                        Some(PendingChoice::DivideAmount { parent, .. })
                            if matches!(parent.as_ref(), DivisionParent::Trigger { .. })
                    )
                {
                    // The placement frame keeps its v11 end-of-clauses marker
                    // during division. The announcement frame carries each target's clause.
                    if let Some(rule) = self.pending_trigger_rule(trigger) {
                        active_clause = rule.target_requirements(trigger.final_modes()).len();
                    }
                }
                let mut source = trigger
                    .source_ref()
                    .map(|r| self.visible_reference(r, viewer))
                    .unwrap_or_default();
                source.definition = self
                    .pending_trigger_definition(trigger)
                    .catalog_id()
                    .map(|id| id.0);
                let mut frame = ContinuationFrame {
                    kind: if placing {
                        kind::PLACING_TRIGGER
                    } else {
                        kind::WAITING_TRIGGER
                    },
                    parent: Some(parent),
                    controller: trigger.controller.0,
                    source,
                    decision: match trigger.ordering_class {
                        crate::flow::trigger::TriggerOrderingClass::Ordinary => 1,
                        crate::flow::trigger::TriggerOrderingClass::AbilityTriggered => 2,
                    },
                    ability: Some(trigger.ability_index),
                    kicked: trigger.kicked,
                    x: trigger.x,
                    triggering_amount: trigger.triggering_amount,
                    inherited_from: trigger.inherited_from.map(|id| VisibleReference {
                        definition: Some(id.0),
                        ..Default::default()
                    }),
                    trigger_damage: self.pending_trigger_rule(trigger).map_or(0, |rule| {
                        trigger_damage(rule.event, trigger.triggering_amount)
                    }),
                    source_transforms: trigger.source_lki.as_ref().map_or(0, |lki| lki.transforms),
                    active_clause: Some(active_clause),
                    targets: self.clause_targets(
                        &trigger.targets.chosen,
                        &trigger.targets.clauses,
                        &[],
                        viewer,
                    ),
                    remembered: self.remembered_references(&trigger.remembered, viewer),
                    context: trigger.context.map(|t| self.target_reference(t, viewer)),
                    ..ContinuationFrame::default()
                };
                if let Some(body) = self.pending_trigger_program(trigger) {
                    let projection = ProgramProjection::of_trigger(&body);
                    frame.program = projection.tokens;
                    frame.program_description = projection.description;
                }
                frame.mode = trigger.final_modes().and_then(single_mode);
                frames.push(frame);
            }
        }
        Ok(())
    }

    pub(crate) fn trigger_action_frame(
        &self,
        action: &super::action::Action,
        viewer: PlayerId,
    ) -> Option<usize> {
        let super::action::Action::ChooseTrigger { trigger_id, player } = action else {
            return None;
        };
        if *player != viewer {
            return None;
        }
        let placement = self.state.trigger_placement.as_ref()?;
        let index = placement
            .remaining
            .iter()
            .filter(|t| self.decision_controller(t.controller) == viewer)
            .position(|t| t.id == *trigger_id)?;
        Some(
            self.state.stack_objects.len() + usize::from(self.pending_choice.is_some()) + 1 + index,
        )
    }

    fn stack_frame<'a>(
        &self,
        object: &'a StackObject,
        viewer: PlayerId,
        frames: &[ContinuationFrame],
        programs: &mut FramePrograms<'a>,
    ) -> ContinuationFrame {
        let mut frame = ContinuationFrame {
            controller: object.controller().0,
            ability: object.ability_index(),
            kicked: object.kicked(),
            x: object.x(),
            ..ContinuationFrame::default()
        };
        match object {
            StackObject::Spell(spell) => {
                frame.kind = kind::SPELL;
                frame.source = self.object_reference(spell.object, viewer);
                frame.spell_modes(&self.state[spell.object], &spell.chosen_modes);
                frame.granted_keywords = KeywordData::from_keywords(
                    &self.spell_keywords(spell.object, spell.controller),
                )
                .flags();
            }
            StackObject::ActivatedAbility(ability) => {
                frame.kind = kind::ACTIVATED_ABILITY;
                if ability.program {
                    programs.write(&ability.effects, frames, &mut frame);
                }
                frame.source = self.visible_reference(ability.source_object(), viewer);
                frame.inherited_from = ability.inherited_from.map(|id| VisibleReference {
                    definition: Some(id.0),
                    ..Default::default()
                });
                frame.source_transforms = ability.source_transforms;
            }
            StackObject::TriggeredAbility(ability) => {
                frame.kind = kind::TRIGGERED_ABILITY;
                if let Some(body) = crate::flow::resolution::stacked_trigger_program(ability) {
                    let projection = ProgramProjection::of_trigger(&body);
                    frame.program = projection.tokens;
                    frame.program_description = projection.description;
                }
                frame.mode = single_mode(&ability.chosen_modes);
                frame.triggering_amount = ability.triggering_amount;
                frame.trigger_damage = trigger_damage(
                    crate::flow::resolution::stacked_trigger_rule(ability).event,
                    ability.triggering_amount,
                );
                frame.inherited_from = ability.inherited_from.map(|id| VisibleReference {
                    definition: Some(id.0),
                    ..Default::default()
                });
                frame.source_transforms = ability.source_transforms;
                frame.source = ability
                    .source_ref()
                    .map(|r| self.visible_reference(r, viewer))
                    .unwrap_or_default();
                frame.remembered = self.remembered_references(&ability.remembered, viewer);
                frame.context = ability.context.map(|t| self.target_reference(t, viewer));
            }
        }
        // Stack definitions remain public after the original source departs;
        // a face-down source's ability records none (CR 708.2).
        if let Some(definition) = object.source_definition_id().and_then(|id| id.catalog_id()) {
            frame.source.definition = Some(definition.0);
        }
        frame.targets = self.clause_targets(
            object.targets(),
            object.target_req_indices(),
            object.target_divisions(),
            viewer,
        );
        frame
    }

    fn fill_announced_spell(
        &self,
        object: ObjectId,
        viewer: PlayerId,
        frame: &mut ContinuationFrame,
    ) -> Result<(), AgentError> {
        let spell = self.announced_spell(object)?;
        frame.source = self.object_reference(object, viewer);
        frame.kicked = spell.kicked;
        frame.spell_profile = spell_profile_code(spell.profile);
        frame.x = i32::from(spell.x);
        frame.spell_modes(&self.state[object], &spell.chosen_modes);
        frame.targets = self.clause_targets(
            &spell.targets,
            &spell.target_req_indices,
            &spell.target_divisions,
            viewer,
        );
        Ok(())
    }

    fn fill_activated_targeting(
        &self,
        targeting: &crate::flow::game::ActivatedTargeting,
        viewer: PlayerId,
        frame: &mut ContinuationFrame,
    ) {
        frame.source = self.activation_reference(targeting.source, viewer);
        frame.x = targeting.x;
        frame.ability = Some(targeting.ability_index);
        frame.active_clause = Some(targeting.targets.clause);
        frame.targets = self.clause_targets(
            &targeting.targets.chosen,
            &targeting.targets.clauses,
            &targeting.targets.divisions,
            viewer,
        );
    }

    fn announcement_frame(
        &self,
        pending: &PendingChoice,
        viewer: PlayerId,
    ) -> Result<ContinuationFrame, AgentError> {
        let mut frame = ContinuationFrame {
            kind: kind::ANNOUNCEMENT,
            controller: self
                .action_space()
                .and_then(|space| space.actions.first().map(|action| action.player()))
                .expect("announcement has a player")
                .0,
            ..ContinuationFrame::default()
        };
        match pending {
            PendingChoice::Pay { player, payment } => {
                self.payment_frame(&payment.operation, viewer, &mut frame)?;
                match &payment.owed[0] {
                    CostComponent::Mana { .. } | CostComponent::TapPays { .. } => {
                        frame.sacrifice = payment
                            .receipt
                            .paid_as(How::Sacrificed)
                            .find_map(|object| self.state.permanent_of(object))
                            .map(|id| self.target_reference(Target::Permanent(id), viewer));
                        frame.waterbend = payment.waterbends();
                        self.project_payment_cost(&mut frame, *player, payment.mana().0);
                    }
                    // Several beholds show how many picks are still owed.
                    CostComponent::Behold { remaining, .. } => {
                        frame.decision = obligation::BEHOLD;
                        if *remaining > 1 {
                            frame.mode = Some(usize::from(*remaining));
                        }
                    }
                    CostComponent::Blight(_) | CostComponent::Choose(_) => {}
                    // A cost of several taps shows how many are still owed.
                    CostComponent::Tap(cost, _)
                        if cost.count
                            + payment
                                .receipt
                                .contributed(How::Tapped, Toward::Printed)
                                .count()
                            > 1 =>
                    {
                        frame.mode = Some(cost.count);
                    }
                    _ => {}
                }
            }
            PendingChoice::ChooseTargets { targeting, .. } => {
                frame.active_clause = Some(targeting.targets.clause);
                self.fill_announced_spell(targeting.object, viewer, &mut frame)?;
            }
            PendingChoice::DivideAmount {
                slots,
                next,
                remaining,
                parent,
                ..
            } => {
                frame.division_remaining = *remaining;
                frame.context = parent
                    .chosen()
                    .get(slots[*next])
                    .map(|t| self.target_reference(*t, viewer));
                match parent.as_ref() {
                    DivisionParent::Spell(targeting) => {
                        frame.active_clause = Some(targeting.targets.clause);
                        self.fill_announced_spell(targeting.object, viewer, &mut frame)?;
                    }
                    DivisionParent::Activation(targeting) => {
                        self.fill_activated_targeting(targeting, viewer, &mut frame);
                    }
                    // The placement frame shows the trigger; this frame shows its shares.
                    DivisionParent::Trigger {
                        chosen, divisions, ..
                    } => {
                        let clauses = self
                            .state
                            .trigger_placement
                            .as_ref()
                            .and_then(|placement| placement.placing.as_ref())
                            .map_or(&[][..], |trigger| &trigger.targets.clauses);
                        frame.targets = self.clause_targets(chosen, clauses, divisions, viewer);
                    }
                }
            }
            PendingChoice::SpellMode { object, .. } => {
                self.fill_announced_spell(*object, viewer, &mut frame)?;
            }
            PendingChoice::AnnounceHybrid {
                player,
                object,
                cast,
            } => {
                frame.decision = obligation::ANNOUNCE_HYBRID;
                frame.source = self.object_reference(*object, viewer);
                frame.kicked = cast.kicked;
                frame.spell_profile = spell_profile_code(cast.profile);
                frame.x = i32::from(cast.x);
                let hybrid = cast.hybrid.unwrap_or_default();
                frame.mode = Some(hybrid.count());
                if let Some((cost, _)) =
                    self.spell_cost_after_hybrid_choices(*player, *object, *cast)
                {
                    frame.cost(&cost);
                }
            }
            PendingChoice::AdditionalCost { object, cast, .. }
            | PendingChoice::HarmonizeTap { object, cast, .. }
            | PendingChoice::FreeCastChoice { object, cast, .. }
            | PendingChoice::CastCostChoice { object, cast, .. }
            | PendingChoice::AnnounceX { object, cast, .. } => {
                frame.source = self.object_reference(*object, viewer);
                frame.spell_profile = spell_profile_code(cast.profile);
            }
            PendingChoice::ActivatedTarget(targeting) => {
                self.fill_activated_targeting(targeting, viewer, &mut frame);
            }
            PendingChoice::ActivationX {
                source,
                ability_index,
                ..
            } => {
                frame.source = match *source {
                    ActivationSource::Permanent(permanent) => {
                        self.target_reference(Target::Permanent(permanent), viewer)
                    }
                    ActivationSource::Card(card) => {
                        self.object_reference(self.state.object_of(card), viewer)
                    }
                };
                frame.ability = Some(*ability_index);
            }
            PendingChoice::ActivationHybrid {
                source,
                ability_index,
                ability,
                x,
                hybrid,
                ..
            } => {
                frame.decision = obligation::ANNOUNCE_HYBRID;
                frame.source = match *source {
                    ActivationSource::Permanent(permanent) => {
                        self.target_reference(Target::Permanent(permanent), viewer)
                    }
                    ActivationSource::Card(card) => {
                        self.object_reference(self.state.object_of(card), viewer)
                    }
                };
                frame.ability = Some(*ability_index);
                frame.x = *x;
                frame.mode = Some(hybrid.count());
                frame.cost(&Game::activation_cost_after_hybrid_choices(
                    ability, *hybrid,
                ));
            }
        }
        Ok(frame)
    }

    fn append_suspended_frames<'a>(
        &self,
        suspended: &'a SuspendedResolution,
        viewer: PlayerId,
        frames: &mut Vec<ContinuationFrame>,
        programs: &mut FramePrograms<'a>,
        mut parent: Option<usize>,
    ) {
        for part in suspended.continuation() {
            let mut frame = match part {
                ResolutionRef::Frame(effect) => {
                    let mut frame = self.effect_frame(effect, viewer);
                    programs.write(&effect.program, frames, &mut frame);
                    frame
                }
                ResolutionRef::Decision(decision) => {
                    self.resolution_decision_frame(decision, viewer)
                }
            };
            frame.parent = parent;
            frames.push(frame);
            parent = Some(frames.len() - 1);
        }
    }

    fn effect_frame(&self, effect: &EffectFrame, viewer: PlayerId) -> ContinuationFrame {
        ContinuationFrame {
            kind: kind::RESOLUTION,
            controller: effect.controller.0,
            source: effect
                .source_ref()
                .map(|r| self.visible_reference(r, viewer))
                .unwrap_or_else(|| {
                    effect
                        .source()
                        .map(|object| self.object_reference(object, viewer))
                        .unwrap_or_default()
                }),
            kicked: effect.kicked,
            ability: effect
                .inherited_from
                .and(effect.ability_key)
                .map(|key| key.slot.index()),
            inherited_from: effect.inherited_from.map(|id| VisibleReference {
                definition: Some(id.0),
                ..Default::default()
            }),
            x: effect.x,
            source_transforms: effect.source_transforms,
            resolutions_this_turn: effect.resolutions_this_turn,
            triggering_amount: effect.triggering_amount,
            active_clause: Some(effect.active_requirement),
            targets: effect
                .targets
                .iter()
                .map(|slot| ClauseTarget {
                    reference: self.target_reference(slot.target, viewer),
                    clause: slot.requirement,
                    legal_at_resolution_start: Some(slot.legal),
                    division: slot.division,
                })
                .collect(),
            remembered: self.remembered_references(&effect.remembered, viewer),
            context: effect.context.map(|t| self.target_reference(t, viewer)),
            ..ContinuationFrame::default()
        }
    }

    fn resolution_decision_frame(
        &self,
        decision: &Decision,
        viewer: PlayerId,
    ) -> ContinuationFrame {
        let mut frame = ContinuationFrame {
            kind: kind::OBLIGATION,
            controller: decision.player().0,
            ..ContinuationFrame::default()
        };
        frame.decision = decision_code(decision);
        match decision {
            Decision::ChoosePaymentX { .. } => {
                frame.can_decline = true;
            }
            Decision::SearchNamed {
                owner,
                name,
                remaining,
                any_number,
                ..
            } => {
                frame.can_decline =
                    self.can_stop_named_search(*owner, name.as_deref(), *remaining, *any_number);
                frame.mode = *remaining;
                frame.context = Some(self.target_reference(Target::Player(*owner), viewer));
            }
            Decision::Behold(progress) => {
                frame.source = progress
                    .entry
                    .map(|object| self.object_reference(object, viewer))
                    .unwrap_or_default();
                frame.can_decline = progress.can_decline();
            }
            Decision::Payment(progress) => {
                if let Some(CostComponent::Mana { cost, .. }) = progress.current() {
                    self.project_payment_cost(&mut frame, decision.player(), cost);
                }
                frame.waterbend = progress.waterbends();
                frame.can_decline = progress.can_decline();
            }
            Decision::ManaUpfront {
                permanent,
                ability_index,
                activation,
                tap_remaining,
                sacrifice_remaining,
                ..
            } => {
                frame.source = self.target_reference(Target::Permanent(*permanent), viewer);
                frame.ability = Some(*ability_index);
                // Taps are chosen before sacrifices; the count is the current one.
                let remaining = if *tap_remaining > 0 {
                    *tap_remaining
                } else {
                    *sacrifice_remaining
                };
                if remaining > 0 {
                    frame.mode = Some(remaining);
                }
                self.project_payment_cost(&mut frame, decision.player(), &activation.mana_cost);
            }
            Decision::ManaSpend { player, cost, .. } => {
                self.project_payment_cost(&mut frame, *player, cost);
            }
            Decision::ManaChoice {
                choices,
                production,
                ..
            } => {
                // The output choice names the mana ability's source; a
                // triggered mana ability's type choice names that ability's
                // source, with the permanent tapped for mana as context.
                match production {
                    ManaProduction::Output { source, .. } => {
                        if let Some(source) = source {
                            frame.source = self.visible_reference(*source, viewer);
                        }
                    }
                    ManaProduction::Bonus { source, tapped, .. } => {
                        frame.source = self.visible_reference(*source, viewer);
                        frame.context = Some(self.visible_reference(*tapped, viewer));
                    }
                }
                frame.mana_outputs = choices
                    .iter()
                    .enumerate()
                    .map(|(mode, output)| ManaOutput {
                        mode,
                        mana: output.unrestricted_colors(),
                        lesson: output.restricted_colors(),
                    })
                    .collect();
            }
            Decision::OrderLibrary {
                next,
                end: LibraryEnd::Top,
                ..
            } => {
                // The order's first `next` choices have been committed.
                frame.mode = Some(*next);
            }
            Decision::SelectObjects {
                selected,
                min,
                max,
                may,
                ..
            } => {
                frame.can_decline = selected.len() >= *min || (*may && selected.is_empty());
                frame.mode = Some(max.saturating_sub(selected.len()));
            }
            Decision::Proliferate { .. } | Decision::EachPlayerMay { .. } => {
                frame.can_decline = true
            }
            Decision::Discard {
                remaining,
                selected,
                ..
            } if *remaining > 1 || !selected.is_empty() => {
                frame.mode = Some(*remaining);
            }
            Decision::ChooseObject { optional, .. } => {
                frame.can_decline = *optional;
            }
            _ => {}
        };
        frame
    }

    fn payment_frame(
        &self,
        operation: &Operation,
        viewer: PlayerId,
        frame: &mut ContinuationFrame,
    ) -> Result<(), AgentError> {
        match operation {
            Operation::Spell { object, .. } => self.fill_announced_spell(*object, viewer, frame)?,
            Operation::Activation {
                source,
                ability_index,
                targets,
                target_req_indices,
                target_divisions,
                x,
                ..
            } => {
                frame.source = self.activation_reference(*source, viewer);
                frame.ability = Some(*ability_index);
                frame.x = *x;
                frame.targets =
                    self.clause_targets(targets, target_req_indices, target_divisions, viewer);
            }
        }
        Ok(())
    }
}

/// Highest obligation code `decision_code` assigns. Captured continuation
/// frames are validated against it; raise it with each new code.
pub const MAX_DECISION_CODE: u8 = obligation::CHOOSE_CONNIVER;

/// A suspended obligation's stable code in `ContinuationFrame::decision`
/// (1..=`MAX_DECISION_CODE`). Codes are part of retained captures: append
/// new ones, never renumber.
pub fn decision_code(decision: &Decision) -> u8 {
    match decision {
        Decision::AssignCombatDamage { .. } => obligation::ASSIGN_COMBAT_DAMAGE,
        Decision::ChooseConniver { .. } => obligation::CHOOSE_CONNIVER,
        Decision::OrderMeldedCards { .. } => 34,
        Decision::OrderEntryChoices { .. } => 35,
        Decision::PartitionPiles { .. } => 37,
        Decision::ChoosePile { .. } => 38,
        Decision::ChooseEntryValue { .. } => 36,
        Decision::OrderReplacement { .. } => 29,
        Decision::EnterAttacking { .. } => 39,
        Decision::Behold(_) => obligation::BEHOLD,
        Decision::Proliferate { .. } => obligation::PROLIFERATE,
        Decision::EachPlayerMay { .. } => obligation::EACH_PLAYER_MAY,
        Decision::AttachOnEntry { .. } => obligation::ATTACH_ON_ENTRY,
        Decision::EnterAsCopy { .. } => 30,
        Decision::ChoosePaymentX { .. } => 24,
        Decision::SearchNamed { .. } => 25,
        Decision::Payment(_) => obligation::PAYMENT,
        Decision::ManaUpfront { .. } => obligation::MANA_UPFRONT,
        Decision::ManaChoice { .. } => 3,
        Decision::ManaSpend { .. } => 31,
        Decision::ChooseObject { .. } => obligation::CHOOSE_OBJECT,
        Decision::SelectObjects { walk: Some(_), .. } => obligation::EACH_PLAYER_CHOOSES,
        Decision::SelectObjects { .. } => 28,
        Decision::Scry { .. } => obligation::SCRY,
        Decision::ChooseOption { .. } | Decision::NameCard { .. } => 10,
        Decision::Learn { .. } => 11,
        Decision::Discard { .. } => 12,
        Decision::LegendRule { .. } => 13,
        Decision::OpponentSplitsRevealed { .. } => 15,
        Decision::DiscardFromRevealedHand { .. } => obligation::DISCARD_FROM_REVEALED_HAND,
        Decision::CastDuringResolution { .. } => 17,
        Decision::ExileLinked { .. } => obligation::EXILE_LINKED,
        Decision::DistributeCounters { .. } => obligation::DISTRIBUTE_COUNTERS,
        Decision::Retarget { .. } => 21,
        Decision::ManifestDread { .. } => 33,
        Decision::Surveil { .. } => obligation::SURVEIL,
        Decision::OrderLibrary { end, .. } => match OrderedEnd::from(*end) {
            OrderedEnd::Bottom => obligation::ORDER_LIBRARY_BOTTOM,
            OrderedEnd::Top => obligation::ORDER_LIBRARY_TOP,
        },
        Decision::OrderSpellCopies { .. } => obligation::ORDER_SPELL_COPIES,
        Decision::ChooseDamageSource { .. } => obligation::CHOOSE_OBJECT,
    }
}

pub fn encode_rows(
    frames: &[ContinuationFrame],
    viewer: usize,
    objects: &std::collections::HashMap<i32, i32>,
) -> Result<Vec<[i64; RELATION_DIM]>, ObservationEncodeError> {
    let mut rows = Vec::new();
    relation_rows(frames, viewer, objects, |row| {
        rows.push(*row);
        Ok(())
    })?;
    Ok(rows)
}

pub(super) fn write_rows(
    frames: &[ContinuationFrame],
    viewer: usize,
    objects: &std::collections::HashMap<i32, i32>,
    capacity: usize,
    out: &mut impl RowWriter,
) -> Result<usize, ObservationEncodeError> {
    check_capacity("continuation relations", relation_count(frames), capacity)?;
    let mut slot = 0;
    relation_rows(frames, viewer, objects, |row| {
        out.write(Table::Relations, 0, slot, &row.map(Cell::Integer))?;
        slot += 1;
        Ok(())
    })?;
    Ok(slot)
}

pub(super) fn relation_count(frames: &[ContinuationFrame]) -> usize {
    frames
        .iter()
        .map(|f| {
            1 + f.effect_execution_references.len()
                + f.targets.len()
                + usize::from(f.context.is_some())
                + usize::from(f.sacrifice.is_some())
                + usize::from(f.inherited_from.is_some())
                + f.remembered.len()
                + usize::from(f.delayed_frequency.is_some())
                + f.hybrid.len()
                + f.phyrexian
                    .iter()
                    .map(|&count| usize::from(count))
                    .sum::<usize>()
                + usize::from(f.phyrexian_any)
                + 2 * f.mana_outputs.len()
        })
        .sum()
}

fn relation_rows(
    frames: &[ContinuationFrame],
    viewer: usize,
    objects: &std::collections::HashMap<i32, i32>,
    mut emit: impl FnMut(&[i64; RELATION_DIM]) -> Result<(), ObservationEncodeError>,
) -> Result<(), ObservationEncodeError> {
    let link = |reference: VisibleReference| {
        reference
            .object
            .and_then(|id| objects.get(&id))
            .map_or(0, |index| i64::from(*index) + 1)
    };
    let definition =
        |reference: VisibleReference| reference.definition.map_or(0, |id| id as i64 + 1);
    for (index, frame) in frames.iter().enumerate() {
        let mut header = [0; RELATION_DIM];
        header[relation::KIND] = 1;
        header[relation::FRAME] = index as i64 + 1;
        header[relation::PARENT] = frame.parent.map_or(0, |p| p as i64 + 1);
        header[relation::FRAME_KIND] = frame.kind as i64;
        header[relation::CONTROLLER] = if frame.controller == viewer { 1 } else { 2 };
        header[relation::SOURCE_DEFINITION] = definition(frame.source);
        header[relation::SOURCE] = link(frame.source);
        header[relation::MODE] = frame.mode.map_or(0, |v| v as i64 + 1);
        header[relation::ABILITY] = frame.ability.map_or(0, |v| v as i64 + 1);
        header[relation::KICKED] = i64::from(frame.kicked);
        header[relation::ACTIVE_CLAUSE] = frame.active_clause.map_or(0, |v| v as i64 + 1);
        header[relation::HAS_COST] = i64::from(frame.cost.is_some());
        if let Some(cost) = frame.cost {
            for (i, amount) in cost.iter().enumerate() {
                header[relation::MANA_WHITE + i] = *amount as i64;
            }
        }
        header[relation::RESTRICTED] = i64::from(frame.lesson);
        header[relation::WATERBEND] = i64::from(frame.waterbend);
        header[relation::CAN_DECLINE] = i64::from(frame.can_decline);
        header[relation::DECISION] = frame.decision as i64;
        header[relation::RESOLUTIONS_THIS_TURN] = frame.resolutions_this_turn as i64;
        header[relation::VALID] = 1;
        header[relation::X] = i64::from(frame.x);
        for (index, granted) in frame.granted_keywords.iter().enumerate() {
            header[relation::FLYING + index] = i64::from(*granted);
        }
        header[relation::THIS_TURN] = i64::from(frame.this_turn);
        header[relation::SPELL_PROFILE] = i64::from(frame.spell_profile);
        header[relation::UNTIL_NEXT_TURN] = i64::from(frame.until_next_turn);
        header[relation::DIVISION] = i64::from(frame.division_remaining);
        if let Some(cost) = &frame.mana_remaining {
            header[relation::MANA_REMAINING] =
                cost.cost.iter().map(|&pips| i64::from(pips)).sum::<i64>()
                    + cost.hybrid.len() as i64
                    + cost
                        .phyrexian
                        .iter()
                        .map(|&count| i64::from(count))
                        .sum::<i64>()
                    + i64::from(cost.phyrexian_any);
        }
        emit(&header)?;
        let mut reference_row = |kind: i64,
                                 reference: VisibleReference,
                                 clause: usize,
                                 ordinal: usize,
                                 legal: Option<bool>,
                                 division: i32| {
            let mut row = header;
            row[relation::KIND] = kind;
            row[relation::LEGAL_AT_RESOLUTION_START] =
                legal.map_or(0, |value| if value { 1 } else { 2 });
            row[relation::CLAUSE] = clause as i64 + 1;
            row[relation::ORDINAL] = ordinal as i64 + 1;
            row[relation::REFERENCE_DEFINITION] = definition(reference);
            row[relation::REFERENCE] = link(reference);
            row[relation::REFERENCE_PLAYER] =
                reference
                    .player
                    .map_or(0, |p| if p == viewer { 1 } else { 2 });
            row[relation::DIVISION] = i64::from(division);
            if let Some(player) = reference.player {
                row[relation::REFERENCE] = if player == viewer { 1 } else { 2 };
            }
            emit(&row)
        };
        for (ordinal, target) in frame.targets.iter().enumerate() {
            reference_row(
                2,
                target.reference,
                target.clause,
                ordinal,
                target.legal_at_resolution_start,
                target.division,
            )?;
        }
        if let Some(target) = frame.context {
            reference_row(3, target, 0, 0, None, 0)?;
        }
        if let Some(target) = frame.sacrifice {
            reference_row(4, target, 0, 0, None, 0)?;
        }
        for (ordinal, reference) in frame.effect_execution_references.iter().enumerate() {
            reference_row(10, *reference, 0, ordinal, None, 0)?;
        }
        if let Some(definition) = frame.inherited_from {
            reference_row(7, definition, 0, 0, None, 0)?;
        }
        for (ordinal, reference) in frame.remembered.iter().enumerate() {
            reference_row(8, *reference, 0, ordinal, None, 0)?;
        }
        if let Some(frequency) = frame.delayed_frequency {
            let mut row = header;
            row[relation::KIND] = 9;
            row[relation::DECISION] = i64::from(frequency);
            emit(&row)?;
        }
        for pair in &frame.hybrid {
            let mut row = header;
            row[relation::KIND] = 5;
            row[relation::HYBRID_FIRST] = (pair[0] + 1) as i64;
            row[relation::HYBRID_SECOND] = (pair[1] + 1) as i64;
            emit(&row)?;
        }
        // A zero second color denotes paying with life. A zero first color
        // denotes any mana after a spending permission.
        for (color, count) in frame
            .phyrexian
            .iter()
            .enumerate()
            .map(|(index, &count)| (index as i64 + 1, count))
            .chain([(0, frame.phyrexian_any)])
        {
            for _ in 0..count {
                let mut row = header;
                row[relation::KIND] = 5;
                row[relation::HYBRID_FIRST] = color;
                emit(&row)?;
            }
        }
        for output in &frame.mana_outputs {
            for (restricted, amounts) in [(false, output.mana), (true, output.lesson)] {
                let mut row = header;
                row[relation::KIND] = 6;
                row[relation::MODE] = output.mode as i64 + 1;
                for (index, amount) in amounts.iter().enumerate() {
                    row[relation::MANA_WHITE + index] = *amount as i64;
                }
                row[relation::RESTRICTED] = i64::from(restricted);
                emit(&row)?;
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::flow::decision::SpendCompletion;
    use crate::state::permission::PlayCost;
    use std::collections::HashMap;

    #[test]
    fn nested_resolution_rows_keep_their_own_program_and_context() {
        use crate::state::player::PlayerConfig;

        let players =
            ["a", "b"].map(|name| PlayerConfig::new(name, [("Forest".into(), 40)].into()));
        let mut game = Game::new(Vec::from(players), 23, false);
        game.keep_opening_hands();
        let actor = game.agent_player();
        let gain = vec![Effect::gain_life(1)];
        let programs = [gain.clone(), gain, vec![Effect::gain_life(2)], vec![]];
        let mut frame = EffectFrame::new(actor, vec![]);
        frame.program = programs[0].clone();
        for (index, program) in programs.iter().enumerate().skip(1) {
            frame.choose_value_scope(vec![]);
            frame.program = program.clone();
            frame.x = index as i32;
        }
        game.continue_resolution(
            frame,
            Some(Decision::ChoosePaymentX {
                player: actor,
                min: 0,
                max: None,
                if_paid: vec![],
            }),
        );

        let frames = game.continuation_frames(actor);
        assert_eq!(frames.len(), programs.len() + 1);
        for (index, (row, program)) in frames.iter().zip(programs).enumerate() {
            let expected = ProgramProjection::of(&program);
            assert_eq!(row.kind, kind::RESOLUTION);
            assert_eq!(row.parent, index.checked_sub(1));
            assert_eq!(row.x, index as i32);
            assert_eq!(row.program, expected.tokens);
            assert_eq!(row.program_description, expected.description);
        }
        assert_eq!(frames.last().unwrap().parent, Some(frames.len() - 2));
        assert!(game.continuation_frames(game.next_player(actor)).is_empty());
    }

    #[test]
    fn departed_sources_and_stack_targets_never_follow_new_incarnations() {
        use crate::state::player::PlayerConfig;
        let deck = [("Forest".into(), 20), ("Gray Ogre".into(), 20)].into();
        let mut game = Game::new(
            vec![
                PlayerConfig::new("a", deck),
                PlayerConfig::new("b", [("Forest".into(), 40)].into()),
            ],
            23,
            false,
        );
        let permanent = game
            .scenario_force_battlefield(PlayerId(0), "Gray Ogre", true)
            .unwrap();
        let reference = game.permanent_object(permanent).unwrap();
        assert!(game
            .visible_reference(reference, PlayerId(0))
            .object
            .is_some());
        let object_id = game.move_object(reference, ZoneType::Hand);
        assert!(game
            .visible_reference(reference, PlayerId(0))
            .object
            .is_none());
        assert!(game
            .target_reference(Target::StackSpell(object_id), PlayerId(0))
            .object
            .is_none());
        assert!(game
            .object_reference(object_id, PlayerId(1))
            .object
            .is_none());
    }

    #[test]
    fn mana_output_is_a_child_of_the_payment_it_interrupts() {
        use crate::{
            flow::payment::PaymentProgress,
            state::{mana::Mana, player::PlayerConfig},
        };
        let mut game = Game::new(
            vec![
                PlayerConfig::new("a", [("Forest".into(), 40)].into()),
                PlayerConfig::new("b", [("Forest".into(), 40)].into()),
            ],
            23,
            false,
        );
        game.keep_opening_hands();
        let actor = game.agent_player();
        game.suspend_rule_decision(Decision::ManaChoice {
            player: actor,
            choices: vec![Mana::parse("U")],
            production: ManaProduction::Output {
                source: None,
                tapped: None,
                then: vec![],
            },
            resume: Some(Box::new(Decision::Payment(PaymentProgress::new(
                actor,
                CostComponent::resolving(&crate::state::ability::PaymentCost::waterbend(2)),
                vec![],
                vec![],
            )))),
        });
        let frames = game.continuation_frames(actor);
        assert_eq!(frames.len(), 3);
        assert_eq!(frames[1].decision, 1);
        assert_eq!(frames[1].cost.unwrap()[6], 2);
        assert_eq!(frames[1].parent, Some(0));
        assert_eq!(frames[2].decision, 3);
        assert_eq!(frames[2].parent, Some(1));
        assert_eq!(frames[2].mana_outputs[0].mana, [0, 1, 0, 0, 0, 0]);
    }

    #[test]
    fn every_decision_code_is_within_the_validated_bound() {
        use crate::{
            flow::{
                decision::{CastOffer, OfferedCards},
                payment::PaymentProgress,
            },
            state::{game_object::PermanentId, permanent::CounterKind, predicate::CardPredicate},
        };
        let player = PlayerId(0);
        let game = Game::new(
            vec![
                crate::state::player::PlayerConfig::new("a", [("Forest".into(), 40)].into()),
                crate::state::player::PlayerConfig::new("b", [("Forest".into(), 40)].into()),
            ],
            23,
            false,
        );
        let predicate = CardPredicate::default();
        // One value per variant. `decision_code`'s exhaustive match makes a
        // new variant fail to compile until it has a code; add it here too.
        let question = crate::flow::proposed_event::EntryQuestion {
            object: game.state.zones.latest().next(),
            kind: crate::state::card::ValueChoiceKind::Color,
        };
        let decisions = [
            Decision::Behold(PaymentProgress::new(player, vec![], vec![], vec![])),
            Decision::Proliferate {
                player,
                candidates: vec![],
                chosen: vec![],
            },
            Decision::EachPlayerMay {
                player,
                accepting: vec![],
                effects: vec![],
            },
            Decision::AttachOnEntry {
                player,
                aura: question.object.unwrap(),
                candidates: vec![],
            },
            Decision::OrderEntryChoices {
                player,
                questions: Vec::new(),
            },
            Decision::ChooseEntryValue {
                player,
                question,
                scope: crate::cards::names::NameScope {
                    start: 0,
                    end: 5,
                    filter: crate::state::card::NameFilter::Any,
                },
                bid: None,
            },
            Decision::ChooseConniver {
                player,
                candidates: Vec::new(),
                others: Vec::new(),
            },
            Decision::OrderMeldedCards {
                player,
                cards: [game.state.players[0].deck[0], game.state.players[0].deck[1]],
            },
            Decision::ManaSpend {
                player,
                cost: ManaCost::default(),
                spent: Default::default(),
                completion: Box::new(SpendCompletion::Foretell(game.state.players[0].deck[0])),
            },
            Decision::AssignCombatDamage {
                player,
                attacker: game.state.object_of(game.state.players[0].deck[0]),
                blocker: game.state.object_of(game.state.players[1].deck[0]),
                minimum: 2,
                remaining: 5,
                last: true,
                pass: crate::flow::game::CombatDamagePass::Normal,
                assigned: Vec::new(),
            },
            Decision::OrderReplacement {
                player: PlayerId(0),
                candidates: Vec::new(),
            },
            Decision::ChoosePaymentX {
                player,
                min: 0,
                max: None,
                if_paid: Vec::new(),
            },
            Decision::SearchNamed {
                player,
                owner: player,
                name: Some("Gray Ogre".into()),
                remaining: Some(4),
                any_number: false,
            },
            Decision::Payment(PaymentProgress::new(
                player,
                CostComponent::resolving(&crate::state::ability::PaymentCost::waterbend(1)),
                vec![],
                vec![],
            )),
            Decision::ManaUpfront {
                player,
                permanent: PermanentId(0),
                ability_index: 0,
                activation: Box::new(crate::flow::decision::ManaUpfrontActivation::new(
                    ManaCost::default(),
                    &crate::state::card::ActivatedAbilityDefinition {
                        costs: vec![crate::state::ability::PaymentCost::source(How::Tapped)],
                        effects: vec![crate::state::ability::Effect::add_mana(
                            crate::state::mana::Mana::parse("G"),
                        )],
                        ..Default::default()
                    },
                )),
                tap_remaining: 0,
                sacrifice_remaining: 0,
                resume: None,
            },
            Decision::ManaChoice {
                player,
                choices: vec![],
                production: ManaProduction::Output {
                    source: None,
                    tapped: None,
                    then: vec![],
                },
                resume: None,
            },
            Decision::ChooseObject {
                player,
                clause: crate::state::ability::ObjectClause::permanent_you_control(
                    predicate.clone(),
                ),
                excluded: Vec::new(),
                optional: false,
                effect: Box::new(crate::state::ability::Effect::tap(
                    crate::state::ability::ObjectSelector::chosen(predicate.clone()),
                )),
            },
            Decision::DistributeCounters {
                player,
                kind: CounterKind::PlusOnePlusOne,
                remaining: 1,
            },
            Decision::SelectObjects {
                look: None,
                origin: crate::flow::decision::SelectionOrigin::Other,
                may: false,
                distinct_names: false,
                player,
                from: None,
                pool: vec![],
                candidates: vec![],
                selected: vec![],
                max_total_mana_value: None,
                slots: None,
                min: 0,
                max: 1,
                effects: vec![],
                if_declined: vec![],
                walk: None,
            },
            Decision::SelectObjects {
                look: None,
                origin: crate::flow::decision::SelectionOrigin::Other,
                may: false,
                distinct_names: false,
                player,
                from: None,
                pool: vec![],
                candidates: vec![],
                selected: vec![],
                max_total_mana_value: None,
                slots: None,
                min: 0,
                max: 1,
                effects: vec![],
                if_declined: vec![],
                walk: Some(Box::new(crate::flow::decision::SelectionWalk {
                    from: crate::state::ability::ObjectSelector::Selected,
                    own: true,
                    by_you: false,
                    min: 0.into(),
                    max: None,
                    max_total_power: None,
                    waiting: vec![],
                    chosen: vec![],
                    unchosen: vec![],
                    discard_in_place: false,
                })),
            },
            Decision::Scry {
                player,
                looked: vec![],
                remaining: vec![],
                top: vec![],
                bottom: vec![],
            },
            Decision::ManifestDread {
                player,
                looked: vec![],
            },
            Decision::Surveil {
                player,
                looked: vec![],
                graveyard: vec![],
            },
            Decision::OrderLibrary {
                player,
                object_ids: vec![],
                next: 0,
                end: LibraryEnd::Bottom,
            },
            Decision::OrderLibrary {
                player,
                object_ids: vec![],
                next: 0,
                end: LibraryEnd::Top,
            },
            Decision::OrderSpellCopies {
                player,
                spell: Target::StackSpell(game.state.zones.latest().next().unwrap()),
                exceptions: vec![],
                recipients: vec![],
                next: 0,
            },
            Decision::DiscardFromRevealedHand {
                player,
                owner: player,
                predicate: predicate.clone(),
                optional: false,
            },
            Decision::PartitionPiles {
                player,
                looked: vec![],
                next: 0,
                face_up: vec![],
                public: false,
            },
            Decision::ChoosePile {
                player,
                owner: player,
                looked: vec![],
                face_up: vec![],
                public: false,
            },
            Decision::OpponentSplitsRevealed {
                player,
                owner: player,
                revealed: vec![],
                chosen: vec![],
                remaining: 1,
                effects: vec![],
            },
            Decision::CastDuringResolution {
                player,
                offer: CastOffer {
                    predicate: predicate.clone(),
                    cost: PlayCost::WithoutPayingManaCost,
                    ..CastOffer::new(OfferedCards::Zone(ZoneType::Hand))
                },
                spends: None,
            },
            Decision::ExileLinked {
                player,
                owner: player,
                zone: ZoneType::Graveyard,
                predicate,
                up_to: true,
                until: PlayDuration::WhileControllingSource,
                terms: Box::new(PlayTerms {
                    own_turn_only: true,
                    flash: true,
                    spending: Some(crate::state::mana::ManaSpending::AnyType),
                    ..PlayTerms::default()
                }),
                grantee: player,
                source: None,
            },
            Decision::ChooseOption {
                player,
                options: vec![],
            },
            Decision::Learn { player },
            Decision::Discard {
                player,
                remaining: 1,
                selected: vec![],
            },
            Decision::Retarget {
                player,
                object: crate::flow::retarget::Retargeted::Stack(Target::Player(player)),
                chosen: Vec::new(),
                may_keep: false,
            },
            Decision::LegendRule {
                player,
                groups: vec![],
                keep: vec![],
            },
            Decision::EnterAttacking {
                player,
                object: game.state.zones.latest().next().unwrap(),
                defenders: vec![],
            },
            Decision::EnterAsCopy {
                player,
                object_id: game.state.zones.latest().next().unwrap(),
                candidates: vec![],
                replacement_index: 0,
            },
        ];
        let codes: Vec<u8> = decisions.iter().map(decision_code).collect();
        assert!(codes
            .iter()
            .all(|code| (1..=MAX_DECISION_CODE).contains(code)));
        assert_eq!(codes.iter().max(), Some(&MAX_DECISION_CODE));
        assert!(!codes.contains(&26), "26 keeps its retained exile meaning");
    }

    #[test]
    fn relation_capacity_rejects_instead_of_truncating() {
        let frames = vec![ContinuationFrame::default(); 66];
        let mut out = super::super::observation_rows::InputRows::default();
        assert!(matches!(
            write_rows(&frames, 0, &HashMap::new(), 64, &mut out),
            Err(super::super::observation_encoder::ObservationEncodeError::Capacity { .. })
        ));
    }

    #[test]
    fn target_order_clauses_and_payment_are_preserved() {
        let mut frames = vec![ContinuationFrame {
            kind: kind::ANNOUNCEMENT,
            cost: Some([0, 1, 0, 0, 0, 0, 3]),
            hybrid: vec![[0, 2]],
            lesson: true,
            targets: vec![
                ClauseTarget {
                    reference: VisibleReference {
                        player: Some(0),
                        ..VisibleReference::default()
                    },
                    clause: 0,
                    legal_at_resolution_start: None,
                    division: 0,
                },
                ClauseTarget {
                    reference: VisibleReference {
                        player: Some(1),
                        ..VisibleReference::default()
                    },
                    clause: 1,
                    legal_at_resolution_start: None,
                    division: 0,
                },
            ],
            ..ContinuationFrame::default()
        }];
        let mut left = super::super::observation_rows::InputRows::default();
        write_rows(&frames, 0, &HashMap::new(), 64, &mut left).unwrap();
        frames[0].targets.reverse();
        let mut right = super::super::observation_rows::InputRows::default();
        write_rows(&frames, 0, &HashMap::new(), 64, &mut right).unwrap();
        assert_ne!(left.rows("relations"), right.rows("relations"));
        assert_eq!(
            &left.row("relations", 0)[12..19],
            &[0., 1., 0., 0., 0., 0., 3.]
        );
        assert_eq!(left.row("relations", 0)[19], 1.);
        assert_eq!(&left.row("relations", 3)[26..28], &[1., 3.]);
        let mut empty = super::super::observation_rows::InputRows::default();
        write_rows(&[], 0, &HashMap::new(), 64, &mut empty).unwrap();
        assert_eq!(empty.count("relations"), 0);
    }
}
