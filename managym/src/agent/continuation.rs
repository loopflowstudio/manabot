//! Current stack and unfinished decisions, projected once from rules authority.
//! References link only to exact, visible incarnations. Tensor rows and portable
//! text evidence consume these same facts; no strings or JSON enter encoding.

use super::observation_layout::relation;
use super::{
    observation_encoder::{check_capacity, ObservationEncodeError},
    observation_rows::{Cell, RowWriter, Table},
};

use crate::state::ability::LibraryEnd;
use serde::{Deserialize, Serialize};

use crate::{
    agent::{
        action::ActionSpaceKind,
        observation::{spell_profile_code, KeywordData, KEYWORD_COUNT},
    },
    flow::{
        decision::{
            Decision, EffectFrame, FrameCompletion, ManaProduction, ResolutionProgram,
            ResolutionRef, SuspendedResolution,
        },
        game::{ActivationSource, Game, PendingChoice},
        payment::{AnnouncedSpell, CostComponent, Operation},
        trigger::{DelayedTrigger, DelayedTriggerEvent},
    },
    state::{
        ability::{DelayedExpiry, DelayedFrequency},
        game_object::{ObjectId, PlayerId, Target},
        mana::ManaCost,
        payment::{How, PaymentReceipt, Toward},
        stack_object::StackObject,
        zone::ZoneType,
    },
};

/// Relation row width, with columns named by `observation_layout::relation`.
/// Overflow is an admission error, never truncation. Zero is padding/absence
/// for selectors. Granted keywords follow `KeywordData` field order.
pub const RELATION_DIM: usize = relation::WIDTH;
pub(crate) const EXECUTION_REFERENCE: i32 = 10;
const _: () = assert!(relation::THIS_TURN == relation::FLYING + KEYWORD_COUNT);

mod asks {
    pub(super) const DECISION: u8 = 1;
    pub(super) const PRINTED_MODE: u8 = 2;
}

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
    pub(crate) const CHOOSE_TO_EXILE: u8 = 26;
    pub(crate) const ORDER_LIBRARY_TOP: u8 = 27;
    pub(crate) const ASSIGN_COMBAT_DAMAGE: u8 = 32;
}

pub(crate) mod opening {
    pub(crate) const KEEP_OR_MULLIGAN: u8 = 1;
    pub(crate) const KEPT: u8 = 2;
    pub(crate) const WAITING: u8 = 3;
    pub(crate) const BOTTOM: u8 = 4;
    pub(crate) const ENTRY: u8 = 5;
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "python", pyo3::pyclass(get_all, frozen))]
#[serde(deny_unknown_fields)]
pub struct VisibleReference {
    pub object: Option<i32>,
    pub definition: Option<u32>,
    pub player: Option<usize>,
}

impl VisibleReference {
    pub(crate) fn definition(definition: Option<u32>) -> Self {
        Self {
            definition,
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

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "python", pyo3::pyclass(get_all, frozen))]
#[serde(deny_unknown_fields)]
pub struct ClauseTarget {
    pub reference: VisibleReference,
    /// A targeted ability's public stack identity. The reference preserves the
    /// source projection read by pre-join policies.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stack_object_id: Option<i32>,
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

/// The printed program of a resolving ability after it leaves the stack.
/// Its printed source may differ from the current face of the source object.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "python", pyo3::pyclass(get_all, frozen))]
#[serde(deny_unknown_fields)]
pub struct ResolutionAbility {
    pub definition: u32,
    pub ability: u32,
    pub mode: Option<u32>,
    pub triggered: bool,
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
    /// Zero-based token positions of targeting clauses, in clause order.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub program_clause_positions: Vec<usize>,
    /// Zero-based token positions of selectors that name a targeting clause.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub program_clause_reference_positions: Vec<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub program_description: Option<String>,
    /// The printed coordinates cannot recover this frame's program, which can be empty.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub reads_own_program: bool,
    /// This program is an addition to the pre-join policy's fact stream.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub program_requires_joins: bool,
    /// Effect execution tokens, a separate ordered occurrence from the source program.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub effect_execution: Vec<(u16, i32)>,
    /// Kind-10 relation rows link the one-based slots in effect execution tokens.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub effect_execution_references: Vec<VisibleReference>,
    /// Zero-based token positions of one-based slots in the frame's reference table.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub effect_execution_reference_positions: Vec<usize>,
    /// Execution token positions and the exact public stack abilities they name.
    /// Distinct operands can share a legacy source slot.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub effect_execution_stack_targets: Vec<(usize, i32)>,
    /// Every retained fact as `name: value` text. Filled only by
    /// `Game::describe_effect_execution` (decision context and capture); a policy
    /// observation leaves it absent.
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
    /// Transform count captured for this ability's source (CR 701.27f).
    #[serde(default, skip_serializing_if = "crate::state::is_zero")]
    pub source_transforms: u32,
    /// 1 spell, 2 activated stack ability, 3 triggered stack ability,
    /// 4 announcement, 5 resolution, 6 obligation, 7 waiting trigger,
    /// 8 trigger being placed, 9 two-pass placement cursor, 10 waiting
    /// delayed trigger (CR 603.7; `decision` names its event, see
    /// [`delayed_event_code`]), 11 scheduled turn, 12 additional combat,
    /// 13 player control (context: controlled player, decision: 1 combat/2 turn,
    /// mode: 0 pending/1 active; creation order), 14 delegated decision
    /// (controller: chooser, context: player whose decision it is), 15 opening hands.
    pub kind: u8,
    /// Public identity of this stack frame's object or the spell a root is resolving.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stack_object_id: Option<i32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub resolution_ability: Option<ResolutionAbility>,
    /// Kind 6: the obligation's `decision_code`. Kinds 7 and 8: trigger
    /// ordering class (1 ordinary, 2 ability-triggered). Kind 9: placement
    /// group plus one. Kind 10: delayed event code. Zero otherwise.
    pub decision: u8,
    /// 0 inactive, 1 asking, 2 asking for a printed mode of this frame.
    #[serde(default, skip_serializing_if = "crate::state::is_zero")]
    pub asks: u8,
    pub parent: Option<usize>,
    pub controller: usize,
    pub source: VisibleReference,
    pub mode: Option<usize>,
    pub ability: Option<usize>,
    pub kicked: bool,
    /// The printed spell announced or on the stack, as `spell_profile_code`.
    #[serde(default, skip_serializing_if = "crate::state::is_zero")]
    pub spell_profile: u8,
    pub active_clause: Option<usize>,
    pub targets: Vec<ClauseTarget>,
    pub context: Option<VisibleReference>,
    pub sacrifice: Option<VisibleReference>,
    pub cost: Option<[u8; 7]>,
    pub hybrid: Vec<[u8; 2]>,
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
    /// in `KeywordData` field order.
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

pub const MAX_DELAYED_EVENT_CODE: u8 = 8;

/// A waiting delayed trigger's event as its frame's `decision`: 1 the watched
/// object dies, 2 it dies or is exiled, 3 any creature dies, 4 the end
/// step, 5 its controller casts a matching spell, 6 upkeep,
/// 7 its controller's end step, 8 a `TriggerCondition` watcher. Frequency is projected separately.
pub fn delayed_event_code(event: &DelayedTriggerEvent) -> u8 {
    match event {
        DelayedTriggerEvent::Leaves {
            or_exiled: false, ..
        } => 1,
        DelayedTriggerEvent::Leaves {
            or_exiled: true, ..
        } => 2,
        DelayedTriggerEvent::CreatureDies => 3,
        DelayedTriggerEvent::EndStep {
            your_turn: false, ..
        } => 4,
        DelayedTriggerEvent::EndStep {
            your_turn: true, ..
        } => 7,
        DelayedTriggerEvent::YouCastSpell(_) => 5,
        DelayedTriggerEvent::Upkeep => 6,
        DelayedTriggerEvent::Whenever(_) => 8,
    }
}

/// A rules program as a frame shows it: its learning tokens and text, or
/// nothing for no instructions.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct ProgramProjection {
    tokens: Vec<(u16, i32)>,
    clause_positions: Vec<usize>,
    clause_references: Vec<usize>,
    description: Option<String>,
}

impl ProgramProjection {
    pub(crate) fn of(effects: &[crate::state::ability::Effect]) -> Self {
        Self::with_clause_layout(effects, false)
    }

    fn with_clause_layout(effects: &[crate::state::ability::Effect], intervening_if: bool) -> Self {
        if effects.is_empty() {
            return Self {
                tokens: Vec::new(),
                clause_positions: Vec::new(),
                clause_references: Vec::new(),
                description: None,
            };
        }
        let mut writer = crate::cards::tokens::TokenWriter::new(
            crate::cards::content_pack::default_content_pack(),
        );
        let clause_positions = if intervening_if {
            writer.append_intervening_program(effects)
        } else {
            writer.append_effect_program(effects)
        }
        .expect("rules program tokens");
        let (tokens, clause_references) = writer.into_program_tokens();
        Self {
            tokens,
            clause_positions,
            clause_references,
            description: Some(super::ability_description::effects_description(effects)),
        }
    }
}

impl ContinuationFrame {
    fn own_program(&mut self, effects: &[crate::state::ability::Effect]) {
        self.set_program(ProgramProjection::of(effects));
    }

    fn own_trigger_program(
        &mut self,
        rule: crate::state::ability::TriggerRule<'_>,
        chosen_modes: Option<&[usize]>,
    ) {
        self.set_program(ProgramProjection::with_clause_layout(
            &rule.shown(chosen_modes),
            rule.intervening_if.is_some(),
        ));
    }

    fn own_spell_program(
        &mut self,
        printing: &crate::state::card::PrintedCharacteristics,
        mode: Option<usize>,
    ) {
        let effects = printing.spell_effects_for_mode(mode);
        let mut program = ProgramProjection::of(&effects);
        if !printing.targeting.is_empty() {
            // Explicit spell clauses are separate from its instruction list.
            let pack = crate::cards::content_pack::default_content_pack();
            let mut clauses = Vec::new();
            program.clause_positions.clear();
            for requirement in &printing.targeting {
                program.clause_positions.push(clauses.len());
                clauses.extend(
                    crate::cards::tokens::rules_tokens(requirement, pack)
                        .expect("target requirement tokens"),
                );
            }
            for position in &mut program.clause_references {
                *position += clauses.len();
            }
            clauses.append(&mut program.tokens);
            program.tokens = clauses;
        }
        self.set_program(program);
        self.program_requires_joins = true;
    }

    fn set_program(&mut self, program: ProgramProjection) {
        let ProgramProjection {
            tokens,
            clause_positions,
            clause_references,
            description,
        } = program;
        self.reads_own_program = true;
        self.program = tokens;
        self.program_clause_positions = clause_positions;
        self.program_clause_reference_positions = clause_references;
        self.program_description = description;
    }
    fn cost(&mut self, cost: &ManaCost) {
        self.cost = Some(cost.cost);
        self.hybrid = cost
            .hybrid
            .iter()
            .map(|pair| [pair[0] as u8, pair[1] as u8])
            .collect();
        self.lesson = !cost.purpose.is_resolving();
    }
}

/// The damage that fired a "whenever this deals damage" trigger, or zero for
/// any other trigger.
fn trigger_damage(
    face: Option<&crate::state::card::PrintedCharacteristics>,
    index: usize,
    amount: i32,
) -> i32 {
    use crate::state::ability::{Ability, TriggerCondition};
    let Some(Ability::Triggered { condition, .. }) =
        face.and_then(|face| face.abilities.get(index))
    else {
        return 0;
    };
    match condition.leaf() {
        TriggerCondition::SourceDealsDamage | TriggerCondition::SourceDealsCombatDamage => amount,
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
        Some(object.source_definition_id()),
        Some(object.source_object()),
    )
    .then_some(spent)
}

impl Game {
    /// An activation reads the ability at its source's printed index if only
    /// its mana price differs. Non-mana costs, effects and grant origin matter.
    pub(crate) fn activation_catalog_program(
        &self,
        source: ObjectId,
        index: usize,
        ability: &crate::state::card::ActivatedAbilityDefinition,
    ) -> bool {
        let Some(printed) = crate::cards::content_pack::default_content_pack()
            .definition(self.state[source].definition_id)
            .and_then(|row| row.activated_abilities.get(index))
        else {
            return false;
        };
        if printed.mana_cost == ability.mana_cost {
            return printed == ability;
        }
        let mut printed = printed.clone();
        printed.mana_cost.clone_from(&ability.mana_cost);
        &printed == ability
    }

    // 0.4.0 compatibility: recover the program as the legacy fact writer did
    // at activation, before payment can change its source or grantor.
    pub(crate) fn legacy_activation_catalog_program(
        &self,
        object: ObjectId,
        face: crate::state::card::CardDefId,
        inherited: Option<crate::state::card::CardDefId>,
        index: usize,
        ability: &crate::state::card::ActivatedAbilityDefinition,
    ) -> bool {
        let definition = if let Some(grant) = ability.granted_by {
            self.state
                .object(grant.grantor)
                .ok()
                .and_then(|source| source.attached_grants().nth(grant.index))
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
        definition.is_some_and(|definition| definition.effects == ability.effects)
    }

    fn activation_program(
        &self,
        source: ActivationSource,
        index: usize,
        ability: &crate::state::card::ActivatedAbilityDefinition,
        frame: &mut ContinuationFrame,
    ) {
        let object = match source {
            ActivationSource::Permanent(id) => self.permanent_object(id),
            ActivationSource::Card(id) => Some(self.state.object_of(id)),
        };
        if object.is_none_or(|object| !self.activation_catalog_program(object, index, ability)) {
            frame.own_program(&ability.effects);
            frame.program_requires_joins = true;
        }
    }

    pub(crate) fn spell_catalog_program(
        &self,
        object: ObjectId,
        profile: crate::state::card::SpellProfile,
    ) -> bool {
        let card = &self.state[object];
        let pack = crate::cards::content_pack::default_content_pack();
        // A stack object's appearance is already the casting face. Asking it
        // for the inset again would try to find an inset on the inset spell.
        let actual = if self.state.zones.zone_of(object) == Some(ZoneType::Stack) {
            Some(&**card)
        } else {
            crate::cards::content_pack::spell_face(card, profile).map(AsRef::as_ref)
        };
        pack.catalog_spell(card.definition_id, profile)
            .zip(actual)
            .is_some_and(|(printed, actual)| {
                use crate::cards::tokens::SpellProgram;
                SpellProgram::of(printed) == SpellProgram::of(actual)
            })
    }

    fn announce_spell_program(
        &self,
        frame: &mut ContinuationFrame,
        object: ObjectId,
        cast: crate::flow::game::CastChoices,
        mode: Option<usize>,
    ) {
        if frame.source.definition.is_some() && !self.spell_catalog_program(object, cast.profile) {
            let printing = cast.spell(&self.state[object]);
            frame.own_spell_program(printing, mode);
        }
    }

    pub(crate) fn visible_reference(&self, object: ObjectId, viewer: PlayerId) -> VisibleReference {
        if self.state.live(object).is_none() {
            return VisibleReference {
                definition: self
                    .object_lki(object)
                    .and_then(|lki| lki.definition_id.catalog_id())
                    .map(|id| id.0),
                ..VisibleReference::default()
            };
        }
        let record = &self.state[object];
        let zone = self.state.zones.zone_of(object);
        // Ordinary visibility needs no walk of retained event batches. Only
        // otherwise hidden objects need the prospective-entry permission.
        let visible = matches!(
            zone,
            Some(ZoneType::Battlefield | ZoneType::Graveyard | ZoneType::Stack | ZoneType::Command)
        ) || match zone {
            Some(ZoneType::Exile) => !self.hides_face_down_exile(object, viewer),
            Some(ZoneType::Hand) => {
                self.shares_information(viewer, record.owner)
                    || self.exposed_opponent_hand(viewer).contains(&object)
            }
            Some(ZoneType::Library) => self
                .exposed_library(viewer, record.owner)
                .binary_search(&object)
                .is_ok(),
            _ => false,
        };
        if !visible
            && self
                .pending_public_entries()
                .binary_search(&object)
                .is_err()
        {
            return VisibleReference::default();
        }
        let permanent = self
            .state
            .permanent_of(object)
            .and_then(|id| self.state.permanents[id].as_ref());
        VisibleReference {
            object: Some(permanent.map_or(record.id, |p| p.id).0 as i32),
            definition: permanent
                .map_or_else(
                    || record.definition_id.catalog_id(),
                    |p| self.observed_permanent_definition(viewer, p),
                )
                .map(|id| id.0),
            player: None,
        }
    }

    pub(crate) fn object_reference(
        &self,
        object_id: ObjectId,
        viewer: PlayerId,
    ) -> VisibleReference {
        self.state
            .live(object_id)
            .map(|object| self.visible_reference(object, viewer))
            .unwrap_or_default()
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
        match target {
            Target::Player(player) => VisibleReference::player(player.0),
            // A departed permanent keeps its public definition (CR 603.10a).
            Target::Permanent(id) => match self.permanent_object(id) {
                Some(object) => self.visible_reference(object, viewer),
                None => VisibleReference::definition(
                    self.departed_permanent_lki(id)
                        .map(|lki| lki.definition_id.0),
                ),
            },
            // A departed spell keeps its public definition (CR 608.2h).
            Target::StackSpell(object_id) => {
                if self.state.zones.zone_of(object_id) == Some(ZoneType::Stack) {
                    self.object_reference(object_id, viewer)
                } else {
                    VisibleReference::definition(
                        self.state
                            .spell_lki
                            .get(&object_id)
                            .map(|spell| spell.definition_id.0),
                    )
                }
            }
            Target::StackAbility(id) => self
                .stack_ability_source(id)
                .map(|object_id| self.object_reference(object_id, viewer))
                .unwrap_or_default(),
            Target::GraveyardCard(object) => self.visible_reference(object, viewer),
        }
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
                stack_object_id: self.targeted_stack_ability(*target),
                clause: clauses.get(index).copied().unwrap_or(0),
                legal_at_resolution_start: None,
                division: divisions.get(index).copied().unwrap_or(0),
            })
            .collect()
    }

    pub(crate) fn targeted_stack_ability(&self, target: Target) -> Option<i32> {
        let Target::StackAbility(id) = target else {
            return None;
        };
        self.stack_index_of(target).map(|_| id.0 as i32)
    }

    /// The native observation owns the result. Nonacting viewers receive only
    /// public stack facts, never another player's announced private choices.
    pub fn continuation_frames(&self, viewer: PlayerId) -> Vec<ContinuationFrame> {
        // Same top-to-bottom ordering as Observation.stack_objects.
        let mut frames = Vec::new();
        if let Some(opening) = self.state.opening() {
            frames.extend(opening.frames());
        }
        for object in self.state.stack_objects.iter().rev() {
            frames.push(self.stack_frame(object, viewer));
        }
        if let Some(space) = self.action_space().filter(|s| s.player == Some(viewer)) {
            if !self.is_game_over() {
                self.append_private_frames(viewer, space.kind, &mut frames);
            }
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
        for (index, player) in self
            .state
            .turn
            .extra_turns
            .iter()
            .rev()
            .chain(self.state.turn.resume_with.iter())
            .enumerate()
        {
            frames.push(ContinuationFrame {
                kind: kind::SCHEDULED_TURN,
                controller: player.0,
                mode: Some(index),
                ..Default::default()
            });
        }
        if let Some(attackers) = &self.state.turn.combat_attackers {
            frames.push(ContinuationFrame {
                kind: kind::ADDITIONAL_COMBAT,
                controller: self.active_player().0,
                mode: Some(0),
                attackers: Some(super::ability_description::predicate_description(
                    attackers,
                    "creatures",
                )),
                ..Default::default()
            });
        }
        for (index, combat) in self.state.turn.additional_combats.iter().rev().enumerate() {
            frames.push(ContinuationFrame {
                kind: kind::ADDITIONAL_COMBAT,
                controller: self.active_player().0,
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
        frames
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
            DelayedTriggerEvent::EndStep { .. }
            | DelayedTriggerEvent::CreatureDies
            | DelayedTriggerEvent::YouCastSpell(_)
            | DelayedTriggerEvent::Upkeep
            | DelayedTriggerEvent::Whenever(_) => None,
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
            ..ContinuationFrame::default()
        };
        frame.set_program(trigger.effects.projection().clone());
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

    /// The acting viewer's announcement, resolution and placement frames.
    fn append_private_frames(
        &self,
        viewer: PlayerId,
        decision: ActionSpaceKind,
        frames: &mut Vec<ContinuationFrame>,
    ) {
        // Match the turn loop's ownership order. A cast caller or retained
        // payment can be present behind the question that currently owns play.
        let suspended = self.state.suspended_decision.as_ref();
        let can_ask = self.state.opening().is_none();
        let mut parent = None;
        if let Some(caller) = &self.state.cast_caller {
            self.append_suspended_frames(caller, viewer, frames, None);
            parent = frames.len().checked_sub(1);
        }
        if let Some(pending) = &self.pending_choice {
            let mut announcement = self.announcement_frame(pending, viewer);
            if can_ask && suspended.is_none() {
                announcement.asks = match pending {
                    PendingChoice::SpellMode { .. }
                        if announcement.source.definition.is_some()
                            && !announcement.reads_own_program =>
                    {
                        asks::PRINTED_MODE
                    }
                    _ => asks::DECISION,
                };
            }
            announcement.parent = parent;
            frames.push(announcement);
            parent = frames.len().checked_sub(1);
        }
        if let Some(suspended) = suspended {
            self.append_suspended_frames(suspended, viewer, frames, parent);
            if can_ask {
                // The last frame is the active obligation after its retained callers.
                frames.last_mut().expect("active obligation").asks = asks::DECISION;
            }
        }
        if let Some(placement) = &self.state.trigger_placement {
            let parent = frames.len();
            let can_ask = can_ask && suspended.is_none() && self.pending_choice.is_none();
            frames.push(ContinuationFrame {
                kind: kind::TRIGGER_PLACEMENT,
                decision: placement.group + 1,
                controller: placement.controller().0,
                asks: if can_ask && decision == ActionSpaceKind::OrderTriggers {
                    asks::DECISION
                } else {
                    0
                },
                ..ContinuationFrame::default()
            });
            for trigger in placement
                .remaining
                .iter()
                .chain(placement.placing.iter())
                .filter(|t| self.decision_controller(t.controller) == viewer)
            {
                let mut source = trigger
                    .source_ref()
                    .map(|r| self.visible_reference(r, viewer))
                    .unwrap_or_default();
                source.definition = self
                    .pending_trigger_definition(trigger)
                    .catalog_id()
                    .map(|id| id.0);
                let placing = placement
                    .placing
                    .as_ref()
                    .is_some_and(|t| t.id == trigger.id);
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
                    trigger_damage: trigger_damage(
                        self.pending_trigger_face(trigger),
                        trigger.ability_index,
                        trigger.triggering_amount,
                    ),
                    source_transforms: trigger.source_lki.as_ref().map_or(0, |lki| lki.transforms),
                    active_clause: Some(trigger.requirement_index),
                    targets: self.clause_targets(
                        &trigger.targets,
                        &trigger.target_req_indices,
                        &[],
                        viewer,
                    ),
                    remembered: self.remembered_references(&trigger.remembered, viewer),
                    context: trigger.context.map(|t| self.target_reference(t, viewer)),
                    ..ContinuationFrame::default()
                };
                if let Some(rule) = self.pending_trigger_program(trigger) {
                    frame.own_trigger_program(rule, trigger.final_modes());
                    frame.program_requires_joins =
                        trigger.inline_effects.is_some() && !trigger.program;
                }
                if can_ask && placing {
                    if self.pending_mode_rule(trigger).is_some() {
                        frame.asks = if frame.reads_own_program || frame.source.definition.is_none()
                        {
                            asks::DECISION
                        } else {
                            asks::PRINTED_MODE
                        };
                    } else if decision == ActionSpaceKind::ChooseTarget {
                        frame.asks = asks::DECISION;
                    }
                }
                frame.mode = crate::flow::triggers::pending_trigger_mode(trigger);
                super::effect_execution::project_pending_trigger(self, trigger, viewer, &mut frame);
                frames.push(frame);
            }
        }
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

    fn stack_frame(&self, object: &StackObject, viewer: PlayerId) -> ContinuationFrame {
        let mut frame = ContinuationFrame {
            stack_object_id: Some(object.id().0 as i32),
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
                frame.mode = spell.mode;
                frame.spell_profile = spell_profile_code(spell.profile);
                if !self.spell_catalog_program(spell.object, spell.profile) {
                    frame.own_spell_program(&self.state[spell.object], spell.mode);
                }
                frame.granted_keywords = KeywordData::from_keywords(
                    &self.spell_keywords(spell.object, spell.controller),
                )
                .flags();
            }
            StackObject::ActivatedAbility(ability) => {
                frame.kind = kind::ACTIVATED_ABILITY;
                if ability.program || ability.program_requires_joins {
                    frame.own_program(&ability.effects);
                    frame.program_requires_joins = ability.program_requires_joins;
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
                if let Some(rule) = crate::flow::resolution::stacked_trigger_program(ability) {
                    frame.own_trigger_program(rule, Some(&ability.chosen_modes));
                    frame.program_requires_joins =
                        ability.inline_effects.is_some() && !ability.program;
                }
                frame.mode = crate::flow::resolution::stacked_trigger_mode(ability);
                frame.triggering_amount = ability.triggering_amount;
                frame.trigger_damage = trigger_damage(
                    Some(crate::flow::resolution::stacked_trigger_face(ability)),
                    ability.ability_index,
                    ability.triggering_amount,
                );
                if frame.trigger_damage > 0 {
                    super::effect_execution::project_trigger_damage(self, viewer, &mut frame);
                }
                frame.inherited_from = ability
                    .source_lki
                    .as_ref()
                    .and_then(|lki| lki.inherited_from)
                    .map(|id| VisibleReference {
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
        if let Some(definition) = object.source_definition_id().catalog_id() {
            frame.source.definition = Some(definition.0);
        }
        frame.targets = self.clause_targets(
            object.targets(),
            object.target_req_indices(),
            object.target_divisions(),
            viewer,
        );
        super::effect_execution::project_stack_object(self, object, viewer, &mut frame, false);
        frame
    }

    fn fill_spell_targeting(
        &self,
        targeting: &crate::flow::game::SpellTargeting,
        viewer: PlayerId,
        frame: &mut ContinuationFrame,
    ) {
        frame.source = self.object_reference(targeting.object, viewer);
        frame.kicked = targeting.cast.kicked;
        frame.spell_profile = spell_profile_code(targeting.cast.profile);
        frame.x = i32::from(targeting.cast.x);
        frame.mode = targeting.mode;
        self.announce_spell_program(frame, targeting.object, targeting.cast, targeting.mode);
        frame.active_clause = Some(targeting.requirement_index);
        frame.targets = self.clause_targets(
            &targeting.chosen,
            &targeting.chosen_req_indices,
            &targeting.target_divisions,
            viewer,
        );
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
        self.activation_program(
            targeting.source,
            targeting.ability_index,
            &targeting.ability,
            frame,
        );
        frame.active_clause = Some(targeting.requirement);
        frame.targets = self.clause_targets(
            &targeting.chosen,
            &targeting.target_req_indices,
            &targeting.target_divisions,
            viewer,
        );
    }

    fn announcement_frame(&self, pending: &PendingChoice, viewer: PlayerId) -> ContinuationFrame {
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
            PendingChoice::Pay { payment, .. } => {
                self.payment_frame(&payment.operation, viewer, &mut frame);
                match &payment.owed[0] {
                    CostComponent::Mana { .. } => {
                        frame.sacrifice = payment
                            .receipt
                            .paid_as(How::Sacrificed)
                            .find_map(|object| self.state.permanent_of(object))
                            .map(|id| self.target_reference(Target::Permanent(id), viewer));
                        frame.waterbend = payment.waterbends();
                        frame.cost(payment.mana().0);
                    }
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
                // What this payment still owes beyond its mana and has already
                // committed: mana as it was produced, and the objects that
                // paid, as references. The source's own printed cost is paid
                // as the payment completes.
                super::effect_execution::project_pending_payment(
                    self, payment, viewer, &mut frame, false,
                );
            }
            PendingChoice::ChooseTargets { targeting, .. } => {
                self.fill_spell_targeting(targeting, viewer, &mut frame);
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
                    crate::flow::game::DivisionParent::Spell(targeting) => {
                        self.fill_spell_targeting(targeting, viewer, &mut frame);
                    }
                    crate::flow::game::DivisionParent::Activation(targeting) => {
                        self.fill_activated_targeting(targeting, viewer, &mut frame);
                    }
                }
            }
            PendingChoice::DivideAmongTargets { spell, .. } => {
                frame.source = self.object_reference(spell.object, viewer);
                frame.kicked = spell.cast.kicked;
                frame.spell_profile = spell_profile_code(spell.cast.profile);
                frame.x = i32::from(spell.cast.x);
                frame.mode = spell.mode;
                self.announce_spell_program(&mut frame, spell.object, spell.cast, spell.mode);
                frame.targets = self.clause_targets(
                    &spell.targets,
                    &spell.target_req_indices,
                    &spell.target_divisions,
                    viewer,
                );
                super::effect_execution::project_division(self, spell, viewer, &mut frame, false);
            }
            PendingChoice::SpellMode { object, cast, .. } => {
                frame.source = self.object_reference(*object, viewer);
                frame.kicked = cast.kicked;
                frame.spell_profile = spell_profile_code(cast.profile);
                frame.x = i32::from(cast.x);
                self.announce_spell_program(&mut frame, *object, *cast, None);
            }
            PendingChoice::KickerChoice { object, cast, .. }
            | PendingChoice::AnnounceX { object, cast, .. } => {
                frame.source = self.object_reference(*object, viewer);
                frame.spell_profile = spell_profile_code(cast.profile);
                self.announce_spell_program(&mut frame, *object, *cast, None);
            }
            PendingChoice::ActivatedTarget(targeting) => {
                self.fill_activated_targeting(targeting, viewer, &mut frame);
            }
            PendingChoice::ActivationX {
                permanent,
                ability_index,
                ability,
                ..
            } => {
                frame.source = self.target_reference(Target::Permanent(*permanent), viewer);
                frame.ability = Some(*ability_index);
                self.activation_program(
                    ActivationSource::Permanent(*permanent),
                    *ability_index,
                    ability,
                    &mut frame,
                );
            }
        }
        frame
    }

    fn append_suspended_frames(
        &self,
        suspended: &SuspendedResolution,
        viewer: PlayerId,
        frames: &mut Vec<ContinuationFrame>,
        mut parent: Option<usize>,
    ) {
        for part in suspended.continuation() {
            let mut frame = match part {
                ResolutionRef::Frame(effect) => self.effect_frame(effect, viewer),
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
        let mut frame = ContinuationFrame {
            kind: kind::RESOLUTION,
            stack_object_id: match &effect.completion {
                FrameCompletion::Spell { object, .. } => {
                    self.spell_on_stack(*object).map(|spell| spell.id.0 as i32)
                }
                _ => None,
            },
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
                    stack_object_id: self.targeted_stack_ability(slot.target),
                    clause: slot.requirement,
                    legal_at_resolution_start: Some(slot.legal),
                    division: slot.division,
                })
                .collect(),
            remembered: self.remembered_references(&effect.remembered, viewer),
            context: effect.context.map(|t| self.target_reference(t, viewer)),
            ..ContinuationFrame::default()
        };
        match &effect.resolution_program {
            Some(ResolutionProgram::Printed(ability)) => frame.resolution_ability = Some(*ability),
            Some(ResolutionProgram::Retained {
                effects,
                intervening_if,
            }) => {
                frame.set_program(ProgramProjection::with_clause_layout(
                    effects,
                    *intervening_if,
                ));
                frame.program_requires_joins = true;
            }
            Some(ResolutionProgram::Legacy { intervening_if }) => {
                frame.set_program(ProgramProjection::with_clause_layout(
                    &effect.program,
                    *intervening_if,
                ));
            }
            None if !effect.program.is_empty() => frame.own_program(&effect.program),
            None => {}
        }
        super::effect_execution::project_frame(self, effect, viewer, &mut frame, false);
        frame
    }

    /// Render the viewer's own suspended frames' effect execution as text:
    /// the complete `name: value` description and plain-language summaries.
    /// This is a presentation product of decision context and capture; the
    /// policy observation leaves both fields empty and never builds strings.
    pub(crate) fn describe_effect_execution(
        &self,
        viewer: PlayerId,
        frames: &mut [ContinuationFrame],
    ) {
        // Stack frames lead, top to bottom; their receipts are public.
        for (frame, object) in frames.iter_mut().zip(self.state.stack_objects.iter().rev()) {
            debug_assert!(matches!(frame.kind, kind::SPELL..=kind::TRIGGERED_ABILITY));
            super::effect_execution::project_stack_object(self, object, viewer, frame, true);
        }
        if self.action_space().and_then(|s| s.player) != Some(viewer) || self.is_game_over() {
            return;
        }
        if let Some(PendingChoice::DivideAmongTargets { spell, .. }) = &self.pending_choice {
            let frame = frames
                .iter_mut()
                .find(|frame| frame.kind == kind::ANNOUNCEMENT)
                .expect("announcing division");
            super::effect_execution::project_division(self, spell, viewer, frame, true);
        }
        if let Some(PendingChoice::Pay { payment, .. }) = &self.pending_choice {
            let frame = frames
                .iter_mut()
                .find(|frame| frame.kind == kind::ANNOUNCEMENT)
                .expect("the pending payment's announcement frame");
            super::effect_execution::project_pending_payment(self, payment, viewer, frame, true);
        }
        let mut parts = self
            .state
            .cast_caller
            .as_deref()
            .into_iter()
            .chain(self.state.suspended_decision.as_ref())
            .flat_map(SuspendedResolution::continuation);
        for frame in frames
            .iter_mut()
            .filter(|f| matches!(f.kind, kind::RESOLUTION | kind::OBLIGATION))
        {
            match parts.next() {
                Some(ResolutionRef::Frame(effect)) => {
                    debug_assert_eq!(frame.kind, kind::RESOLUTION);
                    super::effect_execution::project_frame(self, effect, viewer, frame, true);
                }
                Some(ResolutionRef::Decision(decision)) => {
                    debug_assert_eq!(frame.kind, kind::OBLIGATION);
                    super::effect_execution::project_decision(self, decision, viewer, frame, true);
                }
                None => unreachable!("suspended frames outnumber the retained caller chain"),
            }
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
                owner, remaining, ..
            } => {
                frame.can_decline = true;
                frame.mode = Some(*remaining);
                frame.context = Some(self.target_reference(Target::Player(*owner), viewer));
            }
            Decision::Payment(progress) => {
                if let Some(CostComponent::Mana { cost, .. }) = progress.owed.first() {
                    frame.cost(cost);
                }
                frame.waterbend = progress.waterbends();
                frame.can_decline = progress.can_decline();
            }
            Decision::ManaUpfront {
                permanent,
                ability_index,
                activation,
                tap_remaining,
                ..
            } => {
                frame.source = self.target_reference(Target::Permanent(*permanent), viewer);
                frame.ability = Some(*ability_index);
                if *tap_remaining > 0 {
                    frame.mode = Some(*tap_remaining);
                }
                frame.cost(&activation.mana_cost);
            }
            Decision::ManaSpend { cost, .. } => frame.cost(cost),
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
                // The visible library segment is top-first. Its first
                // `next` cards have already been ordered by the player.
                frame.mode = Some(*next);
            }
            Decision::SelectCards {
                selected, min, max, ..
            } => {
                frame.can_decline = selected.len() >= *min;
                frame.mode = Some(max.saturating_sub(selected.len()));
            }
            Decision::ChooseObject { optional, .. } => {
                frame.can_decline = *optional;
            }
            _ => {}
        };
        super::effect_execution::project_decision(self, decision, viewer, &mut frame, false);
        frame
    }

    fn payment_frame(
        &self,
        operation: &Operation,
        viewer: PlayerId,
        frame: &mut ContinuationFrame,
    ) {
        match operation {
            Operation::Spell(AnnouncedSpell {
                object,
                cast,
                mode,
                targets,
                target_req_indices,
                target_divisions,
                ..
            }) => {
                frame.source = self.object_reference(*object, viewer);
                frame.kicked = cast.kicked;
                frame.spell_profile = spell_profile_code(cast.profile);
                frame.x = i32::from(cast.x);
                frame.mode = *mode;
                self.announce_spell_program(frame, *object, *cast, *mode);
                frame.targets =
                    self.clause_targets(targets, target_req_indices, target_divisions, viewer);
            }
            Operation::Activation {
                source,
                ability_index,
                targets,
                target_req_indices,
                target_divisions,
                x,
                ability,
            } => {
                frame.source = self.activation_reference(*source, viewer);
                self.activation_program(*source, *ability_index, ability, frame);
                frame.ability = Some(*ability_index);
                frame.x = *x;
                frame.targets =
                    self.clause_targets(targets, target_req_indices, target_divisions, viewer);
            }
        }
    }
}

/// Highest obligation code `decision_code` assigns. Captured continuation
/// frames are validated against it; raise it with each new code.
pub const MAX_DECISION_CODE: u8 = 39;

/// A suspended obligation's stable code in `ContinuationFrame::decision`
/// (1..=`MAX_DECISION_CODE`). Codes are part of retained captures: append
/// new ones, never renumber.
pub fn decision_code(decision: &Decision) -> u8 {
    match decision {
        Decision::AssignCombatDamage { .. } => obligation::ASSIGN_COMBAT_DAMAGE,
        Decision::OrderMeldedCards { .. } => 34,
        Decision::OrderEntryChoices { .. } => 35,
        Decision::PartitionPiles { .. } => 37,
        Decision::ChoosePile { .. } => 38,
        Decision::ChooseEntryValue { .. } => 36,
        Decision::OrderReplacement { .. } => 29,
        Decision::EnterAttacking { .. } => 39,
        Decision::EnterAsCopy { .. } => 30,
        Decision::ChoosePaymentX { .. } => 24,
        Decision::SearchNamed { .. } => 25,
        Decision::Payment(_) => obligation::PAYMENT,
        Decision::ManaUpfront { .. } => obligation::MANA_UPFRONT,
        Decision::ManaChoice { .. } => 3,
        Decision::ManaSpend { .. } => 31,
        Decision::ChooseObject { .. } => obligation::CHOOSE_OBJECT,
        Decision::SelectCards { .. } => 28,
        Decision::Scry { .. } => obligation::SCRY,
        Decision::LookAndSelect { .. } => 9,
        Decision::Modal { .. } | Decision::NameCard { .. } => 10,
        Decision::Learn { .. } => 11,
        Decision::Discard { .. } => 12,
        Decision::LegendRule { .. } => 13,
        Decision::SearchDistinctNames { .. } => 14,
        Decision::OpponentSplitsRevealed { .. } => 15,
        Decision::DiscardFromRevealedHand { .. } => obligation::DISCARD_FROM_REVEALED_HAND,
        Decision::CastDuringResolution { .. } => 17,
        Decision::ExileLinked { .. } => obligation::EXILE_LINKED,
        Decision::DistributeCounters { .. } => obligation::DISTRIBUTE_COUNTERS,
        Decision::KeepPermanents { .. } => 20,
        Decision::Retarget { .. } => 21,
        Decision::ManifestDread { .. } => 33,
        Decision::Surveil { .. } => obligation::SURVEIL,
        Decision::OrderLibrary {
            end: LibraryEnd::Bottom,
            ..
        } => obligation::ORDER_LIBRARY_BOTTOM,
        Decision::OrderLibrary {
            end: LibraryEnd::Top,
            ..
        } => obligation::ORDER_LIBRARY_TOP,
        Decision::ChooseToExile { .. } => obligation::CHOOSE_TO_EXILE,
    }
}

pub fn encode_rows(
    frames: &[ContinuationFrame],
    viewer: usize,
    objects: &std::collections::HashMap<i32, i32>,
) -> Result<Vec<[i64; RELATION_DIM]>, ObservationEncodeError> {
    let mut rows = Vec::new();
    relation_rows(
        frames,
        viewer,
        objects,
        &StackAssociations::default(),
        |row| {
            rows.push(*row);
            Ok(())
        },
    )?;
    Ok(rows)
}

pub(super) fn write_rows(
    frames: &[ContinuationFrame],
    stack: &StackAssociations,
    viewer: usize,
    objects: &std::collections::HashMap<i32, i32>,
    capacity: usize,
    out: &mut impl RowWriter,
) -> Result<usize, ObservationEncodeError> {
    check_capacity("continuation relations", relation_count(frames), capacity)?;
    let mut slot = 0;
    relation_rows(frames, viewer, objects, stack, |row| {
        out.write(Table::Relations, 0, slot, &row.map(Cell::Integer))?;
        slot += 1;
        Ok(())
    })?;
    Ok(slot)
}

#[derive(Default)]
pub(crate) struct StackAssociations {
    pub(crate) frame_rows: Vec<Option<usize>>,
    pub(crate) ability_rows: std::collections::HashMap<i32, usize>,
}

/// Historical captures have no stack frame joins. A witnessed stack is complete.
pub(crate) fn require_complete_stack_association(
    linked_frames: usize,
    stack_count: usize,
    has_resolution_link: bool,
) -> Result<(), &'static str> {
    if linked_frames == stack_count || (linked_frames == 0 && !has_resolution_link) {
        Ok(())
    } else {
        Err("invalid continuation stack association: missing stack frame")
    }
}

#[cfg(feature = "python")]
pub(crate) fn stack_frame_kind(spell: i32, activated: i32, triggered: i32) -> i32 {
    match (spell, activated, triggered) {
        (1, 0, 0) => i32::from(kind::SPELL),
        (0, 1, 0) => i32::from(kind::ACTIVATED_ABILITY),
        (0, 0, 1) => i32::from(kind::TRIGGERED_ABILITY),
        _ => 0,
    }
}

#[cfg(feature = "python")]
pub(crate) fn is_stack_ability(kind: i32) -> bool {
    kind == i32::from(kind::ACTIVATED_ABILITY) || kind == i32::from(kind::TRIGGERED_ABILITY)
}

#[cfg(feature = "python")]
pub(crate) fn is_stack_object_source(source: i32, stack_start: usize, slot: i32) -> bool {
    i64::from(source) == stack_start as i64 + i64::from(slot)
}

fn ability_sources_match(frame: Option<i32>, stack: Option<i32>) -> bool {
    // A departed source contributes its definition, checked with the other
    // program coordinates. Compare object identities when both are available.
    frame.zip(stack).is_none_or(|(frame, stack)| frame == stack)
}

#[cfg(feature = "python")]
pub(crate) fn stack_header_source_matches(
    stack_kind: i32,
    frame_source: i32,
    stack_source: i32,
    stack_start: usize,
    slot: i32,
) -> bool {
    if stack_kind == i32::from(kind::SPELL) {
        is_stack_object_source(frame_source, stack_start, slot)
    } else {
        ability_sources_match(
            (frame_source != 0).then_some(frame_source),
            (stack_source != 0).then_some(stack_source),
        )
    }
}

#[cfg(feature = "python")]
pub(crate) fn is_spell_resolution_link(
    stack_kind: i32,
    parent: i32,
    source: i32,
    stack_start: usize,
    slot: i32,
) -> bool {
    stack_kind == i32::from(kind::SPELL)
        && parent == 0
        && is_stack_object_source(source, stack_start, slot)
}

/// Check that separately captured frames describe the same public stack.
pub(crate) fn stack_associations(
    obs: &super::observation::Observation,
) -> Result<StackAssociations, String> {
    use super::observation::StackObjectKindData;
    let mut associations = StackAssociations::default();
    for frame in &obs.continuation {
        let mut last_position = None;
        for &(position, _) in &frame.effect_execution_stack_targets {
            let valid_slot = frame
                .effect_execution
                .get(position)
                .is_some_and(|&(kind, slot)| {
                    kind == crate::cards::tokens::TokenKind::Integer as u16
                        && (1..=frame.effect_execution_references.len()).contains(&(slot as usize))
                });
            if last_position.is_some_and(|last| last >= position)
                || !valid_slot
                || frame
                    .effect_execution_reference_positions
                    .binary_search(&position)
                    .is_err()
            {
                return Err("invalid execution stack target position".into());
            }
            last_position = Some(position);
        }
        for id in frame
            .targets
            .iter()
            .filter_map(|target| target.stack_object_id)
            .chain(
                frame
                    .effect_execution_stack_targets
                    .iter()
                    .map(|&(_, id)| id),
            )
        {
            let slot = obs
                .stack_objects
                .iter()
                .position(|object| {
                    object.stack_object_id == id && object.kind != StackObjectKindData::Spell
                })
                .ok_or_else(|| {
                    format!("invalid continuation stack association for targeted ability {id}")
                })?;
            associations.ability_rows.insert(id, slot);
        }
    }
    // Historical continuations have no association witness.
    if obs
        .continuation
        .iter()
        .all(|frame| frame.stack_object_id.is_none())
    {
        return Ok(associations);
    }
    let mut seen = std::collections::HashSet::new();
    let mut has_spell_resolution = false;
    associations.frame_rows = obs
        .continuation
        .iter()
        .map(|frame| {
            let Some(id) = frame.stack_object_id else {
                return Ok(None);
            };
            let (slot, object) = obs
                .stack_objects
                .iter()
                .enumerate()
                .find(|(_, object)| object.stack_object_id == id)
                .ok_or_else(|| format!("invalid continuation stack association for object {id}"))?;
            let owns_spell = || {
                object
                    .spell
                    .as_ref()
                    .is_some_and(|spell| frame.source.object == Some(spell.object_id))
            };
            if frame.kind == kind::RESOLUTION {
                if frame.parent.is_some()
                    || object.kind != StackObjectKindData::Spell
                    || !owns_spell()
                {
                    return Err(format!(
                        "invalid continuation stack association for object {id}"
                    ));
                }
                has_spell_resolution = true;
                return Ok(Some(slot));
            }
            let expected_kind = match object.kind {
                StackObjectKindData::Spell => kind::SPELL,
                StackObjectKindData::ActivatedAbility => kind::ACTIVATED_ABILITY,
                StackObjectKindData::TriggeredAbility => kind::TRIGGERED_ABILITY,
            };
            let definition = u32::try_from(object.source_card_registry_key).ok();
            let source_matches = if object.kind == StackObjectKindData::Spell {
                owns_spell()
            } else {
                ability_sources_match(frame.source.object, object.source_permanent_id)
            };
            if !seen.insert(id)
                || frame.kind != expected_kind
                || frame.source.definition != definition
                || frame.ability != object.ability_index.map(|index| index as usize)
                || frame.mode != object.chosen_mode
                || !source_matches
            {
                return Err(format!(
                    "invalid continuation stack association for object {id}"
                ));
            }
            Ok(Some(slot))
        })
        .collect::<Result<_, _>>()?;
    require_complete_stack_association(seen.len(), obs.stack_objects.len(), has_spell_resolution)?;
    Ok(associations)
}

fn relation_count(frames: &[ContinuationFrame]) -> usize {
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
                + 2 * f.mana_outputs.len()
        })
        .sum()
}

fn relation_rows(
    frames: &[ContinuationFrame],
    viewer: usize,
    objects: &std::collections::HashMap<i32, i32>,
    stack: &StackAssociations,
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
        header[relation::ASKS] = i64::from(frame.asks);
        header[relation::READS_OWN_PROGRAM] = i64::from(frame.reads_own_program);
        if let Some(ability) = frame.resolution_ability {
            header[relation::RESOLUTION_DEFINITION] = i64::from(ability.definition) + 1;
            header[relation::RESOLUTION_ABILITY] = ability.ability as i64 + 1;
            header[relation::RESOLUTION_MODE] = ability.mode.map_or(0, |mode| mode as i64 + 1);
            header[relation::RESOLUTION_TRIGGERED] = i64::from(ability.triggered);
        }
        header[relation::STACK] = stack
            .frame_rows
            .get(index)
            .copied()
            .flatten()
            .map_or(0, |slot| slot as i64 + 1);
        emit(&header)?;
        let mut reference_row = |kind: i64,
                                 reference: VisibleReference,
                                 clause: usize,
                                 ordinal: usize,
                                 legal: Option<bool>,
                                 division: i32,
                                 stack: i64| {
            let mut row = header;
            row[relation::KIND] = kind;
            row[relation::STACK] = stack;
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
                target
                    .stack_object_id
                    .and_then(|id| stack.ability_rows.get(&id))
                    .map_or(0, |&slot| slot as i64 + 1),
            )?;
        }
        if let Some(target) = frame.context {
            reference_row(3, target, 0, 0, None, 0, 0)?;
        }
        if let Some(target) = frame.sacrifice {
            reference_row(4, target, 0, 0, None, 0, 0)?;
        }
        for (ordinal, reference) in frame.effect_execution_references.iter().enumerate() {
            reference_row(
                i64::from(EXECUTION_REFERENCE),
                *reference,
                0,
                ordinal,
                None,
                0,
                0,
            )?;
        }
        if let Some(definition) = frame.inherited_from {
            reference_row(7, definition, 0, 0, None, 0, 0)?;
        }
        for (ordinal, reference) in frame.remembered.iter().enumerate() {
            reference_row(8, *reference, 0, ordinal, None, 0, 0)?;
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
    use crate::state::ability::DistinctSearchEnd;
    use std::collections::HashMap;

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
            },
            resume: Some(Box::new(Decision::Payment(PaymentProgress::new(
                actor,
                CostComponent::resolving(&crate::state::ability::PaymentCost::Waterbend {
                    generic: 2,
                }),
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
            flow::{decision::ResolutionCastOffer, payment::PaymentProgress},
            state::{
                ability::LinkedGrant, game_object::PermanentId, permanent::CounterKind,
                predicate::CardPredicate,
            },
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
            object: game.state.zones.latest().next().unwrap(),
            kind: crate::state::card::EntryChoiceKind::Color,
        };
        let decisions = [
            Decision::OrderEntryChoices {
                player,
                questions: Vec::new(),
            },
            Decision::ChooseEntryValue {
                player,
                question,
                scope: crate::cards::names::NameScope { start: 0, end: 5 },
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
                if_paid: Vec::new(),
            },
            Decision::SearchNamed {
                player,
                owner: player,
                name: "Gray Ogre".into(),
                remaining: 4,
            },
            Decision::Payment(PaymentProgress::new(
                player,
                CostComponent::resolving(&crate::state::ability::PaymentCost::Waterbend {
                    generic: 1,
                }),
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
                        tap_source: true,
                        effects: vec![crate::state::ability::Effect::add_mana(
                            crate::state::mana::Mana::parse("G"),
                        )],
                        ..Default::default()
                    },
                )),
                tap_remaining: 0,
                resume: None,
            },
            Decision::ManaChoice {
                player,
                choices: vec![],
                production: ManaProduction::Output {
                    source: None,
                    tapped: None,
                },
                resume: None,
            },
            Decision::ChooseObject {
                player,
                predicate: predicate.clone(),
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
            Decision::SelectCards {
                origin: crate::flow::decision::SelectionOrigin::Other,
                player,
                from: None,
                pool: vec![],
                inspected: false,
                candidates: vec![],
                selected: vec![],
                min: 0,
                max: 1,
                effects: vec![],
                if_declined: vec![],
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
            Decision::LookAndSelect {
                to_battlefield: false,
                random_order: true,
                reveal: false,
                player,
                looked: vec![],
                predicate: predicate.clone(),
                selected: 0,
                min_select: 0,
                max_select: 1,
            },
            Decision::SearchDistinctNames {
                player,
                predicate: predicate.clone(),
                remaining: 1,
                selected: vec![],
                end: DistinctSearchEnd::OpponentSplits { picks: 1 },
            },
            Decision::DiscardFromRevealedHand {
                player,
                owner: player,
                predicate: predicate.clone(),
            },
            Decision::PartitionPiles {
                player,
                looked: vec![],
                next: 0,
                face_up: vec![],
            },
            Decision::ChoosePile {
                player,
                owner: player,
                looked: vec![],
                face_up: vec![],
            },
            Decision::OpponentSplitsRevealed {
                player,
                owner: player,
                revealed: vec![],
                remaining: 1,
            },
            Decision::CastDuringResolution {
                player,
                offer: ResolutionCastOffer::Hand {
                    predicate: predicate.clone(),
                },
                paid: false,
                spends: None,
            },
            Decision::ExileLinked {
                player,
                owner: player,
                zone: ZoneType::Graveyard,
                predicate,
                up_to: true,
                grant: LinkedGrant::FlashAnyMana,
                grantee: player,
                source: None,
            },
            Decision::Modal {
                player,
                modes: vec![],
            },
            Decision::Learn { player },
            Decision::Discard {
                player,
                remaining: 1,
            },
            Decision::KeepPermanents {
                player,
                limit: crate::flow::decision::KeepLimit::TotalCreaturePower(0),
                kept: vec![],
            },
            Decision::ChooseToExile {
                player,
                controller: player,
                predicate: CardPredicate::default(),
                chosen: vec![],
            },
            Decision::Retarget {
                player,
                object: Target::Player(player),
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
            },
        ];
        let codes: Vec<u8> = decisions.iter().map(decision_code).collect();
        assert!(codes
            .iter()
            .all(|code| (1..=MAX_DECISION_CODE).contains(code)));
        assert_eq!(codes.iter().max(), Some(&MAX_DECISION_CODE));
    }

    #[test]
    fn relation_capacity_rejects_instead_of_truncating() {
        let frames = vec![ContinuationFrame::default(); 66];
        let mut out = super::super::observation_rows::InputRows::default();
        assert!(matches!(
            write_rows(
                &frames,
                &StackAssociations::default(),
                0,
                &HashMap::new(),
                64,
                &mut out
            ),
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
                    stack_object_id: None,
                    legal_at_resolution_start: None,
                    division: 0,
                },
                ClauseTarget {
                    reference: VisibleReference {
                        player: Some(1),
                        ..VisibleReference::default()
                    },
                    clause: 1,
                    stack_object_id: None,
                    legal_at_resolution_start: None,
                    division: 0,
                },
            ],
            ..ContinuationFrame::default()
        }];
        let mut left = super::super::observation_rows::InputRows::default();
        let stack = StackAssociations::default();
        write_rows(&frames, &stack, 0, &HashMap::new(), 64, &mut left).unwrap();
        frames[0].targets.reverse();
        let mut right = super::super::observation_rows::InputRows::default();
        write_rows(&frames, &stack, 0, &HashMap::new(), 64, &mut right).unwrap();
        assert_ne!(left.rows("relations"), right.rows("relations"));
        assert_eq!(
            &left.row("relations", 0)[12..19],
            &[0., 1., 0., 0., 0., 0., 3.]
        );
        assert_eq!(left.row("relations", 0)[19], 1.);
        assert_eq!(&left.row("relations", 3)[26..28], &[1., 3.]);
        let mut empty = super::super::observation_rows::InputRows::default();
        write_rows(&[], &stack, 0, &HashMap::new(), 64, &mut empty).unwrap();
        assert_eq!(empty.count("relations"), 0);
    }
}
