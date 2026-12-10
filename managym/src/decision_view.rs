//! One viewer-safe, structured reading of the current decision, built from
//! `Game`: the board, the legal offers, and the engine holder the chooser is
//! deciding inside, as typed values. A viewer who is not choosing gets no
//! offers and none of the chooser's private facts.

use crate::{
    agent::{
        action::{ActionSpaceKind, AgentError},
        observation::{
            ActionOption, CardData, KeywordData, Observation, PermanentData, PlayerData,
            SideboardCardData, StackObjectData, TurnData, KEYWORD_COUNT,
        },
        shared_effects::SharedEffectData,
    },
    flow::{
        decision::{Decision, DecisionBranch, EffectFrame, ManaProduction, ResolutionRef},
        game::{ActivationSource, DivisionParent, Game, PendingChoice},
        payment::{CostComponent, Operation},
        trigger::{DelayedTrigger, DelayedTriggerEvent, PendingTrigger},
        turn::{PhaseKind, PlayerControl},
    },
    state::{
        ability::{
            single_mode, Actor, DelayedExpiry, DelayedFrequency, Effect, LibraryEnd, Per,
            SpellTargetFilter, TriggerCondition, TriggerSubject, TurnStep,
        },
        card::CardDefId,
        game_object::{ObjectId, PlayerId, Target},
        mana::ManaCost,
        payment::{How, Toward},
        predicate::CardPredicate,
        stack_object::{StackObject, TargetAnswers},
    },
};
use serde::{Deserialize, Serialize};

use crate::agent::{continuation::trigger_damage, observation::spell_profile_code};

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "python", pyo3::pyclass(get_all, frozen))]
#[serde(deny_unknown_fields)]
pub struct ManaOutput {
    pub mode: usize,
    pub mana: [u8; 6],
    /// Spend-restricted output by color, whatever its restriction.
    pub lesson: [u8; 6],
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

/// Everything one viewer may read about the current decision.
#[derive(Clone, Debug)]
pub struct DecisionView {
    pub board: DecisionBoard,
    pub space: ActionSpaceKind,
    /// Legal offers, aligned with `ActionSpace.actions`; empty for a viewer
    /// who is not choosing.
    pub offers: Vec<ActionOption>,
    pub focus: Vec<i32>,
    pub holder: DecisionHolder,
    pub pending: PendingPrograms,
}

/// The viewer-safe records a v11 `Observation` also carries, from one builder.
#[derive(Clone, Debug)]
pub struct DecisionBoard {
    pub decklists_closed: bool,
    pub shared_effects: Option<Vec<SharedEffectData>>,
    pub game_over: bool,
    pub won: bool,
    pub turn: TurnData,
    pub agent: PlayerData,
    pub agent_cards: Vec<CardData>,
    pub agent_sideboard: Vec<SideboardCardData>,
    pub agent_permanents: Vec<PermanentData>,
    pub opponent: PlayerData,
    pub opponent_cards: Vec<CardData>,
    pub opponent_permanents: Vec<PermanentData>,
    pub stack_objects: Vec<StackObjectData>,
}

/// What the chooser is in the middle of, mirroring the engine's own holders.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct DecisionHolder {
    pub step: HolderStep,
    /// The spell and ability programs the chooser is deciding inside,
    /// outermost first, in resolution, announcement, placement order.
    pub programs: Vec<DecisionProgram>,
    /// The decisions suspended resolutions wait on, callers first.
    pub suspended: Vec<SuspendedDecision>,
    /// Damage or counters still to divide (CR 601.2d, 602.2b).
    pub division: Option<Division>,
}

impl DecisionHolder {
    /// The innermost suspended decision that costs mana (CR 601.2g).
    pub fn payment(&self) -> Option<&SuspendedDecision> {
        self.suspended
            .iter()
            .rev()
            .find(|suspended| suspended.cost.is_some())
    }

    /// The innermost program the viewer controls; a viewer controlling
    /// another player's turn also decides inside that player's programs.
    pub fn program(&self) -> Option<&DecisionProgram> {
        self.programs
            .iter()
            .rev()
            .find(|program| program.controlled)
    }
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub enum HolderStep {
    Opening(OpeningStep),
    /// `PendingChoice`: a spell or ability is being announced or paid for.
    Announcement,
    /// `SuspendedResolution`: the resolution waits on this decision.
    Obligation(Obligation),
    /// `TriggerPlacement`: ordering waiting triggers.
    TriggerOrdering,
    /// `TriggerPlacement`: choosing for the trigger being put on the stack.
    TriggerPlacing,
    /// Priority and combat declarations; the action space says which.
    #[default]
    Open,
    /// Another player is choosing.
    Waiting,
    GameOver,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OpeningStep {
    KeepOrMulligan { mulligans: usize },
    Bottom { remaining: usize },
    Entry,
}

/// A suspended `Decision`, named after its variant.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Obligation {
    AssignCombatDamage,
    ChooseObject(ChosenObjectAction),
    /// Cards already kept on top, in selection order.
    Scry {
        kept_on_top: Vec<i32>,
    },
    Surveil,
    OrderLibrary,
    DiscardFromRevealedHand,
    ExileLinked,
    /// `SelectObjects` with an "each player chooses" walk.
    EachPlayerChooses,
    DistributeCounters,
    Payment,
    ManaUpfront,
    /// A decision whose offers say everything a reader needs so far.
    Other,
}

/// The instruction waiting for the chosen object.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ChosenObjectAction {
    Untap,
    Prepare,
    Other,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ProgramHolder {
    Spell,
    ActivatedAbility,
    TriggeredAbility,
    DelayedTrigger,
    Announcement,
    Resolution,
    PlacingTrigger,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DecisionProgram {
    pub holder: ProgramHolder,
    pub controller: PlayerId,
    /// The viewer is the program's controller.
    pub controlled: bool,
    pub source: VisibleReference,
    pub ability: Option<usize>,
    /// The definition that lent the ability.
    pub inherited_from: Option<u32>,
    pub mode: Option<usize>,
    /// Printed indices of a spell's modes, when several are chosen.
    pub chosen_modes: Vec<usize>,
    pub spell_profile: u8,
    pub kicked: bool,
    pub x: i32,
    pub active_clause: Option<usize>,
    /// Targets already chosen, or still held by the resolving instructions.
    pub targets: Vec<ClauseTarget>,
    /// The event object a trigger or its resolution refers back to.
    pub context: Option<VisibleReference>,
    /// Subjects a delayed ability retained (CR 603.7).
    pub remembered: Vec<VisibleReference>,
    /// Transform count captured for the source (CR 701.27g).
    pub source_transforms: u32,
    pub resolutions_this_turn: u32,
    pub triggering_amount: i32,
    /// Damage dealt in the event that fired a waiting trigger.
    pub trigger_damage: i32,
    /// The mana cost an announcement shows.
    pub mana: Option<AnnouncedMana>,
    /// The permanent an unfinished mana payment has reserved to sacrifice.
    pub sacrifice: Option<VisibleReference>,
    /// How many objects a cost of several beholds or taps still names.
    pub picks_owed: Option<usize>,
    /// Keywords a static grants this spell on the stack, in `Keyword::ALL`
    /// order.
    pub granted_keywords: [bool; KEYWORD_COUNT],
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AnnouncedMana {
    pub cost: ManaCost,
    /// Who is paying it; absent while the cost is only being chosen.
    pub payer: Option<PlayerId>,
}

impl DecisionProgram {
    pub(crate) fn new(holder: ProgramHolder, controller: PlayerId, viewer: PlayerId) -> Self {
        Self {
            holder,
            controller,
            controlled: controller == viewer,
            source: VisibleReference::default(),
            ability: None,
            inherited_from: None,
            mode: None,
            chosen_modes: Vec::new(),
            spell_profile: 0,
            kicked: false,
            x: 0,
            active_clause: None,
            targets: Vec::new(),
            context: None,
            remembered: Vec::new(),
            source_transforms: 0,
            resolutions_this_turn: 0,
            triggering_amount: 0,
            trigger_damage: 0,
            mana: None,
            sacrifice: None,
            picks_owed: None,
            granted_keywords: [false; KEYWORD_COUNT],
        }
    }

    /// The definition whose abilities `ability` indexes.
    pub fn ability_definition(&self) -> Option<i32> {
        self.inherited_from
            .or(self.source.definition)
            .map(|id| id as i32)
    }
}

/// What a suspended `Decision` holds beyond its offers.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SuspendedDecision {
    pub player: PlayerId,
    pub kind: Obligation,
    pub source: VisibleReference,
    pub ability: Option<usize>,
    /// The player whose cards a named search takes, or the permanent a
    /// triggered mana ability saw tapped.
    pub context: Option<VisibleReference>,
    pub can_decline: bool,
    /// Picks, cards or tap costs the decision still counts.
    pub count: Option<usize>,
    /// The mana this decision pays.
    pub cost: Option<ManaCost>,
    pub waterbend: bool,
    /// The spell or permanent being paid for, which is no follow-up play.
    pub paying_object: Option<i32>,
    /// What each offer of a mana output choice produces.
    pub mana_outputs: Vec<ManaOutput>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Division {
    pub remaining: i32,
    /// The target receiving the next share.
    pub current: Option<VisibleReference>,
    pub active_clause: usize,
    pub targets: Vec<ClauseTarget>,
}

/// What is pending besides the current holder. All of it is public except
/// `offered_triggers`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct PendingPrograms {
    /// Both seats while opening hands are unsettled.
    pub opening: Option<[OpeningSeat; 2]>,
    /// Stack entries, top first like the board's `stack_objects`.
    pub stack: Vec<DecisionProgram>,
    /// Delayed triggers waiting for their event (CR 603.7).
    pub delayed: Vec<DelayedProgram>,
    /// Turns that will be taken out of order, next first (CR 500.7).
    pub turns: Vec<ScheduledTurn>,
    /// The current additional combat, then queued ones, next first (CR 500.8).
    pub combats: Vec<ScheduledCombat>,
    /// Scheduled and active player control, in creation order.
    pub controls: Vec<PlayerControl>,
    pub delegation: Option<Delegation>,
    /// The waiting trigger each offer would place, aligned with the offers;
    /// empty when none is offered.
    pub offered_triggers: Vec<Option<OfferedTrigger>>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct OpeningSeat {
    pub mulligans: usize,
    pub status: OpeningStatus,
    /// Cards still to bottom, for the seat doing it.
    pub to_bottom: Option<usize>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OpeningStatus {
    Deciding,
    Bottoming,
    Entering,
    Kept,
    Waiting,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DelayedProgram {
    /// `context` is the watched object.
    pub program: DecisionProgram,
    pub event: WaitingEvent,
    pub frequency: DelayedFrequency,
    pub expiry: DelayedExpiry,
}

/// The event a delayed trigger waits for, as far as readers tell events apart.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WaitingEvent {
    Dies,
    DiesOrExiled,
    AnyCreatureDies,
    EndStep,
    YouCastSpell,
    Upkeep,
    YourEndStep,
    YourNextEndStep,
    TapForMana,
    /// Any other `TriggerCondition`.
    Condition,
}

impl WaitingEvent {
    pub(crate) fn of(event: &DelayedTriggerEvent) -> Self {
        match event {
            DelayedTriggerEvent::Leaves {
                or_exiled: false, ..
            } => Self::Dies,
            DelayedTriggerEvent::Leaves {
                or_exiled: true, ..
            } => Self::DiesOrExiled,
            DelayedTriggerEvent::Whenever(condition) => Self::watching(condition),
            DelayedTriggerEvent::OnTurn { condition, .. } => match Self::watching(condition) {
                Self::YourEndStep => Self::YourNextEndStep,
                event => event,
            },
        }
    }

    /// The watchers that cards print most are told apart.
    fn watching(condition: &TriggerCondition) -> Self {
        if condition.mana_tap().is_some() {
            return Self::TapForMana;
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
            } if whose.is_any() && **predicate == CardPredicate::creature() => {
                Self::AnyCreatureDies
            }
            TriggerCondition::BeginningOf {
                step: TurnStep::End,
                whose,
                attached_controller: false,
            } => match whose {
                Actor::You => Self::YourEndStep,
                _ => Self::EndStep,
            },
            TriggerCondition::BeginningOf {
                step: TurnStep::Upkeep,
                whose: Actor::AnyPlayer,
                attached_controller: false,
            } => Self::Upkeep,
            TriggerCondition::Casts {
                who: Actor::You,
                nth: None,
                targets: SpellTargetFilter::Any,
                owner: Actor::AnyPlayer,
                cast_from: None,
                cast_outside_hand: false,
                not_owned_by_caster: false,
                ..
            } => Self::YouCastSpell,
            _ => Self::Condition,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ScheduledTurn {
    pub player: PlayerId,
    /// What the turn's creator arranged for that turn alone.
    pub during: Vec<Effect>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ScheduledCombat {
    /// Zero is the current combat.
    pub ordinal: usize,
    pub followed_by_main: bool,
    /// Consecutive combats after a main phase.
    pub after_main: bool,
    /// Only matching creatures can attack during it.
    pub attackers: Option<CardPredicate>,
}

/// One player is choosing for another.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Delegation {
    pub chooser: PlayerId,
    pub player: PlayerId,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct OfferedTrigger {
    pub definition: Option<i32>,
    pub ability: usize,
    pub x: i32,
}

impl Game {
    /// The decision as `viewer` may read it. Builds no v11 continuation
    /// frames, event history or decision memory, and no display strings
    /// beyond the board records'.
    pub fn try_decision_view(&self, viewer: PlayerId) -> Result<DecisionView, AgentError> {
        if viewer.0 >= self.state.players.len() {
            return Err(AgentError("viewer must name a player".into()));
        }
        let board = Observation::try_board(self, viewer)?;
        let (holder, pending) = self.try_decision_holder(viewer)?;
        let space = board.action_space;
        Ok(DecisionView {
            board: DecisionBoard {
                decklists_closed: board.decklists_closed,
                shared_effects: board.shared_effects,
                game_over: board.game_over,
                won: board.won,
                turn: board.turn,
                agent: board.agent,
                agent_cards: board.agent_cards,
                agent_sideboard: board.agent_sideboard,
                agent_permanents: board.agent_permanents,
                opponent: board.opponent,
                opponent_cards: board.opponent_cards,
                opponent_permanents: board.opponent_permanents,
                stack_objects: board.stack_objects,
            },
            space: space.action_space_type,
            offers: space.actions,
            focus: space.focus,
            holder,
            pending,
        })
    }

    pub(crate) fn try_decision_holder(
        &self,
        viewer: PlayerId,
    ) -> Result<(DecisionHolder, PendingPrograms), AgentError> {
        let mut holder = DecisionHolder::default();
        let mut pending = self.pending_programs(viewer);
        let chooser = self.action_space().and_then(|space| space.player);
        let choosing = chooser == Some(viewer) && !self.is_game_over();
        if choosing {
            self.read_chooser(viewer, &mut holder)?;
            pending.offered_triggers = self.offered_triggers(viewer);
        } else {
            holder.step = if self.is_game_over() {
                HolderStep::GameOver
            } else {
                HolderStep::Waiting
            };
        }
        // Opening hands are public and take precedence over the chooser's step.
        if let Some(opening) = self.state.opening() {
            if let Some(step) = opening.step(viewer.0) {
                holder.step = HolderStep::Opening(step);
            }
        }
        Ok((holder, pending))
    }

    /// Fill the chooser's private reading, outermost holder first so the
    /// innermost one wins.
    fn read_chooser(
        &self,
        viewer: PlayerId,
        holder: &mut DecisionHolder,
    ) -> Result<(), AgentError> {
        // The source of the previous suspended part, which a payment with no
        // source of its own is paying for.
        let mut parent_source = None;
        let caller = self.state.cast_caller.as_deref();
        let caller_step = caller
            .and_then(|suspended| {
                let mut step = None;
                for part in suspended.continuation() {
                    parent_source = self.read_suspended(part, viewer, holder, parent_source);
                    if let ResolutionRef::Decision(decision) = part {
                        step = Some(HolderStep::Obligation(self.obligation(decision, viewer)));
                    }
                }
                step
            })
            .unwrap_or_default();
        holder.step = caller_step;

        if let Some(choice) = &self.pending_choice {
            holder.step = HolderStep::Announcement;
            let program = self.announced_program(choice, viewer)?;
            parent_source = program.source.object;
            holder.programs.push(program);
            holder.division = self.division(choice, viewer);
        }

        if let Some(suspended) = &self.state.suspended_decision {
            for part in suspended.continuation() {
                parent_source = self.read_suspended(part, viewer, holder, parent_source);
                if let ResolutionRef::Decision(decision) = part {
                    holder.step = HolderStep::Obligation(self.obligation(decision, viewer));
                }
            }
        }

        if let Some(placement) = &self.state.trigger_placement {
            holder.step = HolderStep::TriggerOrdering;
            let placing = self.viewer_pending_triggers(viewer).find(|trigger| {
                placement
                    .placing
                    .as_ref()
                    .is_some_and(|placing| placing.id == trigger.id)
            });
            if let Some(trigger) = placing {
                holder.step = HolderStep::TriggerPlacing;
                holder.programs.push(self.trigger_program(trigger, viewer));
            }
        }
        Ok(())
    }

    /// Read one suspended part; returns its source object.
    fn read_suspended(
        &self,
        part: ResolutionRef<'_>,
        viewer: PlayerId,
        holder: &mut DecisionHolder,
        parent_source: Option<i32>,
    ) -> Option<i32> {
        match part {
            ResolutionRef::Frame(effect) => {
                let program = self.effect_program(effect, viewer);
                let source = program.source.object;
                holder.programs.push(program);
                source
            }
            ResolutionRef::Decision(decision) => {
                let mut suspended = self.suspended_decision(decision, viewer);
                // Only a cost paid on entry or activation names what it pays for.
                let source = match decision {
                    Decision::ManaUpfront { .. } | Decision::Behold(_) => suspended.source.object,
                    _ => None,
                };
                suspended.paying_object = source.or(parent_source);
                holder.suspended.push(suspended);
                source
            }
        }
    }

    /// One suspended decision's own facts, without what encloses it.
    pub(crate) fn suspended_decision(
        &self,
        decision: &Decision,
        viewer: PlayerId,
    ) -> SuspendedDecision {
        let mut suspended = SuspendedDecision {
            player: decision.player(),
            kind: self.obligation(decision, viewer),
            source: VisibleReference::default(),
            ability: None,
            context: None,
            can_decline: false,
            count: None,
            cost: None,
            waterbend: false,
            paying_object: None,
            mana_outputs: Vec::new(),
        };
        match decision {
            Decision::ChoosePaymentX { .. }
            | Decision::Proliferate { .. }
            | Decision::EachPlayerMay { .. } => suspended.can_decline = true,
            Decision::SearchNamed {
                owner,
                name,
                remaining,
                any_number,
                ..
            } => {
                suspended.can_decline =
                    self.can_stop_named_search(*owner, name.as_deref(), *remaining, *any_number);
                suspended.count = *remaining;
                suspended.context = Some(self.target_reference(Target::Player(*owner), viewer));
            }
            Decision::Behold(progress) => {
                suspended.source = progress
                    .entry
                    .map(|object| self.object_reference(object, viewer))
                    .unwrap_or_default();
                suspended.can_decline = progress.can_decline();
            }
            Decision::Payment(progress) => {
                if let Some(CostComponent::Mana { cost, .. }) = progress.current() {
                    suspended.cost = Some(cost.clone());
                }
                suspended.waterbend = progress.waterbends();
                suspended.can_decline = progress.can_decline();
            }
            Decision::ManaUpfront {
                permanent,
                ability_index,
                activation,
                tap_remaining,
                sacrifice_remaining,
                ..
            } => {
                suspended.source = self.target_reference(Target::Permanent(*permanent), viewer);
                suspended.ability = Some(*ability_index);
                // Taps are chosen before sacrifices; the count is the current one.
                let remaining = if *tap_remaining > 0 {
                    *tap_remaining
                } else {
                    *sacrifice_remaining
                };
                suspended.count = (remaining > 0).then_some(remaining);
                suspended.cost = Some(activation.mana_cost.clone());
            }
            Decision::ManaSpend { player, cost, .. } => {
                suspended.player = *player;
                suspended.cost = Some(cost.clone());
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
                            suspended.source = self.visible_reference(*source, viewer);
                        }
                    }
                    ManaProduction::Bonus { source, tapped, .. } => {
                        suspended.source = self.visible_reference(*source, viewer);
                        suspended.context = Some(self.visible_reference(*tapped, viewer));
                    }
                }
                suspended.mana_outputs = choices
                    .iter()
                    .enumerate()
                    .map(|(mode, output)| ManaOutput {
                        mode,
                        mana: output.unrestricted_colors(),
                        lesson: output.restricted_colors(),
                    })
                    .collect();
            }
            // The order's first `next` choices have been committed.
            Decision::OrderLibrary {
                next,
                end: LibraryEnd::Top,
                ..
            } => suspended.count = Some(*next),
            Decision::SelectObjects {
                selected,
                min,
                max,
                may,
                ..
            } => {
                suspended.can_decline = selected.len() >= *min || (*may && selected.is_empty());
                suspended.count = Some(max.saturating_sub(selected.len()));
            }
            Decision::Discard {
                remaining,
                selected,
                ..
            } if *remaining > 1 || !selected.is_empty() => suspended.count = Some(*remaining),
            Decision::ChooseObject { optional, .. } => suspended.can_decline = *optional,
            _ => {}
        }
        suspended
    }

    /// Everything pending besides the chooser's holder, without the
    /// chooser's offered triggers.
    pub(crate) fn pending_programs(&self, viewer: PlayerId) -> PendingPrograms {
        PendingPrograms {
            opening: self
                .state
                .opening()
                .map(|opening| [0, 1].map(|seat| opening.seat(seat))),
            stack: self
                .state
                .stack_objects
                .iter()
                .rev()
                .map(|object| self.stack_program(object, viewer))
                .collect(),
            delayed: self
                .state
                .delayed_triggers
                .iter()
                .map(|trigger| self.delayed_program(trigger, viewer))
                .collect(),
            turns: self.scheduled_turns(),
            combats: self.scheduled_combats(),
            controls: self.state.turn.player_controls.iter().cloned().collect(),
            delegation: self.delegation(),
            offered_triggers: Vec::new(),
        }
    }

    fn stack_program(&self, object: &StackObject, viewer: PlayerId) -> DecisionProgram {
        let holder = match object {
            StackObject::Spell(_) => ProgramHolder::Spell,
            StackObject::ActivatedAbility(_) => ProgramHolder::ActivatedAbility,
            StackObject::TriggeredAbility(_) => ProgramHolder::TriggeredAbility,
        };
        let mut program = DecisionProgram::new(holder, object.controller(), viewer);
        program.ability = object.ability_index();
        program.kicked = object.kicked();
        program.x = object.x();
        match object {
            StackObject::Spell(spell) => {
                program.source = self.object_reference(spell.object, viewer);
                program.mode = single_mode(&spell.chosen_modes);
                if spell.chosen_modes.len() > 1 {
                    program.chosen_modes.clone_from(&spell.chosen_modes);
                }
                program.granted_keywords = KeywordData::from_keywords(
                    &self.spell_keywords(spell.object, spell.controller),
                )
                .flags();
            }
            StackObject::ActivatedAbility(ability) => {
                program.source = self.visible_reference(ability.source_object(), viewer);
                program.inherited_from = ability.inherited_from.map(|id| id.0);
                program.source_transforms = ability.source_transforms;
            }
            StackObject::TriggeredAbility(ability) => {
                program.mode = single_mode(&ability.chosen_modes);
                program.triggering_amount = ability.triggering_amount;
                program.trigger_damage = trigger_damage(
                    crate::flow::resolution::stacked_trigger_rule(ability).event,
                    ability.triggering_amount,
                );
                program.inherited_from = ability.inherited_from.map(|id| id.0);
                program.source_transforms = ability.source_transforms;
                program.source = ability
                    .source_ref()
                    .map(|r| self.visible_reference(r, viewer))
                    .unwrap_or_default();
                program.remembered = self.remembered_references(&ability.remembered, viewer);
                program.context = ability.context.map(|t| self.target_reference(t, viewer));
            }
        }
        // Stack definitions remain public after the original source departs;
        // a face-down source's ability records none (CR 708.2).
        if let Some(definition) = object.source_definition_id().and_then(|id| id.catalog_id()) {
            program.source.definition = Some(definition.0);
        }
        program.targets = self.clause_targets(
            object.targets(),
            object.target_req_indices(),
            object.target_divisions(),
            viewer,
        );
        program
    }

    /// A waiting delayed trigger is public: its source, controller, event,
    /// watched object, remembered subjects and how long it lasts.
    fn delayed_program(&self, trigger: &DelayedTrigger, viewer: PlayerId) -> DelayedProgram {
        let mut program =
            DecisionProgram::new(ProgramHolder::DelayedTrigger, trigger.controller, viewer);
        program.source = trigger
            .source_ref()
            .map(|r| self.visible_reference(r, viewer))
            .unwrap_or_default();
        program.source.definition = program.source.definition.or_else(|| {
            self.observed_source_definition(trigger.source_object())
                .map(|definition| definition.0)
        });
        if let DelayedTriggerEvent::Leaves { watched, .. } = &trigger.event {
            program.context = Some(self.visible_reference(*watched, viewer));
        }
        program.remembered = self.remembered_references(&trigger.remembered, viewer);
        program.x = trigger.x;
        DelayedProgram {
            program,
            event: WaitingEvent::of(&trigger.event),
            frequency: trigger.frequency,
            expiry: trigger.expiry,
        }
    }

    /// Queued extra turns, newest first, then the turn order's resume point.
    fn scheduled_turns(&self) -> Vec<ScheduledTurn> {
        let turn = &self.state.turn;
        turn.extra_turns
            .iter()
            .rev()
            .map(|extra| ScheduledTurn {
                player: extra.player,
                during: extra.during.clone(),
            })
            .chain(turn.resume_with.map(|player| ScheduledTurn {
                player,
                during: Vec::new(),
            }))
            .collect()
    }

    fn scheduled_combats(&self) -> Vec<ScheduledCombat> {
        let turn = &self.state.turn;
        // Consecutive combats after a main phase resume the turn elsewhere
        // than the next main phase.
        let consecutive = turn.current_phase_kind() == PhaseKind::Combat
            && !turn.combat_followed_by_main
            && turn.extra_main_resume.is_some();
        let current = (turn.combat_attackers.is_some()
            || turn.combat_followed_by_main
            || consecutive)
            .then(|| ScheduledCombat {
                ordinal: 0,
                followed_by_main: turn.combat_followed_by_main,
                after_main: consecutive,
                attackers: turn.combat_attackers.as_deref().cloned(),
            });
        let queued = turn
            .additional_combats
            .iter()
            .rev()
            .enumerate()
            .map(|(index, combat)| ScheduledCombat {
                ordinal: index + 1,
                followed_by_main: combat.followed_by_main,
                after_main: combat.after_main,
                attackers: combat.attackers.clone(),
            });
        current.into_iter().chain(queued).collect()
    }

    fn delegation(&self) -> Option<Delegation> {
        if self.is_game_over() {
            return None;
        }
        let space = self.action_space()?;
        let chooser = space.player?;
        let player = space.actions.first()?.player();
        (player != chooser).then_some(Delegation { chooser, player })
    }

    pub(crate) fn effect_program(&self, effect: &EffectFrame, viewer: PlayerId) -> DecisionProgram {
        let mut program =
            DecisionProgram::new(ProgramHolder::Resolution, effect.controller, viewer);
        program.source = self.effect_source_reference(effect, viewer);
        program.ability = effect
            .inherited_from
            .and(effect.ability_key)
            .map(|key| key.slot.index());
        program.inherited_from = effect.inherited_from.map(|id| id.0);
        program.kicked = effect.kicked;
        program.x = effect.x;
        program.source_transforms = effect.source_transforms;
        program.resolutions_this_turn = effect.resolutions_this_turn;
        program.triggering_amount = effect.triggering_amount;
        program.active_clause = Some(effect.active_requirement);
        program.targets = effect
            .targets
            .iter()
            .map(|slot| ClauseTarget {
                reference: self.target_reference(slot.target, viewer),
                clause: slot.requirement,
                legal_at_resolution_start: Some(slot.legal),
                division: slot.division,
            })
            .collect();
        program.remembered = self.remembered_references(&effect.remembered, viewer);
        program.context = effect.context.map(|t| self.target_reference(t, viewer));
        program
    }

    /// A trigger waiting to be put on the stack.
    pub(crate) fn trigger_program(
        &self,
        trigger: &PendingTrigger,
        viewer: PlayerId,
    ) -> DecisionProgram {
        let mut program =
            DecisionProgram::new(ProgramHolder::PlacingTrigger, trigger.controller, viewer);
        program.source = trigger
            .source_ref()
            .map(|r| self.visible_reference(r, viewer))
            .unwrap_or_default();
        program.source.definition = self
            .pending_trigger_definition(trigger)
            .catalog_id()
            .map(|id| id.0);
        program.ability = Some(trigger.ability_index);
        program.inherited_from = trigger.inherited_from.map(|id| id.0);
        program.kicked = trigger.kicked;
        program.x = trigger.x;
        program.mode = trigger.final_modes().and_then(single_mode);
        program.triggering_amount = trigger.triggering_amount;
        program.trigger_damage = self.pending_trigger_rule(trigger).map_or(0, |rule| {
            trigger_damage(rule.event, trigger.triggering_amount)
        });
        program.source_transforms = trigger.source_lki.as_ref().map_or(0, |lki| lki.transforms);
        program.active_clause = Some(trigger.targets.clause);
        program.targets = self.clause_targets(
            &trigger.targets.answers.chosen,
            &trigger.targets.answers.clauses,
            &[],
            viewer,
        );
        program.remembered = self.remembered_references(&trigger.remembered, viewer);
        program.context = trigger.context.map(|t| self.target_reference(t, viewer));
        program
    }

    fn obligation(&self, decision: &Decision, viewer: PlayerId) -> Obligation {
        match decision {
            Decision::AssignCombatDamage { .. } => Obligation::AssignCombatDamage,
            Decision::ChooseObject { .. } => {
                let chosen = decision
                    .instructions()
                    .into_iter()
                    .find(|(branch, _)| matches!(branch, DecisionBranch::Chosen))
                    .and_then(|(_, effects)| effects.first());
                Obligation::ChooseObject(match chosen {
                    Some(Effect::Untap { .. }) => ChosenObjectAction::Untap,
                    Some(Effect::Prepare { .. }) => ChosenObjectAction::Prepare,
                    _ => ChosenObjectAction::Other,
                })
            }
            Decision::Scry { top, .. } => Obligation::Scry {
                kept_on_top: top
                    .iter()
                    .filter_map(|&object| self.visible_reference(object, viewer).object)
                    .collect(),
            },
            Decision::Surveil { .. } => Obligation::Surveil,
            Decision::OrderLibrary { .. } => Obligation::OrderLibrary,
            Decision::DiscardFromRevealedHand { .. } => Obligation::DiscardFromRevealedHand,
            Decision::ExileLinked { .. } => Obligation::ExileLinked,
            Decision::SelectObjects { walk: Some(_), .. } => Obligation::EachPlayerChooses,
            Decision::DistributeCounters { .. } => Obligation::DistributeCounters,
            Decision::Payment(_) => Obligation::Payment,
            Decision::ManaUpfront { .. } => Obligation::ManaUpfront,
            _ => Obligation::Other,
        }
    }

    pub(crate) fn announced_program(
        &self,
        choice: &PendingChoice,
        viewer: PlayerId,
    ) -> Result<DecisionProgram, AgentError> {
        let controller = self
            .action_space()
            .and_then(|space| space.actions.first())
            .ok_or_else(|| AgentError("announcement has no offers".into()))?
            .player();
        let mut program = DecisionProgram::new(ProgramHolder::Announcement, controller, viewer);
        match choice {
            PendingChoice::Pay { player, payment } => {
                match &payment.operation {
                    Operation::Spell { object, .. } => {
                        self.read_spell(*object, viewer, &mut program)?;
                    }
                    Operation::Activation {
                        source,
                        ability_index,
                        answers,
                        x,
                        ..
                    } => {
                        program.targets = self.answered_targets(answers, viewer);
                        program.source = self.activation_source(*source, viewer);
                        program.ability = Some(*ability_index);
                        program.x = *x;
                    }
                }
                match payment.owed.first() {
                    Some(CostComponent::Mana { .. } | CostComponent::TapPays { .. }) => {
                        program.mana = Some(AnnouncedMana {
                            cost: payment.mana().0.clone(),
                            payer: Some(*player),
                        });
                        program.sacrifice = payment
                            .receipt
                            .paid_as(How::Sacrificed)
                            .find_map(|object| self.state.permanent_of(object))
                            .map(|id| self.target_reference(Target::Permanent(id), viewer));
                    }
                    // Several beholds or taps show how many picks are owed.
                    Some(CostComponent::Behold { remaining, .. }) if *remaining > 1 => {
                        program.picks_owed = Some(usize::from(*remaining));
                    }
                    Some(CostComponent::Tap(cost, _))
                        if cost.count
                            + payment
                                .receipt
                                .contributed(How::Tapped, Toward::Printed)
                                .count()
                            > 1 =>
                    {
                        program.picks_owed = Some(cost.count);
                    }
                    _ => {}
                }
            }
            PendingChoice::ChooseTargets { targeting, .. } => {
                program.active_clause = Some(targeting.targets.clause);
                self.read_spell(targeting.object, viewer, &mut program)?;
            }
            PendingChoice::DivideAmount { parent, .. } => match parent.as_ref() {
                DivisionParent::Spell(targeting) => {
                    program.active_clause = Some(targeting.targets.clause);
                    self.read_spell(targeting.object, viewer, &mut program)?;
                }
                DivisionParent::Activation(targeting) => {
                    self.read_activation(targeting, viewer, &mut program);
                }
                // The placing trigger holds the clauses; the division the shares.
                DivisionParent::Trigger { targets, .. } => {
                    let clauses = self
                        .state
                        .trigger_placement
                        .as_ref()
                        .and_then(|placement| placement.placing.as_ref())
                        .map_or(&[][..], |trigger| &trigger.targets.answers.clauses);
                    program.targets = self.clause_targets(
                        &targets.answers.chosen,
                        clauses,
                        &targets.answers.divisions,
                        viewer,
                    );
                }
            },
            PendingChoice::SpellMode { object, .. } => {
                self.read_spell(*object, viewer, &mut program)?;
            }
            PendingChoice::AnnounceHybrid {
                player,
                object,
                cast,
            } => {
                program.source = self.object_reference(*object, viewer);
                program.kicked = cast.kicked;
                program.spell_profile = spell_profile_code(cast.profile);
                program.x = i32::from(cast.x);
                program.mode = Some(cast.hybrid.unwrap_or_default().count());
                program.mana = self
                    .spell_cost_after_hybrid_choices(*player, *object, *cast)
                    .map(|(cost, _)| AnnouncedMana { cost, payer: None });
            }
            PendingChoice::AdditionalCost { object, cast, .. }
            | PendingChoice::FreeCastChoice { object, cast, .. }
            | PendingChoice::CastCostChoice { object, cast, .. }
            | PendingChoice::AnnounceX { object, cast, .. } => {
                program.source = self.object_reference(*object, viewer);
                program.spell_profile = spell_profile_code(cast.profile);
            }
            PendingChoice::ActivatedTarget(targeting) => {
                self.read_activation(targeting, viewer, &mut program);
            }
            PendingChoice::ActivationX {
                source,
                ability_index,
                ..
            } => {
                program.source = self.activation_source(*source, viewer);
                program.ability = Some(*ability_index);
            }
        }
        Ok(program)
    }

    pub(crate) fn effect_source_reference(
        &self,
        effect: &EffectFrame,
        viewer: PlayerId,
    ) -> VisibleReference {
        effect
            .source_ref()
            .map(|r| self.visible_reference(r, viewer))
            .unwrap_or_else(|| {
                effect
                    .source()
                    .map(|object| self.object_reference(object, viewer))
                    .unwrap_or_default()
            })
    }

    fn read_spell(
        &self,
        object: ObjectId,
        viewer: PlayerId,
        program: &mut DecisionProgram,
    ) -> Result<(), AgentError> {
        let spell = self.announced_spell(object)?;
        program.source = self.object_reference(object, viewer);
        program.kicked = spell.kicked;
        program.spell_profile = spell_profile_code(spell.profile);
        program.x = i32::from(spell.x);
        program.mode = single_mode(&spell.chosen_modes);
        program.targets = self.answered_targets(&spell.answers, viewer);
        if spell.chosen_modes.len() > 1 {
            program.chosen_modes.clone_from(&spell.chosen_modes);
        }
        Ok(())
    }

    fn read_activation(
        &self,
        targeting: &crate::flow::game::ActivatedTargeting,
        viewer: PlayerId,
        program: &mut DecisionProgram,
    ) {
        program.source = self.activation_source(targeting.source, viewer);
        program.x = targeting.x;
        program.ability = Some(targeting.ability_index);
        program.active_clause = Some(targeting.targets.clause);
        program.targets = self.answered_targets(&targeting.targets.answers, viewer);
    }

    fn activation_source(&self, source: ActivationSource, viewer: PlayerId) -> VisibleReference {
        match source {
            ActivationSource::Permanent(permanent) => {
                self.target_reference(Target::Permanent(permanent), viewer)
            }
            ActivationSource::Card(card) => {
                self.object_reference(self.state.object_of(card), viewer)
            }
        }
    }

    fn division(&self, choice: &PendingChoice, viewer: PlayerId) -> Option<Division> {
        let PendingChoice::DivideAmount {
            slots,
            next,
            remaining,
            parent,
            ..
        } = choice
        else {
            return None;
        };
        if *remaining <= 0 {
            return None;
        }
        let (answers, clauses, active_clause) = match parent.as_ref() {
            DivisionParent::Spell(targeting) => {
                let answers = &self.announced_spell(targeting.object).ok()?.answers;
                (answers, &answers.clauses, targeting.targets.clause)
            }
            DivisionParent::Activation(targeting) => (
                &targeting.targets.answers,
                &targeting.targets.answers.clauses,
                targeting.targets.clause,
            ),
            // The placing trigger holds the clauses; the division holds the shares.
            DivisionParent::Trigger { targets, .. } => (
                &targets.answers,
                &self
                    .state
                    .trigger_placement
                    .as_ref()?
                    .placing
                    .as_ref()?
                    .targets
                    .answers
                    .clauses,
                0,
            ),
        };
        Some(Division {
            remaining: *remaining,
            current: parent
                .chosen()
                .get(slots[*next])
                .map(|target| self.target_reference(*target, viewer)),
            active_clause,
            targets: self.clause_targets(&answers.chosen, clauses, &answers.divisions, viewer),
        })
    }

    fn answered_targets(&self, answers: &TargetAnswers, viewer: PlayerId) -> Vec<ClauseTarget> {
        self.clause_targets(
            &answers.chosen,
            &answers.clauses,
            &answers.divisions,
            viewer,
        )
    }

    pub(crate) fn clause_targets(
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

    fn offered_triggers(&self, viewer: PlayerId) -> Vec<Option<OfferedTrigger>> {
        use crate::agent::action::Action;
        let (Some(space), Some(placement)) = (self.action_space(), &self.state.trigger_placement)
        else {
            return Vec::new();
        };
        if !space
            .actions
            .iter()
            .any(|action| matches!(action, Action::ChooseTrigger { .. }))
        {
            return Vec::new();
        }
        space
            .actions
            .iter()
            .map(|action| {
                let Action::ChooseTrigger { trigger_id, player } = action else {
                    return None;
                };
                if *player != viewer {
                    return None;
                }
                let trigger = placement.remaining.iter().find(|t| {
                    t.id == *trigger_id && self.decision_controller(t.controller) == viewer
                })?;
                Some(OfferedTrigger {
                    definition: trigger
                        .inherited_from
                        .map(|id| id.0)
                        .or_else(|| {
                            self.pending_trigger_definition(trigger)
                                .catalog_id()
                                .map(|id| id.0)
                        })
                        .map(|id| id as i32),
                    ability: trigger.ability_index,
                    x: trigger.x,
                })
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::agent::{env::Env, player_policy::PlayerPolicy};

    #[test]
    fn decision_view_gives_only_the_chooser_offers_and_private_facts() {
        let setup = crate::cards::setups::authored_setup("elemental-world-v2").unwrap();
        let players = ["elemental_ur", "elemental_gw"]
            .map(|key| setup.player_config(key, key).unwrap())
            .to_vec();
        let mut env = Env::new(213, true, false)
            .with_player_policies([PlayerPolicy::Heuristic { max_actions: None }; 2]);
        env.reset(players).unwrap();
        let mut programs = 0;
        for _ in 0..256 {
            let chooser = env.current_agent_index().unwrap();
            let own = env.decision_view(chooser).unwrap();
            let other = env.decision_view(1 - chooser).unwrap();
            assert!(!own.offers.is_empty());
            programs += usize::from(own.holder.program().is_some());
            assert!(other.offers.is_empty() && other.focus.is_empty());
            assert_eq!(other.holder.programs, []);
            assert_eq!(other.holder.suspended, []);
            assert_eq!(other.holder.division, None);
            assert!(other.pending.offered_triggers.is_empty());
            assert!(matches!(
                other.holder.step,
                HolderStep::Waiting | HolderStep::Opening(_)
            ));
            if env.step(-1).unwrap().2 {
                break;
            }
        }
        assert!(programs > 0, "the game announced or resolved something");
        assert!(env.decision_view(2).is_err());
    }
}
