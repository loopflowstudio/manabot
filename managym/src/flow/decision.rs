// decision.rs
// Mid-resolution decisions: a resolving spell or ability can suspend, surface
// a choice to a specific player as an ActionSpace, and resume when the choice
// action arrives. The suspended state (remaining effects + the pending
// decision) lives on GameState so clones/forks carry it.

use crate::state::card::SpellProfile;
#[cfg(test)]
use crate::state::player::ManaFloats;
use managym_state::walk::{Visitor, Walk};
use std::{
    collections::VecDeque,
    sync::{Arc, OnceLock},
};

use rand::seq::SliceRandom;

use crate::cards::names::NameOption;
use crate::state::binding::{ObjectBinding, ZoneSelection};

use crate::{
    agent::{
        action::{Action, ActionSpace, ActionSpaceKind, AgentError},
        effect_execution::EncodedCharacteristics,
    },
    flow::{
        event::GameEvent,
        game::{CastChoices, Game},
        identity::LatestAppearance,
        knowledge::Announcement,
        payment::{CostComponent, LifeCost, LifePayment, Payment, PaymentProgress},
        proposed_event::{
            BatchProgress, DiscardCause, EntryFace, EventBatch, EventBinding, EventResult,
            LibraryDeparture, ProposedEvent, ReplacementCandidate, ZoneEntry,
        },
        retarget::Retargeted,
        sba::SbaProgress,
        statics::Asker,
    },
    state::{
        ability::{
            Actor, Condition, Effect, LibraryEnd, LinkedAbilitySource, ObjectClause,
            ObjectProperty, ObjectSelector, PlayerSelector, PropertyValue,
        },
        card::{ActivatedAbilityDefinition, SacrificeCost, TapCost},
        effect::{Affected, CopyException},
        game_object::{AbilitySource, CardId, ObjectId, PermanentId, PlayerId, PublicId, Target},
        knowledge::LibraryKnowledge,
        mana::ManaCost,
        payment::{How, PaymentReceipt, Toward},
        permanent::{CounterKind, SpellEntry, ValueChoice},
        permission::{LeaveStack, PlayCost, PlayDuration, PlayTerms},
        predicate::CardPredicate,
        zone::ZoneType,
    },
};

/// The priced cost and rules text of an announced mana activation. Paying
/// its fee can change the source's live abilities, so the decision owns both.
#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize)]
pub struct ManaUpfrontActivation {
    pub(crate) mana_cost: ManaCost,
    pub(crate) tap_cost: Option<TapCost>,
    pub(crate) tap_source: bool,
    pub(crate) remove_counters: Option<(CounterKind, u16)>,
    pub(crate) add_counters: Option<(CounterKind, u16)>,
    #[serde(flatten)]
    pub(crate) life: LifeCost,
    pub(crate) source_departure: Option<How>,
    /// "Sacrifice [another] [predicate]": permanents chosen before the fee
    /// and sacrificed with the other costs (CR 601.2h, 605.3b).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) sacrifice: Option<SacrificeCost>,
    /// Cards of the controller's graveyard exiled with the other costs.
    #[serde(skip_serializing_if = "crate::state::is_zero")]
    pub(crate) graveyard_exile: u8,
    /// The permanents chosen for counted taps and sacrifices, owed until completion.
    #[serde(skip_serializing_if = "PaymentReceipt::is_empty")]
    pub(crate) chosen: PaymentReceipt,
    pub(crate) output: Effect,
    pub(crate) suffix: Vec<Effect>,
}

impl ManaUpfrontActivation {
    pub(crate) fn new(mana_cost: ManaCost, raw: &ActivatedAbilityDefinition) -> Self {
        let (output, suffix) = raw.mana_parts().expect("announced mana ability");
        Self {
            mana_cost,
            tap_cost: raw.tap_cost().cloned(),
            tap_source: raw.taps_source(),
            remove_counters: raw.remove_counters(),
            add_counters: raw.add_counters(),
            life: raw.life_cost().into(),
            source_departure: raw.source_departure(),
            sacrifice: raw.sacrifice().cloned(),
            graveyard_exile: raw.mana_graveyard_exile().unwrap_or(0),
            chosen: PaymentReceipt::default(),
            output: output.clone(),
            suffix: suffix.to_vec(),
        }
    }

    /// The permanents chosen to be sacrificed, in choice order.
    pub(crate) fn sacrificed(&self) -> impl Iterator<Item = ObjectId> + '_ {
        self.chosen.paid_as(How::Sacrificed)
    }

    pub(super) fn substitute_life(&mut self, payment: LifePayment) {
        self.mana_cost = payment.pip.remaining(&self.mana_cost);
        self.life = self.life.substitute(payment);
    }
}

/// The announced mana output after the fee, tap and life costs have committed.
/// The event frame still owes counters or a sacrifice before reading the board.
#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize)]
pub struct PendingManaOutput {
    pub(crate) player: PlayerId,
    #[serde(serialize_with = "crate::state::game_object::exact")]
    pub(crate) source: Option<ObjectId>,
    pub(crate) tapped: Option<TappedForMana>,
    pub(crate) chosen: Option<Arc<ValueChoice>>,
    pub(crate) output: Effect,
    pub(crate) suffix: Vec<Effect>,
    pub(crate) caller: EffectFrame,
    pub(crate) resume: Option<Box<Decision>>,
}

/// The caller awaiting a frame's completion. A child owns exactly one return
/// destination; unfinished effects never grant priority or expose a saved
/// decision. Spells and abilities leave the stack as their final step
/// (CR 608.2m/n).
#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize)]
pub enum FrameCompletion {
    /// A root frame with no stack object restarts the priority round.
    Priority,
    /// Remove the resolving ability and restart the priority round.
    Ability(PublicId),
    /// The committed manifest payment reveals this exact appearance when paid.
    TurnFaceUp(#[serde(serialize_with = "crate::state::game_object::exact")] ObjectId),
    /// A turn action or rule batch returns to the existing tick/priority state.
    Continue,
    /// A land play finishes after its entry choices and move commit (CR 116.2a).
    PlayLand {
        card: CardId,
        from: Option<ZoneType>,
    },
    StateBased {
        next: Box<FrameCompletion>,
    },
    /// After stack exile, finish state-based actions before starting cleanup.
    EndTurn,
    /// Resume the announced payment once its chosen discards, sacrifices
    /// and graveyard exiles have happened (CR 601.2h), delving `delve`'s
    /// card from where they put it.
    CostStep {
        payment: Box<Payment>,
        #[serde(
            skip_serializing_if = "Option::is_none",
            serialize_with = "crate::state::game_object::exact"
        )]
        delve: Option<ObjectId>,
    },
    /// A discard paid during resolution belongs to this saved caller.
    DiscardDuringResolution(Box<SuspendedResolution>),
    /// The spell's whole cost is paid; `payment.receipt` is what it actually
    /// took (CR 601.2h).
    Paid {
        player: PlayerId,
        payment: Payment,
    },
    Activated {
        ability: crate::state::stack_object::ActivatedAbilityOnStack,
        source_after_cost: Option<ObjectId>,
        #[serde(skip_serializing_if = "std::ops::Not::not")]
        cycling: bool,
        /// An exhaust ability (CR 702.177a), for "activate an exhaust ability" triggers.
        #[serde(skip_serializing_if = "std::ops::Not::not")]
        exhaust: bool,
    },
    /// Read the mana output after all counter and sacrifice costs commit.
    ManaOutput(Box<PendingManaOutput>),
    /// An iteration child returns to its interrupted scope.
    Frame(Box<EffectFrame>),
    /// After this connive finishes, choose from the remaining permanents (CR 701.50c).
    Connive {
        frame: Box<EffectFrame>,
        #[serde(serialize_with = "crate::state::game_object::exact")]
        remaining: Vec<ObjectId>,
    },
    /// A selection's scope returns to its caller. When the caller is one
    /// pass of a repeated process, what the selection moved is that pass's
    /// movement ("you may put a land card ... If you do, ... repeat this
    /// process"); any other caller keeps its own latest movement.
    Selection(Box<EffectFrame>),
    /// One pass of a repeated process (`Effect::RepeatWhile`) returns to
    /// its caller.
    Pass(Box<EffectFrame>),
    /// Publish the resolution payment after its sacrifice batch and any followups.
    ResolutionPayment(Box<EffectFrame>),
    /// Announce a completed rules operation before resuming its caller.
    /// Keyword events happen after every selection and ordering choice.
    Event {
        event: GameEvent,
        frame: Box<EffectFrame>,
    },
    /// Cost effects finish before the saved caller decision becomes available.
    /// Its frame, output and parent payment remain owned here across choices.
    Decision(Box<SuspendedResolution>),
    /// Spells: remove the stack object, then put the card into the
    /// battlefield (permanents) or graveyard, through the ordinary entry
    /// batch and its replacement choices, then announce the resolution. A
    /// resolving Aura spell enters attached to `attach_to`, the object its
    /// attach instruction chose (CR 303.4f).
    Spell {
        #[serde(rename = "card")]
        object: ObjectId,
        #[serde(skip_serializing_if = "Option::is_none")]
        #[serde(serialize_with = "crate::state::game_object::exact")]
        attach_to: Option<crate::state::game_object::AttachmentTarget>,
    },
}

impl FrameCompletion {
    /// The completion of the whole spell or ability this scope belongs to.
    pub(super) fn root(&self) -> &Self {
        match self {
            Self::Frame(parent)
            | Self::Selection(parent)
            | Self::Pass(parent)
            | Self::Connive { frame: parent, .. }
            | Self::Event { frame: parent, .. } => parent.completion.root(),
            root => root,
        }
    }

    /// Child effect scopes resolve the same ability as their parent. Costs
    /// and replacement procedures are separate work, even with a saved caller.
    pub(super) fn resolving_ability(&self) -> Option<PublicId> {
        match self {
            Self::Ability(id) => Some(*id),
            Self::Frame(parent)
            | Self::Selection(parent)
            | Self::Pass(parent)
            | Self::Connive { frame: parent, .. }
            | Self::Event { frame: parent, .. } => parent.completion.resolving_ability(),
            _ => None,
        }
    }

    /// Whether this completion finishes a whole spell, ability or rule
    /// batch rather than returning to a caller inside the same resolution.
    fn ends_instruction(&self) -> bool {
        match self {
            Self::Priority
            | Self::Ability(_)
            | Self::TurnFaceUp(_)
            | Self::Continue
            | Self::PlayLand { .. }
            | Self::EndTurn
            | Self::Spell { .. } => true,
            Self::StateBased { .. }
            | Self::CostStep { .. }
            | Self::DiscardDuringResolution(_)
            | Self::Paid { .. }
            | Self::Activated { .. }
            | Self::ManaOutput(_)
            | Self::Frame(_)
            | Self::Connive { .. }
            | Self::Selection(_)
            | Self::Pass(_)
            | Self::ResolutionPayment(_)
            | Self::Event { .. }
            | Self::Decision(_) => false,
        }
    }

    fn then(&mut self, completion: FrameCompletion) {
        match self {
            Self::Continue => *self = completion,
            Self::StateBased { next } => next.then(completion),
            Self::Frame(frame)
            | Self::ResolutionPayment(frame)
            | Self::Event { frame, .. }
            | Self::Connive { frame, .. } => frame.completion.then(completion),
            Self::Decision(caller) => caller.frame.completion.then(completion),
            Self::ManaOutput(output) => output.caller.completion.then(completion),
            _ => panic!("rule continuation must return to its caller"),
        }
    }
}

/// A chosen target's clause and eligibility at resolution start (CR 608.2b).
/// Keep illegal slots: positional instructions must not reinterpret another
/// chosen object as the final target. Presence is checked separately on use.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize)]
pub struct ResolutionTarget {
    pub target: Target,
    pub requirement: usize,
    pub legal: bool,
    /// Announced divided share for this slot (CR 601.2d, 602.2b); 0 when undivided.
    #[serde(skip_serializing_if = "crate::state::is_zero")]
    pub division: i32,
}

/// Exact battlefield appearance retained by a Move. Frames and their forks
/// share the batch until another instruction replaces it.
#[derive(Debug, serde::Serialize)]
#[serde(transparent)]
pub(crate) struct RetainedDeparture {
    #[serde(serialize_with = "crate::state::game_object::exact")]
    pub object: ObjectId,
    #[serde(skip)]
    pub characteristics: OnceLock<Box<EncodedCharacteristics>>,
}

impl RetainedDeparture {
    pub fn new(object: ObjectId) -> Self {
        Self {
            object,
            characteristics: Default::default(),
        }
    }
}

impl PartialEq for RetainedDeparture {
    fn eq(&self, other: &Self) -> bool {
        self.object == other.object
    }
}

impl Eq for RetainedDeparture {}

/// Everything a resolving spell/ability needs while its effects execute,
/// including what's left to do if it suspends for a decision.
#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize)]
pub struct EffectFrame {
    /// Original dynamically granted program, retained across branch selection.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub program: Vec<Effect>,
    #[serde(rename = "copy_ability", skip_serializing_if = "Option::is_none")]
    pub copiable_ability: Option<Arc<CopyException>>,
    /// The current instruction owns this batch through replacement and child choices.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) batch: Option<EventBatch>,
    /// An iteration owns its remaining subjects while one child scope runs.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub iteration: Option<TargetIteration>,
    /// Exact subjects captured at delayed-trigger creation, independent of event context.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub remembered: Vec<ObjectBinding>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub inherited_from: Option<crate::state::card::CardDefId>,
    #[serde(skip_serializing_if = "crate::state::is_zero")]
    pub source_transforms: u32,
    /// The single exact source, inherited unchanged by child scopes.
    #[serde(
        flatten,
        serialize_with = "crate::state::game_object::serialize_frame_source"
    )]
    pub source_identity: Option<crate::state::game_object::AbilitySource>,
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub follows_departure: bool,
    /// The player the effects resolve for ("you").
    pub controller: PlayerId,
    /// The spell or ability's controller when an instruction acts for a different player.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub resolving_controller: Option<PlayerId>,
    /// For triggered abilities: how many times this ability has resolved
    /// this turn, counting this resolution. Zero for spells and activated
    /// abilities.
    pub resolutions_this_turn: u32,
    #[serde(skip_serializing_if = "crate::state::is_zero")]
    pub triggering_amount: i32,
    /// Kicker choice of the resolving spell or the spell that became the trigger source.
    pub kicked: bool,
    /// The resolving spell's or ability's announced X; 0 without one.
    pub x: i32,
    /// What was paid to cast the resolving spell, to cast the permanent whose
    /// entering triggered the resolving ability, or to activate the
    /// resolving ability; empty otherwise.
    #[serde(skip_serializing_if = "PaymentReceipt::is_empty")]
    pub spent: PaymentReceipt,
    /// Excess damage (CR 120.4a) the latest damage instruction dealt to its
    /// creature, read by a later "the excess damage dealt this way".
    #[serde(skip_serializing_if = "crate::state::is_zero")]
    pub excess_damage: i32,
    /// Committed loss across all players in the scope's latest LoseLife.
    #[serde(skip_serializing_if = "crate::state::is_zero")]
    pub life_lost: i32,
    #[serde(skip_serializing_if = "crate::state::is_zero")]
    pub cards_drawn: i32,
    /// Counters actually removed by this scope's `RemoveCounters`
    /// instructions; a child scope starts its own count.
    #[serde(skip_serializing_if = "crate::state::is_zero")]
    pub counters_removed: i32,
    /// Counters the scope's latest `MoveCounters` actually moved (CR 122.5).
    #[serde(skip_serializing_if = "crate::state::is_zero")]
    pub counters_moved: i32,
    /// Spells and abilities the scope's latest `Counter` actually countered.
    #[serde(skip_serializing_if = "crate::state::is_zero")]
    pub countered: i32,
    /// Inside a draw or connive replacement's instructions: the replacements
    /// already applied to the event they replace, which never apply to the
    /// events those instructions make (CR 614.5).
    #[serde(rename = "draw_applied", skip_serializing_if = "Option::is_none")]
    pub(crate) applied_replacements: Option<Box<Vec<crate::flow::proposed_event::ReplacementId>>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) chosen_value: Option<Box<ValueChoice>>,
    #[serde(skip_serializing_if = "is_no_player")]
    pub(crate) accepting: [bool; 2],
    /// The objects discarded, milled or revealed by the latest such instruction.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    #[serde(serialize_with = "crate::state::game_object::exact")]
    pub this_way: Vec<ObjectId>,
    /// Cards discarded this way into a library unrevealed. They count, but
    /// have no characteristics for an effect to match (CR 701.9c).
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub hidden_this_way: Vec<ObjectId>,
    /// The permanents the latest damage instruction dealt damage to.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    #[serde(serialize_with = "crate::state::game_object::exact")]
    pub damaged: Vec<ObjectId>,
    /// The players the latest damage instruction dealt damage to.
    #[serde(skip_serializing_if = "is_no_player")]
    pub(crate) damaged_players: [bool; 2],
    /// Exact objects selected by the enclosing selection operation.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    #[serde(serialize_with = "crate::state::game_object::exact")]
    pub selected: Vec<ObjectId>,
    /// Exact objects from the enclosing selection's `from` domain that were
    /// not chosen (`ObjectSelector::Unselected`).
    #[serde(skip_serializing_if = "Vec::is_empty")]
    #[serde(serialize_with = "crate::state::game_object::exact")]
    pub unselected: Vec<ObjectId>,
    /// Private membership from which the selected exact objects were chosen.
    /// The decision and its child scopes share the immutable source predicate.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub selected_from: Option<Arc<ZoneSelection>>,
    /// The objects the resolution's latest `Move` or `Sacrifice` moved, as
    /// they now exist ("it", "if you do").
    #[serde(skip_serializing_if = "Vec::is_empty")]
    #[serde(serialize_with = "crate::state::game_object::exact")]
    pub moved: Vec<ObjectId>,
    /// One pre-move battlefield appearance per committed departure, including melds.
    #[serde(skip_serializing_if = "<[_]>::is_empty")]
    pub(crate) moved_from: Arc<[RetainedDeparture]>,
    /// Characteristic-defined power and toughness of graveyard cards this
    /// resolution moved, as they last existed there (CR 608.2h, 604.3).
    #[serde(skip_serializing_if = "<[_]>::is_empty")]
    pub(crate) departed_pt: Arc<[DepartedPt]>,
    /// Whether `Effect::Reveal` revealed the `selected` objects; a later
    /// placement of one on top of its library keeps it public ("reveal it,
    /// then shuffle and put that card on top"). Inline as a flag: the frame
    /// is part of `GameState`'s size budget.
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub selected_revealed: bool,
    /// The enclosing selection looked at exactly the top card of a library
    /// (`LibraryTop` of one), so revealing what it selected discloses that
    /// card's position. A nested selection names its own pool, never this.
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub selected_library_top: bool,
    /// Coins that came up heads in the scope's latest flip (CR 705.1).
    #[serde(skip_serializing_if = "crate::state::is_zero")]
    pub heads: i32,
    /// The scope's latest die roll result (CR 706.2).
    #[serde(skip_serializing_if = "crate::state::is_zero")]
    pub die_result: i32,
    /// Whether the scope's latest `PutCounters` placed a counter on any
    /// permanent or player (`Condition::CountersPut`).
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub counters_put: bool,
    /// The permanents among those recipients (CR 122.6). Both accumulate
    /// across the instructions of a running `ForEachColor`.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub counters_put_on: Vec<ObjectId>,
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub iterating_colors: bool,
    /// The permanent the resolving player chose for the instruction now
    /// running over a `Chosen` selector; cleared once it has run.
    #[serde(skip_serializing_if = "Option::is_none")]
    #[serde(serialize_with = "crate::state::game_object::exact")]
    pub chosen: Option<ObjectId>,
    /// All exact objects from the latest creation, including replacement
    /// multiplicity. A following "that token" refers to the whole result.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    #[serde(serialize_with = "crate::state::game_object::exact")]
    pub created: Vec<ObjectId>,
    /// The Army the scope's latest amass chose (CR 701.47c).
    #[serde(skip_serializing_if = "Option::is_none")]
    #[serde(serialize_with = "crate::state::game_object::exact")]
    pub amassed: Option<ObjectId>,
    /// Chosen slots, with eligibility retained across instructions and choices.
    pub targets: Vec<ResolutionTarget>,
    pub active_requirement: usize,
    /// Trigger-context object: the triggering event's object, never a chosen
    /// target or the source's attachment.
    #[serde(rename = "context_target")]
    pub context: Option<Target>,
    /// The exact object an activated Aura or Equipment ability's source was
    /// attached to as it was activated (CR 602.2, last known information once
    /// the source has left). Triggered abilities leave it empty and read the
    /// source's attachment at resolution.
    #[serde(skip_serializing_if = "Option::is_none")]
    #[serde(serialize_with = "crate::state::game_object::exact")]
    pub attached: Option<ObjectId>,
    /// The trigger's player ("they": the caster of the triggering spell).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub triggering_player: Option<PlayerId>,
    /// The exact object that granted the resolving ability (CR 400.7: once
    /// it leaves the battlefield, references to it find nothing).
    #[serde(skip_serializing_if = "Option::is_none")]
    #[serde(serialize_with = "crate::state::game_object::exact")]
    pub grantor: Option<ObjectId>,
    /// The resolving triggered ability's per-turn identity. The canonical frame
    /// writes its slot here; the source, printed face and grant are adjacent.
    #[serde(
        rename = "ability",
        skip_serializing_if = "Option::is_none",
        serialize_with = "serialize_ability_index"
    )]
    pub ability_key: Option<crate::state::ability::AbilityKey>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub ability_face: Option<crate::state::card::CardDefId>,
    /// CR 607.5: the Layer-6 acquiring effect that granted or inherited the
    /// resolving ability, or `None` for printed / Layer-1 copied abilities.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub acquired: Option<crate::state::ability::GrantKey>,
    /// Effects still to execute.
    pub queue: VecDeque<Effect>,
    pub completion: FrameCompletion,
}

fn serialize_ability_index<S: serde::Serializer>(
    key: &Option<crate::state::ability::AbilityKey>,
    serializer: S,
) -> Result<S::Ok, S::Error> {
    serde::Serialize::serialize(&key.map(|key| key.slot.index()), serializer)
}

/// Runtime progress through one authored `ForEachTarget`, not another program.
#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize)]
pub struct TargetIteration {
    pub remaining: VecDeque<ResolutionTarget>,
    pub effects: Vec<Effect>,
}

fn is_no_player(seats: &[bool; 2]) -> bool {
    !seats.iter().any(|&seat| seat)
}

impl EffectFrame {
    pub fn source(&self) -> Option<ObjectId> {
        self.source_identity.map(|source| source.object())
    }
    pub fn source_ref(&self) -> Option<ObjectId> {
        self.source_identity.and_then(|source| source.reference())
    }
    pub(crate) fn resolve_for(&mut self, player: PlayerId) {
        let controller = self.resolving_controller.unwrap_or(self.controller);
        self.controller = player;
        self.resolving_controller = (player != controller).then_some(controller);
    }

    pub(crate) fn bind_source(&mut self, source: Option<ObjectId>, reference: Option<ObjectId>) {
        self.source_identity = AbilitySource::optional(source, reference);
    }

    pub(super) fn at_announcement(
        controller: PlayerId,
        source_identity: Option<AbilitySource>,
        x: i32,
        follows_departure: bool,
    ) -> Self {
        Self {
            source_identity,
            follows_departure,
            x,
            ..Self::new(controller, Vec::new())
        }
    }

    /// Make `object` the one thing `ObjectSelector::Remembered` names.
    pub(super) fn remember_exact(&mut self, object: ObjectId) {
        self.remembered = vec![ObjectBinding {
            object,
            selection: None,
            known_to: [false; 2],
        }];
    }

    /// Give the current instruction an isolated scope and retain its suffix.
    /// Completing the scope emits its fact exactly once through `run_frame`.
    pub(crate) fn complete_with_event(&mut self, event: GameEvent) {
        let child = self.child_scope(Vec::new());
        let parent = std::mem::replace(self, child);
        self.completion = FrameCompletion::Event {
            event,
            frame: Box::new(parent),
        };
    }

    /// A fresh scope with no source, results or stack cleanup. Callers bind
    /// their source and targets; only a root spell supplies finalization.
    pub(crate) fn new(controller: PlayerId, effects: Vec<Effect>) -> Self {
        Self {
            program: Vec::new(),
            copiable_ability: None,
            batch: None,
            iteration: None,
            remembered: Vec::new(),
            inherited_from: None,
            source_transforms: 0,
            source_identity: None,
            follows_departure: false,
            controller,
            resolving_controller: None,
            resolutions_this_turn: 0,
            triggering_amount: 0,
            kicked: false,
            x: 0,
            spent: Default::default(),
            excess_damage: 0,
            life_lost: 0,
            cards_drawn: 0,
            counters_removed: 0,
            counters_moved: 0,
            countered: 0,
            applied_replacements: None,
            chosen_value: None,
            accepting: [false; 2],
            this_way: Vec::new(),
            hidden_this_way: Vec::new(),
            damaged: Vec::new(),
            damaged_players: [false; 2],
            selected: Vec::new(),
            unselected: Vec::new(),
            selected_revealed: false,
            selected_library_top: false,
            heads: 0,
            die_result: 0,
            counters_put: false,
            counters_put_on: Vec::new(),
            iterating_colors: false,
            selected_from: None,
            moved: Vec::new(),
            moved_from: Arc::default(),
            departed_pt: Arc::default(),
            chosen: None,
            created: Vec::new(),
            amassed: None,
            targets: Vec::new(),
            active_requirement: 0,
            context: None,
            attached: None,
            triggering_player: None,
            grantor: None,
            ability_key: None,
            ability_face: None,
            acquired: None,
            queue: effects.into(),
            completion: FrameCompletion::Priority,
        }
    }

    fn child_scope(&self, effects: Vec<Effect>) -> Self {
        Self {
            resolving_controller: self.resolving_controller,
            program: self.program.clone(),
            copiable_ability: self.copiable_ability.clone(),
            selected: self.selected.clone(),
            unselected: self.unselected.clone(),
            selected_revealed: self.selected_revealed,
            selected_library_top: self.selected_library_top,
            selected_from: self.selected_from.clone(),
            chosen_value: self.chosen_value.clone(),
            accepting: self.accepting,
            remembered: self.remembered.clone(),
            inherited_from: self.inherited_from,
            source_transforms: self.source_transforms,
            source_identity: self.source_identity,
            follows_departure: self.follows_departure,
            resolutions_this_turn: self.resolutions_this_turn,
            triggering_amount: self.triggering_amount,
            kicked: self.kicked,
            x: self.x,
            spent: self.spent.clone(),
            targets: self.targets.clone(),
            active_requirement: self.active_requirement,
            context: self.context,
            attached: self.attached,
            triggering_player: self.triggering_player,
            grantor: self.grantor,
            ability_key: self.ability_key,
            ability_face: self.ability_face,
            acquired: self.acquired,
            applied_replacements: self.applied_replacements.clone(),
            created: self.created.clone(),
            ..Self::new(self.controller, effects)
        }
    }

    fn bind_chosen_value(&mut self, entrant: Option<ObjectId>, value: ValueChoice) {
        if entrant.is_some() {
            self.batch
                .as_mut()
                .expect("entry batch")
                .cursor_entry_mut()
                .chosen = Some(Arc::new(value));
        } else {
            self.chosen_value = Some(Box::new(value));
        }
    }

    /// Run `child` now; this frame continues when it completes.
    pub(crate) fn enter_child(&mut self, child: Self) {
        let parent = std::mem::replace(self, child);
        self.completion = FrameCompletion::Frame(Box::new(parent));
    }

    /// Run one pass of a repeated process in its own scope, so the pass's
    /// results, a selection's movement included, are its own.
    pub(crate) fn repeat_pass(&mut self, effects: Vec<Effect>) {
        let child = self.child_scope(effects);
        let parent = std::mem::replace(self, child);
        self.completion = FrameCompletion::Pass(Box::new(parent));
    }

    pub(crate) fn choose_value_scope(&mut self, effects: Vec<Effect>) {
        self.enter_child(self.child_scope(effects));
    }

    pub(crate) fn select_scope(
        &mut self,
        selected: Vec<ObjectId>,
        unselected: Vec<ObjectId>,
        from: Option<Arc<ZoneSelection>>,
        effects: Vec<Effect>,
    ) {
        let mut child = self.child_scope(effects);
        child.selected = selected;
        child.unselected = unselected;
        child.selected_revealed = false;
        child.selected_library_top = false;
        child.selected_from = from;
        child.iterating_colors = self.iterating_colors;
        child.counters_put = self.counters_put;
        child.counters_put_on = self.counters_put_on.clone();
        let parent = std::mem::replace(self, child);
        self.completion = FrameCompletion::Selection(Box::new(parent));
    }

    /// Start the next child with an isolated result scope. The interrupted
    /// scope keeps its targets, results, suffix and finalization unchanged.
    fn next_iteration(mut self) -> Self {
        let iteration = self.iteration.as_mut().expect("pending iteration");
        let Some(target) = iteration.remaining.pop_front() else {
            self.iteration = None;
            return self;
        };
        let effects = iteration.effects.clone();
        let mut child = self.child_scope(effects);
        child.targets = vec![ResolutionTarget {
            requirement: 0,
            ..target
        }];
        child.active_requirement = 0;
        child.completion = FrameCompletion::Frame(Box::new(self));
        child
    }

    /// Run a selected branch before the remaining effects, in authored order.
    pub fn prepend_effects(&mut self, effects: impl DoubleEndedIterator<Item = Effect>) {
        for effect in effects.rev() {
            self.queue.push_front(effect);
        }
    }

    pub(super) fn legal_slots(
        &self,
        requirement: Option<usize>,
    ) -> impl Iterator<Item = ResolutionTarget> + Clone + '_ {
        self.targets
            .iter()
            .copied()
            .filter(move |slot| slot.legal && requirement.is_none_or(|i| slot.requirement == i))
    }

    /// Eligible chosen slots for the active clause, in original order.
    pub fn active_targets(&self) -> impl Iterator<Item = ResolutionTarget> + Clone + '_ {
        self.legal_slots(Some(self.active_requirement))
    }

    /// The legal announced slots named by a selector, before checking presence.
    /// Untargeted selectors have no slots; a declined clause has an empty iterator.
    pub(super) fn slots(
        &self,
        selector: &ObjectSelector,
    ) -> Option<impl Iterator<Item = ResolutionTarget> + '_> {
        let (requirement, limit) = match selector {
            ObjectSelector::Target(_) => (Some(self.active_requirement), 1),
            ObjectSelector::Targets => (Some(self.active_requirement), usize::MAX),
            ObjectSelector::ClauseTarget(index) => (Some(*index), usize::MAX),
            ObjectSelector::AllTargets => (None, usize::MAX),
            _ => return None,
        };
        Some(self.legal_slots(requirement).take(limit))
    }

    /// The power or toughness a targeted graveyard card had when this
    /// resolution moved it (CR 608.2h).
    pub(super) fn departed_property(
        &self,
        target: Target,
        property: ObjectProperty,
    ) -> Option<PropertyValue> {
        let Target::GraveyardCard(object) = target else {
            return None;
        };
        let departed = self.departed_pt.iter().find(|row| row.object == object)?;
        match property {
            ObjectProperty::Power => Some(PropertyValue::Number(departed.power)),
            ObjectProperty::Toughness => Some(PropertyValue::Number(departed.toughness)),
            _ => None,
        }
    }

    /// First legal chosen target of the active requirement, if any.
    pub fn primary_target(&self) -> Option<Target> {
        self.active_targets().next().map(|slot| slot.target)
    }
}

/// Whether any part of a remaining instruction matches.
fn queue_reads(queue: &VecDeque<Effect>, matches: fn(&dyn std::any::Any) -> bool) -> bool {
    struct Reads(fn(&dyn std::any::Any) -> bool, bool);
    impl Visitor for Reads {
        fn node(&mut self, node: &dyn std::any::Any) {
            self.1 |= (self.0)(node);
        }
    }
    let mut reads = Reads(matches, false);
    for effect in queue {
        effect.walk(&mut reads);
    }
    reads.1
}

/// "A player dealt damage this way".
fn reads_damaged_players(queue: &VecDeque<Effect>) -> bool {
    queue_reads(queue, |node| {
        matches!(
            node.downcast_ref::<PlayerSelector>(),
            Some(PlayerSelector::DamagedThisWay)
        )
    })
}

/// An object's power or toughness.
pub(super) fn reads_power_or_toughness(queue: &VecDeque<Effect>) -> bool {
    queue_reads(queue, |node| {
        matches!(
            node.downcast_ref::<ObjectProperty>(),
            Some(ObjectProperty::Power | ObjectProperty::Toughness)
        )
    })
}

/// A graveyard card's power and toughness just before it left.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize)]
pub(crate) struct DepartedPt {
    #[serde(serialize_with = "crate::state::game_object::exact")]
    pub(crate) object: ObjectId,
    pub(crate) power: i32,
    pub(crate) toughness: i32,
}

/// A `CastDuringResolution` window, frozen when its instruction begins (CR
/// 608.2h): the offer and every continuation after a cast read this record.
#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize)]
pub struct CastOffer {
    pub cards: OfferedCards,
    /// Which spells qualify, read as each is offered.
    pub predicate: CardPredicate,
    /// Each spell's mana value is less than this.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub below: Option<i32>,
    /// The total mana value still available to spells cast this way.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub budget: Option<i32>,
    /// Spells still castable this way; absent for any number.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub remaining: Option<u8>,
    /// What the spells cost (CR 118.9).
    #[serde(skip_serializing_if = "crate::state::is_zero")]
    pub cost: PlayCost,
    /// An instant or sorcery cast this way is exiled instead of going to
    /// its owner's graveyard.
    #[serde(skip_serializing_if = "crate::state::is_zero")]
    pub leave_stack: LeaveStack,
    /// Instructions that run if the window closes with nothing cast. A
    /// cast clears them.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub if_none_cast: Vec<Effect>,
    /// Where offered exiled cards not cast go when the window closes.
    #[serde(skip_serializing_if = "Leftover::is_stay")]
    pub leftover: Leftover,
    /// Mana of any type may be spent on spells cast this way (CR 609.4b).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub spending: Option<crate::state::mana::ManaSpending>,
    /// Offered land cards may be played, not cast (CR 305.2).
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub play_lands: bool,
    /// The keyword each spell cast this way is recorded with.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub keyword: Option<crate::state::permission::PlayKeyword>,
}

/// Where a [`CastOffer`]'s candidates come from.
#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize)]
pub enum OfferedCards {
    /// The deciding player's hand or graveyard.
    Zone(ZoneType),
    /// Exact appearances in a graveyard or in exile.
    Objects(#[serde(serialize_with = "crate::state::game_object::exact")] Vec<ObjectId>),
    /// Cards of the deciding player's library they have looked at (the top
    /// card, or the top several); each stays there if not cast.
    Library(#[serde(serialize_with = "crate::state::game_object::exact")] Vec<ObjectId>),
    /// Cards exiled with the exact linked source (CR 607), filtered by owner.
    ExiledWith {
        source: LinkedAbilitySource,
        owner: Actor,
    },
}

/// What happens to offered exiled cards that were not cast.
#[derive(Clone, Debug, Default, PartialEq, Eq, serde::Serialize)]
pub enum Leftover {
    #[default]
    Stay,
    /// Each offered card still in exile goes to its owner's hand.
    Hand,
    /// These cards, those still in exile, go on the bottom of their owner's
    /// library in a random order (cascade, CR 702.85a).
    Bottom(Vec<ObjectId>),
}

impl CastOffer {
    fn record_play(&mut self, object: ObjectId) {
        if let OfferedCards::Objects(objects) | OfferedCards::Library(objects) = &mut self.cards {
            objects.retain(|offered| *offered != object);
        }
        if let Some(remaining) = &mut self.remaining {
            *remaining -= 1;
        }
        self.if_none_cast.clear();
    }

    /// One spell from `cards`, paying its costs, with no further bound.
    pub fn new(cards: OfferedCards) -> Self {
        Self {
            cards,
            predicate: CardPredicate::default(),
            below: None,
            budget: None,
            remaining: Some(1),
            cost: PlayCost::Normal,
            leave_stack: LeaveStack::Normal,
            if_none_cast: Vec::new(),
            leftover: Leftover::Stay,
            spending: None,
            play_lands: false,
            keyword: None,
        }
    }
}

impl Leftover {
    pub fn is_stay(&self) -> bool {
        *self == Self::Stay
    }
}

/// The operation completed by a mana payment. It owns its saved caller;
/// nested fees cannot contribute to an outer spell's receipt.
// `Decision::ManaSpend` holds this in a `Box`, so the largest variant costs
// nothing inline.
#[allow(clippy::large_enum_variant)]
#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize)]
pub enum SpendCompletion {
    /// The mana of an announced spell or activation; its receipt gains the
    /// units spent as the spend completes.
    Announced(Payment),
    Upfront(Box<Decision>),
    Resolution(PaymentProgress),
    Foretell(CardId),
    Suspend(CardId),
}

/// What a `ManaChoice` adds mana for.
#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize)]
pub enum ManaProduction {
    /// The mana ability's output, from `source` (absent for a choice with no
    /// permanent source). `tapped` is present when the ability tapped
    /// `source` for mana (CR 106.12); the triggered mana abilities that
    /// triggers are read from the board when this output is produced
    /// (CR 106.12a).
    Output {
        #[serde(serialize_with = "crate::state::game_object::exact")]
        source: Option<ObjectId>,
        tapped: Option<TappedForMana>,
        /// Instructions about the added mana's color, run once it is chosen
        /// (CR 608.2c).
        #[serde(skip_serializing_if = "Vec::is_empty")]
        then: Vec<Effect>,
    },
    /// The type that `source`'s triggered mana ability adds after
    /// `tapped`'s ability produced `produced`, chosen by the tapping player.
    /// `pending` are the triggered mana abilities of the same production
    /// still to resolve after this choice (CR 605.4a).
    Bonus {
        #[serde(serialize_with = "crate::state::game_object::exact")]
        source: ObjectId,
        #[serde(serialize_with = "crate::state::game_object::exact")]
        tapped: ObjectId,
        produced: crate::state::mana::Mana,
        pending: Vec<PendingManaBonus>,
    },
}

/// A permanent tapped for mana, as it was once tapped (CR 106.12): the
/// triggered mana ability predicates on the board then that it matched. A
/// permanent the same ability sacrifices answers those triggers from this
/// record, its last known information.
#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize)]
pub struct TappedForMana {
    pub matched: Vec<CardPredicate>,
    /// The permanent tapped, when an attached mana trigger watches it (CR 603.2).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub permanent: Option<PermanentId>,
    /// The product of the production replacements that applied to the tap
    /// (CR 614.1): the tapped permanent's mana is multiplied by it.
    #[serde(skip_serializing_if = "is_one")]
    pub multiplier: u8,
}

fn is_one(value: &u8) -> bool {
    *value == 1
}

impl Default for TappedForMana {
    fn default() -> Self {
        Self {
            matched: Vec::new(),
            permanent: None,
            multiplier: 1,
        }
    }
}

/// A triggered mana ability's output waiting to resolve after a production
/// (CR 605.4a), with the permanent whose ability it is.
#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize)]
pub struct PendingManaBonus {
    #[serde(serialize_with = "crate::state::game_object::exact")]
    pub source: ObjectId,
    pub output: crate::state::card::TriggeredManaOutput,
    #[serde(skip)]
    pub(crate) printed_index: Option<usize>,
}

/// Who sees a selection pool that lies in its chooser's library.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize)]
#[serde(rename_all = "snake_case")]
pub enum LibraryLook {
    /// Only the chooser (and players sharing their information) looked.
    Private,
    /// The instruction revealed every pool card to all players.
    Revealed,
}

/// The zone a card selection draws from and the predicate its candidates
/// were read with.
#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize)]
pub enum SelectionDomain {
    /// A privately inspected prefix. Resampling only re-reads its pool.
    #[serde(rename = "library_top")]
    LibraryTop(Arc<ZoneSelection>),
    /// Cards an earlier instruction looked at, still in the library (a
    /// nested pick among them). Resampling re-reads which qualify.
    #[serde(rename = "library_pool")]
    LibraryPool(Arc<ZoneSelection>),
    /// A search re-reads the whole zone. Its bare selection is the form
    /// recorded in existing state digests.
    #[serde(untagged)]
    Zone(Arc<ZoneSelection>),
}

impl SelectionDomain {
    pub fn selection(&self) -> &ZoneSelection {
        match self {
            Self::Zone(selection) | Self::LibraryTop(selection) | Self::LibraryPool(selection) => {
                selection
            }
        }
    }

    /// The selection when it spans its whole zone.
    pub fn whole_zone(&self) -> Option<&Arc<ZoneSelection>> {
        match self {
            Self::Zone(selection) => Some(selection),
            Self::LibraryTop(_) | Self::LibraryPool(_) => None,
        }
    }
}

/// A pending mid-resolution decision, including its own bookkeeping so a
/// multi-step choice (scry card-by-card, pick-by-pick selection) re-suspends
/// with updated state.
/// The retained input meaning of migrated selections. This records their
/// original domain, never an alternate executor.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize)]
pub enum SelectionOrigin {
    OutsideGame,
    /// A choice made as a permanent enters; it answers the entry in the
    /// retained event batch. `How` says what happens to the chosen objects:
    /// exiled, or sacrificed (CR 702.82a, devour).
    AsEnters(crate::state::payment::How),
    Milled,
    Library,
    Hand,
    Other,
}

#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize)]
#[serde(untagged)]
pub enum AfterNaming {
    Exile {
        player: crate::state::ability::PlayerSelector,
        #[serde(skip_serializing_if = "Option::is_none")]
        count: Option<usize>,
    },
    Entry {
        question: super::proposed_event::EntryQuestion,
    },
}

/// The rest of an "each player chooses" walk (CR 101.4) around the current
/// chooser's `Decision::SelectObjects`: who chooses next and what earlier
/// players chose, so every choice is acted on together.
#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize)]
pub struct SelectionWalk {
    /// The resolving player's selector, read for each chooser in turn.
    pub from: crate::state::ability::ObjectSelector,
    /// Each chooser picks only among objects they control.
    pub own: bool,
    /// The resolving player chooses on every player's behalf.
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub by_you: bool,
    /// Read for each chooser as "you"; the resolving player's bounds are
    /// already `Fixed`.
    pub min: crate::state::ability::EffectValue,
    pub max: Option<crate::state::ability::EffectValue>,
    pub max_total_power: Option<i32>,
    /// Players still to choose, in order.
    pub waiting: Vec<PlayerId>,
    /// Earlier players' choices.
    #[serde(serialize_with = "crate::state::game_object::exact")]
    pub chosen: Vec<ObjectId>,
    /// What earlier players could have chosen and did not.
    #[serde(serialize_with = "crate::state::game_object::exact")]
    pub unchosen: Vec<ObjectId>,
    /// This walk is the discard instruction itself, not a nested selection
    /// program. Bind its result in the frame that started the walk.
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub discard_in_place: bool,
}

pub(crate) fn pile_members<'a>(
    looked: &'a [ObjectId],
    first: &'a [ObjectId],
    mode: usize,
) -> impl Iterator<Item = ObjectId> + 'a {
    looked
        .iter()
        .copied()
        .filter(move |object| first.contains(object) == (mode == 0))
}

/// Progress of a repeated life-payment bid: players pay in turn until each
/// passes in a row, then each creates one `token` per life paid.
#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize)]
pub struct LifeBid {
    pub token: String,
    /// Consecutive zero payments.
    pub passes: u8,
    /// Life paid so far, by seat.
    pub totals: [u32; 2],
}

#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, strum::EnumDiscriminants)]
#[strum_discriminants(name(DecisionKind))]
pub enum Decision {
    EachPlayerMay {
        player: PlayerId,
        accepting: Vec<PlayerId>,
        effects: Vec<Effect>,
    },
    /// CR 303.4f: the legal objects or players an Aura entering without
    /// being cast may enchant.
    AttachOnEntry {
        player: PlayerId,
        aura: ObjectId,
        candidates: Vec<Target>,
    },
    Proliferate {
        player: PlayerId,
        candidates: Vec<Target>,
        chosen: Vec<Target>,
    },
    Behold(PaymentProgress),
    OrderEntryChoices {
        player: PlayerId,
        questions: Vec<super::proposed_event::MemberQuestion>,
    },
    ChooseEntryValue {
        player: PlayerId,
        question: super::proposed_event::EntryQuestion,
        scope: crate::cards::names::NameScope,
        /// Plague of Vermin's repeated payment (`Effect::PayLifeBid`).
        #[serde(skip_serializing_if = "Option::is_none")]
        bid: Option<LifeBid>,
    },
    OrderMeldedCards {
        player: PlayerId,
        cards: [CardId; 2],
    },
    AssignCombatDamage {
        player: PlayerId,
        attacker: ObjectId,
        blocker: ObjectId,
        minimum: i32,
        remaining: i32,
        last: bool,
        pass: crate::flow::game::CombatDamagePass,
        assigned: Vec<i32>,
    },
    OrderReplacement {
        player: PlayerId,
        candidates: Vec<ReplacementCandidate>,
    },
    /// "You may have this creature enter as a copy of [a creature]" (CR
    /// 707.5): the entering card's controller chooses one of `candidates`
    /// or declines before its move commits; the copy's own entry
    /// replacements then apply (CR 614.12).
    EnterAsCopy {
        player: PlayerId,
        #[serde(rename = "card")]
        object_id: ObjectId,
        candidates: Vec<Target>,
        #[serde(skip_serializing_if = "crate::state::is_zero")]
        replacement_index: usize,
    },
    /// CR 508.4: choose the defender of one entering creature before the simultaneous entries.
    EnterAttacking {
        player: PlayerId,
        object: ObjectId,
        defenders: Vec<super::combat::AttackTarget>,
    },
    /// Choose a name from the immutable installed vocabulary, one ordinary
    /// decision per level: a scope larger than `NAME_BRANCHING` offers its
    /// balanced child groups, and choosing one narrows `scope` without
    /// committing anything. Only choosing a name in a leaf scope materializes
    /// an effect. Clones retain constant-size bookkeeping.
    NameCard {
        player: PlayerId,
        #[serde(flatten)]
        after: AfterNaming,
        names: std::sync::Arc<crate::cards::names::NameVocabulary>,
        scope: crate::cards::names::NameScope,
    },
    /// Select the generic X of an optional resolution payment, or decline.
    ChoosePaymentX {
        player: PlayerId,
        /// The smallest X offered.
        min: u8,
        /// The largest X offered.
        max: Option<u8>,
        if_paid: Vec<Effect>,
    },
    /// Search for a named identity, with an optional bound. Public matches
    /// are mandatory when the instruction searches for all copies (CR 701.23b).
    /// Stopping or reaching the bound shuffles the library.
    SearchNamed {
        player: PlayerId,
        owner: PlayerId,
        name: Option<String>,
        remaining: Option<usize>,
        #[serde(skip_serializing_if = "crate::state::is_zero")]
        any_number: bool,
    },
    Payment(PaymentProgress),
    /// Spend one exact mana unit. Every option preserves saved obligations.
    ManaSpend {
        player: PlayerId,
        cost: ManaCost,
        spent: PaymentReceipt,
        completion: Box<SpendCompletion>,
    },
    /// A mana ability's announced cost, before its output exists.
    /// `activation.chosen` holds what has committed to that cost so far
    /// (its chosen taps and sacrifices).
    ManaUpfront {
        player: PlayerId,
        permanent: PermanentId,
        ability_index: usize,
        activation: Box<ManaUpfrontActivation>,
        #[serde(skip_serializing_if = "crate::state::is_zero")]
        tap_remaining: usize,
        /// Permanents still to choose for the activation's sacrifice cost,
        /// after its taps.
        #[serde(skip_serializing_if = "crate::state::is_zero")]
        sacrifice_remaining: usize,
        resume: Option<Box<Decision>>,
    },
    /// A choice of mana to add during a mana production: the mana ability's
    /// own output, or a triggered mana ability's type after it
    /// (`production`).
    ManaChoice {
        player: PlayerId,
        choices: Vec<crate::state::mana::Mana>,
        production: ManaProduction,
        resume: Option<Box<Decision>>,
    },
    /// `player` chooses a permanent they control matching `predicate` for
    /// `effect`, the instruction over a `Chosen` selector ("sacrifice a
    /// creature", "tap a creature you control"); `effect` then runs over
    /// the choice.
    ChooseObject {
        player: PlayerId,
        clause: ObjectClause,
        /// The permanent an "another" or "all other" leaves out, never a
        /// candidate.
        #[serde(skip_serializing_if = "Vec::is_empty")]
        excluded: Vec<PermanentId>,
        /// "You may sacrifice": declining is allowed.
        #[serde(skip_serializing_if = "std::ops::Not::not")]
        optional: bool,
        effect: Box<Effect>,
    },
    /// Choose which of this seat's permanents connives next.
    ChooseConniver {
        player: PlayerId,
        #[serde(serialize_with = "crate::state::game_object::exact")]
        candidates: Vec<ObjectId>,
        #[serde(serialize_with = "crate::state::game_object::exact")]
        others: Vec<ObjectId>,
    },
    /// Place one of `remaining` `kind` counters on a tapped creature an
    /// opponent of `player` controls; candidates are read at each placement.
    DistributeCounters {
        player: PlayerId,
        kind: CounterKind,
        remaining: usize,
    },
    /// Select exact objects without moving them until the subset is complete.
    #[serde(rename = "SelectCards")]
    SelectObjects {
        origin: SelectionOrigin,
        player: PlayerId,
        from: Option<SelectionDomain>,
        /// Complete `from` domain captured when `SelectObjects` started, so
        /// `Unselected` names everything in `from` not chosen.
        #[serde(skip_serializing_if = "Vec::is_empty")]
        #[serde(serialize_with = "crate::state::game_object::exact")]
        pool: Vec<ObjectId>,
        /// Who sees a pool of cards in the chooser's library that no
        /// `LibraryTop` domain names: a nested selection from cards looked
        /// at or revealed earlier in the same instruction (CR 401.2, 701.20a).
        #[serde(skip_serializing_if = "Option::is_none")]
        look: Option<LibraryLook>,
        #[serde(serialize_with = "crate::state::game_object::exact")]
        candidates: Vec<ObjectId>,
        #[serde(serialize_with = "crate::state::game_object::exact")]
        selected: Vec<ObjectId>,
        /// The chosen cards' mana values may sum to at most this.
        #[serde(skip_serializing_if = "Option::is_none")]
        max_total_mana_value: Option<u8>,
        /// One predicate per slot of a "creature card and/or a land card"
        /// selection; each pick fills a distinct slot it matches.
        #[serde(skip_serializing_if = "Option::is_none")]
        slots: Option<std::sync::Arc<[CardPredicate]>>,
        min: usize,
        max: usize,
        #[serde(skip_serializing_if = "std::ops::Not::not")]
        may: bool,
        #[serde(skip_serializing_if = "std::ops::Not::not")]
        distinct_names: bool,
        effects: Vec<Effect>,
        if_declined: Vec<Effect>,
        #[serde(skip_serializing_if = "Option::is_none")]
        walk: Option<Box<SelectionWalk>>,
    },
    /// Choose cards in their desired top/bottom order (CR 701.22).
    Scry {
        player: PlayerId,
        /// All inspected cards stay pinned until the whole reorder commits.
        looked: Vec<ObjectId>,
        remaining: Vec<ObjectId>,
        top: Vec<ObjectId>,
        bottom: Vec<ObjectId>,
    },
    ManifestDread {
        player: PlayerId,
        looked: Vec<ObjectId>,
    },
    /// Surveil (CR 701.25): select cards for the graveyard, then order
    /// the kept cards on top through the shared library-order decision.
    Surveil {
        player: PlayerId,
        /// All inspected cards remain private and in the library until the
        /// partition is complete. Choosing one does not commit a zone move.
        looked: Vec<ObjectId>,
        graveyard: Vec<ObjectId>,
    },
    /// Order inspected cards, first to draw first. `cards[..next]` is the
    /// committed prefix; the suffix contains the remaining choices. Top
    /// ordering keeps the whole inspected segment pinned and visible.
    OrderLibrary {
        player: PlayerId,
        #[serde(rename = "cards")]
        object_ids: Vec<ObjectId>,
        next: usize,
        end: LibraryEnd,
    },
    /// Each recipient gets a copy (CR 707.10d). The prefix is the chosen
    /// resolution order. The copies enter the stack after the last choice.
    OrderSpellCopies {
        player: PlayerId,
        spell: Target,
        exceptions: Vec<CopyException>,
        recipients: Vec<ObjectId>,
        next: usize,
    },
    /// `player` chooses a card matching `predicate` from `owner`'s revealed
    /// hand (or, when `optional`, none); `owner` discards it. Candidates are
    /// read from the current hand; indistinguishable copies fold through the
    /// shared action-space folder.
    DiscardFromRevealedHand {
        player: PlayerId,
        owner: PlayerId,
        predicate: CardPredicate,
        optional: bool,
    },
    /// The next unanswered card is looked[next]. The owner splits private
    /// piles, and the owner's opponent splits public piles.
    PartitionPiles {
        player: PlayerId,
        looked: Vec<ObjectId>,
        next: usize,
        face_up: Vec<ObjectId>,
        #[serde(skip_serializing_if = "crate::state::is_zero")]
        public: bool,
    },
    /// The owner knows the whole prefix; a private-pile chooser sees face_up.
    ChoosePile {
        player: PlayerId,
        owner: PlayerId,
        looked: Vec<ObjectId>,
        face_up: Vec<ObjectId>,
        #[serde(skip_serializing_if = "crate::state::is_zero")]
        public: bool,
    },
    /// An opponent chooses `remaining` more of `owner`'s `revealed` cards
    /// (library or outside the game) not yet `chosen`. Then `effects` run
    /// with `Selected` naming `chosen` and `Unselected` the rest of `revealed`.
    OpponentSplitsRevealed {
        player: PlayerId,
        owner: PlayerId,
        revealed: Vec<ObjectId>,
        chosen: Vec<ObjectId>,
        remaining: usize,
        effects: Vec<Effect>,
    },
    /// "You may cast [a spell] (without paying its mana cost)" while an
    /// effect resolves (CR 608.2g): choose a candidate from `offer`, or
    /// decline. Timing and zone permissions don't apply.
    CastDuringResolution {
        player: PlayerId,
        offer: CastOffer,
        /// The once-each-turn ability key casting
        /// spends ("Do this only once each turn"); declining keeps it.
        #[serde(skip_serializing_if = "Option::is_none")]
        spends: Option<crate::state::ability::AbilityKey>,
    },
    /// `player` exiles a matching card from `owner`'s graveyard or a
    /// nontoken permanent `owner` controls (or declines, when `up_to`);
    /// `grantee` may then cast it as `grant` allows while controlling
    /// `source`.
    ExileLinked {
        player: PlayerId,
        owner: PlayerId,
        zone: ZoneType,
        predicate: CardPredicate,
        up_to: bool,
        until: PlayDuration,
        terms: Box<PlayTerms>,
        grantee: PlayerId,
        #[serde(serialize_with = "crate::state::game_object::exact")]
        source: Option<ObjectId>,
    },
    /// Pick one option while an instruction resolves (CR 608.2d, 605.3b).
    ChooseOption {
        player: PlayerId,
        options: Vec<Vec<Effect>>,
    },
    /// Learn: retrieve a Lesson, discard then draw, or do neither.
    Learn {
        player: PlayerId,
    },
    /// Choose the entire discard before any of its cards leave the hand.
    Discard {
        player: PlayerId,
        remaining: usize,
        #[serde(
            skip_serializing_if = "Vec::is_empty",
            serialize_with = "crate::state::game_object::exact"
        )]
        selected: Vec<ObjectId>,
    },
    /// Choose the next target of a live stack object (CR 115.7) or a pending
    /// copy (CR 707.10c). The full assignment commits after the last slot.
    Retarget {
        player: PlayerId,
        object: Retargeted,
        chosen: Vec<Target>,
        may_keep: bool,
    },
    /// All legend selections precede the simultaneous SBA batch (CR 704.5j).
    LegendRule {
        player: PlayerId,
        groups: Vec<Vec<ObjectId>>,
        keep: Vec<ObjectId>,
    },
}

/// The branch a retained instruction can run on when its choice completes.
pub(crate) enum DecisionBranch {
    Chosen,
    Selected,
    NoneSelected,
    Paid,
    Declined,
    Accepted,
    Mode(usize),
}

impl Decision {
    /// Work moved out of the resolution queue while this decision is pending.
    /// Saved decisions in a mana caller chain list their own instructions.
    pub(crate) fn instructions(&self) -> impl Iterator<Item = (DecisionBranch, &[Effect])> {
        use DecisionBranch::*;

        (0..).map_while(move |index| {
            let branch: (DecisionBranch, &[Effect]) = match (self, index) {
                (Self::ChooseObject { effect, .. }, 0) => (Chosen, std::slice::from_ref(effect)),
                (
                    Self::SelectObjects { effects, .. }
                    | Self::OpponentSplitsRevealed { effects, .. },
                    0,
                ) => (Selected, effects),
                (Self::SelectObjects { if_declined, .. }, 1) => (NoneSelected, if_declined),
                (Self::EachPlayerMay { effects, .. }, 0) => (Accepted, effects),
                (Self::Payment(progress) | Self::Behold(progress), 0) => (Paid, &progress.if_paid),
                (Self::Payment(progress) | Self::Behold(progress), 1) => {
                    (Declined, &progress.if_declined)
                }
                (Self::ChoosePaymentX { if_paid, .. }, 0) => (Paid, if_paid),
                (Self::ManaSpend { completion, .. }, 0) => match completion.as_ref() {
                    SpendCompletion::Resolution(progress) => (Paid, &progress.if_paid),
                    _ => return None,
                },
                (Self::CastDuringResolution { offer, .. }, 0) => (Declined, &offer.if_none_cast),
                (Self::ChooseOption { options, .. }, index) => (Mode(index), options.get(index)?),
                _ => return None,
            };
            Some(branch)
        })
    }

    /// The decision's name, without what it holds.
    pub fn kind(&self) -> DecisionKind {
        self.into()
    }

    /// An "each player chooses" selection (`SelectObjects` with a walk).
    pub(crate) fn walks_each_player(&self) -> bool {
        matches!(self, Self::SelectObjects { walk: Some(_), .. })
    }

    pub fn player(&self) -> PlayerId {
        match self {
            Decision::Payment(payment) | Decision::Behold(payment) => payment.player,
            Decision::OrderMeldedCards { player, .. }
            | Decision::AssignCombatDamage { player, .. }
            | Decision::Proliferate { player, .. }
            | Decision::EachPlayerMay { player, .. }
            | Decision::AttachOnEntry { player, .. }
            | Decision::OrderReplacement { player, .. }
            | Decision::EnterAttacking { player, .. }
            | Decision::OrderEntryChoices { player, .. }
            | Decision::ChooseEntryValue { player, .. }
            | Decision::EnterAsCopy { player, .. }
            | Decision::ChoosePaymentX { player, .. }
            | Decision::NameCard { player, .. }
            | Decision::SearchNamed { player, .. }
            | Decision::ManaUpfront { player, .. }
            | Decision::ManaChoice { player, .. }
            | Decision::ManaSpend { player, .. }
            | Decision::ChooseObject { player, .. }
            | Decision::ChooseConniver { player, .. }
            | Decision::Retarget { player, .. }
            | Decision::DistributeCounters { player, .. } => *player,
            Decision::SelectObjects { player, .. }
            | Decision::DiscardFromRevealedHand { player, .. }
            | Decision::CastDuringResolution { player, .. }
            | Decision::ExileLinked { player, .. }
            | Decision::PartitionPiles { player, .. }
            | Decision::ChoosePile { player, .. }
            | Decision::OpponentSplitsRevealed { player, .. }
            | Decision::Scry { player, .. }
            | Decision::ManifestDread { player, .. }
            | Decision::Surveil { player, .. }
            | Decision::OrderLibrary { player, .. }
            | Decision::OrderSpellCopies { player, .. }
            | Decision::ChooseOption { player, .. }
            | Decision::Learn { player }
            | Decision::Discard { player, .. }
            | Decision::LegendRule { player, .. } => *player,
        }
    }

    pub(crate) fn public_pile_objects(&self) -> &[ObjectId] {
        match self {
            Self::PartitionPiles {
                looked,
                public: true,
                ..
            }
            | Self::ChoosePile {
                looked,
                public: true,
                ..
            } => looked,
            _ => &[],
        }
    }

    /// Private inspection domains that survive library resampling. Search
    /// offers over an entire zone have a different membership authority.
    pub(crate) fn library_inspection(&self) -> Option<(PlayerId, &[ObjectId])> {
        match self {
            Self::PartitionPiles {
                player,
                looked,
                public: true,
                ..
            } => Some((PlayerId(1 - player.0), looked)),
            Self::PartitionPiles { player, looked, .. }
            | Self::ChoosePile {
                owner: player,
                looked,
                ..
            }
            | Self::Scry { player, looked, .. }
            | Self::ManifestDread { player, looked }
            | Self::Surveil { player, looked, .. } => Some((*player, looked)),
            Self::SelectObjects { player, pool, .. } if self.library_look().is_some() => {
                Some((*player, pool))
            }
            Self::OrderLibrary {
                player, object_ids, ..
            } => Some((*player, object_ids)),
            Self::CastDuringResolution {
                player,
                offer:
                    CastOffer {
                        cards: OfferedCards::Library(objects),
                        ..
                    },
                ..
            } => Some((*player, objects)),
            Self::ChoosePaymentX { .. }
            | Self::NameCard { .. }
            | Self::SearchNamed { .. }
            | Self::ManaUpfront { .. }
            | Self::Payment(_)
            | Self::Behold(_)
            | Self::Proliferate { .. }
            | Self::EachPlayerMay { .. }
            | Self::AttachOnEntry { .. }
            | Self::ManaChoice { .. }
            | Self::ManaSpend { .. }
            | Self::ChooseObject { .. }
            | Self::ChooseConniver { .. }
            | Self::Retarget { .. }
            | Self::DistributeCounters { .. }
            | Self::OpponentSplitsRevealed { .. }
            | Self::OrderMeldedCards { .. }
            | Self::OrderSpellCopies { .. }
            | Self::AssignCombatDamage { .. }
            | Self::OrderReplacement { .. }
            | Self::EnterAttacking { .. }
            | Self::OrderEntryChoices { .. }
            | Self::ChooseEntryValue { .. }
            | Self::EnterAsCopy { .. }
            | Self::SelectObjects { .. }
            | Self::DiscardFromRevealedHand { .. }
            | Self::CastDuringResolution { .. }
            | Self::ExileLinked { .. }
            | Self::ChooseOption { .. }
            | Self::Learn { .. }
            | Self::Discard { .. }
            | Self::LegendRule { .. } => None,
        }
    }

    /// The cards revealed to every player, not only to the chooser (CR
    /// 701.20a): publicly separated piles, the face-up pile beside a
    /// face-down one, an opponent's choice among revealed cards. Every
    /// viewer's projection and both samplers read this one classification.
    pub fn publicly_revealed(&self) -> &[ObjectId] {
        match self {
            Self::ChoosePile {
                looked,
                public: true,
                ..
            }
            | Self::PartitionPiles {
                looked,
                public: true,
                ..
            } => looked,
            Self::ChoosePile { face_up, .. } => face_up,
            Self::OpponentSplitsRevealed { revealed, .. } => revealed,
            Self::SelectObjects { pool, .. }
                if self.library_look() == Some(LibraryLook::Revealed) =>
            {
                pool
            }
            _ => &[],
        }
    }

    /// Who sees a card selection's pool of cards in its chooser's library:
    /// a `LibraryTop` domain is a private look, and a nested selection from
    /// cards looked at or revealed earlier carries its own `look`.
    pub fn library_look(&self) -> Option<LibraryLook> {
        match self {
            Self::SelectObjects {
                look: Some(look), ..
            } => Some(*look),
            Self::SelectObjects {
                from: Some(SelectionDomain::LibraryTop(_)),
                ..
            } => Some(LibraryLook::Private),
            _ => None,
        }
    }

    /// The cards shown to the chooser: what is revealed to everyone, else
    /// the chooser's private inspection. A face-down pile's owner inspected
    /// both piles, but the opponent choosing between them sees only the
    /// face-up one.
    pub fn revealed_objects(&self) -> &[ObjectId] {
        match self {
            Self::OrderLibrary {
                object_ids,
                next,
                end: LibraryEnd::Bottom,
                ..
            } => &object_ids[*next..],
            _ if !self.publicly_revealed().is_empty() => self.publicly_revealed(),
            Self::ChoosePile { face_up, .. } => face_up,
            _ => self
                .library_inspection()
                .map_or(&[], |(_, objects)| objects),
        }
    }
}

/// Front-face resolution casts use the published card-selection action.
fn resolution_cast_action(player: PlayerId, object: ObjectId, cast: CastChoices) -> Action {
    if cast.profile.is_front() {
        Action::SelectCard { player, object }
    } else {
        Action::CastSpell {
            player,
            object,
            profile: cast.profile,
            route: None,
        }
    }
}

/// `player` selects one of the objects; `decline` adds the option to choose none.
fn select_objects(
    player: PlayerId,
    objects: impl IntoIterator<Item = ObjectId>,
    decline: bool,
) -> Vec<Action> {
    objects
        .into_iter()
        .map(|object| Action::SelectCard { player, object })
        .chain(decline.then_some(Action::Decline { player }))
        .collect()
}

/// A resolution paused on a decision.
#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize)]
pub struct SuspendedResolution {
    pub frame: EffectFrame,
    pub decision: Decision,
}

/// A borrowed part of the retained caller chain, not a separate rules program.
#[derive(Clone, Copy)]
pub(crate) enum ResolutionRef<'a> {
    Frame(&'a EffectFrame),
    Decision(&'a Decision),
}

impl SuspendedResolution {
    /// Walk the complete caller chain, outermost first. Projection and private
    /// inspection use this same order across both child scopes and mana costs.
    pub(crate) fn continuation(&self) -> Vec<ResolutionRef<'_>> {
        let mut chain = Vec::new();
        self.append_continuation(&mut chain);
        chain
    }

    fn append_continuation<'a>(&'a self, chain: &mut Vec<ResolutionRef<'a>>) {
        fn completion_chain<'a>(completion: &'a FrameCompletion, out: &mut Vec<ResolutionRef<'a>>) {
            match completion {
                FrameCompletion::Frame(parent)
                | FrameCompletion::Selection(parent)
                | FrameCompletion::Pass(parent)
                | FrameCompletion::ResolutionPayment(parent)
                | FrameCompletion::Connive { frame: parent, .. }
                | FrameCompletion::Event { frame: parent, .. } => frame_chain(parent, out),
                FrameCompletion::Decision(caller)
                | FrameCompletion::DiscardDuringResolution(caller) => {
                    frame_chain(&caller.frame, out);
                    decision_chain(&caller.decision, out);
                }
                FrameCompletion::ManaOutput(output) => {
                    frame_chain(&output.caller, out);
                    if let Some(resume) = &output.resume {
                        decision_chain(resume, out);
                    }
                }
                FrameCompletion::StateBased { next } => completion_chain(next, out),
                FrameCompletion::CostStep { .. }
                | FrameCompletion::Paid { .. }
                | FrameCompletion::Activated { .. }
                | FrameCompletion::EndTurn
                | FrameCompletion::Priority
                | FrameCompletion::Ability(_)
                | FrameCompletion::TurnFaceUp(_)
                | FrameCompletion::PlayLand { .. }
                | FrameCompletion::Continue
                | FrameCompletion::Spell { .. } => {}
            }
        }
        fn frame_chain<'a>(frame: &'a EffectFrame, out: &mut Vec<ResolutionRef<'a>>) {
            completion_chain(&frame.completion, out);
            out.push(ResolutionRef::Frame(frame));
        }
        fn decision_chain<'a>(decision: &'a Decision, out: &mut Vec<ResolutionRef<'a>>) {
            if let Decision::ManaSpend { completion, .. } = decision {
                if let SpendCompletion::Upfront(next) = completion.as_ref() {
                    decision_chain(next, out);
                }
            }
            if let Decision::ManaUpfront {
                resume: Some(parent),
                ..
            }
            | Decision::ManaChoice {
                resume: Some(parent),
                ..
            } = decision
            {
                decision_chain(parent, out);
            }
            out.push(ResolutionRef::Decision(decision));
        }
        frame_chain(&self.frame, chain);
        decision_chain(&self.decision, chain);
    }

    /// Visit every retained `EffectFrame` in the caller chain without allocating.
    pub(crate) fn for_each_frame<'a>(&'a self, visit: &mut impl FnMut(&'a EffectFrame)) {
        fn walk_completion<'a>(
            completion: &'a FrameCompletion,
            visit: &mut impl FnMut(&'a EffectFrame),
        ) {
            match completion {
                FrameCompletion::Frame(parent)
                | FrameCompletion::Selection(parent)
                | FrameCompletion::Pass(parent)
                | FrameCompletion::ResolutionPayment(parent)
                | FrameCompletion::Connive { frame: parent, .. }
                | FrameCompletion::Event { frame: parent, .. } => walk_frame(parent, visit),
                FrameCompletion::Decision(caller)
                | FrameCompletion::DiscardDuringResolution(caller) => {
                    walk_frame(&caller.frame, visit);
                }
                FrameCompletion::ManaOutput(output) => {
                    walk_frame(&output.caller, visit);
                }
                FrameCompletion::StateBased { next } => walk_completion(next, visit),
                FrameCompletion::CostStep { .. }
                | FrameCompletion::Paid { .. }
                | FrameCompletion::Activated { .. }
                | FrameCompletion::EndTurn
                | FrameCompletion::Priority
                | FrameCompletion::Ability(_)
                | FrameCompletion::TurnFaceUp(_)
                | FrameCompletion::PlayLand { .. }
                | FrameCompletion::Continue
                | FrameCompletion::Spell { .. } => {}
            }
        }
        fn walk_frame<'a>(frame: &'a EffectFrame, visit: &mut impl FnMut(&'a EffectFrame)) {
            walk_completion(&frame.completion, visit);
            visit(frame);
        }
        walk_frame(&self.frame, visit);
    }

    /// A child's chooser does not end the retained caller's inspection rights.
    pub(crate) fn decisions(&self) -> impl DoubleEndedIterator<Item = &Decision> {
        self.continuation()
            .into_iter()
            .filter_map(|part| match part {
                ResolutionRef::Decision(decision) => Some(decision),
                ResolutionRef::Frame(_) => None,
            })
    }
}

impl Game {
    /// Outermost first, including the caller saved while a nested spell is cast.
    pub(crate) fn resolution_continuation(&self) -> Vec<ResolutionRef<'_>> {
        let mut parts = Vec::new();
        for suspended in self
            .state
            .cast_caller
            .as_deref()
            .into_iter()
            .chain(self.state.suspended_decision.as_ref())
        {
            suspended.append_continuation(&mut parts);
        }
        parts
    }

    /// Stack entries for resolving abilities in the caller chain, outermost first.
    pub(crate) fn resolving_abilities(&self) -> impl DoubleEndedIterator<Item = PublicId> + '_ {
        self.resolution_continuation()
            .into_iter()
            .filter_map(|part| match part {
                ResolutionRef::Frame(EffectFrame {
                    completion: FrameCompletion::Ability(id),
                    ..
                }) => Some(*id),
                _ => None,
            })
    }

    pub(crate) fn once_each_turn_spent(&self, key: crate::state::ability::AbilityKey) -> bool {
        self.state.turn.ability_uses_this_turn.contains_key(&key)
    }

    /// Record that the exact source took its ability's once-each-turn option.
    pub(crate) fn spend_once_each_turn(&mut self, key: crate::state::ability::AbilityKey) {
        self.state.record_ability_trigger(key);
    }

    pub(crate) fn remaining_selection_mana_value(&self, limit: u8, selected: &[ObjectId]) -> i32 {
        i32::from(limit)
            - selected
                .iter()
                .map(|&id| i32::from(self.object_mana_value(id)))
                .sum::<i32>()
    }

    /// The power a total-power limit counts for `object` (zero off the battlefield).
    fn selection_power(&self, object: ObjectId) -> i32 {
        self.state
            .permanent_of(object)
            .map_or(0, |id| self.characteristics(id).power)
    }

    /// Open the next chooser's selection in an "each player chooses" walk.
    /// A player with no more than `min` eligible objects chooses them all
    /// without a decision. Act on all the choices together, in a child scope
    /// for a selection program or in the current scope for a discard.
    pub(crate) fn walk_selection(
        &mut self,
        mut walk: SelectionWalk,
        effects: Vec<Effect>,
        frame: &mut EffectFrame,
    ) -> Option<Decision> {
        while !walk.waiting.is_empty() {
            let player = walk.waiting.remove(0);
            // "A card from their hand": each chooser's own zone, never the
            // resolving player's.
            let hand_filter = match &walk.from {
                ObjectSelector::Zone(ZoneType::Hand) => Some(CardPredicate::default()),
                ObjectSelector::Matching { of, predicate, .. }
                    if **of == ObjectSelector::Zone(ZoneType::Hand) =>
                {
                    Some((**predicate).clone())
                }
                _ => None,
            }
            .filter(|_| walk.own);
            let pool: Vec<ObjectId> = if let Some(predicate) = &hand_filter {
                self.selection_zone_objects(player, ZoneType::Hand)
                    .into_iter()
                    .filter(|&object| {
                        self.object_matches_predicate(object, predicate, Asker::Frame(frame))
                    })
                    .collect()
            } else {
                self.select(&walk.from, frame)
                    .into_iter()
                    .filter(|object| !walk.chosen.contains(object))
                    .filter(|&object| {
                        !walk.own
                            || self
                                .state
                                .permanent_of(object)
                                .and_then(|id| self.state.permanents[id].as_ref())
                                .is_some_and(|permanent| permanent.controller == player)
                    })
                    .collect()
            };
            let mut bound = |value: &crate::state::ability::EffectValue| {
                self.effect_value_for(value, frame, player).max(0) as usize
            };
            let min = bound(&walk.min);
            let max = walk.max.as_ref().map(&mut bound).unwrap_or(pool.len());
            if pool.len() > min && max > 0 {
                // A power budget is checked per pick against the signed remaining
                // total (`available_selections`), so the whole pool stays offered:
                // a negative-power pick can make room for one over the budget.
                return Some(Decision::SelectObjects {
                    origin: if hand_filter.is_some() {
                        SelectionOrigin::Hand
                    } else {
                        SelectionOrigin::Other
                    },
                    player: if walk.by_you {
                        frame.controller
                    } else {
                        player
                    },
                    from: hand_filter.map(|predicate| {
                        SelectionDomain::Zone(Arc::new(ZoneSelection {
                            owner: player,
                            zone: ZoneType::Hand,
                            predicate,
                        }))
                    }),
                    candidates: pool.clone(),
                    pool,
                    look: None,
                    selected: Vec::new(),
                    max_total_mana_value: None,
                    slots: None,
                    min,
                    max,
                    may: false,
                    distinct_names: false,
                    effects,
                    if_declined: Vec::new(),
                    walk: Some(Box::new(walk)),
                });
            }
            if min > 0 {
                walk.chosen.extend(pool);
            } else {
                walk.unchosen.extend(pool);
            }
        }
        if walk.discard_in_place {
            frame.batch = Some(self.discard_batch(
                EventBinding::ThisWay,
                DiscardCause::effect(frame),
                walk.chosen,
            ));
            return None;
        }
        let SelectionWalk {
            chosen,
            mut unchosen,
            ..
        } = walk;
        unchosen.retain(|object| !chosen.contains(object));
        let mut seen = std::collections::HashSet::new();
        unchosen.retain(|object| seen.insert(*object));
        frame.select_scope(chosen, unchosen, None, effects);
        None
    }

    /// The permanents matching a pending choice's clause, less any exclusions.
    pub(crate) fn choice_candidates(
        &self,
        decision: &Decision,
        asker: Asker<'_>,
    ) -> Vec<PermanentId> {
        let Decision::ChooseObject {
            player,
            clause,
            excluded,
            effect,
            ..
        } = decision
        else {
            return Vec::new();
        };
        if let Effect::ExileMeldPair { partner } = effect.as_ref() {
            return excluded
                .first()
                .copied()
                .and_then(|id| self.permanent_object(id))
                .into_iter()
                .flat_map(|source| self.meld_partners(*player, source, partner))
                .filter_map(|object| self.state.permanent_of(object))
                .collect();
        }
        let attachments = match (effect.as_ref(), asker) {
            (
                Effect::Attach {
                    attachment,
                    what: ObjectSelector::Chosen { .. },
                    ..
                },
                Asker::Frame(frame),
            ) if !matches!(attachment, ObjectSelector::Chosen { .. }) => {
                Some(self.selected_permanents(attachment, frame))
            }
            _ => None,
        };
        let mut candidates = self.clause_permanents(clause, *player, asker);
        // CR 101.2: nobody can choose to sacrifice what can't be sacrificed.
        let sacrificing = matches!(effect.as_ref(), Effect::Sacrifice { .. });
        candidates.retain(|&host| {
            !excluded.contains(&host)
                && (!sacrificing || self.can_be_sacrificed(host))
                && attachments.as_ref().is_none_or(|ids| {
                    ids.iter()
                        .any(|&attachment| self.can_attach_to(attachment, host))
                })
        });
        candidates
    }

    pub(super) fn controls_army(&self, frame: &EffectFrame) -> bool {
        let army = CardPredicate::army_creature();
        self.iter_battlefield_permanents(frame.controller)
            .any(|id| self.permanent_matches_predicate(id, &army, Asker::Frame(frame)))
    }

    /// Temporary native permission to inspect another player's hidden zones.
    /// It ends with the search instruction and never depends on deck disclosure.
    pub(crate) fn searches_private_zones(&self, viewer: PlayerId, owner: PlayerId) -> bool {
        self.state
            .suspended_decision
            .as_ref()
            .is_some_and(|suspended| {
                suspended.decisions().any(|decision| {
                    matches!(decision, Decision::SearchNamed { player, owner: searched, .. }
                    if self.shares_information(viewer, *player) && *searched == owner)
                })
            })
    }

    /// Search permission reveals all cards in the searched zones only to
    /// the chooser; eligibility by name restricts actions, not information.
    pub(crate) fn named_search_objects(
        &self,
        owner: PlayerId,
    ) -> impl Iterator<Item = ObjectId> + '_ {
        [ZoneType::Graveyard, ZoneType::Hand, ZoneType::Library]
            .into_iter()
            .flat_map(move |zone| self.state.zones.zone_objects(zone, owner).iter().copied())
    }

    pub(crate) fn can_stop_named_search(
        &self,
        owner: PlayerId,
        name: Option<&str>,
        remaining: Option<usize>,
        any_number: bool,
    ) -> bool {
        any_number
            || remaining.is_some()
            || !self
                .state
                .zones
                .zone_objects(ZoneType::Graveyard, owner)
                .iter()
                .any(|&object| self.named_search_match(object, name))
    }

    fn named_search_match(&self, object: ObjectId, name: Option<&str>) -> bool {
        self.state.card_of(object).is_some() && name == Some(self.state[object].name.as_str())
    }

    fn object_focus(&self, ids: &[ObjectId]) -> Vec<PublicId> {
        ids.iter().map(|id| self.observed_object_id(*id)).collect()
    }

    /// The current appearances of cards found in a zone, in their order.
    fn card_objects(&self, cards: impl IntoIterator<Item = CardId>) -> Vec<ObjectId> {
        cards
            .into_iter()
            .map(|card| self.state.object_of(card))
            .collect()
    }

    pub(crate) fn suspend_rule_decision(&mut self, decision: Decision) {
        *self.state.suspended_decision_mut() = Some(SuspendedResolution {
            frame: EffectFrame {
                completion: FrameCompletion::Continue,
                ..EffectFrame::new(decision.player(), Vec::new())
            },
            decision,
        });
    }

    /// Finish the instruction's batch before exposing its next decision.
    /// Without a next decision, the frame runs the batch and its remaining effects.
    pub(crate) fn continue_resolution(&mut self, mut frame: EffectFrame, next: Option<Decision>) {
        match next {
            Some(decision) => {
                if let Some(batch) = frame.batch.take() {
                    let child = EffectFrame {
                        batch: Some(batch),
                        ..EffectFrame::new(frame.controller, Vec::new())
                    };
                    self.run_before_decision(child, SuspendedResolution { frame, decision });
                } else {
                    *self.state.suspended_decision_mut() =
                        Some(SuspendedResolution { frame, decision });
                }
            }
            None => self.run_frame(frame),
        }
    }

    /// Run cost effects before making the caller's next decision available.
    /// The caller has already committed its earlier costs; resumption restores
    /// its exact progress instead of invoking the payment entry point again.
    pub(crate) fn run_before_decision(
        &mut self,
        mut child: EffectFrame,
        caller: SuspendedResolution,
    ) {
        child.completion = FrameCompletion::Decision(Box::new(caller));
        self.run_frame(child);
    }

    /// Reach a stable board without granting priority. If an SBA needs a
    /// decision, its frame inherits the interrupted rule's return point.
    fn finish_sbas_before(&mut self, resume: FrameCompletion) -> bool {
        while !self.is_game_over() {
            if matches!(resume, FrameCompletion::EndTurn) {
                self.collect_waiting_triggers();
            }
            match self.perform_state_based_actions() {
                SbaProgress::Stable => return true,
                SbaProgress::Changed => continue,
                SbaProgress::Pending => {
                    self.state
                        .suspended_decision_mut()
                        .as_mut()
                        .expect("pending SBA")
                        .frame
                        .completion
                        .then(resume);
                    return false;
                }
            }
        }
        false
    }

    /// Execute a frame's remaining effects. If an effect suspends for a
    /// decision, park the frame; otherwise finalize the resolution.
    pub(crate) fn run_frame(&mut self, frame: EffectFrame) {
        self.run_payment_frame(frame)
            .expect("only a discard payment resumes an announced cost");
    }

    fn conniver_controller(&self, object: ObjectId) -> Option<PlayerId> {
        match self.lookup_current_permanent(object) {
            Ok(id) => self.state.permanents[id].as_ref().map(|p| p.controller),
            Err(_) => self.object_lki(object).map(|lki| lki.controller),
        }
    }

    pub(super) fn next_conniver(
        &self,
        frame: &mut EffectFrame,
        connivers: Vec<ObjectId>,
    ) -> Option<Decision> {
        // Re-read controllers after each completed connive. Its replacements
        // can change control or move another permanent (CR 701.50b–c).
        let active = self.active_player();
        let (mut active_objects, mut other_objects) = (Vec::new(), Vec::new());
        for object in connivers {
            match self.conniver_controller(object) {
                Some(player) if player == active => active_objects.push(object),
                Some(_) => other_objects.push(object),
                None => {}
            }
        }
        let (player, candidates, others) = if active_objects.is_empty() {
            (self.non_active_player(), other_objects, active_objects)
        } else {
            (active, active_objects, other_objects)
        };
        match candidates.as_slice() {
            [] => None,
            &[object] => {
                self.start_conniver(frame, player, object, others);
                None
            }
            _ => Some(Decision::ChooseConniver {
                player,
                candidates,
                others,
            }),
        }
    }

    fn start_conniver(
        &self,
        frame: &mut EffectFrame,
        controller: PlayerId,
        conniver: ObjectId,
        remaining: Vec<ObjectId>,
    ) {
        if !remaining.is_empty() {
            let child = frame.child_scope(Vec::new());
            let parent = std::mem::replace(frame, child);
            frame.completion = FrameCompletion::Connive {
                frame: Box::new(parent),
                remaining,
            };
        }
        frame.batch = Some(self.event_with_inherited_replacements(
            frame,
            EventBinding::Connive,
            Some(ProposedEvent::Connive {
                conniver,
                controller,
            }),
        ));
    }

    pub(crate) fn run_payment_frame(&mut self, mut frame: EffectFrame) -> Result<(), AgentError> {
        while !self.is_game_over() {
            self.refresh_control();
            self.refresh_visible_cards();
            if let Some(mut batch) = frame.batch.take() {
                let actor = batch.binding.actor().unwrap_or(frame.controller);
                match self.advance_event_batch(&mut batch, Some(actor)) {
                    BatchProgress::Decision(decision) => {
                        frame.batch = Some(batch);
                        *self.state.suspended_decision_mut() = Some(SuspendedResolution {
                            frame,
                            decision: *decision,
                        });
                        return Ok(());
                    }
                    BatchProgress::Complete { results, followups } => {
                        let discarded = batch.discards_into_library(&results);
                        self.bind_event_results(&mut frame, batch, &results);
                        self.refresh_visible_cards();
                        // Cards returning as a linked exile ends are the
                        // instruction's next simultaneous event; its bound
                        // results are already its own.
                        if !followups.is_empty() {
                            frame.batch = Some(self.event_batch(EventBinding::None, followups));
                        }
                        // CR 401.4: cards discarded onto one library together
                        // are ordered by their owner.
                        if discarded.len() > 1 {
                            if let Some(decision) =
                                self.reorder_library_cards(discarded, LibraryEnd::Top, &frame)
                            {
                                *self.state.suspended_decision_mut() =
                                    Some(SuspendedResolution { frame, decision });
                                return Ok(());
                            }
                        }
                        if frame.batch.is_some() {
                            continue;
                        }
                    }
                }
            }
            if frame.iteration.is_some() {
                frame = frame.next_iteration();
                continue;
            }
            self.settle_event_boundary();
            let Some(effect) = frame.queue.pop_front() else {
                if frame.completion.ends_instruction() {
                    self.end_instruction_reveals();
                }
                match frame.completion {
                    FrameCompletion::Event {
                        event,
                        frame: mut parent,
                    } => {
                        if matches!(event, GameEvent::Surveilled { .. }) {
                            parent.this_way = frame.this_way;
                        }
                        self.emit(event);
                        // Capture eligible sources at completion, before a
                        // caller's next instruction can remove them. Matching
                        // enqueues occurrences; it does not grant priority.
                        self.process_game_events();
                        frame = *parent;
                        continue;
                    }
                    FrameCompletion::Frame(parent) | FrameCompletion::Pass(parent) => {
                        frame = *parent;
                        continue;
                    }
                    FrameCompletion::Connive {
                        frame: parent,
                        remaining,
                    } => {
                        frame = *parent;
                        if let Some(decision) = self.next_conniver(&mut frame, remaining) {
                            *self.state.suspended_decision_mut() =
                                Some(SuspendedResolution { frame, decision });
                            return Ok(());
                        }
                        continue;
                    }
                    FrameCompletion::Selection(mut parent) => {
                        if matches!(parent.completion, FrameCompletion::Pass(_))
                            && !frame.moved.is_empty()
                        {
                            parent.moved = frame.moved;
                            parent.moved_from = frame.moved_from;
                        }
                        if parent.iterating_colors {
                            parent.counters_put = frame.counters_put;
                            parent.counters_put_on = frame.counters_put_on;
                        }
                        frame = *parent;
                        continue;
                    }
                    FrameCompletion::ResolutionPayment(parent) => {
                        if !matches!(parent.completion, FrameCompletion::TurnFaceUp(_)) {
                            self.record_public_resolution_payment(frame.controller, &frame.spent);
                        }
                        frame = *parent;
                        continue;
                    }
                    FrameCompletion::Decision(caller) => {
                        *self.state.suspended_decision_mut() = Some(*caller);
                        return Ok(());
                    }
                    FrameCompletion::ManaOutput(output) => {
                        self.complete_mana_output(*output);
                        return Ok(());
                    }
                    FrameCompletion::StateBased { next } => {
                        self.finish_state_based_batch();
                        frame.completion = *next;
                        continue;
                    }
                    FrameCompletion::EndTurn => {
                        if self.finish_sbas_before(FrameCompletion::EndTurn) {
                            self.end_step_for_cleanup();
                        }
                        return Ok(());
                    }
                    FrameCompletion::CostStep { payment, delve } => {
                        return self.resume_cost_step(frame.controller, *payment, delve);
                    }
                    FrameCompletion::DiscardDuringResolution(caller) => {
                        let Decision::Payment(mut payment) = caller.decision else {
                            unreachable!("discard payment")
                        };
                        for &discarded in &frame.this_way {
                            payment
                                .receipt
                                .contribute(discarded, How::Discarded, Toward::Printed);
                        }
                        self.advance_resolution_payment(payment, caller.frame);
                        return Ok(());
                    }
                    FrameCompletion::Paid { player, payment } => {
                        self.commit_spell_payment(player, payment)?;
                        match self.resume_cast_caller() {
                            Some(Some(caller_frame)) => {
                                frame = caller_frame;
                                continue;
                            }
                            Some(None) => return Ok(()),
                            None => {}
                        }
                        self.state.priority_mut().on_non_pass_action();
                        return Ok(());
                    }
                    FrameCompletion::Activated {
                        mut ability,
                        source_after_cost,
                        cycling,
                        exhaust,
                    } => {
                        let activated_from = ability.source_object;
                        // CR 400.7j: a cost that discarded the source finds
                        // the object it became.
                        if let Some(source) =
                            source_after_cost.and_then(|object| self.state.zones.successor(object))
                        {
                            ability.source_object = source;
                        }
                        let ability_id = ability.id;
                        let target = Target::StackAbility(ability.id);
                        let controller = ability.controller;
                        self.emit_targeted(&ability.answers.chosen, target, controller);
                        let loyalty = ability.loyalty_change.map(|change| {
                            GameEvent::LoyaltyAbilityActivated {
                                player: controller,
                                source_object: ability.source_object,
                                counters_removed: (-change).max(0) as u32,
                            }
                        });
                        let cycled = cycling.then_some(GameEvent::CardCycled {
                            object: ability.source_object,
                            player: controller,
                            x: u8::try_from(ability.x).unwrap_or(u8::MAX),
                        });
                        if let Some(target) = self.state.permanent_of(ability.source_object) {
                            use crate::state::payment::{How, Toward};
                            for toward in [Toward::Crew, Toward::Saddle] {
                                for object in ability.paid.contributed(How::Tapped, toward) {
                                    // CR 702.122d, 702.171c: paying the cost crews or
                                    // saddles the permanent.
                                    if toward == Toward::Crew {
                                        self.state.record_crew(object, ability.source_object);
                                    }
                                    if let Some(creature) = self.state.permanent_of(object) {
                                        self.emit_trigger_event(GameEvent::CrewsOrSaddles {
                                            creature,
                                            target,
                                            toward,
                                        });
                                    }
                                }
                            }
                        }
                        let ability =
                            crate::state::stack_object::StackObject::ActivatedAbility(ability);
                        self.presentation_activated(&ability);
                        self.push_to_stack(ability);
                        // CR 602.2b, 601.2i: the ability is activated once on the stack and paid for.
                        if let Some(event) = loyalty {
                            self.emit(event);
                        }
                        self.emit_ability_activated(
                            controller,
                            activated_from,
                            Some(ability_id),
                            |_| exhaust,
                        );
                        if let Some(event) = cycled {
                            self.emit_trigger_event(event);
                        }
                        self.complete_announcement(Announcement::Ability);
                        self.record_public_stack(controller, target);
                        self.state.priority_mut().on_non_pass_action();
                        return Ok(());
                    }
                    FrameCompletion::TurnFaceUp(object) => {
                        if self.state.permanent_of(object).is_some() {
                            self.state[object].turn_face_up();
                        }
                        self.complete_announcement(Announcement::TurnFaceUp);
                        self.state.priority_mut().on_non_pass_action();
                        return Ok(());
                    }
                    FrameCompletion::Continue => return Ok(()),
                    FrameCompletion::PlayLand { card, from } => {
                        let land = self.state.object_of(card);
                        if self.state.zones.zone_of(land) == Some(ZoneType::Battlefield) {
                            self.emit_trigger_event(GameEvent::LandPlayed {
                                player: frame.controller,
                                land,
                                from,
                            });
                            self.process_game_events();
                        }
                        // A land an instruction offered returns to its window.
                        match self.resume_cast_caller() {
                            Some(Some(caller_frame)) => {
                                frame = caller_frame;
                                continue;
                            }
                            Some(None) => return Ok(()),
                            None => {}
                        }
                        self.complete_announcement(Announcement::Land);
                        self.state.priority_mut().on_non_pass_action();
                        return Ok(());
                    }
                    FrameCompletion::Spell { object, attach_to } => {
                        // A spell that exiled itself ("Exile Avatar's Wrath")
                        // has already left the stack (CR 608.2n); the entry
                        // batch always moves a card still on it.
                        if self.state.zones.zone_of(object) == Some(ZoneType::Stack) {
                            let (profile, cast_from, extra_entry_counters, sneak_defender, sneaked) = {
                                let spell = self
                                    .spell_on_stack(object)
                                    .expect("resolving spell on stack");
                                (
                                    spell.profile,
                                    self.state[object]
                                        .is_card()
                                        .then_some(spell.cast_from)
                                        .flatten(),
                                    spell.extra_entry_counters.clone(),
                                    spell.sneak_defender,
                                    spell.spent.was_cast_with(
                                        crate::state::permission::PlayKeyword::Sneak,
                                    ),
                                )
                            };
                            let (to, entry) = if self.state[object].types.is_permanent() {
                                let spell = SpellEntry {
                                    kicked: frame.kicked,
                                    x: frame.x.try_into().expect("spell X fits in cast units"),
                                    payment: self.state[object]
                                        .is_card()
                                        .then(|| frame.spent.clone()),
                                    cast_from,
                                    cast_keyword: frame.spent.cast_keyword(),
                                };
                                (
                                    ZoneType::Battlefield,
                                    ZoneEntry {
                                        attached_to: attach_to,
                                        cast_from,
                                        // CR 702.190b, 508.4a: tapped and attacking
                                        // the returned creature's defender if it is
                                        // still there to be attacked.
                                        tapped: sneaked,
                                        attack_target: sneak_defender.filter(|&defender| {
                                            self.state.combat.is_some()
                                                && self.is_active_player(frame.controller)
                                                && self
                                                    .attack_targets(frame.controller)
                                                    .any(|target| target == defender)
                                        }),
                                        face: EntryFace::played_as(profile, &self.state[object]),
                                        ..ZoneEntry::from_spell(
                                            frame.controller,
                                            spell,
                                            extra_entry_counters.as_deref(),
                                        )
                                    },
                                )
                            } else {
                                (
                                    if profile == SpellProfile::Omen {
                                        ZoneType::Library
                                    } else {
                                        ZoneType::Graveyard
                                    },
                                    crate::flow::proposed_event::ZoneEntry {
                                        resolved_spell: true,
                                        resolving_adventure: (profile == SpellProfile::Adventure)
                                            .then_some(frame.controller),
                                        // CR 702.88a: a card (not a copy) cast from its
                                        // owner's hand.
                                        rebound: (self.state[object].is_card()
                                            && cast_from == Some(ZoneType::Hand)
                                            && self.state[object].owner == frame.controller
                                            && self
                                                .spell_keywords(object, frame.controller)
                                                .has(crate::state::card::Keyword::Rebound))
                                        .then_some(crate::flow::proposed_event::Rebound::Resolving),
                                        ..Default::default()
                                    },
                                )
                            };
                            let binding = if profile == SpellProfile::Omen {
                                EventBinding::Shuffle {
                                    player: self.state[object].owner,
                                }
                            } else {
                                EventBinding::None
                            };
                            frame.batch = Some(self.event_batch(
                                binding,
                                [self.zone_move_proposal(object, to, entry)],
                            ));
                            frame.completion = FrameCompletion::Spell { object, attach_to };
                            continue;
                        }
                        // CR 608.3a: the permanent is the object the spell
                        // became by resolving.
                        if let Some(entered) = self
                            .state
                            .zones
                            .successor(object)
                            .filter(|&entered| self.state.permanent_of(entered).is_some())
                        {
                            if frame
                                .spent
                                .was_cast_with(crate::state::permission::PlayKeyword::Warp)
                            {
                                self.schedule_warp_exile(entered, frame.controller);
                            }
                            if frame
                                .spent
                                .was_cast_with(crate::state::permission::PlayKeyword::Dash)
                            {
                                self.schedule_dash_return(entered, frame.controller);
                            }
                            // A keyword the spell gained from mana spent
                            // on it lasts the turn on the permanent.
                            let gained = frame.spent.keywords_gained();
                            if gained != crate::state::card::Keywords::default() {
                                self.record_continuous(
                                    Some(entered),
                                    None,
                                    frame.controller,
                                    [crate::state::effect::Affected::Object(entered)],
                                    crate::state::effect::Modification::AddKeywords(gained),
                                    crate::state::effect::EffectDuration::EndOfTurn,
                                );
                            }
                        }
                        self.capture_resolution(&frame);
                        self.emit(GameEvent::SpellResolved { object_id: object });
                    }
                    FrameCompletion::Ability(id) => {
                        self.remove_stack_ability(id);
                        self.capture_resolution(&frame);
                    }
                    FrameCompletion::Priority => self.capture_resolution(&frame),
                }
                self.restart_priority_round();
                return Ok(());
            };
            if let Some(decision) = self.execute_frame_effect(&effect, &mut frame) {
                *self.state.suspended_decision_mut() =
                    Some(SuspendedResolution { frame, decision });
                return Ok(());
            }
            // A chosen permanent belongs to the one instruction that ran.
            frame.chosen = None;
        }
        // An instruction ended the game (Felidar Sovereign's win): the spell
        // or ability resolved even though its completion never runs.
        if let Some(coverage) = &mut self.ability_coverage {
            coverage.resolve(&frame);
        }
        Ok(())
    }

    /// Consume the instruction's results once its whole batch has committed.
    /// `results` pair with `batch.events` in order.
    fn bind_event_results(
        &mut self,
        frame: &mut EffectFrame,
        batch: EventBatch,
        results: &[EventResult],
    ) {
        let moved = results.iter().flat_map(|result| result.arrivals());
        let hidden = batch.discards_into_library(results);
        if !hidden.is_empty() {
            frame.hidden_this_way = hidden;
        }
        if matches!(
            batch.binding,
            EventBinding::Moved { .. }
                | EventBinding::OwnSacrifices
                | EventBinding::Exploit { .. }
                | EventBinding::Destroyed
                | EventBinding::Shuffle { .. }
        ) {
            frame.moved.clear();
            let mut departures = Vec::new();
            for (pending, result) in batch.events.iter().zip(results) {
                if !result.committed
                    || (batch.binding == EventBinding::OwnSacrifices
                        && !pending
                            .sacrifice
                            .is_some_and(|(_, player)| player == frame.controller))
                {
                    continue;
                }
                frame.moved.extend(result.arrivals());
                if let (
                    ProposedEvent::ZoneMove {
                        from: Some(ZoneType::Battlefield),
                        ..
                    },
                    Some(departed),
                ) = (&pending.event, result.departed())
                {
                    departures.push(RetainedDeparture::new(departed.id()));
                }
            }
            frame.moved_from = departures.into();
        }
        match batch.binding {
            EventBinding::CountersPut => {
                frame.counters_put = (frame.iterating_colors && frame.counters_put)
                    || results.iter().any(|result| result.committed);
                for (event, result) in batch.events.iter().zip(results) {
                    if let ProposedEvent::CounterChange { target, .. } = event.event {
                        if result.committed && !frame.counters_put_on.contains(&target) {
                            frame.counters_put_on.push(target);
                        }
                    }
                }
            }
            EventBinding::CountersMoved => {
                frame.counters_moved = batch
                    .events
                    .iter()
                    .zip(results)
                    .filter_map(|(event, result)| match event.event {
                        ProposedEvent::CounterChange { delta, .. }
                            if result.committed && delta < 0 =>
                        {
                            Some(-delta)
                        }
                        _ => None,
                    })
                    .sum();
            }
            EventBinding::None
            | EventBinding::Deaths
            | EventBinding::Combat
            | EventBinding::OwnSacrifices
            | EventBinding::Exploit { .. } => {}
            EventBinding::Countered { by, ref exiled } => {
                frame.moved.clear();
                for (event, result) in batch.events.iter().zip(results) {
                    if let (ProposedEvent::ZoneMove { to, .. }, Some(departed)) =
                        (&event.event, result.departed())
                    {
                        let object_id = departed.id();
                        self.emit(GameEvent::SpellCountered { object_id, by });
                        frame.countered += 1;
                        if *to == ZoneType::Exile && exiled.contains(&object_id) {
                            frame.moved.extend(result.arrivals());
                        }
                    }
                }
            }
            EventBinding::Destroyed => frame.moved = moved.collect(),
            EventBinding::LifeLost => {
                frame.life_lost = results.iter().fold(0_i32, |lost, result| {
                    lost.saturating_sub(result.life_delta.min(0))
                });
            }
            EventBinding::LifeExchange { player } => {
                frame.life_lost = batch
                    .events
                    .iter()
                    .zip(results.iter())
                    .filter(|(event, _)| {
                        matches!(event.event, ProposedEvent::LifeChange { player: p, .. } if p == player)
                    })
                    .fold(0_i32, |lost, (_, result)| {
                        lost.saturating_sub(result.life_delta.min(0))
                    });
            }
            EventBinding::Bending { player, kind } => {
                if kind == crate::flow::turn::Bending::Air {
                    for object in moved {
                        self.grant_airbend_cast(object);
                    }
                }
                self.record_bending(player, kind);
            }
            EventBinding::Shuffle { player } => self.shuffle_library(player),
            EventBinding::Created { .. } => frame.created = moved.collect(),
            // The Army creation may have been replaced by something else
            // (CR 701.47a): without an Army there is nothing to choose.
            EventBinding::Amass => {
                if !self.controls_army(frame) {
                    debug_assert!(matches!(frame.queue.front(), Some(Effect::Amass { .. })));
                    frame.queue.pop_front();
                }
            }
            EventBinding::Damage { result: measured } => {
                // Each damage instruction measures its own excess: prevented
                // or redirected damage leaves none, never an earlier one's.
                frame.excess_damage = batch
                    .events
                    .iter()
                    .zip(results)
                    .filter(|(pending, _)| measured.is_none_or(|index| index == pending.ordinal))
                    .filter_map(|(_, result)| result.excess_damage)
                    .next_back()
                    .unwrap_or(0);
                frame.damaged = batch
                    .events
                    .iter()
                    .zip(results)
                    .filter(|(_, result)| result.committed)
                    .filter_map(|(pending, _)| match pending.event {
                        super::proposed_event::ProposedEvent::Damage {
                            target: super::proposed_event::ProposedDamageTarget::Object(object),
                            ..
                        } => Some(object),
                        _ => None,
                    })
                    .collect();
                frame.damaged_players = [false; 2];
                for (pending, result) in batch.events.iter().zip(results) {
                    if let super::proposed_event::ProposedEvent::Damage {
                        target: super::proposed_event::ProposedDamageTarget::Player(player),
                        ..
                    } = pending.event
                    {
                        frame.damaged_players[player.0] |= result.committed;
                    }
                }
                // Kept only for an instruction that asks, so other games'
                // frames are unchanged.
                if frame.damaged_players != [false; 2] && !reads_damaged_players(&frame.queue) {
                    frame.damaged_players = [false; 2];
                }
            }
            EventBinding::Moved { .. } => {
                let is_discard = |event: &super::proposed_event::PendingEvent| matches!(&event.event, super::proposed_event::ProposedEvent::ZoneMove { entry, .. } if entry.discard.is_some());
                if batch.events.iter().any(is_discard) {
                    frame.this_way = results
                        .iter()
                        .zip(&batch.events)
                        .filter(|(_, event)| is_discard(event))
                        .flat_map(|(result, _)| result.arrivals())
                        .collect();
                }
            }
            EventBinding::ThisWay => frame.this_way = moved.collect(),
            EventBinding::Surveil => {
                frame.this_way = moved
                    .filter(|&object| self.state.zones.zone_of(object) == Some(ZoneType::Graveyard))
                    .collect();
                // A pending order choice resumes with the same surveilled cards.
                if let FrameCompletion::Decision(caller) = &mut frame.completion {
                    caller.frame.this_way = std::mem::take(&mut frame.this_way);
                }
            }
            EventBinding::Milled => {
                frame.this_way = moved
                    .filter(|object| {
                        self.state
                            .zones
                            .zone_of(*object)
                            .is_some_and(ZoneType::is_public)
                    })
                    .collect();
            }
            EventBinding::Draw {
                mut owed,
                start,
                applied,
            } => {
                let drawn = self.cards_drawn_by_seat();
                frame.cards_drawn = (0..2)
                    .map(|seat| drawn[seat].saturating_sub(start[seat]))
                    .sum::<u32>() as i32;
                let miracle =
                    batch
                        .events
                        .first()
                        .zip(results.first())
                        .and_then(|(draw, result)| match draw.event {
                            ProposedEvent::Draw { player, .. }
                                if draw.instead.is_none()
                                    && self.state.turn.history[player.0].cards_drawn == 1 =>
                            {
                                self.miracle_reveals(player, result.arrivals().into_iter().next()?)
                            }
                            _ => None,
                        });
                let instead = batch.events.into_iter().next().and_then(|draw| {
                    if let (None, ProposedEvent::Draw { player, .. }, Some(&(next, _))) =
                        (&draw.instead, draw.event, owed.front())
                    {
                        if next == player
                            && self.state.players[player.0].drew_when_empty
                            && self.state.zones.size(ZoneType::Library, player) == 0
                            && !self.draw_replacements(player).any(|candidate| {
                                !frame
                                    .applied_replacements
                                    .as_ref()
                                    .is_some_and(|applied| applied.contains(&candidate.identity))
                            })
                        {
                            // Further failed draws of this run cannot change state (CR 121.4).
                            owed.pop_front();
                        }
                    }
                    draw.instead
                });
                // A replaced draw runs its replacement's instructions first
                // (CR 614.6), then the draws still owed; the batch after them
                // recounts the cards drawn this way, those instructions' included.
                if instead.is_some() || !owed.is_empty() {
                    frame.batch = Some(self.draw_batch(frame, owed, start, applied, false));
                }
                // A replaced draw draws nothing, so at most one of these runs.
                if let Some(child) = instead.map(|instead| *instead).or(miracle) {
                    frame.enter_child(child);
                }
            }
            EventBinding::Connive => {
                let Some(pending) = batch.events.into_iter().next() else {
                    return;
                };
                // This event was replaced (CR 614.6). The replacement's
                // own connive, if any, announces its own completion.
                if let Some(instead) = pending.instead {
                    frame.enter_child(*instead);
                } else if let ProposedEvent::Connive {
                    conniver,
                    controller,
                } = pending.event
                {
                    // Connive still completes when nothing was drawn or
                    // discarded (CR 701.50f).
                    frame.complete_with_event(GameEvent::Connived { player: controller });
                    frame.resolve_for(controller);
                    frame.remember_exact(conniver);
                    frame.queue = vec![
                        Effect::draw_cards(1.into()),
                        Effect::discard(),
                        Effect::If {
                            condition: Box::new(Condition::CardsThisWayMatch(
                                CardPredicate::nonland(),
                            )),
                            then: vec![Effect::put_counters(
                                ObjectSelector::Remembered,
                                CounterKind::PlusOnePlusOne,
                                1,
                            )],
                            otherwise: Vec::new(),
                        },
                    ]
                    .into();
                }
            }
            EventBinding::ExileLinked {
                grantee,
                source,
                until,
                ref terms,
                ..
            } => {
                if let Some(source) = source {
                    for object in moved {
                        self.grant_exile_linked(object, grantee, source, until, (**terms).clone());
                    }
                }
            }
        }
    }

    /// The action space for the pending mid-resolution decision, if any.
    pub(crate) fn suspended_decision_action_space(&self) -> Option<ActionSpace> {
        let suspended = self.state.suspended_decision.as_ref()?;
        let visible = self.visible_objects(self.decision_controller(suspended.decision.player()));
        let source_focus = || {
            visible
                .source_focus(suspended.frame.source())
                .into_iter()
                .collect()
        };
        let entry_focus = |object| visible.focus_id(object).into_iter().collect();
        let space = match &suspended.decision {
            Decision::ChooseConniver {
                player, candidates, ..
            } => ActionSpace {
                player: Some(*player),
                kind: ActionSpaceKind::Modal,
                actions: (0..candidates.len())
                    .map(|mode| Action::ChooseMode {
                        player: *player,
                        mode,
                    })
                    .collect(),
                focus: source_focus(),
            },
            Decision::OrderMeldedCards { player, .. } => ActionSpace {
                player: Some(*player),
                kind: ActionSpaceKind::Modal,
                actions: (0..2)
                    .map(|mode| Action::ChooseMode {
                        player: *player,
                        mode,
                    })
                    .collect(),
                focus: source_focus(),
            },
            Decision::AssignCombatDamage {
                player,
                attacker,
                blocker,
                minimum,
                remaining,
                ..
            } => ActionSpace {
                player: Some(*player),
                kind: ActionSpaceKind::Modal,
                actions: (*minimum..=*remaining)
                    .map(|amount| Action::ChooseMode {
                        player: *player,
                        mode: amount as usize,
                    })
                    .collect(),
                focus: vec![
                    self.observed_object_id(*attacker),
                    self.observed_object_id(*blocker),
                ],
            },
            Decision::OrderReplacement { player, candidates } => ActionSpace {
                player: Some(*player),
                kind: ActionSpaceKind::Modal,
                actions: (0..candidates.len())
                    .filter(|&mode| self.replacement_order_payable(*player, mode))
                    .map(|mode| Action::ChooseMode {
                        player: *player,
                        mode,
                    })
                    .chain(
                        candidates
                            .iter()
                            .any(ReplacementCandidate::is_optional)
                            .then_some(Action::Decline { player: *player }),
                    )
                    .collect(),
                focus: source_focus(),
            },
            Decision::EnterAttacking {
                player,
                object,
                defenders,
            } => ActionSpace {
                player: Some(*player),
                kind: ActionSpaceKind::ChooseTarget,
                focus: entry_focus(*object),
                actions: defenders
                    .iter()
                    .map(|defender| Action::ChooseTarget {
                        player: *player,
                        target: self
                            .attack_target_subject(*defender)
                            .expect("offered defender"),
                    })
                    .collect(),
            },
            Decision::EnterAsCopy {
                player,
                object_id,
                candidates,
                replacement_index: _,
            } => ActionSpace {
                player: Some(*player),
                kind: ActionSpaceKind::ChooseTarget,
                actions: candidates
                    .iter()
                    .map(|target| Action::ChooseTarget {
                        player: *player,
                        target: *target,
                    })
                    .chain([Action::Decline { player: *player }])
                    .collect(),
                focus: entry_focus(*object_id),
            },
            Decision::ChoosePaymentX {
                player, min, max, ..
            } => ActionSpace {
                player: Some(*player),
                kind: ActionSpaceKind::Modal,
                actions: (*min..=max.unwrap_or(u8::MAX))
                    .take_while(|x| {
                        self.can_pay_mana_cost(*player, &ManaCost::default().with_generic(*x))
                    })
                    .map(|x| Action::ChooseMode {
                        player: *player,
                        mode: usize::from(x),
                    })
                    .chain([Action::Decline { player: *player }])
                    .collect(),
                focus: source_focus(),
            },
            Decision::SearchNamed {
                player,
                owner,
                name,
                remaining,
                any_number,
            } => ActionSpace {
                player: Some(*player),
                kind: ActionSpaceKind::LookAndSelect,
                actions: select_objects(
                    *player,
                    self.named_search_objects(*owner).filter(|&object| {
                        *remaining != Some(0) && self.named_search_match(object, name.as_deref())
                    }),
                    self.can_stop_named_search(*owner, name.as_deref(), *remaining, *any_number),
                ),
                focus: source_focus(),
            },
            Decision::ManaUpfront {
                player,
                tap_remaining,
                sacrifice_remaining,
                ..
            } => {
                let (kind, actions) = if *tap_remaining > 0 || *sacrifice_remaining > 0 {
                    (
                        ActionSpaceKind::LookAndSelect,
                        self.mana_chosen_cost_actions(*player, None),
                    )
                } else {
                    (
                        ActionSpaceKind::PayOrNot,
                        self.mana_upfront_actions(*player),
                    )
                };
                ActionSpace {
                    player: Some(*player),
                    kind,
                    actions,
                    focus: source_focus(),
                }
            }
            Decision::Payment(payment) | Decision::Behold(payment) => {
                let player = payment.player;
                let selection = match payment.current() {
                    Some(CostComponent::Discard | CostComponent::DiscardMatching(_)) => {
                        Some((ActionSpaceKind::Discard, source_focus()))
                    }
                    Some(
                        CostComponent::Sacrifice(..)
                        | CostComponent::ReturnToHand(..)
                        | CostComponent::Tap(..)
                        | CostComponent::Exile { .. }
                        | CostComponent::ExileFromGraveyard { .. }
                        | CostComponent::RemoveCounters { .. }
                        | CostComponent::Behold { .. }
                        | CostComponent::Blight(_)
                        | CostComponent::Choose(_),
                    ) => Some((
                        ActionSpaceKind::LookAndSelect,
                        payment.entry.map(entry_focus).unwrap_or_else(source_focus),
                    )),
                    _ => None,
                };
                if let Some((kind, focus)) = selection {
                    let mut actions: Vec<_> = self
                        .payment_object_choices(payment, &suspended.frame)
                        .into_iter()
                        .map(|object| Action::SelectCard { player, object })
                        .collect();
                    if payment.can_decline() {
                        actions.push(Action::Decline { player });
                    }
                    return Some(ActionSpace {
                        player: Some(player),
                        kind,
                        actions,
                        focus,
                    });
                }
                if let Some(CostComponent::AnyOf(branches)) = payment.current() {
                    let mut actions: Vec<_> = branches
                        .iter()
                        .enumerate()
                        .filter(|(_, branch)| {
                            self.can_pay_payment_branch(payment, &suspended.frame, branch)
                        })
                        .map(|(mode, _)| Action::ChooseMode { player, mode })
                        .collect();
                    if payment.can_decline() {
                        actions.push(Action::Decline { player });
                    }
                    return Some(ActionSpace {
                        player: Some(player),
                        kind: ActionSpaceKind::Modal,
                        actions,
                        focus: source_focus(),
                    });
                }
                let tail_payable = self.can_pay_remaining_tail(payment, &suspended.frame);
                let payable = match payment.current() {
                    Some(CostComponent::Life(life)) => {
                        tail_payable && self.can_pay_life(player, *life)
                    }
                    Some(CostComponent::GetCounters(..) | CostComponent::DiscardHand) => {
                        tail_payable
                    }
                    Some(component @ CostComponent::DiscardAtRandom) => {
                        tail_payable
                            && self.can_pay_component(
                                player,
                                None,
                                &suspended.frame,
                                component,
                                &payment.receipt,
                            )
                    }
                    Some(CostComponent::Source(How::Tapped)) => {
                        tail_payable
                            && self
                                .resolving_tap_source(payment, &suspended.frame)
                                .is_some()
                    }
                    Some(CostComponent::Mana { cost, help }) => {
                        let permissions = payment.mana_permissions(*help, cost);
                        if self.automatic_mana_payment(player)
                            && payment.can_decline()
                            && !self.offers_life_for_mana(player, cost)
                        {
                            tail_payable
                                && self.payable_with_help(
                                    player,
                                    &self.pooled_mana(player),
                                    cost,
                                    permissions,
                                )
                        } else {
                            return Some(ActionSpace {
                                player: Some(player),
                                kind: if payment.waterbends() {
                                    ActionSpaceKind::Waterbend
                                } else {
                                    ActionSpaceKind::PayOrNot
                                },
                                actions: self.resolution_mana_actions(
                                    player,
                                    payment,
                                    cost,
                                    permissions,
                                    tail_payable,
                                ),
                                focus: source_focus(),
                            });
                        }
                    }
                    _ => unreachable!("unexpected resolution payment component"),
                };
                let mut actions = Vec::new();
                if payable {
                    actions.push(Action::PayCost { player });
                }
                if payment.can_decline() {
                    actions.push(Action::Decline { player });
                }
                ActionSpace {
                    player: Some(player),
                    kind: ActionSpaceKind::PayOrNot,
                    actions,
                    focus: source_focus(),
                }
            }
            Decision::ManaSpend { player, cost, .. } => ActionSpace {
                player: Some(*player),
                kind: ActionSpaceKind::Modal,
                focus: source_focus(),
                actions: self
                    .mana_spend_choices(*player, cost)
                    .iter()
                    .enumerate()
                    .map(|(mode, _)| Action::ChooseMode {
                        player: *player,
                        mode,
                    })
                    .collect(),
            },
            Decision::ManaChoice {
                player, choices, ..
            } => ActionSpace {
                player: Some(*player),
                kind: ActionSpaceKind::Modal,
                focus: source_focus(),
                actions: self.mana_choice_actions(*player, choices),
            },
            Decision::ChooseObject {
                player, optional, ..
            } => ActionSpace {
                player: Some(*player),
                kind: ActionSpaceKind::LookAndSelect,
                actions: select_objects(
                    *player,
                    self.choice_candidates(&suspended.decision, Asker::Frame(&suspended.frame))
                        .into_iter()
                        .map(|id| self.state.permanents[id].as_ref().unwrap().object),
                    *optional,
                ),
                focus: source_focus(),
            },
            Decision::Retarget {
                player,
                object,
                chosen,
                may_keep,
            } => {
                let (changes, keep) = self.retarget_offer(object, chosen, *may_keep);
                ActionSpace {
                    player: Some(*player),
                    kind: ActionSpaceKind::ChooseTarget,
                    actions: changes
                        .into_iter()
                        .map(|target| Action::ChooseTarget {
                            player: *player,
                            target,
                        })
                        .chain(keep.then_some(Action::Decline { player: *player }))
                        .collect(),
                    focus: source_focus(),
                }
            }
            Decision::DistributeCounters { player, .. } => ActionSpace {
                player: Some(*player),
                kind: ActionSpaceKind::LookAndSelect,
                actions: self
                    .tapped_opponent_creatures(*player)
                    .into_iter()
                    .map(|id| Action::SelectCard {
                        player: *player,
                        object: self.state.permanents[id].as_ref().unwrap().object,
                    })
                    .collect(),
                focus: source_focus(),
            },
            Decision::DiscardFromRevealedHand {
                player, optional, ..
            } => ActionSpace {
                player: Some(*player),
                kind: ActionSpaceKind::Discard,
                actions: select_objects(
                    *player,
                    self.card_objects(self.revealed_hand_candidates(&suspended.decision)),
                    *optional,
                ),
                focus: source_focus(),
            },
            Decision::ExileLinked { player, up_to, .. } => {
                let cards =
                    self.card_objects(self.linked_exile_candidates(
                        &suspended.decision,
                        Asker::Frame(&suspended.frame),
                    ));
                ActionSpace {
                    player: Some(*player),
                    kind: ActionSpaceKind::LookAndSelect,
                    focus: self.object_focus(&cards),
                    actions: select_objects(*player, cards, *up_to),
                }
            }
            Decision::CastDuringResolution { player, offer, .. } => {
                let candidates = self.resolution_cast_candidates(*player, offer);
                let lands = self.resolution_land_candidates(*player, offer);
                let cards: Vec<_> = candidates
                    .iter()
                    .map(|&(object, _)| object)
                    .chain(lands.iter().map(|&(object, _)| object))
                    .collect();
                let actions = candidates
                    .into_iter()
                    .map(|(object, cast)| resolution_cast_action(*player, object, cast))
                    .chain(lands.into_iter().map(|(object, profile)| Action::PlayLand {
                        player: *player,
                        object,
                        profile,
                        route: None,
                    }))
                    .chain([Action::Decline { player: *player }])
                    .collect();
                ActionSpace {
                    player: Some(*player),
                    kind: ActionSpaceKind::LookAndSelect,
                    focus: self.object_focus(&cards),
                    actions,
                }
            }
            Decision::OpponentSplitsRevealed {
                player,
                revealed,
                chosen,
                ..
            } => {
                let open: Vec<ObjectId> = revealed
                    .iter()
                    .copied()
                    .filter(|object| !chosen.contains(object))
                    .collect();
                ActionSpace {
                    player: Some(*player),
                    kind: ActionSpaceKind::LookAndSelect,
                    focus: self.object_focus(&open),
                    actions: select_objects(*player, open, false),
                }
            }
            Decision::OrderLibrary {
                player,
                object_ids,
                next,
                ..
            }
            | Decision::OrderSpellCopies {
                player,
                recipients: object_ids,
                next,
                ..
            } => ActionSpace {
                player: Some(*player),
                kind: ActionSpaceKind::LookAndSelect,
                actions: select_objects(*player, object_ids[*next..].iter().copied(), false),
                focus: self.object_focus(&object_ids[*next..]),
            },
            Decision::Discard {
                player, selected, ..
            } => ActionSpace {
                player: Some(*player),
                kind: ActionSpaceKind::Discard,
                actions: select_objects(
                    *player,
                    self.discard_candidates(*player, None)
                        .filter(|object| !selected.contains(object)),
                    false,
                ),
                focus: source_focus(),
            },

            decision @ Decision::SelectObjects {
                player,
                selected,
                min,
                may,
                ..
            } => {
                let object_ids: Vec<_> = self.available_selections(decision).collect();
                ActionSpace {
                    player: Some(*player),
                    kind: ActionSpaceKind::LookAndSelect,
                    actions: select_objects(
                        *player,
                        object_ids.iter().copied(),
                        selected.len() >= *min || (*may && selected.is_empty()),
                    ),
                    focus: self.object_focus(&object_ids),
                }
            }
            Decision::AttachOnEntry {
                player,
                aura,
                candidates,
            } => ActionSpace {
                player: Some(*player),
                kind: ActionSpaceKind::ChooseTarget,
                actions: candidates
                    .iter()
                    .map(|&target| Action::ChooseTarget {
                        player: *player,
                        target,
                    })
                    .collect(),
                focus: self.object_focus(&[*aura]),
            },
            Decision::EachPlayerMay {
                player, effects, ..
            } => ActionSpace {
                player: Some(*player),
                kind: ActionSpaceKind::Modal,
                // A player who cannot discard cannot choose to (CR 608.2d), so
                // "each player who doesn't" still catches them.
                actions: (!(effects.iter().any(|e| matches!(e, Effect::Discard { .. }))
                    && self
                        .state
                        .zones
                        .zone_objects(ZoneType::Hand, *player)
                        .is_empty()))
                .then_some(Action::ChooseMode {
                    player: *player,
                    mode: 0,
                })
                .into_iter()
                .chain(std::iter::once(Action::Decline { player: *player }))
                .collect(),
                focus: source_focus(),
            },
            Decision::Proliferate {
                player, candidates, ..
            } => ActionSpace {
                player: Some(*player),
                kind: ActionSpaceKind::ChooseTarget,
                actions: candidates
                    .iter()
                    .map(|&target| Action::ChooseTarget {
                        player: *player,
                        target,
                    })
                    .chain(std::iter::once(Action::Decline { player: *player }))
                    .collect(),
                focus: source_focus(),
            },
            Decision::ManifestDread { player, looked } => ActionSpace {
                player: Some(*player),
                kind: ActionSpaceKind::LookAndSelect,
                actions: select_objects(*player, looked.iter().copied(), false),
                focus: self.object_focus(looked),
            },
            Decision::Surveil {
                player,
                looked,
                graveyard,
            } => {
                let remaining: Vec<_> = looked
                    .iter()
                    .copied()
                    .filter(|object_id| !graveyard.contains(object_id))
                    .collect();
                ActionSpace {
                    player: Some(*player),
                    kind: ActionSpaceKind::LookAndSelect,
                    actions: select_objects(*player, remaining.iter().copied(), true),
                    focus: self.object_focus(&remaining),
                }
            }
            Decision::Scry {
                player, remaining, ..
            } => ActionSpace {
                player: Some(*player),
                kind: ActionSpaceKind::Scry,
                actions: remaining
                    .iter()
                    .flat_map(|object_id| {
                        [false, true].map(|to_bottom| Action::ScryCard {
                            player: *player,
                            object: *object_id,
                            to_bottom,
                        })
                    })
                    .collect(),
                focus: self.object_focus(remaining),
            },
            Decision::OrderEntryChoices { player, questions } => ActionSpace {
                kind: ActionSpaceKind::Modal,
                player: Some(*player),
                focus: questions
                    .iter()
                    .filter_map(|q| visible.focus_id(q.entrant()))
                    .collect(),
                actions: (0..questions.len())
                    .map(|mode| Action::ChooseMode {
                        player: *player,
                        mode,
                    })
                    .collect(),
            },
            decision @ (Decision::ChooseEntryValue { player, scope, .. }
            | Decision::NameCard { player, scope, .. }) => ActionSpace {
                player: Some(*player),
                kind: ActionSpaceKind::Modal,
                focus: match decision {
                    Decision::ChooseEntryValue { question, .. }
                    | Decision::NameCard {
                        after: AfterNaming::Entry { question },
                        ..
                    } => question
                        .object
                        .map(entry_focus)
                        .unwrap_or_else(source_focus),
                    _ => source_focus(),
                },
                actions: (0..scope.option_count())
                    .map(|mode| Action::ChooseMode {
                        player: *player,
                        mode,
                    })
                    .collect(),
            },
            Decision::PartitionPiles { player, .. } | Decision::ChoosePile { player, .. } => {
                let focus = match &suspended.decision {
                    Decision::PartitionPiles { looked, next, .. } => {
                        self.object_focus(&looked[*next..=*next])
                    }
                    _ => source_focus(),
                };
                ActionSpace {
                    player: Some(*player),
                    kind: ActionSpaceKind::Modal,
                    actions: (0..2)
                        .map(|mode| Action::ChooseMode {
                            player: *player,
                            mode,
                        })
                        .collect(),
                    focus,
                }
            }
            Decision::ChooseOption { player, options } => ActionSpace {
                player: Some(*player),
                kind: ActionSpaceKind::Modal,
                actions: (0..options.len())
                    .map(|mode| Action::ChooseMode {
                        player: *player,
                        mode,
                    })
                    .collect(),
                focus: source_focus(),
            },
            Decision::LegendRule { player, groups, .. } => ActionSpace {
                player: Some(*player),
                kind: ActionSpaceKind::LegendRule,
                actions: select_objects(*player, groups[0].iter().copied(), false),
                focus: self.object_focus(&groups[0]),
            },
            Decision::Learn { player } => {
                let mut actions: Vec<Action> = self
                    .state
                    .zone_cards(ZoneType::Hand, *player)
                    .map(|card| Action::LearnDiscard {
                        player: *player,
                        object: self.state.object_of(card),
                    })
                    .collect();
                actions.extend(
                    self.outside_game_candidates(
                        *player,
                        &CardPredicate::subtype("Lesson"),
                        Asker::Rules,
                    )
                    .into_iter()
                    .map(|object| Action::LearnTakeLesson {
                        player: *player,
                        object,
                    }),
                );
                actions.push(Action::Decline { player: *player });
                ActionSpace {
                    player: Some(*player),
                    kind: ActionSpaceKind::Learn,
                    actions,
                    focus: source_focus(),
                }
            }
        };
        Some(space)
    }

    /// Run the instructions that read the color `mana` was added as.
    fn run_color_suffix(
        &mut self,
        player: PlayerId,
        source: Option<ObjectId>,
        mana: &crate::state::mana::Mana,
        then: Vec<Effect>,
    ) {
        let color = crate::state::mana::Color::COLORS
            .into_iter()
            .find(|&color| mana.mana[color as usize] > 0);
        if let (Some(color), false) = (color, then.is_empty()) {
            let mut child = EffectFrame::new(player, then);
            child.bind_source(source, source);
            child.chosen_value = Some(Box::new(ValueChoice::Color(color)));
            child.completion = FrameCompletion::Continue;
            self.run_frame(child);
        }
    }

    /// The board a pending color choice would leave, when the choice also
    /// changes it: a source that becomes the color it added can then be
    /// convoked for that color. Payability is read from this board.
    pub(super) fn after_color_suffix(&self, mana: &crate::state::mana::Mana) -> Option<Game> {
        let Decision::ManaChoice {
            player,
            production: ManaProduction::Output { source, then, .. },
            ..
        } = &self.state.suspended_decision.as_ref()?.decision
        else {
            return None;
        };
        if then.is_empty() {
            return None;
        }
        let (player, source, then) = (*player, *source, then.clone());
        let mut probe = self.fork_unobserved();
        let mut suspended = probe.state.suspended_decision_mut().take()?;
        probe.run_color_suffix(player, source, mana, then);
        if let Decision::ManaChoice {
            production: ManaProduction::Output { then, .. },
            ..
        } = &mut suspended.decision
        {
            then.clear();
        }
        *probe.state.suspended_decision_mut() = Some(suspended);
        Some(probe)
    }

    /// Apply a mana mode and retain its next decision, before advancing the caller.
    pub(super) fn apply_mana_choice(&mut self, mut suspended: SuspendedResolution, mode: usize) {
        let Decision::ManaChoice {
            player,
            choices,
            production,
            resume,
        } = &mut suspended.decision
        else {
            unreachable!("expected a mana choice");
        };
        let mana = &choices[mode];
        let player = *player;
        // A priority activation has no enclosing payment or suspended
        // caller. Each output choice also owns the fixed bonuses it adds.
        let before = (resume.is_none()
            && self.pending_choice.is_none()
            && self.mana_capture(player).is_some())
        .then(|| self.state.players[player.0].mana_pool.total());
        let origin = match production {
            ManaProduction::Output { source, .. } => *source,
            ManaProduction::Bonus { source, .. } => Some(*source),
        }
        .map(|source| self.mana_origin(source));
        self.state.mana_pool_mut(player).add(mana, origin);
        if let ManaProduction::Output { source, then, .. } = production {
            self.run_color_suffix(player, *source, mana, std::mem::take(then));
        }
        if let Some(sink) = &mut self.ability_coverage {
            let key = match production {
                ManaProduction::Output { source, .. } => {
                    source.and_then(|object| sink.mana_output.remove(&object))
                }
                ManaProduction::Bonus { .. } => sink.mana_bonus.take(),
            };
            if let Some(key) = key {
                sink.mana(key);
            }
        }
        // The output is produced: its triggered mana abilities
        // trigger now (CR 106.12a) and resolve at once (CR 605.4a).
        let next = match production {
            ManaProduction::Output {
                source: Some(source),
                tapped: Some(tapped),
                ..
            } => {
                let bonuses = self.production_bonuses(player, tapped);
                self.resolve_mana_bonuses(player, *source, mana, bonuses, resume.take())
            }
            ManaProduction::Output { .. } => resume.take(),
            ManaProduction::Bonus {
                tapped,
                produced,
                pending,
                ..
            } => self.resolve_mana_bonuses(
                player,
                *tapped,
                produced,
                std::mem::take(pending),
                resume.take(),
            ),
        };
        if let Some(before) = before {
            let produced = self.state.players[player.0].mana_pool.total() - before;
            self.mana_capture(player).unwrap().float(produced);
        }
        if let Some(next) = next {
            suspended.decision = *next;
            *self.state.suspended_decision_mut() = Some(suspended);
        }
    }

    pub(super) fn apply_replacement_order(
        &mut self,
        mut suspended: SuspendedResolution,
        mode: usize,
    ) -> Result<(), AgentError> {
        let Decision::OrderReplacement { candidates, .. } = &suspended.decision else {
            unreachable!("expected a replacement order");
        };
        let Some(candidate) = candidates.get(mode) else {
            *self.state.suspended_decision_mut() = Some(suspended);
            return Err(AgentError("illegal replacement".into()));
        };
        self.choose_replacement(
            suspended
                .frame
                .batch
                .as_mut()
                .expect("retained event batch"),
            candidate,
        );
        self.run_payment_frame(suspended.frame)
    }

    /// Feed a player action into the pending mid-resolution decision.
    pub(crate) fn execute_decision_action(&mut self, action: &Action) -> Result<(), AgentError> {
        let Some(suspended) = &self.state.suspended_decision else {
            return Err(AgentError("no pending decision".to_string()));
        };

        if action.player() != suspended.decision.player() {
            return Err(AgentError("wrong player for pending decision".to_string()));
        }

        // Validate while the full continuation is still attached, so the
        // payment model sees every reserved source and remaining obligation.
        if let (
            Decision::OrderReplacement { player, candidates },
            Action::ChooseMode { mode, .. },
        ) = (&suspended.decision, action)
        {
            if candidates.get(*mode).is_none() {
                return Err(AgentError("illegal replacement".into()));
            }
            if !self.replacement_order_payable(*player, *mode) {
                return Err(AgentError(
                    "replacement order cannot complete the payment".into(),
                ));
            }
        }
        if let (
            Decision::ManaChoice {
                player, choices, ..
            },
            Action::ChooseMode { mode, .. },
        ) = (&suspended.decision, action)
        {
            if choices.get(*mode).is_none() {
                return Err(AgentError("illegal mana color".into()));
            }
            if !self.mana_choice_completes_payment(*player, *mode) {
                return Err(AgentError("mana color cannot complete the payment".into()));
            }
        }
        match (&suspended.decision, action) {
            (
                Decision::ManaUpfront {
                    player,
                    tap_remaining: 0,
                    sacrifice_remaining: 0,
                    ..
                },
                action,
            ) => match action {
                Action::PayCost { .. } => return self.pay_mana_upfront(*player),
                Action::ChooseMode { mode, .. } => {
                    return self.pay_mana_upfront_life(*player, *mode)
                }
                _ => {}
            },
            (Decision::Payment(payment), Action::ChooseMode { mode, .. })
                if matches!(payment.current(), Some(CostComponent::Mana { .. })) =>
            {
                let choice = self.resolution_life_payment(payment, &suspended.frame, *mode)?;
                let suspended = self.state.suspended_decision_mut().take().unwrap();
                let Decision::Payment(mut payment) = suspended.decision else {
                    unreachable!()
                };
                choice.apply(&mut payment.owed);
                payment.committed = true;
                if matches!(payment.current(), Some(CostComponent::Mana { cost, .. }) if cost.mana_value == 0)
                {
                    self.advance_resolution_payment(payment, suspended.frame);
                } else {
                    *self.state.suspended_decision_mut() = Some(SuspendedResolution {
                        decision: Decision::Payment(payment),
                        frame: suspended.frame,
                    });
                }
                return Ok(());
            }
            _ => {}
        }
        if let (
            Decision::ManaUpfront {
                tap_remaining,
                sacrifice_remaining,
                ..
            },
            Action::SelectCard {
                player,
                object: object_id,
            },
        ) = (&suspended.decision, action)
        {
            if *tap_remaining > 0 || *sacrifice_remaining > 0 {
                return self.pay_mana_chosen_cost(*player, *object_id);
            }
        }
        if let (Decision::ManaSpend { .. }, Action::ChooseMode { mode, .. }) =
            (&suspended.decision, action)
        {
            return self.advance_mana_spend(Some(*mode));
        }
        let mut suspended = self.state.suspended_decision_mut().take().unwrap();
        if let (Decision::SelectObjects { selected, max, .. }, Action::SelectCard { object, .. }) =
            (&suspended.decision, action)
        {
            if selected.len() >= *max
                || !self
                    .available_selections(&suspended.decision)
                    .any(|id| id == *object)
            {
                *self.state.suspended_decision_mut() = Some(suspended);
                return Err(AgentError("not an available selection candidate".into()));
            }
        }
        match (&mut suspended.decision, action) {
            (Decision::EnterAttacking { defenders, .. }, Action::ChooseTarget { target, .. })
                if let Some(defender) = defenders
                    .iter()
                    .copied()
                    .find(|&d| self.attack_target_subject(d) == Some(*target)) =>
            {
                let batch = suspended
                    .frame
                    .batch
                    .as_mut()
                    .expect("attacking token entry batch");
                if let crate::flow::proposed_event::ProposedEvent::ZoneMove { entry, .. } =
                    &mut batch.events[batch.cursor].event
                {
                    entry.attack_target = Some(defender);
                }
                self.run_frame(suspended.frame);
                Ok(())
            }
            (
                Decision::EnterAsCopy {
                    candidates,
                    replacement_index,
                    ..
                },
                choice,
            ) => {
                let of = match choice {
                    Action::ChooseTarget { target, .. } if candidates.contains(target) => {
                        Some(*target)
                    }
                    Action::Decline { .. } => None,
                    _ => {
                        *self.state.suspended_decision_mut() = Some(suspended);
                        return Err(AgentError("illegal object to copy".into()));
                    }
                };
                let mut batch = suspended.frame.batch.take().expect("retained event batch");
                self.choose_entry_copy(&mut batch, *replacement_index, of);
                suspended.frame.batch = Some(batch);
                self.run_frame(suspended.frame);
                Ok(())
            }
            (
                Decision::ChooseConniver {
                    player,
                    candidates,
                    others,
                },
                Action::ChooseMode { mode, .. },
            ) if *mode < candidates.len() => {
                let conniver = candidates.remove(*mode);
                candidates.append(others);
                self.start_conniver(
                    &mut suspended.frame,
                    *player,
                    conniver,
                    std::mem::take(candidates),
                );
                self.run_frame(suspended.frame);
                Ok(())
            }
            (Decision::OrderMeldedCards { .. }, Action::ChooseMode { mode, .. }) if *mode < 2 => {
                let batch = suspended
                    .frame
                    .batch
                    .as_mut()
                    .expect("retained meld departure");
                batch.events[batch.cursor].second_card_first = Some(*mode == 1);
                self.run_frame(suspended.frame);
                Ok(())
            }
            (
                Decision::AssignCombatDamage {
                    pass,
                    minimum,
                    remaining,
                    assigned,
                    ..
                },
                Action::ChooseMode { mode, .. },
            ) => {
                let Some(amount) = i32::try_from(*mode)
                    .ok()
                    .filter(|v| (*minimum..=*remaining).contains(v))
                else {
                    *self.state.suspended_decision_mut() = Some(suspended);
                    return Err(AgentError("illegal combat damage assignment".into()));
                };
                let mut amounts = assigned.clone();
                amounts.push(amount);
                self.assign_combat_damage(suspended.frame, *pass, amounts);
                Ok(())
            }
            (Decision::OrderEntryChoices { questions, .. }, Action::ChooseMode { mode, .. }) => {
                if *mode >= questions.len() {
                    *self.state.suspended_decision_mut() = Some(suspended);
                    return Err(AgentError("unknown entering object".into()));
                }
                suspended.decision = self.begin_member_question(
                    suspended.frame.batch.as_mut().expect("entry batch"),
                    questions.swap_remove(*mode),
                );
                *self.state.suspended_decision_mut() = Some(suspended);
                Ok(())
            }
            (
                Decision::ChooseEntryValue {
                    player,
                    question,
                    scope,
                    bid,
                },
                Action::ChooseMode { mode, .. },
            ) => {
                use crate::state::{
                    card::ValueChoiceKind, mana::Color, permanent::ValueChoice,
                    subtype::creature_type_names,
                };
                match scope.option(*mode) {
                    Some(NameOption::Group(child)) => {
                        *scope = child;
                        *self.state.suspended_decision_mut() = Some(suspended);
                    }
                    Some(NameOption::Name(row)) if bid.is_some() => {
                        let life = row as u32;
                        if !self.can_pay_life(*player, life) {
                            *self.state.suspended_decision_mut() = Some(suspended);
                            return Err(AgentError("unpayable life".into()));
                        }
                        let bid = bid.as_mut().expect("guarded");
                        if life > 0 {
                            self.change_life(*player, -(life as i32));
                            bid.totals[player.0] += life;
                            bid.passes = 0;
                        } else {
                            bid.passes += 1;
                        }
                        if usize::from(bid.passes) >= self.state.players.len() {
                            let events = (0..self.state.players.len())
                                .filter(|&seat| bid.totals[seat] > 0)
                                .map(|seat| ProposedEvent::CreateTokens {
                                    definition: Box::new(
                                        super::proposed_event::TokenSource::Registered {
                                            key: bid.token.clone(),
                                            base_pt: None,
                                        },
                                    ),
                                    controller: PlayerId(seat),
                                    count: bid.totals[seat] as i32,
                                    added: None,
                                    entry: ZoneEntry::default(),
                                })
                                .collect::<Vec<_>>();
                            suspended.frame.batch =
                                Some(self.event_batch(
                                    EventBinding::Created { attacking: false },
                                    events,
                                ));
                            self.run_frame(suspended.frame);
                        } else {
                            *player = self.next_player(*player);
                            let Decision::ChooseEntryValue { scope: next, .. } =
                                question.clone().decision(self, *player)
                            else {
                                unreachable!("life questions are entry values")
                            };
                            *scope = next;
                            *self.state.suspended_decision_mut() = Some(suspended);
                        }
                    }
                    Some(NameOption::Name(row)) => {
                        if question.kind == ValueChoiceKind::Riot {
                            suspended
                                .frame
                                .batch
                                .as_mut()
                                .expect("entry batch")
                                .answer_riot(row == 0, *player);
                            self.run_frame(suspended.frame);
                            return Ok(());
                        }
                        let value = match &question.kind {
                            ValueChoiceKind::Color => ValueChoice::Color(Color::COLORS[row]),
                            ValueChoiceKind::Opponent => {
                                ValueChoice::Opponent(self.next_player(*player))
                            }
                            ValueChoiceKind::CreatureType => {
                                ValueChoice::CreatureType(creature_type_names()[row].into())
                            }
                            ValueChoiceKind::LorwynCreatureType => ValueChoice::CreatureType(
                                crate::state::subtype::LORWYN_CREATURE_TYPES[row].into(),
                            ),
                            ValueChoiceKind::Number { min, .. } => {
                                ValueChoice::Number(u32::from(*min) + row as u32)
                            }
                            ValueChoiceKind::LifeToPay => {
                                let life = row as u32;
                                if !self.can_pay_life(*player, life) {
                                    *self.state.suspended_decision_mut() = Some(suspended);
                                    return Err(AgentError("unpayable life".into()));
                                }
                                if life > 0 {
                                    self.change_life(*player, -(life as i32));
                                }
                                ValueChoice::Number(life)
                            }
                            ValueChoiceKind::NoncreatureCardType => ValueChoice::CardType(
                                crate::state::card::CardType::NONCREATURE[row],
                            ),
                            ValueChoiceKind::BasicLandType => ValueChoice::BasicLandType(
                                crate::state::subtype::BASIC_LAND_TYPES[row].into(),
                            ),
                            ValueChoiceKind::Parity => {
                                ValueChoice::Parity(crate::state::permanent::Parity::ALL[row])
                            }
                            ValueChoiceKind::Riot => unreachable!("riot answers apply directly"),
                            ValueChoiceKind::AnchorWord(words) => {
                                ValueChoice::AnchorWord(words[row].clone())
                            }
                            ValueChoiceKind::CardName { .. } => {
                                unreachable!("card naming has its own vocabulary")
                            }
                        };
                        suspended.frame.bind_chosen_value(question.object, value);
                        self.run_frame(suspended.frame);
                    }
                    None => {
                        *self.state.suspended_decision_mut() = Some(suspended);
                        return Err(AgentError("entry choice out of range".into()));
                    }
                }
                Ok(())
            }
            (Decision::OrderReplacement { candidates, .. }, Action::Decline { .. })
                if candidates.iter().any(ReplacementCandidate::is_optional) =>
            {
                let candidates = std::mem::take(candidates);
                let mut batch = suspended.frame.batch.take().expect("retained event batch");
                self.decline_replacement(&mut batch, &candidates);
                suspended.frame.batch = Some(batch);
                self.run_payment_frame(suspended.frame)
            }
            (Decision::OrderReplacement { .. }, Action::ChooseMode { mode, .. }) => {
                self.apply_replacement_order(suspended, *mode)
            }
            (
                Decision::ChoosePaymentX {
                    player,
                    min,
                    max,
                    if_paid,
                },
                Action::ChooseMode { mode, .. },
            ) => {
                let x = u8::try_from(*mode).ok();
                let Some(x) = x.filter(|x| {
                    *x >= *min
                        && max.is_none_or(|max| *x <= max)
                        && self.can_pay_mana_cost(*player, &ManaCost::default().with_generic(*x))
                }) else {
                    *self.state.suspended_decision_mut() = Some(suspended);
                    return Err(AgentError("unpayable X".into()));
                };
                suspended.frame.x = i32::from(x);
                let payment = PaymentProgress::new(
                    *player,
                    vec![CostComponent::mana(ManaCost::default().with_generic(x))],
                    std::mem::take(if_paid),
                    Vec::new(),
                );
                self.continue_resolution(suspended.frame, Some(Decision::Payment(payment)));
                Ok(())
            }
            (Decision::ChoosePaymentX { .. }, Action::Decline { .. }) => {
                self.run_frame(suspended.frame);
                Ok(())
            }
            (
                Decision::SearchNamed {
                    owner,
                    name,
                    remaining,
                    ..
                },
                Action::SelectCard {
                    object: object_id, ..
                },
            ) => {
                if *remaining == Some(0)
                    || self.state[*object_id].owner != *owner
                    || !self.named_search_match(*object_id, name.as_deref())
                    || !matches!(
                        self.state.zones.zone_of(*object_id),
                        Some(ZoneType::Hand | ZoneType::Library | ZoneType::Graveyard)
                    )
                {
                    *self.state.suspended_decision_mut() = Some(suspended);
                    return Err(AgentError("illegal named-search card".into()));
                }
                let moved = self
                    .latest_appearance(*object_id)
                    .and_then(|appearance| self.move_appearance(appearance, ZoneType::Exile));
                if moved.is_none() {
                    *self.state.suspended_decision_mut() = Some(suspended);
                    return Err(AgentError("named-search card did not move".into()));
                }
                if let Some(remaining) = remaining {
                    *remaining -= 1;
                }
                if *remaining == Some(0) {
                    self.shuffle_library(*owner);
                    self.run_frame(suspended.frame);
                } else {
                    *self.state.suspended_decision_mut() = Some(suspended);
                }
                Ok(())
            }
            (
                Decision::SearchNamed {
                    owner,
                    name,
                    remaining,
                    any_number,
                    ..
                },
                Action::Decline { .. },
            ) if self.can_stop_named_search(*owner, name.as_deref(), *remaining, *any_number) => {
                self.shuffle_library(*owner);
                self.run_frame(suspended.frame);
                Ok(())
            }
            (
                Decision::Payment(payment) | Decision::Behold(payment),
                Action::SelectCard { object, .. },
            ) if matches!(
                payment.current(),
                Some(
                    CostComponent::Sacrifice(..)
                        | CostComponent::ReturnToHand(..)
                        | CostComponent::Tap(..)
                        | CostComponent::Exile { .. }
                        | CostComponent::ExileFromGraveyard { .. }
                        | CostComponent::RemoveCounters { .. }
                        | CostComponent::Behold { .. }
                        | CostComponent::Blight(_)
                        | CostComponent::Choose(_)
                )
            ) =>
            {
                let candidates = self.payment_object_choices(payment, &suspended.frame);
                if !candidates.contains(object) {
                    *self.state.suspended_decision_mut() = Some(suspended);
                    return Err(AgentError("object cannot pay this cost".into()));
                }
                let (Decision::Payment(mut payment) | Decision::Behold(mut payment)) =
                    suspended.decision
                else {
                    unreachable!()
                };
                if self.pay_cost_object(
                    payment.player,
                    &mut payment.owed[0],
                    &mut payment.receipt,
                    *object,
                    candidates,
                ) {
                    self.advance_resolution_payment(payment, suspended.frame);
                } else {
                    // Part of the cost is spent; the payer cannot back out.
                    payment.committed = true;
                    self.continue_resolution(suspended.frame, Some(payment.decision()));
                }
                Ok(())
            }
            (Decision::Payment(payment), Action::ChooseMode { mode, .. })
                if matches!(payment.current(), Some(CostComponent::AnyOf(_))) =>
            {
                let Some(CostComponent::AnyOf(branches)) = payment.current() else {
                    unreachable!()
                };
                let Some(branch) = branches.get(*mode).filter(|branch| {
                    self.can_pay_payment_branch(payment, &suspended.frame, branch)
                }) else {
                    *self.state.suspended_decision_mut() = Some(suspended);
                    return Err(AgentError("unpayable alternative".into()));
                };
                let branch = branch.clone();
                payment.owed.splice(..1, branch);
                let Decision::Payment(payment) = suspended.decision else {
                    unreachable!()
                };
                self.continue_resolution(suspended.frame, Some(payment.decision()));
                Ok(())
            }
            (Decision::Payment(payment), Action::SelectCard { object, .. })
                if matches!(
                    payment.current(),
                    Some(CostComponent::Discard | CostComponent::DiscardMatching(_))
                ) =>
            {
                if !self.can_pay_remaining_tail(payment, &suspended.frame) {
                    *self.state.suspended_decision_mut() = Some(suspended);
                    return Err(AgentError("cannot pay remaining resolution cost".into()));
                }
                let player = payment.player;
                let object = *object;
                if !self
                    .payment_object_choices(payment, &suspended.frame)
                    .contains(&object)
                {
                    *self.state.suspended_decision_mut() = Some(suspended);
                    return Err(AgentError("discard cost must be a card in hand".into()));
                }
                self.pay_resolution_discard(player, [object], Box::new(suspended))
            }
            (Decision::Payment(payment), Action::WaterbendTap { permanent, .. }) => {
                if !self.can_pay_remaining_tail(payment, &suspended.frame) {
                    *self.state.suspended_decision_mut() = Some(suspended);
                    return Err(AgentError("cannot pay remaining resolution cost".into()));
                }
                let permissions = match payment.owed.first() {
                    Some(CostComponent::Mana { cost, help }) => {
                        Some(payment.mana_permissions(*help, cost))
                    }
                    _ => None,
                };
                let tapped = match (payment.owed.first_mut(), permissions) {
                    (Some(CostComponent::Mana { cost, .. }), Some(permissions)) => self
                        .resolution_help_tap(
                            payment.player,
                            *permanent,
                            cost,
                            permissions,
                            &mut payment.receipt,
                        ),
                    _ => Err(AgentError("no waterbend payment is pending".into())),
                };
                *self.state.suspended_decision_mut() = Some(suspended);
                tapped
            }
            (Decision::Payment(payment), Action::PayCost { .. }) => {
                if !self.can_pay_remaining_tail(payment, &suspended.frame) {
                    *self.state.suspended_decision_mut() = Some(suspended);
                    return Err(AgentError("cannot pay remaining resolution cost".into()));
                }
                let cost = match payment.owed.first() {
                    Some(CostComponent::Life(life)) => {
                        let (player, life) = (payment.player, *life);
                        if !self.can_pay_life(player, life) {
                            *self.state.suspended_decision_mut() = Some(suspended);
                            return Err(AgentError("cannot pay life cost".into()));
                        }
                        self.pay_life_cost(player, life, &mut payment.receipt);
                        let Decision::Payment(payment) = suspended.decision else {
                            unreachable!()
                        };
                        self.advance_resolution_payment(payment, suspended.frame);
                        return Ok(());
                    }
                    Some(CostComponent::Source(How::Tapped)) => {
                        let Some(permanent) = self.resolving_tap_source(payment, &suspended.frame)
                        else {
                            *self.state.suspended_decision_mut() = Some(suspended);
                            return Err(AgentError("cannot tap the source".into()));
                        };
                        self.tap_permanent(permanent, false);
                        let Decision::Payment(payment) = suspended.decision else {
                            unreachable!()
                        };
                        self.advance_resolution_payment(payment, suspended.frame);
                        return Ok(());
                    }
                    Some(CostComponent::DiscardAtRandom) => {
                        let player = payment.player;
                        let hand: Vec<_> = self.discard_candidates(player, None).collect();
                        let Some(&object) = hand.choose(self.state.rng_mut()) else {
                            *self.state.suspended_decision_mut() = Some(suspended);
                            return Err(AgentError("no card to discard".into()));
                        };
                        return self.pay_resolution_discard(player, [object], Box::new(suspended));
                    }
                    Some(CostComponent::DiscardHand) => {
                        let player = payment.player;
                        let hand: Vec<_> = self.discard_candidates(player, None).collect();
                        return self.pay_resolution_discard(player, hand, Box::new(suspended));
                    }
                    Some(&CostComponent::GetCounters(kind, count)) => {
                        let player = payment.player;
                        self.apply_immediate_event(ProposedEvent::PlayerCounterChange {
                            player,
                            kind,
                            delta: i32::from(count),
                            by: Some(player),
                        });
                        let Decision::Payment(payment) = suspended.decision else {
                            unreachable!()
                        };
                        self.advance_resolution_payment(payment, suspended.frame);
                        return Ok(());
                    }
                    Some(CostComponent::Mana { cost, .. }) => cost.clone(),
                    _ => unreachable!("unexpected resolution payment component"),
                };
                if self.automatic_mana_payment(payment.player)
                    && payment.can_decline()
                    && !self.offers_life_for_mana(payment.player, &cost)
                {
                    payment.committed = true;
                    *self.state.suspended_decision_mut() = Some(suspended);
                    return Ok(());
                }
                if !self.can_pay_life(payment.player, payment.tail_life()) {
                    *self.state.suspended_decision_mut() = Some(suspended);
                    return Err(AgentError(
                        "cannot pay remaining resolution life cost".into(),
                    ));
                }
                let player = payment.player;
                *self.state.suspended_decision_mut() = Some(suspended);
                self.produce_mana(player, &cost)?;
                let suspended = self.state.suspended_decision_mut().take().unwrap();
                let Decision::Payment(payment) = suspended.decision else {
                    unreachable!()
                };
                self.begin_mana_spend(
                    payment.player,
                    cost,
                    SpendCompletion::Resolution(payment),
                    suspended.frame,
                )
            }
            (Decision::ChooseObject { optional: true, .. }, Action::Decline { .. }) => {
                self.run_frame(suspended.frame);
                Ok(())
            }
            (Decision::Payment(payment) | Decision::Behold(payment), Action::Decline { .. })
                if payment.can_decline() =>
            {
                if payment.entry.is_some() {
                    suspended
                        .frame
                        .batch
                        .as_mut()
                        .expect("retained entry")
                        .cursor_entry_mut()
                        .tapped = true;
                }
                match payment.counters_on_decline {
                    Some(Target::StackSpell(object_id)) => {
                        let batch =
                            self.counter_spells([object_id], suspended.frame.source(), |_| {
                                payment.exiles_countered
                            });
                        suspended.frame.batch = Some(batch);
                    }
                    Some(Target::StackAbility(id)) => {
                        self.counter_ability(id, suspended.frame.source());
                    }
                    _ => {}
                }
                let effects = std::mem::take(&mut payment.if_declined);
                suspended.frame.prepend_effects(effects.into_iter());
                self.run_frame(suspended.frame);
                Ok(())
            }
            (Decision::ManaChoice { player, .. }, Action::ChooseMode { mode, .. }) => {
                let player = *player;
                self.apply_mana_choice(suspended, *mode);
                self.resume_after_mana_production(player)
            }
            (
                Decision::ChooseObject { .. },
                Action::SelectCard {
                    object: object_id, ..
                },
            ) => {
                let selected = self
                    .choice_candidates(&suspended.decision, Asker::Frame(&suspended.frame))
                    .into_iter()
                    .find(|id| {
                        self.state.permanents[*id]
                            .as_ref()
                            .is_some_and(|p| p.object == *object_id)
                    })
                    .and_then(|id| self.permanent_object(id));
                let Some(selected) = selected else {
                    *self.state.suspended_decision_mut() = Some(suspended);
                    return Err(AgentError("illegal object selection".into()));
                };
                let Decision::ChooseObject { effect, .. } = suspended.decision else {
                    unreachable!()
                };
                // The instruction runs next, over the chosen permanent.
                suspended.frame.chosen = Some(selected);
                suspended.frame.queue.push_front(*effect);
                self.run_frame(suspended.frame);
                Ok(())
            }
            (
                Decision::Retarget {
                    object,
                    chosen,
                    may_keep,
                    ..
                },
                Action::ChooseTarget { .. } | Action::Decline { .. },
            ) => {
                let target = match action {
                    Action::ChooseTarget { target, .. }
                        if self.retarget_accepts(object, chosen, *target, *may_keep) =>
                    {
                        Some(*target)
                    }
                    Action::Decline { .. } if *may_keep => self.retarget_keep(object, chosen),
                    _ => None,
                };
                let Some(target) = target else {
                    *self.state.suspended_decision_mut() = Some(suspended);
                    return Err(AgentError("illegal target choice".into()));
                };
                let Decision::Retarget {
                    player,
                    object,
                    mut chosen,
                    may_keep,
                } = suspended.decision
                else {
                    unreachable!()
                };
                chosen.push(target);
                let next = self.next_retarget(player, object, chosen, may_keep);
                self.continue_resolution(suspended.frame, next);
                Ok(())
            }
            (
                Decision::DistributeCounters {
                    player,
                    kind,
                    remaining,
                },
                Action::SelectCard {
                    object: object_id, ..
                },
            ) => {
                let selected = self
                    .state
                    .permanent_of(*object_id)
                    .filter(|id| self.tapped_opponent_creatures(*player).contains(id));
                let Some(selected) = selected else {
                    *self.state.suspended_decision_mut() = Some(suspended);
                    return Err(AgentError("illegal counter recipient".into()));
                };
                let batch = self.event_batch(
                    EventBinding::None,
                    [crate::flow::proposed_event::ProposedEvent::CounterChange {
                        provenance: crate::flow::proposed_event::CounterProvenance::new(
                            crate::flow::proposed_event::EventCause::Effect,
                        ),
                        target: self.permanent_object(selected).expect("chosen permanent"),
                        kind: *kind,
                        delta: 1,
                        by: Some(*player),
                    }],
                );
                let next = self.distribute_counters(*player, *kind, *remaining - 1);
                suspended.frame.batch = Some(batch);
                self.continue_resolution(suspended.frame, next);
                Ok(())
            }
            (
                Decision::Discard {
                    player,
                    remaining,
                    selected,
                },
                Action::SelectCard {
                    object: object_id, ..
                },
            ) => {
                if !self
                    .state
                    .zones
                    .contains(*object_id, ZoneType::Hand, *player)
                    || self.state.card_of(*object_id).is_none()
                    || selected.contains(object_id)
                {
                    *self.state.suspended_decision_mut() = Some(suspended);
                    return Err(AgentError("discard must be from hand".into()));
                }
                selected.push(*object_id);
                *remaining -= 1;
                if *remaining > 0 {
                    *self.state.suspended_decision_mut() = Some(suspended);
                    return Ok(());
                }
                suspended.frame.batch = Some(self.discard_batch(
                    EventBinding::ThisWay,
                    if matches!(suspended.frame.completion, FrameCompletion::Continue) {
                        DiscardCause::Cleanup
                    } else {
                        DiscardCause::effect(&suspended.frame)
                    },
                    std::mem::take(selected),
                ));
                self.run_frame(suspended.frame);
                Ok(())
            }

            (
                Decision::Scry {
                    player,
                    looked,
                    remaining,
                    top,
                    bottom,
                },
                Action::ScryCard {
                    object: object_id,
                    to_bottom,
                    ..
                },
            ) => {
                let Some(index) = remaining
                    .iter()
                    .position(|candidate| candidate == object_id)
                else {
                    *self.state.suspended_decision_mut() = Some(suspended);
                    return Err(AgentError("card is not in the pending scry".into()));
                };
                remaining.remove(index);
                if *to_bottom {
                    bottom.push(*object_id);
                } else {
                    top.push(*object_id);
                }
                if remaining.is_empty() {
                    self.put_on_bottom_of_library_in_order(*player, bottom, true, false);
                    self.put_on_top_of_library(*player, top);
                    self.remember_library_objects(*player, bottom);
                    self.record_public_choice(
                        *player,
                        crate::agent::public_facts::PublicChoice::Scried,
                        looked.len() as u32,
                        bottom.len() as u32,
                    );
                    self.run_frame(suspended.frame);
                } else {
                    *self.state.suspended_decision_mut() = Some(suspended);
                }
                Ok(())
            }
            (Decision::AttachOnEntry { candidates, .. }, Action::ChooseTarget { target, .. })
                if candidates.contains(target) =>
            {
                use crate::state::game_object::AttachmentTarget;
                let attachment = match *target {
                    Target::Permanent(id) => AttachmentTarget::Permanent(
                        self.permanent_object(id).expect("pending attachment"),
                    ),
                    Target::Player(player) => AttachmentTarget::of_player(player),
                    _ => unreachable!("entry attachments are permanents or players"),
                };
                suspended
                    .frame
                    .batch
                    .as_mut()
                    .expect("entry batch")
                    .cursor_entry_mut()
                    .attached_to = Some(attachment);
                self.run_frame(suspended.frame);
                Ok(())
            }
            (
                Decision::EachPlayerMay {
                    player,
                    accepting,
                    effects,
                },
                Action::ChooseMode { mode: 0, .. } | Action::Decline { .. },
            ) => {
                if matches!(action, Action::ChooseMode { .. }) {
                    accepting.push(*player);
                }
                if *player == self.active_player() {
                    *player = self.non_active_player();
                    *self.state.suspended_decision_mut() = Some(suspended);
                } else {
                    let mut child = suspended.frame.child_scope(std::mem::take(effects));
                    for seat in std::mem::take(accepting) {
                        child.accepting[seat.0] = true;
                    }
                    let mut frame = suspended.frame;
                    frame.enter_child(child);
                    self.run_frame(frame);
                }
                Ok(())
            }
            (
                Decision::Proliferate {
                    candidates, chosen, ..
                },
                Action::ChooseTarget { target, .. },
            ) if candidates.contains(target) => {
                candidates.retain(|candidate| candidate != target);
                chosen.push(*target);
                if candidates.is_empty() {
                    self.finish_proliferate(suspended);
                } else {
                    *self.state.suspended_decision_mut() = Some(suspended);
                }
                Ok(())
            }
            (Decision::Proliferate { .. }, Action::Decline { .. }) => {
                self.finish_proliferate(suspended);
                Ok(())
            }
            (Decision::ManifestDread { player, looked }, Action::SelectCard { object, .. })
                if looked.contains(object) =>
            {
                let player = *player;
                let (object, looked_len) = (*object, looked.len());
                let others: Vec<ObjectId> = looked
                    .iter()
                    .copied()
                    .filter(|other| *other != object)
                    .collect();
                self.forget_public_library_prefix(player, looked_len);
                let manifest = self.manifest_batch(object, player, LibraryDeparture::Inspected);
                let milled = others.into_iter().map(|other| {
                    self.zone_move_proposal(
                        other,
                        ZoneType::Graveyard,
                        ZoneEntry {
                            library_departure: LibraryDeparture::Inspected,
                            ..ZoneEntry::default()
                        },
                    )
                });
                suspended.frame.batch = Some(self.event_batch(EventBinding::None, milled));
                self.run_frame(EffectFrame {
                    batch: Some(manifest),
                    completion: FrameCompletion::Frame(Box::new(suspended.frame)),
                    ..EffectFrame::new(player, Vec::new())
                });
                Ok(())
            }
            (
                Decision::OrderLibrary {
                    player,
                    object_ids,
                    next,
                    end,
                },
                Action::SelectCard {
                    object: object_id, ..
                },
            ) => {
                let Some(offset) = object_ids[*next..]
                    .iter()
                    .position(|candidate| candidate == object_id)
                else {
                    *self.state.suspended_decision_mut() = Some(suspended);
                    return Err(AgentError(
                        "card is not in the pending library order".into(),
                    ));
                };
                // Move the chosen card into the prefix without disturbing the
                // relative order of the remaining offers.
                object_ids[*next..=*next + offset].rotate_right(1);
                *next += 1;
                if *next == object_ids.len() {
                    // The order is chosen one card at a time. Only the whole
                    // placement can expose a new top or retire an appearance.
                    self.place_library_order(*player, object_ids, *end);
                    self.run_frame(suspended.frame);
                } else {
                    *self.state.suspended_decision_mut() = Some(suspended);
                }
                Ok(())
            }
            (
                Decision::OrderSpellCopies {
                    player,
                    spell,
                    exceptions,
                    recipients,
                    next,
                },
                Action::SelectCard { object, .. },
            ) => {
                let Some(offset) = recipients[*next..].iter().position(|id| id == object) else {
                    *self.state.suspended_decision_mut() = Some(suspended);
                    return Err(AgentError("card is not a remaining copy recipient".into()));
                };
                recipients[*next..=*next + offset].rotate_right(1);
                *next += 1;
                if *next == recipients.len() {
                    let targets: Vec<_> = recipients
                        .iter()
                        .rev()
                        .filter_map(|object| self.state.permanent_of(*object))
                        .map(Target::Permanent)
                        .collect();
                    let departed = self.frame_departed(&suspended.frame).cloned();
                    self.publish_spell_copies(
                        *spell,
                        *player,
                        exceptions,
                        targets,
                        departed.as_deref(),
                    );
                    self.run_frame(suspended.frame);
                } else {
                    *self.state.suspended_decision_mut() = Some(suspended);
                }
                Ok(())
            }
            (
                Decision::DiscardFromRevealedHand {
                    owner, predicate, ..
                },
                Action::SelectCard {
                    object: object_id, ..
                },
            ) => {
                if !self
                    .state
                    .zones
                    .contains(*object_id, ZoneType::Hand, *owner)
                    || self.state.card_of(*object_id).is_none()
                    || !self.object_matches_predicate(*object_id, predicate, Asker::SourceNotKept)
                {
                    *self.state.suspended_decision_mut() = Some(suspended);
                    return Err(AgentError(
                        "not a matching card in the revealed hand".into(),
                    ));
                }
                suspended.frame.batch = Some(self.discard_batch(
                    EventBinding::Moved {
                        linked: None,
                        shuffle: false,
                        library_end: None,
                        reveal: false,
                        attacking: None,
                    },
                    DiscardCause::effect(&suspended.frame),
                    [*object_id],
                ));
                self.run_frame(suspended.frame);
                Ok(())
            }
            (Decision::DiscardFromRevealedHand { optional: true, .. }, Action::Decline { .. }) => {
                self.run_frame(suspended.frame);
                Ok(())
            }
            (
                Decision::CastDuringResolution {
                    player,
                    offer,
                    spends,
                },
                Action::CastSpell { .. } | Action::SelectCard { .. },
            ) => {
                let player = *player;
                let Some((object_id, cast)) = self
                    .resolution_cast_candidates(player, offer)
                    .into_iter()
                    .find(|&(object, cast)| {
                        resolution_cast_action(player, object, cast) == *action
                    })
                else {
                    *self.state.suspended_decision_mut() = Some(suspended);
                    return Err(AgentError("not a castable offered card".into()));
                };
                if let Some(key) = spends {
                    self.spend_once_each_turn(*key);
                }
                if let Some(budget) = &mut offer.budget {
                    *budget -= i32::from(
                        cast.spell(&self.state[object_id])
                            .mana_cost
                            .as_ref()
                            .map_or(0, |mana| mana.mana_value),
                    );
                }
                offer.record_play(object_id);
                *self.state.cast_caller_mut() = Some(Box::new(suspended));
                self.begin_cast(player, object_id, cast)
            }
            (
                Decision::ExileLinked {
                    player,
                    until,
                    terms,
                    grantee,
                    source,
                    ..
                },
                Action::SelectCard {
                    object: object_id, ..
                },
            ) => {
                let binding = EventBinding::ExileLinked {
                    actor: *player,
                    grantee: *grantee,
                    source: *source,
                    until: *until,
                    terms: terms.clone(),
                };
                if !self
                    .linked_exile_candidates(&suspended.decision, Asker::Frame(&suspended.frame))
                    .iter()
                    .any(|card| self.state.object_of(*card) == *object_id)
                {
                    *self.state.suspended_decision_mut() = Some(suspended);
                    return Err(AgentError("not an offered card to exile".into()));
                }
                let batch = self.event_batch(
                    binding,
                    [self.zone_move_proposal(*object_id, ZoneType::Exile, Default::default())],
                );
                suspended.frame.batch = Some(batch);
                self.run_frame(suspended.frame);
                Ok(())
            }
            (Decision::ExileLinked { up_to: true, .. }, Action::Decline { .. }) => {
                self.run_frame(suspended.frame);
                Ok(())
            }
            (
                Decision::CastDuringResolution { player, offer, .. },
                Action::PlayLand {
                    object: object_id,
                    profile,
                    ..
                },
            ) => {
                let player = *player;
                if !self
                    .resolution_land_candidates(player, offer)
                    .contains(&(*object_id, *profile))
                {
                    *self.state.suspended_decision_mut() = Some(suspended);
                    return Err(AgentError("not a playable offered land".into()));
                }
                offer.record_play(*object_id);
                *self.state.cast_caller_mut() = Some(Box::new(suspended));
                self.commit_land_play(player, *object_id, *profile, false);
                Ok(())
            }
            (Decision::CastDuringResolution { .. }, Action::Decline { .. }) => {
                let SuspendedResolution {
                    decision: Decision::CastDuringResolution { offer, .. },
                    mut frame,
                } = suspended
                else {
                    unreachable!()
                };
                self.close_cast_window(offer, &mut frame);
                self.run_frame(frame);
                Ok(())
            }
            (
                Decision::PartitionPiles {
                    player,
                    looked,
                    next,
                    face_up,
                    public,
                },
                Action::ChooseMode { mode, .. },
            ) if *mode < 2 => {
                if *mode == 0 {
                    face_up.push(looked[*next]);
                }
                *next += 1;
                if *next == looked.len() {
                    let chooser = self.next_player(*player);
                    let owner = if *public { chooser } else { *player };
                    // A private split reveals membership without revealing library order.
                    face_up.sort_unstable_by_key(|id| (self.state[*id].definition_id, *id));
                    if !*public {
                        self.reveal_cards(face_up);
                    }
                    suspended.decision = Decision::ChoosePile {
                        player: chooser,
                        owner,
                        public: *public,
                        looked: std::mem::take(looked),
                        face_up: std::mem::take(face_up),
                    };
                }
                *self.state.suspended_decision_mut() = Some(suspended);
                Ok(())
            }
            (
                Decision::ChoosePile {
                    looked,
                    face_up,
                    public,
                    ..
                },
                Action::ChooseMode { mode, .. },
            ) if *mode < 2 => {
                let take_face_up = *mode == 0;
                let events = looked.iter().map(|object| {
                    let to = if face_up.contains(object) == take_face_up {
                        ZoneType::Hand
                    } else {
                        ZoneType::Graveyard
                    };
                    self.zone_move_proposal(
                        *object,
                        to,
                        ZoneEntry {
                            library_departure: LibraryDeparture::Inspected,
                            ..Default::default()
                        },
                    )
                });
                suspended.frame.batch = Some(self.event_batch(
                    EventBinding::Moved {
                        linked: None,
                        shuffle: false,
                        library_end: None,
                        reveal: !*public && take_face_up,
                        attacking: None,
                    },
                    events,
                ));
                self.run_frame(suspended.frame);
                Ok(())
            }
            (
                Decision::OpponentSplitsRevealed {
                    revealed,
                    chosen,
                    remaining,
                    ..
                },
                Action::SelectCard {
                    object: object_id, ..
                },
            ) if revealed.contains(object_id) && !chosen.contains(object_id) => {
                chosen.push(*object_id);
                *remaining -= 1;
                if *remaining > 0 {
                    *self.state.suspended_decision_mut() = Some(suspended);
                    return Ok(());
                }
                let Decision::OpponentSplitsRevealed {
                    revealed,
                    chosen,
                    effects,
                    ..
                } = suspended.decision
                else {
                    unreachable!()
                };
                let rest = revealed
                    .into_iter()
                    .filter(|object| !chosen.contains(object))
                    .collect();
                let mut frame = suspended.frame;
                frame.select_scope(chosen, rest, None, effects);
                self.run_frame(frame);
                Ok(())
            }
            (
                Decision::Surveil {
                    looked, graveyard, ..
                },
                Action::SelectCard {
                    object: object_id, ..
                },
            ) if looked.contains(object_id) && !graveyard.contains(object_id) => {
                graveyard.push(*object_id);
                if graveyard.len() == looked.len() {
                    self.finish_surveil_selection(suspended);
                } else {
                    *self.state.suspended_decision_mut() = Some(suspended);
                }
                Ok(())
            }
            (Decision::Surveil { .. }, Action::Decline { .. }) => {
                self.finish_surveil_selection(suspended);
                Ok(())
            }
            (
                Decision::SelectObjects {
                    selected, min, max, ..
                },
                Action::SelectCard {
                    object: object_id, ..
                },
            ) => {
                selected.push(*object_id);
                let (at_max, enough) = (selected.len() == *max, selected.len() >= *min);
                // Read again after the pick: a name or total-power limit can
                // rule out what remains.
                if at_max
                    || self
                        .available_selections(&suspended.decision)
                        .next()
                        .is_none()
                {
                    debug_assert!(enough);
                    self.finish_card_selection(suspended);
                } else {
                    *self.state.suspended_decision_mut() = Some(suspended);
                }
                Ok(())
            }
            (
                Decision::SelectObjects {
                    selected, min, may, ..
                },
                Action::Decline { .. },
            ) if selected.len() >= *min || (*may && selected.is_empty()) => {
                self.finish_card_selection(suspended);
                Ok(())
            }
            (
                Decision::NameCard {
                    after,
                    names,
                    scope,
                    ..
                },
                Action::ChooseMode { mode, .. },
            ) => {
                let candidate = match names.option(*scope, *mode) {
                    Some(NameOption::Group(child)) => {
                        // Group navigation narrows the pending prompt only.
                        *scope = child;
                        *self.state.suspended_decision_mut() = Some(suspended);
                        return Ok(());
                    }
                    Some(NameOption::Name(row)) => names.get(row),
                    None => None,
                };
                let Some(candidate) = candidate else {
                    *self.state.suspended_decision_mut() = Some(suspended);
                    return Err(AgentError("name option out of range".into()));
                };
                match after {
                    AfterNaming::Exile { player, count } => {
                        suspended.frame.queue.push_front(Effect::ExileNamed {
                            name: candidate.name.clone(),
                            player: player.clone(),
                            count: *count,
                        })
                    }
                    AfterNaming::Entry { question } => {
                        suspended.frame.bind_chosen_value(
                            question.object,
                            ValueChoice::CardName(candidate.name.clone()),
                        );
                    }
                }
                self.run_frame(suspended.frame);
                Ok(())
            }
            (Decision::ChooseOption { options, .. }, Action::ChooseMode { mode, .. }) => {
                if *mode >= options.len() {
                    let err = AgentError("modal mode out of range".to_string());
                    *self.state.suspended_decision_mut() = Some(suspended);
                    return Err(err);
                }
                let effects = std::mem::take(&mut options[*mode]);
                if effects.is_empty() {
                    // Stopping an "up to" counter choice completes its
                    // instruction; the next verb must choose independently.
                    suspended.frame.chosen = None;
                }
                suspended.frame.prepend_effects(effects.into_iter());
                self.run_frame(suspended.frame);
                Ok(())
            }
            (
                Decision::LegendRule {
                    player,
                    groups,
                    keep,
                },
                Action::SelectCard {
                    object: object_id, ..
                },
            ) => {
                if !groups[0].contains(object_id) {
                    *self.state.suspended_decision_mut() = Some(suspended);
                    return Err(AgentError("not a legend in this group".into()));
                }
                keep.push(*object_id);
                groups.remove(0);
                if let Some(group) = groups.first() {
                    let id = self
                        .state
                        .permanent_of(group[0])
                        .expect("legend on battlefield");
                    *player = self.state.permanents[id]
                        .as_ref()
                        .expect("legend")
                        .controller;
                    *self.state.suspended_decision_mut() = Some(suspended);
                } else {
                    let completion = suspended.frame.completion;
                    self.perform_state_based_actions_with_legends(keep);
                    if let Some(pending) = self.state.suspended_decision_mut().as_mut() {
                        pending.frame.completion.then(completion);
                    } else {
                        self.run_frame(EffectFrame {
                            completion,
                            ..EffectFrame::new(*player, Vec::new())
                        });
                    }
                }
                Ok(())
            }
            (
                Decision::Learn { player },
                Action::LearnDiscard {
                    object: object_id, ..
                },
            ) => {
                let player = *player;
                if !self
                    .state
                    .zones
                    .contains(*object_id, ZoneType::Hand, player)
                    || self.state.card_of(*object_id).is_none()
                {
                    let err = AgentError("card to discard is not in hand".to_string());
                    *self.state.suspended_decision_mut() = Some(suspended);
                    return Err(err);
                }
                self.run_frame(EffectFrame {
                    batch: Some(self.discard_batch(
                        EventBinding::None,
                        DiscardCause::effect(&suspended.frame),
                        [*object_id],
                    )),
                    completion: FrameCompletion::Frame(Box::new(suspended.frame)),
                    ..EffectFrame::new(player, vec![Effect::draw_cards(1.into())])
                });
                Ok(())
            }
            (
                Decision::Learn { player },
                Action::LearnTakeLesson {
                    object: object_id, ..
                },
            ) => {
                if !self
                    .outside_game_candidates(
                        *player,
                        &CardPredicate::subtype("Lesson"),
                        Asker::Rules,
                    )
                    .contains(object_id)
                {
                    *self.state.suspended_decision_mut() = Some(suspended);
                    return Err(AgentError(
                        "card is not an available owned sideboard Lesson".to_string(),
                    ));
                }
                let definition = self.state.entry_object(*object_id).retained_base().0;
                self.remember_sideboard_card(*player, definition);
                if let Some(appearance) = self.latest_appearance(*object_id) {
                    let _ = self.reveal_object_to_hand(appearance, *player, ZoneEntry::default());
                }
                self.run_frame(suspended.frame);
                Ok(())
            }
            (Decision::Learn { .. }, Action::Decline { .. }) => {
                self.run_frame(suspended.frame);
                Ok(())
            }
            _ => {
                let err = AgentError("action does not match pending decision".to_string());
                *self.state.suspended_decision_mut() = Some(suspended);
                Err(err)
            }
        }
    }

    pub(crate) fn outside_game_card(&self, player: PlayerId, object: ObjectId) -> Option<CardId> {
        self.state.card_id(object).filter(|card| {
            self.state.is_outside_game(object) && self.state.cards[*card].owner == player
        })
    }

    /// Playing a card from outside the game makes it one both players have
    /// seen, whatever the roster discloses (CR 400.11).
    pub(super) fn remember_outside_game_play(&mut self, object: ObjectId) {
        let (definition, owner) = (
            self.state.entry_object(object).retained_base().0,
            self.state[object].owner,
        );
        self.remember_sideboard_card(owner, definition);
    }

    pub(crate) fn remaining_sideboard(
        &self,
        player: PlayerId,
    ) -> impl Iterator<Item = CardId> + '_ {
        self.state.players[player.0]
            .sideboard
            .iter()
            .copied()
            .filter(|&card| {
                self.state
                    .zones
                    .zone_of(self.state.object_of(card))
                    .is_none()
            })
    }

    pub(crate) fn outside_game_candidates(
        &self,
        player: PlayerId,
        predicate: &CardPredicate,
        asker: Asker<'_>,
    ) -> Vec<ObjectId> {
        if self.decision_controller(player) != player {
            return Vec::new();
        }
        self.remaining_sideboard(player)
            .map(|card| self.state.object_of(card))
            .filter(|&object| self.printing_matches_predicate(object, predicate, asker))
            .collect()
    }

    /// The outside-game cards (CR 400.11) a pending decision reveals to
    /// every player: the public reveals that are in no zone.
    pub(crate) fn revealed_outside_game(&self) -> Vec<ObjectId> {
        self.state
            .suspended_decision
            .iter()
            .flat_map(|suspended| suspended.decisions())
            .flat_map(|decision| decision.publicly_revealed().iter().copied())
            .filter(|&object| self.state.zones.zone_of(object).is_none())
            .collect()
    }

    /// Whether a selection candidate is still where it was offered: live in
    /// the game, or the latest appearance of an outside-game card (CR 400.11).
    fn selection_present(&self, origin: SelectionOrigin, object: ObjectId) -> bool {
        self.state.live(object).is_some()
            || (origin == SelectionOrigin::OutsideGame && self.state.zones.is_latest(object))
    }

    /// Maximum number of cards that can each fill a distinct matching slot.
    pub(super) fn filled_selection_slots<'s>(
        &self,
        slots: impl Iterator<Item = &'s CardPredicate> + Clone,
        cards: impl Iterator<Item = ObjectId>,
        asker: Asker<'_>,
    ) -> usize {
        let count = slots.clone().count();
        let matches = |object| {
            slots.clone().enumerate().filter_map(move |(i, slot)| {
                self.object_matches_predicate(object, slot, asker)
                    .then_some(i)
            })
        };
        let mut assigned = vec![None; count];
        let mut seen = vec![false; count];
        cards
            .filter(|&object| {
                seen.fill(false);
                super::matching::augment(object, &matches, &mut assigned, &mut seen)
            })
            .take(count)
            .count()
    }

    fn available_selections<'a>(
        &'a self,
        decision: &'a Decision,
    ) -> impl Iterator<Item = ObjectId> + 'a {
        let Decision::SelectObjects {
            origin,
            candidates,
            selected,
            distinct_names,
            walk,
            max_total_mana_value,
            slots,
            ..
        } = decision
        else {
            unreachable!("pending card selection")
        };
        // A candidate can take any slot the existing picks can leave open.
        let open_slots = slots.as_ref().map(|slots| {
            slots
                .iter()
                .enumerate()
                .filter_map(|(i, slot)| {
                    let others = slots[..i].iter().chain(&slots[i + 1..]);
                    (selected.is_empty()
                        || self.filled_selection_slots(
                            others,
                            selected.iter().copied(),
                            Asker::SourceNotKept,
                        ) == selected.len())
                    .then_some(slot)
                })
                .collect::<Vec<_>>()
        });
        let mv_left =
            max_total_mana_value.map(|limit| self.remaining_selection_mana_value(limit, selected));
        let power_left = walk
            .as_ref()
            .and_then(|walk| walk.max_total_power)
            .map(|limit| {
                limit
                    - selected
                        .iter()
                        .map(|&object| self.selection_power(object))
                        .sum::<i32>()
            });
        let chosen: std::collections::HashSet<_> = selected.iter().copied().collect();
        let names: std::collections::HashSet<_> = selected
            .iter()
            .filter(|_| *distinct_names)
            .map(|&object| self.state.entry_object(object).name.as_str())
            .collect();
        candidates.iter().copied().filter(move |&object| {
            self.selection_present(*origin, object)
                && !chosen.contains(&object)
                && (!*distinct_names
                    || !names.contains(self.state.entry_object(object).name.as_str()))
                && power_left.is_none_or(|left| self.selection_power(object) <= left)
                && mv_left.is_none_or(|left| i32::from(self.object_mana_value(object)) <= left)
                && open_slots.as_ref().is_none_or(|open| {
                    open.iter().any(|slot| {
                        self.object_matches_predicate(object, slot, Asker::SourceNotKept)
                    })
                })
        })
    }

    /// The top `count` objects of `player`'s library, including transient visitors.
    pub(crate) fn library_top_objects(&self, player: PlayerId, count: usize) -> Vec<ObjectId> {
        self.library_from_top(player).take(count).collect()
    }

    /// The top card of `player`'s library.
    pub(crate) fn library_top_card(&self, player: PlayerId) -> Option<CardId> {
        self.state
            .zones
            .top(ZoneType::Library, player)
            .and_then(|object| self.state.card_of(object))
    }

    /// The cards an `ExileLinked` decision may exile: matching graveyard
    /// cards, or the cards of matching nontoken permanents `owner` controls.
    pub(crate) fn linked_exile_candidates(
        &self,
        decision: &Decision,
        asker: Asker<'_>,
    ) -> Vec<CardId> {
        let Decision::ExileLinked {
            owner,
            zone,
            predicate,
            ..
        } = decision
        else {
            return Vec::new();
        };
        match zone {
            ZoneType::Battlefield => self
                .battlefield_permanents(*owner)
                .into_iter()
                .filter(|id| self.permanent_matches_predicate(*id, predicate, asker))
                .filter_map(|id| self.state.permanents[id].as_ref().map(|p| p.object))
                .filter_map(|object| self.state.card_of(object))
                .collect(),
            _ => self
                .state
                .zone_cards(*zone, *owner)
                .filter(|card| {
                    self.object_matches_predicate(self.state.object_of(*card), predicate, asker)
                })
                .collect(),
        }
    }

    /// Playable cards and their authorized casts. Indistinguishable copies fold when
    /// the action space is published so aliases cover every copy.
    pub(crate) fn resolution_cast_candidates(
        &self,
        player: PlayerId,
        offer: &CastOffer,
    ) -> Vec<(ObjectId, CastChoices)> {
        // Casting from exile or a library is casting from outside the hand
        // (Drannith Magistrate).
        if offer.remaining == Some(0)
            || self.nonmana_priority_locked(player)
            || self.casts_only_as_sorcery(player)
            || (offer.cards != OfferedCards::Zone(ZoneType::Hand)
                && self.casts_only_from_hand(player))
        {
            return Vec::new();
        }
        let objects = self.resolution_offered_objects(player, offer);
        let board = self.layer_board();
        let prohibitions = &board.play_rules[player.0].cast_prohibitions;
        let mut candidates = Vec::new();
        for object in objects {
            let definition = &self.state[object];
            for profile in definition.spell_profiles() {
                let Some(cast) = offer.cast_choices(definition, profile) else {
                    continue;
                };
                let spell = cast.spell(definition);
                if !spell.types.is_castable() {
                    continue;
                }
                let mana_value =
                    i32::from(spell.mana_cost.as_ref().map_or(0, |cost| cost.mana_value));
                let eligible = offer.below.is_none_or(|below| mana_value < below)
                    && offer.budget.is_none_or(|budget| mana_value <= budget)
                    && cast.matches_spell(self, object, &offer.predicate, Asker::SourceNotKept);
                if eligible
                    && self
                        .castable_mana_value(player, object, cast, prohibitions)
                        .is_some()
                {
                    candidates.push((object, cast));
                }
            }
        }
        candidates
    }

    /// Land cards a resolving instruction lets `player` play (CR 305.2): the
    /// land play follows the turn's own limit, never an opponent's turn.
    pub(crate) fn resolution_land_candidates(
        &self,
        player: PlayerId,
        offer: &CastOffer,
    ) -> Vec<(ObjectId, SpellProfile)> {
        if !offer.play_lands
            || offer.remaining == Some(0)
            || self.active_player() != player
            || !self.land_play_available(player)
        {
            return Vec::new();
        }
        let mut lands = Vec::new();
        for object in self.resolution_offered_objects(player, offer) {
            let definition = &self.state[object];
            for profile in definition.spell_profiles() {
                let cast = CastChoices {
                    profile,
                    ..Default::default()
                };
                let face = cast.spell(definition);
                if face.types.is_land()
                    && cast.matches_spell(self, object, &offer.predicate, Asker::SourceNotKept)
                {
                    lands.push((object, profile));
                }
            }
        }
        lands
    }

    /// Everything a window can still act on: spells to cast and lands to play.
    pub(crate) fn resolution_window_open(&self, player: PlayerId, offer: &CastOffer) -> bool {
        !self.resolution_cast_candidates(player, offer).is_empty()
            || !self.resolution_land_candidates(player, offer).is_empty()
    }

    /// Exact appearances a resolution cast window can still offer, in selector order.
    pub(crate) fn live_cast_objects<'a>(
        &'a self,
        objects: &'a [ObjectId],
    ) -> impl Iterator<Item = (ObjectId, ZoneType)> + 'a {
        objects
            .iter()
            .filter_map(|&object| match self.state.zones.zone_of(object) {
                Some(zone @ (ZoneType::Hand | ZoneType::Exile | ZoneType::Graveyard)) => {
                    Some((object, zone))
                }
                _ => None,
            })
    }

    fn resolution_offered_objects(&self, player: PlayerId, offer: &CastOffer) -> Vec<ObjectId> {
        let mut objects: Vec<ObjectId> = match &offer.cards {
            OfferedCards::Zone(zone) => self
                .state
                .zone_cards(*zone, player)
                .map(|card| self.state.object_of(card))
                .collect(),
            OfferedCards::Objects(objects) => self
                .live_cast_objects(objects)
                .map(|(object, _)| object)
                .collect(),
            OfferedCards::ExiledWith { source, owner } => self
                .state
                .exiled_with(*source)
                .filter(|object| owner.includes(player, self.state[*object].owner))
                .collect(),
            OfferedCards::Library(objects) => objects
                .iter()
                .copied()
                .filter(|object| {
                    self.state
                        .zones
                        .contains(*object, ZoneType::Library, player)
                })
                .collect(),
        };

        objects.sort_unstable_by_key(|object| {
            (
                self.state[*object].definition_id,
                self.state.card_of(*object),
                *object,
            )
        });
        objects
    }

    /// Matching hand objects for `DiscardFromRevealedHand`. Indistinguishable
    /// copies fold when the action space is published so aliases cover every
    /// copy and pinned/referenced copies stay distinct.
    pub(crate) fn revealed_hand_objects(&self, decision: &Decision) -> Vec<ObjectId> {
        let Decision::DiscardFromRevealedHand {
            owner, predicate, ..
        } = decision
        else {
            return Vec::new();
        };
        let mut candidates: Vec<ObjectId> = self
            .state
            .zones
            .zone_objects(ZoneType::Hand, *owner)
            .iter()
            .copied()
            .filter(|object| {
                self.object_matches_predicate(*object, predicate, Asker::SourceNotKept)
            })
            .collect();
        candidates.sort_unstable_by_key(|object| (self.state[*object].definition_id, *object));
        candidates
    }

    pub(crate) fn revealed_hand_candidates(&self, decision: &Decision) -> Vec<CardId> {
        self.revealed_hand_objects(decision)
            .into_iter()
            .filter_map(|object| self.state.card_of(object))
            .collect()
    }

    /// Cards already in their owners' libraries go to `end` of them: the
    /// move only reorders each library. Several cards for one end of a
    /// library are ordered together (CR 401.4): shuffled for a random order,
    /// otherwise by their owner, whose order decision this returns ("the
    /// rest on the bottom of your library in any order"). A further library
    /// needing an owner's order, which no instruction produces, keeps the
    /// selection order.
    pub(crate) fn reorder_library_cards(
        &mut self,
        objects: Vec<ObjectId>,
        end: LibraryEnd,
        frame: &EffectFrame,
    ) -> Option<Decision> {
        let mut order = None;
        for (owner, mut objects) in self.by_library_owner(objects) {
            match (end, objects.len()) {
                (LibraryEnd::Top | LibraryEnd::Bottom, count) if count > 1 && order.is_none() => {
                    order = Some(Decision::OrderLibrary {
                        player: owner,
                        object_ids: objects,
                        next: 0,
                        end,
                    });
                }
                // A lone card placed on the bottom keeps a known position.
                (LibraryEnd::BottomRandom, _) | (LibraryEnd::Bottom, 1) => {
                    self.place_library_order(owner, &mut objects, end);
                }
                _ => {
                    for object in objects {
                        if let Some(appearance) = self.latest_appearance(object) {
                            let renewed = self.reorder_in_library(appearance, end);
                            if end == LibraryEnd::Top {
                                self.remember_placed_top(renewed.into_id(), object, frame);
                            }
                        }
                    }
                }
            }
        }
        order
    }

    /// Put cards already in `player`'s library at `end`, first to draw
    /// first, replacing each id with the card's new appearance. An owner
    /// who chose the order remembers it; a random order (CR 401.4) is
    /// known to nobody, but a single card's place is fixed.
    pub(crate) fn place_library_order(
        &mut self,
        player: PlayerId,
        objects: &mut [ObjectId],
        end: LibraryEnd,
    ) {
        match (end, &mut *objects) {
            (LibraryEnd::Top, _) => return self.put_on_top_of_library(player, objects),
            (LibraryEnd::BottomRandom, []) => return,
            (LibraryEnd::BottomRandom, [object])
                if self.state.zones.top(ZoneType::Library, player) == Some(*object) =>
            {
                // Everyone can track a single top card moving to the bottom.
                let bottom = self.state.zones.size(ZoneType::Library, player) - 1;
                self.state.known_library_mut(player).move_top_to(bottom);
                let appearance = self.latest_appearance(*object).expect("library top");
                *object = self.place_in_library(player, appearance, 0).into_id();
                self.assert_library_knowledge();
                return;
            }
            (LibraryEnd::BottomRandom, _) => objects.shuffle(self.state.rng_mut()),
            (LibraryEnd::Bottom, _) => {}
            (LibraryEnd::FromTop(_), _) => {
                unreachable!("ordered cards go to an end of the library")
            }
        }
        let random = end == LibraryEnd::BottomRandom && objects.len() > 1;
        self.put_on_bottom_of_library_in_order(player, objects, false, random);
        if end == LibraryEnd::Bottom {
            self.remember_library_objects(player, objects);
        } else if objects.len() > 1 {
            self.forget_library_order(player);
        }
    }

    /// Group cards by the owner whose library they go to, in first-seen order.
    pub(crate) fn by_library_owner(
        &self,
        objects: impl IntoIterator<Item = ObjectId>,
    ) -> Vec<(PlayerId, Vec<ObjectId>)> {
        let mut groups: Vec<(PlayerId, Vec<ObjectId>)> = Vec::new();
        for object in objects {
            let owner = self.state[object].owner;
            match groups.iter_mut().find(|(seat, _)| *seat == owner) {
                Some((_, mine)) => mine.push(object),
                None => groups.push((owner, vec![object])),
            }
        }
        groups
    }

    fn finish_card_selection(&mut self, suspended: SuspendedResolution) {
        let Decision::SelectObjects {
            origin,
            pool,
            selected,
            from,
            effects,
            if_declined,
            walk,
            ..
        } = suspended.decision
        else {
            unreachable!("card selection");
        };
        let library_top = matches!(from, Some(SelectionDomain::LibraryTop(_))) && pool.len() == 1;
        let unselected: Vec<ObjectId> = pool
            .into_iter()
            .filter(|object| !selected.contains(object) && self.selection_present(origin, *object))
            .collect();
        if let SelectionOrigin::AsEnters(how) = origin {
            let mut frame = suspended.frame;
            let mut batch = frame.batch.take().expect("retained entry");
            self.choose_entry_move(&mut batch, how, selected);
            frame.batch = Some(batch);
            self.run_frame(frame);
            return;
        }
        if let Some(mut walk) = walk {
            walk.chosen.extend(selected);
            walk.unchosen.extend(unselected);
            let mut frame = suspended.frame;
            let next = self.walk_selection(*walk, effects, &mut frame);
            self.continue_resolution(frame, next);
            return;
        }
        let effects = if selected.is_empty() {
            if_declined
        } else {
            effects
        };
        let mut frame = suspended.frame;
        let from = from.as_ref().and_then(SelectionDomain::whole_zone).cloned();
        frame.select_scope(selected, unselected, from, effects);
        frame.selected_library_top = library_top;
        self.run_frame(frame);
    }

    /// Put one more counter of each existing kind on the recipients in one batch.
    pub(super) fn one_more_of_each_counter_kind(
        &self,
        recipients: impl IntoIterator<Item = Affected>,
        by: PlayerId,
    ) -> EventBatch {
        let mut events = Vec::new();
        for recipient in recipients {
            let counters = match recipient {
                Affected::Player(seat) => &self.state.players[seat.0].counters,
                Affected::Object(object) => {
                    let Some(permanent) = self
                        .state
                        .permanent_of(object)
                        .and_then(|id| self.state.permanents[id].as_ref())
                    else {
                        continue;
                    };
                    &permanent.counters
                }
                Affected::NextSpell(_) => continue,
            };
            events.extend(
                counters
                    .iter()
                    .filter_map(|(kind, _)| ProposedEvent::put_counters(recipient, kind, 1, by)),
            );
        }
        self.event_batch(EventBinding::None, events)
    }

    fn finish_proliferate(&mut self, mut suspended: SuspendedResolution) {
        let Decision::Proliferate { player, chosen, .. } = suspended.decision else {
            unreachable!("proliferate decision")
        };
        let recipients = chosen
            .into_iter()
            .filter_map(|target| self.affected_target(target));
        suspended.frame.batch = Some(self.one_more_of_each_counter_kind(recipients, player));
        self.run_frame(suspended.frame);
    }

    /// Commit the chosen graveyard cards as one batch, then order the kept
    /// cards. The frame's completion announces Surveilled only after ordering.
    fn finish_surveil_selection(&mut self, mut suspended: SuspendedResolution) {
        let Decision::Surveil {
            player,
            looked,
            graveyard,
        } = &mut suspended.decision
        else {
            unreachable!("surveil selection");
        };
        // A private selection can change any position in the inspected prefix.
        // The public suffix still shifts predictably with each actual departure.
        if !graveyard.is_empty() {
            self.forget_public_library_prefix(*player, looked.len());
        }
        let events = graveyard.iter().map(|object| {
            self.zone_move_proposal(
                *object,
                ZoneType::Graveyard,
                ZoneEntry {
                    library_departure: LibraryDeparture::Inspected,
                    ..Default::default()
                },
            )
        });
        let batch = self.event_batch(EventBinding::Surveil, events);
        self.stage_public_surveil(*player, looked.len() as u32, graveyard.len() as u32);
        looked.retain(|object| !graveyard.contains(object));
        // A single kept card is already in order. The batch shifts its known
        // position when the selected cards actually leave the library.
        let next = (looked.len() > 1).then(|| Decision::OrderLibrary {
            player: *player,
            object_ids: std::mem::take(looked),
            next: 0,
            end: LibraryEnd::Top,
        });
        suspended.frame.batch = Some(batch);
        self.continue_resolution(suspended.frame, next);
    }

    /// Reorder inspected cards, first to draw first. Compare their final
    /// positions before any intermediate placements shift the other cards.
    fn put_on_top_of_library(&mut self, player: PlayerId, objects: &mut [ObjectId]) {
        self.remember_library_decklist(player);
        for (position, object) in objects.iter_mut().enumerate() {
            if self.was_revealed_in_library(player, *object)
                && self.library_from_top(player).nth(position) != Some(*object)
            {
                let appearance = self
                    .latest_appearance(*object)
                    .expect("revealed library object");
                *object = self
                    .renew_library_appearance(player, appearance)
                    .arrival
                    .into_id();
            }
        }
        self.forget_public_library_prefix(player, objects.len());
        for object in objects.iter().rev() {
            self.state.reposition_library(player, *object, usize::MAX);
        }
        self.remember_library_objects(player, objects);
        self.assert_library_knowledge();
    }

    /// Return to the resolution window that started a cast or land play.
    /// `None`: no window is waiting. `Some(None)`: the window stays open and
    /// holds the decision. `Some(Some(frame))`: the window closed; keep
    /// resolving its frame.
    fn resume_cast_caller(&mut self) -> Option<Option<EffectFrame>> {
        let mut caller = *self.state.cast_caller_mut().take()?;
        // The window stays open while it allows another cast and offers a
        // candidate.
        match caller.decision {
            Decision::CastDuringResolution {
                player, ref offer, ..
            } if self.resolution_window_open(player, offer) => {
                *self.state.suspended_decision_mut() = Some(caller);
                return Some(None);
            }
            Decision::CastDuringResolution { offer, .. } => {
                self.close_cast_window(offer, &mut caller.frame)
            }
            _ => {}
        }
        Some(Some(caller.frame))
    }

    /// Close a resolution cast window: with nothing cast, its "if you don't"
    /// instructions run next in `frame`; offered exiled cards not cast go
    /// where the window says.
    pub(crate) fn close_cast_window(&mut self, offer: CastOffer, frame: &mut EffectFrame) {
        frame.prepend_effects(offer.if_none_cast.into_iter());
        match offer.leftover {
            Leftover::Stay => {}
            Leftover::Hand => {
                if let OfferedCards::Objects(objects) = offer.cards {
                    for object in objects {
                        if self.state.zones.zone_of(object) == Some(ZoneType::Exile) {
                            let owner = self.state[object].owner;
                            if let Some(appearance) = self.latest_appearance(object) {
                                let _ = self.reveal_object_to_hand(
                                    appearance,
                                    owner,
                                    ZoneEntry::default(),
                                );
                            }
                        }
                    }
                }
            }
            Leftover::Bottom(mut objects) => {
                objects.retain_mut(|object| {
                    // Looked-at library cards are already home; they only
                    // join the random placement.
                    if self.state.zones.zone_of(*object) == Some(ZoneType::Library) {
                        return true;
                    }
                    if self.state.zones.zone_of(*object) != Some(ZoneType::Exile) {
                        return false;
                    }
                    let Some(moved) = self.latest_appearance(*object).and_then(|appearance| {
                        self.move_object_with_entry(
                            appearance,
                            ZoneType::Library,
                            ZoneEntry::default(),
                        )
                    }) else {
                        return false;
                    };
                    *object = moved.arrival.into_id();
                    true
                });
                for (owner, mut arrivals) in self.by_library_owner(objects) {
                    self.place_library_order(owner, &mut arrivals, LibraryEnd::BottomRandom);
                }
            }
        }
    }

    /// Put library cards on the bottom of `player`'s library, the last of
    /// `placed` lowest (the first when `first_at_bottom`), then renew the
    /// revealed ones (CR 701.20d): those the whole operation moved, or all
    /// of them when it put them in a random order. A revealed card the
    /// operation shifts without placing keeps its appearance.
    fn put_on_bottom_of_library_in_order(
        &mut self,
        player: PlayerId,
        placed: &mut [ObjectId],
        first_at_bottom: bool,
        random: bool,
    ) {
        self.forget_library_order(player);
        let index_of = |game: &Self, object: ObjectId| {
            game.state
                .zones
                .zone_objects(ZoneType::Library, player)
                .iter()
                .position(|card| *card == object)
        };
        let before: Vec<_> = placed
            .iter()
            .map(|&object| index_of(self, object))
            .collect();
        let mut order = placed.to_vec();
        if first_at_bottom {
            order.reverse();
        }
        for object in order {
            self.state.reposition_library(player, object, 0);
        }
        for (object, before) in placed.iter_mut().zip(before) {
            if self.was_revealed_in_library(player, *object)
                && (random || index_of(self, *object) != before)
            {
                let appearance = self
                    .latest_appearance(*object)
                    .expect("revealed library object");
                *object = self
                    .renew_library_appearance(player, appearance)
                    .arrival
                    .into_id();
            }
        }
        self.state
            .library_order_pins_mut(player)
            .extend(placed.iter().copied());
    }

    /// Put a card already in its owner's library at one end: a reorder
    /// within one zone, so no zone change (CR 400.7) and no zone-move
    /// inverse applies. Index 0 is the bottom; the last card is the top.
    pub(crate) fn reorder_in_library(
        &mut self,
        appearance: LatestAppearance,
        end: LibraryEnd,
    ) -> LatestAppearance {
        let owner = self.state[appearance.id()].owner;
        let index = self.library_index(owner, end, 1);
        self.reposition_library_object(owner, appearance, index)
    }

    /// A card the resolution put on top of its owner's library: the
    /// resolving player saw it, and a revealed one (Campus Guide) is public.
    pub(crate) fn remember_placed_top(
        &mut self,
        object: ObjectId,
        previous: ObjectId,
        frame: &EffectFrame,
    ) {
        let owner = self.state[object].owner;
        let definition = self.state[object].definition_id;
        let public = frame.selected_revealed && frame.selected.contains(&previous);
        let knowledge = self.state.known_library_mut(owner);
        if public {
            knowledge.public.insert(0, definition);
            LibraryKnowledge::bound(&mut knowledge.public);
        }
        if public || frame.controller == owner {
            knowledge.own.insert(0, definition);
            LibraryKnowledge::bound(&mut knowledge.own);
        }
        self.assert_library_knowledge();
    }

    /// Reveal cards from the top of `player`'s library until one matches
    /// `predicate` (CR 701.20a), returning the match and the cards revealed
    /// before it, from the top. The cards stay in the library while
    /// revealed, so both seats learn them and their positions; the caller's
    /// instructions move them.
    pub(crate) fn reveal_until(
        &mut self,
        player: PlayerId,
        predicate: &CardPredicate,
        count: u8,
        asker: Asker<'_>,
    ) -> (Vec<ObjectId>, Vec<ObjectId>) {
        let (mut found, mut revealed) = (Vec::new(), Vec::new());
        for object in self.library_from_top(player) {
            if found.len() == usize::from(count) {
                break;
            }
            if self.object_matches_predicate(object, predicate, asker) {
                found.push(object);
            }
            revealed.push(object);
        }
        self.reveal_cards(&revealed);
        self.reveal_library_objects(player, &revealed);
        self.remember_library_objects(player, &revealed);
        revealed.retain(|object| !found.contains(object));
        (found, revealed)
    }

    /// Arbitrary reorders invalidate positional facts at the mutation boundary.
    pub(crate) fn reposition_library_object(
        &mut self,
        owner: PlayerId,
        appearance: LatestAppearance,
        index: usize,
    ) -> LatestAppearance {
        self.forget_library_order(owner);
        let arrival = self.place_in_library(owner, appearance, index);
        self.state
            .library_order_pins_mut(owner)
            .insert(arrival.id());
        arrival
    }
}

#[cfg(test)]
mod learn_tests {
    use super::*;
    use crate::{decision::Command, format, search_state::witness, state::player::PlayerConfig};
    use std::collections::BTreeMap;

    fn counts(entries: &[(&str, usize)]) -> BTreeMap<String, usize> {
        entries
            .iter()
            .map(|(name, count)| (name.to_string(), *count))
            .collect()
    }

    fn game_with_deck(deck: &[(&str, usize)], sideboard: &[(&str, usize)]) -> Game {
        let mut game = Game::new(
            vec![
                PlayerConfig::new("learner", counts(deck)).with_sideboard(counts(sideboard)),
                PlayerConfig::new("opponent", counts(&[("Plains", 40)]))
                    .with_sideboard(counts(&[("Fancy Footwork", 1)])),
            ],
            17,
            false,
        );
        game.keep_opening_hands();
        game
    }

    fn game(sideboard: &[(&str, usize)]) -> Game {
        game_with_deck(&[("Island", 40)], sideboard)
    }

    fn distinct_card_names(count: usize) -> Vec<String> {
        format::eligible_cards()
            .take(count)
            .map(|card| card.name.clone())
            .collect()
    }

    #[test]
    fn card_choices_exclude_transient_tokens_without_removing_them() {
        let mut game = game(&[]);
        let player = PlayerId(0);
        let permanent = game.create_token("token.spirit", player).unwrap();
        let token = game.state.permanents[permanent].as_ref().unwrap().object;
        let token = game.move_object(token, ZoneType::Hand);
        learn(&mut game);
        assert!(game.action_space().unwrap().actions.iter().all(|action| {
            !matches!(action, Action::LearnDiscard { object, .. } if *object == token)
        }));
        assert!(game
            .execute_decision_action(&Action::LearnDiscard {
                player,
                object: token
            })
            .is_err());
        assert!(game.state.zones.contains(token, ZoneType::Hand, player));
        assert!(game.state.suspended_decision.is_some());
        let token = game.move_object(token, ZoneType::Graveyard);
        let card = game.state.players[player.0].deck[0];
        game.move_object(game.state.object_of(card), ZoneType::Graveyard);
        let spec = crate::state::ability::TargetSpec::graveyard_card(CardPredicate::default());
        let token_target = Target::GraveyardCard(game.state.live(token).unwrap());
        assert!(!game.test_target_is_legal(token_target, &spec, player));
        assert_eq!(
            game.legal_targets_for_spec(&spec, player),
            vec![Target::GraveyardCard(
                game.state.live(game.state.object_of(card)).unwrap()
            ),]
        );
    }

    fn learn(game: &mut Game) {
        game.run_frame(EffectFrame::new(PlayerId(0), vec![Effect::Learn]));
        game.publish_action_space(game.suspended_decision_action_space().unwrap());
    }

    fn take(game: &mut Game, object: ObjectId) {
        game.execute_decision_action(&Action::LearnTakeLesson {
            player: PlayerId(0),
            object,
        })
        .unwrap();
    }

    #[test]
    fn learn_retrieves_each_supported_lesson_without_drawing_or_allocating() {
        for name in [
            "Firebending Lesson",
            "It'll Quench Ya!",
            "Accumulate Wisdom",
            "Yip Yip!",
            "Fancy Footwork",
        ] {
            let mut game = game(&[(name, 1)]);
            let card = game.state.players[0].sideboard[0];
            assert!(game.state.live(game.state.object_of(card)).is_none());
            let deck = game.state.players[0].deck.to_vec();
            assert!(!deck.contains(&card));
            learn(&mut game);
            let before = witness(&game);
            let library = game
                .state
                .zones
                .zone_objects(ZoneType::Library, PlayerId(0))
                .to_vec();
            let hand_count = game.state.zones.size(ZoneType::Hand, PlayerId(0));
            let card_count = game.state.objects.len();
            let event_count = game.state.events.len();
            let lesson = game.state.object_of(card);
            take(&mut game, lesson);
            assert_eq!(game.state.objects.len(), card_count);
            assert_eq!(
                game.state.zones.size(ZoneType::Hand, PlayerId(0)),
                hand_count + 1
            );
            assert!(game.state.zones.contains(
                game.state.object_of(card),
                ZoneType::Hand,
                PlayerId(0)
            ));
            assert_eq!(game.state[game.state.object_of(card)].name, name);
            assert!(game.state.live(game.state.object_of(card)).is_some());
            assert_eq!(*game.state.players[0].deck, *deck);
            assert_eq!(
                game.state
                    .zones
                    .zone_objects(ZoneType::Library, PlayerId(0))
                    .to_vec(),
                library
            );
            assert_eq!(
                witness(&game).diagnostics.rng_probe,
                before.diagnostics.rng_probe
            );
            assert!(game.state.suspended_decision.is_none());
            let events: Vec<_> = game.state.events.iter().skip(event_count).collect();
            assert!(events.iter().any(|event| matches!(event, GameEvent::CardMoved { object_id: moved, from: None, to: ZoneType::Hand, .. } if *moved == game.state.object_of(card))));
            assert!(!events
                .iter()
                .any(|event| matches!(event, GameEvent::CardDrawn { .. })));
        }
    }

    #[test]
    fn learn_consumes_each_physical_copy_once_in_every_destination() {
        for destination in [ZoneType::Hand, ZoneType::Graveyard, ZoneType::Exile] {
            let mut game = game(&[("Firebending Lesson", 2)]);
            let roster = game.state.players[0].sideboard.clone();
            learn(&mut game);
            let lesson = game.state.object_of(roster[0]);
            take(&mut game, lesson);
            if destination != ZoneType::Hand {
                game.move_object(game.state.object_of(roster[0]), destination);
            }
            learn(&mut game);
            let before = witness(&game);
            assert!(game
                .execute_decision_action(&Action::LearnTakeLesson {
                    player: PlayerId(0),
                    object: game.state.object_of(roster[0])
                })
                .is_err());
            assert_eq!(witness(&game), before);
            let lesson = game.state.object_of(roster[1]);
            take(&mut game, lesson);
            learn(&mut game);
            assert!(!game
                .action_space()
                .unwrap()
                .actions
                .iter()
                .any(|action| matches!(action, Action::LearnTakeLesson { .. })));
            assert_eq!(game.state.players[0].sideboard, roster);
        }
    }

    #[test]
    fn learn_rejects_wrong_owner_nonlesson_unowned_and_wrong_actor_atomically() {
        let mut game = game(&[("Firebending Lesson", 1), ("Island", 1)]);
        learn(&mut game);
        let opponent_card = game.state.players[1].sideboard[0];
        let nonlesson = *game.state.players[0]
            .sideboard
            .iter()
            .find(|&&object| {
                game.state.source_base(game.state.object_of(object)).1.name == "Island"
            })
            .unwrap();
        let lesson = *game.state.players[0]
            .sideboard
            .iter()
            .find(|&&object| {
                game.state.source_base(game.state.object_of(object)).1.name == "Firebending Lesson"
            })
            .unwrap();
        for action in [
            Action::LearnTakeLesson {
                player: PlayerId(0),
                object: game.state.object_of(opponent_card),
            },
            Action::LearnTakeLesson {
                player: PlayerId(0),
                object: game.state.object_of(nonlesson),
            },
            Action::LearnTakeLesson {
                player: PlayerId(0),
                object: {
                    let mut zones = crate::state::zone::ZoneManager::default();
                    for _ in 0..game.state.objects.len() {
                        zones.allocate();
                    }
                    zones.allocate()
                },
            },
            Action::LearnTakeLesson {
                player: PlayerId(1),
                object: game.state.object_of(lesson),
            },
            Action::LearnDiscard {
                player: PlayerId(0),
                object: game.state.object_of(lesson),
            },
        ] {
            let before = witness(&game);
            assert!(game.execute_decision_action(&action).is_err());
            assert_eq!(witness(&game), before);
        }
    }

    #[test]
    fn learn_empty_hand_and_empty_sideboard_have_exact_choices() {
        for sideboard in [vec![], vec![("Firebending Lesson", 1)], vec![("Island", 1)]] {
            let mut game = game(&sideboard);
            let hand = game
                .state
                .zones
                .zone_objects(ZoneType::Hand, PlayerId(0))
                .to_vec();
            for object in hand {
                game.move_object(object, ZoneType::Graveyard);
            }
            learn(&mut game);
            let actions = &game.action_space().unwrap().actions;
            assert!(!actions
                .iter()
                .any(|action| matches!(action, Action::LearnDiscard { .. })));
            assert_eq!(
                actions.len(),
                if sideboard
                    .first()
                    .is_some_and(|(name, _)| *name == "Firebending Lesson")
                {
                    2
                } else {
                    1
                }
            );
            let before = game.state.deterministic_hash();
            let zones = game.state.zones.clone();
            game.execute_decision_action(&Action::Decline {
                player: PlayerId(0),
            })
            .unwrap();
            assert_eq!(
                serde_json::to_value(&game.state.zones).unwrap(),
                serde_json::to_value(&zones).unwrap()
            );
            assert_ne!(
                game.state.deterministic_hash(),
                before,
                "suspended continuation completes"
            );
        }
    }

    #[test]
    fn learn_sideboard_projection_is_private_complete_and_consumed_once() {
        use crate::agent::observation::Observation;

        let distinct_hand = distinct_card_names(35);
        let deck_entries: Vec<(&str, usize)> = distinct_hand
            .iter()
            .map(|name| (name.as_str(), 1))
            .chain(std::iter::once(("Island", 10)))
            .collect();
        let mut game = game_with_deck(&deck_entries, &[("Firebending Lesson", 40), ("Island", 1)]);
        let initial = Observation::for_player(&game, PlayerId(0));
        assert_eq!(initial.agent_sideboard.len(), 41);
        assert_eq!(
            initial
                .agent
                .sideboard_counts
                .as_ref()
                .unwrap()
                .values()
                .sum::<u32>(),
            41
        );
        assert_eq!(
            initial.agent.sideboard_counts,
            initial.agent.remaining_sideboard_counts
        );
        assert!(initial.agent_sideboard.iter().all(|outside| {
            initial
                .agent_cards
                .iter()
                .all(|object| object.id != outside.candidate_id)
        }));
        let other = Observation::for_player(&game, PlayerId(1));
        assert_eq!(other.agent_sideboard.len(), 1);
        assert_eq!(other.agent_sideboard[0].name, "Fancy Footwork");
        assert_eq!(
            other.opponent.sideboard_counts,
            initial.agent.sideboard_counts
        );
        assert!(other.action_space.actions.is_empty());

        // Move the 35 distinct cards into hand so LearnTakeLesson lands past
        // index 32 even after the 40 identical sideboard Lessons fold to one offer.
        for name in &distinct_hand {
            if !game
                .state
                .zones
                .zone_objects(ZoneType::Hand, PlayerId(0))
                .iter()
                .any(|&obj| game.state[obj].name == *name)
            {
                game.scenario_force_card_in_hand(PlayerId(0), name).unwrap();
            }
        }
        learn(&mut game);
        let deciding = Observation::for_player(&game, PlayerId(0));
        let retrievals: Vec<_> = deciding
            .action_space
            .actions
            .iter()
            .filter(|action| {
                action.action_type == crate::agent::action::ActionType::LearnTakeLesson
            })
            .collect();
        assert_eq!(retrievals.len(), 1);
        for action in &retrievals {
            assert_eq!(action.focus.len(), 1);
            let outside = deciding
                .agent_sideboard
                .iter()
                .find(|object| object.candidate_id == action.focus[0])
                .unwrap();
            assert_eq!(outside.name, "Firebending Lesson");
        }
        let chosen = retrievals[0].focus[0];
        let index = deciding
            .action_space
            .actions
            .iter()
            .rposition(|action| {
                action.action_type == crate::agent::action::ActionType::LearnTakeLesson
            })
            .unwrap();
        assert!(index > 32);
        let before = witness(&game);
        let mut branch = game.clone();
        let frame = branch.semantic_decision_frame().unwrap();
        branch
            .execute_semantic_command(&Command {
                command_id: "outside-projection".into(),
                expected_revision: frame.revision,
                offer_id: frame.offers[index].id.0,
                object_preconditions: vec![],
            })
            .unwrap();
        let after = Observation::for_player(&branch, PlayerId(0));
        assert_eq!(after.agent_sideboard.len(), 40);
        assert!(after
            .agent_sideboard
            .iter()
            .all(|object| object.candidate_id != chosen));
        assert!(after
            .agent_cards
            .iter()
            .any(|object| object.id == chosen && object.zone == ZoneType::Hand));
        assert_eq!(after.agent.sideboard_counts, initial.agent.sideboard_counts);
        assert_eq!(
            after
                .agent
                .remaining_sideboard_counts
                .as_ref()
                .unwrap()
                .values()
                .sum::<u32>(),
            40
        );
        let other_after = Observation::for_player(&branch, PlayerId(1));
        assert_eq!(
            other_after.opponent.remaining_sideboard_counts,
            after.agent.remaining_sideboard_counts
        );
        assert_eq!(other_after.opponent.known_hand.values().sum::<u32>(), 1);
        assert_eq!(other_after.agent_sideboard, other.agent_sideboard);
        assert_eq!(witness(&game), before);
    }

    #[test]
    fn learn_complete_offers_execute_beyond_thirty_two_and_reject_stale_reuse() {
        let distinct_hand = distinct_card_names(40);
        let deck_entries: Vec<(&str, usize)> = distinct_hand
            .iter()
            .map(|name| (name.as_str(), 1))
            .collect();
        let mut game = game_with_deck(&deck_entries, &[("Firebending Lesson", 1)]);
        for name in &distinct_hand {
            if !game
                .state
                .zones
                .zone_objects(ZoneType::Hand, PlayerId(0))
                .iter()
                .any(|&obj| game.state[obj].name == *name)
            {
                game.scenario_force_card_in_hand(PlayerId(0), name).unwrap();
            }
        }
        learn(&mut game);
        let source = game.clone();
        let before = witness(&source);
        let frame = game.semantic_decision_frame().unwrap();
        assert_eq!(
            frame.offers.len(),
            game.action_space().unwrap().actions.len()
        );
        assert!(frame.offers.len() > 40);
        let index = game
            .action_space()
            .unwrap()
            .actions
            .iter()
            .rposition(|action| matches!(action, Action::LearnTakeLesson { .. }))
            .unwrap();
        assert!(index > 32);
        let command = Command {
            command_id: "take-last-lesson".into(),
            expected_revision: frame.revision,
            offer_id: frame.offers[index].id.0,
            object_preconditions: vec![],
        };
        game.execute_semantic_command(&command).unwrap();
        let committed = witness(&game);
        assert!(game.execute_semantic_command(&command).is_err());
        assert_eq!(witness(&game), committed);
        assert_eq!(witness(&source), before);
    }

    #[test]
    fn learn_retrieval_forks_and_rolls_back_outside_inventory() {
        let mut source = game(&[("Firebending Lesson", 2)]);
        learn(&mut source);
        let source_witness = witness(&source);
        let mut branch = source.clone();
        let sibling = source.clone();
        let mark = branch.clone();
        let action_index = branch
            .action_space()
            .unwrap()
            .actions
            .iter()
            .position(|action| matches!(action, Action::LearnTakeLesson { .. }))
            .unwrap();
        branch.step(action_index).unwrap();
        let retrieved = witness(&branch);
        let nested = branch.clone();
        branch.step(0).unwrap();
        branch = nested;
        assert_eq!(witness(&branch), retrieved);
        branch = mark;
        assert_eq!(witness(&branch), source_witness);
        assert_eq!(witness(&source), source_witness);
        assert_eq!(witness(&sibling), source_witness);
    }

    #[test]
    fn learn_reveal_is_ordered_public_definition_and_known_hand_is_not_a_hand_leak() {
        use crate::agent::observation::{EventEntityKind, EventType, Observation};
        let mut game = game(&[("Firebending Lesson", 1)]);
        let card = game.state.players[0].sideboard[0];
        let definition = game.state.cards[card].definition;
        learn(&mut game);
        let before = game.semantic_observation(PlayerId(1)).unwrap();
        let event_start = game.state.events.len();
        let lesson = game.state.object_of(card);
        take(&mut game, lesson);
        let events: Vec<_> = game.state.events.iter().skip(event_start).collect();
        assert!(
            matches!(events[0], GameEvent::CardRevealed { owner: PlayerId(0), definition: d } if *d == definition)
        );
        assert!(matches!(
            events[1],
            GameEvent::CardMoved {
                from: None,
                to: ZoneType::Hand,
                ..
            }
        ));
        let reveal = Observation::event_data(&game, events[0], PlayerId(1));
        assert_eq!(reveal[0].event_type, EventType::CardRevealed as i32);
        assert_eq!(reveal[0].source_kind, EventEntityKind::Definition as i32);
        assert_eq!(reveal[0].source_id, definition.0 as i32);
        assert_eq!(reveal[0].source_incarnation, -1);
        let owner = Observation::for_player(&game, PlayerId(0));
        let other = Observation::for_player(&game, PlayerId(1));
        assert_eq!(owner.agent.known_hand, other.opponent.known_hand);
        assert_eq!(other.opponent.known_hand.get(&definition.0), Some(&1));
        assert!(!other
            .opponent_cards
            .iter()
            .any(|card| card.zone == ZoneType::Hand));
        assert_ne!(
            before.identity.viewer_state_hash,
            game.semantic_observation(PlayerId(1))
                .unwrap()
                .identity
                .viewer_state_hash
        );
        game.draw_cards(PlayerId(0), 1);
        assert_eq!(game.state.players[0].known_hand.get(&definition), Some(&1));
        // Rebuilding a viewer projection needs no event queue or client memory.
        game.take_observation_events();
        assert_eq!(
            Observation::for_player(&game, PlayerId(1))
                .opponent
                .known_hand
                .get(&definition.0),
            Some(&1)
        );
        let with_knowledge = game.state.deterministic_hash();
        let mut without = game.clone();
        without.state.players[0].known_hand.clear();
        assert_ne!(without.state.deterministic_hash(), with_knowledge);
    }

    fn small_known_hand_game() -> Game {
        let mut game = Game::new(
            vec![
                PlayerConfig::new(
                    "learner",
                    counts(&[("Firebending Lesson", 2), ("Island", 2)]),
                )
                .with_sideboard(counts(&[("Firebending Lesson", 2)])),
                PlayerConfig::new("opponent", counts(&[("Plains", 40)])),
            ],
            17,
            false,
        );
        game.keep_opening_hands();
        // One unknown hand slot, a residual pool of two Lessons and two Islands.
        let deck = game.state.players[0].deck.to_vec();
        for card in deck {
            game.move_object(game.state.object_of(card), ZoneType::Library);
        }
        let island = game.state.players[0]
            .deck
            .iter()
            .copied()
            .find(|card| game.state[game.state.object_of(*card)].name == "Island")
            .unwrap();
        game.move_object(game.state.object_of(island), ZoneType::Hand);
        learn(&mut game);
        let card = game.state.players[0].sideboard[0];
        let lesson = game.state.object_of(card);
        take(&mut game, lesson);
        game
    }

    #[test]
    fn hidden_hand_constraints_match_exact_domain_without_truth() {
        use crate::possible_worlds::{HiddenHandConstraints, PossibleWorldSpace};
        let mut game = small_known_hand_game();
        let viewer = PlayerId(1);
        assert_eq!(game.action_space().unwrap().player, Some(PlayerId(0)));
        let mut before = HiddenHandConstraints::for_viewer(&game, viewer);
        let exact = PossibleWorldSpace::for_viewer(&game, viewer).projection();
        assert_eq!(before.pool, exact.pool);
        assert_eq!(before.known_hand, exact.known_hand);
        assert_eq!(before.hand_size, exact.hand_size);
        game.determinize(viewer, 781).unwrap();
        let after = HiddenHandConstraints::for_viewer(&game, viewer);
        before.source_observation.revision += 1;
        assert_eq!(before, after);
    }

    #[test]
    fn learn_possible_worlds_use_residual_copy_weights_and_reject_missing_knowledge() {
        use crate::possible_worlds::{PossibleWorldSpace, WorldQuery};
        let game = small_known_hand_game();
        let space = PossibleWorldSpace::for_viewer(&game, PlayerId(1));
        assert_eq!(
            space.projection().known_hand,
            BTreeMap::from([("Firebending Lesson".to_string(), 1)])
        );
        assert_eq!(space.pool().values().sum::<u32>(), 5); // unchosen sideboard excluded
        assert_eq!(space.hand_size(), 2);
        assert_eq!(space.total_weight(), 4); // C(4 residual copies, 1 unknown slot)
        assert_eq!(space.worlds().len(), 2);
        for world in space.worlds() {
            assert_eq!(world.weight, 2); // no extra multiplicity for the known Lesson
            assert!(world.hand["Firebending Lesson"] >= 1);
            let branch = space.materialize(&game, world, 42).unwrap();
            assert_eq!(
                branch.state.players[0].known_hand,
                game.state.players[0].known_hand
            );
            assert_eq!(
                crate::possible_worlds::viewer_observation(&branch, PlayerId(1)),
                crate::possible_worlds::viewer_observation(&game, PlayerId(1))
            );
        }
        let excludes = WorldQuery::Lacks {
            card: "Firebending Lesson".to_string(),
            fewer_than: 1,
        };
        assert_eq!(space.support_receipt(&excludes).total_weight, 0);
        assert!(space.condition(&excludes).is_err());
        let mut forged = space.worlds()[0].clone();
        forged.hand = BTreeMap::from([("Island".to_string(), 2)]);
        assert!(space.materialize(&game, &forged, 42).is_err());
        let mut stale = game.clone();
        stale.state.players[0].known_hand.clear();
        assert!(space.materialize(&stale, &space.worlds()[0], 42).is_err());
    }

    #[test]
    fn learn_determinization_preserves_known_counts_refreshes_choices_and_ignores_copy_identity() {
        use crate::possible_worlds::PossibleWorldSpace;
        let mut source = small_known_hand_game();
        learn(&mut source);
        let before = witness(&source);
        let space = PossibleWorldSpace::for_viewer(&source, PlayerId(1));
        for index in 0..space.worlds().len() {
            let mut branch = space
                .materialize_index(
                    &source,
                    index,
                    42,
                    crate::possible_worlds::MaterializeMode::RefreshOpponentCommitment,
                )
                .unwrap();
            let hand = branch.state.zones.zone_objects(ZoneType::Hand, PlayerId(0));
            for action in &branch.action_space().unwrap().actions {
                if let Action::LearnDiscard { object, .. } = action {
                    assert!(hand.contains(*object));
                }
            }
            let action_index = branch
                .action_space()
                .unwrap()
                .actions
                .iter()
                .position(|action| matches!(action, Action::LearnTakeLesson { .. }))
                .unwrap();
            branch.step(action_index).unwrap();
            assert_eq!(branch.state.players[0].known_hand.values().sum::<u32>(), 2);
        }
        let mut seen = std::collections::BTreeSet::new();
        for seed in 0..32 {
            let mut branch = source.clone();
            branch.determinize(PlayerId(1), seed).unwrap();
            let hand = branch.state.zones.zone_objects(ZoneType::Hand, PlayerId(0));
            let lesson_count = hand
                .iter()
                .filter(|object| branch.state[**object].name == "Firebending Lesson")
                .count();
            assert!(lesson_count >= 1);
            seen.insert(lesson_count);
            let actions = &branch.action_space().unwrap().actions;
            let mut discard_objects: Vec<ObjectId> = actions
                .iter()
                .filter_map(|action| match action {
                    Action::LearnDiscard { object, .. } => Some(*object),
                    _ => None,
                })
                .collect();
            for &(idx, alias) in branch.action_aliases() {
                if matches!(actions.get(idx), Some(Action::LearnDiscard { .. })) {
                    discard_objects.push(alias);
                }
            }
            assert_eq!(discard_objects.len(), hand.len());
            for object in discard_objects {
                assert!(hand.contains(object));
            }
            assert_eq!(
                branch.state.players[0].known_hand,
                source.state.players[0].known_hand
            );
            assert_eq!(
                PossibleWorldSpace::for_viewer(&branch, PlayerId(1)).worlds(),
                space.worlds()
            );
            let index = actions
                .iter()
                .position(|action| matches!(action, Action::LearnDiscard { .. }))
                .unwrap();
            branch.step(index).unwrap();
        }
        assert_eq!(seen, std::collections::BTreeSet::from([1, 2]));
        assert_eq!(witness(&source), before);
        let own_choices = source.semantic_decision_frame().unwrap();
        let mut own = source.clone();
        own.determinize(PlayerId(0), 42).unwrap();
        assert_eq!(
            serde_json::to_value(own.semantic_decision_frame().unwrap()).unwrap(),
            serde_json::to_value(own_choices).unwrap()
        );

        let mut swapped = source.clone();
        let retrieved = source.state.players[0].sideboard[0];
        let duplicate = source.state.players[0]
            .deck
            .iter()
            .copied()
            .find(|object| {
                source.state[source.state.object_of(*object)].name == "Firebending Lesson"
            })
            .unwrap();
        // An identical main-deck physical copy can witness the known card.
        let (retrieved_object, duplicate_object) = (
            swapped.state.object_of(retrieved),
            swapped.state.object_of(duplicate),
        );
        swapped
            .state
            .place_object(retrieved_object, PlayerId(0), ZoneType::Library);
        swapped
            .state
            .place_object(duplicate_object, PlayerId(0), ZoneType::Hand);
        assert_eq!(
            crate::possible_worlds::viewer_observation(&swapped, PlayerId(1)),
            crate::possible_worlds::viewer_observation(&source, PlayerId(1))
        );
        assert_eq!(
            PossibleWorldSpace::for_viewer(&swapped, PlayerId(1)).projection(),
            space.projection()
        );
        let swapped_branch = space.materialize(&swapped, &space.worlds()[0], 42).unwrap();
        let source_branch = space.materialize(&source, &space.worlds()[0], 42).unwrap();
        assert_eq!(
            serde_json::to_value(&swapped_branch.state.zones).unwrap(),
            serde_json::to_value(&source_branch.state.zones).unwrap()
        );
    }

    #[test]
    fn learn_public_duplicate_departure_decrements_known_minimum_without_copy_identity() {
        let mut game = small_known_hand_game();
        let retrieved = game.state.players[0].sideboard[0];
        let definition = game.state[game.state.object_of(retrieved)].definition_id;
        let duplicate = game.state.players[0]
            .deck
            .iter()
            .copied()
            .find(|object| game.state[game.state.object_of(*object)].definition_id == definition)
            .unwrap();
        game.move_object(game.state.object_of(duplicate), ZoneType::Hand);
        assert_eq!(game.state.players[0].known_hand.get(&definition), Some(&1));
        game.move_object(game.state.object_of(duplicate), ZoneType::Graveyard);
        assert!(game.state.zones.contains(
            game.state.object_of(retrieved),
            ZoneType::Hand,
            PlayerId(0)
        ));
        assert!(game.state.players[0].known_hand.is_empty());
    }

    #[test]
    fn learn_nested_knowledge_and_search_fork_preserve_retained_roots() {
        let mut source = small_known_hand_game();
        learn(&mut source);
        source
            .state
            .suspended_decision
            .as_mut()
            .unwrap()
            .frame
            .queue
            .push_back(Effect::Learn);
        let before = witness(&source);
        let mut branch = source.clone();
        let sibling = source.clone();
        let outer = branch.clone();
        let card = branch.state.players[0].sideboard[0];
        let index = branch.action_space().unwrap().actions.iter().position(|action|
            matches!(action, Action::LearnDiscard { object: chosen, .. } if *chosen == branch.state.object_of(card))).unwrap();
        branch.step(index).unwrap();
        assert!(branch.state.players[0].known_hand.is_empty());
        let departed = witness(&branch);
        let inner = branch.clone();
        let index = branch
            .action_space()
            .unwrap()
            .actions
            .iter()
            .position(|action| matches!(action, Action::LearnTakeLesson { .. }))
            .unwrap();
        branch.step(index).unwrap();
        assert_eq!(branch.state.players[0].known_hand.values().sum::<u32>(), 1);
        branch.determinize(PlayerId(1), 22).unwrap();
        branch = inner;
        assert!(witness(&branch) == departed, "nested restore");
        branch = outer;
        assert!(witness(&branch) == before, "outer restore");
        assert!(witness(&source) == before);
        assert!(witness(&sibling) == before);
    }
}

#[cfg(test)]
mod payment_tests {
    use super::*;
    use crate::state::ability::{EffectValue, PaymentCost};
    use crate::state::payment::{How, Toward};
    use crate::{
        search_state::witness,
        state::{
            mana::{Color, Mana, ManaCost},
            player::PlayerConfig,
        },
    };
    use std::collections::BTreeMap;

    #[test]
    fn sacrifice_three_resolution_payment_reserves_distinct_permanents() {
        let player = PlayerId(0);
        let cost = PaymentCost::Sacrifice(crate::state::card::SacrificeCost {
            count: 3,
            predicate: CardPredicate::default(),
            another: false,
            attached_to_source: false,
        });
        let names = ["Island", "Plains", "Swamp"];
        for board in [2, 3] {
            let mut game = payment_game_with_deck(
                cost.clone(),
                names.into_iter().map(|name| (name.into(), 16)).collect(),
            );
            for name in names.into_iter().take(board) {
                game.scenario_force_battlefield(player, name, true).unwrap();
            }
            game.publish_action_space(game.suspended_decision_action_space().unwrap());
            for remaining in (1..=board).rev() {
                let actions = &game.action_space().unwrap().actions;
                if board == 2 {
                    assert_eq!(actions, &[Action::Decline { player }]);
                    game.step(0).unwrap();
                    break;
                }
                assert_eq!(game.battlefield_permanents(player).len(), board);
                assert_eq!(
                    actions
                        .iter()
                        .filter(|action| matches!(action, Action::SelectCard { .. }))
                        .count(),
                    remaining
                );
                assert_eq!(
                    actions
                        .iter()
                        .any(|action| matches!(action, Action::Decline { .. })),
                    remaining == board
                );
                game.step(0).unwrap();
            }
            assert_eq!(
                game.battlefield_permanents(player).len(),
                if board == 3 { 0 } else { 2 }
            );
        }
    }

    fn payment_game(cost: PaymentCost) -> Game {
        payment_game_with_deck(cost, BTreeMap::from([("Island".into(), 40)]))
    }

    fn payment_game_with_deck(cost: PaymentCost, deck: BTreeMap<String, usize>) -> Game {
        let mut game = Game::new(
            vec![
                PlayerConfig::new("payer", deck),
                PlayerConfig::new("other", BTreeMap::from([("Plains".into(), 40)])),
            ],
            165,
            false,
        );
        game.keep_opening_hands();
        game.run_frame(EffectFrame::new(
            PlayerId(0),
            vec![
                Effect::OptionalPayment {
                    cost: Box::new(cost),
                    if_paid: vec![Effect::draw_cards(EffectValue::Fixed(2))],
                    if_declined: vec![Effect::draw_cards(EffectValue::Fixed(1))],
                },
                Effect::draw_cards(EffectValue::Fixed(3)),
            ],
        ));
        game.publish_action_space(game.suspended_decision_action_space().unwrap());
        game
    }

    #[test]
    fn either_method_runs_exactly_one_selected_continuation_before_the_suffix() {
        for cost in [
            PaymentCost::Mana(ManaCost::parse("{0}")),
            PaymentCost::waterbend(0),
        ] {
            for paid in [false, true] {
                let mut game = payment_game(cost.clone());
                let before = game.state.zones.size(ZoneType::Hand, PlayerId(0));
                let action = if paid {
                    Action::PayCost {
                        player: PlayerId(0),
                    }
                } else {
                    Action::Decline {
                        player: PlayerId(0),
                    }
                };
                game.execute_decision_action(&action).unwrap();
                assert!(game.state.suspended_decision.is_none());
                assert_eq!(
                    game.state.zones.size(ZoneType::Hand, PlayerId(0)),
                    before + if paid { 5 } else { 4 }
                );
                assert!(game.execute_decision_action(&action).is_err());
            }
        }
    }

    #[test]
    fn failed_payment_keeps_the_pending_obligation_and_continuations() {
        for cost in [
            PaymentCost::Mana(ManaCost::parse("{2}")),
            PaymentCost::waterbend(2),
        ] {
            let mut game = payment_game(cost);
            let before = witness(&game);
            assert!(game
                .execute_decision_action(&Action::PayCost {
                    player: PlayerId(0)
                })
                .is_err());
            assert_eq!(witness(&game), before);
            let actions = &game.suspended_decision_action_space().unwrap().actions;
            assert_eq!(
                actions,
                &[Action::Decline {
                    player: PlayerId(0)
                }]
            );
        }
    }

    #[test]
    fn shared_payment_and_both_continuations_restore_across_nested_command_forks() {
        for cost in [
            PaymentCost::Mana(ManaCost::parse("{0}")),
            PaymentCost::waterbend(0),
        ] {
            let game = payment_game(cost);
            let root = witness(&game);
            for index in 0..game.action_space().unwrap().actions.len() {
                let mut branch = game.clone();
                let outer = branch.clone();
                branch.step(index).unwrap();
                let after_payment = witness(&branch);
                let inner = branch.clone();
                branch.step(0).unwrap();
                branch = inner;
                assert_eq!(witness(&branch), after_payment);
                branch = outer;
                assert_eq!(witness(&branch), root);
                assert_eq!(witness(&game), root);
            }
        }
    }

    fn apply_payment_action(game: &mut Game, predicate: impl Fn(&Action) -> bool) {
        let action_index = game
            .action_space()
            .unwrap()
            .actions
            .iter()
            .position(predicate)
            .expect("payment action is legal");
        game.step(action_index).unwrap();
    }

    #[test]
    fn phyrexian_resolution_payment_keeps_mana_life_and_decline_distinct() {
        let player = PlayerId(0);
        let life = Action::ChooseMode {
            player,
            mode: Color::Blue as usize,
        };
        let mana = Action::PayCost { player };
        let decline = Action::Decline { player };
        for mode in [
            crate::state::player::ManaPayment::Manual,
            crate::state::player::ManaPayment::Auto,
        ] {
            let mut game = payment_game(PaymentCost::Mana(ManaCost::parse("{U/P}")));
            let island = game
                .scenario_force_battlefield(player, "Island", true)
                .unwrap();
            game.mana_payment[0] = mode;
            game.tick().unwrap();
            let actions = &game.action_space().unwrap().actions;
            for action in [&life, &mana, &decline] {
                assert!(
                    actions.contains(action),
                    "missing {action:?} in {actions:?}"
                );
            }
            assert_eq!(
                game.action_description(&life).as_deref(),
                Some("Pay 2 life for {U/P}")
            );
            crate::scene::project(&game).unwrap().admit().unwrap();

            let before = game.state.zones.size(ZoneType::Hand, player);
            for (action, life_left, tapped, cards) in [
                (&life, 18, false, 5),
                (&mana, 20, true, 5),
                (&decline, 20, false, 4),
            ] {
                let mut branch = game.clone();
                apply_payment_action(&mut branch, |offer| offer == action);
                assert_eq!(branch.state.players[0].life, life_left);
                assert_eq!(
                    branch.state.permanents[island].as_ref().unwrap().tapped,
                    tapped
                );
                assert_eq!(
                    branch.state.zones.size(ZoneType::Hand, player),
                    before + cards
                );
            }

            game.state.players[0].life = 1;
            game.tap_permanent(island, false);
            game.tick().unwrap();
            assert_eq!(game.action_space().unwrap().actions, [decline.clone()]);
            let hash = game.state.deterministic_hash();
            assert!(game.execute_decision_action(&life).is_err());
            assert_eq!(game.state.deterministic_hash(), hash);
        }
    }

    #[test]
    fn krrik_can_pay_for_black_mana_during_resolution() {
        let player = PlayerId(0);
        let name = "K'rrik, Son of Yawgmoth";
        let mut game = payment_game_with_deck(
            PaymentCost::Mana(ManaCost::parse("{B}")),
            BTreeMap::from([("Swamp".into(), 39), (name.into(), 1)]),
        );
        game.scenario_force_battlefield(player, name, true).unwrap();
        game.scenario_force_battlefield(player, "Swamp", true)
            .unwrap();
        game.mana_payment[0] = crate::state::player::ManaPayment::Auto;
        game.tick().unwrap();
        let actions = &game.action_space().unwrap().actions;
        assert!(actions.contains(&Action::Decline { player }));
        assert!(actions.contains(&Action::PayCost { player }));
        let life = actions
            .iter()
            .find(|a| matches!(a, Action::ChooseMode { .. }))
            .unwrap();
        assert_eq!(
            game.action_description(life).as_deref(),
            Some("Pay 2 life for {B}")
        );
        crate::scene::project(&game).unwrap().admit().unwrap();

        let before = game.state.zones.size(ZoneType::Hand, player);
        apply_payment_action(&mut game, |a| matches!(a, Action::ChooseMode { .. }));
        assert_eq!(game.state.players[0].life, 18);
        assert_eq!(game.state.zones.size(ZoneType::Hand, player), before + 5);
    }

    #[test]
    fn phyrexian_resolution_payment_defers_life_while_funding_the_rest() {
        let player = PlayerId(0);
        let mut game = payment_game(PaymentCost::Mana(ManaCost::parse("{1}{B/P}")));
        let island = game
            .scenario_force_battlefield(player, "Island", true)
            .unwrap();
        game.tick().unwrap();
        let before = game.state.zones.size(ZoneType::Hand, player);
        apply_payment_action(&mut game, |action| {
            matches!(action, Action::ChooseMode { .. })
        });
        assert_eq!(game.state.players[0].life, 20);
        assert_eq!(game.state.zones.size(ZoneType::Hand, player), before);
        assert!(!game
            .action_space()
            .unwrap()
            .actions
            .contains(&Action::Decline { player }));
        assert_eq!(game.pending_receipt().unwrap().life(), 0);
        apply_payment_action(&mut game, |action| matches!(action, Action::PayCost { .. }));
        assert_eq!(game.state.players[0].life, 18);
        assert!(game.state.permanents[island].as_ref().unwrap().tapped);
        assert_eq!(game.state.zones.size(ZoneType::Hand, player), before + 5);
    }

    #[test]
    fn resolution_payment_tap_retains_the_offer_and_pays_for_the_selected_effects() {
        let player = PlayerId(0);
        let mut game = payment_game(PaymentCost::Mana(ManaCost::parse("U")));
        let island = game
            .scenario_force_battlefield(player, "Island", true)
            .unwrap();
        let ordinary = game.suspended_decision_action_space().unwrap().actions;
        game.mana_floats = [ManaFloats::All, ManaFloats::Off];
        game.publish_action_space(game.suspended_decision_action_space().unwrap());
        let actions = &game.action_space().unwrap().actions;
        assert_eq!(&actions[..ordinary.len()], ordinary);
        assert_eq!(
            actions[ordinary.len()..],
            [Action::TapForMana {
                player,
                permanent: island
            }]
        );
        let before = game.state.zones.size(ZoneType::Hand, player);
        game.step(ordinary.len()).unwrap();
        assert!(game.state.permanents[island].as_ref().unwrap().tapped);
        assert_eq!(game.state.players[0].mana_pool, Mana::parse("U"));
        assert_eq!(game.action_space().unwrap().actions, ordinary);
        apply_payment_action(&mut game, |a| matches!(a, Action::PayCost { .. }));
        assert_eq!(game.state.players[0].mana_pool.total(), 0);
        assert_eq!(game.state.zones.size(ZoneType::Hand, player), before + 5);
    }

    #[test]
    fn automatic_resolution_waterbend_activates_mana_before_tapping_creatures() {
        let player = PlayerId(0);
        for room_first in [false, true] {
            let mut game = payment_game_with_deck(
                PaymentCost::waterbend(2),
                BTreeMap::from([
                    ("Island".into(), 20),
                    ("Airship Engine Room".into(), 10),
                    ("Gray Ogre".into(), 10),
                ]),
            );
            let mut put = |name: &str| game.scenario_force_battlefield(player, name, true).unwrap();
            if room_first {
                put("Airship Engine Room");
                put("Island");
            } else {
                put("Island");
                put("Airship Engine Room");
            }
            put("Gray Ogre");
            game.mana_payment[0] = crate::state::player::ManaPayment::Auto;
            game.publish_action_space(game.suspended_decision_action_space().unwrap());
            let before = game.state.zones.size(ZoneType::Hand, player);
            apply_payment_action(&mut game, |a| matches!(a, Action::PayCost { .. }));
            assert!(game.state.suspended_decision.is_none());
            assert_eq!(game.state.zones.size(ZoneType::Hand, player), before + 5);
        }
    }

    /// Attach a payment-relevant mana-reading static so `profile.stateful_tap()`
    /// forces the coupled payment model (payment-inert keywords alone do not).
    fn put_stateful_tap_creature(game: &mut Game, player: PlayerId) -> PermanentId {
        use crate::state::{
            ability::Condition,
            card::{Keyword, Keywords, StaticAbility, StaticKeywordGrant, StaticScope},
        };
        let creature = game
            .scenario_force_battlefield(player, "Gray Ogre", true)
            .unwrap();
        let object = game.live_permanent(creature).object;
        game.state[object]
            .statics
            .push(StaticAbility::KeywordGrant(StaticKeywordGrant {
                scope: StaticScope::This,
                condition: Some(Condition::UnspentManaAtLeast { count: 6 }),
                keywords: Keywords::of(&[Keyword::Haste]),
            }));
        creature
    }

    #[test]
    fn coupled_resolution_waterbend_offers_fixed_taps_until_a_waterbend_tap_closes_them() {
        use crate::state::player::ManaPayment;
        let player = PlayerId(0);
        let deck = || BTreeMap::from([("Swamp".into(), 20), ("Gray Ogre".into(), 20)]);
        for mode in [ManaPayment::Auto, ManaPayment::Manual] {
            let mut game = payment_game_with_deck(PaymentCost::waterbend(2), deck());
            put_stateful_tap_creature(&mut game, player);
            let swamp = game
                .scenario_force_battlefield(player, "Swamp", true)
                .unwrap();
            for _ in 0..2 {
                game.scenario_force_battlefield(player, "Gray Ogre", true)
                    .unwrap();
            }
            game.mana_payment[0] = mode;
            game.mana_floats = [ManaFloats::Off; 2];
            game.publish_action_space(game.suspended_decision_action_space().unwrap());
            let before = game.state.zones.size(ZoneType::Hand, player);
            if mode == ManaPayment::Auto {
                apply_payment_action(&mut game, |a| matches!(a, Action::PayCost { .. }));
                assert!(game.state.suspended_decision.is_none());
                assert_eq!(game.state.zones.size(ZoneType::Hand, player), before + 5);
                assert!(
                    !game.state.permanents[swamp].as_ref().unwrap().tapped,
                    "Auto waterbends with the creatures, not the Swamp"
                );
                continue;
            }
            let offers_swamp = |game: &Game| {
                game.action_space().unwrap().actions.iter().any(
                    |a| matches!(a, Action::TapForMana { permanent, .. } if *permanent == swamp),
                )
            };
            assert!(offers_swamp(&game));
            apply_payment_action(&mut game, |a| matches!(a, Action::WaterbendTap { .. }));
            assert!(!offers_swamp(&game), "CR 601.2h closed mana abilities");
            assert!(
                !game
                    .action_space()
                    .unwrap()
                    .actions
                    .iter()
                    .any(|a| matches!(a, Action::PayCost { .. })),
                "one waterbend tap leaves {{1}} owed"
            );
            apply_payment_action(&mut game, |a| matches!(a, Action::WaterbendTap { .. }));
            apply_payment_action(&mut game, |a| matches!(a, Action::PayCost { .. }));
            assert!(game.state.suspended_decision.is_none());
            assert_eq!(game.state.zones.size(ZoneType::Hand, player), before + 5);
            assert!(
                !game.state.permanents[swamp].as_ref().unwrap().tapped,
                "PayCost after a waterbend tap must not tap the Swamp"
            );
        }
    }

    #[test]
    fn coupled_resolution_waterbend_needing_a_land_pays_and_unpayable_declines() {
        use crate::state::player::ManaPayment;
        let player = PlayerId(0);
        let deck = || BTreeMap::from([("Swamp".into(), 20), ("Gray Ogre".into(), 20)]);
        for mode in [ManaPayment::Auto, ManaPayment::Manual] {
            // Two creatures cover waterbend {3} only with the Swamp.
            let mut game = payment_game_with_deck(PaymentCost::waterbend(3), deck());
            put_stateful_tap_creature(&mut game, player);
            game.scenario_force_battlefield(player, "Gray Ogre", true)
                .unwrap();
            let swamp = game
                .scenario_force_battlefield(player, "Swamp", true)
                .unwrap();
            game.mana_payment[0] = mode;
            game.mana_floats = [ManaFloats::Off; 2];
            game.publish_action_space(game.suspended_decision_action_space().unwrap());
            assert!(!game.action_space().unwrap().actions.is_empty());
            let before = game.state.zones.size(ZoneType::Hand, player);
            if mode == ManaPayment::Manual {
                apply_payment_action(
                    &mut game,
                    |a| matches!(a, Action::TapForMana { permanent, .. } if *permanent == swamp),
                );
                for _ in 0..2 {
                    apply_payment_action(&mut game, |a| matches!(a, Action::WaterbendTap { .. }));
                }
            }
            apply_payment_action(&mut game, |a| matches!(a, Action::PayCost { .. }));
            assert!(game.state.suspended_decision.is_none());
            assert_eq!(game.state.zones.size(ZoneType::Hand, player), before + 5);
            assert!(game.state.permanents[swamp].as_ref().unwrap().tapped);

            // Waterbend {5} with three sources is unpayable: only declining remains.
            let mut game = payment_game_with_deck(PaymentCost::waterbend(5), deck());
            put_stateful_tap_creature(&mut game, player);
            for name in ["Gray Ogre", "Swamp"] {
                game.scenario_force_battlefield(player, name, true).unwrap();
            }
            game.mana_payment[0] = mode;
            game.mana_floats = [ManaFloats::Off; 2];
            game.publish_action_space(game.suspended_decision_action_space().unwrap());
            let actions = &game.action_space().unwrap().actions;
            assert!(actions.contains(&Action::Decline { player }));
            assert!(!actions.iter().any(|a| matches!(a, Action::PayCost { .. })));
            assert!(!actions
                .iter()
                .any(|a| matches!(a, Action::TapForMana { .. })));
        }
    }

    #[test]
    fn auto_payment_keeps_optional_acceptance_and_funds_the_nested_color() {
        let player = PlayerId(0);
        for accept in [false, true] {
            let mut game = payment_game_with_deck(
                PaymentCost::Mana(ManaCost::parse("G")),
                BTreeMap::from([("Island".into(), 40), ("Prophetic Prism".into(), 1)]),
            );
            let prism = game
                .scenario_force_battlefield(player, "Prophetic Prism", true)
                .unwrap();
            let island = game
                .scenario_force_battlefield(player, "Island", true)
                .unwrap();
            game.mana_payment[0] = crate::state::player::ManaPayment::Auto;
            game.publish_action_space(game.suspended_decision_action_space().unwrap());
            assert_eq!(
                game.action_space().unwrap().actions,
                [Action::PayCost { player }, Action::Decline { player }]
            );
            let before = game.state.zones.size(ZoneType::Hand, player);
            game.step(usize::from(!accept)).unwrap();
            assert_eq!(
                game.state.zones.size(ZoneType::Hand, player),
                before + if accept { 5 } else { 4 }
            );
            for id in [prism, island] {
                assert_eq!(game.state.permanents[id].as_ref().unwrap().tapped, accept);
            }
            assert_eq!(game.state.players[0].mana_pool.total(), 0);
        }
    }

    #[test]
    fn nested_mana_activation_allows_surplus_before_paying_its_fee() {
        let player = PlayerId(0);
        let mut game = payment_game_with_deck(
            PaymentCost::Mana(ManaCost::parse("G")),
            BTreeMap::from([("Island".into(), 40), ("Prophetic Prism".into(), 1)]),
        );
        let prism = game
            .scenario_force_battlefield(player, "Prophetic Prism", true)
            .unwrap();
        for _ in 0..2 {
            game.scenario_force_battlefield(player, "Island", true)
                .unwrap();
        }
        game.mana_floats = [ManaFloats::All, ManaFloats::Off];
        game.publish_action_space(game.suspended_decision_action_space().unwrap());
        apply_payment_action(
            &mut game,
            |a| matches!(a, Action::ActivateAbility { permanent, .. } if *permanent == prism),
        );
        apply_payment_action(&mut game, |a| matches!(a, Action::TapForMana { .. }));
        apply_payment_action(&mut game, |a| matches!(a, Action::PayCost { .. }));
        assert!(game.state.permanents[prism].as_ref().unwrap().tapped);
        assert_eq!(game.state.players[0].mana_pool.total(), 0);
        // WUBRG order: select green, then spend it on the original effect.
        apply_payment_action(&mut game, |a| {
            matches!(a, Action::ChooseMode { mode: 4, .. })
        });
        assert_eq!(game.state.players[0].mana_pool, Mana::parse("G"));
        apply_payment_action(&mut game, |a| matches!(a, Action::PayCost { .. }));
        assert_eq!(game.state.players[0].mana_pool.total(), 0);
    }

    #[test]
    fn partial_waterbend_and_paid_mana_choice_restore_across_nested_command_forks() {
        let player = PlayerId(0);
        let mut game = payment_game_with_deck(
            PaymentCost::waterbend(2),
            BTreeMap::from([
                ("Island".into(), 40),
                ("Hermitic Herbalist".into(), 1),
                ("Prophetic Prism".into(), 1),
            ]),
        );
        let mut sources = Vec::new();
        for name in ["Hermitic Herbalist", "Prophetic Prism"] {
            let card = game.state.players[0]
                .deck
                .iter()
                .copied()
                .find(|card| game.state[game.state.object_of(*card)].name == name)
                .unwrap();
            game.move_object(game.state.object_of(card), ZoneType::Battlefield);
            sources.push(game.state.live(game.state.object_of(card)).unwrap());
        }
        let waterbend = game.lookup_current_permanent(sources[0]).unwrap();
        let prism = game.lookup_current_permanent(sources[1]).unwrap();
        game.state.players[0].mana_pool = Mana::parse("1").into();
        game.publish_action_space(game.suspended_decision_action_space().unwrap());
        let root = witness(&game);
        let before_hand = game.state.zones.size(ZoneType::Hand, player);

        // Keep a divergent sibling alive throughout all nested restores.
        let mut sibling = game.clone();
        apply_payment_action(&mut sibling, |a| matches!(a, Action::Decline { .. }));
        let sibling_witness = witness(&sibling);
        assert_eq!(
            sibling.state.zones.size(ZoneType::Hand, player),
            before_hand + 4
        );

        let mut branch = game.clone();
        let outer = branch.clone();
        let root_resolution = branch.state.suspended_decision.clone().unwrap();
        let activate_prism = |a: &Action| matches!(a, Action::ActivateAbility { permanent, ability_index: 0, .. } if *permanent == prism);
        let waterbend_tap = |a: &Action| matches!(a, Action::WaterbendTap { permanent, .. } if *permanent == waterbend);
        // Mana abilities come first (CR 601.2g): Prism suspends the payment
        // for its immediate color choice.
        apply_payment_action(&mut branch, activate_prism);
        assert_eq!(branch.state.players[0].mana_pool.total(), 0);
        assert!(branch.state.permanents[prism].as_ref().unwrap().tapped);
        let modal_resolution = branch.state.suspended_decision.clone().unwrap();
        let Decision::ManaChoice {
            resume: Some(resume),
            ..
        } = &modal_resolution.decision
        else {
            panic!("Prism must suspend the committed payment for its immediate color choice");
        };
        assert_eq!(**resume, root_resolution.decision);
        assert_eq!(modal_resolution.frame, root_resolution.frame);
        assert_eq!(branch.action_space().unwrap().kind, ActionSpaceKind::Modal);
        let modal = witness(&branch);

        let color_mark = branch.clone();
        let choose_blue = |a: &Action| matches!(a, Action::ChooseMode { mode: 1, .. });
        apply_payment_action(&mut branch, choose_blue);
        assert_eq!(
            branch.state.suspended_decision,
            Some(root_resolution.clone())
        );
        assert_eq!(branch.state.players[0].mana_pool, Mana::parse("U"));
        let chosen = witness(&branch);

        // The first waterbend tap is a 601.2h payment: mana abilities close.
        let inner = branch.clone();
        apply_payment_action(&mut branch, waterbend_tap);
        let partial = witness(&branch);
        let partial_resolution = branch.state.suspended_decision.clone().unwrap();
        let Decision::Payment(payment) = &partial_resolution.decision else {
            panic!("partial waterbend must retain its payment");
        };
        assert_eq!(
            payment.owed,
            vec![CostComponent::Mana {
                cost: ManaCost::parse("{1}"),
                help: crate::flow::payment::Help {
                    waterbend: 2,
                    ..Default::default()
                },
            }]
        );
        assert_eq!(
            payment
                .receipt
                .contributed(How::Tapped, Toward::Waterbend)
                .collect::<Vec<_>>(),
            vec![sources[0]]
        );
        assert!(!payment.can_decline());
        assert!(!branch
            .action_space()
            .unwrap()
            .actions
            .iter()
            .any(|a| { matches!(a, Action::Decline { .. } | Action::ActivateAbility { .. }) }));
        for source in [waterbend, prism] {
            assert!(branch.state.permanents[source].as_ref().unwrap().tapped);
        }
        apply_payment_action(&mut branch, |a| matches!(a, Action::PayCost { .. }));
        assert!(branch.state.suspended_decision.is_none());
        assert_eq!(
            branch.state.zones.size(ZoneType::Hand, player),
            before_hand + 5
        );
        assert_eq!(branch.state.players[0].mana_pool.total(), 0);
        let completed = witness(&branch);

        branch = color_mark;
        assert_eq!(witness(&branch), modal);
        assert_eq!(branch.state.suspended_decision, Some(modal_resolution));
        apply_payment_action(&mut branch, choose_blue);
        assert_eq!(witness(&branch), chosen);
        apply_payment_action(&mut branch, waterbend_tap);
        assert_eq!(witness(&branch), partial);
        apply_payment_action(&mut branch, |a| matches!(a, Action::PayCost { .. }));
        assert_eq!(witness(&branch), completed);

        branch = inner;
        assert_eq!(witness(&branch), chosen);
        assert_eq!(branch.state.suspended_decision, Some(root_resolution));
        assert!(!branch.state.permanents[waterbend].as_ref().unwrap().tapped);
        assert_eq!(branch.state.players[0].mana_pool, Mana::parse("U"));
        apply_payment_action(&mut branch, waterbend_tap);
        assert_eq!(witness(&branch), partial);
        branch = outer;
        assert_eq!(witness(&branch), root);
        assert_eq!(witness(&game), root);
        assert_eq!(witness(&sibling), sibling_witness);
    }
}

#[cfg(test)]
mod source_scope_tests {
    use super::EffectFrame;
    use crate::{
        flow::game::Game,
        state::{
            game_object::{AbilitySource, PlayerId},
            player::PlayerConfig,
        },
    };
    use std::collections::BTreeMap;

    #[test]
    fn child_scope_inherits_one_source_and_both_v16_projections() {
        let deck = BTreeMap::from([("Mountain".into(), 40)]);
        let game = Game::new(
            vec![
                PlayerConfig::new("a", deck.clone()),
                PlayerConfig::new("b", deck),
            ],
            341,
            false,
        );
        let object = game.state.latest_objects().next().unwrap().0;
        let mut parent = EffectFrame::new(PlayerId(0), vec![]);
        parent.bind_source(Some(object), Some(object));
        parent.follows_departure = true;
        let child = parent.child_scope(vec![]);
        assert!(child.follows_departure);
        assert_eq!(
            child.source_identity,
            Some(AbilitySource::new(object, Some(object)))
        );
        let bytes = serde_json::to_string(&child).unwrap();
        assert!(bytes.contains(&format!(
            "\"source\":{},\"source_ref\":{{\"entity\":{},\"incarnation\":{}}}",
            object.slot(),
            object.slot(),
            object.generation()
        )));
        let absent = serde_json::to_string(&EffectFrame::new(PlayerId(0), vec![])).unwrap();
        assert!(absent.contains("\"source\":null,\"source_ref\":null"));
    }
}

#[cfg(test)]
mod event_result_tests {
    use super::*;
    use crate::state::player::PlayerConfig;
    use std::collections::BTreeMap;

    #[test]
    fn paired_arrivals_preserve_bottom_draw_order_and_following_discard_binding() {
        let player = PlayerId(0);
        let deck = BTreeMap::from([("Mountain".into(), 20), ("Forest".into(), 20)]);
        let mut root = Game::new(
            vec![
                PlayerConfig::new("a", deck.clone()),
                PlayerConfig::new("b", deck),
            ],
            420,
            false,
        );
        let top = root.library_top_objects(player, 40)[0];
        let different = root
            .library_from_top(player)
            .find(|&object| root.state[object].definition_id != root.state[top].definition_id)
            .unwrap();
        root.reposition_library_object(
            player,
            root.latest_appearance(different).unwrap(),
            usize::MAX,
        );
        let library = root.library_top_objects(player, 40);
        let [first, second] = [library[0], library[1]];
        let discard = root.state.zones.zone_objects(ZoneType::Hand, player)[0];
        for reverse in [false, true] {
            let mut game = root.clone();
            let mut frame = EffectFrame::new(player, vec![]);
            let first = game.move_object(first, ZoneType::Battlefield);
            let mut batch = game.event_batch(
                EventBinding::None,
                [
                    game.zone_move_proposal(first, ZoneType::Library, Default::default()),
                    game.discard_proposal(discard, DiscardCause::effect(&frame)),
                ],
            );
            let mut results = game.complete_immediate_batch(batch.clone());
            let moved = results[0].transition.as_mut().unwrap();
            let first = moved.arrival.id();
            moved.meld_arrival = game.latest_appearance(second);
            results[0].meld_partner_first = reverse;
            let pair = if reverse {
                [second, first]
            } else {
                [first, second]
            };
            let discarded = results[1].arrivals().next().unwrap();
            batch.binding = EventBinding::Moved {
                linked: None,
                shuffle: false,
                library_end: None,
                reveal: false,
                attacking: None,
            };
            game.bind_event_results(&mut frame, batch, &results);
            assert_eq!(frame.this_way, [discarded]);
            assert_eq!(frame.moved, [pair[0], pair[1], discarded]);
            let mut second_from_top = game.clone();
            second_from_top.place_library_arrivals(&results[0], LibraryEnd::FromTop(2));
            assert_eq!(
                second_from_top.library_top_objects(player, 40),
                [&library[2..3], &pair, &library[3..]].concat()
            );
            let check_order_knowledge = |branch: &Game, position: usize| {
                let own = branch.library_facts(player, player);
                let opponent = branch.library_facts(player, PlayerId(1));
                for (offset, object) in pair.iter().enumerate() {
                    assert_eq!(
                        own.get(&(position + offset)),
                        Some(&branch.state[*object].definition_id)
                    );
                    assert!(!opponent.contains_key(&(position + offset)));
                }
            };
            check_order_knowledge(&second_from_top, 1);
            game.place_library_arrivals(&results[0], LibraryEnd::Bottom);
            assert_eq!(
                game.library_top_objects(player, 40),
                [&library[2..], &pair].concat()
            );
            check_order_knowledge(&game, library.len() - 2);

            // Only surviving arrivals occupy slots at the requested depth.
            game.move_object(pair[0], ZoneType::Graveyard);
            game.place_library_arrivals(&results[0], LibraryEnd::FromTop(2));
            assert_eq!(game.library_top_objects(player, 2), [library[2], pair[1]]);
        }
    }
}
