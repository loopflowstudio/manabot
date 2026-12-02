// payment.rs
// Paying a cost. An announced cast or activation is a `Payment`: its
// `Operation`, the `CostComponent`s still owed and the receipt of what has
// paid. A payment made during resolution is a `PaymentProgress` owing one
// component. Both pay pips through `pay_pip_with` and share the waterbend and
// life steps; a new cost kind is one `CostComponent` variant, its line in
// `Game::cost_components` and its arms here.

use std::borrow::Borrow;

use crate::{
    agent::action::{Action, AgentError},
    flow::{
        cast_permission::PlayRoute,
        decision::{Decision, EffectFrame, FrameCompletion, ResolutionRef, SpendCompletion},
        game::{serialize_announced_ability, ActivationSource, CastChoices, Game, PendingChoice},
        proposed_event::{
            CounterProvenance, DiscardCause, EventBatch, EventBinding, EventCause, ProposedEvent,
            ZoneEntry,
        },
        statics::Asker,
        turn::OnceEachTurnKey,
    },
    state::{
        ability::{Effect, PaymentCost},
        card::{ActivatedAbilityDefinition, CardType, SacrificeCost, TapCost},
        game_object::{ObjectId, PermanentId, PlayerId, Target},
        mana::{Color, Mana, ManaCost},
        payment::{How, PaymentReceipt, Toward},
        permanent::CounterKind,
        predicate::CardPredicate,
        stack_object::StackObject,
        zone::ZoneType,
    },
};

/// A spell's announced choices while it divides and pays (CR 601.2b–h).
/// Its declared targets, their clauses and finished divisions belong to the
/// spell on the stack (`Game::spell_on_stack`), which shows each as it is
/// announced.
#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize)]
pub struct AnnouncedSpell {
    #[serde(rename = "card")]
    pub object: ObjectId,
    #[serde(flatten)]
    pub cast: CastChoices,
    pub mode: Option<usize>,
}

impl AnnouncedSpell {
    pub(crate) fn new(object: ObjectId, cast: CastChoices) -> Self {
        Self {
            object,
            cast,
            mode: None,
        }
    }
}

/// The amounts the next of `targets` may receive of a divided `total`
/// when `assigned` went to the ones before it: each target gets at least
/// one and the last gets what remains (CR 601.2d).
pub(crate) fn share_range(
    total: u8,
    targets: usize,
    assigned: &[u8],
) -> std::ops::RangeInclusive<usize> {
    let remaining = usize::from(total) - assigned.iter().copied().map(usize::from).sum::<usize>();
    let later = targets - assigned.len() - 1;
    let minimum = if later == 0 { remaining } else { 1 };
    minimum..=remaining - later
}

/// A fully announced spell or activation (CR 601.2a-e, 602.2).
/// Live activations own the finalized definition. Feasibility probes borrow it.
#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize)]
pub enum Operation<A = Box<ActivatedAbilityDefinition>> {
    Spell(AnnouncedSpell),
    Activation {
        source: ActivationSource,
        ability_index: usize,
        #[serde(
            serialize_with = "serialize_announced_ability",
            bound(serialize = "A: Borrow<ActivatedAbilityDefinition>")
        )]
        ability: A,
        targets: Vec<Target>,
        /// The clause of each target (`ActivatedTargeting::target_req_indices`).
        #[serde(skip_serializing_if = "Vec::is_empty")]
        target_req_indices: Vec<usize>,
        /// Announced divided amounts aligned with `targets` (CR 602.2b).
        #[serde(skip_serializing_if = "Vec::is_empty")]
        target_divisions: Vec<i32>,
        /// The announced value of X (CR 602.2b, 601.2b).
        #[serde(skip_serializing_if = "crate::state::is_zero")]
        x: i32,
    },
}

impl<A> Operation<A> {
    pub(crate) fn activation(
        source: ActivationSource,
        ability_index: usize,
        ability: A,
        x: i32,
    ) -> Self {
        Self::Activation {
            source,
            ability_index,
            ability,
            targets: Vec::new(),
            target_req_indices: Vec::new(),
            target_divisions: Vec::new(),
            x,
        }
    }

    /// The spell being cast, if this is a cast.
    pub fn spell(&self) -> Option<ObjectId> {
        match self {
            Self::Spell(AnnouncedSpell { object, .. }) => Some(*object),
            Self::Activation { .. } => None,
        }
    }
}

/// One part of a total cost. Tap costs and "or pay" branches are chosen
/// before the mana-ability window (`before_window`); `Mana` is that window;
/// the components the payer pays by choosing objects come after it
/// (`chosen_after_window`); the rest (life and what the source itself pays)
/// have no choice and are paid as the payment completes.
#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize)]
pub enum CostComponent {
    /// Tap other untapped creatures until their total power reaches `power`
    /// (crew, CR 702.122a). `power` is what is still owed.
    TapPower {
        power: i32,
        toward: Toward,
    },
    /// "Tap N untapped [predicate] you control"; `count` is what is still
    /// owed, and the second value is the part of the cost the taps pay. A
    /// station tap is another creature than the source (CR 702.184a).
    Tap(TapCost, Toward),
    /// "Discard a card".
    Discard,
    /// Exile a matching card from hand rather than pay the mana cost
    /// (`AdditionalCost::ExileFromHandAlternative`).
    ExileFromHand,
    /// Sacrifice a matching permanent, or pay its `or_mana` instead; the
    /// second value is the part of the cost the sacrifice pays.
    Sacrifice(SacrificeCost, Toward),
    /// Forage (CR 701.61a) or pay `or_mana`: sacrifice a Food, or exile
    /// three cards from the payer's graveyard. `or_mana` is `None` once the
    /// payer has chosen to forage. `exiling` holds the cards chosen so far:
    /// the first commits to that branch, and all three move to exile
    /// together once the third is chosen (CR 601.2h), so no state trigger
    /// sees part of the cost (CR 603.8).
    Forage {
        or_mana: Option<ManaCost>,
        exiling: Vec<ObjectId>,
    },
    /// The mana still owed, and how its payer may pay part of it without
    /// mana. Each such payment is a contribution and reduces `cost`.
    Mana {
        cost: ManaCost,
        help: Help,
    },
    /// The artifact or creature just tapped could pay more than one thing
    /// of the mana owed (`Game::help_taps`): choose which, such as a color
    /// or {1} by convoke (CR 702.51a), or {1} by convoke or by waterbending.
    TapPays {
        tapped: ObjectId,
        options: Vec<TapPayment>,
    },
    /// Remove `remaining` more counters, of any kinds, from among creatures
    /// the payer controls (Quilled Greatwurm), chosen one at a time.
    /// `removing` holds each counter chosen so far; they are all removed
    /// together once the stated number is chosen (CR 601.2h, 603.8).
    /// `choosing_from` is the creature just chosen while its payer names
    /// which of its several kinds to remove.
    RemoveCounters {
        remaining: u8,
        choosing_from: Option<ObjectId>,
        removing: Vec<(ObjectId, CounterKind)>,
    },
    /// "Pay N life" (CR 119.4): an ability's life cost, or a spell's life
    /// paid rather than its other cost.
    Life(u32),
    #[serde(rename = "RemoveCounters")]
    RemoveSourceCounters(CounterKind, i32),
    /// "Put N [kind] counters on this" (CR 118.3): always payable while the
    /// source is on the battlefield.
    AddCounters(CounterKind, u16),
    /// The signed loyalty-symbol cost fixed at CR 601.2f, including zero.
    Loyalty(i32),
    /// What the source itself pays: its own {T} (`Tapped`), "sacrifice this"
    /// (`Sacrificed`), "exile this" (`Exiled`) or, for an ability that
    /// functions from hand, "discard this card" (`Discarded`).
    Source(How),
    ExileGrantor(ObjectId),
    TapGrantor(ObjectId),
}

impl CostComponent {
    /// Mana owed with no help.
    pub fn mana(cost: ManaCost) -> Self {
        Self::Mana {
            cost,
            help: Help::default(),
        }
    }

    /// What a resolving effect's `cost` owes as its payment decision is
    /// made: the one place a definition's `PaymentCost` becomes components.
    /// A waterbend cost is its generic mana, all of which taps may pay.
    pub fn resolving(cost: &PaymentCost) -> Vec<Self> {
        match cost {
            PaymentCost::Mana(cost) => vec![Self::mana(cost.clone())],
            PaymentCost::Waterbend { generic } => vec![Self::Mana {
                cost: ManaCost::default().with_generic(*generic),
                help: Help {
                    waterbend: *generic,
                    ..Help::default()
                },
            }],
            PaymentCost::Discard => vec![Self::Discard],
            PaymentCost::Life(life) => vec![Self::Life(*life)],
            PaymentCost::All(parts) => {
                let components: Vec<_> = parts.iter().flat_map(Self::resolving).collect();
                if components.is_empty() {
                    vec![Self::mana(ManaCost::default())]
                } else {
                    components
                }
            }
        }
    }

    /// Whether this is decided before the mana-ability window (CR 601.2g):
    /// a tap cost, the payment a convoke or waterbend tap makes, or a choice
    /// between sacrificing or foraging and paying more mana, which fixes the
    /// mana owed.
    pub fn before_window(&self) -> bool {
        match self {
            Self::TapPower { .. } | Self::Tap(..) | Self::TapPays { .. } => true,
            Self::Sacrifice(cost, _) => cost.or_mana.is_some(),
            Self::Forage { or_mana, .. } => or_mana.is_some(),
            _ => false,
        }
    }

    /// Whether its payer pays it after the mana-ability window by choosing
    /// objects (CR 601.2h): a sacrifice, forage, discard, exile from hand or
    /// counters to remove.
    pub fn chosen_after_window(&self) -> bool {
        match self {
            Self::Discard | Self::ExileFromHand | Self::RemoveCounters { .. } => true,
            Self::Sacrifice(cost, _) => cost.or_mana.is_none(),
            Self::Forage { or_mana, .. } => or_mana.is_none(),
            _ => false,
        }
    }

    /// Whether some of this component is already chosen, so it is paid
    /// before anything else (its picks are paid together).
    fn started(&self) -> bool {
        match self {
            Self::RemoveCounters {
                choosing_from,
                removing,
                ..
            } => choosing_from.is_some() || !removing.is_empty(),
            Self::Forage { exiling, .. } => !exiling.is_empty(),
            _ => false,
        }
    }
}

/// `object` paid one pip of `cost` without mana, a pip of `color` or {1} for
/// `Color::Generic`: the cost shrinks and `receipt` gains the contribution.
pub(crate) fn pay_pip_with(
    cost: &mut ManaCost,
    receipt: &mut PaymentReceipt,
    object: ObjectId,
    how: How,
    toward: Toward,
    color: Color,
) {
    *cost = cost.less_pip(color);
    receipt.contribute(object, how, toward);
}

/// The ways a payer may pay part of a mana cost with something other than
/// mana, fixed as the cost is announced.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, serde::Serialize)]
pub struct Help {
    /// Generic mana that taps of untapped artifacts and creatures may pay,
    /// {1} each (waterbend), as announced; taps made are the receipt's
    /// `Toward::Waterbend` contributions.
    #[serde(skip_serializing_if = "crate::state::is_zero")]
    pub waterbend: u8,
    /// Each creature tapped pays {1} or one mana of its color (CR 702.51).
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub convoke: bool,
    /// Each artifact tapped pays {1} (CR 702.126).
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub improvise: bool,
    /// Each card exiled from the payer's graveyard pays {1} (CR 702.66).
    /// Names the spell being cast, a serialized identity only: the spell is
    /// on the stack (CR 601.2a), so every graveyard card can pay.
    #[serde(
        skip_serializing_if = "Option::is_none",
        serialize_with = "crate::state::game_object::exact"
    )]
    pub delve: Option<ObjectId>,
}

impl Help {
    /// Delve can affect feasibility only while a generic pip remains.
    pub(super) fn for_remaining_cost(mut self, cost: &ManaCost) -> Self {
        if cost.generic() == 0 {
            self.delve = None;
        }
        self
    }

    /// Whether any tap or exile may pay beside waterbend's.
    pub fn keyworded(self) -> bool {
        self.convoke || self.improvise || self.delve.is_some()
    }

    /// The generic part of `cost` that waterbend taps may still pay: what
    /// was announced, less the taps already on `receipt`.
    pub fn waterbend_left(self, cost: &ManaCost, receipt: &PaymentReceipt) -> u8 {
        let tapped = receipt.contributed(How::Tapped, Toward::Waterbend).count() as u8;
        self.waterbend.saturating_sub(tapped).min(cost.generic())
    }
}

/// Copyable permission bundle for paying one mana cost with non-mana help:
/// which help rules apply, how much generic remains payable by waterbend taps,
/// and an optional permanent already tapped by the operation itself.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub(crate) struct CostPermissionContext {
    pub help: Help,
    pub waterbend: u8,
    pub reserved_tap: Option<PermanentId>,
}

impl CostPermissionContext {
    pub fn from_help(help: Help) -> Self {
        Self {
            help,
            waterbend: help.waterbend,
            reserved_tap: None,
        }
    }

    pub fn for_receipt(help: Help, cost: &ManaCost, receipt: &PaymentReceipt) -> Self {
        Self {
            help,
            waterbend: help.waterbend_left(cost, receipt),
            reserved_tap: None,
        }
    }

    pub fn with_reserved_tap(mut self, reserved_tap: Option<PermanentId>) -> Self {
        self.reserved_tap = reserved_tap;
        self
    }

    pub fn after_tap(mut self, payment: TapPayment) -> Self {
        if payment.toward == Toward::Waterbend {
            self.waterbend = self.waterbend.saturating_sub(1);
        }
        self
    }
}

/// What one direct tap of an artifact or creature pays of a mana cost: one
/// pip of `color`, or {1} for `Color::Generic`, under `toward` (convoke,
/// improvise or waterbend), which the receipt keeps.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize)]
pub struct TapPayment {
    pub toward: Toward,
    pub color: Color,
}

impl TapPayment {
    /// The `ChooseMode` code naming this payment in a tap-pays choice, the
    /// same in every decision: 0-4 one {W}/{U}/{B}/{R}/{G} pip by convoke,
    /// 5 {1} by convoke, 6 {1} by improvise, 7 {1} of the waterbend part.
    /// Only feasible payments are offered, so a choice's modes are sparse.
    pub fn mode(self) -> usize {
        match (self.toward, self.color) {
            (Toward::Convoke, Color::Generic) => 5,
            (Toward::Convoke, color) => {
                debug_assert!((color as usize) < 5, "convoke pays a colored pip or {{1}}");
                color as usize
            }
            (Toward::Improvise, _) => 6,
            (Toward::Waterbend, _) => 7,
            (toward, _) => unreachable!("a direct tap does not pay toward {toward:?}"),
        }
    }
}

/// One cast or activation being paid for (CR 601.2f-h): the announced
/// operation, the cost components still owed and the receipt of what has
/// been paid so far. The total cost is fixed when `Game::cost_components`
/// builds `owed`; payment reads `owed`, never the definition again. `owed[0]`
/// is always the component being paid. There is exactly one `Mana`
/// component. Payment runs in three parts:
///
/// 1. The components `before_window`: tap costs and "or pay" choices.
/// 2. The mana-ability window (CR 601.2g), with `Mana` in front: mana
///    abilities, convoke, improvise, delve and waterbend taps. It closes
///    when the payer pays the cost: what mana abilities still must make is
///    made, and the payment is `locked`.
/// 3. Locked (CR 601.2h): the components `chosen_after_window` come first,
///    then `Mana`, then life and the source's own costs. The mana is spent
///    as its own step, which the payer may take before any component not
///    yet started (`Game::offers_spend_first`); once spent it owes nothing.
#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize)]
pub struct Payment<A = Box<ActivatedAbilityDefinition>> {
    #[serde(bound(serialize = "A: Borrow<ActivatedAbilityDefinition>"))]
    pub operation: Operation<A>,
    pub owed: Vec<CostComponent>,
    #[serde(skip_serializing_if = "PaymentReceipt::is_empty")]
    pub receipt: PaymentReceipt,
    /// The mana-ability window has closed (CR 601.2g): the mana owed is in
    /// the pool or already paid, and no mana ability is activated for it.
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub locked: bool,
}

impl<A> Payment<A> {
    /// A payment of `owed` for `operation`, nothing paid yet.
    pub fn new(operation: Operation<A>, owed: Vec<CostComponent>) -> Self {
        Self {
            operation,
            owed,
            receipt: PaymentReceipt::default(),
            locked: false,
        }
    }

    fn mana_component(&self) -> (&ManaCost, Help) {
        self.owed
            .iter()
            .find_map(|component| match component {
                CostComponent::Mana { cost, help } => Some((cost, *help)),
                _ => None,
            })
            .expect("a payment has its mana component")
    }

    /// Whether the mana-ability window is open: every choice before it is
    /// made and the mana is not yet locked.
    pub fn paying_mana(&self) -> bool {
        !self.locked && matches!(self.owed[0], CostComponent::Mana { .. })
    }

    /// Whether the components chosen after the window are all paid and the
    /// mana is next: spent if any is owed, otherwise the payment completes.
    pub fn spending(&self) -> bool {
        self.locked && matches!(self.owed[0], CostComponent::Mana { .. })
    }

    /// The life this payment takes as it completes.
    pub fn life(&self) -> u32 {
        self.owed
            .iter()
            .map(|component| match component {
                CostComponent::Life(life) => *life,
                _ => 0,
            })
            .sum()
    }

    /// Whether completing this payment pays `source_cost` (a `Source`
    /// component).
    pub fn owes(&self, source_cost: &CostComponent) -> bool {
        self.owed.contains(source_cost)
    }

    /// The source whose own {T} is owed by this payment. It can't also tap
    /// for waterbend, convoke or improvise.
    fn tapped_source(&self) -> Option<PermanentId> {
        match self.operation {
            Operation::Activation {
                source: ActivationSource::Permanent(source),
                ..
            } if self.owes(&CostComponent::Source(How::Tapped)) => Some(source),
            _ => None,
        }
    }

    /// The mana still owed and the generic part of it that waterbend taps
    /// may still pay.
    pub fn mana(&self) -> (&ManaCost, u8) {
        let (cost, help) = self.mana_component();
        (cost, help.waterbend_left(cost, &self.receipt))
    }

    /// How the mana owed may be paid without mana, as announced.
    pub fn help(&self) -> Help {
        self.mana_component().1
    }

    /// The copyable help/waterbend permission bundle for the mana still owed.
    pub(crate) fn mana_permissions(&self) -> CostPermissionContext {
        let (cost, help) = self.mana_component();
        CostPermissionContext::for_receipt(help, cost, &self.receipt)
    }

    /// Whether the cost being paid is a waterbend cost, however it is paid.
    pub fn waterbends(&self) -> bool {
        self.help().waterbend > 0
    }

    /// The mana owed, its help and the receipt, for a step that pays part
    /// of the mana.
    pub(crate) fn mana_step(&mut self) -> (&mut ManaCost, Help, &mut PaymentReceipt) {
        let (cost, help) = self
            .owed
            .iter_mut()
            .find_map(|component| match component {
                CostComponent::Mana { cost, help } => Some((cost, *help)),
                _ => None,
            })
            .expect("a payment has its mana component");
        (cost, help, &mut self.receipt)
    }

    /// Close the mana-ability window: the components chosen after it go
    /// in front of the mana, in the order announced.
    pub(crate) fn lock(&mut self) {
        debug_assert!(self.paying_mana(), "the window closes from the mana step");
        self.locked = true;
        let mana = self.owed.remove(0);
        let after = self
            .owed
            .iter()
            .position(|component| !component.chosen_after_window())
            .unwrap_or(self.owed.len());
        self.owed.insert(after, mana);
    }

    /// The mana has been spent: its step owes nothing.
    pub(crate) fn mana_paid(&mut self) {
        let (cost, _, _) = self.mana_step();
        *cost = ManaCost {
            purpose: cost.purpose.clone(),
            ..ManaCost::default()
        };
    }

    /// The payer sacrifices or forages rather than paying the component's
    /// "or pay" mana: it is paid after the window, ahead of the components
    /// already there.
    pub(crate) fn keep_without_mana(&mut self) {
        let mut component = self.owed.remove(0);
        match &mut component {
            CostComponent::Sacrifice(cost, _) => cost.or_mana = None,
            CostComponent::Forage { or_mana, .. } => *or_mana = None,
            _ => unreachable!("only a sacrifice or forage has an \"or pay\" branch"),
        }
        let mana = self
            .owed
            .iter()
            .position(|component| matches!(component, CostComponent::Mana { .. }))
            .expect("a payment has its mana component");
        self.owed.insert(mana + 1, component);
    }

    /// The "or pay" mana of the component in front, if it has that branch.
    pub fn or_mana(&self) -> Option<&ManaCost> {
        match &self.owed[0] {
            CostComponent::Sacrifice(cost, _) => cost.or_mana.as_ref(),
            CostComponent::Forage { or_mana, exiling } if exiling.is_empty() => or_mana.as_ref(),
            _ => None,
        }
    }

    /// Whether the component in front is chosen after the window and none
    /// of it is chosen yet, so the mana owed could be spent before it.
    pub fn unstarted_after_window(&self) -> bool {
        self.locked && self.owed[0].chosen_after_window() && !self.owed[0].started()
    }

    /// Owe `extra` mana as well (a sacrifice cost's "or pay" branch).
    pub(crate) fn owe_mana(&mut self, extra: &ManaCost) {
        let cost = self.mana_step().0;
        *cost = cost.plus(extra);
    }

    /// `object` paid one pip of the mana owed without mana: a pip of `color`,
    /// or {1} for `Color::Generic`.
    pub(crate) fn help_paid(&mut self, object: ObjectId, how: How, toward: Toward, color: Color) {
        let (cost, _, receipt) = self.mana_step();
        pay_pip_with(cost, receipt, object, how, toward, color);
    }
}

/// What one payment made during resolution still owes, what has paid toward
/// it and the branches its outcome selects. Mana activation costs commit
/// immediately through the mana authority. Only a waterbend contribution or a
/// paid component closes the decline branch (the existing contract). The
/// receipt names the exact objects that paid, as evidence; they are never
/// followed or untapped.
#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize)]
pub struct PaymentProgress {
    /// Acceptance of an optional payment precedes choosing its sources in auto mode.
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub committed: bool,
    /// Set once a waterbend mana component has been paid, so finishing a
    /// composite payment still records waterbending even without taps.
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub waterbend: bool,
    pub player: PlayerId,
    /// Remaining components in payment order: `Mana` (whose help allows
    /// waterbend taps), `Life`, or `Discard` (`CostComponent::resolving`).
    pub owed: Vec<CostComponent>,
    #[serde(skip_serializing_if = "PaymentReceipt::is_empty")]
    pub receipt: PaymentReceipt,
    pub if_paid: Vec<Effect>,
    pub if_declined: Vec<Effect>,
    /// The once-each-turn option `(exact source, printed face, ability index)` paying
    /// spends ("Do this only once each turn").
    #[serde(skip_serializing_if = "Option::is_none")]
    #[serde(serialize_with = "crate::state::game_object::exact")]
    pub spends: Option<OnceEachTurnKey>,
    /// The spell or ability declining counters ("counter it unless that
    /// player pays"): ward answers both.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub counters_on_decline: Option<Target>,
}

impl PaymentProgress {
    pub fn new(
        player: PlayerId,
        owed: Vec<CostComponent>,
        if_paid: Vec<Effect>,
        if_declined: Vec<Effect>,
    ) -> Self {
        Self {
            player,
            owed,
            receipt: PaymentReceipt::default(),
            committed: false,
            waterbend: false,
            if_paid,
            if_declined,
            spends: None,
            counters_on_decline: None,
        }
    }

    pub(super) fn tail_life(&self) -> u32 {
        self.owed
            .iter()
            .skip(1)
            .fold(0u32, |life, component| match component {
                CostComponent::Life(amount) => life.saturating_add(*amount),
                _ => life,
            })
    }

    pub fn current(&self) -> Option<&CostComponent> {
        self.owed.first()
    }

    pub fn can_decline(&self) -> bool {
        !self.committed && self.receipt.contributions().is_empty()
    }

    /// Whether the current cost is a waterbend cost, however it is paid.
    pub fn waterbends(&self) -> bool {
        matches!(self.current(), Some(CostComponent::Mana { help, .. }) if help.waterbend > 0)
    }
}

impl Game {
    /// Whether `payment.player` can pay every remaining component after the
    /// front one (e.g. a composite ward's life component after its mana).
    pub(crate) fn can_pay_remaining_tail(&self, payment: &PaymentProgress) -> bool {
        let mut discards = 0usize;
        for component in payment.owed.get(1..).unwrap_or(&[]) {
            match component {
                CostComponent::Discard => discards += 1,
                CostComponent::Mana { cost, .. } => {
                    if !self.can_pay_mana_cost(payment.player, cost) {
                        return false;
                    }
                }
                _ => {}
            }
        }
        (matches!(payment.current(), Some(CostComponent::Mana { .. }))
            || self.can_pay_life(payment.player, payment.tail_life()))
            && (discards == 0 || self.discard_candidates(payment.player).len() >= discards)
    }

    /// Record that `payment`'s front component was paid and advance.
    /// Once committed, trailing no-choice life components pay immediately.
    pub(crate) fn advance_resolution_payment(
        &mut self,
        mut payment: PaymentProgress,
        frame: EffectFrame,
    ) {
        if payment.waterbends() {
            payment.waterbend = true;
        }
        payment.owed.remove(0);
        payment.committed = true;
        while !payment.can_decline() {
            let Some(&CostComponent::Life(life)) = payment.owed.first() else {
                break;
            };
            payment.owed.remove(0);
            self.pay_life_cost(payment.player, life, &mut payment.receipt);
        }
        if payment.owed.is_empty() {
            self.finish_resolution_payment(payment, frame);
        } else {
            self.continue_resolution(frame, Some(Decision::Payment(payment)));
        }
    }

    /// The cost of a resolution payment is paid: spend its once-each-turn
    /// option, then run the "if paid" branch before the rest of `frame`.
    pub(crate) fn finish_resolution_payment(
        &mut self,
        payment: PaymentProgress,
        mut frame: EffectFrame,
    ) {
        if let Some(key) = payment.spends {
            self.spend_once_each_turn(key);
        }
        if payment.waterbend || payment.waterbends() {
            self.record_bending(payment.player, crate::flow::turn::Bending::Water);
        }
        frame.prepend_effects(payment.if_paid.into_iter());
        self.run_frame(frame);
    }
}

impl Game {
    pub(crate) fn payment_candidates<A>(
        &self,
        player: PlayerId,
        operation: &Operation<A>,
        cost: &SacrificeCost,
    ) -> Vec<PermanentId> {
        let asker = Asker::if_present(self.payment_source_object(operation));
        self.sacrifice_candidates(player, &cost.predicate, asker)
            .into_iter()
            .filter(|id| {
                !cost.another
                    || !matches!(operation, Operation::Activation { source: ActivationSource::Permanent(permanent), .. } if permanent == id)
            })
            .collect()
    }

    pub(super) fn exile_payment_objects(
        &self,
        player: PlayerId,
        payment: &Payment,
    ) -> Vec<ObjectId> {
        let Operation::Spell(AnnouncedSpell { object, cast, .. }) = payment.operation else {
            unreachable!("an exile alternative pays for a spell")
        };
        self.exile_alternative_objects(player, object, cast)
    }

    /// What `player` may choose to forage with for `payment`, after the
    /// mana-ability window: a Food to sacrifice, or a graveyard card to exile
    /// while three can be. Once a card is chosen only the other cards are
    /// offered.
    pub(crate) fn forage_objects(&self, player: PlayerId, payment: &Payment) -> Vec<ObjectId> {
        let CostComponent::Forage { exiling, .. } = &payment.owed[0] else {
            return Vec::new();
        };
        let mut objects = Vec::new();
        if exiling.is_empty() {
            objects.extend(
                self.sacrifice_candidates(player, &food(), Asker::Rules)
                    .into_iter()
                    .filter_map(|id| self.permanent_object(id)),
            );
        }
        let mut graveyard = self.graveyard_payers(player);
        graveyard.retain(|object| !exiling.contains(object));
        graveyard.sort_unstable_by_key(|object| (self.state[*object].definition_id, *object));
        if graveyard.len() >= FORAGE_CARDS - exiling.len() {
            objects.extend(graveyard);
        }
        objects
    }

    /// The cards in `player`'s graveyard that may be exiled to pay a cost
    /// (delve, forage), in graveyard order. A spell being cast is already
    /// on the stack (CR 601.2a), so it is never among them.
    pub(crate) fn graveyard_payers(&self, player: PlayerId) -> Vec<ObjectId> {
        self.state
            .zones
            .zone_objects(ZoneType::Graveyard, player)
            .to_vec()
    }

    /// The cards `player` may discard to pay a "discard a card" cost: the
    /// whole hand. A spell cast from it is already on the stack (CR 601.2a).
    pub(crate) fn discard_candidates(&self, player: PlayerId) -> Vec<ObjectId> {
        self.state
            .zone_cards(ZoneType::Hand, player)
            .map(|card| self.state.object_of(card))
            .collect()
    }

    /// Whether `player` could forage beside paying `cost` in mana.
    pub(super) fn can_forage(&self, player: PlayerId, cost: &ManaCost, life: u32) -> bool {
        self.graveyard_payers(player).len() >= FORAGE_CARDS
            && self.can_pay_mana_and_life(player, cost, None, life)
            || self
                .sacrifice_candidates(player, &food(), Asker::Rules)
                .into_iter()
                .any(|id| self.can_pay_mana_and_life(player, cost, Some(id), life))
    }

    /// The creatures `player` controls that hold a counter not yet chosen
    /// by `removing`, in battlefield order: what a counter-removal cost may
    /// remove from next.
    pub(crate) fn counter_removal_candidates(
        &self,
        player: PlayerId,
        removing: &[(ObjectId, CounterKind)],
    ) -> Vec<ObjectId> {
        self.battlefield_permanents(player)
            .into_iter()
            .filter(|id| {
                self.permanent_matches_predicate(*id, &CardPredicate::creature(), Asker::Rules)
            })
            .filter_map(|id| self.state.permanents[id].as_ref().map(|p| p.object))
            .filter(|object| self.unchosen_counters(*object, removing).next().is_some())
            .collect()
    }

    /// The permanents that must stay through the mana-ability window so the
    /// components in `owed` chosen after it stay payable (CR 601.2g-h), given
    /// which could leave by one of their own mana abilities. A sacrifice or
    /// forage keeps its first candidate when every candidate could leave; a
    /// counter removal keeps creatures whose counters could leave with
    /// them, most counters first, until enough remain. One witness is kept,
    /// not every alternative, so a line that needs a different candidate
    /// kept is not offered.
    pub(crate) fn window_holds<A>(
        &self,
        player: PlayerId,
        operation: &Operation<A>,
        owed: &[CostComponent],
        may_leave: impl Fn(PermanentId) -> bool,
    ) -> Vec<PermanentId> {
        let keep_one = |candidates: Vec<PermanentId>| -> Option<PermanentId> {
            (!candidates.iter().any(|id| !may_leave(*id)))
                .then(|| candidates.first().copied())
                .flatten()
        };
        let mut holds = Vec::new();
        for component in owed.iter().filter(|c| c.chosen_after_window()) {
            match component {
                CostComponent::Sacrifice(cost, _) => {
                    holds.extend(keep_one(self.payment_candidates(player, operation, cost)));
                }
                CostComponent::Forage { exiling, .. }
                    if exiling.is_empty() && self.graveyard_payers(player).len() < FORAGE_CARDS =>
                {
                    holds.extend(keep_one(self.sacrifice_candidates(
                        player,
                        &food(),
                        Asker::Rules,
                    )));
                }
                CostComponent::RemoveCounters { remaining, .. } => {
                    holds.extend(self.counter_holds(player, *remaining, &may_leave));
                }
                _ => {}
            }
        }
        holds
    }

    /// The creatures whose counters must stay for `player` to remove
    /// `remaining` of them, given which could leave first.
    pub(crate) fn counter_holds(
        &self,
        player: PlayerId,
        remaining: u8,
        may_leave: &dyn Fn(PermanentId) -> bool,
    ) -> Vec<PermanentId> {
        let mut fragile = Vec::new();
        let mut kept = 0u32;
        for object in self.counter_removal_candidates(player, &[]) {
            let count: u32 = self
                .counters_on(object)
                .map(|(_, count)| count.max(0) as u32)
                .sum();
            let permanent = self.state.permanent_of(object).expect("on the battlefield");
            if may_leave(permanent) {
                fragile.push((count, permanent));
            } else {
                kept += count;
            }
        }
        fragile.sort_by(|a, b| b.0.cmp(&a.0));
        let mut holds = Vec::new();
        for (count, permanent) in fragile {
            if kept >= u32::from(remaining) {
                break;
            }
            kept += count;
            holds.push(permanent);
        }
        holds
    }

    /// The counters, of any kinds, on creatures `player` controls.
    pub(crate) fn removable_counters(&self, player: PlayerId) -> u32 {
        self.counter_removal_candidates(player, &[])
            .into_iter()
            .flat_map(|object| self.counters_on(object))
            .map(|(_, count)| count.max(0) as u32)
            .sum()
    }

    /// The counters on `object`, in `CounterKind` order; none once it has
    /// left the battlefield.
    fn counters_on(&self, object: ObjectId) -> impl Iterator<Item = (CounterKind, i32)> + '_ {
        self.state
            .permanent_of(object)
            .and_then(|id| self.state.permanents[id].as_ref())
            .into_iter()
            .flat_map(|permanent| permanent.counters.iter())
    }

    /// The counters on `object` that `removing` has not already chosen, by
    /// kind, in `CounterKind` order.
    fn unchosen_counters<'a>(
        &'a self,
        object: ObjectId,
        removing: &'a [(ObjectId, CounterKind)],
    ) -> impl Iterator<Item = (CounterKind, i32)> + 'a {
        self.counters_on(object).filter_map(move |(kind, count)| {
            let chosen = removing
                .iter()
                .filter(|pick| **pick == (object, kind))
                .count();
            let left = count - chosen as i32;
            (left > 0).then_some((kind, left))
        })
    }

    /// Choose one counter of `kind` on `object` toward a counter-removal
    /// cost. Once the stated number is chosen they are all removed together
    /// and state triggers are checked once (CR 601.2h, 603.8).
    fn choose_cost_counter(&mut self, payment: &mut Payment, object: ObjectId, kind: CounterKind) {
        let CostComponent::RemoveCounters {
            remaining,
            removing,
            ..
        } = &mut payment.owed[0]
        else {
            unreachable!("a counter is chosen for a counter-removal cost")
        };
        removing.push((object, kind));
        *remaining -= 1;
        if *remaining > 0 {
            if let CostComponent::RemoveCounters { choosing_from, .. } = &mut payment.owed[0] {
                *choosing_from = None;
            }
            return;
        }
        let CostComponent::RemoveCounters { removing, .. } = payment.owed.remove(0) else {
            unreachable!()
        };
        self.as_one_action(|game| {
            for (object, kind) in removing {
                game.commit_counter_change(object, kind, -1, None);
            }
        });
    }

    /// Name the kind of counter to remove from the creature just chosen for
    /// a counter-removal cost; `mode` is the kind's `CounterKind` index.
    pub(crate) fn remove_counter_kind_action(
        &mut self,
        player: PlayerId,
        mode: usize,
    ) -> Result<(), AgentError> {
        let mut payment = self.pending_payment(player)?.clone();
        let CostComponent::RemoveCounters {
            choosing_from: Some(object),
            removing,
            ..
        } = &payment.owed[0]
        else {
            return Err(AgentError("no counter kind is being chosen".into()));
        };
        let object = *object;
        let kind = self
            .removable_kind(object, removing, mode)
            .ok_or_else(|| AgentError("that creature has no counter of this kind".into()))?;
        self.pending_choice = None;
        self.choose_cost_counter(&mut payment, object, kind);
        self.advance_payment(player, payment)
    }

    /// The kinds of counter on `object` not already all chosen by
    /// `removing`, in `CounterKind` order.
    pub(crate) fn removable_kinds(
        &self,
        object: ObjectId,
        removing: &[(ObjectId, CounterKind)],
    ) -> Vec<CounterKind> {
        self.unchosen_counters(object, removing)
            .map(|(kind, _)| kind)
            .collect()
    }

    /// The kind of counter `removable_kinds` offers whose `CounterKind`
    /// index is `mode`.
    pub(crate) fn removable_kind(
        &self,
        object: ObjectId,
        removing: &[(ObjectId, CounterKind)],
        mode: usize,
    ) -> Option<CounterKind> {
        self.unchosen_counters(object, removing)
            .map(|(kind, _)| kind)
            .find(|kind| *kind as usize == mode)
    }

    /// The parts of `operation`'s total cost, in the order they are paid
    /// (`Payment`): the choices before the mana-ability window, its mana, the
    /// components chosen after it, then the rest. The total is fixed here,
    /// once announcement is over (CR 601.2f, 602.2b).
    pub(crate) fn cost_components(
        &self,
        player: PlayerId,
        operation: &Operation<impl Borrow<ActivatedAbilityDefinition>>,
    ) -> Vec<CostComponent> {
        let mut owed = Vec::new();
        match operation {
            Operation::Spell(AnnouncedSpell { object, cast, .. }) => {
                let targets = self
                    .spell_on_stack(*object)
                    .map_or(&[][..], |spell| &spell.targets);
                if self.uses_exile_alternative(*object, *cast) {
                    owed.push(CostComponent::ExileFromHand);
                }
                let card = cast.spell(self, *object);
                if let Some(cost) = card.sacrifice_cost() {
                    owed.push(CostComponent::Sacrifice(cost.clone(), Toward::Printed));
                }
                if cast.kicked && card.bargain() {
                    owed.push(CostComponent::Sacrifice(bargain_cost(), Toward::Bargain));
                }
                if let Some(or_mana) = card.forage_or() {
                    owed.push(CostComponent::Forage {
                        or_mana: Some(or_mana.clone()),
                        exiling: Vec::new(),
                    });
                }
                if card.discard_cost() {
                    owed.push(CostComponent::Discard);
                }
                if cast.route == Some(PlayRoute::PrintedGraveyard) {
                    if let Some(remaining) = card.graveyard_counter_cast() {
                        owed.push(CostComponent::RemoveCounters {
                            remaining,
                            choosing_from: None,
                            removing: Vec::new(),
                        });
                    }
                }
                let cost = self
                    .effective_spell_cost(player, *object, *cast, Some(targets))
                    .unwrap_or_default();
                let help = self.spell_help(player, *object, *cast, &cost);
                owed.push(CostComponent::Mana { cost, help });
                if let (false, Some(life)) = (cast.kicked, card.life_alternative()) {
                    owed.push(CostComponent::Life(life));
                }
            }
            Operation::Activation {
                source, ability, x, ..
            } => {
                let ability = ability.borrow();
                if let Some((power, toward)) = ability.tap_power().filter(|(power, _)| *power > 0) {
                    owed.push(CostComponent::TapPower { power, toward });
                }
                if let Some((cost, toward)) = ability.chosen_tap() {
                    owed.push(CostComponent::Tap(cost, toward));
                }
                if ability.discard_card {
                    owed.push(CostComponent::Discard);
                }
                if let Some(cost) = &ability.sacrifice {
                    owed.push(CostComponent::Sacrifice(cost.clone(), Toward::Printed));
                }
                let cost = if ability.mana_cost.x == 0 {
                    ability.mana_cost.clone()
                } else {
                    ability
                        .mana_cost
                        .with_x(u8::try_from(*x).expect("payable mana X"))
                };
                let help = Help {
                    waterbend: if ability.waterbend { cost.generic() } else { 0 },
                    ..Default::default()
                };
                owed.push(CostComponent::Mana { cost, help });
                if let Some(loyalty) = ability.loyalty {
                    owed.push(CostComponent::Loyalty(
                        loyalty.counter_change(*x)
                            + self.loyalty_cost_adjustment(player, *source, ability),
                    ));
                }
                let separate = |(kind, _): &(CounterKind, u16)| {
                    *kind != CounterKind::Loyalty || ability.loyalty.is_none()
                };
                if let Some((kind, count)) = ability.remove_counters.filter(separate) {
                    owed.push(CostComponent::RemoveSourceCounters(kind, i32::from(count)));
                }
                if let Some((kind, count)) = ability.add_counters.filter(separate) {
                    owed.push(CostComponent::AddCounters(kind, count));
                }
                if ability.life_cost > 0 {
                    owed.push(CostComponent::Life(ability.life_cost));
                }
                if ability.exile_grantor {
                    owed.push(CostComponent::ExileGrantor(
                        ability.granted_by.expect("attached ability grant").grantor,
                    ));
                }
                if ability.tap_grantor {
                    owed.push(CostComponent::TapGrantor(
                        ability.granted_by.expect("attached ability grant").grantor,
                    ));
                }
                for (owes, how) in [
                    (ability.tap_source, How::Tapped),
                    (ability.sacrifice_source, How::Sacrificed),
                    (ability.exile_source, How::Exiled),
                    (ability.return_source, How::Returned),
                    (ability.discard_source, How::Discarded),
                ] {
                    if owes {
                        owed.push(CostComponent::Source(how));
                    }
                }
            }
        }
        owed.sort_by_key(|component| {
            if component.before_window() {
                0
            } else if matches!(component, CostComponent::Mana { .. }) {
                1
            } else if component.chosen_after_window() {
                2
            } else {
                3
            }
        });
        owed
    }

    /// Announcement is over: fix the operation's cost and start paying it.
    pub(super) fn begin_payment(
        &mut self,
        player: PlayerId,
        operation: Operation,
    ) -> Result<(), AgentError> {
        let owed = self.cost_components(player, &operation);
        // The source's {T} is paid first (CR 601.2h allows any order), so a
        // chosen sacrifice may then take the tapped source itself.
        if let Operation::Activation {
            source: ActivationSource::Permanent(permanent),
            ..
        } = operation
        {
            if owed.contains(&CostComponent::Source(How::Tapped)) {
                if !self.permanent_can_tap(permanent) {
                    return Err(AgentError("source cannot pay tap cost".into()));
                }
                self.tap_permanent(permanent, false);
            }
        }
        self.advance_payment(player, Payment::new(operation, owed))
    }

    /// Offer the next owed component. Once locked, the mana is spent when
    /// it comes up and the payment completes when it owes nothing. An "or
    /// pay" choice with one payable branch takes it. In the window: once the
    /// mana step owes no mana, whatever else could still be tapped, the
    /// window closes; surplus or unusable mana stays in the pool for the
    /// priority that follows. While mana is owed and no source, mana-ability
    /// or help choice remains, it closes too. A waterbend cost always offers
    /// its taps beside paying with mana, until a plain one (no convoke,
    /// improvise or delve) owes no more waterbend: then, unless the player
    /// floats extra mana by hand, it closes when the rest is payable. A
    /// remaining colored cost that needs a mana ability, such as sacrificing
    /// Treasure, stays open.
    pub(crate) fn advance_payment(
        &mut self,
        player: PlayerId,
        mut payment: Payment,
    ) -> Result<(), AgentError> {
        self.clear_staged_announced_actions();
        if payment.spending() {
            if payment.mana().0.mana_value == 0 {
                return self.complete_announced_payment(player, payment);
            }
            self.pending_choice = Some(PendingChoice::Pay {
                player,
                payment: Box::new(payment),
            });
            return self.spend_announced_mana(player);
        }
        let or_mana = payment.or_mana().cloned();
        self.pending_choice = Some(PendingChoice::Pay {
            player,
            payment: Box::new(payment),
        });
        if let Some(extra) = or_mana {
            let (keep, pay) = self.or_mana_branches(player, self.pending_payment(player)?);
            if keep == pay {
                return Ok(());
            }
            let Some(PendingChoice::Pay {
                payment: pending, ..
            }) = self.pending_choice.take()
            else {
                unreachable!("installed above")
            };
            payment = *pending;
            if keep {
                payment.keep_without_mana();
            } else {
                payment.owed.remove(0);
                payment.owe_mana(&extra);
            }
            return self.advance_payment(player, payment);
        }
        let payment = self.pending_payment(player)?;
        let paying = payment.paying_mana();
        let paid = paying && payment.mana().0.mana_value == 0;
        let chooses = !paying || payment.waterbends();
        let waterbent = paying
            && payment.waterbends()
            && !payment.help().keyworded()
            && payment.mana().1 == 0
            && !self.offers_extra_payment_taps(player)
            && self.can_pay_mana_cost(player, payment.mana().0);
        if paid || waterbent {
            return self.close_mana_window(player);
        }
        if !chooses {
            let actions =
                self.compute_announced_mana_actions(player, self.pending_payment(player)?);
            if matches!(actions.as_slice(), [Action::PayCost { .. }]) {
                return self.close_mana_window(player);
            }
            self.stage_announced_mana_actions(player, actions);
        }
        Ok(())
    }

    /// Whether the front component's "or pay" choice can sacrifice or forage
    /// (`keep`) and whether it can pay the extra mana instead (`pay`), each
    /// with the rest of the cost still payable.
    pub(crate) fn or_mana_branches(&self, player: PlayerId, payment: &Payment) -> (bool, bool) {
        match &payment.owed[0] {
            CostComponent::Sacrifice(cost, _) => {
                let choices: Vec<_> = self
                    .sacrifice_payment_choices(player, payment, cost, None)
                    .collect();
                (
                    choices.iter().any(Option::is_some),
                    choices.iter().any(Option::is_none),
                )
            }
            CostComponent::Forage {
                or_mana: Some(or_mana),
                ..
            } => {
                let (mana, _) = payment.mana();
                (
                    self.can_forage(player, mana, payment.life()),
                    self.can_pay_with_mana_abilities(player, &mana.plus(or_mana), None),
                )
            }
            _ => (false, false),
        }
    }

    /// The payment in progress and the component being paid.
    pub(crate) fn paying(&self) -> Option<(PlayerId, &Payment, &CostComponent)> {
        match &self.pending_choice {
            Some(PendingChoice::Pay { player, payment }) => {
                Some((*player, payment, &payment.owed[0]))
            }
            _ => None,
        }
    }

    /// The receipt of the cost being paid. While a decision is suspended it
    /// is the innermost payment's in that decision's caller chain: a spend
    /// choice carries its payment, with the units it has already spent
    /// appended as completion appends them, and a mana ability's own cost or
    /// output choice returns to the payment that activated it. Otherwise it
    /// is the announced payment's.
    pub(crate) fn pending_receipt(&self) -> Option<PaymentReceipt> {
        fn receipt_of(caller: ResolutionRef<'_>) -> Option<PaymentReceipt> {
            let ResolutionRef::Decision(decision) = caller else {
                return None;
            };
            match decision {
                Decision::Payment(PaymentProgress { receipt, .. }) => Some(receipt.clone()),
                Decision::ManaSpend {
                    completion, spent, ..
                } => match completion.as_ref() {
                    SpendCompletion::Announced(Payment { receipt, .. })
                    | SpendCompletion::Resolution(PaymentProgress { receipt, .. }) => {
                        let mut receipt = receipt.clone();
                        receipt.record_mana(spent.mana().iter().cloned());
                        Some(receipt)
                    }
                    SpendCompletion::Upfront(_) | SpendCompletion::Foretell(_) => None,
                },
                _ => None,
            }
        }
        self.state
            .suspended_decision
            .as_ref()
            .and_then(|suspended| {
                suspended
                    .continuation()
                    .into_iter()
                    .rev()
                    .find_map(receipt_of)
            })
            .or_else(|| match &self.pending_choice {
                Some(PendingChoice::Pay { payment, .. }) => Some(payment.receipt.clone()),
                _ => None,
            })
    }

    pub(crate) fn pending_payment(&self, player: PlayerId) -> Result<&Payment, AgentError> {
        match self.paying() {
            Some((payer, payment, _)) if payer == player => Ok(payment),
            Some(_) => Err(AgentError("wrong payer".into())),
            None => Err(AgentError("no cost payment is pending".into())),
        }
    }

    /// The untapped permanents `player` controls matching a tap cost.
    pub(crate) fn tap_candidates(
        &self,
        player: PlayerId,
        predicate: &CardPredicate,
        asker: Asker<'_>,
    ) -> Vec<PermanentId> {
        self.battlefield_permanents(player)
            .into_iter()
            .filter(|id| {
                self.state.permanents[*id]
                    .as_ref()
                    .is_some_and(|permanent| !permanent.tapped)
                    && self.permanent_matches_predicate(*id, predicate, asker)
            })
            .collect()
    }

    /// The untapped permanents `player` controls that can pay a `Tap`
    /// component of `operation`. Station taps another creature than its
    /// source, whatever its power.
    pub(crate) fn tap_component_candidates<A>(
        &self,
        player: PlayerId,
        payment: &Payment<A>,
        cost: &TapCost,
        toward: Toward,
    ) -> Vec<PermanentId> {
        let operation = &payment.operation;
        let asker = Asker::if_present(self.payment_source_object(operation));
        let picked = self.untapped_tap_picks(payment);
        let mut candidates = self.tap_candidates(player, &cost.predicate, asker);
        candidates.retain(|id| !picked.contains(id));
        if let (
            Toward::Station,
            Operation::Activation {
                source: ActivationSource::Permanent(source),
                ..
            },
        ) = (toward, operation)
        {
            candidates.retain(|id| id != source);
        }
        candidates
    }

    /// The permanents chosen for a tap cost that is still being chosen.
    /// Each pick is on the receipt at once and stays untapped until its
    /// component is complete; the whole cost is then tapped together
    /// (CR 601.2h), so no state trigger sees part of it (CR 603.8).
    pub(crate) fn untapped_tap_picks<A>(&self, payment: &Payment<A>) -> Vec<PermanentId> {
        payment
            .receipt
            .paid_as(How::Tapped)
            .filter_map(|object| self.state.permanent_of(object))
            .filter(|&id| {
                self.state.permanents[id]
                    .as_ref()
                    .is_some_and(|permanent| !permanent.tapped)
            })
            .collect()
    }

    /// Tap every pick of the tap component just completed, then check state
    /// triggers once.
    fn tap_cost_picks<A>(&mut self, payment: &Payment<A>) {
        for permanent in self.untapped_tap_picks(payment) {
            self.tap_permanent(permanent, false);
        }
        self.check_state_triggers();
    }

    /// `crew_candidates` without the creatures already chosen to crew.
    pub(crate) fn crew_payment_candidates<A>(
        &self,
        player: PlayerId,
        vehicle: PermanentId,
        payment: &Payment<A>,
    ) -> Vec<PermanentId> {
        let picked = self.untapped_tap_picks(payment);
        let mut candidates = self.crew_candidates(player, vehicle);
        candidates.retain(|id| !picked.contains(id));
        candidates
    }

    pub(crate) fn pay_discard_cost(
        &mut self,
        player: PlayerId,
        object: ObjectId,
        completion: FrameCompletion,
    ) -> Result<(), AgentError> {
        self.run_payment_frame(EffectFrame {
            batch: Some(self.discard_batch(
                EventBinding::ThisWay,
                match &completion {
                    FrameCompletion::DiscardDuringResolution(caller) => {
                        DiscardCause::effect(&caller.frame)
                    }
                    _ => DiscardCause::Cost(player),
                },
                [object],
            )),
            completion,
            ..EffectFrame::new(player, Vec::new())
        })
    }

    /// Pay the component being paid with `object`: tap, discard, exile or
    /// sacrifice it now (CR 601.2h), or choose it as one of several picks
    /// paid together.
    pub(crate) fn pay_with_object(
        &mut self,
        player: PlayerId,
        object: ObjectId,
    ) -> Result<(), AgentError> {
        let mut payment = self.pending_payment(player)?.clone();
        let permanent = self.state.permanent_of(object);
        match payment.owed[0].clone() {
            CostComponent::TapPower { power, toward } => {
                let Operation::Activation {
                    source: ActivationSource::Permanent(vehicle),
                    ..
                } = payment.operation
                else {
                    unreachable!("a permanent's ability taps creatures for power")
                };
                let creature = permanent
                    .filter(|id| {
                        self.crew_payment_candidates(player, vehicle, &payment)
                            .contains(id)
                    })
                    .ok_or_else(|| AgentError("creature cannot crew".into()))?;
                let power = power - self.characteristics(creature).power;
                self.pending_choice = None;
                payment.receipt.contribute(object, How::Tapped, toward);
                if power > 0 {
                    payment.owed[0] = CostComponent::TapPower { power, toward };
                } else {
                    payment.owed.remove(0);
                    self.tap_cost_picks(&payment);
                }
            }
            CostComponent::Tap(cost, toward) => {
                let tapped = permanent
                    .filter(|id| {
                        self.tap_component_candidates(player, &payment, &cost, toward)
                            .contains(id)
                    })
                    .ok_or_else(|| {
                        AgentError("tap cost must be an untapped permanent you control".into())
                    })?;
                if !self.activation_payment_possible(player, &payment, Some(tapped)) {
                    return Err(AgentError(
                        "tap cost selection cannot complete the activation".into(),
                    ));
                }
                self.pending_choice = None;
                payment.receipt.contribute(object, How::Tapped, toward);
                if cost.count > 1 {
                    payment.owed[0] = CostComponent::Tap(
                        TapCost {
                            count: cost.count - 1,
                            ..cost
                        },
                        toward,
                    );
                } else {
                    payment.owed.remove(0);
                    self.tap_cost_picks(&payment);
                }
            }
            CostComponent::Discard => {
                if !self.discard_candidates(player).contains(&object) {
                    return Err(AgentError("discard cost must be a card in hand".into()));
                }
                self.pending_choice = None;
                payment.owed.remove(0);
                return self.pay_discard_cost(
                    player,
                    object,
                    FrameCompletion::DiscardPayment(Box::new(payment)),
                );
            }
            CostComponent::ExileFromHand => {
                if !self
                    .exile_payment_objects(player, &payment)
                    .contains(&object)
                {
                    return Err(AgentError(
                        "not a card this alternative cost can exile".into(),
                    ));
                }
                self.pending_choice = None;
                let exiled = self.move_object(object, ZoneType::Exile);
                payment
                    .receipt
                    .contribute(exiled, How::Exiled, Toward::Alternative);
                payment.owed.remove(0);
            }
            CostComponent::Sacrifice(cost, toward) => {
                if cost.or_mana.is_some()
                    || !permanent.is_some_and(|id| {
                        self.payment_candidates(player, &payment.operation, &cost)
                            .contains(&id)
                    })
                {
                    return Err(AgentError("illegal sacrifice cost".into()));
                }
                payment.owed.remove(0);
                return self.pay_by_sacrifice(player, object, toward, payment);
            }
            CostComponent::Forage { .. } => {
                if !self.forage_objects(player, &payment).contains(&object) {
                    return Err(AgentError(
                        "not a Food or graveyard card to forage with".into(),
                    ));
                }
                if permanent.is_some() {
                    payment.owed.remove(0);
                    return self.pay_by_sacrifice(player, object, Toward::Forage, payment);
                } else {
                    self.pending_choice = None;
                    let CostComponent::Forage { exiling, .. } = &mut payment.owed[0] else {
                        unreachable!()
                    };
                    exiling.push(object);
                    if exiling.len() == FORAGE_CARDS {
                        let CostComponent::Forage { exiling, .. } = payment.owed.remove(0) else {
                            unreachable!()
                        };
                        let exiled = self.move_objects_with_entry(
                            &exiling,
                            ZoneType::Exile,
                            ZoneEntry::default(),
                        );
                        for card in exiled {
                            payment
                                .receipt
                                .contribute(card, How::Exiled, Toward::Forage);
                        }
                    }
                }
            }
            CostComponent::RemoveCounters {
                choosing_from: None,
                removing,
                ..
            } => {
                if !self
                    .counter_removal_candidates(player, &removing)
                    .contains(&object)
                {
                    return Err(AgentError(
                        "not a creature you control with a counter".into(),
                    ));
                }
                self.pending_choice = None;
                match self.removable_kinds(object, &removing)[..] {
                    [kind] => self.choose_cost_counter(&mut payment, object, kind),
                    _ => {
                        if let CostComponent::RemoveCounters { choosing_from, .. } =
                            &mut payment.owed[0]
                        {
                            *choosing_from = Some(object);
                        }
                    }
                }
            }
            CostComponent::RemoveCounters { .. } => {
                return Err(AgentError("choose which counter to remove".into()));
            }
            CostComponent::Mana { .. } => {
                // Delve: a card exiled from the payer's graveyard pays {1}.
                if self
                    .delve_payment_objects(player, &payment, Some(object))
                    .is_empty()
                {
                    return Err(AgentError("no object pays this cost".into()));
                }
                self.pending_choice = None;
                let exiled = self.move_object(object, ZoneType::Exile);
                payment.help_paid(exiled, How::Exiled, Toward::Delve, Color::Generic);
            }
            CostComponent::TapPays { .. } => {
                return Err(AgentError("choose what the tapped permanent pays".into()));
            }
            CostComponent::Life(_)
            | CostComponent::RemoveSourceCounters(..)
            | CostComponent::AddCounters(..)
            | CostComponent::Loyalty(_)
            | CostComponent::Source(_)
            | CostComponent::ExileGrantor(_)
            | CostComponent::TapGrantor(_) => {
                unreachable!("paid as the payment completes, after its mana")
            }
        }
        self.advance_payment(player, payment)
    }

    /// Sacrifice `object` toward `payment` now, as its own event, so a state
    /// trigger sees the cost paid this far (CR 601.2h, 603.8); then go on.
    fn pay_by_sacrifice(
        &mut self,
        player: PlayerId,
        object: ObjectId,
        toward: Toward,
        mut payment: Payment,
    ) -> Result<(), AgentError> {
        self.pending_choice = None;
        payment.receipt.contribute(object, How::Sacrificed, toward);
        self.run_payment_frame(EffectFrame {
            batch: Some(self.event_batch(
                EventBinding::None,
                [ProposedEvent::Sacrifice { target: object }],
            )),
            completion: FrameCompletion::SacrificePayment(Box::new(payment)),
            ..EffectFrame::new(player, Vec::new())
        })
    }

    /// Mana `player` just produced while paying an announced cost's mana
    /// pays toward it at once (CR 601.2g-h): the pool's units from `start`
    /// on, in the order produced. Each unit is committed to the cost, not to
    /// a chosen pip: it takes the most flexible pip it can pay whose rest
    /// stays payable (`ManaCost::paid_with`), joins the receipt with its
    /// origin and shrinks what is owed, as a convoke tap does. A unit stays
    /// in the pool when its restriction forbids this cost, when no pip it
    /// pays leaves the rest payable, so the surplus of a source that makes
    /// more than is owed floats, or when pooled mana of another class or
    /// color could pay that pip instead. Mana floating before the
    /// production is untouched: the spend choice at "Pay the cost" decides
    /// it.
    pub(crate) fn commit_produced_mana(&mut self, player: PlayerId, start: usize) {
        let mut index = start;
        loop {
            let Some((payer, payment, CostComponent::Mana { cost, .. })) = self.paying() else {
                return;
            };
            let pool = &self.state.players[player.0].mana_pool;
            if payer != player || index >= pool.unit_count() || cost.mana_value == 0 {
                return;
            }
            let unit = pool.unit(index);
            let mut left = self.pooled_mana(player);
            left.spend(&unit);
            let rest = self.cost_after_produced_unit(
                player,
                cost,
                payment,
                &left,
                &unit,
                pool.unit_color(index),
            );
            let Some(rest) = rest else {
                index += 1;
                continue;
            };
            let purpose = cost.purpose.clone();
            let spent = self.state.mana_pool_mut(player).spend_at(index, &purpose);
            let pooled = self.state.players[player.0].mana_pool.total();
            if let Some(exposure) = self.card_capture.as_mut().and_then(|c| c.exposure.as_mut()) {
                exposure.mana[player.0].remove(1, pooled, false);
                exposure.paid(player, 1);
            }
            let Some(PendingChoice::Pay { payment, .. }) = &mut self.pending_choice else {
                unreachable!("an announced payment is being paid")
            };
            let (cost, _, receipt) = payment.mana_step();
            *cost = rest;
            receipt.record_mana([spent]);
        }
    }

    /// Which pip a newly produced unit commits to. An alternative pooled
    /// unit that could pay that pip leaves the decision with the payer.
    pub(super) fn cost_after_produced_unit(
        &self,
        player: PlayerId,
        cost: &ManaCost,
        payment: &Payment,
        left: &Mana,
        unit: &Mana,
        color: u8,
    ) -> Option<ManaCost> {
        if unit.spendable_units(cost) == 0 {
            return None;
        }
        let permissions = payment.mana_permissions();
        cost.paid_with(color)
            .into_iter()
            .find(|rest| self.payable_with_help(player, left, rest, permissions))
            .filter(|rest| left.other_than(unit).spendable_units(&cost.less(rest)) == 0)
    }

    /// Whether `PayCost` spends the locked mana before the component in
    /// front, none of which is chosen yet (CR 601.2h). Only a state trigger
    /// can tell the two orders apart (CR 603.8): without one on the
    /// battlefield the components are paid first, unasked.
    pub(crate) fn offers_spend_first(&self, payment: &Payment) -> bool {
        payment.unstarted_after_window()
            && payment.mana().0.mana_value > 0
            && self.has_state_triggers()
    }

    /// `PayCost` while a cost is being paid: pay the extra mana rather than
    /// sacrificing or foraging, close the mana-ability window, or spend the
    /// locked mana before the component in front.
    pub(crate) fn pay_cost_action(&mut self, player: PlayerId) -> Result<(), AgentError> {
        let payment = self.pending_payment(player)?;
        if let Some(extra) = payment.or_mana().cloned() {
            if !self.or_mana_branches(player, payment).1 {
                return Err(AgentError("the extra mana cannot be paid".into()));
            }
            let mut payment = payment.clone();
            payment.owed.remove(0);
            payment.owe_mana(&extra);
            return self.advance_payment(player, payment);
        }
        if payment.paying_mana() {
            return self.close_mana_window(player);
        }
        if self.offers_spend_first(payment) {
            return self.spend_announced_mana(player);
        }
        Err(AgentError("this cost is not paid with mana".into()))
    }

    /// `Decline` at an "or pay" choice: sacrifice or forage rather than pay
    /// the extra mana.
    pub(crate) fn keep_cost_action(&mut self, player: PlayerId) -> Result<(), AgentError> {
        let payment = self.pending_payment(player)?;
        if payment.or_mana().is_none() {
            return Err(AgentError("nothing to decline".into()));
        }
        if !self.or_mana_branches(player, payment).0 {
            return Err(AgentError(
                "this cost cannot be paid without its mana".into(),
            ));
        }
        let mut payment = payment.clone();
        payment.keep_without_mana();
        self.advance_payment(player, payment)
    }

    /// Close the mana-ability window (CR 601.2g): mana abilities make what
    /// the pool still lacks, and the payment is locked.
    fn close_mana_window(&mut self, player: PlayerId) -> Result<(), AgentError> {
        let payment = self.pending_payment(player)?;
        if !payment.paying_mana() {
            return Err(AgentError("no mana payment pending".into()));
        }
        let cost = payment.mana().0.clone();
        // The solver reads the pending payment, so leave it installed until
        // production succeeds.
        self.produce_mana(player, &cost)?;
        let Some(PendingChoice::Pay { payment, .. }) = self.pending_choice.take() else {
            unreachable!("automatic mana production does not replace the pending payment")
        };
        let mut payment = *payment;
        payment.lock();
        self.advance_payment(player, payment)
    }

    /// Spend the locked mana from the pool (CR 601.2h); the payment
    /// continues once it is spent (`Game::advance_mana_spend`).
    fn spend_announced_mana(&mut self, player: PlayerId) -> Result<(), AgentError> {
        let Some(PendingChoice::Pay { payment, .. }) = self.pending_choice.take() else {
            return Err(AgentError("no cost payment is pending".into()));
        };
        let cost = payment.mana().0.clone();
        self.begin_mana_spend(
            player,
            cost,
            SpendCompletion::Announced(*payment),
            EffectFrame::new(player, Vec::new()),
        )
    }

    /// The whole announced cost is paid but for what `owed` holds after the
    /// mana: pay it (life and the source's own costs), then cast the spell
    /// or put the ability on the stack with the receipt.
    pub(crate) fn complete_announced_payment(
        &mut self,
        player: PlayerId,
        mut payment: Payment,
    ) -> Result<(), AgentError> {
        if payment.waterbends() {
            self.record_bending(player, crate::flow::turn::Bending::Water);
        }
        let life = payment.life();
        self.pay_life_cost(player, life, &mut payment.receipt);
        let mut frame = EffectFrame::new(player, Vec::new());
        frame.completion = match payment.operation {
            Operation::Spell(_) => {
                frame.batch = Some(self.announced_cost_batch(&payment.receipt, Vec::new()));
                FrameCompletion::Paid { player, payment }
            }
            Operation::Activation {
                source,
                ability_index,
                ability,
                targets,
                target_req_indices,
                target_divisions,
                x,
            } => {
                let cycling = ability.cycling;
                let Some(announced) = self.announced_ability() else {
                    return Err(AgentError("no announced ability on the stack".into()));
                };
                let (id, source_object) = (announced.id, announced.source_object);
                if let ActivationSource::Permanent(permanent) = source {
                    if self.state.permanent_of(source_object) == Some(permanent) {
                        self.state
                            .record_activation(permanent, ability_index, &ability);
                    }
                }
                let mut loyalty_change = None;
                let mut source_costs = Vec::new();
                for component in &payment.owed {
                    let event = match *component {
                        CostComponent::Loyalty(delta) => {
                            loyalty_change = Some(delta);
                            if delta == 0 {
                                continue;
                            }
                            self.source_counter_cost(
                                player,
                                source_object,
                                CounterKind::Loyalty,
                                delta,
                            )?
                        }
                        CostComponent::RemoveSourceCounters(kind, count) => {
                            self.source_counter_cost(player, source_object, kind, -count)?
                        }
                        CostComponent::AddCounters(kind, count) => {
                            self.source_counter_cost(player, source_object, kind, i32::from(count))?
                        }
                        CostComponent::TapGrantor(object) => {
                            let grantor = self
                                .state
                                .permanent_of(object)
                                .ok_or_else(|| AgentError("the grantor has left".into()))?;
                            if !self.tap_permanent(grantor, false) {
                                return Err(AgentError("cannot tap the grantor".into()));
                            }
                            continue;
                        }
                        CostComponent::Source(how) => {
                            payment
                                .receipt
                                .contribute(source_object, how, Toward::Printed);
                            match how {
                                How::Tapped => continue,
                                How::Sacrificed => {
                                    if self.state.permanent_of(source_object).is_none() {
                                        return Err(AgentError(
                                            "the source has already left".into(),
                                        ));
                                    }
                                    ProposedEvent::Sacrifice {
                                        target: source_object,
                                    }
                                }
                                How::Discarded => {
                                    self.discard_proposal(source_object, DiscardCause::Cost(player))
                                }
                                How::Exiled => self.zone_move_proposal(
                                    source_object,
                                    ZoneType::Exile,
                                    Default::default(),
                                ),
                                How::Returned => self.zone_move_proposal(
                                    source_object,
                                    ZoneType::Hand,
                                    Default::default(),
                                ),
                            }
                        }
                        CostComponent::ExileGrantor(object) => {
                            payment
                                .receipt
                                .contribute(object, How::Exiled, Toward::Printed);
                            self.zone_move_proposal(object, ZoneType::Exile, Default::default())
                        }
                        _ => continue,
                    };
                    source_costs.push(event);
                }
                frame.batch = Some(self.announced_cost_batch(&payment.receipt, source_costs));
                let index = self
                    .stack_index_of(Target::StackAbility(id))
                    .expect("the announced ability is on the stack");
                let StackObject::ActivatedAbility(stacked) =
                    &mut self.state.stack_objects_mut()[index]
                else {
                    unreachable!("the announced ability is an activated ability")
                };
                stacked.x = x;
                stacked.targets = targets;
                stacked.target_req_indices = target_req_indices;
                stacked.target_divisions = target_divisions;
                stacked.loyalty_change = loyalty_change;
                stacked.paid = payment.receipt;
                FrameCompletion::Activated {
                    ability: id,
                    cycling,
                    source_after_cost: match source {
                        ActivationSource::Card(card) => Some(self.state.object_of(card)),
                        ActivationSource::Permanent(_) => None,
                    },
                }
            }
        };
        self.run_frame(frame);
        Ok(())
    }

    fn source_counter_cost(
        &self,
        player: PlayerId,
        source: ObjectId,
        kind: CounterKind,
        delta: i32,
    ) -> Result<ProposedEvent, AgentError> {
        if delta < 0 {
            let available = self
                .state
                .permanent_of(source)
                .and_then(|id| self.state.permanents[id].as_ref())
                .map_or(0, |permanent| permanent.counter_count(kind));
            if available < -delta {
                return Err(AgentError("cannot pay counter cost".into()));
            }
        }
        Ok(ProposedEvent::CounterChange {
            provenance: CounterProvenance::new(EventCause::Cost),
            target: source,
            kind,
            delta,
            by: Some(player),
        })
    }

    /// The source's own costs, paid last (CR 601.2h). Every other
    /// sacrifice on `receipt` was made when it was chosen.
    fn announced_cost_batch(
        &self,
        receipt: &PaymentReceipt,
        source_costs: Vec<ProposedEvent>,
    ) -> EventBatch {
        debug_assert!(
            receipt.paid_as(How::Sacrificed).all(|object| self
                .state
                .permanent_of(object)
                .is_none()
                || source_costs.iter().any(
                    |cost| matches!(cost, ProposedEvent::Sacrifice { target } if *target == object)
                )),
            "a chosen sacrifice is made when it is chosen"
        );
        self.event_batch(EventBinding::None, source_costs)
    }

    /// Other untapped creatures `player` controls that can help crew
    /// `vehicle`. Summoning sickness doesn't matter (crew is not a {T}
    /// cost); creatures without positive power add nothing and are omitted.
    pub(crate) fn crew_candidates(
        &self,
        player: PlayerId,
        vehicle: PermanentId,
    ) -> Vec<PermanentId> {
        self.battlefield_permanents(player)
            .into_iter()
            .filter(|&id| {
                id != vehicle
                    && self.state.permanents[id]
                        .as_ref()
                        .is_some_and(|permanent| !permanent.tapped)
                    && {
                        let characteristics = self.characteristics(id);
                        characteristics.is_creature() && characteristics.power > 0
                    }
            })
            .collect()
    }

    pub(crate) fn crew_power_available(&self, player: PlayerId, vehicle: PermanentId) -> i32 {
        self.crew_candidates(player, vehicle)
            .into_iter()
            .map(|id| self.characteristics(id).power)
            .sum()
    }

    /// Untapped artifacts/creatures `player` controls, as the layers see
    /// them — the permanents that can each pay {1} of a waterbend cost.
    pub(crate) fn waterbend_candidates(&self, player: PlayerId) -> Vec<PermanentId> {
        self.battlefield_permanents(player)
            .into_iter()
            .filter(|id| {
                self.state.permanents[*id]
                    .as_ref()
                    .is_some_and(|permanent| !permanent.tapped)
                    && {
                        let view = self.characteristics(*id);
                        view.types.is_artifact() || view.is_creature()
                    }
            })
            .collect()
    }

    /// The card whose spell or ability `payment` pays for.
    pub(crate) fn payment_source_object<A>(&self, operation: &Operation<A>) -> Option<ObjectId> {
        match operation {
            Operation::Spell(AnnouncedSpell { object, .. }) => Some(*object),
            Operation::Activation {
                source: ActivationSource::Card(card),
                ..
            } => Some(self.state.object_of(*card)),
            Operation::Activation {
                source: ActivationSource::Permanent(permanent),
                ..
            } => self.state.permanents[*permanent]
                .as_ref()
                .map(|permanent| permanent.object),
        }
    }

    /// The untapped artifacts and creatures a player may pay `payment` with
    /// (waterbend, convoke or improvise), less a source it taps anyway.
    pub(crate) fn help_tap_candidates(
        &self,
        player: PlayerId,
        payment: &Payment,
    ) -> Vec<PermanentId> {
        let mut candidates = self.waterbend_candidates(player);
        if let Some(source) = payment.tapped_source() {
            candidates.retain(|candidate| *candidate != source);
        }
        candidates
    }

    /// Pay `life` as a cost (CR 119.4) and record it on `receipt`. The
    /// caller has offered it only to a player who can pay it.
    pub(crate) fn pay_life_cost(
        &mut self,
        player: PlayerId,
        life: u32,
        receipt: &mut PaymentReceipt,
    ) {
        self.change_life(player, -(life as i32));
        receipt.pay_life(life);
    }

    /// What tapping `tapped` may pay of the pending cost; see `help_taps`.
    /// Empty unless `tapped` is a tap the payment offers.
    pub(crate) fn help_tap_options(
        &self,
        player: PlayerId,
        payment: &Payment,
        tapped: PermanentId,
    ) -> Vec<TapPayment> {
        if !self.help_tap_candidates(player, payment).contains(&tapped) {
            return Vec::new();
        }
        let (cost, _) = payment.mana();
        let permissions = payment
            .mana_permissions()
            .with_reserved_tap(payment.tapped_source());
        self.help_taps(player, cost, permissions, &[tapped])
            .pop()
            .map_or_else(Vec::new, |(_, options)| options)
    }

    /// The taps and exiles that may pay part of the pending mana cost by
    /// convoke, improvise, waterbend or delve, each leaving the rest payable.
    pub(crate) fn help_actions(&self, player: PlayerId) -> Vec<Action> {
        let Some((payer, payment, CostComponent::Mana { cost, help })) = self.paying() else {
            return Vec::new();
        };
        if payer != player || *help == Help::default() {
            return Vec::new();
        }
        let _scan = self.board_scan();
        let permissions = payment
            .mana_permissions()
            .with_reserved_tap(payment.tapped_source());
        let mut actions: Vec<Action> = self
            .help_taps(
                player,
                cost,
                permissions,
                &self.help_tap_candidates(player, payment),
            )
            .into_iter()
            .map(|(permanent, _)| Action::WaterbendTap { player, permanent })
            .collect();
        if help.delve.is_some() {
            actions.extend(
                self.delve_payment_objects(player, payment, None)
                    .into_iter()
                    .map(|object| Action::SelectCard { player, object }),
            );
        }
        actions
    }

    /// Tap `tapped` to pay part of the pending cost: {1} or a pip of its
    /// color by convoke, {1} by improvise or {1} of a waterbend cost (CR
    /// 702.51a, 702.126a, 701.67). Tapping pays without activating a mana
    /// ability. A permanent that could pay more than one thing is tapped now
    /// and what it pays chosen next.
    pub(crate) fn help_tap_action(
        &mut self,
        player: PlayerId,
        tapped: PermanentId,
    ) -> Result<(), AgentError> {
        let mut payment = self.pending_payment(player)?.clone();
        if !payment.paying_mana() {
            return Err(AgentError("no mana payment is pending".to_string()));
        }
        let options = self.help_tap_options(player, &payment, tapped);
        let object = self
            .permanent_object(tapped)
            .filter(|_| !options.is_empty())
            .ok_or_else(|| AgentError("permanent cannot help pay this cost".to_string()))?;
        self.pending_choice = None;
        self.tap_permanent(tapped, false);
        match options[..] {
            [paid] => payment.help_paid(object, How::Tapped, paid.toward, paid.color),
            _ => {
                payment.owed.insert(
                    0,
                    CostComponent::TapPays {
                        tapped: object,
                        options,
                    },
                );
                return self.advance_payment(player, payment);
            }
        }
        self.advance_payment(player, payment)
    }

    /// Choose what the permanent just tapped pays, by its mode
    /// (`TapPayment::mode`); a mode not among its options is rejected.
    pub(crate) fn tap_pays_action(
        &mut self,
        player: PlayerId,
        mode: usize,
    ) -> Result<(), AgentError> {
        let mut payment = self.pending_payment(player)?.clone();
        let CostComponent::TapPays { tapped, options } = payment.owed[0].clone() else {
            return Err(AgentError("no tap payment is being chosen".into()));
        };
        let paid = *options
            .iter()
            .find(|paid| paid.mode() == mode)
            .ok_or_else(|| AgentError("not something this tap can pay".into()))?;
        payment.owed.remove(0);
        payment.help_paid(tapped, How::Tapped, paid.toward, paid.color);
        self.advance_payment(player, payment)
    }

    /// Tap `tapped` to pay {1} of a payment made during resolution: only
    /// waterbend helps one (`CostComponent::resolving`), so a tap pays one
    /// thing. The receipt names the permanent tapped.
    pub(crate) fn resolution_help_tap(
        &mut self,
        player: PlayerId,
        tapped: PermanentId,
        cost: &mut ManaCost,
        help: Help,
        receipt: &mut PaymentReceipt,
    ) -> Result<(), AgentError> {
        let permissions = CostPermissionContext::for_receipt(help, cost, receipt);
        let paid = self
            .waterbend_candidates(player)
            .contains(&tapped)
            .then(|| self.help_taps(player, cost, permissions, &[tapped]))
            .and_then(|mut found| found.pop())
            .and_then(|(_, options)| options.first().copied());
        let (Some(paid), Some(object)) = (paid, self.permanent_object(tapped)) else {
            return Err(AgentError(
                "permanent cannot be tapped for waterbend".to_string(),
            ));
        };
        self.tap_permanent(tapped, false);
        pay_pip_with(cost, receipt, object, How::Tapped, paid.toward, paid.color);
        Ok(())
    }
}

/// The cards forage exiles from a graveyard (CR 701.61a).
const FORAGE_CARDS: usize = 3;

fn food() -> CardPredicate {
    CardPredicate {
        subtype: Some("Food".into()),
        ..Default::default()
    }
}

/// What bargain sacrifices: an artifact, enchantment or token (CR 702.166a).
pub(super) fn bargain_cost() -> SacrificeCost {
    SacrificeCost {
        predicate: CardPredicate {
            any_of: vec![
                CardPredicate {
                    card_types_any: vec![CardType::Artifact, CardType::Enchantment],
                    ..Default::default()
                },
                CardPredicate {
                    token: true,
                    ..Default::default()
                },
            ],
            ..Default::default()
        },
        another: false,
        or_mana: None,
    }
}
