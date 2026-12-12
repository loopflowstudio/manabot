// payment.rs
// Paying a cost. An announced cast or activation is a `Payment`: its
// `Operation`, the `CostComponent`s still owed and the receipt of what has
// paid. A payment made during resolution is a `PaymentProgress` owing one
// component. Both pay pips through `pay_pip_with` and share the waterbend and
// life steps; a new cost kind is one `CostComponent` variant, its line in
// `Game::cost_components` and its arms here.

use super::history_reads::PlayerHistoryFact;
use std::{
    borrow::{Borrow, Cow},
    collections::BTreeMap,
};

use crate::{
    agent::action::{Action, AgentError},
    cards::names::{NameOption, NameScope},
    flow::{
        decision::{
            Decision, EffectFrame, FrameCompletion, ResolutionRef, SpendCompletion,
            SuspendedResolution,
        },
        event::GameEvent,
        game::{serialize_announced_ability, ActivationSource, CastChoices, Game, PendingChoice},
        proposed_event::{
            CounterProvenance, DiscardCause, EventBatch, EventBinding, EventCause, ProposedEvent,
            ZoneEntry,
        },
        statics::Asker,
    },
    state::subtype::{canonical_subtype, creature_type_names},
    state::{
        ability::{
            Effect, EffectValue, LibraryEnd, ObjectClause, ObjectProperty, ObjectSelector,
            PaymentCost, Program, PropertyValue,
        },
        card::{
            ActivatedAbilityDefinition, EffectiveActivation, Restriction, SacrificeCost, TapCost,
        },
        game_object::{ObjectId, PermanentId, PlayerId, Target, Timestamp},
        mana::{Color, ManaCost, SpendingContext},
        payment::{How, PaymentReceipt, Toward},
        permanent::CounterKind,
        permission::PlayCost,
        predicate::CardPredicate,
        stack_object::TargetAnswers,
        zone::ZoneType,
    },
};

/// One option of a creature-type choice: a type, or a group of types with
/// its first and last.
#[derive(Clone, Copy, Debug)]
pub(crate) enum BeholdTypeOption {
    Type(&'static str),
    Group(NameScope, [&'static str; 2]),
}

/// A fully announced spell or activation (CR 601.2a-e, 602.2).
/// Live activations own the finalized definition. Feasibility probes borrow it.
#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize)]
pub enum Operation<A = Box<EffectiveActivation>> {
    Spell {
        #[serde(rename = "card")]
        object: ObjectId,
        #[serde(flatten)]
        cast: CastChoices,
        /// One-shot cost records that matched when this spell's cost was fixed.
        #[serde(skip_serializing_if = "Vec::is_empty")]
        next_spell_costs: Vec<Timestamp>,
    },
    Activation {
        source: ActivationSource,
        ability_index: usize,
        #[serde(
            serialize_with = "serialize_announced_ability",
            bound(serialize = "A: Borrow<EffectiveActivation>")
        )]
        ability: A,
        #[serde(skip_serializing_if = "Option::is_none")]
        copiable_ability: Option<std::sync::Arc<crate::state::effect::CopyException>>,
        #[serde(flatten, serialize_with = "TargetAnswers::serialize_activated")]
        answers: TargetAnswers,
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
            copiable_ability: None,
            answers: TargetAnswers::default(),
            x,
        }
    }

    /// The spell being cast, if this is a cast.
    pub fn spell(&self) -> Option<ObjectId> {
        match self {
            Self::Spell { object, .. } => Some(*object),
            Self::Activation { .. } => None,
        }
    }
}

/// One part of a total cost. The mana step separates early choices (such
/// as a sacrifice) from printed graveyard exiles. Life and source costs
/// are paid as the payment completes.
#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize)]
pub enum CostComponent {
    /// Tap other untapped creatures for crew or saddle. `power` is the
    /// threshold minus the signed power selected on the pre-payment board
    /// (CR 107.1b). No creature taps until the selection is complete.
    TapPower {
        power: i64,
        toward: Toward,
        #[serde(skip_serializing_if = "Vec::is_empty")]
        selected: Vec<ObjectId>,
    },
    /// "Tap N untapped [predicate] you control"; `count` is what is still
    /// owed, and the second value is the part of the cost the taps pay. A
    /// station tap is another creature than the source (CR 702.184a).
    Tap(TapCost, Toward),
    /// "Discard a card".
    Discard,
    /// "Discard a card at random" (CR 701.9b), paid while resolving.
    DiscardAtRandom,
    /// "Discard your hand" (`PaymentCost::DiscardHand`).
    DiscardHand,
    AnyOf(Vec<Vec<CostComponent>>),
    Exile {
        what: ObjectSelector,
    },
    /// Behold `remaining` more distinct matching cards (CR 701.4a); with
    /// `exile`, each is exiled and linked to the spell's permanent.
    Behold {
        predicate: Box<CardPredicate>,
        remaining: u8,
        exile: bool,
        /// The chosen type, for "of that type" (CR 205.3m).
        creature_type: Option<String>,
    },
    /// "Choose a creature type and behold `count` of that type" before the
    /// type is chosen (CR 601.2b, 701.4a); `scope` is the group of payable
    /// types the chooser has narrowed to.
    BeholdChosenType {
        predicate: Box<CardPredicate>,
        count: u8,
        scope: Option<NameScope>,
    },
    /// Blight N (CR 701.68a): choose a creature to take `-1/-1` counters.
    Blight(u16),
    /// Choose an object `PaymentCost::Choose` names.
    Choose(Box<ObjectClause>),
    Reveal(Box<CardPredicate>),
    /// "Discard a [predicate] card" as an announced activation cost.
    DiscardMatching(Box<CardPredicate>),
    /// Exile a matching card from hand, other than the spell it pays for
    /// (`PaymentCost::ExileFromHand`).
    ExileFromHand(Box<CardPredicate>),
    /// Unattach a matching permanent from the source (CR 701.3d).
    Unattach(Box<CardPredicate>),
    /// Sacrifice matching permanents; the second value is the part of the
    /// cost the sacrifice pays.
    Sacrifice(SacrificeCost, Toward),
    /// "Return a [predicate] you control to its owner's hand" (CR 118.3).
    ReturnToHand(SacrificeCost, Toward),
    /// Forage (CR 701.61a): sacrifice a Food, or exile
    /// three cards from the payer's graveyard, `exiled` of them chosen so
    /// far. The first card chosen commits to that branch; the chosen cards
    /// are reserved on the receipt and exiled with the other chosen costs
    /// (`CostStage`).
    Forage {
        exiled: u8,
    },
    /// Choose `remaining` more cards matching `predicate` from the payer's
    /// graveyard one at a time, once the mana is paid, so a card a mana
    /// ability put there can pay (CR 601.2g-h). Each choice is reserved on
    /// the receipt; the cards are exiled with the other chosen costs, in one
    /// event.
    ExileFromGraveyard {
        predicate: CardPredicate,
        remaining: u8,
    },
    /// Choose any number of `predicate` cards from the payer's graveyard,
    /// one at a time, until the chosen cards hold `min_symbols` of `color`'s
    /// mana symbols (`symbols` so far); then the payer may finish or add
    /// more. Each choice is reserved on the receipt and all are exiled
    /// together with the other chosen costs.
    ExileFromGraveyardSymbols {
        predicate: CardPredicate,
        color: Color,
        min_symbols: u16,
        symbols: u16,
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
    /// Remove `remaining` more counters from among the objects `from`
    /// names, one at a time (CR 602.2b): of `kind`, or of any kinds when
    /// `None` (Quilled Greatwurm). Each removal commits at once.
    /// `choosing_from` is the object just chosen while its payer names which
    /// of its several kinds to remove.
    /// `eligible` holds the first object choice list once payment begins.
    RemoveCounters {
        from: ObjectSelector,
        kind: Option<CounterKind>,
        remaining: u16,
        choosing_from: Option<ObjectId>,
        #[serde(
            skip_serializing_if = "Vec::is_empty",
            serialize_with = "crate::state::game_object::exact"
        )]
        eligible: Vec<ObjectId>,
    },
    /// "Pay N life" (CR 119.4): an ability's life cost, or a spell's life
    /// paid rather than its other cost.
    Life(u32),
    /// Two life for a pip under a static payment permission.
    LifeForMana(CostPip),
    /// "Get N [kind] counters" (CR 122.1): the paying player gets them,
    /// through counter replacements, as the payment is accepted. Resolving
    /// payments only (ward).
    GetCounters(CounterKind, u16),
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
    /// How an object this component takes is paid: sacrificed or returned.
    fn object_cost_how(&self) -> How {
        match self {
            Self::ReturnToHand(..) => How::Returned,
            _ => How::Sacrificed,
        }
    }

    pub(crate) fn label(&self) -> String {
        use crate::agent::ability_description::{
            cost_description, counter_description, predicate_description,
        };
        match self {
            Self::Mana { cost, .. } => format!("Pay {}", cost_description(cost)),
            Self::Behold {
                predicate,
                remaining,
                exile,
                ..
            } => {
                crate::agent::ability_description::behold_description(predicate, *remaining, *exile)
            }
            Self::BeholdChosenType { count, .. } => format!("Behold {count} of a chosen type"),
            Self::Blight(count) => format!("Blight {count}"),
            Self::Choose(clause) => crate::agent::ability_description::choose_description(clause),
            Self::Reveal(_) => "Reveal a card".into(),
            Self::Discard | Self::DiscardMatching(_) => "Discard a card".into(),
            Self::DiscardAtRandom => "Discard a card at random".into(),
            Self::DiscardHand => "Discard your hand".into(),
            Self::Life(life) => format!("Pay {life} life"),
            Self::GetCounters(kind, count) => {
                format!("Get {count} {} counters", counter_description(*kind))
            }
            Self::Sacrifice(cost, _) if cost.count == 1 => format!(
                "Sacrifice {}",
                predicate_description(&cost.predicate, "a permanent")
            ),
            Self::Sacrifice(cost, _) => format!("Sacrifice {} permanents", cost.count),
            Self::ReturnToHand(cost, _) if cost.count == 1 => format!(
                "Return {} to its owner's hand",
                predicate_description(&cost.predicate, "a permanent")
            ),
            Self::ReturnToHand(cost, _) => {
                format!("Return {} permanents to their owner's hand", cost.count)
            }
            Self::Forage { .. } => "Forage".into(),
            Self::RemoveCounters { .. } => "Remove counters".into(),
            Self::Exile { .. } => "Exile a card".into(),
            Self::ExileFromGraveyard { remaining, .. } => {
                format!("Exile {remaining} cards from your graveyard")
            }
            Self::ExileFromGraveyardSymbols {
                color, min_symbols, ..
            } => format!(
                "Exile cards from your graveyard with {min_symbols} {} symbols",
                crate::agent::ability_description::color_word(*color)
            ),
            _ => "Pay cost".into(),
        }
    }

    /// One `AnyOf` branch's parts, as the alternative's label.
    pub(crate) fn branch_label(parts: &[Self]) -> String {
        parts.iter().map(Self::label).collect::<Vec<_>>().join(", ")
    }

    /// Mana owed with no help.
    pub fn mana(cost: ManaCost) -> Self {
        Self::Mana {
            cost,
            help: Help::default(),
        }
    }

    /// Whether this return requires a tapped permanent, so mana abilities may
    /// tap one before it is chosen (CR 601.2g-h, 702.188a).
    pub(crate) fn is_tapped_return(&self) -> bool {
        matches!(self, Self::ReturnToHand(cost, _) if cost.predicate.tapped)
    }

    /// Every way to pay `components`, choosing one branch of each `AnyOf`,
    /// in printed order.
    pub(crate) fn alternatives(components: Vec<Self>) -> Vec<Vec<Self>> {
        let mut branches = vec![Vec::new()];
        for component in components {
            if let Self::AnyOf(choices) = component {
                let options: Vec<Vec<Self>> =
                    choices.into_iter().flat_map(Self::alternatives).collect();
                branches = branches
                    .iter()
                    .flat_map(|prefix| {
                        options
                            .iter()
                            .map(move |choice| prefix.iter().chain(choice).cloned().collect())
                    })
                    .collect();
            } else {
                for branch in &mut branches {
                    branch.push(component.clone());
                }
            }
        }
        branches
    }

    /// `resolving` with the printed sacrifice or return part credited to `toward`.
    pub fn resolving_toward(cost: &PaymentCost, toward: Toward) -> Vec<Self> {
        Self::resolving(cost)
            .into_iter()
            .map(|component| match component {
                Self::ReturnToHand(cost, Toward::Printed) => Self::ReturnToHand(cost, toward),
                Self::Sacrifice(cost, Toward::Printed) => Self::Sacrifice(cost, toward),
                other => other,
            })
            .collect()
    }

    /// What a resolving effect's `cost` owes as its payment decision is
    /// made: the one place a definition's `PaymentCost` becomes components.
    /// A waterbend cost is its generic mana, all of which taps may pay.
    pub fn resolving(cost: &PaymentCost) -> Vec<Self> {
        Self::from_cost(cost, None)
    }

    pub(super) fn for_cast(cost: &PaymentCost, x: u8) -> Vec<Self> {
        Self::from_cost(cost, Some(x))
    }

    fn from_cost(cost: &PaymentCost, cast_x: Option<u8>) -> Vec<Self> {
        match cost {
            PaymentCost::Mana(cost) => vec![Self::mana(cost.clone())],
            // A spell's {X} is fixed and its help computed with the cast
            // (`Game::cast_waterbend_generic`).
            PaymentCost::Waterbend { generic, x } => vec![Self::Mana {
                cost: ManaCost {
                    x: *x,
                    ..ManaCost::default().with_generic(*generic)
                },
                help: Help {
                    waterbend: *generic,
                    ..Help::default()
                },
            }],
            // CR 601.2b, f: the cast's announced X fixes the life owed.
            PaymentCost::LifeValue(value) if matches!(**value, EffectValue::X) => cast_x
                .filter(|&x| x != 0)
                .map(|x| Self::Life(u32::from(x)))
                .into_iter()
                .collect(),
            // Other values are read when the resolving ability starts paying.
            PaymentCost::LifeValue(_) => Vec::new(),
            PaymentCost::GetCounters { kind, count } => vec![Self::GetCounters(*kind, *count)],
            PaymentCost::Discard => vec![Self::Discard],
            PaymentCost::DiscardAtRandom => vec![Self::DiscardAtRandom],
            PaymentCost::DiscardHand => vec![Self::DiscardHand],
            PaymentCost::DiscardMatching(predicate) => {
                vec![Self::DiscardMatching(predicate.clone())]
            }
            PaymentCost::Forage => vec![Self::Forage { exiled: 0 }],
            PaymentCost::ExileFromGraveyard { predicate, count } if *count > 0 => {
                vec![Self::ExileFromGraveyard {
                    predicate: predicate.clone(),
                    remaining: *count,
                }]
            }
            PaymentCost::ExileFromGraveyard { .. } => Vec::new(),
            PaymentCost::ExileFromGraveyardSymbols {
                predicate,
                color,
                min_symbols,
            } => vec![Self::ExileFromGraveyardSymbols {
                predicate: predicate.clone(),
                color: *color,
                min_symbols: *min_symbols,
                symbols: 0,
            }],
            PaymentCost::AnyOf(parts) => {
                vec![Self::AnyOf(
                    parts
                        .iter()
                        .map(|part| Self::from_cost(part, cast_x))
                        .collect(),
                )]
            }
            PaymentCost::Sacrifice(cost) => vec![Self::Sacrifice(cost.clone(), Toward::Printed)],
            PaymentCost::ReturnToHand(cost) => {
                vec![Self::ReturnToHand(cost.clone(), Toward::Printed)]
            }
            PaymentCost::Exile { what } => vec![Self::Exile { what: what.clone() }],
            PaymentCost::RemoveCounters { from, kind, count } if *count > 0 => {
                vec![Self::RemoveCounters {
                    from: from.clone(),
                    kind: *kind,
                    remaining: *count,
                    choosing_from: None,
                    eligible: Vec::new(),
                }]
            }
            // Fixed to a count once X is announced (`with_announced_x`).
            PaymentCost::RemoveCounters { .. }
            | PaymentCost::RemoveCountersX { .. }
            | PaymentCost::SacrificeX(_)
            | PaymentCost::SacrificeManaValueX(_)
            | PaymentCost::TapX(_)
            | PaymentCost::ExileFromGraveyardX { .. }
            | PaymentCost::DiscardX => Vec::new(),
            PaymentCost::Reveal(predicate) => vec![Self::Reveal(Box::new(predicate.clone()))],
            PaymentCost::ExileFromHand(predicate) => {
                vec![Self::ExileFromHand(predicate.clone())]
            }
            PaymentCost::Unattach(predicate) => vec![Self::Unattach(predicate.clone())],
            PaymentCost::Behold {
                predicate,
                count,
                exile,
            } if *count > 0 => vec![Self::Behold {
                predicate: Box::new(predicate.clone()),
                remaining: *count,
                exile: *exile,
                creature_type: None,
            }],
            PaymentCost::Behold { .. } => Vec::new(),
            PaymentCost::BlightX { .. } => cast_x
                .map(|x| Self::Blight(u16::from(x)))
                .into_iter()
                .collect(),
            PaymentCost::BeholdChosenType { predicate, count } => vec![Self::BeholdChosenType {
                predicate: Box::new(predicate.clone()),
                count: *count,
                scope: None,
            }],
            PaymentCost::Blight(count) => vec![Self::Blight(*count)],
            PaymentCost::Choose(clause) => vec![Self::Choose(clause.clone())],
            PaymentCost::Life(life) => vec![Self::Life(*life)],
            PaymentCost::Tap(cost, toward) => vec![Self::Tap(cost.clone(), *toward)],
            PaymentCost::TapPower { power, toward } if *power > 0 => vec![Self::TapPower {
                power: i64::from(*power),
                toward: *toward,
                selected: Vec::new(),
            }],
            PaymentCost::TapPower { .. } => Vec::new(),
            PaymentCost::AddCounters { kind, count } => vec![Self::AddCounters(*kind, *count)],
            // Only an activation pays loyalty, adjusted for its source
            // (`Game::cost_components`).
            PaymentCost::Loyalty(_) => Vec::new(),
            PaymentCost::Object {
                what: ObjectSelector::This,
                how,
            } => vec![Self::Source(*how)],
            // The grantor is an exact permanent only the activation knows
            // (`Game::cost_components` binds it); payability is checked
            // with the grant (`Game::can_tap_grantor`).
            PaymentCost::Object { .. } => Vec::new(),
            PaymentCost::All(parts) => {
                let components: Vec<_> = parts
                    .iter()
                    .flat_map(|part| Self::from_cost(part, cast_x))
                    .collect();
                if components.is_empty() {
                    vec![Self::mana(ManaCost::default())]
                } else {
                    components
                }
            }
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
    /// Holds the spell being cast, which its own delve cannot exile.
    #[serde(
        skip_serializing_if = "Option::is_none",
        serialize_with = "crate::state::game_object::exact"
    )]
    pub delve: Option<ObjectId>,
}

impl Help {
    /// Whether no tap, exile or other non-mana help may pay any part.
    pub(crate) fn is_empty(self) -> bool {
        self == Self::default()
    }

    /// Improvise and delve need a remaining generic pip. Convoke can also
    /// pay colored pips.
    pub(super) fn for_remaining_cost(mut self, cost: &ManaCost) -> Self {
        if cost.generic() == 0 {
            self.improvise = false;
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
    /// Whether mana abilities may still pay the cost (CR 601.2g-h).
    pub stage: CostStage,
}

impl CostPermissionContext {
    pub fn from_help(help: Help) -> Self {
        Self {
            help,
            waterbend: help.waterbend,
            reserved_tap: None,
            stage: CostStage::ManaAbilities,
        }
    }

    pub fn for_receipt(help: Help, cost: &ManaCost, receipt: &PaymentReceipt) -> Self {
        Self {
            help,
            waterbend: help.waterbend_left(cost, receipt),
            reserved_tap: None,
            stage: CostStage::ManaAbilities,
        }
    }

    pub fn with_reserved_tap(mut self, reserved_tap: Option<PermanentId>) -> Self {
        self.reserved_tap = reserved_tap;
        self
    }

    /// After a direct tap pays `payment`: a 601.2h payment, so mana
    /// abilities are done.
    pub fn after_tap(mut self, payment: TapPayment) -> Self {
        if payment.toward == Toward::Waterbend {
            self.waterbend = self.waterbend.saturating_sub(1);
        }
        self.after_cost_paid()
    }

    /// After a 601.2h payment (a direct tap or a delved card): mana
    /// abilities can no longer pay the rest.
    pub fn after_cost_paid(mut self) -> Self {
        self.stage = self.stage.max(CostStage::Costs);
        self
    }
}

/// What one direct tap pays of a mana cost. The receipt keeps the reason.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize)]
pub struct TapPayment {
    pub toward: Toward,
    #[serde(flatten)]
    pub pip: CostPip,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize)]
#[serde(untagged)]
pub enum CostPip {
    Fixed { color: Color },
    Hybrid { hybrid: [Color; 2] },
    Phyrexian { phyrexian: Color },
    PhyrexianAny {},
}

impl CostPip {
    pub(crate) fn remaining(self, cost: &ManaCost) -> ManaCost {
        match self {
            Self::Fixed { color } => cost.less_pip(color),
            Self::Hybrid { hybrid } => cost.less_hybrid_pip(hybrid),
            Self::Phyrexian { phyrexian } => cost.less_phyrexian_pip(Some(phyrexian)),
            Self::PhyrexianAny { .. } => cost.less_phyrexian_pip(None),
        }
    }

    fn hybrid_mode([a, b]: [Color; 2]) -> usize {
        let (a, b) = (a.min(b) as usize, a.max(b) as usize);
        b * (b + 1) / 2 + a
    }

    fn life_permission(self) -> u8 {
        match self {
            Self::Fixed { color } => color.bit(),
            Self::Hybrid { hybrid } => hybrid[0].bit() | hybrid[1].bit(),
            Self::Phyrexian { .. } | Self::PhyrexianAny {} => 0,
        }
    }

    pub(crate) fn symbol(self) -> String {
        match self {
            Self::Fixed {
                color: Color::Generic,
            } => "{1}".into(),
            Self::Fixed { color } => format!("{{{}}}", color.symbol()),
            Self::Hybrid { hybrid: [a, b] } => format!("{{{}/{}}}", a.symbol(), b.symbol()),
            Self::Phyrexian { phyrexian } => format!("{{{}/P}}", phyrexian.symbol()),
            Self::PhyrexianAny { .. } => "{P}".into(),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize)]
pub(crate) struct LifePayment {
    pub pip: CostPip,
}

impl LifePayment {
    pub const LIFE: u32 = 2;

    pub(super) fn candidates(cost: &ManaCost, colors: u8) -> impl Iterator<Item = Self> + '_ {
        let printed = Color::COLORS
            .into_iter()
            .filter(|&color| cost.phyrexian[color as usize] != 0)
            .map(|phyrexian| CostPip::Phyrexian { phyrexian });
        let fixed = Color::COLORS
            .into_iter()
            .filter(move |&color| colors & color.bit() != 0 && cost.cost[color as usize] != 0)
            .map(|color| CostPip::Fixed { color });
        let mut seen = 0u64;
        let hybrids = cost
            .hybrid
            .iter()
            .copied()
            .filter(move |&pair| {
                if colors & (pair[0].bit() | pair[1].bit()) == 0 {
                    return false;
                }
                let bit = 1u64 << CostPip::hybrid_mode(pair);
                let first = seen & bit == 0;
                seen |= bit;
                first
            })
            .map(|hybrid| CostPip::Hybrid { hybrid });
        printed
            .chain((cost.phyrexian_any != 0).then_some(CostPip::PhyrexianAny {}))
            .chain(fixed)
            .chain(hybrids)
            .map(|pip| Self { pip })
    }

    pub(crate) fn for_mode(cost: &ManaCost, mode: usize) -> Option<Self> {
        Self::candidates(cost, 0b1_1111).find(|payment| payment.mode() == mode)
    }

    pub(crate) fn available(cost: &ManaCost, colors: u8) -> bool {
        cost.has_phyrexian() || colors != 0 && Self::candidates(cost, colors).next().is_some()
    }

    pub(crate) fn mode(self) -> usize {
        match self.pip {
            CostPip::Phyrexian { phyrexian } => phyrexian as usize,
            CostPip::PhyrexianAny { .. } => 5,
            CostPip::Fixed { color } => 6 + color as usize,
            CostPip::Hybrid { hybrid } => 13 + CostPip::hybrid_mode(hybrid),
        }
    }

    pub(crate) fn action(self, player: PlayerId) -> Action {
        Action::ChooseMode {
            player,
            mode: self.mode(),
        }
    }

    pub(super) fn apply(self, owed: &mut Vec<CostComponent>) {
        let CostComponent::Mana { cost, .. } = &mut owed[0] else {
            unreachable!("life substitution requires an owed mana cost");
        };
        *cost = self.pip.remaining(cost);
        owed.push(if self.pip.life_permission() == 0 {
            CostComponent::Life(Self::LIFE)
        } else {
            CostComponent::LifeForMana(self.pip)
        });
    }
}

/// Deferred life and the alternative colors that can authorize each substitution.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, serde::Serialize)]
pub(crate) struct LifeCost {
    #[serde(rename = "life_cost")]
    pub(crate) amount: u32,
    /// Bit N requires at least one color in the WUBRG mask N.
    #[serde(
        rename = "life_permissions",
        skip_serializing_if = "crate::state::is_zero"
    )]
    permissions: u32,
}

impl From<u32> for LifeCost {
    fn from(amount: u32) -> Self {
        Self {
            amount,
            permissions: 0,
        }
    }
}

impl LifeCost {
    pub(super) fn permits(self, colors: u8) -> bool {
        let mut pending = self.permissions;
        while pending != 0 {
            let accepted = pending.trailing_zeros() as u8;
            if accepted & colors == 0 {
                return false;
            }
            pending &= pending - 1;
        }
        true
    }

    pub(super) fn substitute(self, payment: LifePayment) -> Self {
        let colors = payment.pip.life_permission();
        Self {
            amount: self.amount.saturating_add(LifePayment::LIFE),
            permissions: self.permissions | if colors == 0 { 0 } else { 1 << colors },
        }
    }

    pub(super) fn plus(self, other: Self) -> Self {
        Self {
            amount: self.amount.saturating_add(other.amount),
            permissions: self.permissions | other.permissions,
        }
    }

    fn owed(components: impl Iterator<Item = impl Borrow<CostComponent>>) -> Self {
        components.fold(Self::default(), |life, component| {
            match *component.borrow() {
                CostComponent::Life(amount) => life.plus(amount.into()),
                CostComponent::LifeForMana(pip) => life.substitute(LifePayment { pip }),
                _ => life,
            }
        })
    }
}

impl TapPayment {
    pub(crate) fn fixed(toward: Toward, color: Color) -> Self {
        Self {
            toward,
            pip: CostPip::Fixed { color },
        }
    }

    pub(crate) fn remaining(self, cost: &ManaCost) -> ManaCost {
        self.pip.remaining(cost)
    }

    /// The `ChooseMode` code naming this payment in a tap-pays choice, the
    /// same in every decision: 0-4 one {W}/{U}/{B}/{R}/{G} pip by convoke,
    /// 5 {1} by convoke, 6 {1} by improvise, 7 {1} of the waterbend part,
    /// then the unordered pair of colors for a hybrid pip by convoke.
    /// Only feasible payments are offered, so a choice's modes are sparse.
    pub fn mode(self) -> usize {
        let color = match self.pip {
            CostPip::Fixed { color } => color,
            CostPip::Hybrid { hybrid } => return 8 + CostPip::hybrid_mode(hybrid),
            CostPip::Phyrexian { phyrexian } => return 29 + phyrexian as usize,
            CostPip::PhyrexianAny { .. } => return 34,
        };
        match (self.toward, color) {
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
/// operation, the cost components still owed in the order they are paid, and
/// the receipt of what has been paid so far. The total cost is fixed when
/// `Game::cost_components` builds `owed`; payment reads `owed`, never the
/// definition again. There is one `Mana` component until the mana is
/// spent, and none after. What follows it is paid after the mana: graveyard
/// exiles are chosen then (CR 601.2h), the rest as the payment completes.
#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize)]
pub struct Payment<A = Box<EffectiveActivation>> {
    #[serde(bound(serialize = "A: Borrow<EffectiveActivation>"))]
    pub operation: Operation<A>,
    pub owed: Vec<CostComponent>,
    #[serde(skip_serializing_if = "PaymentReceipt::is_empty")]
    pub receipt: PaymentReceipt,
    #[serde(skip_serializing_if = "CostStage::mana_abilities_open")]
    pub stage: CostStage,
}

/// Legal direct taps from one announced mana decision. A rule-state write
/// drops the table. The pending announcement lives outside TrackedState,
/// so bind the table to its complete payment as well.
#[derive(Debug)]
pub(super) struct OfferedHelpTaps {
    player: PlayerId,
    payment: Payment,
    alternatives: Vec<(PermanentId, Vec<TapPayment>)>,
}

pub(super) type RetainedHelpTaps = std::sync::OnceLock<std::sync::Arc<OfferedHelpTaps>>;

/// Where a payment stands between CR 601.2g and 601.2h. Discards,
/// sacrifices and graveyard exiles are chosen as their components come up,
/// but the cards move only once mana abilities are done: together, as the
/// payment completes, or earlier when delve picks a card one of them puts
/// into the graveyard. A receipt alone can't tell the stages apart: a chosen
/// sacrifice is on it either way.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, serde::Serialize)]
pub enum CostStage {
    /// CR 601.2g: mana abilities may still be activated; chosen discards,
    /// sacrifices and graveyard exiles have not happened yet.
    #[default]
    ManaAbilities,
    /// CR 601.2h has begun: a convoke, improvise or waterbend tap or a
    /// delved card has paid part of the cost, so only fixed taps that
    /// commute with those payments remain (`PaymentModel::close_mana_abilities`).
    /// The chosen discards, sacrifices and graveyard exiles have not
    /// happened yet.
    Costs,
    /// The chosen discards, sacrifices and graveyard exiles have happened.
    ChosenCostsMade,
}

impl CostStage {
    /// Whether mana abilities may still be activated (CR 601.2g).
    pub(crate) fn mana_abilities_open(&self) -> bool {
        *self == Self::ManaAbilities
    }
}

/// What a payment owes in mana once its mana is spent. Its `purpose` is
/// never read for a spending decision: it owes nothing to spend.
static NO_MANA: ManaCost = ManaCost {
    purpose: SpendingContext::Resolving,
    cost: [0; 7],
    mana_value: 0,
    hybrid: Vec::new(),
    monocolored_hybrid: None,
    x: 0,
    phyrexian: [0; 5],
    phyrexian_any: 0,
};

impl<A> Payment<A> {
    /// The mana still owed and how it may be paid; nothing, with no help,
    /// once the mana is spent.
    fn mana_component(&self) -> (&ManaCost, Help) {
        self.owed
            .iter()
            .find_map(|component| match component {
                CostComponent::Mana { cost, help } => Some((cost, *help)),
                _ => None,
            })
            .unwrap_or((&NO_MANA, Help::default()))
    }

    /// Whether the mana is still to be spent.
    pub(super) fn owes_mana(&self) -> bool {
        self.owed
            .iter()
            .any(|component| matches!(component, CostComponent::Mana { .. }))
    }

    /// Whether every choice before the mana is made: the step is the mana.
    pub fn paying_mana(&self) -> bool {
        matches!(self.owed[0], CostComponent::Mana { .. })
    }

    /// The life this payment takes as it completes.
    pub fn life(&self) -> u32 {
        self.life_cost().amount
    }

    pub(super) fn life_cost(&self) -> LifeCost {
        LifeCost::owed(self.owed.iter())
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
        CostPermissionContext {
            stage: self.stage,
            ..CostPermissionContext::for_receipt(help, cost, &self.receipt)
        }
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

    /// The current multi-permanent sacrifice or return cost and how many
    /// more permanents it needs, including after the first selection.
    pub(crate) fn reserved_remaining(&self) -> Option<(How, usize)> {
        let (how, toward, count) = match self.owed.first()? {
            CostComponent::Sacrifice(cost, toward) => (How::Sacrificed, *toward, cost.count),
            CostComponent::ReturnToHand(cost, toward) => (How::Returned, *toward, cost.count),
            _ => return None,
        };
        (count + self.receipt.contributed(how, toward).count() > 1).then_some((how, count))
    }

    /// Owe `extra` mana as well (a sacrifice cost's "or pay" branch).
    pub(crate) fn owe_mana(&mut self, extra: &ManaCost) {
        let cost = self.mana_step().0;
        *cost = cost.plus(extra);
    }

    /// `object` paid one pip of the mana owed without mana: a pip of `color`,
    /// or {1} for `Color::Generic`.
    pub(crate) fn help_paid(&mut self, object: ObjectId, how: How, toward: Toward, color: Color) {
        self.begin_costs();
        let (cost, _, receipt) = self.mana_step();
        pay_pip_with(cost, receipt, object, how, toward, color);
    }

    fn help_tap_paid(&mut self, object: ObjectId, paid: TapPayment) {
        self.begin_costs();
        let (cost, _, receipt) = self.mana_step();
        *cost = paid.remaining(cost);
        receipt.contribute(object, How::Tapped, paid.toward);
    }

    /// A convoke, improvise or waterbend tap or a delved card has paid
    /// part of the cost: CR 601.2g is over.
    pub(crate) fn begin_costs(&mut self) {
        self.stage = self.stage.max(CostStage::Costs);
    }
}

/// A printed graveyard-exile cost: `count` cards matching `predicate` from
/// the payer's graveyard, other than `excluded` (a source that moves for its
/// own cost), as `source` sees them.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct GraveyardExile {
    pub predicate: Box<CardPredicate>,
    pub count: u8,
    pub source: Option<ObjectId>,
    pub excluded: Option<ObjectId>,
}

/// A return chosen after mana abilities, which may tap the permanent first.
#[derive(Clone)]
pub(super) struct TappedReturn {
    pub(super) source: Option<ObjectId>,
    pub(super) cost: Box<SacrificeCost>,
}

impl TappedReturn {
    pub(super) fn owed(components: &[CostComponent], source: Option<ObjectId>) -> Option<Self> {
        components.iter().find_map(|component| match component {
            CostComponent::ReturnToHand(cost, _) if cost.predicate.tapped => Some(Self {
                source,
                cost: Box::new(cost.clone()),
            }),
            _ => None,
        })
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
    /// An entry replacement asking this payment before its event commits.
    #[serde(skip_serializing_if = "Option::is_none")]
    #[serde(serialize_with = "crate::state::game_object::exact")]
    pub entry: Option<ObjectId>,
    pub if_paid: Vec<Effect>,
    pub if_declined: Vec<Effect>,
    /// The once-each-turn ability key paying
    /// spends ("Do this only once each turn").
    #[serde(skip_serializing_if = "Option::is_none")]
    pub spends: Option<crate::state::ability::AbilityKey>,
    /// The spell or ability declining counters ("counter it unless that
    /// player pays"): ward answers both.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub counters_on_decline: Option<Target>,
    /// A spell countered on decline goes to exile instead of its owner's
    /// graveyard (Syncopate).
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub exiles_countered: bool,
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
            entry: None,
            if_paid,
            if_declined,
            spends: None,
            counters_on_decline: None,
            exiles_countered: false,
        }
    }

    pub(super) fn tail_life(&self) -> u32 {
        self.tail_life_cost().amount
    }

    pub(super) fn tail_life_cost(&self) -> LifeCost {
        LifeCost::owed(self.owed.iter().skip(1))
    }

    pub(crate) fn decision(self) -> Decision {
        if matches!(self.current(), Some(CostComponent::Behold { .. })) {
            Decision::Behold(self)
        } else {
            Decision::Payment(self)
        }
    }

    /// CR 702.94a: the miracle cost, when this optional step owes nothing and
    /// accepting it reveals a card just drawn so it may be cast for that cost.
    pub(crate) fn miracle_cost(&self) -> Option<&ManaCost> {
        self.if_paid.iter().find_map(|effect| {
            let Effect::WhenYouDo {
                program: Program::Effects(effects),
                ..
            } = effect
            else {
                return None;
            };
            match effects.as_slice() {
                [Effect::MayCast(window)] => match &window.cost {
                    PlayCost::Miracle(cost) => Some(cost),
                    _ => None,
                },
                _ => None,
            }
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

    /// Whether mana abilities may still pay: a waterbend tap already made
    /// is a 601.2h payment (CR 608.2g), which closes them.
    pub(crate) fn mana_abilities_open(&self) -> bool {
        self.receipt
            .contributed(How::Tapped, Toward::Waterbend)
            .next()
            .is_none()
    }

    /// The permission bundle for the mana `cost` still owes.
    pub(crate) fn mana_permissions(&self, help: Help, cost: &ManaCost) -> CostPermissionContext {
        CostPermissionContext {
            stage: if self.mana_abilities_open() {
                CostStage::ManaAbilities
            } else {
                CostStage::Costs
            },
            ..CostPermissionContext::for_receipt(help, cost, &self.receipt)
        }
    }
}

impl Game {
    /// Creatures `player` controls that can take `-1/-1` counters (CR 701.68b).
    fn blight_candidates(&self, player: PlayerId) -> impl Iterator<Item = ObjectId> + '_ {
        self.iter_battlefield_permanents(player)
            .filter(|&id| self.characteristics(id).is_creature())
            // CR 118.3: a creature that can't receive the counters can't pay.
            .filter(|&id| self.can_have_counters_put_on(id))
            .filter_map(|id| self.permanent_object(id))
    }

    /// The creature types `player` can behold `count` objects of (CR 205.3m,
    /// 701.4a), in vocabulary order. One pass over the candidates.
    fn behold_types(
        &self,
        player: PlayerId,
        source: Option<ObjectId>,
        predicate: &CardPredicate,
        count: u8,
        receipt: &PaymentReceipt,
    ) -> Cow<'static, [&'static str]> {
        let mut every_type = 0usize;
        let mut listed: BTreeMap<&str, usize> = BTreeMap::new();
        for object in self
            .behold_candidates(player, source, predicate)
            .filter(|object| !receipt.paid_as(How::Beheld).any(|paid| paid == *object))
        {
            let view = self
                .state
                .permanent_of(object)
                .map(|id| self.characteristics(id));
            let (all, subtypes) = match &view {
                Some(view) => (view.has_all_creature_types(), view.subtypes.as_slice()),
                None => {
                    let card = &self.state[object];
                    (card.has_all_creature_types(), card.subtypes.as_slice())
                }
            };
            if all {
                every_type += 1;
                // Every type is payable: the menu is the whole vocabulary.
                if every_type >= usize::from(count) {
                    return Cow::Borrowed(creature_type_names());
                }
            } else {
                for name in subtypes.iter().filter_map(|name| canonical_subtype(name)) {
                    *listed.entry(name).or_default() += 1;
                }
            }
        }
        creature_type_names()
            .iter()
            .copied()
            .filter(|name| every_type + listed.get(name).unwrap_or(&0) >= usize::from(count))
            .collect()
    }

    /// The payable types of the pending "choose a creature type and behold"
    /// cost and the span of them on offer. Types are grouped as card names
    /// are, so one prompt never exceeds `NAME_BRANCHING` options.
    fn behold_type_scope(&self) -> Option<(Cow<'static, [&'static str]>, NameScope)> {
        let (player, payment, component) = self.paying()?;
        let CostComponent::BeholdChosenType {
            predicate,
            count,
            scope,
        } = component
        else {
            return None;
        };
        let source = self.payment_source_object(&payment.operation);
        let types = self.behold_types(player, source, predicate, *count, &payment.receipt);
        let scope = scope.unwrap_or(NameScope {
            start: 0,
            end: types.len(),
            filter: crate::state::card::NameFilter::Any,
        });
        Some((types, scope))
    }

    pub(crate) fn behold_type_option_count(&self) -> usize {
        self.behold_type_scope()
            .map_or(0, |(_, scope)| scope.option_count())
    }

    /// Option `mode` of the pending creature-type choice.
    pub(crate) fn behold_type_option(&self, mode: usize) -> Option<BeholdTypeOption> {
        let (types, scope) = self.behold_type_scope()?;
        Some(match scope.option(mode)? {
            NameOption::Name(row) => BeholdTypeOption::Type(types[row]),
            NameOption::Group(group) => {
                BeholdTypeOption::Group(group, [types[group.start], types[group.end - 1]])
            }
        })
    }

    /// Narrow to a group of types, or fix the type and owe its beholds.
    pub(crate) fn choose_behold_type(
        &mut self,
        player: PlayerId,
        mode: usize,
    ) -> Result<(), AgentError> {
        let mut payment = self.pending_payment(player)?.clone();
        let option = self
            .behold_type_option(mode)
            .ok_or_else(|| AgentError("creature type choice out of range".into()))?;
        let CostComponent::BeholdChosenType {
            predicate,
            count,
            scope,
        } = &mut payment.owed[0]
        else {
            return Err(AgentError("no creature type choice is pending".into()));
        };
        match option {
            BeholdTypeOption::Group(group, _) => *scope = Some(group),
            BeholdTypeOption::Type(name) => {
                payment.owed[0] = CostComponent::Behold {
                    predicate: Box::new(CardPredicate {
                        subtype: Some(name.to_owned()),
                        ..(**predicate).clone()
                    }),
                    remaining: *count,
                    exile: false,
                    creature_type: Some(name.to_owned()),
                };
            }
        }
        self.advance_payment(player, payment)
    }

    pub(crate) fn behold_label(&self, object: ObjectId, exile: bool) -> String {
        let name = self.observed_object_name(object);
        if exile {
            format!("Exile {name} to behold")
        } else if self.state.zones.zone_of(object) == Some(ZoneType::Hand) {
            format!("Reveal {name} to behold")
        } else {
            format!("Behold {name}")
        }
    }

    pub(crate) fn cost_frame(&self, player: PlayerId, source: Option<ObjectId>) -> EffectFrame {
        let mut frame = EffectFrame::new(player, Vec::new());
        frame.bind_source(source, source);
        frame
    }

    fn behold_candidates<'a>(
        &'a self,
        player: PlayerId,
        source: Option<ObjectId>,
        predicate: &'a CardPredicate,
    ) -> impl Iterator<Item = ObjectId> + 'a {
        self.iter_battlefield_permanents(player)
            .filter_map(|id| self.permanent_object(id))
            .chain(
                self.state
                    .zones
                    .zone_objects(ZoneType::Hand, player)
                    .iter()
                    .copied(),
            )
            .filter(move |&object| {
                (Some(object) != source || self.state.zones.zone_of(object) != Some(ZoneType::Hand))
                    && self.object_matches_predicate(object, predicate, Asker::if_present(source))
            })
    }

    /// Candidates for a nonmana component, independent of whether the rest
    /// of the cost is payable. The receipt excludes reserved sacrifices.
    /// "Attached to this" (CR 301.5c): the permanent is attached to `source`.
    fn attached_to_source(&self, object: ObjectId, source: Option<ObjectId>) -> bool {
        source.is_some()
            && self
                .state
                .permanent_of(object)
                .and_then(|id| self.state.permanents[id].as_ref())
                .is_some_and(|permanent| permanent.attached_object() == source)
    }

    pub(crate) fn cost_objects(
        &self,
        player: PlayerId,
        source: Option<ObjectId>,
        frame: &EffectFrame,
        component: &CostComponent,
        receipt: &PaymentReceipt,
    ) -> Vec<ObjectId> {
        match component {
            CostComponent::Sacrifice(cost, toward) | CostComponent::ReturnToHand(cost, toward) => {
                let sneak = self.returns_unblocked_attacker(component, source);
                let how = component.object_cost_how();
                self.cost_candidates(player, how, &cost.predicate, Asker::Frame(frame))
                    .filter(|&id| !sneak || self.is_unblocked_attacker(id))
                    .filter(|&id| self.can_pay_toward(id, *toward))
                    .filter_map(|id| self.permanent_object(id))
                    .filter(|&object| {
                        !(cost.another && Some(object) == source)
                            && (!cost.attached_to_source || self.attached_to_source(object, source))
                            && !receipt
                                .paid_as(How::Sacrificed)
                                .chain(receipt.paid_as(How::Returned))
                                .any(|other| other == object)
                    })
                    .collect()
            }
            CostComponent::ExileFromHand(predicate) => {
                self.hand_exile_objects(player, source, predicate)
            }
            CostComponent::Unattach(predicate) => (0..self.state.permanents.len())
                .map(PermanentId)
                .filter(|&id| {
                    self.state.permanents[id]
                        .as_ref()
                        .is_some_and(|permanent| permanent.attached_object() == source)
                })
                .filter_map(|id| self.permanent_object(id))
                .filter(|&object| {
                    self.object_matches_predicate(object, predicate, Asker::if_present(source))
                })
                .collect(),
            CostComponent::Tap(cost, _) => {
                self.tap_cost_objects(player, source, cost, frame).collect()
            }
            CostComponent::RemoveCounters {
                from,
                kind,
                eligible,
                ..
            } => self
                .remove_counter_candidates(from, eligible, frame)
                .iter()
                .copied()
                .filter(|&object| self.removable_kinds(object, *kind).next().is_some())
                .collect(),
            CostComponent::Exile { what } => self.select(what, frame),
            CostComponent::ExileFromGraveyard { predicate, .. }
            | CostComponent::ExileFromGraveyardSymbols { predicate, .. } => self
                .graveyard_exile_matches(player, source, None, predicate)
                .collect(),
            CostComponent::Behold { predicate, .. } => self
                .behold_candidates(player, source, predicate)
                .filter(|object| {
                    !receipt
                        .paid_as(How::Beheld)
                        .chain(receipt.paid_as(How::Exiled))
                        .any(|paid| paid == *object)
                })
                .collect(),
            CostComponent::Blight(_) => self.blight_candidates(player).collect(),
            CostComponent::Choose(clause) => {
                self.select(&ObjectSelector::each((**clause).clone()), frame)
            }
            CostComponent::Discard => self.discard_candidates(player, source).collect(),
            CostComponent::DiscardMatching(predicate) | CostComponent::Reveal(predicate) => self
                .discard_candidates(player, source)
                .filter(|candidate| {
                    self.object_matches_predicate(*candidate, predicate, Asker::if_present(source))
                })
                .collect(),
            _ => Vec::new(),
        }
    }

    pub(crate) fn activation_costs_payable(
        &self,
        player: PlayerId,
        source: ObjectId,
        ability: &ActivatedAbilityDefinition,
    ) -> bool {
        self.activation_has_free_alternative(player, Some(source), ability)
            || self.nonmana_parts_payable(
                player,
                source,
                ability
                    .costs
                    .iter()
                    .filter(|cost| {
                        // Loyalty costs are checked together with the printed
                        // symbol, and {T} with the source's untapped state.
                        !matches!(
                            cost,
                            PaymentCost::Object {
                                what: ObjectSelector::This,
                                how: How::Tapped,
                            }
                        ) && (ability.loyalty_cost().is_none()
                            || !matches!(
                                cost,
                                PaymentCost::RemoveCounters {
                                    from: ObjectSelector::This,
                                    kind: Some(CounterKind::Loyalty),
                                    ..
                                }
                            ))
                    })
                    .flat_map(CostComponent::resolving),
                // A hand ability may discard its own card to a matching discard
                // cost unless another part of the cost already discards it.
                (ability.discards_source() || ability.source_leaves()).then_some(source),
            )
    }

    /// Whether `player` can pay every nonmana part `source` announces, before
    /// any of it is paid. Mana is priced and checked separately. `reserved`
    /// is the hand card the operation itself commits (the spell being cast,
    /// a cycled card), which no discard part may use.
    pub(crate) fn nonmana_parts_payable(
        &self,
        player: PlayerId,
        source: ObjectId,
        parts: impl IntoIterator<Item = impl Borrow<CostComponent>>,
        reserved: Option<ObjectId>,
    ) -> bool {
        let mut parts = parts
            .into_iter()
            .filter(|part| {
                let part = part.borrow();
                !matches!(part, CostComponent::Mana { .. }) && !part.is_tapped_return()
            })
            .peekable();
        if parts.peek().is_none() {
            return true;
        }
        let frame = self.cost_frame(player, Some(source));
        let receipt = PaymentReceipt::default();
        let mut sacrifices = Vec::new();
        let mut hand_exiles = Vec::new();
        let each = parts.all(|part| match part.borrow() {
            CostComponent::Discard => self.discard_candidates(player, reserved).next().is_some(),
            CostComponent::DiscardMatching(predicate) => {
                self.discard_candidates(player, reserved).any(|candidate| {
                    self.object_matches_predicate(
                        candidate,
                        predicate,
                        Asker::if_present(Some(source)),
                    )
                })
            }
            // Chosen after mana abilities, which can add cards: checked with
            // the mana (`graveyard_shortfall`).
            CostComponent::ExileFromGraveyard { .. } => true,
            part => {
                if let CostComponent::Sacrifice(cost, _) = part {
                    let asker = Asker::Frame(&frame);
                    let candidates: Vec<_> = self
                        .cost_candidates(player, How::Sacrificed, &cost.predicate, asker)
                        .collect();
                    sacrifices.extend(std::iter::repeat_n(candidates, cost.count));
                }
                if let CostComponent::ExileFromHand(predicate) = part {
                    hand_exiles.push(self.hand_exile_objects(player, Some(source), predicate));
                }
                self.can_pay_component(player, Some(source), &frame, part, &receipt)
            }
        });
        // CR 701.21a: a permanent is sacrificed once, so two sacrifice costs
        // need different permanents; likewise two exile-from-hand costs need
        // different cards (CR 118.3).
        each && (sacrifices.len() < 2 || every_slot_fills(&sacrifices))
            && (hand_exiles.len() < 2 || every_slot_fills(&hand_exiles))
    }

    /// Record one legal object payment and return whether this completes
    /// the component. Sacrifices and returns are reserved until the whole cost is paid.
    pub(crate) fn pay_cost_object(
        &mut self,
        player: PlayerId,
        component: &mut CostComponent,
        receipt: &mut PaymentReceipt,
        object: ObjectId,
        candidates: Vec<ObjectId>,
    ) -> bool {
        match component {
            CostComponent::Sacrifice(cost, toward) => {
                receipt.contribute(object, How::Sacrificed, *toward);
                cost.count -= 1;
                cost.count == 0
            }
            CostComponent::ReturnToHand(cost, toward) => {
                receipt.contribute(object, How::Returned, *toward);
                cost.count -= 1;
                cost.count == 0
            }
            CostComponent::Tap(cost, toward) => {
                // A resolving tap is made as each permanent is chosen; it is
                // not a {T} cost, so summoning sickness doesn't matter.
                let Some(permanent) = self.state.permanent_of(object) else {
                    return false;
                };
                self.tap_permanent(permanent, false);
                receipt.contribute(object, How::Tapped, *toward);
                cost.count -= 1;
                cost.count == 0
            }
            CostComponent::RemoveCounters {
                kind,
                remaining,
                choosing_from,
                eligible,
                ..
            } => {
                if eligible.is_empty() {
                    *eligible = candidates;
                }
                let kind = match *kind {
                    Some(kind) => kind,
                    None => {
                        let mut kinds = self.removable_kinds(object, None);
                        let first = kinds.next().expect("legal object has a removable counter");
                        if kinds.next().is_some() {
                            *choosing_from = Some(object);
                            return false;
                        }
                        first
                    }
                };
                self.remove_cost_counter(object, kind, remaining)
            }
            CostComponent::Exile { .. } => {
                let Some(exiled) = self
                    .latest_appearance(object)
                    .and_then(|appearance| self.move_appearance(appearance, ZoneType::Exile))
                else {
                    return false;
                };
                let paid = exiled
                    .departed
                    .map_or(exiled.arrival.id(), |prior| prior.id());
                receipt.contribute(paid, How::Exiled, Toward::Printed);
                true
            }
            CostComponent::ExileFromGraveyard { remaining, .. } => {
                let Some(exiled) = self
                    .latest_appearance(object)
                    .and_then(|appearance| self.move_appearance(appearance, ZoneType::Exile))
                else {
                    return false;
                };
                receipt.contribute(
                    exiled.arrival.into_id(),
                    How::Exiled,
                    Toward::GraveyardExile,
                );
                *remaining -= 1;
                *remaining == 0
            }
            CostComponent::Reveal(_) => {
                self.reveal_hand_cards(player, &[object]);
                true
            }
            CostComponent::Behold {
                remaining,
                exile,
                creature_type,
                ..
            } => {
                if let Some(name) = creature_type {
                    receipt.choose_creature_type(name);
                }
                if *exile {
                    let Some(exiled) = self
                        .latest_appearance(object)
                        .and_then(|appearance| self.move_appearance(appearance, ZoneType::Exile))
                    else {
                        return false;
                    };
                    receipt.contribute(exiled.arrival.id(), How::Exiled, Toward::LinkedExile);
                } else {
                    if self.state.zones.contains(object, ZoneType::Hand, player) {
                        self.reveal_hand_cards(player, &[object]);
                    }
                    receipt.contribute(object, How::Beheld, Toward::Printed);
                }
                *remaining -= 1;
                *remaining == 0
            }
            CostComponent::Blight(count) => {
                for _ in 0..*count {
                    receipt.contribute(object, How::Blighted, Toward::Printed);
                }
                true
            }
            CostComponent::Choose(_) => {
                receipt.contribute(object, How::Chosen, Toward::Printed);
                true
            }
            CostComponent::Unattach(_) => {
                self.unattach_as_cost(object, receipt);
                true
            }
            _ => unreachable!("not an object payment"),
        }
    }

    pub(crate) fn can_pay_component(
        &self,
        player: PlayerId,
        source: Option<ObjectId>,
        frame: &EffectFrame,
        component: &CostComponent,
        receipt: &PaymentReceipt,
    ) -> bool {
        match component {
            CostComponent::Mana { cost, help } => self.payable_with_help(
                player,
                &self.pooled_mana(player),
                cost,
                CostPermissionContext::from_help(*help),
            ),
            CostComponent::Life(life) => self.can_pay_life(player, *life),
            CostComponent::LifeForMana(pip) => {
                self.can_pay_life(player, LifePayment::LIFE)
                    && self.life_payment_colors(player) & pip.life_permission() != 0
            }
            CostComponent::GetCounters(..) => true,
            CostComponent::AnyOf(branches) => branches.iter().any(|branch| {
                branch
                    .iter()
                    .all(|cost| self.can_pay_component(player, source, frame, cost, receipt))
            }),
            CostComponent::Behold {
                predicate,
                remaining,
                ..
            } => {
                self.behold_candidates(player, source, predicate)
                    .filter(|object| !receipt.paid_as(How::Beheld).any(|paid| paid == *object))
                    .take(usize::from(*remaining))
                    .count()
                    >= usize::from(*remaining)
            }
            CostComponent::BeholdChosenType {
                predicate, count, ..
            } => !self
                .behold_types(player, source, predicate, *count, receipt)
                .is_empty(),
            CostComponent::Blight(_) => self.blight_candidates(player).next().is_some(),
            CostComponent::Choose(_) | CostComponent::Unattach(_) => !self
                .cost_objects(player, source, frame, component, receipt)
                .is_empty(),
            CostComponent::AddCounters(..) => source
                .and_then(|object| self.state.permanent_of(object))
                .is_none_or(|id| self.can_have_counters_put_on(id)),
            CostComponent::Sacrifice(cost, _) | CostComponent::ReturnToHand(cost, _) => {
                self.cost_objects(player, source, frame, component, receipt)
                    .len()
                    >= cost.count
            }
            CostComponent::Tap(cost, _) => {
                self.tap_cost_objects(player, source, cost, frame)
                    .take(cost.count)
                    .count()
                    == cost.count
            }
            CostComponent::RemoveCounters {
                from,
                kind,
                remaining,
                eligible,
                ..
            } => {
                self.remove_counter_candidates(from, eligible, frame)
                    .iter()
                    .flat_map(|&object| self.removable_counters(object, *kind))
                    .map(|(_, count)| u64::from(count.unsigned_abs()))
                    .sum::<u64>()
                    >= u64::from(*remaining)
            }
            CostComponent::ExileFromGraveyard { remaining, .. } => {
                self.cost_objects(player, source, frame, component, receipt)
                    .len()
                    >= usize::from(*remaining)
            }
            CostComponent::ExileFromGraveyardSymbols {
                color,
                min_symbols,
                symbols,
                ..
            } => {
                let available: u32 = self
                    .cost_objects(player, source, frame, component, receipt)
                    .into_iter()
                    .map(|object| self.graveyard_symbols(object, *color))
                    .sum();
                available + u32::from(*symbols) >= u32::from(*min_symbols)
            }
            CostComponent::DiscardAtRandom => {
                self.discard_candidates(player, None).next().is_some()
            }
            CostComponent::Discard
            | CostComponent::DiscardMatching(_)
            | CostComponent::Reveal(_)
            | CostComponent::ExileFromHand(_)
            | CostComponent::Exile { .. } => !self
                .cost_objects(player, source, frame, component, receipt)
                .is_empty(),
            _ => true,
        }
    }

    /// Whether `payment.player` can pay every remaining component after the
    /// front one (e.g. a composite ward's life component after its mana).
    pub(crate) fn can_pay_remaining_tail(
        &self,
        payment: &PaymentProgress,
        resolving: &EffectFrame,
    ) -> bool {
        let source = payment.entry.or_else(|| resolving.source_ref());
        let mut discards = 0usize;
        for component in payment.owed.get(1..).unwrap_or(&[]) {
            match component {
                CostComponent::Discard | CostComponent::DiscardMatching(_) => discards += 1,
                CostComponent::Mana { cost, .. } => {
                    if !self.can_pay_mana_cost(payment.player, cost) {
                        return false;
                    }
                }
                CostComponent::ExileFromGraveyard {
                    predicate,
                    remaining,
                } => {
                    let count = usize::from(*remaining);
                    if self
                        .graveyard_exile_matches(payment.player, source, None, predicate)
                        .take(count)
                        .count()
                        < count
                    {
                        return false;
                    }
                }
                _ => {}
            }
        }
        (matches!(payment.current(), Some(CostComponent::Mana { .. }))
            || self.can_pay_life(payment.player, payment.tail_life()))
            && (discards == 0 || self.discard_candidates(payment.player, None).count() >= discards)
    }

    /// The untapped permanent a resolving "tap this" payment taps. It is not
    /// a {T} cost, so summoning sickness does not bar it (CR 302.6).
    pub(crate) fn resolving_tap_source(
        &self,
        payment: &PaymentProgress,
        resolving: &EffectFrame,
    ) -> Option<PermanentId> {
        let source = payment.entry.or_else(|| resolving.source_ref())?;
        let permanent = self.state.permanent_of(source)?;
        self.state.permanents[permanent]
            .as_ref()
            .is_some_and(|permanent| !permanent.tapped)
            .then_some(permanent)
    }

    /// The source and frame a resolution payment pays from: an entry payment
    /// pays for the entering object, any other for the resolving frame.
    fn resolution_payment_frame<'a>(
        &self,
        payment: &PaymentProgress,
        resolving: &'a EffectFrame,
    ) -> (Option<ObjectId>, std::borrow::Cow<'a, EffectFrame>) {
        let source = payment.entry.or_else(|| resolving.source_ref());
        let frame = match payment.entry {
            Some(_) => std::borrow::Cow::Owned(self.cost_frame(payment.player, source)),
            None => std::borrow::Cow::Borrowed(resolving),
        };
        (source, frame)
    }

    /// The objects that can pay `payment`'s front object cost (sacrifice,
    /// exile, counter removal, behold), empty when the payment cannot finish.
    pub(crate) fn payment_object_choices(
        &self,
        payment: &PaymentProgress,
        resolving: &EffectFrame,
    ) -> Vec<ObjectId> {
        let Some(component) = payment.current() else {
            return Vec::new();
        };
        let (source, frame) = self.resolution_payment_frame(payment, resolving);
        if !self.can_pay_remaining_tail(payment, resolving)
            || !self.can_pay_component(payment.player, source, &frame, component, &payment.receipt)
        {
            return Vec::new();
        }
        self.cost_objects(payment.player, source, &frame, component, &payment.receipt)
    }

    /// Whether `payment` can finish after choosing `branch` of its front
    /// `AnyOf` cost.
    pub(crate) fn can_pay_payment_branch(
        &self,
        payment: &PaymentProgress,
        resolving: &EffectFrame,
        branch: &[CostComponent],
    ) -> bool {
        let (source, frame) = self.resolution_payment_frame(payment, resolving);
        self.can_pay_remaining_tail(payment, resolving)
            && branch.iter().all(|part| {
                self.can_pay_component(payment.player, source, &frame, part, &payment.receipt)
            })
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
            let life = match payment.owed.first() {
                Some(CostComponent::Life(life)) => *life,
                Some(CostComponent::LifeForMana(_)) => LifePayment::LIFE,
                _ => break,
            };
            payment.owed.remove(0);
            self.pay_life_cost(payment.player, life, &mut payment.receipt);
        }
        if payment.owed.is_empty() {
            self.finish_resolution_payment(payment, frame);
        } else {
            self.continue_resolution(frame, Some(payment.decision()));
        }
    }

    /// The cost of a resolution payment is paid: spend its once-each-turn
    /// option, then run the "if paid" branch before the rest of `frame`.
    /// The branch reads the objects this payment's printed cost took from `frame.spent`
    /// ("a copy of the blighted creature", CR 608.2c), beside the mana the
    /// resolving spell was cast with: mana spent now is not mana spent to
    /// cast it (CR 601.2h).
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
        let cost_events: Vec<_> = payment
            .receipt
            .paid_as(How::Sacrificed)
            .map(|target| ProposedEvent::Sacrifice { target })
            .chain(self.returned_permanent_moves(&payment.receipt))
            .chain(self.blight_counter_events(payment.player, &payment.receipt))
            .collect();
        if !payment.if_paid.is_empty() {
            // A permanent tapped only to help pay mana is not an object the
            // cost names.
            let named = payment.receipt.contributions().iter();
            for paid in named.filter(|paid| paid.toward == Toward::Printed) {
                frame.spent.contribute(paid.object, paid.how, paid.toward);
            }
        }
        frame.prepend_effects(payment.if_paid.into_iter());
        if cost_events.is_empty() {
            if !matches!(frame.completion, FrameCompletion::TurnFaceUp(_)) {
                self.record_public_resolution_payment(payment.player, &payment.receipt);
            }
            self.run_frame(frame);
        } else {
            self.run_frame(EffectFrame {
                batch: Some(self.event_batch(EventBinding::None, cost_events)),
                spent: payment.receipt,
                completion: FrameCompletion::ResolutionPayment(Box::new(frame)),
                ..EffectFrame::new(payment.player, Vec::new())
            });
        }
    }
}

impl Game {
    pub(super) fn sacrifice_payment_candidates<'a, A>(
        &'a self,
        player: PlayerId,
        payment: &'a Payment<A>,
        how: How,
        cost: &'a SacrificeCost,
        toward: Toward,
        selected: Option<PermanentId>,
    ) -> impl Iterator<Item = PermanentId> + 'a {
        let chosen: Vec<PermanentId> = payment
            .receipt
            .paid_as(How::Sacrificed)
            .chain(payment.receipt.paid_as(How::Returned))
            .filter_map(|object| self.state.permanent_of(object))
            .collect();
        let source = self.payment_source_object(&payment.operation);
        let sneak = payment
            .owed
            .first()
            .is_some_and(|component| self.returns_unblocked_attacker(component, source));
        let excluded = match payment.operation {
            Operation::Activation {
                source: ActivationSource::Permanent(id),
                ..
            } if cost.another => Some(id),
            Operation::Spell { object, cast, .. } if toward == Toward::BeamMeUp => {
                self.granted_beam_source(object, cast)
            }
            _ => None,
        };
        self.cost_candidates(player, how, &cost.predicate, Asker::if_present(source))
            .filter(move |&id| selected.is_none_or(|selected| id == selected))
            .filter(move |id| Some(*id) != excluded && !chosen.contains(id))
            .filter(move |&id| !sneak || self.is_unblocked_attacker(id))
            .filter(move |&id| self.can_pay_toward(id, toward))
    }

    /// A granted beam me up never returns the permanent that grants it
    /// ("can't be beamed up to cast a spell this way").
    pub(super) fn granted_beam_source(
        &self,
        spell: ObjectId,
        cast: super::game::CastChoices,
    ) -> Option<PermanentId> {
        let granted = self.cast_play_permission(spell, cast).is_some_and(|play| {
            play.terms().cost == crate::state::permission::PlayCost::GrantedBeamMeUp
        });
        match cast.route {
            Some(super::cast_permission::PlayRoute::Static { source, .. }) if granted => {
                self.state.permanent_of(source)
            }
            _ => None,
        }
    }

    /// CR 702.196b: a permanent that can't be beamed up can't be returned to
    /// pay a beam me up cost. Every other payment accepts it.
    pub(super) fn can_pay_toward(&self, permanent: PermanentId, toward: Toward) -> bool {
        toward != Toward::BeamMeUp || !self.has_restriction(permanent, Restriction::CantBeBeamedUp)
    }

    fn returns_unblocked_attacker(
        &self,
        component: &CostComponent,
        source: Option<ObjectId>,
    ) -> bool {
        match component {
            CostComponent::ReturnToHand(_, Toward::Ninjutsu) => true,
            CostComponent::ReturnToHand(_, Toward::Alternative) => {
                source.is_some_and(|spell| self.is_sneak_cast(spell))
            }
            _ => false,
        }
    }

    /// Whether the spell on the stack was cast with its sneak cost, not
    /// merely a spell that has sneak (CR 702.190a).
    fn is_sneak_cast(&self, spell: ObjectId) -> bool {
        self.spell_on_stack(spell).is_some_and(|on_stack| {
            on_stack
                .spent
                .was_cast_with(crate::state::permission::PlayKeyword::Sneak)
        })
    }

    /// The cards in hand the front component, an exile from hand, may take.
    pub(super) fn exile_payment_objects(
        &self,
        player: PlayerId,
        payment: &Payment,
    ) -> Vec<ObjectId> {
        let source = self.payment_source_object(&payment.operation);
        match payment.owed.first() {
            Some(CostComponent::ExileFromHand(predicate)) => {
                self.hand_exile_objects(player, source, predicate)
            }
            _ => Vec::new(),
        }
    }

    /// Cards in `player`'s hand matching `predicate`, never the spell the
    /// exile pays for.
    fn hand_exile_objects(
        &self,
        player: PlayerId,
        source: Option<ObjectId>,
        predicate: &CardPredicate,
    ) -> Vec<ObjectId> {
        self.state
            .zone_cards(ZoneType::Hand, player)
            .map(|card| self.state.object_of(card))
            .filter(|&other| {
                Some(other) != source
                    && self.object_matches_predicate(other, predicate, Asker::if_present(source))
            })
            .collect()
    }

    /// What `player` may choose to forage with for `payment`: a Food to
    /// sacrifice, or a graveyard card to exile while three can be. Once a
    /// card is chosen only cards are offered. A Food whose mana the rest of
    /// the cost needs is left out.
    pub(crate) fn forage_objects(&self, player: PlayerId, payment: &Payment) -> Vec<ObjectId> {
        let CostComponent::Forage { exiled, .. } = payment.owed[0] else {
            return Vec::new();
        };
        let mut objects = Vec::new();
        if exiled == 0 {
            objects.extend(
                self.sacrifice_payment_choices(
                    player,
                    payment,
                    How::Sacrificed,
                    &forage_food_cost(),
                    Toward::Forage,
                    None,
                )
                .filter_map(|id| self.permanent_object(id)),
            );
        }
        let Operation::Spell { object: spell, .. } = payment.operation else {
            unreachable!("forage pays for a spell")
        };
        let cards =
            self.graveyard_choices(self.graveyard_payers(player, spell), FORAGE_CARDS - exiled);
        if !cards.is_empty() && self.can_pay_with_mana_abilities(player, payment.mana().0, None) {
            objects.extend(cards);
        }
        objects
    }

    /// Graveyard cards to choose from, in definition order so
    /// interchangeable copies sit together; nothing unless `remaining` of
    /// them are there.
    fn graveyard_choices(&self, mut cards: Vec<ObjectId>, remaining: u8) -> Vec<ObjectId> {
        if cards.len() < usize::from(remaining) {
            return Vec::new();
        }
        cards.sort_unstable_by_key(|&id| (self.state[id].definition_id, id));
        cards
    }

    /// A card source committed to moving for its own cost cannot also pay
    /// the graveyard-exile cost (CR 601.2h, 602.2b).
    pub(super) fn graveyard_exile_matches<'a>(
        &'a self,
        player: PlayerId,
        source: Option<ObjectId>,
        excluded: Option<ObjectId>,
        predicate: &'a CardPredicate,
    ) -> impl Iterator<Item = ObjectId> + 'a {
        let asker = Asker::if_present(source);
        self.state
            .zone_cards(ZoneType::Graveyard, player)
            .map(|card| self.state.object_of(card))
            .filter(move |object| Some(*object) != excluded)
            .filter(move |object| self.object_matches_predicate(*object, predicate, asker))
    }

    fn graveyard_exile_cost<A: Borrow<EffectiveActivation>>(
        &self,
        operation: &Operation<A>,
        predicate: &CardPredicate,
        count: u8,
    ) -> GraveyardExile {
        let source = self.payment_source_object(operation);
        // A spell on the stack cannot pay its own exile cost (CR 601.2a).
        // A card activating in its graveyard can, unless another cost moves it.
        let excluded = match operation {
            Operation::Activation { ability, .. }
                if !ability.borrow().source_leaves() && !ability.borrow().discards_source() =>
            {
                None
            }
            _ => source,
        };
        GraveyardExile {
            count,
            predicate: Box::new(predicate.clone()),
            source,
            excluded,
        }
    }

    /// The exile cost when mana abilities must supply more matching cards
    /// (CR 601.2g–h). Once priced, the payment owns the obligation.
    pub(crate) fn graveyard_shortfall<A: Borrow<EffectiveActivation>>(
        &self,
        player: PlayerId,
        operation: &Operation<A>,
        owed: Option<&[CostComponent]>,
        arrivals: usize,
    ) -> Option<GraveyardExile> {
        let (predicate, count) = if let Some(owed) = owed {
            owed.iter().find_map(|component| match component {
                CostComponent::ExileFromGraveyard {
                    predicate,
                    remaining,
                } => Some((predicate, *remaining)),
                _ => None,
            })
        } else if let Operation::Activation { ability, .. } = operation {
            ability.borrow().costs.iter().find_map(|cost| match cost {
                PaymentCost::ExileFromGraveyard { predicate, count } if *count > 0 => {
                    Some((predicate, *count))
                }
                _ => None,
            })
        } else {
            None
        }?;
        // Each card a chosen discard or sacrifice is about to put there is
        // one more the cost may exile (CR 601.2h).
        let count = count.saturating_sub(u8::try_from(arrivals).unwrap_or(u8::MAX));
        let cost = self.graveyard_exile_cost(operation, predicate, count);
        (!self.graveyard_holds(player, &cost)).then_some(cost)
    }

    /// Whether `player`'s graveyard holds the cards `cost` exiles.
    pub(crate) fn graveyard_holds(&self, player: PlayerId, cost: &GraveyardExile) -> bool {
        self.graveyard_shortfall_count(player, cost) == 0
    }

    /// How many additional matching cards `player`'s graveyard still needs to
    /// satisfy `cost`.
    pub(crate) fn graveyard_shortfall_count(
        &self,
        player: PlayerId,
        cost: &GraveyardExile,
    ) -> usize {
        let count = usize::from(cost.count);
        let have = self
            .graveyard_exile_matches(player, cost.source, cost.excluded, &cost.predicate)
            .take(count)
            .count();
        count - have
    }

    /// What `player` may choose next for a pending graveyard-exile cost,
    /// once its mana is paid: the matching cards not already chosen.
    pub(crate) fn graveyard_exile_objects(
        &self,
        player: PlayerId,
        payment: &Payment,
    ) -> Vec<ObjectId> {
        let (predicate, remaining) = match &payment.owed[0] {
            CostComponent::ExileFromGraveyard {
                predicate,
                remaining,
            } => (predicate, *remaining),
            CostComponent::ExileFromGraveyardSymbols { predicate, .. } => (predicate, 0),
            _ => return Vec::new(),
        };
        let cost = self.graveyard_exile_cost(&payment.operation, predicate, remaining);
        let reserved = reserved_graveyard_exiles(&payment.receipt).collect::<Vec<_>>();
        // CR 601.2h: a card a chosen discard or sacrifice is about to put in
        // the graveyard is one more the cost may exile.
        let asker = Asker::if_present(cost.source);
        let arriving = self
            .graveyard_arrivals(player, payment)
            .into_iter()
            .filter(|object| Some(*object) != cost.excluded)
            .filter(|object| self.object_matches_predicate(*object, &cost.predicate, asker));
        let matches = self
            .graveyard_exile_matches(player, cost.source, cost.excluded, &cost.predicate)
            .filter(|card| !reserved.contains(card))
            .chain(arriving)
            .collect();
        self.graveyard_choices(matches, remaining)
    }

    /// Cards available for delve or forage, in graveyard order (CR 111.8).
    /// A priority probe excludes the spell itself before it moves to the stack
    /// (CR 601.2a). A pending payment also excludes cards already reserved for
    /// exile (CR 601.2h).
    pub(crate) fn graveyard_payers(&self, player: PlayerId, spell: ObjectId) -> Vec<ObjectId> {
        let reserved: Vec<ObjectId> = self
            .paying()
            .filter(|(_, payment, _)| payment.operation.spell() == Some(spell))
            .map(|(_, payment, _)| reserved_graveyard_exiles(&payment.receipt).collect())
            .unwrap_or_default();
        self.state
            .zone_cards(ZoneType::Graveyard, player)
            .map(|card| self.state.object_of(card))
            .filter(|object| *object != spell && !reserved.contains(object))
            .collect()
    }

    /// The cards `player` may discard, excluding a card the operation
    /// already commits to casting or discarding.
    pub(crate) fn discard_candidates(
        &self,
        player: PlayerId,
        excluded: Option<ObjectId>,
    ) -> impl Iterator<Item = ObjectId> + '_ {
        self.state
            .zone_cards(ZoneType::Hand, player)
            .map(|card| self.state.object_of(card))
            .filter(move |object| Some(*object) != excluded)
    }

    fn activation_discard_candidates<'a>(
        &'a self,
        player: PlayerId,
        source: ActivationSource,
        discards_source: bool,
        filter: &'a CardPredicate,
    ) -> impl Iterator<Item = ObjectId> + 'a {
        let (object, excluded) = match source {
            ActivationSource::Card(card) => {
                let object = self.state.object_of(card);
                (Some(object), discards_source.then_some(object))
            }
            ActivationSource::Permanent(id) => (self.permanent_object(id), None),
        };
        self.discard_candidates(player, excluded)
            .filter(move |candidate| {
                self.object_matches_predicate(*candidate, filter, Asker::if_present(object))
            })
    }

    /// The current discard component's legal choices, in hand order.
    pub(super) fn announced_discard_candidates(
        &self,
        player: PlayerId,
        payment: &Payment,
    ) -> Vec<ObjectId> {
        let chosen: Vec<_> = payment.receipt.paid_as(How::Discarded).collect();
        match &payment.operation {
            Operation::Spell { object, .. } => self
                .discard_candidates(player, Some(*object))
                .filter(|object| !chosen.contains(object))
                .collect(),
            Operation::Activation {
                source, ability, ..
            } => {
                let any = CardPredicate::default();
                let filter = match &payment.owed[0] {
                    CostComponent::DiscardMatching(predicate) => predicate.as_ref(),
                    _ => &any,
                };
                self.activation_discard_candidates(
                    player,
                    *source,
                    ability.discards_source(),
                    filter,
                )
                .filter(|object| !chosen.contains(object))
                .collect()
            }
        }
    }

    fn remove_counter_candidates<'a>(
        &self,
        from: &ObjectSelector,
        eligible: &'a [ObjectId],
        frame: &EffectFrame,
    ) -> Cow<'a, [ObjectId]> {
        if eligible.is_empty() {
            Cow::Owned(self.select(from, frame))
        } else {
            Cow::Borrowed(eligible)
        }
    }

    /// Only positive counts are stored, in CounterKind order.
    fn removable_counters(
        &self,
        object: ObjectId,
        kind: Option<CounterKind>,
    ) -> impl Iterator<Item = (CounterKind, i32)> + '_ {
        self.state
            .permanent_of(object)
            .and_then(|id| self.state.permanents[id].as_ref())
            .into_iter()
            .flat_map(|permanent| permanent.counters.iter())
            .filter(move |(present, _)| kind.is_none_or(|kind| kind == *present))
    }

    /// Pay one counter and report whether it completes this component.
    fn remove_cost_counter(
        &mut self,
        object: ObjectId,
        kind: CounterKind,
        remaining: &mut u16,
    ) -> bool {
        self.remove_counters_up_to(object, kind, 1);
        *remaining -= 1;
        *remaining == 0
    }

    /// Name the kind of counter to remove from the object just chosen for
    /// a counter-removal cost; `mode` is the kind's `CounterKind` index.
    pub(crate) fn remove_counter_kind_action(
        &mut self,
        player: PlayerId,
        mode: usize,
    ) -> Result<(), AgentError> {
        let mut payment = self.pending_payment(player)?.clone();
        let CostComponent::RemoveCounters {
            kind,
            remaining,
            choosing_from,
            ..
        } = &mut payment.owed[0]
        else {
            return Err(AgentError("no counter kind is being chosen".into()));
        };
        let object = choosing_from
            .take()
            .ok_or_else(|| AgentError("no counter kind is being chosen".into()))?;
        let kind = self
            .removable_kinds(object, *kind)
            .find(|kind| *kind as usize == mode)
            .ok_or_else(|| AgentError("that permanent has no counter of this kind".into()))?;
        self.pending_choice = None;
        if self.remove_cost_counter(object, kind, remaining) {
            payment.owed.remove(0);
        }
        self.advance_payment(player, payment)
    }

    /// The kinds of counter on `object` a removal of `kind` (any kind when
    /// `None`) may take, in `CounterKind` order.
    pub(crate) fn removable_kinds(
        &self,
        object: ObjectId,
        kind: Option<CounterKind>,
    ) -> impl Iterator<Item = CounterKind> + '_ {
        self.removable_counters(object, kind).map(|(kind, _)| kind)
    }

    /// Price a cast with the supplied targets, or with none for a preview.
    pub(crate) fn spell_cost_components(
        &self,
        player: PlayerId,
        object: ObjectId,
        cast: CastChoices,
        targets: &[Target],
    ) -> Vec<CostComponent> {
        let mut owed = Vec::new();
        // The selected branch's mana is priced with the spell's;
        // its life is paid as the payment completes.
        let (after_mana, chosen): (Vec<_>, Vec<_>) = self
            .spell_extra_costs(object, cast)
            .into_iter()
            .filter(|component| !matches!(component, CostComponent::Mana { .. }))
            .partition(|component| {
                matches!(
                    component,
                    CostComponent::Life(_)
                        | CostComponent::ExileFromGraveyard { .. }
                        | CostComponent::ExileFromGraveyardSymbols { .. }
                ) || component.is_tapped_return()
            });
        owed.extend(chosen);
        let cost = self
            .effective_spell_cost(player, object, cast, Some(targets))
            .unwrap_or_default();
        let help = self.spell_help(player, object, cast, &cost);
        owed.push(CostComponent::Mana { cost, help });
        owed.extend(after_mana);
        owed
    }

    /// The parts of `operation`'s total cost its payer chooses how to pay,
    /// in the order they are paid, ending with its mana. The total is fixed
    /// here, once announcement is over (CR 601.2f, 602.2b).
    pub(crate) fn cost_components(
        &self,
        player: PlayerId,
        operation: &Operation<impl Borrow<EffectiveActivation>>,
    ) -> Result<Vec<CostComponent>, AgentError> {
        match operation {
            Operation::Spell { object, cast, .. } => {
                let spell = self.announced_spell(*object)?;
                Ok(self.spell_cost_components(player, *object, *cast, &spell.answers.chosen))
            }
            Operation::Activation {
                source,
                ability,
                x,
                answers,
                ..
            } => {
                let targets = &answers.chosen;
                let mut owed = Vec::new();
                let ability = ability.borrow();
                if let Some((power, toward)) = ability.tap_power().filter(|(power, _)| *power > 0) {
                    owed.push(CostComponent::TapPower {
                        power: i64::from(power),
                        toward,
                        selected: Vec::new(),
                    });
                }
                if let Some((cost, toward)) = ability.chosen_tap() {
                    owed.push(CostComponent::Tap(cost, toward));
                }
                owed.extend(ability.costs.iter().filter_map(|cost| match cost {
                    PaymentCost::Discard => Some(CostComponent::Discard),
                    PaymentCost::DiscardMatching(predicate) => {
                        Some(CostComponent::DiscardMatching(predicate.clone()))
                    }
                    _ => None,
                }));
                if let Some(cost) = ability.sacrifice() {
                    owed.push(CostComponent::Sacrifice(cost.clone(), Toward::Printed));
                }
                let mut cost = if ability.mana_cost.x == 0 {
                    ability.mana_cost.clone()
                } else {
                    let x =
                        u8::try_from(*x).map_err(|_| AgentError("illegal value of X".into()))?;
                    ability.mana_cost.with_x(x)
                };
                let mut after_mana = Vec::new();
                for component in ability
                    .costs
                    .iter()
                    .filter(|cost| !ActivatedAbilityDefinition::pays_at_named_step(cost))
                    .flat_map(|cost| {
                        if ability.ninjutsu {
                            CostComponent::resolving_toward(cost, Toward::Ninjutsu)
                        } else {
                            CostComponent::resolving(cost)
                        }
                    })
                {
                    match component {
                        CostComponent::Mana { cost: extra, .. } => cost = cost.plus(&extra),
                        CostComponent::ExileFromGraveyard { .. }
                        | CostComponent::ExileFromGraveyardSymbols { .. }
                        | CostComponent::DiscardHand => after_mana.push(component),
                        component if component.is_tapped_return() => after_mana.push(component),
                        component => owed.push(component),
                    }
                }
                let source_object = self.payment_source_object(operation);
                let cost = self.price_activation_targets(
                    player,
                    source_object,
                    ability,
                    targets.iter().copied(),
                    cost,
                );
                let help = Help {
                    waterbend: if ability.waterbend { cost.generic() } else { 0 },
                    ..Default::default()
                };
                owed.push(CostComponent::Mana { cost, help });
                owed.extend(after_mana);
                if let Some(loyalty) = ability.loyalty_cost() {
                    owed.push(CostComponent::Loyalty(
                        loyalty.counter_change(*x)
                            + self.loyalty_cost_adjustment(player, *source, ability),
                    ));
                }
                let separate = |(kind, _): &(CounterKind, u16)| {
                    *kind != CounterKind::Loyalty || ability.loyalty_cost().is_none()
                };
                if let Some((kind, count)) = ability.remove_counters().filter(separate) {
                    owed.push(CostComponent::RemoveSourceCounters(kind, i32::from(count)));
                }
                if let Some(kind) = ability.remove_counters_x().filter(|_| *x > 0) {
                    owed.push(CostComponent::RemoveSourceCounters(kind, *x));
                }
                if let Some((kind, count)) = ability.add_counters().filter(separate) {
                    owed.push(CostComponent::AddCounters(kind, count));
                }
                if ability.life_cost() > 0 {
                    owed.push(CostComponent::Life(ability.life_cost()));
                }
                let grantor = || {
                    ability
                        .acquired
                        .and_then(|grant| grant.attachment)
                        .expect("grantor cost requires an attached ability grant")
                        .grantor
                };
                if ability.exiles_grantor() {
                    owed.push(CostComponent::ExileGrantor(grantor()));
                }
                if ability.taps_grantor() {
                    owed.push(CostComponent::TapGrantor(grantor()));
                }
                if ability.taps_source() {
                    owed.push(CostComponent::Source(How::Tapped));
                }
                // The source's own costs last, in one fixed order.
                for how in [
                    How::Exerted,
                    How::Sacrificed,
                    How::Exiled,
                    How::Returned,
                    How::Discarded,
                    How::LibraryBottom,
                ] {
                    if ability.pays_with(&ObjectSelector::This, how) {
                        owed.push(CostComponent::Source(how));
                    }
                }
                // "Pay {0} rather than pay the equip cost" (CR 118.9) is
                // the payer's first choice; either branch keeps the mana
                // step the payment completes through.
                if let Some(alternative) =
                    self.activation_alternative_cost(player, source_object, ability)
                {
                    owed = vec![
                        CostComponent::AnyOf(vec![owed, vec![CostComponent::mana(alternative)]]),
                        CostComponent::mana(ManaCost::default()),
                    ];
                }
                Ok(owed)
            }
        }
    }

    /// Announcement is over: fix the operation's cost and start paying it.
    pub(super) fn begin_payment(
        &mut self,
        player: PlayerId,
        operation: Operation,
    ) -> Result<(), AgentError> {
        self.begin_payment_pinning(player, operation, None)
    }

    /// Choose `object` to unattach from the source as the cost (CR 701.3d).
    /// It stays attached until `complete_announced_payment` pays it (CR
    /// 601.2h), so mana abilities it grants remain usable in CR 601.2g.
    fn unattach_as_cost(&mut self, object: ObjectId, receipt: &mut PaymentReceipt) {
        receipt.contribute(object, How::Unattached, Toward::Printed);
    }

    /// `begin_payment` for an activation whose Equipment to unattach was
    /// announced before targets (CR 601.2c-d, 602.2b): that cost is paid
    /// from the announcement, not asked for again.
    pub(super) fn begin_payment_pinning(
        &mut self,
        player: PlayerId,
        operation: Operation,
        unattached: Option<ObjectId>,
    ) -> Result<(), AgentError> {
        let mut owed = self.cost_components(player, &operation)?;
        let mut receipt = PaymentReceipt::default();
        if let Some(object) = unattached {
            let slot = owed
                .iter()
                .position(|component| matches!(component, CostComponent::Unattach(_)))
                .ok_or_else(|| AgentError("no unattach cost to pay".into()))?;
            owed.remove(slot);
            self.unattach_as_cost(object, &mut receipt);
        }
        // CR 702.180b: the creature chosen at announcement taps with the
        // other chosen costs, and is reserved from mana abilities until then.
        if let Operation::Spell { cast, .. } = &operation {
            if let Some(creature) = cast.harmonize.creature() {
                receipt.contribute(creature, How::Tapped, Toward::Harmonize);
            }
        }
        self.advance_payment(
            player,
            Payment {
                operation,
                owed,
                receipt,
                stage: CostStage::default(),
            },
        )
    }

    /// Offer the next owed component. The payment is over once its mana
    /// step owes no mana, whatever else could still be tapped: surplus or
    /// unusable mana stays in the pool for the priority that follows. While
    /// mana is owed and no source, mana-ability or help choice remains, pay
    /// it from the pool and finish. A waterbend cost always offers its taps
    /// beside paying with mana, until a plain one (no convoke, improvise or
    /// delve) owes no more waterbend: then, unless the player floats extra
    /// mana by hand, it pays the rest when it can. A remaining colored cost
    /// that needs a mana ability, such as sacrificing Treasure, stays open.
    pub(crate) fn advance_payment(
        &mut self,
        player: PlayerId,
        mut payment: Payment,
    ) -> Result<(), AgentError> {
        self.clear_staged_announced_actions();
        // The one router after the mana: with it spent, graveyard exiles are
        // chosen next, now that mana abilities are done (CR 601.2g), so they
        // can take cards a mana ability put there (CR 601.2h), and web-slinging
        // returns a creature the mana tapped; with nothing
        // left to choose, the payment completes.
        if !payment.owes_mana()
            && !payment.owed.first().is_some_and(|component| {
                matches!(
                    component,
                    CostComponent::ExileFromGraveyard { .. }
                        | CostComponent::ExileFromGraveyardSymbols { .. }
                ) || component.is_tapped_return()
            })
        {
            self.pending_choice = None;
            return self.complete_announced_payment(player, payment);
        }
        if let CostComponent::TapPower {
            power,
            ref selected,
            ..
        } = payment.owed[0]
        {
            if power <= 0
                && self
                    .crew_candidates(player, &payment, power, selected, None)
                    .is_empty()
            {
                self.finish_tap_power(&mut payment);
            }
        }
        let paying = payment.paying_mana();
        let awaiting = paying && self.awaiting_return_needs_tap(player, &payment);
        let paid = paying && payment.mana().0.mana_value == 0 && !awaiting;
        let chooses = !paying || payment.waterbends();
        let waterbent = paying
            && !awaiting
            && payment.waterbends()
            && !self.offers_life_for_mana(player, payment.mana().0)
            && !payment.help().keyworded()
            && payment.mana().1 == 0
            && !self.offers_extra_payment_taps(player)
            && self.can_pay_mana_cost(player, payment.mana().0);
        self.pending_choice = Some(PendingChoice::Pay {
            player,
            payment: Box::new(payment),
        });
        if paid || waterbent {
            return self.finish_mana_payment(player);
        }
        if !chooses {
            let actions = self.compute_announced_mana_actions(
                player,
                self.pending_payment(player)?,
                Some(&self.state.help_taps),
            );
            if matches!(actions.as_slice(), [Action::PayCost { .. }]) {
                return self.finish_mana_payment(player);
            }
            self.stage_announced_mana_actions(player, actions);
        }
        Ok(())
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

    /// Objects chosen and resources paid toward the innermost pending cost.
    /// While a decision is suspended it is the receipt of the innermost
    /// payment in that decision's caller chain; a spend choice adds the
    /// units it has already spent. Otherwise it is the announced payment's.
    pub(crate) fn pending_receipt(&self) -> Option<PaymentReceipt> {
        fn receipt_of(caller: ResolutionRef<'_>) -> Option<PaymentReceipt> {
            let ResolutionRef::Decision(decision) = caller else {
                return None;
            };
            match decision {
                Decision::Payment(PaymentProgress { receipt, .. })
                | Decision::Behold(PaymentProgress { receipt, .. }) => Some(receipt.clone()),
                Decision::ManaUpfront { activation, .. } => Some(activation.chosen.clone()),
                Decision::ManaSpend {
                    completion, spent, ..
                } => {
                    let mut receipt = match completion.as_ref() {
                        SpendCompletion::Announced(Payment { receipt, .. })
                        | SpendCompletion::Resolution(PaymentProgress { receipt, .. }) => {
                            receipt.clone()
                        }
                        SpendCompletion::Upfront(upfront) => match upfront.as_ref() {
                            Decision::ManaUpfront { activation, .. } => activation.chosen.clone(),
                            _ => return None,
                        },
                        SpendCompletion::Foretell(_) | SpendCompletion::Suspend(_) => return None,
                    };
                    receipt.record_mana(spent.mana().iter().cloned());
                    Some(receipt)
                }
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

    /// The untapped permanents `player` controls matching a tap cost, other
    /// than `source` when the cost says "another". Every tap-cost reader
    /// shares this filter.
    pub(crate) fn tap_cost_candidates<'a>(
        &'a self,
        player: PlayerId,
        cost: &'a TapCost,
        asker: Asker<'a>,
        source: Option<PermanentId>,
    ) -> impl Iterator<Item = PermanentId> + 'a {
        let excluded = source.filter(|_| cost.another);
        self.iter_battlefield_permanents(player).filter(move |&id| {
            Some(id) != excluded
                && self.state.permanents[id]
                    .as_ref()
                    .is_some_and(|permanent| !permanent.tapped)
                && self.permanent_matches_predicate(id, &cost.predicate, asker)
        })
    }

    fn tap_cost_objects<'a>(
        &'a self,
        player: PlayerId,
        source: Option<ObjectId>,
        cost: &'a TapCost,
        frame: &'a EffectFrame,
    ) -> impl Iterator<Item = ObjectId> + 'a {
        self.tap_cost_candidates(
            player,
            cost,
            Asker::Frame(frame),
            source.and_then(|object| self.state.permanent_of(object)),
        )
        .filter_map(|id| self.permanent_object(id))
    }

    /// The untapped permanents `player` controls that can pay a `Tap`
    /// component of `operation`. Station taps another creature than its
    /// source, whatever its power.
    pub(crate) fn tap_component_candidates<A>(
        &self,
        player: PlayerId,
        operation: &Operation<A>,
        cost: &TapCost,
        toward: Toward,
    ) -> Vec<PermanentId> {
        self.tap_component_candidate_iter(player, operation, cost, toward)
            .collect()
    }

    pub(crate) fn tap_component_candidate_iter<'a, A>(
        &'a self,
        player: PlayerId,
        operation: &Operation<A>,
        cost: &'a TapCost,
        toward: Toward,
    ) -> impl Iterator<Item = PermanentId> + 'a {
        let asker = Asker::if_present(self.payment_source_object(operation));
        let excluded_source = excluded_tap_source(operation, cost, toward);
        self.tap_cost_candidates(player, cost, asker, None)
            .filter(move |id| Some(*id) != excluded_source)
    }

    /// Whether `id` is one of `tap_component_candidate_iter`'s candidates,
    /// read from its own record.
    pub(crate) fn tap_component_accepts<A>(
        &self,
        player: PlayerId,
        operation: &Operation<A>,
        cost: &TapCost,
        toward: Toward,
        id: PermanentId,
    ) -> bool {
        let accepts = Some(id) != excluded_tap_source(operation, cost, toward)
            && self.state.permanents[id]
                .as_ref()
                .is_some_and(|permanent| permanent.controller == player && !permanent.tapped)
            && !self.is_phased_out(id)
            && self.permanent_matches_predicate(
                id,
                &cost.predicate,
                Asker::if_present(self.payment_source_object(operation)),
            );
        debug_assert_eq!(
            accepts,
            self.tap_component_candidate_iter(player, operation, cost, toward)
                .any(|candidate| candidate == id),
            "a chosen tap differs from the candidate scan"
        );
        accepts
    }

    /// Discard `objects` for a resolving payment, then return to `caller`.
    pub(crate) fn pay_resolution_discard(
        &mut self,
        player: PlayerId,
        objects: impl IntoIterator<Item = ObjectId>,
        caller: Box<SuspendedResolution>,
    ) -> Result<(), AgentError> {
        self.run_payment_frame(EffectFrame {
            batch: Some(self.discard_batch(
                EventBinding::ThisWay,
                DiscardCause::effect(&caller.frame),
                objects,
            )),
            completion: FrameCompletion::DiscardDuringResolution(caller),
            ..EffectFrame::new(player, Vec::new())
        })
    }

    /// Pay the component being paid with `object`. Crew and saddle reserve
    /// their taps as a set. A discard, sacrifice or graveyard exile is
    /// chosen now and made once mana abilities are done (`CostStage`).
    pub(crate) fn pay_with_object(
        &mut self,
        player: PlayerId,
        object: ObjectId,
    ) -> Result<(), AgentError> {
        let mut payment = self.pending_payment(player)?.clone();
        let permanent = self.state.permanent_of(object);
        match payment.owed[0].clone() {
            CostComponent::TapPower {
                power,
                toward,
                mut selected,
            } => {
                let contribution = permanent
                    .and_then(|id| {
                        self.crew_candidates(player, &payment, power, &selected, Some(id))
                            .pop()
                            .map(|(_, power)| power)
                    })
                    .ok_or_else(|| AgentError("creature cannot pay this tap cost".into()))?;
                selected.push(object);
                payment.owed[0] = CostComponent::TapPower {
                    power: power - contribution,
                    toward,
                    selected,
                };
            }
            CostComponent::Tap(cost, toward) => {
                let tapped = permanent
                    .filter(|&id| {
                        self.tap_component_accepts(player, &payment.operation, &cost, toward, id)
                    })
                    .ok_or_else(|| {
                        AgentError("tap cost must be an untapped permanent you control".into())
                    })?;
                if !self.activation_payment_possible(player, &payment, Some(tapped)) {
                    return Err(AgentError(
                        "tap cost selection cannot complete the activation".into(),
                    ));
                }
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
                }
            }
            CostComponent::Discard | CostComponent::DiscardMatching(_) => {
                if !self
                    .announced_discard_candidates(player, &payment)
                    .contains(&object)
                {
                    return Err(AgentError("card does not satisfy the discard cost".into()));
                }
                // Discarded with the other chosen costs once mana
                // abilities are done (CR 601.2g-h).
                payment
                    .receipt
                    .contribute(object, How::Discarded, Toward::Printed);
                payment.owed.remove(0);
            }
            component @ (CostComponent::Sacrifice(..)
            | CostComponent::ReturnToHand(..)
            | CostComponent::RemoveCounters {
                choosing_from: None,
                ..
            }
            | CostComponent::Exile { .. }
            | CostComponent::Behold { .. }
            | CostComponent::Blight(_)
            | CostComponent::Choose(_)
            | CostComponent::Unattach(_)
            | CostComponent::Reveal(_)) => {
                let mut candidates = Vec::new();
                let payable = match &component {
                    CostComponent::Sacrifice(cost, toward)
                    | CostComponent::ReturnToHand(cost, toward) => permanent.is_some_and(|id| {
                        let how = component.object_cost_how();
                        self.sacrifice_payment_choices(
                            player,
                            &payment,
                            how,
                            cost,
                            *toward,
                            Some(id),
                        )
                        .next()
                        .is_some()
                    }),
                    _ => {
                        candidates = self.announced_cost_objects(player, &payment, &component);
                        candidates.contains(&object)
                    }
                };
                if !payable {
                    return Err(AgentError("object cannot pay this cost".into()));
                }
                self.pending_choice = None;
                // CR 702.190b: the returned attacker's defender is the one
                // the sneak spell enters attacking; it leaves combat on return.
                let source = self.payment_source_object(&payment.operation);
                if let Some(spell) = source.filter(|_| {
                    matches!(
                        component,
                        CostComponent::ReturnToHand(_, Toward::Alternative)
                    ) && self.returns_unblocked_attacker(&component, source)
                }) {
                    let defender = self
                        .state
                        .permanent_of(object)
                        .and_then(|id| self.state.combat.as_ref()?.defender(id));
                    self.announced_spell_mut(spell)?.sneak_defender = defender;
                }
                if matches!(component, CostComponent::ReturnToHand(_, Toward::Ninjutsu)) {
                    // CR 702.49a: the ability puts its source onto the
                    // battlefield attacking the returned creature's defender.
                    let defender = self
                        .state
                        .permanent_of(object)
                        .and_then(|id| self.state.combat.as_ref()?.defender(id));
                    payment.receipt.attack_target_returned(defender);
                }
                // Like a sacrifice, a permanent chosen for exile leaves only
                // once mana abilities are done, so it may tap for this cost
                // first (CR 601.2g-h).
                if matches!(component, CostComponent::Exile { .. }) && permanent.is_some() {
                    payment
                        .receipt
                        .contribute(object, How::Exiled, Toward::Printed);
                    payment.owed.remove(0);
                } else if self.pay_cost_object(
                    player,
                    &mut payment.owed[0],
                    &mut payment.receipt,
                    object,
                    candidates,
                ) {
                    payment.owed.remove(0);
                }
            }
            CostComponent::ExileFromHand(_) => {
                if !self
                    .exile_payment_objects(player, &payment)
                    .contains(&object)
                {
                    return Err(AgentError(
                        "not a card this alternative cost can exile".into(),
                    ));
                }
                let pending = self.pending_choice.take();
                let Some(exiled) = self
                    .latest_appearance(object)
                    .and_then(|appearance| self.move_appearance(appearance, ZoneType::Exile))
                else {
                    self.pending_choice = pending;
                    return Err(AgentError("exile payment did not move the card".into()));
                };
                payment.receipt.contribute(
                    exiled.arrival.into_id(),
                    How::Exiled,
                    Toward::Alternative,
                );
                payment.owed.remove(0);
            }
            CostComponent::Forage { exiled } => {
                if !self.forage_objects(player, &payment).contains(&object) {
                    return Err(AgentError(
                        "not a Food or graveyard card to forage with".into(),
                    ));
                }
                if permanent.is_some() {
                    payment
                        .receipt
                        .contribute(object, How::Sacrificed, Toward::Forage);
                    payment.owed.remove(0);
                } else {
                    payment
                        .receipt
                        .contribute(object, How::Exiled, Toward::Forage);
                    if exiled + 1 < FORAGE_CARDS {
                        payment.owed[0] = CostComponent::Forage { exiled: exiled + 1 };
                    } else {
                        payment.owed.remove(0);
                    }
                }
            }
            CostComponent::ExileFromGraveyard {
                predicate,
                remaining,
            } => {
                if !self
                    .graveyard_exile_objects(player, &payment)
                    .contains(&object)
                {
                    return Err(AgentError(
                        "not a graveyard card this cost can exile".into(),
                    ));
                }
                if self.state.zones.zone_of(object) != Some(ZoneType::Graveyard) {
                    // A card a chosen discard or sacrifice puts there: those
                    // costs are paid first, then it is exiled.
                    self.pending_choice = None;
                    return self.pay_chosen_costs(player, payment, Some(object));
                }
                payment
                    .receipt
                    .contribute(object, How::Exiled, Toward::GraveyardExile);
                if remaining > 1 {
                    payment.owed[0] = CostComponent::ExileFromGraveyard {
                        predicate,
                        remaining: remaining - 1,
                    };
                } else {
                    payment.owed.remove(0);
                }
            }
            CostComponent::ExileFromGraveyardSymbols {
                predicate,
                color,
                min_symbols,
                symbols,
            } => {
                if !self
                    .graveyard_exile_objects(player, &payment)
                    .contains(&object)
                {
                    return Err(AgentError(
                        "not a graveyard card this cost can exile".into(),
                    ));
                }
                payment
                    .receipt
                    .contribute(object, How::Exiled, Toward::GraveyardExile);
                let gained =
                    u16::try_from(self.graveyard_symbols(object, color)).unwrap_or(u16::MAX);
                payment.owed[0] = CostComponent::ExileFromGraveyardSymbols {
                    predicate,
                    color,
                    min_symbols,
                    symbols: symbols.saturating_add(gained),
                };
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
                if self.state.zones.zone_of(object) != Some(ZoneType::Graveyard) {
                    // A card a chosen discard or sacrifice puts there: those
                    // costs are paid first, ending the mana abilities.
                    return self.pay_chosen_costs(player, payment, Some(object));
                }
                self.delve(&mut payment, object);
            }
            CostComponent::AnyOf(_) => {
                return Err(AgentError("choose the cost alternative first".into()));
            }
            CostComponent::BeholdChosenType { .. } => {
                return Err(AgentError("choose the creature type first".into()));
            }
            CostComponent::TapPays { .. } => {
                return Err(AgentError("choose what the tapped permanent pays".into()));
            }
            CostComponent::Life(_)
            | CostComponent::LifeForMana(_)
            | CostComponent::RemoveSourceCounters(..)
            | CostComponent::AddCounters(..)
            | CostComponent::GetCounters(..)
            | CostComponent::DiscardAtRandom
            | CostComponent::DiscardHand
            | CostComponent::Loyalty(_)
            | CostComponent::Source(_)
            | CostComponent::ExileGrantor(_)
            | CostComponent::TapGrantor(_) => {
                unreachable!("paid as the payment completes, after its mana")
            }
        }
        self.advance_payment(player, payment)
    }

    pub(crate) fn choose_announced_payment_branch(
        &mut self,
        player: PlayerId,
        mode: usize,
    ) -> Result<(), AgentError> {
        let mut payment = self.pending_payment(player)?.clone();
        let CostComponent::AnyOf(parts) = &payment.owed[0] else {
            return Err(AgentError("no payment alternative is pending".into()));
        };
        let source = self.payment_source_object(&payment.operation);
        let frame = self.cost_frame(player, source);
        let branch = parts
            .get(mode)
            .filter(|branch| {
                branch.iter().all(|cost| {
                    self.can_pay_component(player, source, &frame, cost, &payment.receipt)
                })
            })
            .cloned()
            .ok_or_else(|| AgentError("unpayable alternative".into()))?;
        payment.owed.remove(0);
        // The branch's parts before its mana are paid first, its mana joins
        // the mana step, and the parts after it (life, the source's own
        // costs) are paid as the payment completes.
        let split = branch
            .iter()
            .position(|component| matches!(component, CostComponent::Mana { .. }));
        let mut before = branch;
        let after = split.map_or_else(Vec::new, |index| before.split_off(index));
        let mana_step = payment
            .owed
            .iter()
            .position(|component| matches!(component, CostComponent::Mana { .. }))
            .expect("a payment has its mana component");
        let mut after = after.into_iter();
        if let Some(CostComponent::Mana { cost, .. }) = after.next() {
            payment.owe_mana(&cost);
        }
        payment.owed.splice(mana_step + 1..mana_step + 1, after);
        payment.owed.splice(0..0, before);
        self.advance_payment(player, payment)
    }

    /// Commit a completed tap selection or pay the mana still owed.
    pub(crate) fn pay_cost_action(&mut self, player: PlayerId) -> Result<(), AgentError> {
        let payment = self.pending_payment(player)?;
        match &payment.owed[0] {
            CostComponent::Mana { .. } => self.finish_mana_payment(player),
            CostComponent::TapPower { power, .. } => {
                if *power > 0 {
                    return Err(AgentError("more power is owed".into()));
                }
                let mut payment = payment.clone();
                self.finish_tap_power(&mut payment);
                self.advance_payment(player, payment)
            }
            CostComponent::ExileFromGraveyardSymbols {
                min_symbols,
                symbols,
                ..
            } => {
                if symbols < min_symbols {
                    return Err(AgentError("more mana symbols are owed".into()));
                }
                let mut payment = payment.clone();
                payment.owed.remove(0);
                self.advance_payment(player, payment)
            }
            _ => Err(AgentError("the current cost cannot be completed".into())),
        }
    }

    /// `color` mana symbols in the mana cost of the graveyard card `object`
    /// (CR 107.4e: hybrid symbols count for each of their colors).
    fn graveyard_symbols(&self, object: ObjectId, color: Color) -> u32 {
        match self.card_property(object, ObjectProperty::ManaSymbols(color)) {
            Some(PropertyValue::Number(symbols)) => u32::try_from(symbols).unwrap_or(0),
            _ => 0,
        }
    }

    fn finish_tap_power(&mut self, payment: &mut Payment) {
        let CostComponent::TapPower {
            toward, selected, ..
        } = payment.owed.remove(0)
        else {
            unreachable!("crew or saddle payment");
        };
        let tapped = selected
            .into_iter()
            .map(|object| {
                payment.receipt.contribute(object, How::Tapped, toward);
                self.state.permanent_of(object).expect("selected creature")
            })
            .collect();
        self.commit_cost_taps(tapped, Some(toward));
    }

    pub(super) fn commit_cost_taps(&mut self, tapped: Vec<PermanentId>, toward: Option<Toward>) {
        let firsts: Vec<bool> = tapped
            .iter()
            .map(|&permanent| !self.state.tapped_this_turn(permanent))
            .collect();
        for &permanent in &tapped {
            assert!(self.state.tap(permanent), "selected tap payer is untapped");
        }
        self.break_simultaneous_batch();
        // Every tap has happened before any observer sees the event.
        for (permanent, first_this_turn) in tapped.into_iter().zip(firsts) {
            self.emit(GameEvent::PermanentTapped {
                permanent,
                for_mana: false,
                toward,
                first_this_turn,
            });
        }
    }

    /// Pay the mana the pending payment still owes, then cast the spell or
    /// activate the ability.
    pub(super) fn finish_mana_payment(&mut self, player: PlayerId) -> Result<(), AgentError> {
        let payment = self.pending_payment(player)?;
        if !payment.paying_mana() {
            return Err(AgentError("no mana payment pending".into()));
        }
        if self.awaiting_return_needs_tap(player, payment) {
            return Err(AgentError("a tapped return payment is still owed".into()));
        }
        let cost = payment.mana().0.clone();
        // The solver reads the pending payment, so leave it installed until
        // production succeeds.
        self.produce_mana(player, &cost)?;
        // Commit the complete announced cost once, before sacrifice triggers
        // can observe a departing permanent or a spell reaches the stack.
        let Some(PendingChoice::Pay { payment, .. }) = self.pending_choice.take() else {
            unreachable!("automatic mana production does not replace the pending payment")
        };
        self.begin_mana_spend(
            player,
            cost,
            SpendCompletion::Announced(*payment),
            EffectFrame::new(player, Vec::new()),
        )
    }

    fn delve(&mut self, payment: &mut Payment, object: ObjectId) {
        if let Some(exiled) = self
            .latest_appearance(object)
            .and_then(|appearance| self.move_appearance(appearance, ZoneType::Exile))
        {
            payment.help_paid(
                exiled.arrival.into_id(),
                How::Exiled,
                Toward::Delve,
                Color::Generic,
            );
        }
    }

    /// End CR 601.2g: discard, sacrifice and exile what the payment chose,
    /// in one event (CR 601.2h), then delve `delve`'s card from where the
    /// event put it and continue paying.
    fn pay_chosen_costs(
        &mut self,
        player: PlayerId,
        mut payment: Payment,
        delve: Option<ObjectId>,
    ) -> Result<(), AgentError> {
        let events = self.chosen_card_events(player, &payment)?;
        self.commit_announced_taps(&payment)?;
        let batch = self.announced_cost_batch(&payment.receipt, events);
        payment.stage = CostStage::ChosenCostsMade;
        self.run_payment_frame(EffectFrame {
            batch: Some(batch),
            completion: FrameCompletion::CostStep {
                payment: Box::new(payment),
                delve,
            },
            ..EffectFrame::new(player, Vec::new())
        })
    }

    /// The chosen costs have happened: delve the card that was picked, if it
    /// is still a card in the graveyard, and offer what is owed next.
    pub(crate) fn resume_cost_step(
        &mut self,
        player: PlayerId,
        mut payment: Payment,
        delve: Option<ObjectId>,
    ) -> Result<(), AgentError> {
        let arrival = delve
            .and_then(|object| self.state.zones.successor(object))
            .filter(|object| {
                self.state.zones.is_latest(*object)
                    && self.state.zones.zone_of(*object) == Some(ZoneType::Graveyard)
            });
        if let Some(object) = arrival {
            if let Some(CostComponent::ExileFromGraveyard {
                predicate,
                remaining,
            }) = payment.owed.first().cloned()
            {
                // The chosen costs are already paid: exile the arrival now.
                if let Some(exiled) = self
                    .latest_appearance(object)
                    .and_then(|appearance| self.move_appearance(appearance, ZoneType::Exile))
                {
                    payment.receipt.contribute(
                        exiled.arrival.into_id(),
                        How::Exiled,
                        Toward::GraveyardExile,
                    );
                    if remaining > 1 {
                        payment.owed[0] = CostComponent::ExileFromGraveyard {
                            predicate,
                            remaining: remaining - 1,
                        };
                    } else {
                        payment.owed.remove(0);
                    }
                }
            } else {
                self.delve(&mut payment, object);
            }
        }
        self.advance_payment(player, payment)
    }

    /// The `-1/-1` counters a blight cost puts on its chosen creatures (one
    /// receipt entry per counter): a cost, not an effect (CR 614.16).
    fn blight_counter_events<'a>(
        &'a self,
        player: PlayerId,
        receipt: &'a PaymentReceipt,
    ) -> impl Iterator<Item = ProposedEvent> + 'a {
        let mut chosen: Vec<(ObjectId, i32)> = Vec::new();
        for object in receipt.paid_as(How::Blighted) {
            match chosen.iter_mut().find(|(other, _)| *other == object) {
                Some((_, delta)) => *delta += 1,
                None => chosen.push((object, 1)),
            }
        }
        chosen
            .into_iter()
            .map(move |(target, delta)| ProposedEvent::CounterChange {
                provenance: CounterProvenance::new(EventCause::Cost),
                target,
                kind: CounterKind::MinusOneMinusOne,
                delta,
                by: Some(player),
            })
    }

    fn returned_permanent_moves<'a>(
        &'a self,
        receipt: &'a PaymentReceipt,
    ) -> impl Iterator<Item = ProposedEvent> + 'a {
        receipt
            .paid_as(How::Returned)
            .filter(|object| self.state.permanent_of(*object).is_some())
            .map(|object| self.zone_move_proposal(object, ZoneType::Hand, Default::default()))
    }

    /// The chosen returns, discards and exiles the payment has not yet
    /// done (CR 601.2h); `announced_cost_batch` adds the chosen sacrifices.
    /// A chosen card that has left its zone since is no longer the object
    /// chosen (CR 400.7): the cost can't be paid.
    fn chosen_card_events(
        &self,
        player: PlayerId,
        payment: &Payment,
    ) -> Result<Vec<ProposedEvent>, AgentError> {
        if payment.stage == CostStage::ChosenCostsMade {
            return Ok(Vec::new());
        }
        let mut events: Vec<_> = self.returned_permanent_moves(&payment.receipt).collect();
        events.extend(self.blight_counter_events(player, &payment.receipt));
        events.extend(
            payment
                .receipt
                .contributed(How::Exiled, Toward::Printed)
                .filter(|object| self.state.permanent_of(*object).is_some())
                .map(|object| self.zone_move_proposal(object, ZoneType::Exile, Default::default())),
        );
        for object in payment.receipt.paid_as(How::Discarded) {
            if !self.state.zones.is_latest(object)
                || self.state.zones.zone_of(object) != Some(ZoneType::Hand)
            {
                return Err(AgentError(
                    "a card chosen for discard has left the hand".into(),
                ));
            }
            events.push(self.discard_proposal(object, DiscardCause::Cost(player)));
        }
        events.extend(self.reserved_exile_proposals(&payment.receipt)?);
        Ok(events)
    }

    /// Counted taps commit with the chosen costs, including when Delve
    /// brings that step forward to use a card about to enter the graveyard.
    fn commit_announced_taps(&mut self, payment: &Payment) -> Result<(), AgentError> {
        if payment.stage == CostStage::ChosenCostsMade {
            return Ok(());
        }
        let taps = payment
            .receipt
            .contributions()
            .iter()
            .filter(|paid| paid.how == How::Tapped && paid.toward.is_counted_tap())
            .map(|paid| {
                self.state
                    .permanent_of(paid.object)
                    .filter(|&permanent| !self.live_permanent(permanent).tapped)
                    .ok_or_else(|| {
                        AgentError("a permanent chosen for a tap cost is no longer untapped".into())
                    })
            })
            .collect::<Result<Vec<_>, _>>()?;
        self.commit_cost_taps(taps, None);
        Ok(())
    }

    /// Every choice is made and the mana is spent: pay what `owed` still
    /// holds (life and the source's own costs), make any remaining chosen
    /// costs, then cast the spell or put the ability on the stack with the
    /// receipt. Only `advance_payment` calls this.
    pub(crate) fn complete_announced_payment(
        &mut self,
        player: PlayerId,
        mut payment: Payment,
    ) -> Result<(), AgentError> {
        // Read before the source's own costs join the receipt.
        let mut chosen = self.chosen_card_events(player, &payment)?;
        if payment.owed.contains(&CostComponent::DiscardHand) {
            let rest: Vec<_> = self
                .discard_candidates(player, None)
                .filter(|&card| {
                    !payment
                        .receipt
                        .paid_as(How::Discarded)
                        .any(|paid| paid == card)
                })
                .collect();
            for card in rest {
                payment
                    .receipt
                    .contribute(card, How::Discarded, Toward::Printed);
                chosen.push(self.discard_proposal(card, DiscardCause::Cost(player)));
            }
        }
        self.commit_announced_taps(&payment)?;
        for object in payment.receipt.paid_as(How::Unattached).collect::<Vec<_>>() {
            if let Some(id) = self.state.permanent_of(object) {
                if let Some(permanent) = self.state.permanents[id].as_mut() {
                    permanent.attached_to = None;
                }
            }
        }
        let life = payment.life();
        self.pay_life_cost(player, life, &mut payment.receipt);
        let tap = payment.owes(&CostComponent::Source(How::Tapped));
        let mut frame = EffectFrame::new(player, Vec::new());
        frame.completion = match payment.operation {
            Operation::Spell { .. } => {
                frame.batch = Some(self.announced_cost_batch(&payment.receipt, chosen));
                FrameCompletion::Paid { player, payment }
            }
            Operation::Activation {
                source,
                ability_index,
                ability,
                copiable_ability,
                answers,
                x,
            } => {
                let cycling = ability.cycling;
                let exhaust = ability.restrictions.exhaust;
                if ability.equip {
                    super::turn::saturating_bump(
                        &mut self
                            .state
                            .record_player(player, PlayerHistoryFact::EquipActivations)
                            .equip_abilities_activated,
                        1,
                    );
                }
                let mut ability = match source {
                    ActivationSource::Permanent(permanent) => self.prepare_activated_ability(
                        player,
                        permanent,
                        ability_index,
                        *ability,
                        x,
                        tap,
                    )?,
                    ActivationSource::Card(card) => self.prepare_card_activated_ability(
                        player,
                        card,
                        ability_index,
                        *ability,
                        &payment.receipt,
                        x,
                    )?,
                };
                ability.copiable_ability = copiable_ability;
                ability.answers = answers;
                let source_object = ability.source_object;
                // The source's own sacrifice is on the receipt.
                let mut source_costs = Vec::new();
                for component in &payment.owed {
                    let event = match *component {
                        CostComponent::Loyalty(delta) => {
                            ability.loyalty_change = Some(delta);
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
                                How::Tapped | How::Sacrificed => continue,
                                How::Exerted => {
                                    self.exert_permanent(source_object, player);
                                    continue;
                                }
                                How::Discarded => {
                                    self.discard_proposal(source_object, DiscardCause::Cost(player))
                                }
                                How::Exiled => self.zone_move_proposal(
                                    source_object,
                                    ZoneType::Exile,
                                    Default::default(),
                                ),
                                How::Beheld | How::Blighted | How::Chosen | How::Unattached => {
                                    unreachable!("not a source cost")
                                }
                                How::Returned => self.zone_move_proposal(
                                    source_object,
                                    ZoneType::Hand,
                                    Default::default(),
                                ),
                                How::LibraryBottom => self.zone_move_proposal(
                                    source_object,
                                    ZoneType::Library,
                                    ZoneEntry {
                                        library_end: Some(LibraryEnd::Bottom),
                                        ..Default::default()
                                    },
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
                frame.batch = Some(self.announced_cost_batch(
                    &payment.receipt,
                    chosen.into_iter().chain(source_costs),
                ));
                ability.paid = payment.receipt;
                FrameCompletion::Activated {
                    ability,
                    cycling,
                    exhaust,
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

    /// The graveyard cards a graveyard-exile cost or forage reserved, as
    /// moves to exile. A card that has left its graveyard since is no longer
    /// the object chosen (CR 400.7), so the cost can no longer be paid and
    /// the payment fails.
    fn reserved_exile_proposals(
        &self,
        receipt: &PaymentReceipt,
    ) -> Result<Vec<ProposedEvent>, AgentError> {
        reserved_graveyard_exiles(receipt)
            .map(|object| {
                if self.state.zones.is_latest(object)
                    && self.state.zones.zone_of(object) == Some(ZoneType::Graveyard)
                {
                    Ok(self.zone_move_proposal(object, ZoneType::Exile, Default::default()))
                } else {
                    Err(AgentError(
                        "a card chosen for exile has left the graveyard".into(),
                    ))
                }
            })
            .collect()
    }

    /// Sacrifices and the other cost events of a completing announced
    /// payment, as one event (CR 601.2h, 602.2b).
    fn announced_cost_batch(
        &self,
        receipt: &PaymentReceipt,
        source_costs: impl IntoIterator<Item = ProposedEvent>,
    ) -> EventBatch {
        let sacrifices = receipt
            .paid_as(How::Sacrificed)
            .filter(|object| self.state.permanent_of(*object).is_some())
            .map(|target| ProposedEvent::Sacrifice { target });
        self.event_batch(EventBinding::None, sacrifices.chain(source_costs))
    }

    /// Legal physical taps for crew, saddle or teamwork, in battlefield order.
    /// Execution checks only the selected creature's completion.
    pub(crate) fn crew_candidates(
        &self,
        player: PlayerId,
        payment: &Payment,
        owed: i64,
        selected: &[ObjectId],
        only: Option<PermanentId>,
    ) -> Vec<(PermanentId, i64)> {
        // A permanent's ability cannot tap its own source; a spell's
        // teamwork (CR 702.194a) has none.
        let source = match payment.operation {
            Operation::Activation {
                source: ActivationSource::Permanent(source),
                ..
            } => Some(source),
            _ => None,
        };
        let teamwork = source.is_none() && payment.owes_mana();
        let toward = match payment.owed.first() {
            Some(CostComponent::TapPower { toward, .. }) => *toward,
            _ => Toward::Teamwork,
        };
        let mut available = 0;
        let mut candidates: Vec<_> = self
            .untapped_creature_powers(player, source, toward)
            .filter(|(id, _)| !selected.contains(&self.live_permanent(*id).object))
            .inspect(|(_, power)| available += (*power).max(0))
            .filter(|(id, _)| only.is_none_or(|chosen| chosen == *id))
            .collect();
        candidates.retain(|(_, power)| available + (*power).min(0) >= owed);
        if teamwork {
            self.retain_payable_teamwork_taps(player, payment, owed, selected, &mut candidates);
        }
        candidates
    }

    pub(super) fn untapped_creature_powers(
        &self,
        player: PlayerId,
        source: Option<PermanentId>,
        toward: Toward,
    ) -> impl Iterator<Item = (PermanentId, i64)> + '_ {
        self.iter_battlefield_permanents(player)
            .filter_map(move |id| {
                let permanent = self.state.permanents[id].as_ref()?;
                if Some(id) == source || permanent.tapped {
                    return None;
                }
                let view = self.characteristics(id);
                view.is_creature()
                    .then(|| (id, self.crew_saddle_contribution(id, &view, toward)))
            })
    }

    pub(crate) fn crew_power_available(
        &self,
        player: PlayerId,
        source: PermanentId,
        toward: Toward,
    ) -> i64 {
        self.untapped_creature_powers(player, Some(source), toward)
            .map(|(_, power)| power.max(0))
            .sum()
    }

    /// Untapped artifacts/creatures `player` controls, as the layers see
    /// them — the permanents that can each pay {1} of a waterbend cost.
    pub(crate) fn waterbend_candidates(&self, player: PlayerId) -> Vec<PermanentId> {
        let board = self.layer_board();
        self.iter_battlefield_permanents(player)
            .filter(|&id| !self.live_permanent(id).tapped && board.view(id).has_waterbend_type())
            .collect()
    }

    /// The objects that can pay `component` of an announced spell or
    /// ability's payment.
    pub(crate) fn announced_cost_objects(
        &self,
        player: PlayerId,
        payment: &Payment,
        component: &CostComponent,
    ) -> Vec<ObjectId> {
        if let CostComponent::Sacrifice(cost, toward) | CostComponent::ReturnToHand(cost, toward) =
            component
        {
            return self
                .sacrifice_payment_choices(
                    player,
                    payment,
                    component.object_cost_how(),
                    cost,
                    *toward,
                    None,
                )
                .filter_map(|permanent| self.permanent_object(permanent))
                .collect();
        }
        let source = self.payment_source_object(&payment.operation);
        self.cost_objects(
            player,
            source,
            &self.cost_frame(player, source),
            component,
            &payment.receipt,
        )
    }

    pub(crate) fn payment_source_object<A>(&self, operation: &Operation<A>) -> Option<ObjectId> {
        match operation {
            Operation::Spell { object, .. } => Some(*object),
            Operation::Activation { source, .. } => self.activation_object(*source),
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
        let source = payment.tapped_source();
        // A permanent chosen for a counted tap cost (conspire, station) stays
        // untapped until the costs are made, and is spoken for.
        let chosen: Vec<_> = payment
            .receipt
            .contributions()
            .iter()
            .filter(|paid| paid.how == How::Tapped && paid.toward.is_counted_tap())
            .filter_map(|paid| self.state.permanent_of(paid.object))
            .collect();
        candidates.retain(|candidate| Some(*candidate) != source && !chosen.contains(candidate));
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
        let fresh = || self.compute_help_tap_options(player, payment, tapped);
        if let Some(options) = self.state.help_taps.get().and_then(|table| {
            if self.state.suspended_decision.is_some()
                || table.player != player
                || table.payment != *payment
            {
                return None;
            }
            let i = table
                .alternatives
                .binary_search_by_key(&tapped, |(id, _)| *id)
                .ok()?;
            Some(&table.alternatives[i].1)
        }) {
            debug_assert_eq!(options, &fresh(), "stale help tap alternatives");
            return options.clone();
        }
        fresh()
    }

    fn compute_help_tap_options(
        &self,
        player: PlayerId,
        payment: &Payment,
        tapped: PermanentId,
    ) -> Vec<TapPayment> {
        if !self.help_tap_candidates(player, payment).contains(&tapped) {
            return Vec::new();
        }
        self.help_tap_payments(player, payment, &[tapped])
            .pop()
            .map_or_else(Vec::new, |(_, options)| options)
    }

    /// Resolve direct payments for eligible permanents with one payment model.
    pub(crate) fn help_tap_payments(
        &self,
        player: PlayerId,
        payment: &Payment,
        candidates: &[PermanentId],
    ) -> Vec<(PermanentId, Vec<TapPayment>)> {
        if candidates.is_empty() {
            return Vec::new();
        }
        let (cost, _) = payment.mana();
        let permissions = payment
            .mana_permissions()
            .with_reserved_tap(payment.tapped_source());
        self.help_taps(player, cost, permissions, candidates)
    }

    /// The taps and exiles that may pay part of the pending mana cost by
    /// convoke, improvise, waterbend or delve, each leaving the rest payable.
    pub(super) fn help_actions(
        &self,
        player: PlayerId,
        payment: &Payment,
        retained: Option<&RetainedHelpTaps>,
    ) -> Vec<Action> {
        let help = payment.help();
        if help == Help::default() {
            return Vec::new();
        }
        let mut alternatives =
            self.help_tap_payments(player, payment, &self.help_tap_candidates(player, payment));
        let mut actions: Vec<Action> = alternatives
            .iter()
            .map(|&(permanent, _)| Action::WaterbendTap { player, permanent })
            .collect();
        // Coupled models execute rules transitions on a fork. Independent models
        // can retain the same alternatives as the playout advances its RNG.
        if let Some(table) =
            retained.filter(|_| !alternatives.is_empty() && self.state.suspended_decision.is_none())
        {
            table.get_or_init(|| {
                alternatives.sort_unstable_by_key(|(id, _)| *id);
                std::sync::Arc::new(OfferedHelpTaps {
                    player,
                    payment: payment.clone(),
                    alternatives,
                })
            });
        }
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
        payment.begin_costs();
        match options[..] {
            [paid] => payment.help_tap_paid(object, paid),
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
        payment.help_tap_paid(tapped, paid);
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
        permissions: CostPermissionContext,
        receipt: &mut PaymentReceipt,
    ) -> Result<(), AgentError> {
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
        *cost = paid.remaining(cost);
        receipt.contribute(object, How::Tapped, paid.toward);
        Ok(())
    }
}

/// The cards forage exiles from a graveyard (CR 701.61a).
pub(crate) const FORAGE_CARDS: u8 = 3;

/// The graveyard cards a pending graveyard-exile cost or forage has chosen;
/// they stay in the graveyard until the payment completes.
fn reserved_graveyard_exiles(receipt: &PaymentReceipt) -> impl Iterator<Item = ObjectId> + '_ {
    receipt
        .contributions()
        .iter()
        .filter(|paid| {
            paid.how == How::Exiled
                && matches!(paid.toward, Toward::GraveyardExile | Toward::Forage)
        })
        .map(|paid| paid.object)
}

pub(super) fn forage_food_cost() -> SacrificeCost {
    SacrificeCost {
        count: 1,
        predicate: CardPredicate {
            subtype: Some("Food".into()),
            ..Default::default()
        },
        another: false,
        attached_to_source: false,
    }
}

/// Station and `another` tap costs tap a permanent other than their source.
fn excluded_tap_source<A>(
    operation: &Operation<A>,
    cost: &TapCost,
    toward: Toward,
) -> Option<PermanentId> {
    match (cost.another || toward == Toward::Station, operation) {
        (
            true,
            Operation::Activation {
                source: ActivationSource::Permanent(source),
                ..
            },
        ) => Some(*source),
        _ => None,
    }
}

/// Whether every slot can take its own candidate.
fn every_slot_fills<T: Copy + PartialEq>(slots: &[Vec<T>]) -> bool {
    let takes = |candidate| (0..slots.len()).filter(move |&slot| slots[slot].contains(&candidate));
    let mut assigned = vec![None; slots.len()];
    let mut seen = vec![false; slots.len()];
    let mut tried = Vec::new();
    for &candidate in slots.iter().flatten() {
        if !tried.contains(&candidate) {
            tried.push(candidate);
            seen.fill(false);
            super::matching::augment(candidate, &takes, &mut assigned, &mut seen);
        }
    }
    assigned.iter().all(Option::is_some)
}
