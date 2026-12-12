//! Terms for playing cards from a zone (CR 601.2a, 305.1). A static ability
//! supplies a scope and usage limit, while a resolving effect binds exact objects.

use crate::{
    ability::{Actor, Condition, ContextRead, EffectValue, PaymentCost},
    mana::{ManaCost, ManaSpending},
    permanent::CounterKind,
    predicate::CardPredicate,
    zone::ZoneType,
};

#[derive(
    managym_state_derive::Authoring,
    managym_state_derive::CatalogBin,
    Clone,
    Debug,
    Default,
    PartialEq,
    Eq,
    serde::Serialize,
    crate::walk::Walk,
)]
#[author(default)]
pub struct PlayTerms {
    #[serde(skip_serializing_if = "CardPredicate::is_default")]
    pub predicate: CardPredicate,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub max_mana_value: Option<EffectValue>,
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub play_lands: bool,
    #[serde(skip_serializing_if = "crate::is_zero")]
    pub face: PlayFace,
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub own_turn_only: bool,
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub flash: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub condition: Option<Condition>,
    #[serde(skip_serializing_if = "crate::is_zero")]
    pub cost: PlayCost,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub additional_costs: Vec<PaymentCost>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub spending: Option<ManaSpending>,
    #[serde(skip_serializing_if = "crate::is_zero")]
    pub leave_stack: LeaveStack,
    /// A permanent spell cast under these terms enters with one counter of
    /// this kind (CR 614.1c).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub enters_with: Option<CounterKind>,
    /// The cards one instruction grants form a group of which a player may
    /// play only one: "you may play a card exiled with this" (CR 607.2a).
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub one_of: bool,
    /// "Each spell cast this way costs [mana] more to cast": a cost
    /// increase, applied before reductions (CR 601.2f).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cost_increase: Option<ManaCost>,
    /// "Each land played this way enters tapped" (CR 614.1c).
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub lands_enter_tapped: bool,
    /// Set only by warp's own delayed trigger: the card these terms permit
    /// is a warped card (CR 702.185b).
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub warped: bool,
}

impl PlayTerms {
    /// What using these terms reads from the granting ability's context.
    pub fn reads(&self, read: ContextRead) -> bool {
        let Self {
            predicate: _,
            max_mana_value,
            play_lands: _,
            face: _,
            own_turn_only: _,
            flash: _,
            condition,
            cost: _,
            additional_costs,
            spending: _,
            leave_stack: _,
            enters_with: _,
            one_of: _,
            cost_increase: _,
            lands_enter_tapped: _,
            warped: _,
        } = self;
        max_mana_value
            .as_ref()
            .is_some_and(|value| value.reads(read))
            || condition
                .as_ref()
                .is_some_and(|condition| condition.reads(read))
            || additional_costs.iter().any(|cost| cost.reads(read))
    }

    pub fn flashback(cost: PlayCost) -> Self {
        Self {
            face: PlayFace::FrontOnly,
            cost,
            leave_stack: LeaveStack::Exile,
            ..Self::default()
        }
    }
}

#[derive(
    managym_state_derive::Authoring,
    managym_state_derive::CatalogBin,
    Clone,
    Debug,
    PartialEq,
    Eq,
    serde::Serialize,
    crate::walk::Walk,
)]
pub struct StaticPlay {
    pub from: PlayScope,
    pub who: Actor,
    #[serde(skip_serializing_if = "crate::is_zero")]
    pub limit: PlayLimit,
    /// The keyword this grant stands for ("has mayhem"), read by
    /// `Condition::CastWithKeyword` and shown in the offer.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub keyword: Option<PlayKeyword>,
    pub terms: PlayTerms,
}

impl StaticPlay {
    pub fn warp(from: PlayScope, cost: ManaCost) -> Self {
        Self {
            keyword: Some(PlayKeyword::Warp),
            ..Self::new(
                from,
                PlayTerms {
                    cost: PlayCost::Mana(cost),
                    ..PlayTerms::default()
                },
            )
        }
    }

    pub fn new(from: PlayScope, terms: PlayTerms) -> Self {
        Self {
            from,
            who: Actor::You,
            limit: PlayLimit::Unlimited,
            keyword: None,
            terms,
        }
    }
}

#[derive(
    managym_state_derive::Authoring,
    managym_state_derive::CatalogBin,
    Clone,
    Debug,
    PartialEq,
    Eq,
    serde::Serialize,
    crate::walk::Walk,
)]
#[author(tag = "scope")]
pub enum PlayScope {
    ThisCard(ZoneType),
    Zone {
        zone: ZoneType,
        owner: Actor,
    },
    LibraryTop {
        owner: Actor,
    },
    /// Cards exiled with this object (CR 607.2a), narrowed to those `owner`
    /// owns ("cards you own exiled with this creature") and, with
    /// `this_turn`, to those exiled this turn.
    ExiledWithSource {
        #[author(default)]
        #[serde(skip_serializing_if = "Actor::is_any")]
        owner: Actor,
        #[author(default)]
        #[serde(skip_serializing_if = "std::ops::Not::not")]
        this_turn: bool,
    },
    ExiledWithCounter {
        counter: CounterKind,
        owner: Actor,
    },
    /// A card the permitted player owns that is outside the game (CR 400.11):
    /// in this engine, one still in their sideboard.
    OutsideGame,
    /// One permission over several places, so that it has one usage limit:
    /// "from outside the game or from your graveyard" (CR 601.3).
    AnyOf(Vec<PlayScope>),
}

impl PlayScope {
    /// The single places this scope names, none of them `AnyOf`.
    pub fn places(&self) -> &[PlayScope] {
        match self {
            Self::AnyOf(places) => places,
            place => std::slice::from_ref(place),
        }
    }
}

#[derive(
    managym_state_derive::Authoring,
    managym_state_derive::CatalogBin,
    Clone,
    Copy,
    Debug,
    PartialEq,
    Eq,
    serde::Serialize,
    crate::walk::Walk,
)]
pub enum PlayDuration {
    ThisTurn,
    ThroughYourNextTurn,
    /// Ends as the permitted player's next end step begins (CR 513.1); a
    /// grant made during that player's end step lasts until their next one.
    UntilYourNextEndStep,
    WhileInZone,
    /// Ends when the grant's source exiles another card with the same
    /// effect; a new grant from that source replaces the old one.
    UntilAnotherExiledWithSource,
    WhileControllingSource,
    WhileSourceOnBattlefield,
    WhileSourceFunctions,
    /// Exact exile appearance, playable only after the turn it was exiled.
    WhileInExileAfterThisTurn,
}

impl PlayDuration {
    /// Whether the grant lasts only while its exact source stays as it was.
    pub fn reads_source(self, read: ContextRead) -> bool {
        match self {
            Self::UntilAnotherExiledWithSource
            | Self::WhileControllingSource
            | Self::WhileSourceOnBattlefield
            | Self::WhileSourceFunctions => read == ContextRead::SourceObject,
            Self::ThisTurn
            | Self::ThroughYourNextTurn
            | Self::UntilYourNextEndStep
            | Self::WhileInZone
            | Self::WhileInExileAfterThisTurn => false,
        }
    }
}

#[derive(
    managym_state_derive::Authoring,
    managym_state_derive::CatalogBin,
    Clone,
    Copy,
    Debug,
    PartialEq,
    Eq,
    PartialOrd,
    Ord,
    Hash,
    serde::Serialize,
    serde::Deserialize,
    crate::walk::Walk,
)]
pub enum PlayKeyword {
    Flashback,
    Disturb,
    Foretold,
    Adventure,
    Prepared,
    Mayhem,
    /// Sneak granted to a card without it (CR 702.190a).
    Sneak,
    /// Escape granted to a card without it (CR 702.138a): its mana cost plus
    /// exiling other cards from the graveyard.
    Escape,
    Warp,
    /// Evoke (CR 702.74a): the spell was cast for its evoke cost.
    Evoke,
    /// Dash (CR 702.109a): the spell was cast for its dash cost, so a
    /// creature has haste and returns to its owner's hand at the next end step.
    Dash,
    /// Harmonize (CR 702.180a): cast from the graveyard, optionally tapping a
    /// creature to reduce the generic cost by its power.
    Harmonize,
    /// Beam me up (CR 702.196a): cast from the graveyard for an alternative
    /// cost that returns a creature you control to its owner's hand.
    BeamMeUp,
    /// Suspend (CR 702.62a): the spell was cast as its last time counter was
    /// removed, so a creature has haste while its caster controls it.
    Suspend,
}

impl PlayKeyword {
    pub const ALL: [Self; 14] = [
        Self::Flashback,
        Self::Disturb,
        Self::Foretold,
        Self::Adventure,
        Self::Prepared,
        Self::Mayhem,
        Self::Sneak,
        Self::Escape,
        Self::Warp,
        Self::Evoke,
        Self::Dash,
        Self::Harmonize,
        Self::BeamMeUp,
        Self::Suspend,
    ];
}

#[derive(
    managym_state_derive::Authoring,
    managym_state_derive::CatalogBin,
    Clone,
    Copy,
    Debug,
    Default,
    PartialEq,
    Eq,
    serde::Serialize,
    crate::walk::Walk,
)]
#[author(default)]
pub enum PlayFace {
    #[default]
    Any,
    FrontOnly,
    TransformedBack,
}

#[derive(
    managym_state_derive::Authoring,
    managym_state_derive::CatalogBin,
    Clone,
    Copy,
    Debug,
    Default,
    PartialEq,
    Eq,
    serde::Serialize,
    crate::walk::Walk,
)]
#[author(default)]
pub enum PlayLimit {
    #[default]
    Unlimited,
    OnceEachTurn,
    OncePerPermanentTypeEachTurn,
}

#[derive(
    managym_state_derive::Authoring,
    managym_state_derive::CatalogBin,
    Clone,
    Debug,
    Default,
    PartialEq,
    Eq,
    serde::Serialize,
    crate::walk::Walk,
)]
#[author(default)]
pub enum PlayCost {
    #[default]
    Normal,
    /// An alternative cost equal to the spell's own mana cost.
    OwnManaCost,
    WithoutPayingManaCost,
    Mana(ManaCost),
    /// A miracle cost (CR 702.94a): paid like `Mana`, and the fact that the
    /// optional step revealing the card is a miracle reveal.
    Miracle(ManaCost),
    /// Sneak (CR 702.190a) granted to a card: this mana and an unblocked
    /// attacker returned, in place of its mana cost. `None` is the card's own
    /// printed sneak cost, so a card with its own sneak ability and a granted
    /// one is cast through either (CR 702.190a).
    Sneak(Option<ManaCost>),
    /// Generic mana equal to mana value, fixed when the grant is created.
    WaterbendManaValue,
    /// Read from the printing occupying a face-down foretell slot.
    Foretell,
    /// "Pay life equal to its mana value rather than pay its mana cost"
    /// (CR 118.9, 119.4). Additional costs and cost increases still apply.
    PayLifeManaValue,
    /// Beam me up (CR 702.196a): this mana and a creature you control
    /// returned to its owner's hand, in place of its mana cost.
    BeamMeUp(ManaCost),
    /// Beam me up (CR 702.196a) granted to a card: its own mana cost and a
    /// creature returned, so a card with its own beam me up is cast through either.
    GrantedBeamMeUp,
}

impl PlayCost {
    pub fn is_alternative(&self) -> bool {
        *self != Self::Normal
    }

    /// The non-mana cost this alternative pays with its mana.
    pub fn nonmana(&self) -> Option<crate::ability::PaymentCost> {
        matches!(
            self,
            Self::Sneak(_) | Self::BeamMeUp(_) | Self::GrantedBeamMeUp
        )
        .then(crate::card::AlternativeCost::creature_return)
    }
}

#[derive(
    managym_state_derive::Authoring,
    managym_state_derive::CatalogBin,
    Clone,
    Copy,
    Debug,
    Default,
    PartialEq,
    Eq,
    serde::Serialize,
    crate::walk::Walk,
)]
#[author(default)]
pub enum LeaveStack {
    #[default]
    Normal,
    /// Exile on any departure from the stack (CR 702.34a).
    Exile,
    /// Exile instead of moving from the stack to a graveyard.
    ExileInsteadOfGraveyard,
}
