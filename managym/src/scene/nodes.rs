//! Columns and learned words for the scalar Scene. Each column has one
//! meaning within its node type. Category codes start at one (zero is absent).
use super::{Program, Word};
use crate::{
    agent::observation_layout::ValueKind,
    cards::tokens::{name_value, TokenKind},
    flow::turn::{PhaseKind, StepKind},
    state::zone::ZoneType,
};
#[cfg(feature = "python")]
use pyo3::prelude::*;

macro_rules! words {
    ($group:ident { $($name:ident),+ $(,)? }) => {
        #[derive(Clone, Copy)]
        pub(super) enum $group { $($name),+ }
        impl $group {
            pub(super) fn word(self) -> Word {
                let label = match self { $(Self::$name => concat!("Scene::", stringify!($group), "::", stringify!($name))),+ };
                (TokenKind::Variant as u16, name_value(label))
            }
            pub(super) const ALL: &'static [Self] = &[$(Self::$name),+];
        }
    };
}
words!(EdgeRole {
    About,
    Target,
    Watches,
    Remembers,
    PreparedBy,
    Source,
    PlacedBy,
    DiscardController,
    EntersUnder,
    Attacks,
    AttachedTo,
    Holds,
    Sustains,
    Selected,
    RemainingTarget,
    ActsFor,
    CompletesFor,
    Resolves,
    Blocks,
    AssignedDamage,
    RemainderTo,
    Searches,
    MayCast,
    GrantedBy,
    ExileFrom,
    Affects,
    TappedForPower,
    ReservedSacrifice,
    Inspected,
    Ordered,
    SelectsFrom,
    TriggeredBy,
    InheritedTarget,
    CopiedFrom,
    ChosenOpponent,
    TappedForCost,
    DiscardedForCost,
    BeheldForCost
});
words!(EventWord {
    DiesOrIsExiled,
    Damage,
    CounterChange,
    LifeChange,
    Lifelink,
    ZoneMove,
    Discard,
    Sacrifice,
    CreateTokens,
    TokenCopy,
    EntersTapped,
    EntersAttacking,
    EntersFaceDown,
    EntersTransformed,
    EntersBackFace,
    TurnsFaceUp
});
words!(PlayerFact {
    KnownLibrary,
    KnownHand
});
words!(PromptKind {
    Priority,
    Modes,
    Target,
    Spend,
    Partition,
    ChoosePile,
    DeclareAttacker,
    DeclareBlocker,
    CastDuringResolution,
    AnnounceX,
    PayMana,
    OrderReplacement,
    AssignCombatDamage,
    OpeningHand,
    OpeningBottom,
    OpeningEntry,
    SearchLibrary,
    Discard,
    ExileLinked,
    CastCost,
    ResolutionPayment,
    Crew,
    Saddle,
    LookAndSelect,
    OrderLibrary,
    OrderTriggers,
    SelectCards,
    ChooseTapPayment,
    SacrificeCost,
    Surveil,
    Retarget,
    DivideTargets,
    DistributeCounters,
    Scry,
    Learn,
    ChooseObject,
    AddMana,
    TapCost,
    ChoosePaymentX,
    LegendRule,
    EnterAsCopy,
    EnterAttacking,
    ChooseEntryValue,
    OrderEntryChoices,
    NameCard,
    SearchNamed,
    SearchDistinctNames,
    OpponentSplitsRevealed,
    ManifestDread,
    AdditionalCost,
    AnnounceHybrid,
    DiscardCost,
    Behold
});
words!(OfferRole {
    Cast,
    CastPrepared,
    Land,
    Pass,
    Activate,
    Tap,
    Bullet,
    Finish,
    Target,
    Unit,
    Remaining,
    FaceUp,
    FaceDown,
    Attack,
    Block,
    Decline,
    Face,
    CastFree,
    X,
    Pay,
    ApplyReplacement,
    CreatedBy,
    AssignDamage,
    KeepHand,
    Mulligan,
    BottomCard,
    BeginOnBattlefield,
    SelectCard,
    Permission,
    Waterbend,
    CounterOnDecline,
    OnceEachTurn,
    FirstPile,
    SecondPile,
    OrderCard,
    PlaceTrigger,
    PayWithTap,
    Sacrifice,
    KeepTarget,
    AssignShare,
    PlaceCounter,
    LearnDiscard,
    LearnTakeLesson,
    AddMana,
    KeepLegend,
    CopyPermanent,
    EntryValue,
    EntryValueGroup,
    ChooseEntrant,
    NameCard,
    NameGroup,
    TurnFaceUp,
    Foretell,
    Behold,
    RevealToBehold
});

#[cfg_attr(feature = "python", pyclass(frozen, get_all))]
#[cfg_attr(test, derive(Debug, PartialEq, Eq))]
#[derive(Clone)]
pub(super) struct Operand {
    pub(super) role: Word,
    pub(super) program: Program,
}

impl OfferRole {
    pub(super) fn text(self, program: Program) -> Operand {
        Operand {
            role: self.word(),
            program,
        }
    }
    pub(super) fn bare(self) -> Operand {
        self.text(Vec::new())
    }
}

const FLAG: ValueKind = ValueKind::Flag;
const NUMBER: ValueKind = ValueKind::Number { scale: 1 };
const COUNT: ValueKind = ValueKind::Count { scale: 1 };
const RANK: ValueKind = ValueKind::Rank;
const ZONE: ValueKind = ValueKind::Category {
    size: ZoneType::Command as u16 + 1,
};
const PHASE: ValueKind = ValueKind::Category {
    size: PhaseKind::Ending as u16 + 1,
};
const STEP: ValueKind = ValueKind::Category {
    size: StepKind::Cleanup as u16 + 1,
};

pub(super) type Column = (&'static str, &'static str, Option<u16>, Option<u16>);

// Named construction, Python node order and column readings come from the same fields.
macro_rules! columns {
    ($name:ident { $($field:ident : $kind:ident),+ $(,)? }) => {
        #[cfg_attr(test, derive(Debug, PartialEq, Eq))]
        #[derive(Clone)]
        pub(super) struct $name { $(pub(super) $field: i32),+ }
        impl $name {
            fn columns() -> Vec<Column> {
                vec![$((stringify!($field), $kind.name(), $kind.scale(), $kind.size())),+]
            }
            fn values(&self) -> Vec<i32> { vec![$(self.$field),+] }
        }
    };
}
columns!(Player {
    life: NUMBER,
    is_viewer: FLAG,
    active: FLAG,
    payer: FLAG,
    library_count: COUNT,
    mulligans: COUNT,
    kept_opening_hand: FLAG
});
columns!(Permanent {
    power: NUMBER,
    toughness: NUMBER,
    damage: COUNT,
    tapped: FLAG,
    attacking: FLAG,
    blocking: FLAG,
    blocked: FLAG,
    viewer_owns: FLAG,
    viewer_controls: FLAG,
    face_down: FLAG
});
columns!(Card {
    zone: ZONE,
    viewer_owns: FLAG
});
columns!(Spell {
    viewer_controls: FLAG,
    stack_depth: RANK,
    is_copy: FLAG,
    from_prepared: FLAG,
    kicked: FLAG,
    x: COUNT
});
columns!(Ability {
    viewer_controls: FLAG,
    stack_depth: RANK,
    x: COUNT
});
columns!(Controlled {
    viewer_controls: FLAG
});
columns!(Prompt {
    turn: COUNT,
    phase: PHASE,
    step: STEP,
    step_after_passes: STEP,
    operand: RANK
});

macro_rules! node_types {
    ($($kind:ident($fields:ident)),+ $(,)?) => {
        words!(NodeKind { $($kind),+ });
        #[cfg_attr(test, derive(Debug, PartialEq, Eq))]
        #[derive(Clone)]
        pub(super) enum NodeData { $($kind($fields)),+ }
        impl NodeData {
            pub(super) fn kind(&self) -> NodeKind { match self { $(Self::$kind(_) => NodeKind::$kind),+ } }
            pub(super) fn values(&self) -> Vec<i32> { match self { $(Self::$kind(node) => node.values()),+ } }
        }
        impl NodeKind {
            pub(super) fn columns(self) -> Vec<Column> { match self { $(Self::$kind => $fields::columns()),+ } }
        }
    };
}
node_types!(
    Player(Player),
    Permanent(Permanent),
    Card(Card),
    Spell(Spell),
    Ability(Ability),
    DelayedTrigger(Controlled),
    Resolving(Controlled),
    Effect(Controlled),
    Prompt(Prompt)
);

#[cfg_attr(feature = "python", pyclass(frozen))]
#[cfg_attr(test, derive(Debug, PartialEq, Eq))]
#[derive(Clone)]
pub(super) struct Node {
    pub(super) data: NodeData,
    pub(super) programs: Vec<Program>,
    pub(super) definition: Option<u32>,
}

#[cfg(feature = "python")]
#[pymethods]
impl Node {
    #[getter]
    fn programs(&self) -> Vec<Program> {
        self.programs.clone()
    }
    #[getter]
    fn definition(&self) -> Option<u32> {
        self.definition
    }

    #[getter]
    fn kind(&self) -> Word {
        self.data.kind().word()
    }
    #[getter]
    fn values(&self) -> Vec<i32> {
        self.data.values()
    }
}

pub(super) fn words() -> Vec<Word> {
    NodeKind::ALL
        .iter()
        .map(|r| r.word())
        .chain(EdgeRole::ALL.iter().map(|r| r.word()))
        .chain(PlayerFact::ALL.iter().map(|r| r.word()))
        .chain(EventWord::ALL.iter().map(|r| r.word()))
        .chain(PromptKind::ALL.iter().map(|r| r.word()))
        .chain(OfferRole::ALL.iter().map(|r| r.word()))
        .collect()
}

pub(super) fn columns() -> Vec<(Word, Vec<Column>)> {
    NodeKind::ALL
        .iter()
        .map(|kind| (kind.word(), kind.columns()))
        .collect()
}
