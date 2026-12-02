//! Columns and learned words for the scalar Scene. Each column has one
//! meaning within its row type. Category codes start at one (zero is absent).
use super::{Program, Word};
use crate::{
    agent::observation_layout::ValueKind,
    cards::tokens::{name_value, TokenKind},
    flow::turn::{PhaseKind, StepKind},
    state::zone::ZoneType,
};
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
words!(ArrowRole {
    Target,
    Watches,
    Remembers,
    PreparedBy,
    Source,
    PlacedBy,
    DiscardController,
    EntersUnder,
    Attacks,
    AttachedTo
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
    EntersBackFace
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
    OrderReplacement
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
    CreatedBy
});

#[pyclass(frozen, get_all)]
#[derive(Clone)]
pub(super) struct Operand {
    role: Word,
    program: Program,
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

// Named construction, Python row order and column readings come from the same fields.
macro_rules! columns {
    ($name:ident { $($field:ident : $kind:ident),+ $(,)? }) => {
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
    library_count: COUNT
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
    viewer_controls: FLAG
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
    x: COUNT
});
columns!(Ability {
    viewer_controls: FLAG,
    stack_depth: RANK
});
columns!(Watcher {
    viewer_controls: FLAG
});
columns!(Prompt {
    turn: COUNT,
    phase: PHASE,
    step: STEP,
    step_after_passes: STEP,
    operand: RANK
});

macro_rules! row_types {
    ($($kind:ident($fields:ident)),+ $(,)?) => {
        words!(RowKind { $($kind),+ });
        #[derive(Clone)]
        pub(super) enum RowData { $($kind($fields)),+ }
        impl RowData {
            fn kind(&self) -> RowKind { match self { $(Self::$kind(_) => RowKind::$kind),+ } }
            fn values(&self) -> Vec<i32> { match self { $(Self::$kind(row) => row.values()),+ } }
        }
        impl RowKind {
            pub(super) fn columns(self) -> Vec<Column> { match self { $(Self::$kind => $fields::columns()),+ } }
        }
    };
}
row_types!(
    Player(Player),
    Permanent(Permanent),
    Card(Card),
    Spell(Spell),
    Ability(Ability),
    DelayedTrigger(Watcher),
    Prompt(Prompt)
);

#[pyclass(frozen)]
#[derive(Clone)]
pub(super) struct Row {
    pub(super) data: RowData,
    #[pyo3(get)]
    pub(super) programs: Vec<Program>,
    #[pyo3(get)]
    pub(super) definition: Option<u32>,
}

#[pymethods]
impl Row {
    #[getter]
    fn kind(&self) -> Word {
        self.data.kind().word()
    }
    #[getter]
    fn values(&self) -> Vec<i32> {
        self.data.values()
    }
}
