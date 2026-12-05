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
        pub(crate) enum $group { $($name),+ }
        impl $group {
            pub(crate) fn word(self) -> Word {
                let label = match self { $(Self::$name => concat!("Scene::", stringify!($group), "::", stringify!($name))),+ };
                (TokenKind::Variant as u16, name_value(label))
            }
            pub(super) const ALL: &'static [Self] = &[$(Self::$name),+];
        }
    };
}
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
    TurnsFaceUp,
    Draw
});
const FLAG: ValueKind = ValueKind::Flag;
const NUMBER: ValueKind = ValueKind::Number { scale: 1 };
const COUNT: ValueKind = ValueKind::Count { scale: 1 };
const RANK: ValueKind = ValueKind::Rank;
// The disclosed pool is the remaining multiset across hidden zones.
pub(super) const POOL_ZONE: i32 = ZoneType::Command as i32 + 2;
const ZONE: ValueKind = ValueKind::Category {
    size: POOL_ZONE as u16,
};
const PHASE: ValueKind = ValueKind::Category {
    size: PhaseKind::Ending as u16 + 1,
};
const STEP: ValueKind = ValueKind::Category {
    size: StepKind::Cleanup as u16 + 1,
};

pub(crate) type Column = (&'static str, &'static str, Option<u16>, Option<u16>);

// Named construction, Python node order and column readings come from the same fields.
macro_rules! columns {
    ($name:ident { $($field:ident : $kind:ident),+ $(,)? }) => {
        #[derive(Clone, Debug, Default, PartialEq, Eq)]
        pub(crate) struct $name { $(pub(crate) $field: i32),+ }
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
    hand_count: COUNT,
    mulligans: COUNT,
    kept_opening_hand: FLAG,
    lands_played_this_turn: COUNT
});
columns!(ObjectNode {
    zone: ZONE,
    rank: RANK,
    viewer_owns: FLAG,
    viewer_controls: FLAG,
    power: NUMBER,
    toughness: NUMBER,
    damage: COUNT,
    tapped: FLAG,
    attacking: FLAG,
    blocking: FLAG,
    blocked: FLAG,
    face_down: FLAG,
    stack_depth: RANK,
    is_copy: FLAG,
    from_prepared: FLAG,
    kicked: FLAG,
    x: COUNT,
    summoning_sick: FLAG,
    is_token: FLAG,
    exhausted_abilities: COUNT
});
columns!(EffectNode {
    viewer_controls: FLAG,
    stack_depth: RANK,
    x: COUNT
});
columns!(Turn {
    turn: COUNT,
    phase: PHASE,
    step: STEP,
    step_after_passes: STEP,
    remaining: COUNT
});

macro_rules! node_types {
    ($($kind:ident($fields:ident)),+ $(,)?) => {
        words!(NodeKind { $($kind),+ });
        #[derive(Clone, Debug, PartialEq, Eq)]
        pub(crate) enum NodeData { $($kind($fields)),+ }
        impl NodeData {
            pub(crate) fn kind(&self) -> NodeKind { match self { $(Self::$kind(_) => NodeKind::$kind),+ } }
            pub(crate) fn values(&self) -> Vec<i32> { match self { $(Self::$kind(node) => node.values()),+ } }
        }
        impl NodeKind {
            pub(super) fn columns(self) -> Vec<Column> { match self { $(Self::$kind => $fields::columns()),+ } }
        }
    };
}
node_types!(
    Player(Player),
    Object(ObjectNode),
    Effect(EffectNode),
    Turn(Turn)
);

#[cfg_attr(feature = "python", pyclass(frozen))]
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Node {
    pub(crate) data: NodeData,
    pub(crate) programs: Vec<Program>,
    pub(crate) definition: Option<u32>,
    pub(crate) count: f32,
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
    #[getter]
    fn count(&self) -> f32 {
        self.count
    }
}

pub(crate) fn words() -> Vec<Word> {
    NodeKind::ALL
        .iter()
        .map(|r| r.word())
        .chain(EventWord::ALL.iter().map(|r| r.word()))
        .collect()
}

pub(super) fn columns() -> Vec<(Word, Vec<Column>)> {
    NodeKind::ALL
        .iter()
        .map(|kind| (kind.word(), kind.columns()))
        .collect()
}
