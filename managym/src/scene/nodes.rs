//! Columns and learned words for the scalar Scene. Each column has one
//! meaning within its node type. Category codes start at one (zero is absent).
use super::{Program, Word};
use crate::{
    agent::{
        observation::{KeywordData, KEYWORD_COUNT},
        observation_layout::ValueKind,
    },
    cards::tokens::{name_value, TokenKind},
    flow::turn::{PhaseKind, StepKind},
    state::{
        card::{CardType, CardTypes, Keyword, Keywords},
        zone::ZoneType,
    },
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
    Draw,
    EntersBlocking,
    Connive,
    Mill,
    Destroy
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
    ($name:ident { $($field:ident : $kind:ident),+ $(,)? } $(+ $keywords:ident)? $(; $extra:ident : $extra_type:ty)?) => {
        #[derive(Clone, Debug, Default, PartialEq, Eq)]
        pub(crate) struct $name {
            $(pub(crate) $field: i32,)+
            $(pub(crate) $keywords: [bool; KEYWORD_COUNT],)?
            $(pub(crate) $extra: Option<$extra_type>,)?
        }
        impl $name {
            fn columns() -> Vec<Column> {
                let columns = [$((stringify!($field), $kind.name(), $kind.scale(), $kind.size())),+];
                $(let columns = columns.into_iter().chain(Self::$keywords());)?
                columns.into_iter().collect()
            }
            fn values(&self) -> impl Iterator<Item = i32> + '_ {
                let values = [$(self.$field),+].into_iter();
                $(let values = values.chain(self.$keywords.into_iter().map(i32::from));)?
                $(let values = values.chain(self.$extra.iter().flat_map(<$extra_type>::values));)?
                values
            }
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
columns!(
    ObjectNode {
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
        exhausted_abilities: COUNT,
    }; frame: CardFrame
);
columns!(
    CardFrame {
        mana_value: COUNT,
        plus_one_counters: COUNT,
        outside: FLAG,
        is_creature: FLAG,
        is_instant: FLAG,
        is_sorcery: FLAG,
        is_planeswalker: FLAG,
        is_land: FLAG,
        is_enchantment: FLAG,
        is_artifact: FLAG,
        is_kindred: FLAG,
        is_battle: FLAG,
        is_legendary: FLAG,
    } + keywords
);

impl CardFrame {
    fn keywords() -> impl Iterator<Item = Column> {
        Keyword::ALL[..KEYWORD_COUNT]
            .iter()
            .map(|keyword| (keyword.name(), FLAG.name(), FLAG.scale(), FLAG.size()))
    }

    pub(super) fn new(
        types: &CardTypes,
        is_legendary: bool,
        keywords: Keywords,
        mana_value: u8,
    ) -> Self {
        let has = |kind| i32::from(types.types.contains(&kind));
        Self {
            mana_value: mana_value.into(),
            is_creature: has(CardType::Creature),
            is_instant: has(CardType::Instant),
            is_sorcery: has(CardType::Sorcery),
            is_planeswalker: has(CardType::Planeswalker),
            is_land: has(CardType::Land),
            is_enchantment: has(CardType::Enchantment),
            is_artifact: has(CardType::Artifact),
            is_kindred: has(CardType::Kindred),
            is_battle: has(CardType::Battle),
            is_legendary: is_legendary.into(),
            keywords: KeywordData(keywords).flags(),
            ..Self::default()
        }
    }
}

impl ObjectNode {
    pub(super) fn with_frame((power, toughness): (i32, i32), frame: CardFrame) -> Self {
        Self {
            power,
            toughness,
            frame: Some(frame),
            ..Self::default()
        }
    }
}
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
            pub(crate) fn write_values(&self, write: impl FnMut(i32)) {
                match self { $(Self::$kind(node) => node.values().for_each(write)),+ }
            }

            #[cfg(any(feature = "python", test))]
            pub(crate) fn values(&self) -> Vec<i32> {
                let mut values = Vec::new();
                self.write_values(|value| values.push(value));
                values
            }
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

pub(super) fn columns(card_frames: bool) -> Vec<(Word, Vec<Column>)> {
    NodeKind::ALL
        .iter()
        .map(|kind| {
            let mut fields = kind.columns();
            if card_frames && matches!(kind, NodeKind::Object) {
                fields.extend(CardFrame::columns());
            }
            (kind.word(), fields)
        })
        .collect()
}
