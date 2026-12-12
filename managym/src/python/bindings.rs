// PyO3's #[pymethods] macro triggers false-positive `useless_conversion`
// warnings in generated wrappers under strict clippy settings.
#![allow(clippy::useless_conversion)]
#![allow(unexpected_cfgs)]

use std::{
    collections::BTreeMap,
    sync::{
        atomic::{AtomicUsize, Ordering},
        Arc, Mutex,
    },
};

use managym_engine::deck_bindings::{self, PyPlayerConfig};
use pyo3::{
    exceptions::{PyRuntimeError, PyValueError},
    prelude::*,
    types::{PyDict, PyInt, PyList, PyModule, PySet},
};
use serde::{
    de::value::{Error as ValueError, StrDeserializer},
    Deserialize, Serialize,
};
use serde_json::{json, Value};

use crate::{
    agent::{
        action::{ActionSpaceKind, ActionType, AgentError},
        decision_surface::{DecisionOptionId, DecisionSubmission, DecisionSurface},
        env::{Env, HandSnapshot, PreparedPossibleWorldMaterializer},
        observation::{
            ActionOption, ActionSpaceData, CardData, CardTypeData, CastPermissionData,
            CharacteristicsData, ContinuousEffectData, CopyData, EventData, EventEntityKind,
            EventType, KeywordData, Observation, PermanentData, PlayerData, PooledManaClassData,
            RestrictedManaData, SideboardCardData, StackObjectData, StackObjectKindData,
            StackTargetData, StackTargetKindData, TurnData,
        },
        vector_env::ObservationRead,
    },
    cards::content_pack::{default_content_pack, DefinitionKind},
    decision::Command as SemanticCommand,
    experience::{
        Command as ExperienceCommand, CommandId, MatchId, OfferId as ExperienceOfferId, PromptId,
        Revision,
    },
    flow::{
        search::DeterminizeError,
        state_edit::{
            validate_edit_card, validate_edit_card_name, validate_edit_token,
            validate_move_card_zones, CardDestination, GameStateEdit, PermanentDestination,
            SourceZone,
        },
        turn::{PhaseKind, PlayerTurnHistory, StepKind},
    },
    known_decklist::{HiddenSlotClass, HypothesisError, KnownDecklist},
    python::convert::info_dict_to_pydict,
    search_state::SearchStateWitness,
    state::{
        ability::DayNight,
        card::{Keyword, Keywords},
        deck::Deck,
        mana::ManaCost,
        permanent::CounterKind,
        player::{DecklistDisclosure, ManaFloats, ManaPayment, PlayerConfig},
        zone::ZoneType,
    },
};

/// One counterfactual change, addressed by observation ids, native seats or catalog names.
#[pyclass(name = "GameStateEdit", frozen, eq, hash)]
#[derive(Clone, PartialEq, Eq, Hash)]
pub(super) struct PyGameStateEdit(GameStateEdit);

impl PyGameStateEdit {
    pub(super) fn batch(edits: Vec<Self>) -> Arc<[GameStateEdit]> {
        edits.into_iter().map(|edit| edit.0).collect()
    }

    fn seat(seat: isize, field: &str) -> PyResult<usize> {
        if !(0..=1).contains(&seat) {
            return Err(map_agent_err(AgentError(format!(
                "game state edits: {field} must be 0 or 1"
            ))));
        }
        Ok(seat as usize)
    }
}

#[pymethods]
impl PyGameStateEdit {
    /// The constructor call that rebuilds this edit.
    fn __repr__(&self, py: Python<'_>) -> PyResult<String> {
        let literal = |value: &dyn ToPyObject| value.to_object(py).into_bound(py).repr();
        Ok(match &self.0 {
            GameStateEdit::MovePermanent { permanent, to } => {
                // The journal spelling of the destination is the keyword value.
                let to = serde_json::to_value(to).expect("destination serializes");
                format!(
                    "GameStateEdit.move_permanent({permanent}, to='{}')",
                    to.as_str().unwrap_or_default()
                )
            }
            GameStateEdit::SetTapped { permanent, tapped } => {
                format!(
                    "GameStateEdit.set_tapped({permanent}, {})",
                    literal(tapped)?
                )
            }
            GameStateEdit::SetDamage { permanent, damage } => {
                format!("GameStateEdit.set_damage({permanent}, {damage})")
            }
            GameStateEdit::SetCounters {
                permanent,
                counter,
                count,
            } => format!(
                "GameStateEdit.set_counters({permanent}, '{}', {count})",
                counter.name()
            ),
            GameStateEdit::SetLife { player, life } => {
                format!("GameStateEdit.set_life({player}, {life})")
            }
            GameStateEdit::CreateToken {
                key,
                controller,
                ready,
                tapped,
            } => format!(
                "GameStateEdit.create_token({}, {controller}, ready={}, tapped={})",
                literal(key)?,
                literal(ready)?,
                literal(tapped)?
            ),
            GameStateEdit::MoveToBattlefield {
                player,
                name,
                zone,
                controller,
                ready,
                tapped,
                attached_to,
            } => format!(
                "GameStateEdit.move_to_battlefield({player}, {}, zone={}, controller={}, ready={}, tapped={}, attached_to={})",
                literal(name)?,
                literal(&zone.map(SourceZone::as_str))?,
                literal(controller)?,
                literal(ready)?,
                literal(tapped)?,
                literal(attached_to)?
            ),
            GameStateEdit::ClearHand { player } => {
                format!("GameStateEdit.clear_hand({player})")
            }
            GameStateEdit::MoveCard {
                player,
                name,
                to,
                zone,
            } => format!(
                "GameStateEdit.move_card({player}, {}, to='{}', zone={})",
                literal(name)?,
                to.as_str(),
                literal(&zone.map(SourceZone::as_str))?
            ),
        })
    }

    #[staticmethod]
    #[pyo3(signature = (key, controller, *, ready=true, tapped=false))]
    fn create_token(key: String, controller: isize, ready: bool, tapped: bool) -> PyResult<Self> {
        let controller = Self::seat(controller, "controller")?;
        validate_edit_token(&key).map_err(map_agent_err)?;
        Ok(Self(GameStateEdit::CreateToken {
            key,
            controller,
            ready,
            tapped,
        }))
    }

    #[staticmethod]
    #[pyo3(signature = (player, name, zone=None, *, controller=None, ready=true, tapped=false, attached_to=None))]
    fn move_to_battlefield(
        player: isize,
        name: String,
        zone: Option<&str>,
        controller: Option<isize>,
        ready: bool,
        tapped: bool,
        attached_to: Option<i32>,
    ) -> PyResult<Self> {
        let zone = zone
            .map(|zone| SourceZone::deserialize(StrDeserializer::<ValueError>::new(zone)))
            .transpose()
            .map_err(|err| {
                map_agent_err(AgentError(format!("game state edits: invalid zone: {err}")))
            })?;
        validate_edit_card(default_content_pack(), &name, attached_to).map_err(map_agent_err)?;
        Ok(Self(GameStateEdit::MoveToBattlefield {
            player: Self::seat(player, "player")?,
            name,
            zone,
            controller: controller
                .map(|seat| Self::seat(seat, "controller"))
                .transpose()?,
            ready,
            tapped,
            attached_to,
        }))
    }

    #[staticmethod]
    #[pyo3(signature = (permanent, to="graveyard"))]
    fn move_permanent(permanent: i32, to: &str) -> PyResult<Self> {
        let to = PermanentDestination::deserialize(StrDeserializer::<ValueError>::new(to))
            .map_err(|err| map_agent_err(AgentError(format!("game state edits: {err}"))))?;
        Ok(Self(GameStateEdit::MovePermanent { permanent, to }))
    }

    #[staticmethod]
    fn set_tapped(permanent: i32, tapped: bool) -> Self {
        Self(GameStateEdit::SetTapped { permanent, tapped })
    }

    #[staticmethod]
    fn set_damage(permanent: i32, damage: i32) -> PyResult<Self> {
        if damage < 0 {
            return Err(map_agent_err(AgentError(
                "game state edits: damage must be nonnegative".into(),
            )));
        }
        Ok(Self(GameStateEdit::SetDamage { permanent, damage }))
    }

    #[staticmethod]
    fn set_counters(permanent: i32, kind: &str, count: i32) -> PyResult<Self> {
        if count < 0 {
            return Err(map_agent_err(AgentError(
                "game state edits: counter count must be nonnegative".into(),
            )));
        }
        let counter = CounterKind::ALL
            .into_iter()
            .find(|counter| counter.name() == kind)
            .ok_or_else(|| {
                map_agent_err(AgentError(format!(
                    "game state edits: unknown counter {kind:?}"
                )))
            })?;
        Ok(Self(GameStateEdit::SetCounters {
            permanent,
            counter,
            count,
        }))
    }

    #[staticmethod]
    fn set_life(player: isize, life: i32) -> PyResult<Self> {
        Ok(Self(GameStateEdit::SetLife {
            player: Self::seat(player, "player")?,
            life,
        }))
    }

    #[staticmethod]
    fn clear_hand(player: isize) -> PyResult<Self> {
        Ok(Self(GameStateEdit::ClearHand {
            player: Self::seat(player, "player")?,
        }))
    }

    #[staticmethod]
    #[pyo3(signature = (player, name, to="hand", zone=None))]
    fn move_card(player: isize, name: String, to: &str, zone: Option<&str>) -> PyResult<Self> {
        let to = CardDestination::deserialize(StrDeserializer::<ValueError>::new(to))
            .map_err(|err| map_agent_err(AgentError(format!("game state edits: {err}"))))?;
        let zone = zone
            .map(|zone| SourceZone::deserialize(StrDeserializer::<ValueError>::new(zone)))
            .transpose()
            .map_err(|err| {
                map_agent_err(AgentError(format!("game state edits: invalid zone: {err}")))
            })?;
        validate_move_card_zones(to, zone).map_err(map_agent_err)?;
        validate_edit_card_name(default_content_pack(), &name).map_err(map_agent_err)?;
        Ok(Self(GameStateEdit::MoveCard {
            player: Self::seat(player, "player")?,
            name,
            to,
            zone,
        }))
    }
}

pyo3::create_exception!(_managym, PyAgentError, PyRuntimeError);

pyo3::create_exception!(_managym, InfeasibleHypothesis, PyAgentError);

pyo3::create_exception!(_managym, SamplingExhausted, PyAgentError);

pub(crate) fn map_agent_err(err: AgentError) -> PyErr {
    PyAgentError::new_err(err.to_string())
}

pub(crate) fn map_determinize_err(err: DeterminizeError) -> PyErr {
    match err {
        DeterminizeError::Agent(err) => map_agent_err(err),
        DeterminizeError::Exhausted(err) => SamplingExhausted::new_err(err.to_string()),
    }
}

fn map_hypothesis_err(err: HypothesisError) -> PyErr {
    match err {
        HypothesisError::Agent(err) => map_agent_err(err),
        HypothesisError::InfeasibleHypothesis => InfeasibleHypothesis::new_err(err.to_string()),
        HypothesisError::SamplingExhausted => SamplingExhausted::new_err(err.to_string()),
        HypothesisError::StaleSource | HypothesisError::InvalidDeck(_) => {
            PyAgentError::new_err(err.to_string())
        }
    }
}

pyo3::create_exception!(_managym, ObservationCapacity, PyValueError);

/// The one Python form of an encoding failure: `ObservationCapacity` when the
/// observation does not fit its buffers, `ValueError` otherwise. The message
/// is the native one.
pub(crate) fn map_encode_err(
    err: crate::agent::observation_encoder::ObservationEncodeError,
) -> PyErr {
    use crate::agent::observation_encoder::ObservationEncodeError;
    match err {
        ObservationEncodeError::Capacity { .. } => ObservationCapacity::new_err(err.to_string()),
        _ => PyValueError::new_err(err.to_string()),
    }
}

#[pyclass(name = "ZoneEnum", eq, eq_int)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(i32)]
pub enum ZoneEnum {
    Library = 0,
    Hand = 1,
    Battlefield = 2,
    Graveyard = 3,
    Stack = 4,
    Exile = 5,
    Command = 6,
}

#[pymethods]
impl ZoneEnum {
    #[classattr]
    const LIBRARY: Self = Self::Library;
    #[classattr]
    const HAND: Self = Self::Hand;
    #[classattr]
    const BATTLEFIELD: Self = Self::Battlefield;
    #[classattr]
    const GRAVEYARD: Self = Self::Graveyard;
    #[classattr]
    const STACK: Self = Self::Stack;
    #[classattr]
    const EXILE: Self = Self::Exile;
    #[classattr]
    const COMMAND: Self = Self::Command;

    fn __int__(&self) -> i32 {
        *self as i32
    }

    fn __index__(&self) -> i32 {
        *self as i32
    }
}

impl From<ZoneType> for ZoneEnum {
    fn from(value: ZoneType) -> Self {
        match value {
            ZoneType::Library => Self::Library,
            ZoneType::Hand => Self::Hand,
            ZoneType::Battlefield => Self::Battlefield,
            ZoneType::Graveyard => Self::Graveyard,
            ZoneType::Stack => Self::Stack,
            ZoneType::Exile => Self::Exile,
            ZoneType::Command => Self::Command,
        }
    }
}

impl From<ZoneEnum> for ZoneType {
    fn from(value: ZoneEnum) -> Self {
        match value {
            ZoneEnum::Library => Self::Library,
            ZoneEnum::Hand => Self::Hand,
            ZoneEnum::Battlefield => Self::Battlefield,
            ZoneEnum::Graveyard => Self::Graveyard,
            ZoneEnum::Stack => Self::Stack,
            ZoneEnum::Exile => Self::Exile,
            ZoneEnum::Command => Self::Command,
        }
    }
}

#[pyclass(name = "PhaseEnum", eq, eq_int)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(i32)]
pub enum PhaseEnum {
    Beginning = 0,
    PrecombatMain = 1,
    Combat = 2,
    PostcombatMain = 3,
    Ending = 4,
}

#[pymethods]
impl PhaseEnum {
    #[classattr]
    const BEGINNING: Self = Self::Beginning;
    #[classattr]
    const PRECOMBAT_MAIN: Self = Self::PrecombatMain;
    #[classattr]
    const COMBAT: Self = Self::Combat;
    #[classattr]
    const POSTCOMBAT_MAIN: Self = Self::PostcombatMain;
    #[classattr]
    const ENDING: Self = Self::Ending;

    fn __int__(&self) -> i32 {
        *self as i32
    }

    fn __index__(&self) -> i32 {
        *self as i32
    }
}

impl From<PhaseKind> for PhaseEnum {
    fn from(value: PhaseKind) -> Self {
        match value {
            PhaseKind::Beginning => Self::Beginning,
            PhaseKind::PrecombatMain => Self::PrecombatMain,
            PhaseKind::Combat => Self::Combat,
            PhaseKind::PostcombatMain => Self::PostcombatMain,
            PhaseKind::Ending => Self::Ending,
        }
    }
}

impl From<PhaseEnum> for PhaseKind {
    fn from(value: PhaseEnum) -> Self {
        match value {
            PhaseEnum::Beginning => Self::Beginning,
            PhaseEnum::PrecombatMain => Self::PrecombatMain,
            PhaseEnum::Combat => Self::Combat,
            PhaseEnum::PostcombatMain => Self::PostcombatMain,
            PhaseEnum::Ending => Self::Ending,
        }
    }
}

#[pyclass(name = "StepEnum", eq, eq_int)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(i32)]
pub enum StepEnum {
    BeginningUntap = 0,
    BeginningUpkeep = 1,
    BeginningDraw = 2,
    PrecombatMainStep = 3,
    CombatBegin = 4,
    CombatDeclareAttackers = 5,
    CombatDeclareBlockers = 6,
    CombatFirstStrikeDamage = 7,
    CombatDamage = 8,
    CombatEnd = 9,
    PostcombatMainStep = 10,
    EndingEnd = 11,
    EndingCleanup = 12,
}

#[pymethods]
impl StepEnum {
    #[classattr]
    const BEGINNING_UNTAP: Self = Self::BeginningUntap;
    #[classattr]
    const BEGINNING_UPKEEP: Self = Self::BeginningUpkeep;
    #[classattr]
    const BEGINNING_DRAW: Self = Self::BeginningDraw;
    #[classattr]
    const PRECOMBAT_MAIN_STEP: Self = Self::PrecombatMainStep;
    #[classattr]
    const COMBAT_BEGIN: Self = Self::CombatBegin;
    #[classattr]
    const COMBAT_DECLARE_ATTACKERS: Self = Self::CombatDeclareAttackers;
    #[classattr]
    const COMBAT_DECLARE_BLOCKERS: Self = Self::CombatDeclareBlockers;
    #[classattr]
    const COMBAT_FIRST_STRIKE_DAMAGE: Self = Self::CombatFirstStrikeDamage;
    #[classattr]
    const COMBAT_DAMAGE: Self = Self::CombatDamage;
    #[classattr]
    const COMBAT_END: Self = Self::CombatEnd;
    #[classattr]
    const POSTCOMBAT_MAIN_STEP: Self = Self::PostcombatMainStep;
    #[classattr]
    const ENDING_END: Self = Self::EndingEnd;
    #[classattr]
    const ENDING_CLEANUP: Self = Self::EndingCleanup;

    fn __int__(&self) -> i32 {
        *self as i32
    }

    fn __index__(&self) -> i32 {
        *self as i32
    }
}

impl From<StepKind> for StepEnum {
    fn from(value: StepKind) -> Self {
        match value {
            StepKind::Untap => Self::BeginningUntap,
            StepKind::Upkeep => Self::BeginningUpkeep,
            StepKind::Draw => Self::BeginningDraw,
            StepKind::Main => Self::PrecombatMainStep,
            StepKind::BeginningOfCombat => Self::CombatBegin,
            StepKind::DeclareAttackers => Self::CombatDeclareAttackers,
            StepKind::DeclareBlockers => Self::CombatDeclareBlockers,
            StepKind::FirstStrikeCombatDamage => Self::CombatFirstStrikeDamage,
            StepKind::CombatDamage => Self::CombatDamage,
            StepKind::EndOfCombat => Self::CombatEnd,
            StepKind::PostcombatMain => Self::PostcombatMainStep,
            StepKind::End => Self::EndingEnd,
            StepKind::Cleanup => Self::EndingCleanup,
        }
    }
}

impl From<StepEnum> for StepKind {
    fn from(value: StepEnum) -> Self {
        match value {
            StepEnum::BeginningUntap => Self::Untap,
            StepEnum::BeginningUpkeep => Self::Upkeep,
            StepEnum::BeginningDraw => Self::Draw,
            StepEnum::PrecombatMainStep => Self::Main,
            StepEnum::CombatBegin => Self::BeginningOfCombat,
            StepEnum::CombatDeclareAttackers => Self::DeclareAttackers,
            StepEnum::CombatDeclareBlockers => Self::DeclareBlockers,
            StepEnum::CombatFirstStrikeDamage => Self::FirstStrikeCombatDamage,
            StepEnum::CombatDamage => Self::CombatDamage,
            StepEnum::CombatEnd => Self::EndOfCombat,
            StepEnum::PostcombatMainStep => Self::PostcombatMain,
            StepEnum::EndingEnd => Self::End,
            StepEnum::EndingCleanup => Self::Cleanup,
        }
    }
}

#[pyclass(name = "ActionEnum", eq, eq_int)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(i32)]
pub enum ActionEnum {
    PriorityPlayLand = 0,
    PriorityCastSpell = 1,
    PriorityPassPriority = 2,
    DeclareAttacker = 3,
    DeclareBlocker = 4,
    ChooseTarget = 5,
    PriorityActivateAbility = 6,
    ScryKeep = 7,
    ScryBottom = 8,
    SelectCard = 9,
    DeclineChoice = 10,
    PayCost = 11,
    ChooseMode = 12,
    TapForCost = 13,
    LearnTakeLesson = 14,
    LearnDiscard = 15,
    ChooseTrigger = 16,
}

#[pymethods]
impl ActionEnum {
    #[classattr]
    const PRIORITY_PLAY_LAND: Self = Self::PriorityPlayLand;
    #[classattr]
    const PRIORITY_CAST_SPELL: Self = Self::PriorityCastSpell;
    #[classattr]
    const PRIORITY_PASS_PRIORITY: Self = Self::PriorityPassPriority;
    #[classattr]
    const DECLARE_ATTACKER: Self = Self::DeclareAttacker;
    #[classattr]
    const DECLARE_BLOCKER: Self = Self::DeclareBlocker;
    #[classattr]
    const CHOOSE_TARGET: Self = Self::ChooseTarget;
    #[classattr]
    const PRIORITY_ACTIVATE_ABILITY: Self = Self::PriorityActivateAbility;
    #[classattr]
    const SCRY_KEEP: Self = Self::ScryKeep;
    #[classattr]
    const SCRY_BOTTOM: Self = Self::ScryBottom;
    #[classattr]
    const SELECT_CARD: Self = Self::SelectCard;
    #[classattr]
    const LEARN_TAKE_LESSON: Self = Self::LearnTakeLesson;
    #[classattr]
    const LEARN_DISCARD: Self = Self::LearnDiscard;
    #[classattr]
    const CHOOSE_TRIGGER: Self = Self::ChooseTrigger;
    #[classattr]
    const DECLINE_CHOICE: Self = Self::DeclineChoice;
    #[classattr]
    const PAY_COST: Self = Self::PayCost;
    #[classattr]
    const CHOOSE_MODE: Self = Self::ChooseMode;
    #[classattr]
    const TAP_FOR_COST: Self = Self::TapForCost;

    fn __int__(&self) -> i32 {
        *self as i32
    }

    fn __index__(&self) -> i32 {
        *self as i32
    }
}

impl From<ActionType> for ActionEnum {
    fn from(value: ActionType) -> Self {
        match value {
            ActionType::PriorityPlayLand => Self::PriorityPlayLand,
            ActionType::PriorityCastSpell => Self::PriorityCastSpell,
            ActionType::PriorityPassPriority => Self::PriorityPassPriority,
            ActionType::DeclareAttacker => Self::DeclareAttacker,
            ActionType::DeclareBlocker => Self::DeclareBlocker,
            ActionType::ChooseTarget => Self::ChooseTarget,
            ActionType::PriorityActivateAbility => Self::PriorityActivateAbility,
            ActionType::ScryKeep => Self::ScryKeep,
            ActionType::ScryBottom => Self::ScryBottom,
            ActionType::LearnTakeLesson => Self::LearnTakeLesson,
            ActionType::LearnDiscard => Self::LearnDiscard,
            ActionType::ChooseTrigger => Self::ChooseTrigger,
            ActionType::SelectCard => Self::SelectCard,
            ActionType::DeclineChoice => Self::DeclineChoice,
            ActionType::PayCost => Self::PayCost,
            ActionType::ChooseMode => Self::ChooseMode,
            ActionType::TapForCost => Self::TapForCost,
        }
    }
}

impl From<ActionEnum> for ActionType {
    fn from(value: ActionEnum) -> Self {
        match value {
            ActionEnum::PriorityPlayLand => Self::PriorityPlayLand,
            ActionEnum::PriorityCastSpell => Self::PriorityCastSpell,
            ActionEnum::PriorityPassPriority => Self::PriorityPassPriority,
            ActionEnum::DeclareAttacker => Self::DeclareAttacker,
            ActionEnum::DeclareBlocker => Self::DeclareBlocker,
            ActionEnum::ChooseTarget => Self::ChooseTarget,
            ActionEnum::PriorityActivateAbility => Self::PriorityActivateAbility,
            ActionEnum::ScryKeep => Self::ScryKeep,
            ActionEnum::ScryBottom => Self::ScryBottom,
            ActionEnum::LearnTakeLesson => Self::LearnTakeLesson,
            ActionEnum::LearnDiscard => Self::LearnDiscard,
            ActionEnum::ChooseTrigger => Self::ChooseTrigger,
            ActionEnum::SelectCard => Self::SelectCard,
            ActionEnum::DeclineChoice => Self::DeclineChoice,
            ActionEnum::PayCost => Self::PayCost,
            ActionEnum::ChooseMode => Self::ChooseMode,
            ActionEnum::TapForCost => Self::TapForCost,
        }
    }
}

#[pyclass(name = "ActionSpaceEnum", eq, eq_int)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(i32)]
pub enum ActionSpaceEnum {
    GameOver = 0,
    Priority = 1,
    DeclareAttacker = 2,
    DeclareBlocker = 3,
    ChooseTarget = 4,
    Scry = 5,
    LookAndSelect = 6,
    PayOrNot = 7,
    Modal = 8,
    Learn = 9,
    Waterbend = 10,
    Discard = 11,
    LegendRule = 12,
    OrderTriggers = 13,
}

#[pyclass(name = "EventTypeEnum", eq, eq_int)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(i32)]
pub enum EventTypeEnum {
    CardMoved = EventType::CardMoved as i32,
    DamageDealt = EventType::DamageDealt as i32,
    LifeChanged = EventType::LifeChanged as i32,
    SpellCast = EventType::SpellCast as i32,
    SpellResolved = EventType::SpellResolved as i32,
    SpellCountered = EventType::SpellCountered as i32,
    AbilityTriggered = EventType::AbilityTriggered as i32,
    CombatAttackersDeclared = EventType::CombatAttackersDeclared as i32,
    BlockersDeclared = EventType::BlockersDeclared as i32,
    CombatDamageDealt = EventType::CombatDamageDealt as i32,
    PermanentsDied = EventType::PermanentsDied as i32,
    TurnStarted = EventType::TurnStarted as i32,
    CardRevealed = EventType::CardRevealed as i32,
    AbilityCountered = EventType::AbilityCountered as i32,
}

#[pymethods]
impl EventTypeEnum {
    #[classattr]
    const CARD_MOVED: Self = Self::CardMoved;
    #[classattr]
    const DAMAGE_DEALT: Self = Self::DamageDealt;
    #[classattr]
    const LIFE_CHANGED: Self = Self::LifeChanged;
    #[classattr]
    const SPELL_CAST: Self = Self::SpellCast;
    #[classattr]
    const SPELL_RESOLVED: Self = Self::SpellResolved;
    #[classattr]
    const SPELL_COUNTERED: Self = Self::SpellCountered;
    #[classattr]
    const ABILITY_TRIGGERED: Self = Self::AbilityTriggered;
    #[classattr]
    const COMBAT_ATTACKERS_DECLARED: Self = Self::CombatAttackersDeclared;
    #[classattr]
    const BLOCKERS_DECLARED: Self = Self::BlockersDeclared;
    #[classattr]
    const COMBAT_DAMAGE_DEALT: Self = Self::CombatDamageDealt;
    #[classattr]
    const PERMANENTS_DIED: Self = Self::PermanentsDied;
    #[classattr]
    const TURN_STARTED: Self = Self::TurnStarted;
    #[classattr]
    const CARD_REVEALED: Self = Self::CardRevealed;
    #[classattr]
    const ABILITY_COUNTERED: Self = Self::AbilityCountered;

    fn __int__(&self) -> i32 {
        *self as i32
    }

    fn __index__(&self) -> i32 {
        *self as i32
    }
}

#[pyclass(name = "EventEntityKindEnum", eq, eq_int)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(i32)]
pub enum EventEntityKindEnum {
    None = EventEntityKind::None as i32,
    Card = EventEntityKind::Card as i32,
    Permanent = EventEntityKind::Permanent as i32,
    Player = EventEntityKind::Player as i32,
    Object = EventEntityKind::Object as i32,
    Definition = EventEntityKind::Definition as i32,
}

#[pymethods]
impl EventEntityKindEnum {
    #[classattr]
    const NONE: Self = Self::None;
    #[classattr]
    const CARD: Self = Self::Card;
    #[classattr]
    const PERMANENT: Self = Self::Permanent;
    #[classattr]
    const PLAYER: Self = Self::Player;
    #[classattr]
    const OBJECT: Self = Self::Object;
    #[classattr]
    const DEFINITION: Self = Self::Definition;

    fn __int__(&self) -> i32 {
        *self as i32
    }

    fn __index__(&self) -> i32 {
        *self as i32
    }
}

#[pymethods]
impl ActionSpaceEnum {
    #[classattr]
    const GAME_OVER: Self = Self::GameOver;
    #[classattr]
    const PRIORITY: Self = Self::Priority;
    #[classattr]
    const DECLARE_ATTACKER: Self = Self::DeclareAttacker;
    #[classattr]
    const DECLARE_BLOCKER: Self = Self::DeclareBlocker;
    #[classattr]
    const CHOOSE_TARGET: Self = Self::ChooseTarget;
    #[classattr]
    const SCRY: Self = Self::Scry;
    #[classattr]
    const LOOK_AND_SELECT: Self = Self::LookAndSelect;
    #[classattr]
    const PAY_OR_NOT: Self = Self::PayOrNot;
    #[classattr]
    const MODAL: Self = Self::Modal;
    #[classattr]
    const LEARN: Self = Self::Learn;
    #[classattr]
    const WATERBEND: Self = Self::Waterbend;
    #[classattr]
    const DISCARD: Self = Self::Discard;
    #[classattr]
    const LEGEND_RULE: Self = Self::LegendRule;
    #[classattr]
    const ORDER_TRIGGERS: Self = Self::OrderTriggers;

    fn __int__(&self) -> i32 {
        *self as i32
    }

    fn __index__(&self) -> i32 {
        *self as i32
    }
}

impl From<ActionSpaceKind> for ActionSpaceEnum {
    fn from(value: ActionSpaceKind) -> Self {
        match value {
            ActionSpaceKind::GameOver => Self::GameOver,
            ActionSpaceKind::Priority => Self::Priority,
            ActionSpaceKind::DeclareAttacker => Self::DeclareAttacker,
            ActionSpaceKind::DeclareBlocker => Self::DeclareBlocker,
            ActionSpaceKind::ChooseTarget => Self::ChooseTarget,
            ActionSpaceKind::Scry => Self::Scry,
            ActionSpaceKind::LookAndSelect => Self::LookAndSelect,
            ActionSpaceKind::PayOrNot => Self::PayOrNot,
            ActionSpaceKind::Modal => Self::Modal,
            ActionSpaceKind::Learn => Self::Learn,
            ActionSpaceKind::Waterbend => Self::Waterbend,
            ActionSpaceKind::Discard => Self::Discard,
            ActionSpaceKind::LegendRule => Self::LegendRule,
            ActionSpaceKind::OrderTriggers => Self::OrderTriggers,
        }
    }
}

impl From<ActionSpaceEnum> for ActionSpaceKind {
    fn from(value: ActionSpaceEnum) -> Self {
        match value {
            ActionSpaceEnum::GameOver => Self::GameOver,
            ActionSpaceEnum::Priority => Self::Priority,
            ActionSpaceEnum::DeclareAttacker => Self::DeclareAttacker,
            ActionSpaceEnum::DeclareBlocker => Self::DeclareBlocker,
            ActionSpaceEnum::ChooseTarget => Self::ChooseTarget,
            ActionSpaceEnum::Scry => Self::Scry,
            ActionSpaceEnum::LookAndSelect => Self::LookAndSelect,
            ActionSpaceEnum::PayOrNot => Self::PayOrNot,
            ActionSpaceEnum::Modal => Self::Modal,
            ActionSpaceEnum::Learn => Self::Learn,
            ActionSpaceEnum::Waterbend => Self::Waterbend,
            ActionSpaceEnum::Discard => Self::Discard,
            ActionSpaceEnum::LegendRule => Self::LegendRule,
            ActionSpaceEnum::OrderTriggers => Self::OrderTriggers,
        }
    }
}

#[pyclass(name = "StackObjectKindEnum", eq, eq_int)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(i32)]
pub enum StackObjectKindEnum {
    Spell = 0,
    ActivatedAbility = 1,
    TriggeredAbility = 2,
}

#[pymethods]
impl StackObjectKindEnum {
    #[classattr]
    const SPELL: Self = Self::Spell;
    #[classattr]
    const TRIGGERED_ABILITY: Self = Self::TriggeredAbility;
    #[classattr]
    const ACTIVATED_ABILITY: Self = Self::ActivatedAbility;

    fn __int__(&self) -> i32 {
        *self as i32
    }

    fn __index__(&self) -> i32 {
        *self as i32
    }
}

impl From<StackObjectKindData> for StackObjectKindEnum {
    fn from(value: StackObjectKindData) -> Self {
        match value {
            StackObjectKindData::Spell => Self::Spell,
            StackObjectKindData::ActivatedAbility => Self::ActivatedAbility,
            StackObjectKindData::TriggeredAbility => Self::TriggeredAbility,
        }
    }
}

impl From<StackObjectKindEnum> for StackObjectKindData {
    fn from(value: StackObjectKindEnum) -> Self {
        match value {
            StackObjectKindEnum::Spell => Self::Spell,
            StackObjectKindEnum::ActivatedAbility => Self::ActivatedAbility,
            StackObjectKindEnum::TriggeredAbility => Self::TriggeredAbility,
        }
    }
}

#[pyclass(name = "StackTargetKindEnum", eq, eq_int)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(i32)]
pub enum StackTargetKindEnum {
    Player = 0,
    Permanent = 1,
    StackObject = 2,
    Card = 3,
}

#[pymethods]
impl StackTargetKindEnum {
    #[classattr]
    const PLAYER: Self = Self::Player;
    #[classattr]
    const PERMANENT: Self = Self::Permanent;
    #[classattr]
    const STACK_OBJECT: Self = Self::StackObject;
    #[classattr]
    const CARD: Self = Self::Card;

    fn __int__(&self) -> i32 {
        *self as i32
    }

    fn __index__(&self) -> i32 {
        *self as i32
    }
}

impl From<StackTargetKindData> for StackTargetKindEnum {
    fn from(value: StackTargetKindData) -> Self {
        match value {
            StackTargetKindData::Player => Self::Player,
            StackTargetKindData::Permanent => Self::Permanent,
            StackTargetKindData::StackObject => Self::StackObject,
            StackTargetKindData::Card => Self::Card,
        }
    }
}

impl From<StackTargetKindEnum> for StackTargetKindData {
    fn from(value: StackTargetKindEnum) -> Self {
        match value {
            StackTargetKindEnum::Player => Self::Player,
            StackTargetKindEnum::Permanent => Self::Permanent,
            StackTargetKindEnum::StackObject => Self::StackObject,
            StackTargetKindEnum::Card => Self::Card,
        }
    }
}

#[pyclass(name = "Player")]
#[derive(Clone)]
pub struct PyPlayer {
    #[pyo3(get, set)]
    pub player_index: i32,
    #[pyo3(get, set)]
    pub id: i32,
    #[pyo3(get, set)]
    pub is_agent: bool,
    #[pyo3(get, set)]
    pub is_active: bool,
    #[pyo3(get, set)]
    pub life: i32,
    #[pyo3(get, set)]
    pub counters: BTreeMap<String, i32>,
    #[pyo3(get, set)]
    pub zone_counts: Vec<i32>,
    #[pyo3(get, set)]
    pub graveyard_lessons: i32,
    #[pyo3(get)]
    pub known_hand: BTreeMap<u32, u32>,
    #[pyo3(get)]
    pub known_library: BTreeMap<u32, u32>,
    /// Decklist counts by definition; `None` when the opponent's decklist is
    /// closed to this observation's viewer.
    #[pyo3(get)]
    pub main_counts: Option<BTreeMap<u32, u32>>,
    #[pyo3(get)]
    pub unseen_counts: Option<BTreeMap<u32, u32>>,
    #[pyo3(get)]
    pub sideboard_counts: Option<BTreeMap<u32, u32>>,
    #[pyo3(get)]
    pub remaining_sideboard_counts: Option<BTreeMap<u32, u32>>,
    #[pyo3(get, set)]
    pub keeps_red_mana: bool,
    /// What this player has done this turn.
    #[pyo3(get, set)]
    pub turn_history: PlayerTurnHistory,
    #[pyo3(get, set)]
    pub noncombat_damage_taken_last_turn: u32,
    /// Spells this player cast this turn.
    #[pyo3(get, set)]
    pub spells_cast: u32,
    #[pyo3(get, set)]
    pub spells_cast_last_turn: u32,
    #[pyo3(get, set)]
    pub extra_turns: u32,
    #[pyo3(get, set)]
    pub extra_turns_begun: u32,
    #[pyo3(get, set)]
    pub cast_in_earlier_turn: bool,
    #[pyo3(get, set)]
    pub additional_combats: u32,
    #[pyo3(get, set)]
    pub additional_upkeep_steps: u32,
    #[pyo3(get, set)]
    pub additional_end_steps: u32,
    #[pyo3(get, set)]
    pub no_maximum_hand_size: bool,
    #[pyo3(get, set)]
    pub enduring_story: bool,
    #[pyo3(get, set)]
    pub speed: u8,
    #[pyo3(get, set)]
    pub hexproof: bool,
    #[pyo3(get, set)]
    pub combat_mana: i32,
    #[pyo3(get)]
    pub mana: [i32; 6],
    #[pyo3(get)]
    pub lesson_mana: [i32; 6],
    #[pyo3(get)]
    pub restricted_mana: Vec<PyRestrictedMana>,
    /// Pooled mana with a spend effect or combat expiry, by class.
    #[pyo3(get)]
    pub pooled_mana_classes: Vec<PyPooledManaClass>,
    spent_graveyard_types: Vec<(u32, crate::state::card::CardType)>,
    /// Each source that dealt this player combat damage this turn, as it was
    /// then: its shown definition's registry key and whether it was legendary.
    #[pyo3(get)]
    pub combat_damage_sources: Vec<(Option<i32>, bool)>,
    /// Player id whose next turn ends this player's hand-only casting.
    #[pyo3(get)]
    pub hand_only_until: Option<i32>,
    /// Continuous effects on this player, in timestamp order.
    #[pyo3(get, set)]
    pub effects: Vec<PyContinuousEffect>,
}

#[pymethods]
impl PyPlayer {
    #[getter]
    fn spent_graveyard_types(&self) -> Vec<(u32, String)> {
        self.spent_graveyard_types
            .iter()
            .map(|(source, kind)| (*source, format!("{kind:?}")))
            .collect()
    }
}

/// One continuous-effect record on a player or permanent.
#[pyclass(name = "ContinuousEffect")]
#[derive(Clone, Default)]
pub struct PyContinuousEffect {
    #[pyo3(get, set)]
    pub program: Vec<(u16, i32)>,
    #[pyo3(get, set)]
    pub description: Option<String>,
    #[pyo3(get, set)]
    pub modification: String,
    #[pyo3(get, set)]
    pub power: Option<i32>,
    #[pyo3(get, set)]
    pub toughness: Option<i32>,
    #[pyo3(get, set)]
    pub amount: Option<i32>,
    #[pyo3(get, set)]
    pub keywords: Vec<String>,
    #[pyo3(get, set)]
    pub subtypes: Vec<String>,
    #[pyo3(get, set)]
    pub color: Option<String>,
    #[pyo3(get, set)]
    pub duration: String,
    #[pyo3(get, set)]
    pub source_registry_key: Option<i32>,
    #[pyo3(get, set)]
    pub source_name: Option<String>,
    #[pyo3(get, set)]
    pub timestamp: i32,
}

#[pymethods]
impl PyContinuousEffect {
    #[new]
    fn py_new() -> Self {
        Self::default()
    }
}

impl From<ContinuousEffectData> for PyContinuousEffect {
    fn from(value: ContinuousEffectData) -> Self {
        Self {
            program: value.program,
            description: value.description,
            modification: value.modification,
            power: value.power,
            toughness: value.toughness,
            amount: value.amount,
            keywords: value.keywords,
            subtypes: value.subtypes,
            color: value.color,
            duration: value.duration,
            source_registry_key: value.source_registry_key,
            source_name: value.source_name,
            timestamp: value.timestamp,
        }
    }
}

impl From<PyContinuousEffect> for ContinuousEffectData {
    fn from(value: PyContinuousEffect) -> Self {
        Self {
            program: value.program,
            description: value.description,
            modification: value.modification,
            power: value.power,
            toughness: value.toughness,
            amount: value.amount,
            keywords: value.keywords,
            subtypes: value.subtypes,
            color: value.color,
            duration: value.duration,
            source_registry_key: value.source_registry_key,
            source_name: value.source_name,
            timestamp: value.timestamp,
        }
    }
}

/// The copy effect that made a permanent a copy: the printed definition at
/// the root of the copy chain and the exceptions in its copiable values.
#[pyclass(name = "CopyEffect")]
#[derive(Clone, Default)]
pub struct PyCopyEffect {
    #[pyo3(get, set)]
    pub registry_key: i32,
    #[pyo3(get, set)]
    pub name: String,
    #[pyo3(get, set)]
    pub exceptions: Vec<PyContinuousEffect>,
}

#[pymethods]
impl PyCopyEffect {
    #[new]
    fn py_new() -> Self {
        Self::default()
    }
}

impl From<CopyData> for PyCopyEffect {
    fn from(value: CopyData) -> Self {
        Self {
            registry_key: value.registry_key,
            name: value.name,
            exceptions: value.exceptions.into_iter().map(Into::into).collect(),
        }
    }
}

impl From<PyCopyEffect> for CopyData {
    fn from(value: PyCopyEffect) -> Self {
        Self {
            registry_key: value.registry_key,
            name: value.name,
            exceptions: value.exceptions.into_iter().map(Into::into).collect(),
        }
    }
}

/// Mana spendable only on the named spell or ability-source subtypes, or
/// (`except_nonartifact_spells`) on anything but nonartifact spells.
#[pyclass(name = "RestrictedMana")]
#[derive(Clone)]
pub struct PyRestrictedMana {
    #[pyo3(get)]
    pub spells: Vec<String>,
    #[pyo3(get)]
    pub abilities: Vec<String>,
    #[pyo3(get)]
    pub except_nonartifact_spells: bool,
    #[pyo3(get)]
    pub mana: [i32; 6],
}

/// Pooled mana of one class with a spend effect or non-step expiry: its
/// qualifiers, amounts by W/U/B/R/G/C and learning-token program.
#[pyclass(name = "PooledManaClass")]
#[derive(Clone)]
pub struct PyPooledManaClass {
    #[pyo3(get)]
    pub combat: bool,
    #[pyo3(get)]
    pub expiry: String,
    #[pyo3(get)]
    pub restriction: Option<String>,
    #[pyo3(get)]
    pub effect: Option<String>,
    #[pyo3(get)]
    pub mana: [i32; 6],
    #[pyo3(get)]
    pub program: Vec<(u16, i32)>,
}

impl From<PooledManaClassData> for PyPooledManaClass {
    fn from(value: PooledManaClassData) -> Self {
        Self {
            combat: value.combat,
            expiry: value.expiry,
            restriction: value.restriction,
            effect: value.effect,
            mana: value.mana,
            program: value.program,
        }
    }
}

impl From<PyPooledManaClass> for PooledManaClassData {
    fn from(value: PyPooledManaClass) -> Self {
        Self {
            combat: value.combat,
            expiry: value.expiry,
            restriction: value.restriction,
            effect: value.effect,
            mana: value.mana,
            program: value.program,
        }
    }
}

impl From<RestrictedManaData> for PyRestrictedMana {
    fn from(value: RestrictedManaData) -> Self {
        Self {
            spells: value.spells,
            abilities: value.abilities,
            except_nonartifact_spells: value.except_nonartifact_spells,
            mana: value.mana,
        }
    }
}

impl From<PyRestrictedMana> for RestrictedManaData {
    fn from(value: PyRestrictedMana) -> Self {
        Self {
            spells: value.spells,
            abilities: value.abilities,
            except_nonartifact_spells: value.except_nonartifact_spells,
            mana: value.mana,
        }
    }
}

impl From<PlayerData> for PyPlayer {
    fn from(value: PlayerData) -> Self {
        Self {
            player_index: value.player_index,
            id: value.id,
            is_agent: value.is_agent,
            is_active: value.is_active,
            life: value.life,
            counters: value.counters,
            zone_counts: value.zone_counts.to_vec(),
            graveyard_lessons: value.graveyard_lessons,
            known_hand: value.known_hand,
            known_library: value.known_library,
            main_counts: value.main_counts,
            unseen_counts: value.unseen_counts,
            sideboard_counts: value.sideboard_counts,
            remaining_sideboard_counts: value.remaining_sideboard_counts,
            keeps_red_mana: value.keeps_red_mana,
            turn_history: value.turn_history,
            noncombat_damage_taken_last_turn: value.noncombat_damage_taken_last_turn,
            spells_cast: value.spells_cast,
            spells_cast_last_turn: value.spells_cast_last_turn,
            extra_turns: value.extra_turns,
            extra_turns_begun: value.extra_turns_begun,
            cast_in_earlier_turn: value.cast_in_earlier_turn,
            additional_combats: value.additional_combats,
            additional_upkeep_steps: value.additional_upkeep_steps,
            additional_end_steps: value.additional_end_steps,
            hexproof: value.hexproof,
            no_maximum_hand_size: value.no_maximum_hand_size,
            enduring_story: value.enduring_story,
            speed: value.speed,
            combat_mana: value.combat_mana,
            mana: value.mana,
            lesson_mana: value.lesson_mana,
            restricted_mana: value.restricted_mana.into_iter().map(Into::into).collect(),
            pooled_mana_classes: value
                .pooled_mana_classes
                .into_iter()
                .map(Into::into)
                .collect(),
            spent_graveyard_types: value.spent_graveyard_types,
            combat_damage_sources: value.combat_damage_sources,
            hand_only_until: value.hand_only_until,
            effects: value.effects.into_iter().map(Into::into).collect(),
        }
    }
}

impl From<PyPlayer> for PlayerData {
    fn from(value: PyPlayer) -> Self {
        let mut zone_counts = [0_i32; 7];
        for (index, out) in zone_counts.iter_mut().enumerate() {
            *out = value.zone_counts.get(index).copied().unwrap_or(0);
        }

        Self {
            player_index: value.player_index,
            id: value.id,
            is_agent: value.is_agent,
            is_active: value.is_active,
            life: value.life,
            counters: value.counters,
            zone_counts,
            graveyard_lessons: value.graveyard_lessons,
            known_hand: value.known_hand,
            known_library: value.known_library,
            main_counts: value.main_counts,
            unseen_counts: value.unseen_counts,
            sideboard_counts: value.sideboard_counts,
            remaining_sideboard_counts: value.remaining_sideboard_counts,
            keeps_red_mana: value.keeps_red_mana,
            turn_history: value.turn_history,
            noncombat_damage_taken_last_turn: value.noncombat_damage_taken_last_turn,
            spells_cast: value.spells_cast,
            spells_cast_last_turn: value.spells_cast_last_turn,
            extra_turns: value.extra_turns,
            extra_turns_begun: value.extra_turns_begun,
            cast_in_earlier_turn: value.cast_in_earlier_turn,
            additional_combats: value.additional_combats,
            additional_upkeep_steps: value.additional_upkeep_steps,
            additional_end_steps: value.additional_end_steps,
            hexproof: value.hexproof,
            no_maximum_hand_size: value.no_maximum_hand_size,
            enduring_story: value.enduring_story,
            speed: value.speed,
            combat_mana: value.combat_mana,
            mana: value.mana,
            lesson_mana: value.lesson_mana,
            restricted_mana: value.restricted_mana.into_iter().map(Into::into).collect(),
            pooled_mana_classes: value
                .pooled_mana_classes
                .into_iter()
                .map(Into::into)
                .collect(),
            spent_graveyard_types: value.spent_graveyard_types,
            combat_damage_sources: value.combat_damage_sources,
            hand_only_until: value.hand_only_until,
            effects: value.effects.into_iter().map(Into::into).collect(),
        }
    }
}

#[pyclass(name = "Turn")]
#[derive(Clone)]
pub struct PyTurn {
    #[pyo3(get, set)]
    pub creature_died_this_turn: bool,
    /// Read and written as `"day"`, `"night"`, or None while it is neither
    /// (CR 732.1).
    pub day_night: Option<DayNight>,
    #[pyo3(get, set)]
    pub turn_number: i32,
    #[pyo3(get, set)]
    pub phase: PhaseEnum,
    #[pyo3(get, set)]
    pub step: StepEnum,
    #[pyo3(get, set)]
    pub active_player_id: i32,
    #[pyo3(get, set)]
    pub agent_player_id: i32,
    #[pyo3(get, set)]
    pub last_turn_player_id: Option<i32>,
}

#[pymethods]
impl PyTurn {
    #[getter]
    fn day_night(&self) -> Option<&'static str> {
        self.day_night.map(DayNight::name)
    }

    #[setter]
    fn set_day_night(&mut self, value: Option<String>) -> PyResult<()> {
        self.day_night = value
            .map(|name| {
                DayNight::from_name(&name).ok_or_else(|| {
                    PyValueError::new_err(format!(
                        "day_night must be \"day\", \"night\" or None, not {name:?}"
                    ))
                })
            })
            .transpose()?;
        Ok(())
    }
}

impl From<TurnData> for PyTurn {
    fn from(value: TurnData) -> Self {
        Self {
            creature_died_this_turn: value.creature_died_this_turn,
            day_night: value.day_night,
            turn_number: value.turn_number as i32,
            phase: value.phase.into(),
            step: value.step.into(),
            active_player_id: value.active_player_id,
            agent_player_id: value.agent_player_id,
            last_turn_player_id: value.last_turn_player_id,
        }
    }
}

impl From<PyTurn> for TurnData {
    fn from(value: PyTurn) -> Self {
        Self {
            creature_died_this_turn: value.creature_died_this_turn,
            day_night: value.day_night,
            turn_number: value.turn_number.max(0) as u32,
            phase: value.phase.into(),
            step: value.step.into(),
            active_player_id: value.active_player_id,
            agent_player_id: value.agent_player_id,
            last_turn_player_id: value.last_turn_player_id,
        }
    }
}

#[pyclass(name = "CardTypes")]
#[derive(Clone)]
pub struct PyCardTypes {
    #[pyo3(get, set)]
    pub is_castable: bool,
    #[pyo3(get, set)]
    pub is_permanent: bool,
    #[pyo3(get, set)]
    pub is_non_land_permanent: bool,
    #[pyo3(get, set)]
    pub is_non_creature_permanent: bool,
    #[pyo3(get, set)]
    pub is_spell: bool,
    #[pyo3(get, set)]
    pub is_creature: bool,
    #[pyo3(get, set)]
    pub is_land: bool,
    #[pyo3(get, set)]
    pub is_planeswalker: bool,
    #[pyo3(get, set)]
    pub is_enchantment: bool,
    #[pyo3(get, set)]
    pub is_artifact: bool,
    #[pyo3(get, set)]
    pub is_kindred: bool,
    #[pyo3(get, set)]
    pub is_battle: bool,
}

impl From<CardTypeData> for PyCardTypes {
    fn from(value: CardTypeData) -> Self {
        Self {
            is_castable: value.is_castable,
            is_permanent: value.is_permanent,
            is_non_land_permanent: value.is_non_land_permanent,
            is_non_creature_permanent: value.is_non_creature_permanent,
            is_spell: value.is_spell,
            is_creature: value.is_creature,
            is_land: value.is_land,
            is_planeswalker: value.is_planeswalker,
            is_enchantment: value.is_enchantment,
            is_artifact: value.is_artifact,
            is_kindred: value.is_kindred,
            is_battle: value.is_battle,
        }
    }
}

// One getter/setter per keyword, expanded from the keyword declaration.
macro_rules! py_keywords {
    ($( $(#[$meta:meta])* $variant:ident => $name:ident ),+ $(,)?) => {
        #[pyclass(name = "Keywords")]
        #[derive(Clone)]
        pub struct PyKeywords {
            $( $(#[$meta])* #[pyo3(get, set)] pub $name: bool, )+
        }

        impl From<KeywordData> for PyKeywords {
            fn from(value: KeywordData) -> Self {
                Self { $( $name: value.has(Keyword::$variant), )+ }
            }
        }

        impl From<PyKeywords> for KeywordData {
            fn from(value: PyKeywords) -> Self {
                let mut keywords = Keywords::default();
                $( if value.$name { keywords.insert(Keyword::$variant); } )+
                KeywordData(keywords)
            }
        }
    };
}
crate::state::for_each_keyword!(py_keywords);

/// Every keyword's serialized name in declaration order, and how many lead
/// with fixed policy columns; the rest are open keyword facts.
#[pyfunction]
fn _keyword_names() -> (Vec<&'static str>, usize) {
    (
        Keyword::NAMES.to_vec(),
        crate::agent::observation::KEYWORD_COUNT,
    )
}

#[pyclass(name = "ManaCost")]
#[derive(Clone)]
pub struct PyManaCost {
    #[pyo3(get)]
    pub hybrid: Vec<(u8, u8)>,
    #[pyo3(get)]
    pub monocolored_hybrid: Vec<u8>,
    #[pyo3(get)]
    pub phyrexian: [u8; 5],
    #[pyo3(get)]
    pub phyrexian_any: u8,
    #[pyo3(get, set)]
    pub cost: Vec<i32>,
    #[pyo3(get, set)]
    pub mana_value: i32,
    /// Number of {X} symbols; `mana_value` counts none of them (CR 202.3e).
    #[pyo3(get)]
    pub x: u8,
}

impl From<ManaCost> for PyManaCost {
    fn from(value: ManaCost) -> Self {
        Self {
            monocolored_hybrid: value
                .monocolored_hybrid()
                .iter()
                .map(|&color| color as u8)
                .collect(),
            hybrid: value
                .hybrid
                .iter()
                .map(|pip| (pip[0] as u8, pip[1] as u8))
                .collect(),
            cost: value.cost[..6].iter().map(|v| i32::from(*v)).collect(),
            mana_value: i32::from(value.mana_value),
            phyrexian: value.phyrexian,
            phyrexian_any: value.phyrexian_any,
            x: value.x,
        }
    }
}

#[pyclass(name = "ObservationCharacteristics", frozen)]
#[derive(Clone)]
pub struct PyObservationCharacteristics {
    data: CharacteristicsData,
}
#[pymethods]
impl PyObservationCharacteristics {
    #[getter]
    fn name(&self) -> String {
        self.data.name.clone()
    }
    #[getter]
    fn text_box(&self) -> &str {
        &self.data.text_box
    }
    #[getter]
    fn power(&self) -> i32 {
        self.data.power
    }
    #[getter]
    fn printed_loyalty(&self) -> Option<i32> {
        self.data.printed_loyalty
    }
    #[getter]
    fn toughness(&self) -> i32 {
        self.data.toughness
    }
    #[getter]
    fn is_legendary(&self) -> bool {
        self.data.is_legendary
    }
    #[getter]
    fn is_ally(&self) -> bool {
        self.data.is_ally
    }
    #[getter]
    fn is_lesson(&self) -> bool {
        self.data.is_lesson
    }
    #[getter]
    fn ward_cost(&self) -> i32 {
        self.data.ward_cost
    }
    #[getter]
    fn ward_life(&self) -> i32 {
        self.data.ward_life
    }
    #[getter]
    fn ward_program(&self) -> Vec<(u16, i32)> {
        self.data.ward_program.clone()
    }
    #[getter]
    fn kicker_cost(&self) -> i32 {
        self.data.kicker_cost
    }
    #[getter]
    fn card_types(&self) -> PyCardTypes {
        self.data.card_types.clone().into()
    }
    #[getter]
    fn keywords(&self) -> PyKeywords {
        self.data.keywords.clone().into()
    }
    #[getter]
    fn mana_cost(&self) -> PyManaCost {
        self.data.mana_cost.clone().into()
    }
}

#[pyclass(name = "Card")]
#[derive(Clone)]
pub struct PyCard {
    pub data: CardData,
}
#[pymethods]
impl PyCard {
    #[getter]
    fn zone(&self) -> ZoneEnum {
        self.data.zone.into()
    }
    #[setter]
    fn set_zone(&mut self, value: ZoneEnum) {
        self.data.zone = value.into();
    }
    #[getter]
    fn owner_id(&self) -> i32 {
        self.data.owner_id
    }
    #[setter]
    fn set_owner_id(&mut self, value: i32) {
        self.data.owner_id = value;
    }
    #[getter]
    fn id(&self) -> i32 {
        self.data.id
    }
    #[setter]
    fn set_id(&mut self, value: i32) {
        self.data.id = value;
    }
    #[getter]
    fn registry_key(&self) -> i32 {
        self.data.registry_key
    }
    #[setter]
    fn set_registry_key(&mut self, value: i32) {
        self.data.registry_key = value;
    }
    #[getter]
    fn is_token(&self) -> bool {
        self.data.is_token
    }
    #[setter]
    fn set_is_token(&mut self, value: bool) {
        self.data.is_token = value;
    }
    #[getter]
    fn face_down(&self) -> bool {
        self.data.face_down
    }
    #[setter]
    fn set_face_down(&mut self, value: bool) {
        self.data.face_down = value;
    }
    #[getter]
    fn cast_permissions(&self) -> Vec<PyCastPermission> {
        self.data
            .cast_permissions
            .iter()
            .cloned()
            .map(Into::into)
            .collect()
    }
    #[getter]
    fn x(&self) -> Option<i32> {
        self.data.x
    }
    #[setter]
    fn set_x(&mut self, value: Option<i32>) {
        self.data.x = value;
    }
    #[getter]
    #[allow(clippy::wrong_self_convention)]
    fn from_battlefield_this_turn(&self) -> bool {
        self.data.from_battlefield_this_turn
    }
    #[setter]
    fn set_from_battlefield_this_turn(&mut self, value: bool) {
        self.data.from_battlefield_this_turn = value;
    }
    #[getter]
    fn put_into_graveyard_this_turn(&self) -> bool {
        self.data.put_into_graveyard_this_turn
    }
    #[setter]
    fn set_put_into_graveyard_this_turn(&mut self, value: bool) {
        self.data.put_into_graveyard_this_turn = value;
    }
    #[getter]
    fn discarded_this_turn(&self) -> bool {
        self.data.discarded_this_turn
    }
    #[setter]
    fn set_discarded_this_turn(&mut self, value: bool) {
        self.data.discarded_this_turn = value;
    }

    #[getter]
    fn drawn_this_turn(&self) -> bool {
        self.data.drawn_this_turn
    }

    #[setter]
    fn set_drawn_this_turn(&mut self, value: bool) {
        self.data.drawn_this_turn = value;
    }
    /// The creature type an emblem was created with.
    #[getter]
    fn chosen_creature_type(&self) -> Option<String> {
        self.data.chosen_creature_type.clone()
    }
    #[setter]
    fn set_chosen_creature_type(&mut self, value: Option<String>) {
        self.data.chosen_creature_type = value;
    }
    /// Effective colors when a global effect adds one (CR 613.1e).
    #[getter]
    fn colors(&self) -> Option<Vec<String>> {
        self.data.colors.clone()
    }
    #[setter]
    fn set_colors(&mut self, value: Option<Vec<String>>) {
        self.data.colors = value;
    }
    /// Counters on the card off the battlefield, by kind name.
    #[getter]
    fn counters(&self) -> BTreeMap<String, i32> {
        self.data.counters.clone()
    }
    #[setter]
    fn set_counters(&mut self, value: BTreeMap<String, i32>) {
        self.data.counters = value;
    }
    #[getter]
    fn characteristics(&self) -> PyObservationCharacteristics {
        PyObservationCharacteristics {
            data: self.data.characteristics.clone(),
        }
    }
}

/// A public permission to play a card in its current zone; see `CastPermissionData`.
#[pyclass(name = "CastPermission")]
#[derive(Clone)]
pub struct PyCastPermission {
    #[pyo3(get)]
    pub player_id: i32,
    #[pyo3(get)]
    pub cost: Option<PyManaCost>,
    #[pyo3(get)]
    pub this_turn: bool,
    #[pyo3(get)]
    pub through_next_turn: bool,
    #[pyo3(get)]
    pub own_turn_only: bool,
    #[pyo3(get)]
    pub after_turn: Option<u32>,
    #[pyo3(get)]
    pub source_permanent_id: Option<i32>,
    #[pyo3(get)]
    pub flash: bool,
    #[pyo3(get)]
    pub any_mana: bool,
    #[pyo3(get)]
    pub waterbend: bool,
    #[pyo3(get)]
    pub foretold: bool,
    #[pyo3(get)]
    pub follows_source_controller: bool,
    #[pyo3(get)]
    pub flashback: bool,
    #[pyo3(get)]
    pub harmonize: bool,
    #[pyo3(get)]
    pub on_adventure: bool,
    #[pyo3(get)]
    pub prepared: bool,
    #[pyo3(get)]
    pub face_down: bool,
    #[pyo3(get)]
    pub play_lands: bool,
    #[pyo3(get)]
    pub pay_life: bool,
    #[pyo3(get)]
    pub put_lore_counter_on_source: bool,
    #[pyo3(get)]
    pub until_your_next_end_step: bool,
    #[pyo3(get)]
    pub one_of: bool,
    #[pyo3(get)]
    pub condition: Option<String>,
    #[pyo3(get)]
    pub cost_increase: Option<PyManaCost>,
    #[pyo3(get)]
    pub lands_enter_tapped: bool,
    #[pyo3(get)]
    pub warped: bool,
}

impl From<CastPermissionData> for PyCastPermission {
    fn from(value: CastPermissionData) -> Self {
        Self {
            player_id: value.player_id,
            cost: value.cost.map(Into::into),
            this_turn: value.this_turn,
            through_next_turn: value.through_next_turn,
            own_turn_only: value.own_turn_only,
            after_turn: value.after_turn,
            source_permanent_id: value.source_permanent_id,
            flash: value.flash,
            any_mana: value.any_mana,
            waterbend: value.waterbend,
            foretold: value.foretold,
            follows_source_controller: value.follows_source_controller,
            flashback: value.flashback,
            harmonize: value.harmonize,
            on_adventure: value.on_adventure,
            prepared: value.prepared,
            face_down: value.face_down,
            play_lands: value.play_lands,
            pay_life: value.pay_life,
            put_lore_counter_on_source: value.put_lore_counter_on_source,
            until_your_next_end_step: value.until_your_next_end_step,
            one_of: value.one_of,
            condition: value.condition,
            cost_increase: value.cost_increase.map(Into::into),
            lands_enter_tapped: value.lands_enter_tapped,
            warped: value.warped,
        }
    }
}

impl From<CardData> for PyCard {
    fn from(value: CardData) -> Self {
        Self { data: value }
    }
}

impl From<PyCard> for CardData {
    fn from(value: PyCard) -> Self {
        value.data
    }
}

#[pyclass(name = "Permanent")]
#[derive(Clone)]
pub struct PyPermanent {
    pub data: PermanentData,
}
#[pymethods]
impl PyPermanent {
    #[getter]
    fn mana_value(&self) -> u8 {
        self.data.mana_value()
    }
    /// Effective colors when a layer changes the copiable colors. An empty list means colorless.
    #[getter]
    fn colors(&self) -> Option<Vec<String>> {
        self.data.colors.clone()
    }
    #[setter]
    fn set_colors(&mut self, value: Option<Vec<String>>) {
        self.data.colors = value;
    }
    #[getter]
    fn keyword_counter_timestamps(&self) -> BTreeMap<String, i32> {
        self.data.keyword_counter_timestamps.clone()
    }
    #[setter]
    fn set_keyword_counter_timestamps(&mut self, value: BTreeMap<String, i32>) {
        self.data.keyword_counter_timestamps = value;
    }
    #[getter]
    fn back_face_up(&self) -> Option<bool> {
        self.data.back_face_up
    }
    #[setter]
    fn set_back_face_up(&mut self, value: Option<bool>) {
        self.data.back_face_up = value;
    }
    #[getter]
    fn transforms(&self) -> u32 {
        self.data.transforms
    }
    #[setter]
    fn set_transforms(&mut self, value: u32) {
        self.data.transforms = value;
    }
    #[getter]
    fn id(&self) -> i32 {
        self.data.id
    }
    #[setter]
    fn set_id(&mut self, value: i32) {
        self.data.id = value;
    }
    #[getter]
    fn registry_key(&self) -> i32 {
        self.data.registry_key
    }
    #[setter]
    fn set_registry_key(&mut self, value: i32) {
        self.data.registry_key = value;
    }
    #[getter]
    fn controller_id(&self) -> i32 {
        self.data.controller_id
    }
    #[setter]
    fn set_controller_id(&mut self, value: i32) {
        self.data.controller_id = value;
    }
    #[getter]
    fn tapped(&self) -> bool {
        self.data.tapped
    }
    #[setter]
    fn set_tapped(&mut self, value: bool) {
        self.data.tapped = value;
    }
    #[getter]
    fn damage(&self) -> i32 {
        self.data.damage
    }
    #[setter]
    fn set_damage(&mut self, value: i32) {
        self.data.damage = value;
    }
    #[getter]
    fn is_summoning_sick(&self) -> bool {
        self.data.is_summoning_sick
    }
    #[setter]
    fn set_is_summoning_sick(&mut self, value: bool) {
        self.data.is_summoning_sick = value;
    }
    #[getter]
    fn plus1_counters(&self) -> i32 {
        self.data.plus1_counters
    }
    #[setter]
    fn set_plus1_counters(&mut self, value: i32) {
        self.data.plus1_counters = value;
    }
    #[getter]
    fn cant_be_blocked_this_turn(&self) -> bool {
        self.data.cant_be_blocked_this_turn
    }
    #[setter]
    fn set_cant_be_blocked_this_turn(&mut self, value: bool) {
        self.data.cant_be_blocked_this_turn = value;
    }
    #[getter]
    fn is_animated(&self) -> bool {
        self.data.is_animated
    }
    #[setter]
    fn set_is_animated(&mut self, value: bool) {
        self.data.is_animated = value;
    }
    #[getter]
    fn has_exile_link(&self) -> bool {
        self.data.has_exile_link
    }
    #[setter]
    fn set_has_exile_link(&mut self, value: bool) {
        self.data.has_exile_link = value;
    }
    #[getter]
    fn exile_if_dies_this_turn(&self) -> bool {
        self.data.exile_if_dies_this_turn
    }
    #[setter]
    fn set_exile_if_dies_this_turn(&mut self, value: bool) {
        self.data.exile_if_dies_this_turn = value;
    }
    #[getter]
    fn blocked(&self) -> bool {
        self.data.blocked
    }
    #[getter]
    fn entry_controller_id(&self) -> Option<i32> {
        self.data.entry_controller_id
    }
    #[getter]
    fn first_strike_participant(&self) -> bool {
        self.data.first_strike_participant
    }
    #[getter]
    fn dealt_combat_damage(&self) -> bool {
        self.data.dealt_combat_damage
    }
    #[getter]
    fn attacking(&self) -> bool {
        self.data.attacking
    }
    #[setter]
    fn set_attacking(&mut self, value: bool) {
        self.data.attacking = value;
    }
    #[getter]
    fn counters_put_this_turn(&self) -> Vec<String> {
        self.data.counters_put_this_turn.clone()
    }
    #[setter]
    fn set_counters_put_this_turn(&mut self, value: Vec<String>) {
        self.data.counters_put_this_turn = value;
    }
    #[getter]
    fn exhausted_abilities(&self) -> i32 {
        self.data.exhausted_abilities
    }
    #[setter]
    fn set_exhausted_abilities(&mut self, value: i32) {
        self.data.exhausted_abilities = value;
    }

    #[getter]
    fn power_up_activations(&self) -> u32 {
        self.data.power_up_activations
    }

    #[setter]
    fn set_power_up_activations(&mut self, value: u32) {
        self.data.power_up_activations = value;
    }

    #[getter]
    fn phased_out(&self) -> bool {
        self.data.phased_out
    }

    #[setter]
    fn set_phased_out(&mut self, value: bool) {
        self.data.phased_out = value;
    }

    #[getter]
    fn designations(&self) -> Vec<String> {
        self.data.designations.clone()
    }

    #[setter]
    fn set_designations(&mut self, value: Vec<String>) {
        self.data.designations = value;
    }

    #[getter]
    fn class_level(&self) -> u8 {
        self.data.class_level
    }

    #[setter]
    fn set_class_level(&mut self, value: u8) {
        self.data.class_level = value;
    }

    #[getter]
    fn chosen_modes(&self) -> Vec<usize> {
        self.data.chosen_modes.clone()
    }

    #[setter]
    fn set_chosen_modes(&mut self, value: Vec<usize>) {
        self.data.chosen_modes = value;
    }
    #[getter]
    fn loyalty_activated_this_turn(&self) -> bool {
        self.data.loyalty_activated_this_turn
    }
    #[getter]
    fn once_each_turn_used(&self) -> i32 {
        self.data.once_each_turn_used
    }
    #[setter]
    fn set_once_each_turn_used(&mut self, value: i32) {
        self.data.once_each_turn_used = value;
    }
    #[getter]
    fn granted_firebending(&self) -> i32 {
        self.data.granted_firebending
    }
    #[setter]
    fn set_granted_firebending(&mut self, value: i32) {
        self.data.granted_firebending = value;
    }
    #[getter]
    fn chosen(&self) -> Option<String> {
        use crate::state::permanent::ValueChoice;
        self.data.chosen.as_ref().map(|choice| match choice {
            ValueChoice::Color(c) => format!("color {c:?}"),
            ValueChoice::CreatureType(s) => format!("creature type {s}"),
            ValueChoice::CardName(s) => format!("card name {s}"),
            ValueChoice::CardType(t) => format!("card type {t:?}"),
            ValueChoice::BasicLandType(s) => format!("basic land type {s}"),
            ValueChoice::Opponent(player) => format!("opponent (seat {})", player.0 + 1),
            ValueChoice::Number(number) => format!("number {number}"),
            ValueChoice::AnchorWord(word) => word.clone(),
            // Never projected here: see `chosen_permanents`.
            ValueChoice::Objects(_) => "creatures".into(),
            ValueChoice::Parity(parity) => match parity {
                crate::state::permanent::Parity::Odd => "odd".into(),
                crate::state::permanent::Parity::Even => "even".into(),
            },
        })
    }
    #[getter]
    fn temp_subtypes(&self) -> Vec<String> {
        self.data.temp_subtypes.clone()
    }
    #[setter]
    fn set_temp_subtypes(&mut self, value: Vec<String>) {
        self.data.temp_subtypes = value;
    }
    #[getter]
    fn counters(&self) -> BTreeMap<String, i32> {
        self.data.counters.clone()
    }
    #[setter]
    fn set_counters(&mut self, value: BTreeMap<String, i32>) {
        self.data.counters = value;
    }
    #[getter]
    fn attached_to(&self) -> Option<i32> {
        self.data.attached_to
    }
    #[setter]
    fn set_attached_to(&mut self, value: Option<i32>) {
        self.data.attached_to = value;
    }
    #[getter]
    fn name(&self) -> Option<String> {
        self.data.name.clone()
    }
    #[setter]
    fn set_name(&mut self, value: Option<String>) {
        self.data.name = value;
    }
    #[getter]
    fn creature_types(&self) -> Option<Vec<String>> {
        self.data.creature_types.clone()
    }
    #[setter]
    fn set_creature_types(&mut self, value: Option<Vec<String>>) {
        self.data.creature_types = value;
    }
    #[getter]
    fn is_granted_land(&self) -> bool {
        self.data.is_granted_land
    }
    #[setter]
    fn set_is_granted_land(&mut self, value: bool) {
        self.data.is_granted_land = value;
    }
    #[getter]
    fn attacked_permanent(&self) -> Option<i32> {
        self.data.attacked_permanent
    }
    #[setter]
    fn set_attacked_permanent(&mut self, value: Option<i32>) {
        self.data.attacked_permanent = value;
    }
    #[getter]
    fn blocking(&self) -> Option<i32> {
        self.data.blocking
    }
    #[setter]
    fn set_blocking(&mut self, value: Option<i32>) {
        self.data.blocking = value;
    }
    #[getter]
    fn hexproof_from(&self) -> Vec<String> {
        self.data.hexproof_from.clone()
    }
    #[getter]
    fn protection_from(&self) -> Vec<String> {
        self.data.protection_from.clone()
    }
    #[getter]
    fn landwalk(&self) -> Vec<String> {
        self.data.landwalk.clone()
    }
    #[getter]
    fn remaining_activated_abilities(&self) -> Vec<String> {
        self.data.remaining_activated_abilities.clone()
    }
    #[setter]
    fn set_remaining_activated_abilities(&mut self, value: Vec<String>) {
        self.data.remaining_activated_abilities = value;
    }
    #[getter]
    fn abilities_lost(&self) -> bool {
        self.data.abilities_lost
    }
    #[setter]
    fn set_abilities_lost(&mut self, value: bool) {
        self.data.abilities_lost = value;
    }
    #[getter]
    fn face_down(&self) -> bool {
        self.data.face_down
    }
    #[getter]
    fn combat_damage_to_players(&self) -> Vec<usize> {
        self.data.combat_damage_to_players.clone()
    }
    #[getter]
    fn damaged_permanents(&self) -> Vec<i32> {
        self.data.damaged_permanents.clone()
    }
    #[getter]
    fn crewed_vehicles(&self) -> Vec<i32> {
        self.data.crewed_vehicles.clone()
    }
    #[getter]
    fn chosen_permanents(&self) -> Vec<i32> {
        self.data.chosen_permanents.clone()
    }
    #[getter]
    fn ability_resolutions(&self) -> Vec<(usize, u32)> {
        self.data.ability_resolutions.clone()
    }
    #[getter]
    fn activation_resolutions(&self) -> Vec<(usize, u32)> {
        self.data.activation_resolutions.clone()
    }
    #[getter]
    fn used_abilities(&self) -> Vec<usize> {
        self.data.used_abilities.clone()
    }
    #[setter]
    fn set_used_abilities(&mut self, value: Vec<usize>) {
        self.data.used_abilities = value;
    }
    #[getter]
    fn attacked_this_turn(&self) -> bool {
        self.data.attacked_this_turn
    }
    #[getter]
    fn kicked(&self) -> bool {
        self.data.kicked
    }
    #[getter]
    fn cast_with(&self) -> Option<String> {
        self.data.cast_with.clone()
    }
    #[getter]
    fn entered_this_turn(&self) -> bool {
        self.data.entered_this_turn
    }
    #[getter]
    fn dealt_damage_this_turn(&self) -> bool {
        self.data.dealt_damage_this_turn
    }
    #[setter]
    fn set_dealt_damage_this_turn(&mut self, value: bool) {
        self.data.dealt_damage_this_turn = value;
    }
    #[getter]
    fn effects(&self) -> Vec<PyContinuousEffect> {
        self.data
            .effects
            .clone()
            .into_iter()
            .map(Into::into)
            .collect()
    }
    #[setter]
    fn set_effects(&mut self, value: Vec<PyContinuousEffect>) {
        self.data.effects = value.into_iter().map(Into::into).collect();
    }
    #[getter]
    fn timestamp(&self) -> Option<i32> {
        self.data.timestamp
    }
    #[setter]
    fn set_timestamp(&mut self, value: Option<i32>) {
        self.data.timestamp = value;
    }
    #[getter]
    fn copy(&self) -> Option<PyCopyEffect> {
        self.data.copy.clone().map(Into::into)
    }
    #[setter]
    fn set_copy(&mut self, value: Option<PyCopyEffect>) {
        self.data.copy = value.map(Into::into);
    }
    #[getter]
    fn characteristics(&self) -> PyObservationCharacteristics {
        PyObservationCharacteristics {
            data: self.data.characteristics.clone(),
        }
    }
    #[getter]
    fn object_id(&self) -> Option<i32> {
        self.data.object_id
    }
    #[getter]
    fn owner_id(&self) -> i32 {
        self.data.owner_id
    }
    #[getter]
    fn is_token(&self) -> bool {
        self.data.is_token
    }
}

impl From<PermanentData> for PyPermanent {
    fn from(value: PermanentData) -> Self {
        Self { data: value }
    }
}

impl From<PyPermanent> for PermanentData {
    fn from(value: PyPermanent) -> Self {
        value.data
    }
}

#[pyclass(name = "Action")]
#[derive(Clone)]
pub struct PyAction {
    #[pyo3(get, set)]
    pub description: Option<String>,
    #[pyo3(get, set)]
    pub action_type: ActionEnum,
    #[pyo3(get, set)]
    pub focus: Vec<i32>,
    #[pyo3(get, set)]
    pub declared: Option<bool>,
    #[pyo3(get, set)]
    pub mode_index: Option<usize>,
    #[pyo3(get, set)]
    pub name_definition: Option<u32>,
    #[pyo3(get, set)]
    pub name_index: Option<usize>,
    /// First and last vocabulary rows of a naming group choice.
    #[pyo3(get, set)]
    pub name_group: Option<[usize; 2]>,
    #[pyo3(get, set)]
    pub name_group_artifact_only: bool,
    #[pyo3(get, set)]
    pub ability_index: Option<usize>,
    #[pyo3(get)]
    pub continuation_index: Option<usize>,
    /// The tap pays part of the cost itself rather than making mana.
    #[pyo3(get)]
    pub pays_directly: bool,
    /// The action is a mana ability (fixed-source tap or mana activation).
    #[pyo3(get)]
    pub is_mana_ability: bool,
    /// `mode_index` is an announced number (X, a replicate count).
    #[pyo3(get)]
    pub announces_x: bool,
    /// Announced divided share assigned to the current target during `DivideAmount`.
    #[pyo3(get)]
    pub division_amount: Option<i32>,
    /// The printed spell cast: 0 front face, 1 Adventure, 2 Omen.
    #[pyo3(get)]
    pub spell_profile: u8,
    #[pyo3(get)]
    pub route_mana_value: Option<u8>,
    #[pyo3(get)]
    pub quota_type: Option<u8>,
    /// The permission a play uses (`play_route_code`); None for an ordinary hand play.
    #[pyo3(get)]
    pub play_route: Option<u8>,
}

#[pyclass(name = "EventData")]
#[derive(Clone)]
pub struct PyEventData {
    #[pyo3(get, set)]
    pub event_type: EventTypeEnum,
    #[pyo3(get, set)]
    pub source_kind: EventEntityKindEnum,
    #[pyo3(get, set)]
    pub source_id: i32,
    #[pyo3(get, set)]
    pub target_kind: EventEntityKindEnum,
    #[pyo3(get, set)]
    pub target_id: i32,
    #[pyo3(get, set)]
    pub amount: i32,
    #[pyo3(get, set)]
    pub controller_id: i32,
    #[pyo3(get, set)]
    pub from_zone: i32,
    #[pyo3(get, set)]
    pub to_zone: i32,
    #[pyo3(get, set)]
    pub source_incarnation: i32,
    #[pyo3(get, set)]
    pub target_incarnation: i32,
}

impl From<EventData> for PyEventData {
    fn from(value: EventData) -> Self {
        Self {
            event_type: match value.event_type {
                x if x == EventType::CardMoved as i32 => EventTypeEnum::CardMoved,
                x if x == EventType::DamageDealt as i32 => EventTypeEnum::DamageDealt,
                x if x == EventType::LifeChanged as i32 => EventTypeEnum::LifeChanged,
                x if x == EventType::SpellCast as i32 => EventTypeEnum::SpellCast,
                x if x == EventType::SpellResolved as i32 => EventTypeEnum::SpellResolved,
                x if x == EventType::SpellCountered as i32 => EventTypeEnum::SpellCountered,
                x if x == EventType::AbilityTriggered as i32 => EventTypeEnum::AbilityTriggered,
                x if x == EventType::CombatAttackersDeclared as i32 => {
                    EventTypeEnum::CombatAttackersDeclared
                }
                x if x == EventType::BlockersDeclared as i32 => EventTypeEnum::BlockersDeclared,
                x if x == EventType::CombatDamageDealt as i32 => EventTypeEnum::CombatDamageDealt,
                x if x == EventType::PermanentsDied as i32 => EventTypeEnum::PermanentsDied,
                x if x == EventType::CardRevealed as i32 => EventTypeEnum::CardRevealed,
                x if x == EventType::AbilityCountered as i32 => EventTypeEnum::AbilityCountered,
                _ => EventTypeEnum::TurnStarted,
            },
            source_kind: match value.source_kind {
                x if x == EventEntityKind::Card as i32 => EventEntityKindEnum::Card,
                x if x == EventEntityKind::Permanent as i32 => EventEntityKindEnum::Permanent,
                x if x == EventEntityKind::Player as i32 => EventEntityKindEnum::Player,
                x if x == EventEntityKind::Object as i32 => EventEntityKindEnum::Object,
                x if x == EventEntityKind::Definition as i32 => EventEntityKindEnum::Definition,
                _ => EventEntityKindEnum::None,
            },
            source_id: value.source_id,
            target_kind: match value.target_kind {
                x if x == EventEntityKind::Card as i32 => EventEntityKindEnum::Card,
                x if x == EventEntityKind::Permanent as i32 => EventEntityKindEnum::Permanent,
                x if x == EventEntityKind::Player as i32 => EventEntityKindEnum::Player,
                x if x == EventEntityKind::Object as i32 => EventEntityKindEnum::Object,
                x if x == EventEntityKind::Definition as i32 => EventEntityKindEnum::Definition,
                _ => EventEntityKindEnum::None,
            },
            target_id: value.target_id,
            amount: value.amount,
            controller_id: value.controller_id,
            from_zone: value.from_zone,
            to_zone: value.to_zone,
            source_incarnation: value.source_incarnation,
            target_incarnation: value.target_incarnation,
        }
    }
}

impl From<PyEventData> for EventData {
    fn from(value: PyEventData) -> Self {
        Self {
            event_type: value.event_type as i32,
            source_kind: value.source_kind as i32,
            source_id: value.source_id,
            target_kind: value.target_kind as i32,
            target_id: value.target_id,
            amount: value.amount,
            controller_id: value.controller_id,
            from_zone: value.from_zone,
            to_zone: value.to_zone,
            source_incarnation: value.source_incarnation,
            target_incarnation: value.target_incarnation,
        }
    }
}

impl From<ActionOption> for PyAction {
    fn from(value: ActionOption) -> Self {
        Self {
            action_type: value.action_type.into(),
            focus: value.focus,
            declared: value.declared,
            description: value.description,
            mode_index: value.mode_index,
            name_definition: value.name_definition,
            name_index: value.name_index,
            name_group: value.name_group,
            name_group_artifact_only: value.name_group_artifact_only,
            ability_index: value.ability_index,
            continuation_index: value.continuation_index,
            pays_directly: value.pays_directly,
            is_mana_ability: value.is_mana_ability,
            announces_x: value.announces_x,
            division_amount: value.division_amount,
            spell_profile: value.spell_profile,
            route_mana_value: value.route_mana_value,
            quota_type: value.quota_type,
            play_route: value.play_route,
        }
    }
}

impl From<PyAction> for ActionOption {
    fn from(value: PyAction) -> Self {
        Self {
            action_type: value.action_type.into(),
            focus: value.focus,
            declared: value.declared,
            description: value.description,
            mode_index: value.mode_index,
            name_definition: value.name_definition,
            name_index: value.name_index,
            name_group: value.name_group,
            name_group_artifact_only: value.name_group_artifact_only,
            ability_index: value.ability_index,
            continuation_index: value.continuation_index,
            pays_directly: value.pays_directly,
            is_mana_ability: value.is_mana_ability,
            announces_x: value.announces_x,
            division_amount: value.division_amount,
            spell_profile: value.spell_profile,
            route_mana_value: value.route_mana_value,
            quota_type: value.quota_type,
            play_route: value.play_route,
        }
    }
}

#[pyclass(name = "ActionSpace")]
#[derive(Clone)]
pub struct PyActionSpace {
    #[pyo3(get, set)]
    pub action_space_type: ActionSpaceEnum,
    #[pyo3(get, set)]
    pub actions: Vec<PyAction>,
    #[pyo3(get, set)]
    pub focus: Vec<i32>,
}

impl From<ActionSpaceData> for PyActionSpace {
    fn from(value: ActionSpaceData) -> Self {
        Self {
            action_space_type: value.action_space_type.into(),
            actions: value.actions.into_iter().map(PyAction::from).collect(),
            focus: value.focus,
        }
    }
}

impl From<PyActionSpace> for ActionSpaceData {
    fn from(value: PyActionSpace) -> Self {
        Self {
            action_space_type: value.action_space_type.into(),
            actions: value.actions.into_iter().map(ActionOption::from).collect(),
            focus: value.focus,
        }
    }
}

#[pyclass(name = "StackTarget")]
#[derive(Clone)]
pub struct PyStackTarget {
    #[pyo3(get, set)]
    pub kind: StackTargetKindEnum,
    #[pyo3(get, set)]
    pub player_id: Option<i32>,
    #[pyo3(get, set)]
    pub permanent_id: Option<i32>,
    #[pyo3(get, set)]
    pub stack_object_id: Option<i32>,
    #[pyo3(get, set)]
    pub card_id: Option<i32>,
}

impl From<StackTargetData> for PyStackTarget {
    fn from(value: StackTargetData) -> Self {
        Self {
            kind: value.kind.into(),
            player_id: value.player_id,
            permanent_id: value.permanent_id,
            stack_object_id: value.stack_object_id,
            card_id: value.card_id,
        }
    }
}

impl From<PyStackTarget> for StackTargetData {
    fn from(value: PyStackTarget) -> Self {
        Self {
            kind: value.kind.into(),
            player_id: value.player_id,
            permanent_id: value.permanent_id,
            stack_object_id: value.stack_object_id,
            card_id: value.card_id,
        }
    }
}

#[pyclass(name = "StackObject")]
#[derive(Clone)]
pub struct PyStackObject {
    pub data: StackObjectData,
}
#[pymethods]
impl PyStackObject {
    #[getter]
    fn description(&self) -> Option<String> {
        self.data.description.clone()
    }
    #[setter]
    fn set_description(&mut self, value: Option<String>) {
        self.data.description = value;
    }
    #[getter]
    fn combat_damage_to_players(&self) -> Vec<usize> {
        self.data.combat_damage_to_players.clone()
    }
    #[getter]
    fn mana_spent(&self) -> u16 {
        self.data.mana_spent
    }
    #[getter]
    fn source_power(&self) -> Option<i32> {
        self.data.source_power
    }
    #[getter]
    fn paid_amount(&self) -> Option<i32> {
        self.data.paid_amount
    }
    #[getter]
    fn ability_resolutions(&self) -> u32 {
        self.data.ability_resolutions
    }
    #[getter]
    fn stack_object_id(&self) -> i32 {
        self.data.stack_object_id
    }
    #[setter]
    fn set_stack_object_id(&mut self, value: i32) {
        self.data.stack_object_id = value;
    }
    #[getter]
    fn kind(&self) -> StackObjectKindEnum {
        self.data.kind.into()
    }
    #[setter]
    fn set_kind(&mut self, value: StackObjectKindEnum) {
        self.data.kind = value.into();
    }
    #[getter]
    fn controller_id(&self) -> i32 {
        self.data.controller_id
    }
    #[setter]
    fn set_controller_id(&mut self, value: i32) {
        self.data.controller_id = value;
    }
    #[getter]
    fn source_card_registry_key(&self) -> i32 {
        self.data.source_card_registry_key
    }
    #[setter]
    fn set_source_card_registry_key(&mut self, value: i32) {
        self.data.source_card_registry_key = value;
    }
    #[getter]
    fn source_permanent_id(&self) -> Option<i32> {
        self.data.source_permanent_id
    }
    #[setter]
    fn set_source_permanent_id(&mut self, value: Option<i32>) {
        self.data.source_permanent_id = value;
    }
    #[getter]
    fn chosen_mode(&self) -> Option<usize> {
        self.data.chosen_mode
    }
    #[setter]
    fn set_chosen_mode(&mut self, value: Option<usize>) {
        self.data.chosen_mode = value;
    }
    #[getter]
    fn ability_index(&self) -> Option<i32> {
        self.data.ability_index
    }
    #[setter]
    fn set_ability_index(&mut self, value: Option<i32>) {
        self.data.ability_index = value;
    }
    #[getter]
    fn targets(&self) -> Vec<PyStackTarget> {
        self.data
            .targets
            .clone()
            .into_iter()
            .map(Into::into)
            .collect()
    }
    #[setter]
    fn set_targets(&mut self, value: Vec<PyStackTarget>) {
        self.data.targets = value.into_iter().map(Into::into).collect();
    }
    #[getter]
    fn x(&self) -> i32 {
        self.data.x
    }
    #[setter]
    fn set_x(&mut self, value: i32) {
        self.data.set_x(value);
    }
    #[getter]
    fn granted_keywords(&self) -> Option<PyKeywords> {
        self.data.granted_keywords.clone().map(Into::into)
    }
    #[setter]
    fn set_granted_keywords(&mut self, value: Option<PyKeywords>) {
        self.data.granted_keywords = value.map(Into::into);
    }
    #[getter]
    fn cast_from_graveyard(&self) -> bool {
        self.data
            .spell
            .as_ref()
            .is_some_and(|spell| spell.cast_from_graveyard)
    }
    #[getter]
    fn kicked(&self) -> bool {
        self.data.kicked
    }
    #[setter]
    fn set_kicked(&mut self, value: bool) {
        self.data.kicked = value;
    }
    #[getter]
    fn cast_with(&self) -> Option<String> {
        self.data.cast_with.clone()
    }
    #[getter]
    fn sneak_defender(&self) -> Option<i32> {
        self.data.sneak_defender
    }
    #[getter(from_prepared)]
    fn prepared_origin(&self) -> bool {
        self.data.from_prepared
    }
    #[getter]
    fn flashback(&self) -> bool {
        self.data.flashback
    }
    #[getter]
    fn characteristics(&self) -> Option<PyObservationCharacteristics> {
        self.data
            .spell
            .as_ref()
            .map(|s| PyObservationCharacteristics {
                data: s.characteristics.clone(),
            })
    }
    #[getter]
    fn object_id(&self) -> Option<i32> {
        self.data.spell.as_ref().map(|s| s.object_id)
    }
    #[getter]
    fn owner_id(&self) -> Option<i32> {
        self.data.spell.as_ref().map(|s| s.owner_id)
    }
    #[getter]
    fn is_copy(&self) -> Option<bool> {
        self.data.spell.as_ref().map(|s| s.is_copy)
    }
    #[getter]
    fn effective_mana_value(&self) -> Option<u8> {
        self.data.effective_mana_value()
    }
    #[getter]
    fn chosen_creature_type(&self) -> Option<String> {
        self.data.chosen_creature_type.clone()
    }
    #[getter]
    fn colors(&self) -> Option<Vec<String>> {
        self.data.colors.clone()
    }
    #[getter]
    fn announced_x(&self) -> Option<i32> {
        self.data
            .spell
            .as_ref()
            .and_then(|s| s.has_announced_x.then_some(self.data.x))
    }
}

impl From<StackObjectData> for PyStackObject {
    fn from(value: StackObjectData) -> Self {
        Self { data: value }
    }
}

impl From<PyStackObject> for StackObjectData {
    fn from(value: PyStackObject) -> Self {
        value.data
    }
}

#[pyclass(name = "SideboardCard")]
#[derive(Clone)]
pub struct PySideboardCard {
    #[pyo3(get)]
    pub candidate_id: i32,
    #[pyo3(get)]
    pub owner_id: i32,
    #[pyo3(get)]
    pub registry_key: i32,
    #[pyo3(get)]
    pub name: String,
    text_box: Arc<str>,
}

#[pymethods]
impl PySideboardCard {
    #[getter]
    fn text_box(&self) -> &str {
        &self.text_box
    }
}

impl From<SideboardCardData> for PySideboardCard {
    fn from(value: SideboardCardData) -> Self {
        Self {
            candidate_id: value.candidate_id,
            owner_id: value.owner_id,
            registry_key: value.registry_key,
            name: value.name,
            text_box: value.text_box,
        }
    }
}

impl From<PySideboardCard> for SideboardCardData {
    fn from(value: PySideboardCard) -> Self {
        Self {
            candidate_id: value.candidate_id,
            owner_id: value.owner_id,
            registry_key: value.registry_key,
            name: value.name,
            text_box: value.text_box,
        }
    }
}

#[pyclass(name = "SharedEffect", frozen)]
#[derive(Clone)]
pub struct PySharedEffect {
    inner: crate::agent::shared_effects::SharedEffectData,
}

#[pymethods]
impl PySharedEffect {
    #[getter]
    fn effect(&self) -> PyContinuousEffect {
        self.inner.effect.clone().into()
    }
    #[getter]
    fn controller_id(&self) -> i32 {
        self.inner.controller_id
    }
    #[getter]
    fn source(&self) -> Option<crate::agent::shared_effects::EffectObject> {
        self.inner.source.clone()
    }
    #[getter]
    fn members(&self) -> Vec<crate::agent::shared_effects::EffectMembership> {
        self.inner.members.clone()
    }
}

#[pyclass(name = "Observation")]
#[derive(Clone)]
pub struct PyObservation {
    #[pyo3(get, set)]
    pub decklists_closed: bool,
    #[pyo3(get)]
    pub shared_effects: Option<Vec<PySharedEffect>>,
    #[pyo3(get)]
    pub continuation: Vec<crate::agent::continuation::ContinuationFrame>,
    #[pyo3(get, set)]
    pub game_over: bool,
    #[pyo3(get, set)]
    pub won: bool,
    #[pyo3(get, set)]
    pub turn: PyTurn,
    #[pyo3(get, set)]
    pub action_space: PyActionSpace,
    #[pyo3(get, set)]
    pub agent: PyPlayer,
    #[pyo3(get, set)]
    pub agent_cards: Vec<PyCard>,
    #[pyo3(get)]
    pub agent_sideboard: Vec<PySideboardCard>,
    #[pyo3(get, set)]
    pub agent_permanents: Vec<PyPermanent>,
    #[pyo3(get, set)]
    pub opponent: PyPlayer,
    #[pyo3(get, set)]
    pub opponent_cards: Vec<PyCard>,
    #[pyo3(get, set)]
    pub opponent_permanents: Vec<PyPermanent>,
    #[pyo3(get, set)]
    pub stack_objects: Vec<PyStackObject>,
    #[pyo3(get, set)]
    pub recent_events: Vec<PyEventData>,
    pub decision_memory: crate::agent::decision_memory::DecisionLog,
    pub policy_history: crate::agent::policy_history::HistoryWindow,
    /// `Observation::decision`, kept so a live observation can still be
    /// handed to the built-in heuristic.
    decision: Option<
        Box<(
            managym_engine::decision_view::DecisionHolder,
            managym_engine::decision_view::PendingPrograms,
        )>,
    >,
}

impl From<Observation> for PyObservation {
    fn from(value: Observation) -> Self {
        Self {
            shared_effects: value.shared_effects.map(|records| {
                records
                    .into_iter()
                    .map(|inner| PySharedEffect { inner })
                    .collect()
            }),
            decklists_closed: value.decklists_closed,
            game_over: value.game_over,
            won: value.won,
            turn: value.turn.into(),
            action_space: value.action_space.into(),
            agent: value.agent.into(),
            agent_cards: value.agent_cards.into_iter().map(PyCard::from).collect(),
            agent_sideboard: value
                .agent_sideboard
                .into_iter()
                .map(PySideboardCard::from)
                .collect(),
            agent_permanents: value
                .agent_permanents
                .into_iter()
                .map(PyPermanent::from)
                .collect(),
            opponent: value.opponent.into(),
            opponent_cards: value.opponent_cards.into_iter().map(PyCard::from).collect(),
            opponent_permanents: value
                .opponent_permanents
                .into_iter()
                .map(PyPermanent::from)
                .collect(),
            stack_objects: value
                .stack_objects
                .into_iter()
                .map(PyStackObject::from)
                .collect(),
            policy_history: value.policy_history,
            decision_memory: value.decision_memory,
            continuation: value.continuation,
            decision: value.decision,
            recent_events: value
                .recent_events
                .into_iter()
                .map(PyEventData::from)
                .collect(),
        }
    }
}

impl From<PyObservation> for Observation {
    fn from(value: PyObservation) -> Self {
        Self {
            shared_effects: value
                .shared_effects
                .map(|records| records.into_iter().map(|record| record.inner).collect()),
            decklists_closed: value.decklists_closed,
            game_over: value.game_over,
            won: value.won,
            turn: value.turn.into(),
            action_space: value.action_space.into(),
            agent: value.agent.into(),
            agent_cards: value.agent_cards.into_iter().map(CardData::from).collect(),
            agent_sideboard: value
                .agent_sideboard
                .into_iter()
                .map(SideboardCardData::from)
                .collect(),
            agent_permanents: value
                .agent_permanents
                .into_iter()
                .map(PermanentData::from)
                .collect(),
            opponent: value.opponent.into(),
            opponent_cards: value
                .opponent_cards
                .into_iter()
                .map(CardData::from)
                .collect(),
            opponent_permanents: value
                .opponent_permanents
                .into_iter()
                .map(PermanentData::from)
                .collect(),
            stack_objects: value
                .stack_objects
                .into_iter()
                .map(StackObjectData::from)
                .collect(),
            policy_history: value.policy_history,
            decision_memory: value.decision_memory,
            decision: value.decision,
            continuation: value.continuation,
            recent_events: value
                .recent_events
                .into_iter()
                .map(EventData::from)
                .collect(),
        }
    }
}

#[pymethods]
impl PyObservation {
    /// Frozen viewer JSON omits continuation. A retained reader may supply
    /// its separately serialized frames; neither input grants execution authority.
    #[staticmethod]
    #[pyo3(signature = (text, *, continuation_json=None))]
    fn from_json(text: &str, continuation_json: Option<&str>) -> PyResult<Self> {
        let mut observation = crate::agent::observation_json::parse_with_history(text)
            .map_err(PyValueError::new_err)?;
        if let Some(frames) = continuation_json {
            observation.continuation = parse_continuation_frames_json(frames)?;
        }
        Ok(Self::from(observation))
    }

    fn decision_memory_json(&self) -> String {
        serde_json::to_string(&self.decision_memory).expect("decision memory serializes")
    }

    fn continuation_json(&self) -> String {
        serde_json::to_string(&self.continuation).expect("continuation serializes")
    }

    fn validate(&self) -> bool {
        Observation::from(self.clone()).validate()
    }

    #[allow(non_snake_case)]
    fn toJSON(&self) -> String {
        Observation::from(self.clone()).to_json_with_history()
    }
}

/// Opaque origin binding. JSON is portable evidence; only this live handle can
/// authorize submission back to its originating Env and reset generation.
#[pyclass(name = "DecisionCapture", frozen)]
pub struct PyDecisionCapture {
    source: Arc<Mutex<Env>>,
    generation: u64,
    capture: crate::decision_capture::DecisionCapture,
}

#[pymethods]
impl PyDecisionCapture {
    fn to_json(&self) -> PyResult<String> {
        serde_json::to_string(&self.capture)
            .map_err(|error| PyRuntimeError::new_err(error.to_string()))
    }
}

#[pyfunction]
#[pyo3(signature = (env, offer_limit=None, *, card_frames=false))]
fn _scene(env: &PyEnv, offer_limit: Option<usize>, card_frames: bool) -> PyResult<crate::Scene> {
    let env = env
        .inner
        .lock()
        .map_err(|_| PyRuntimeError::new_err("env lock poisoned"))?;
    env.scene(offer_limit.unwrap_or(usize::MAX), card_frames)
        .map_err(|error| map_agent_err(AgentError(error.to_string())))
}

#[pyclass(name = "Env")]
pub struct PyEnv {
    pub(crate) inner: Arc<Mutex<Env>>,
    selected_guard: bool,
    prepared_lease: Option<PreparedBranchLease>,
}

#[pyfunction]
#[pyo3(signature = (decision, setup=None, *, seed=0))]
fn _build_external_position(
    py: Python<'_>,
    decision: &Bound<'_, PyAny>,
    setup: Option<&Bound<'_, PyAny>>,
    seed: u64,
) -> PyResult<(
    PyEnv,
    crate::flow::external_position::PositionPublicIds,
    crate::flow::external_position::PositionLoss,
)> {
    if let Ok(source) = decision.extract::<PyRef<'_, PyEnv>>() {
        if setup.is_some() {
            return Err(PyValueError::new_err(
                "a live Env supplies its own deck setup",
            ));
        }
        let source = Arc::clone(&source.inner);
        let (env, ids, loss) = py.allow_threads(|| {
            source
                .lock()
                .map_err(|_| PyRuntimeError::new_err("env lock poisoned"))?
                .reconstruct_external_decision(seed)
                .map_err(map_agent_err)
        })?;
        return Ok((PyEnv::from_live(env), ids, loss));
    }
    let decision = decision.extract::<String>()?;
    if decision.len() > 4 * 1024 * 1024 {
        return Err(PyValueError::new_err("external decision exceeds 4 MiB"));
    }
    let setup = game_setup(
        setup.ok_or_else(|| PyValueError::new_err("a Forge decision needs a deck setup"))?,
    )?;
    let (env, ids, loss) = py.allow_threads(|| {
        let decision = serde_json::from_str(&decision).map_err(|error| {
            PyAgentError::new_err(format!("invalid external decision: {error}"))
        })?;
        Env::from_external_position(decision, setup, seed).map_err(map_agent_err)
    })?;
    Ok((PyEnv::from_live(env), ids, loss))
}

#[pyfunction]
fn _external_announced(env: &PyEnv, stack_id: u32) -> PyResult<(usize, Vec<usize>, Vec<usize>)> {
    let env = env
        .inner
        .lock()
        .map_err(|_| PyRuntimeError::new_err("env lock poisoned"))?;
    crate::agent::env::external_announced(&env, stack_id).map_err(map_agent_err)
}

#[pyfunction]
fn _external_placed_triggers(env: &PyEnv) -> PyResult<Option<Vec<(u32, u32)>>> {
    let env = env
        .inner
        .lock()
        .map_err(|_| PyRuntimeError::new_err("env lock poisoned"))?;
    Ok(crate::agent::env::external_placed_triggers(&env))
}

#[derive(Debug, Default)]
struct PreparedBranchLeaseCounters {
    current: AtomicUsize,
    maximum: AtomicUsize,
}

#[derive(Debug)]
struct PreparedBranchLease {
    counters: Arc<PreparedBranchLeaseCounters>,
}

impl PreparedBranchLease {
    fn acquire(counters: Arc<PreparedBranchLeaseCounters>) -> Self {
        let current = counters.current.fetch_add(1, Ordering::SeqCst) + 1;
        counters.maximum.fetch_max(current, Ordering::SeqCst);
        Self { counters }
    }

    fn clone_lease(&self) -> Self {
        Self::acquire(Arc::clone(&self.counters))
    }
}

impl Drop for PreparedBranchLease {
    fn drop(&mut self) {
        self.counters.current.fetch_sub(1, Ordering::SeqCst);
    }
}

#[derive(Debug, Default, Serialize)]
struct PreparedMaterializerDiagnostics {
    space_constructions: u64,
    batch_calls: u64,
    requested_rows: u64,
    materialized_rows: u64,
    rejected_calls: u64,
    maximum_returned_batch: usize,
}

#[pyclass(name = "PreparedPossibleWorldMaterializer")]
pub struct PyPreparedPossibleWorldMaterializer {
    inner: PreparedPossibleWorldMaterializer,
    source: Arc<Mutex<Env>>,
    diagnostics: Mutex<PreparedMaterializerDiagnostics>,
    branch_leases: Arc<PreparedBranchLeaseCounters>,
}

#[pymethods]
impl PyPreparedPossibleWorldMaterializer {
    #[getter]
    fn viewer(&self) -> usize {
        self.inner.viewer()
    }

    #[getter]
    fn space_identity(&self) -> String {
        self.inner.space_identity().to_string()
    }

    #[getter]
    fn support_size(&self) -> usize {
        self.inner.support_size()
    }

    #[getter]
    fn max_batch_size(&self) -> usize {
        self.inner.max_batch_size()
    }

    #[getter]
    fn construction_count(&self) -> u64 {
        self.inner.construction_count()
    }

    fn diagnostics_json(&self) -> PyResult<String> {
        let diagnostics = self
            .diagnostics
            .lock()
            .map_err(|_| PyRuntimeError::new_err("prepared diagnostics lock poisoned"))?;
        let mut value = serde_json::to_value(&*diagnostics)
            .map_err(|error| PyRuntimeError::new_err(error.to_string()))?;
        value["current_live_prepared_branches"] =
            json!(self.branch_leases.current.load(Ordering::SeqCst));
        value["maximum_live_prepared_branches"] =
            json!(self.branch_leases.maximum.load(Ordering::SeqCst));
        serde_json::to_string(&value).map_err(|error| PyRuntimeError::new_err(error.to_string()))
    }

    #[pyo3(signature = (world_indexes, seeds, refresh_opponent_commitment=false))]
    fn materialize_indexes(
        &self,
        world_indexes: Vec<usize>,
        seeds: Vec<u64>,
        refresh_opponent_commitment: bool,
    ) -> PyResult<Vec<PyEnv>> {
        if self.branch_leases.current.load(Ordering::SeqCst) != 0 {
            let mut diagnostics = self
                .diagnostics
                .lock()
                .map_err(|_| PyRuntimeError::new_err("prepared diagnostics lock poisoned"))?;
            diagnostics.rejected_calls += 1;
            return Err(PyAgentError::new_err(
                "prepared branches from the preceding batch are still live",
            ));
        }
        {
            let mut diagnostics = self
                .diagnostics
                .lock()
                .map_err(|_| PyRuntimeError::new_err("prepared diagnostics lock poisoned"))?;
            diagnostics.batch_calls += 1;
        }

        let branches = {
            let source = self
                .source
                .lock()
                .map_err(|_| PyRuntimeError::new_err("env lock poisoned"))?;
            let before = source.possible_world_space_construction_count();
            let result = self.inner.materialize_indexes(
                &source,
                &world_indexes,
                &seeds,
                refresh_opponent_commitment,
            );
            let constructions = source.possible_world_space_construction_count() - before;
            self.diagnostics
                .lock()
                .map_err(|_| PyRuntimeError::new_err("prepared diagnostics lock poisoned"))?
                .space_constructions += constructions;
            result
        };
        let branches = match branches {
            Ok(branches) => branches,
            Err(error) => {
                let mut diagnostics = self
                    .diagnostics
                    .lock()
                    .map_err(|_| PyRuntimeError::new_err("prepared diagnostics lock poisoned"))?;
                diagnostics.rejected_calls += 1;
                return Err(map_agent_err(error));
            }
        };
        {
            let mut diagnostics = self
                .diagnostics
                .lock()
                .map_err(|_| PyRuntimeError::new_err("prepared diagnostics lock poisoned"))?;
            diagnostics.requested_rows += world_indexes.len() as u64;
            diagnostics.materialized_rows += branches.len() as u64;
            diagnostics.maximum_returned_batch =
                diagnostics.maximum_returned_batch.max(branches.len());
        }
        Ok(branches
            .into_iter()
            .map(|branch| PyEnv {
                inner: Arc::new(Mutex::new(branch)),
                selected_guard: false,
                prepared_lease: Some(PreparedBranchLease::acquire(Arc::clone(
                    &self.branch_leases,
                ))),
            })
            .collect())
    }
}

const SELECTED_BRANCH_DRIVER_ID: &str = "full_clone/current_game_v1";

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum SelectedMutationSite {
    World,
    Child,
    Leaf,
}

impl SelectedMutationSite {
    fn parse(value: &str) -> PyResult<Self> {
        match value {
            "world" => Ok(Self::World),
            "child" => Ok(Self::Child),
            "leaf" => Ok(Self::Leaf),
            _ => Err(PyAgentError::new_err(format!(
                "unknown selected mutation site {value:?}"
            ))),
        }
    }

    fn as_str(self) -> &'static str {
        match self {
            Self::World => "world",
            Self::Child => "child",
            Self::Leaf => "leaf",
        }
    }
}

#[derive(Clone, Debug, Default, Serialize)]
struct SelectedSiteCounts {
    world: u64,
    child: u64,
    leaf: u64,
}

impl SelectedSiteCounts {
    fn increment(&mut self, site: SelectedMutationSite) -> u64 {
        let value = match site {
            SelectedMutationSite::World => &mut self.world,
            SelectedMutationSite::Child => &mut self.child,
            SelectedMutationSite::Leaf => &mut self.leaf,
        };
        *value += 1;
        *value
    }

    fn total(&self) -> u64 {
        self.world + self.child + self.leaf
    }
}

#[derive(Clone, Debug, Default, Deserialize)]
struct SelectedPreconditions {
    offer_id: Option<u32>,
    prompt_id: Option<u64>,
    expected_revision: Option<u64>,
    authority_hash: Option<String>,
    legal_surface_hash: Option<String>,
}

#[derive(Debug)]
struct SelectedBranchRuntimeState {
    match_id: String,
    audit: bool,
    next_command_id: u64,
    next_apply_sequence: u64,
    forks: SelectedSiteCounts,
    applies: SelectedSiteCounts,
    leaf_playouts: u64,
    leaf_cap_hits: u64,
    tapes: [Vec<Value>; 3],
}

impl SelectedBranchRuntimeState {
    fn tape_mut(&mut self, site: SelectedMutationSite) -> &mut Vec<Value> {
        match site {
            SelectedMutationSite::World => &mut self.tapes[0],
            SelectedMutationSite::Child => &mut self.tapes[1],
            SelectedMutationSite::Leaf => &mut self.tapes[2],
        }
    }
}

#[pyclass(name = "SelectedBranchRuntime")]
pub struct PySelectedBranchRuntime {
    inner: Mutex<SelectedBranchRuntimeState>,
}

fn compact_search_witness(witness: &SearchStateWitness) -> Value {
    json!({
        "authority_hash": witness.authority.hash,
        "legal_surface_hash": witness.legal_surface.hash,
        "action_count": witness.legal_surface.action_count,
        "acting_viewer_hash": witness.acting_projection.hash,
        "viewer_hashes": [witness.viewers[0].hash, witness.viewers[1].hash],
        "event_boundary": witness.diagnostics.event_boundary,
        "rng_continuation": witness.diagnostics.rng_probe,
        "terminal": witness.diagnostics.terminal,
    })
}

impl PyEnv {
    pub(super) fn from_live(mut env: Env) -> Self {
        env.enable_decision_events();
        Self {
            inner: Arc::new(Mutex::new(env)),
            selected_guard: false,
            prepared_lease: None,
        }
    }

    fn reject_guarded_mutation(&self, operation: &str) -> PyResult<()> {
        if self.selected_guard {
            return Err(PyAgentError::new_err(format!(
                "selected production branch forbids {operation}; use SelectedBranchRuntime"
            )));
        }
        Ok(())
    }

    fn require_selected_guard(&self) -> PyResult<()> {
        if !self.selected_guard {
            return Err(PyAgentError::new_err(
                "SelectedBranchRuntime requires a guarded selected branch",
            ));
        }
        Ok(())
    }
}

/// Prompt-bound structured offers. The private Rust mapping remains attached
/// to the public projection, so Python can submit IDs but cannot forge engine
/// identities from presentation values.
#[pyclass(name = "DecisionSurface", frozen)]
#[derive(Clone)]
pub struct PyDecisionSurface {
    inner: DecisionSurface,
}

#[pymethods]
impl PyDecisionSurface {
    fn projection_json(&self) -> PyResult<String> {
        serde_json::to_string(self.inner.projection())
            .map_err(|error| PyRuntimeError::new_err(error.to_string()))
    }
}

#[pymethods]
impl PySelectedBranchRuntime {
    #[cfg(feature = "benchmark")]
    #[staticmethod]
    fn start_benchmark() {
        crate::benchmark_search::start();
    }

    #[cfg(feature = "benchmark")]
    #[staticmethod]
    fn finish_benchmark_json() -> PyResult<String> {
        serde_json::to_string(&crate::benchmark_search::finish())
            .map_err(|error| PyRuntimeError::new_err(error.to_string()))
    }

    #[new]
    #[pyo3(signature = (match_id, audit=false))]
    fn new(match_id: String, audit: bool) -> PyResult<Self> {
        if match_id.trim().is_empty() {
            return Err(PyAgentError::new_err(
                "selected branch match_id must not be empty",
            ));
        }
        Ok(Self {
            inner: Mutex::new(SelectedBranchRuntimeState {
                match_id,
                audit,
                next_command_id: 1,
                next_apply_sequence: 1,
                forks: SelectedSiteCounts::default(),
                applies: SelectedSiteCounts::default(),
                leaf_playouts: 0,
                leaf_cap_hits: 0,
                tapes: std::array::from_fn(|_| Vec::new()),
            }),
        })
    }

    #[getter]
    fn driver_id(&self) -> &'static str {
        SELECTED_BRANCH_DRIVER_ID
    }

    fn fork_exact(&self, source: &PyEnv, site: &str) -> PyResult<PyEnv> {
        let site = SelectedMutationSite::parse(site)?;
        let mut runtime = self
            .inner
            .lock()
            .map_err(|_| PyRuntimeError::new_err("selected runtime lock poisoned"))?;
        let source = source
            .inner
            .lock()
            .map_err(|_| PyRuntimeError::new_err("env lock poisoned"))?;
        let fork = source.selected_fork().map_err(map_agent_err)?;
        runtime.forks.increment(site);
        Ok(PyEnv {
            inner: Arc::new(Mutex::new(fork)),
            selected_guard: true,
            prepared_lease: None,
        })
    }

    fn determinize(&self, branch: &PyEnv, seed: u64, perspective: usize) -> PyResult<()> {
        branch.require_selected_guard()?;
        let mut env = branch
            .inner
            .lock()
            .map_err(|_| PyRuntimeError::new_err("env lock poisoned"))?;
        env.determinize_checked(perspective, seed)
            .map_err(map_determinize_err)
    }

    fn reseed_rollout(&self, branch: &PyEnv, seed: u64) -> PyResult<()> {
        branch.require_selected_guard()?;
        let mut env = branch
            .inner
            .lock()
            .map_err(|_| PyRuntimeError::new_err("env lock poisoned"))?;
        env.selected_reseed_rollout(seed).map_err(map_agent_err)
    }

    fn sample_policy_index(&self, branch: &PyEnv) -> PyResult<usize> {
        branch.require_selected_guard()?;
        let mut env = branch
            .inner
            .lock()
            .map_err(|_| PyRuntimeError::new_err("env lock poisoned"))?;
        env.random_action_index().map_err(map_agent_err)
    }

    #[pyo3(signature = (branch, site, policy_index, preconditions_json=None))]
    fn apply_policy_choice(
        &self,
        py: Python<'_>,
        branch: &PyEnv,
        site: &str,
        policy_index: usize,
        preconditions_json: Option<&str>,
    ) -> PyResult<(PyObservation, f64, bool, bool, PyObject, String)> {
        branch.require_selected_guard()?;
        let site = SelectedMutationSite::parse(site)?;
        let overrides = preconditions_json
            .map(serde_json::from_str::<SelectedPreconditions>)
            .transpose()
            .map_err(|error| {
                PyAgentError::new_err(format!("invalid selected preconditions: {error}"))
            })?
            .unwrap_or_default();

        let mut runtime = self
            .inner
            .lock()
            .map_err(|_| PyRuntimeError::new_err("selected runtime lock poisoned"))?;
        let mut env = branch
            .inner
            .lock()
            .map_err(|_| PyRuntimeError::new_err("env lock poisoned"))?;

        let require_identity = runtime.audit
            || overrides.authority_hash.is_some()
            || overrides.legal_surface_hash.is_some();
        #[cfg(feature = "benchmark")]
        let identity_timer = crate::benchmark_search::Timer::new("witness_construction");
        let current_identity = require_identity
            .then(|| env.selected_identity())
            .transpose()
            .map_err(map_agent_err)?;
        #[cfg(feature = "benchmark")]
        drop(identity_timer);
        #[cfg(feature = "benchmark")]
        let validation_timer = crate::benchmark_search::Timer::new("command_validation");
        let current_revision = env.selected_revision().map_err(map_agent_err)?;
        let current_offers = env.decision_surface().map_err(map_agent_err)?;
        let current_offer = current_offers
            .projection()
            .offers
            .get(policy_index)
            .ok_or_else(|| {
                PyAgentError::new_err(format!(
                    "policy lookup key {policy_index} is out of range for {} offers",
                    current_offers.projection().offers.len()
                ))
            })?;

        let expected_offer_id = overrides.offer_id.unwrap_or(current_offer.id.0);
        let expected_prompt_id = overrides.prompt_id.unwrap_or(current_revision);
        let expected_revision = overrides.expected_revision.unwrap_or(current_revision);
        let expected_authority_hash = overrides.authority_hash.as_deref().or_else(|| {
            current_identity
                .as_ref()
                .map(|identity| identity.authority.hash.as_str())
        });
        let expected_legal_hash = overrides.legal_surface_hash.as_deref().or_else(|| {
            current_identity
                .as_ref()
                .map(|identity| identity.legal_surface.hash.as_str())
        });

        if current_offer.id.0 != expected_offer_id {
            return Err(PyAgentError::new_err("offer ID precondition mismatch"));
        }
        if current_revision != expected_prompt_id {
            return Err(PyAgentError::new_err("prompt ID precondition mismatch"));
        }
        if current_revision != expected_revision {
            return Err(PyAgentError::new_err("revision precondition mismatch"));
        }
        if expected_authority_hash.is_some_and(|expected| {
            current_identity
                .as_ref()
                .is_none_or(|identity| identity.authority.hash != expected)
        }) {
            return Err(PyAgentError::new_err("authority precondition mismatch"));
        }
        if expected_legal_hash.is_some_and(|expected| {
            current_identity
                .as_ref()
                .is_none_or(|identity| identity.legal_surface.hash != expected)
        }) {
            return Err(PyAgentError::new_err("legal-surface precondition mismatch"));
        }

        // All caller preconditions are checked above while both locks are held.
        // Construct the retained Command from those validated values.
        let command_id = format!("search.{}.{}", runtime.match_id, runtime.next_command_id);
        let command = ExperienceCommand {
            command_id: CommandId(command_id),
            match_id: MatchId(runtime.match_id.clone()),
            expected_revision: Revision(expected_revision),
            prompt_id: PromptId(expected_prompt_id),
            offer_id: ExperienceOfferId(expected_offer_id),
            answers: Vec::new(),
        };
        let submission = DecisionSubmission {
            offer_id: DecisionOptionId(command.offer_id.0),
        };
        #[cfg(feature = "benchmark")]
        drop(validation_timer);
        let (observation, reward, terminated, truncated, info, native_actions) = env
            .apply_offer_submission(&current_offers, &submission)
            .map_err(map_agent_err)?;
        if native_actions != 1 {
            return Err(PyAgentError::new_err(format!(
                "selected structured apply reported {native_actions} native actions"
            )));
        }
        let post_witness = if runtime.audit {
            compact_search_witness(&env.selected_witness().map_err(map_agent_err)?)
        } else {
            Value::Null
        };

        #[cfg(feature = "benchmark")]
        let audit_timer = crate::benchmark_search::Timer::new("audit_record");
        let apply_sequence = runtime.next_apply_sequence;
        let site_sequence = runtime.applies.increment(site);
        runtime.next_apply_sequence += 1;
        runtime.next_command_id += 1;
        let record = json!({
            "site": site.as_str(),
            "policy_index": policy_index,
            "offer_id": expected_offer_id,
            "command": command,
            "source": {
                "prompt_id": expected_prompt_id,
                "expected_revision": expected_revision,
                "authority_hash": expected_authority_hash,
                "legal_surface_hash": expected_legal_hash,
            },
            "native_receipt": {
                "driver_id": SELECTED_BRANCH_DRIVER_ID,
                "apply_sequence": apply_sequence,
                "site_sequence": site_sequence,
                "accepted_apply_counter": runtime.applies.total(),
                "native_apply_count": native_actions,
                "terminal": terminated || truncated,
            },
            "post_apply_witness": post_witness,
        });
        if runtime.audit {
            runtime.tape_mut(site).push(record.clone());
        }

        let record_json = serde_json::to_string(&record)
            .map_err(|error| PyRuntimeError::new_err(error.to_string()))?;
        #[cfg(feature = "benchmark")]
        drop(audit_timer);
        #[cfg(feature = "benchmark")]
        let _conversion = crate::benchmark_search::Timer::new("returned_python_conversion");
        let py_info = info_dict_to_pydict(py, &info);
        Ok((
            PyObservation::from(observation),
            reward,
            terminated,
            truncated,
            py_info.into_any().unbind(),
            record_json,
        ))
    }

    #[pyo3(signature = (hit_cap=false))]
    fn record_leaf_playout(&self, hit_cap: bool) -> PyResult<()> {
        let mut runtime = self
            .inner
            .lock()
            .map_err(|_| PyRuntimeError::new_err("selected runtime lock poisoned"))?;
        runtime.leaf_playouts += 1;
        runtime.leaf_cap_hits += u64::from(hit_cap);
        Ok(())
    }

    fn snapshot_json(&self) -> PyResult<String> {
        let runtime = self
            .inner
            .lock()
            .map_err(|_| PyRuntimeError::new_err("selected runtime lock poisoned"))?;
        let tape_lengths = SelectedSiteCounts {
            world: runtime.tapes[0].len() as u64,
            child: runtime.tapes[1].len() as u64,
            leaf: runtime.tapes[2].len() as u64,
        };
        let reconciliation = if runtime.audit {
            runtime.applies.world == tape_lengths.world
                && runtime.applies.child == tape_lengths.child
                && runtime.applies.leaf == tape_lengths.leaf
                && runtime.applies.total() == tape_lengths.total()
        } else {
            true
        };
        serde_json::to_string(&json!({
            "driver_id": SELECTED_BRANCH_DRIVER_ID,
            "match_id": runtime.match_id,
            "audit": runtime.audit,
            "counters": {
                "forks": &runtime.forks,
                "applies": &runtime.applies,
                "marks": 0,
                "rollbacks": 0,
                "random_playouts": runtime.leaf_playouts,
                "random_playout_cap_hits": runtime.leaf_cap_hits,
                "indexed_fallbacks": 0,
            },
            "tape_lengths": tape_lengths,
            "tapes": {
                "world": &runtime.tapes[0],
                "child": &runtime.tapes[1],
                "leaf": &runtime.tapes[2],
            },
            "reconciliation": {
                "per_site_and_total": reconciliation,
                "zero_unmeasured_fallback": true,
            },
        }))
        .map_err(|error| PyRuntimeError::new_err(error.to_string()))
    }
}

#[pyfunction]
fn _observation_for_player_with_events(
    env: &PyEnv,
    player_index: usize,
) -> PyResult<PyObservation> {
    let env = env
        .inner
        .lock()
        .map_err(|_| PyRuntimeError::new_err("env lock poisoned"))?;
    env.observation_for_player_with_events(player_index)
        .map(PyObservation::from)
        .map_err(map_agent_err)
}

#[pymethods]
impl PyEnv {
    #[new]
    #[pyo3(signature = (seed=0, skip_trivial=true, enable_profiler=false, *, player_policies=None, decision_memory_include_own=false, decision_memory=false))]
    fn new(
        seed: u64,
        skip_trivial: bool,
        enable_profiler: bool,
        player_policies: Option<Vec<String>>,
        decision_memory_include_own: bool,
        decision_memory: bool,
    ) -> PyResult<Self> {
        let policies = crate::python::vector_env_bindings::parse_player_policies(player_policies)?;
        Ok(Self::from_live(
            Env::new(seed, skip_trivial, enable_profiler)
                .with_player_policies(policies)
                .with_decision_memory(decision_memory)
                .with_decision_memory_include_own(decision_memory_include_own),
        ))
    }

    fn reset(
        &self,
        py: Python<'_>,
        player_configs: Bound<'_, PyAny>,
    ) -> PyResult<(PyObservation, PyObject)> {
        let configs = game_setup(&player_configs)?;
        let (obs, info) = py.allow_threads(|| {
            self.inner
                .lock()
                .map_err(|_| PyRuntimeError::new_err("env lock poisoned"))?
                .reset(configs)
                .map_err(map_agent_err)
        })?;

        let py_dict = info_dict_to_pydict(py, &info);
        Ok((PyObservation::from(obs), py_dict.into_any().unbind()))
    }

    fn enable_statistics(&self) -> PyResult<()> {
        self.reject_guarded_mutation("Env.enable_statistics")?;
        self.inner
            .lock()
            .map_err(|_| PyRuntimeError::new_err("env lock poisoned"))?
            .enable_statistics()
            .map_err(map_agent_err)
    }

    fn statistics(&self, py: Python<'_>) -> PyResult<PyObject> {
        let summary = self
            .inner
            .lock()
            .map_err(|_| PyRuntimeError::new_err("env lock poisoned"))?
            .statistics();
        statistics_object(py, &summary, "summary")
    }

    fn take_statistics(&self, py: Python<'_>) -> PyResult<PyObject> {
        self.reject_guarded_mutation("Env.take_statistics")?;
        let summaries = self
            .inner
            .lock()
            .map_err(|_| PyRuntimeError::new_err("env lock poisoned"))?
            .take_statistics();
        statistics_object(py, &summaries, "summaries")
    }

    fn enable_profiler(&self) -> PyResult<()> {
        self.reject_guarded_mutation("Env.enable_profiler")?;
        self.inner
            .lock()
            .map_err(|_| PyRuntimeError::new_err("env lock poisoned"))?
            .set_profiler_enabled(true);
        Ok(())
    }

    fn disable_profiler(&self) -> PyResult<()> {
        self.reject_guarded_mutation("Env.disable_profiler")?;
        self.inner
            .lock()
            .map_err(|_| PyRuntimeError::new_err("env lock poisoned"))?
            .set_profiler_enabled(false);
        Ok(())
    }

    #[getter]
    fn profiler_enabled(&self) -> PyResult<bool> {
        Ok(self
            .inner
            .lock()
            .map_err(|_| PyRuntimeError::new_err("env lock poisoned"))?
            .profiler
            .is_enabled())
    }

    fn enable_exposure_capture(&self) -> PyResult<()> {
        self.reject_guarded_mutation("Env.enable_exposure_capture")?;
        self.inner
            .lock()
            .map_err(|_| PyRuntimeError::new_err("env lock poisoned"))?
            .enable_exposure_capture()
            .map_err(map_agent_err)
    }

    fn enable_card_capture(&self) -> PyResult<()> {
        self.reject_guarded_mutation("Env.enable_card_capture")?;
        self.inner
            .lock()
            .map_err(|_| PyRuntimeError::new_err("env lock poisoned"))?
            .enable_card_capture()
            .map_err(map_agent_err)
    }

    fn card_capture_json(&self) -> PyResult<String> {
        self.inner
            .lock()
            .map_err(|_| PyRuntimeError::new_err("env lock poisoned"))?
            .card_capture_json()
            .map_err(map_agent_err)
    }

    fn enable_choice_capture(&self) -> PyResult<()> {
        self.reject_guarded_mutation("Env.enable_choice_capture")?;
        self.inner
            .lock()
            .map_err(|_| PyRuntimeError::new_err("env lock poisoned"))?
            .enable_choice_capture()
            .map_err(map_agent_err)
    }

    fn committed_choices(&self) -> PyResult<Vec<(usize, usize)>> {
        self.inner
            .lock()
            .map_err(|_| PyRuntimeError::new_err("env lock poisoned"))?
            .committed_choices()
            .map(<[_]>::to_vec)
            .map_err(map_agent_err)
    }

    fn set_seed(&self, seed: u64) -> PyResult<()> {
        let mut env = self
            .inner
            .lock()
            .map_err(|_| PyRuntimeError::new_err("env lock poisoned"))?;
        env.set_seed(seed);
        Ok(())
    }

    #[pyo3(signature = (action=None))]
    fn step(
        &self,
        py: Python<'_>,
        action: Option<i64>,
    ) -> PyResult<(PyObservation, f64, bool, bool, PyObject)> {
        self.reject_guarded_mutation("Env.step(index)")?;
        let (obs, reward, terminated, truncated, info) = py.allow_threads(|| {
            self.inner
                .lock()
                .map_err(|_| PyRuntimeError::new_err("env lock poisoned"))?
                .step(action.unwrap_or(-1))
                .map_err(map_agent_err)
        })?;
        let py_dict = info_dict_to_pydict(py, &info);
        Ok((
            PyObservation::from(obs),
            reward,
            terminated,
            truncated,
            py_dict.into_any().unbind(),
        ))
    }

    /// Complete action-aligned decision surface for the current prompt.
    fn decision_surface(&self) -> PyResult<PyDecisionSurface> {
        let env = self
            .inner
            .lock()
            .map_err(|_| PyRuntimeError::new_err("env lock poisoned"))?;
        Ok(PyDecisionSurface {
            inner: env.decision_surface().map_err(map_agent_err)?,
        })
    }

    /// Read-only revision, offer, and witness context for differential audit.
    #[pyo3(signature = (include_witness=true))]
    fn search_context_json(&self, include_witness: bool) -> PyResult<String> {
        let env = self
            .inner
            .lock()
            .map_err(|_| PyRuntimeError::new_err("env lock poisoned"))?;
        let revision = env.selected_revision().map_err(map_agent_err)?;
        let witness = if include_witness {
            compact_search_witness(&env.selected_witness().map_err(map_agent_err)?)
        } else {
            Value::Null
        };
        let offers = env.decision_surface().map_err(map_agent_err)?;
        serde_json::to_string(&json!({
            "revision": revision,
            "prompt_id": revision,
            "witness": witness,
            "offers": offers.projection(),
        }))
        .map_err(|error| PyRuntimeError::new_err(error.to_string()))
    }

    /// Compact representation-neutral witness, including terminal states.
    fn search_witness_json(&self) -> PyResult<String> {
        let env = self
            .inner
            .lock()
            .map_err(|_| PyRuntimeError::new_err("env lock poisoned"))?;
        let witness = env.selected_witness().map_err(map_agent_err)?;
        serde_json::to_string(&compact_search_witness(&witness))
            .map_err(|error| PyRuntimeError::new_err(error.to_string()))
    }

    /// Canonical full-engine digest for exact differential assertions.
    fn state_digest(&self, py: Python<'_>) -> PyResult<String> {
        py.allow_threads(|| {
            self.inner
                .lock()
                .map_err(|_| PyRuntimeError::new_err("env lock poisoned"))?
                .state_digest()
                .map_err(map_agent_err)
        })
    }

    fn info(&self, py: Python<'_>) -> PyResult<PyObject> {
        let env = self
            .inner
            .lock()
            .map_err(|_| PyRuntimeError::new_err("env lock poisoned"))?;
        let py_dict = info_dict_to_pydict(py, &env.info());
        Ok(py_dict.into_any().unbind())
    }

    /// Read-only binding manifest of the catalog the current match runs on.
    /// This is deliberately not repeated on observations.
    fn content_pack_manifest(&self, py: Python<'_>) -> PyResult<PyObject> {
        let env = self
            .inner
            .lock()
            .map_err(|_| PyRuntimeError::new_err("env lock poisoned"))?;
        let manifest = env.content_pack_manifest().map_err(map_agent_err)?;

        let out = PyDict::new_bound(py);
        out.set_item("schema_version", manifest.schema_version)?;
        out.set_item("content_digest", manifest.content_digest)?;
        let definitions = PyList::empty_bound(py);
        for entry in manifest.definitions {
            let definition = PyDict::new_bound(py);
            definition.set_item("card_def_id", entry.card_def_id.0)?;
            definition.set_item("key", entry.key)?;
            definition.set_item("registry_name", entry.registry_name)?;
            definitions.append(definition)?;
        }
        out.set_item("definitions", definitions)?;
        Ok(out.into_any().unbind())
    }

    /// Number of trivial decision points auto-collapsed by `skip_trivial`
    /// since the current game began. Resets to zero on `reset`.
    fn skip_trivial_count(&self) -> PyResult<usize> {
        let env = self
            .inner
            .lock()
            .map_err(|_| PyRuntimeError::new_err("env lock poisoned"))?;
        Ok(env.skip_trivial_count())
    }

    fn export_profile_baseline(&self) -> PyResult<String> {
        let env = self
            .inner
            .lock()
            .map_err(|_| PyRuntimeError::new_err("env lock poisoned"))?;
        Ok(env.export_profile_baseline())
    }

    fn compare_profile(&self, baseline: String) -> PyResult<String> {
        let env = self
            .inner
            .lock()
            .map_err(|_| PyRuntimeError::new_err("env lock poisoned"))?;
        Ok(env.compare_profile(&baseline))
    }

    /// Apply one recorded operation at the current live boundary.
    fn _apply_intervention_json(&self, raw: &str) -> PyResult<()> {
        self.reject_guarded_mutation("Env._apply_intervention_json")?;
        self.inner
            .lock()
            .map_err(|_| PyRuntimeError::new_err("env lock poisoned"))?
            .apply_intervention_json(raw)
            .map_err(map_agent_err)
    }

    /// Remove and bind the current fingerprint if the recording issued it.
    fn _restore_frame_candidates(&self, remaining: &Bound<'_, PySet>) -> PyResult<()> {
        self.reject_guarded_mutation("Env._restore_frame_candidates")?;
        self.inner
            .lock()
            .map_err(|_| PyRuntimeError::new_err("env lock poisoned"))?
            .restore_frame_candidates(|key| {
                remaining
                    .discard(key)
                    .map_err(|e| AgentError(e.to_string()))
            })
            .map_err(map_agent_err)
    }

    /// Apply an atomic batch and return the refreshed live decision.
    fn edit_game_state(
        &self,
        py: Python<'_>,
        edits: Vec<PyGameStateEdit>,
    ) -> PyResult<PyObservation> {
        self.reject_guarded_mutation("Env.edit_game_state")?;
        let edits = PyGameStateEdit::batch(edits);
        py.allow_threads(|| {
            self.inner
                .lock()
                .map_err(|_| PyRuntimeError::new_err("env lock poisoned"))?
                .edit_game_state(edits)
                .map(PyObservation::from)
                .map_err(map_agent_err)
        })
    }

    /// Save this live boundary for independent continuations.
    fn snapshot(&self, py: Python<'_>) -> PyResult<super::snapshot_bindings::PyGameSnapshot> {
        py.allow_threads(|| {
            self.inner
                .lock()
                .map_err(|_| PyRuntimeError::new_err("env lock poisoned"))?
                .snapshot()
                .map(|s| super::snapshot_bindings::PyGameSnapshot(s.into()))
                .map_err(map_agent_err)
        })
    }

    /// Independent copy of this env (current game state cloned; stepping the
    /// clone never mutates the original). Profiling/tracking disabled.
    fn clone_env(&self) -> PyResult<PyEnv> {
        self.reject_guarded_mutation("Env.clone_env")?;
        let env = self
            .inner
            .lock()
            .map_err(|_| PyRuntimeError::new_err("env lock poisoned"))?;
        let fork = env.fork().map_err(map_agent_err)?;
        Ok(PyEnv {
            inner: Arc::new(Mutex::new(fork)),
            selected_guard: false,
            prepared_lease: self
                .prepared_lease
                .as_ref()
                .map(PreparedBranchLease::clone_lease),
        })
    }

    /// Player index holding the current decision, or None.
    fn current_agent_index(&self) -> PyResult<Option<usize>> {
        let env = self
            .inner
            .lock()
            .map_err(|_| PyRuntimeError::new_err("env lock poisoned"))?;
        Ok(env.current_agent_index())
    }

    fn _acting_player_clocks(&self) -> PyResult<Option<[i64; 3]>> {
        let env = self
            .inner
            .lock()
            .map_err(|_| PyRuntimeError::new_err("env lock poisoned"))?;
        Ok(env.acting_player_clocks())
    }

    /// Detached authoritative hand contents, including hidden information.
    fn hand_snapshot(&self, player: usize) -> PyResult<HandSnapshot> {
        let env = self
            .inner
            .lock()
            .map_err(|_| PyRuntimeError::new_err("env lock poisoned"))?;
        env.hand_snapshot(player).map_err(map_agent_err)
    }

    /// Return the current chooser's policy observation and latest viewer events.
    fn decision_observation(&self) -> PyResult<PyObservation> {
        let env = self
            .inner
            .lock()
            .map_err(|_| PyRuntimeError::new_err("env lock poisoned"))?;
        env.decision_observation()
            .map(PyObservation::from)
            .map_err(map_agent_err)
    }

    /// The decision view's board for the Academy surface projection.
    #[pyo3(name = "_decision_board")]
    fn decision_board(&self, viewer: usize) -> PyResult<PyObservation> {
        let env = self
            .inner
            .lock()
            .map_err(|_| PyRuntimeError::new_err("env lock poisoned"))?;
        Ok(PyObservation::from(
            env.decision_board(viewer).map_err(map_agent_err)?,
        ))
    }

    /// Return a fixed-viewer projection even when another player now acts.
    fn observation_for_player(&self, player_index: usize) -> PyResult<PyObservation> {
        let env = self
            .inner
            .lock()
            .map_err(|_| PyRuntimeError::new_err("env lock poisoned"))?;
        Ok(PyObservation::from(
            env.observation_for_player(player_index)
                .map_err(map_agent_err)?,
        ))
    }

    /// Read-only automatic payment plan for one offer; see `managym.payment`.
    fn payment_preview_json(
        &self,
        viewer: usize,
        revision: u64,
        fingerprint: &str,
        action_index: usize,
    ) -> PyResult<String> {
        let env = self
            .inner
            .lock()
            .map_err(|_| PyRuntimeError::new_err("env lock poisoned"))?;
        let preview = env
            .payment_preview(viewer, revision, fingerprint, action_index)
            .map_err(map_agent_err)?;
        serde_json::to_string(&preview).map_err(|error| PyRuntimeError::new_err(error.to_string()))
    }

    /// Active decision for `viewer` (defaults to the current actor), or `None`
    /// if the game is over or `viewer` is not the acting player. See `managym.decision_group`.
    #[pyo3(signature = (viewer=None))]
    fn decision(&self, py: Python<'_>, viewer: Option<usize>) -> PyResult<PyObject> {
        let decision = {
            let env = self
                .inner
                .lock()
                .map_err(|_| PyRuntimeError::new_err("env lock poisoned"))?;
            env.decision(viewer).map_err(map_agent_err)?
        };
        let Some(decision) = decision else {
            return Ok(py.None());
        };
        to_group_model(py, "parse_decision", &decision)
    }

    /// Read-only preview of a single offer id (`int`) or grouped `Choice`.
    /// Pass `at=decision.address` for optimistic concurrency. See `managym.decision_group`.
    #[pyo3(signature = (choice, *, at=None))]
    fn preview(
        &self,
        py: Python<'_>,
        choice: Bound<'_, PyAny>,
        at: Option<Bound<'_, PyAny>>,
    ) -> PyResult<PyObject> {
        let (parsed_choice, parsed_at) = parse_choice_and_address(py, choice, at)?;
        let preview = {
            let env = self
                .inner
                .lock()
                .map_err(|_| PyRuntimeError::new_err("env lock poisoned"))?;
            env.preview(parsed_at.as_ref(), &parsed_choice)
                .map_err(map_agent_err)?
        };
        to_group_model(py, "parse_preview", &preview)
    }

    /// Validate on a clone and commit a single offer id (`int`) or complete
    /// grouped `Choice` atomically, returning `(obs, reward, done, trunc, info)`.
    #[pyo3(signature = (choice, *, at=None))]
    fn submit(
        &self,
        py: Python<'_>,
        choice: Bound<'_, PyAny>,
        at: Option<Bound<'_, PyAny>>,
    ) -> PyResult<(PyObservation, f64, bool, bool, PyObject)> {
        self.reject_guarded_mutation("Env.submit")?;
        let (parsed_choice, parsed_at) = parse_choice_and_address(py, choice, at)?;
        let (obs, reward, terminated, truncated, info) = {
            let mut env = self
                .inner
                .lock()
                .map_err(|_| PyRuntimeError::new_err("env lock poisoned"))?;
            env.submit(parsed_at.as_ref(), &parsed_choice)
                .map_err(map_agent_err)?
        };
        let py_dict = info_dict_to_pydict(py, &info);
        Ok((
            PyObservation::from(obs),
            reward,
            terminated,
            truncated,
            py_dict.into_any().unbind(),
        ))
    }

    /// Shared semantic DecisionFrame for the current revision, as canonical
    /// JSON. See `managym.decision.DecisionFrame`.
    fn semantic_decision_frame_json(&self) -> PyResult<String> {
        let env = self
            .inner
            .lock()
            .map_err(|_| PyRuntimeError::new_err("env lock poisoned"))?;
        let frame = env.semantic_decision_frame().map_err(map_agent_err)?;
        serde_json::to_string(&frame).map_err(|error| PyRuntimeError::new_err(error.to_string()))
    }

    /// Tell this game's facts from now on (Academy); see
    /// `managym/src/flow/presentation.rs`.
    fn enable_presentation(&self) -> PyResult<()> {
        self.inner
            .lock()
            .map_err(|_| PyRuntimeError::new_err("env lock poisoned"))?
            .enable_presentation()
            .map_err(map_agent_err)
    }

    /// Read this viewer's committed lines without consuming the step.
    fn presentation_facts_json(&self, viewer: usize) -> PyResult<String> {
        let env = self
            .inner
            .lock()
            .map_err(|_| PyRuntimeError::new_err("env lock poisoned"))?;
        let facts = env.presentation_facts(viewer).map_err(map_agent_err)?;
        serde_json::to_string(&facts).map_err(|error| PyRuntimeError::new_err(error.to_string()))
    }

    /// Clear the step and take its boards after reading both viewers.
    fn take_presentation_positions(&self) -> PyResult<Vec<PyEnv>> {
        let positions = self
            .inner
            .lock()
            .map_err(|_| PyRuntimeError::new_err("env lock poisoned"))?
            .take_presentation_positions()
            .map_err(map_agent_err)?;
        let positions = positions
            .into_iter()
            .map(|env| PyEnv {
                inner: Arc::new(Mutex::new(env)),
                selected_guard: false,
                prepared_lease: None,
            })
            .collect();
        Ok(positions)
    }

    /// Public event identities used to explain a committed transition.
    fn presentation_subjects_json(&self) -> PyResult<String> {
        let env = self
            .inner
            .lock()
            .map_err(|_| PyRuntimeError::new_err("env lock poisoned"))?;
        let subjects = env.presentation_subjects().map_err(map_agent_err)?;
        serde_json::to_string(&subjects).map_err(|error| PyRuntimeError::new_err(error.to_string()))
    }

    fn decision_offer_subjects_json(&self, viewer: usize) -> PyResult<String> {
        let env = self
            .inner
            .lock()
            .map_err(|_| PyRuntimeError::new_err("env lock poisoned"))?;
        let subjects = env.decision_offer_subjects(viewer).map_err(map_agent_err)?;
        serde_json::to_string(&subjects).map_err(|error| PyRuntimeError::new_err(error.to_string()))
    }

    fn public_schedule_json(&self) -> PyResult<String> {
        let env = self
            .inner
            .lock()
            .map_err(|_| PyRuntimeError::new_err("env lock poisoned"))?;
        let schedule = env.public_schedule().map_err(map_agent_err)?;
        serde_json::to_string(&schedule).map_err(|error| PyRuntimeError::new_err(error.to_string()))
    }

    fn player_controls_json(&self) -> PyResult<String> {
        let env = self
            .inner
            .lock()
            .map_err(|_| PyRuntimeError::new_err("env lock poisoned"))?;
        let controls = env.player_controls().map_err(map_agent_err)?;
        serde_json::to_string(&controls).map_err(|error| PyRuntimeError::new_err(error.to_string()))
    }

    fn permanent_details_json(&self, viewer: usize) -> PyResult<String> {
        let env = self
            .inner
            .lock()
            .map_err(|_| PyRuntimeError::new_err("env lock poisoned"))?;
        let details = env.permanent_details(viewer).map_err(map_agent_err)?;
        serde_json::to_string(&details).map_err(|error| PyRuntimeError::new_err(error.to_string()))
    }

    fn decision_context_json(&self, viewer: usize) -> PyResult<String> {
        let env = self
            .inner
            .lock()
            .map_err(|_| PyRuntimeError::new_err("env lock poisoned"))?;
        let context = env.decision_context(viewer).map_err(map_agent_err)?;
        serde_json::to_string(&context).map_err(|error| PyRuntimeError::new_err(error.to_string()))
    }

    #[pyo3(signature = (viewer, history_capacity=0))]
    fn capture_decision(
        &self,
        viewer: usize,
        history_capacity: usize,
    ) -> PyResult<PyDecisionCapture> {
        let env = self
            .inner
            .lock()
            .map_err(|_| PyRuntimeError::new_err("env lock poisoned"))?;
        Ok(PyDecisionCapture {
            source: Arc::clone(&self.inner),
            generation: env.capture_generation(),
            capture: env
                .capture_decision(viewer, history_capacity)
                .map_err(map_agent_err)?,
        })
    }

    /// Validate origin and all included input facts under the same lock as the
    /// ordinary Command execution. A clone or a reset is a different authority.
    fn execute_captured_command_json(
        &self,
        capture: &PyDecisionCapture,
        command_json: &str,
    ) -> PyResult<String> {
        self.reject_guarded_mutation("Env.execute_captured_command_json")?;
        if !Arc::ptr_eq(&self.inner, &capture.source) {
            return Err(PyAgentError::new_err(
                "wrong_origin: capture belongs to another environment/branch",
            ));
        }
        let command: SemanticCommand = serde_json::from_str(command_json)
            .map_err(|error| PyAgentError::new_err(format!("invalid semantic command: {error}")))?;
        let mut env = self
            .inner
            .lock()
            .map_err(|_| PyRuntimeError::new_err("env lock poisoned"))?;
        if env.capture_generation() != capture.generation {
            return Err(PyAgentError::new_err(
                "stale_capture: environment was reset",
            ));
        }
        let current = env
            .capture_decision(
                capture.capture.observation.identity.viewer as usize,
                capture.capture.history.capacity,
            )
            .map_err(|error| PyAgentError::new_err(format!("stale_capture: {error}")))?;
        if current.digest != capture.capture.digest {
            return Err(PyAgentError::new_err(
                "stale_capture: captured input has changed",
            ));
        }
        let transition = env
            .execute_semantic_command(&command)
            .map_err(map_agent_err)?;
        serde_json::to_string(&transition)
            .map_err(|error| PyRuntimeError::new_err(error.to_string()))
    }

    /// Composite viewer-safe Observation for `viewer`, as canonical JSON.
    fn semantic_observation_json(&self, viewer: usize) -> PyResult<String> {
        let env = self
            .inner
            .lock()
            .map_err(|_| PyRuntimeError::new_err("env lock poisoned"))?;
        let observation = env.semantic_observation(viewer).map_err(map_agent_err)?;
        #[cfg(feature = "benchmark")]
        let _serialization =
            crate::benchmark_search::Timer::new("semantic/composite_serialization");
        serde_json::to_string(&observation)
            .map_err(|error| PyRuntimeError::new_err(error.to_string()))
    }

    /// Exact semantic viewer-state SHA-256, rebuilt under the Env lock.
    fn semantic_viewer_state_hash(&self, viewer: usize) -> PyResult<String> {
        let env = self
            .inner
            .lock()
            .map_err(|_| PyRuntimeError::new_err("env lock poisoned"))?;
        env.semantic_viewer_state_hash(viewer)
            .map_err(map_agent_err)
    }

    /// Viewer-safe hand-count constraints; never enumerates possible worlds.
    fn hidden_hand_constraints_json(&self, viewer: usize) -> PyResult<String> {
        let env = self
            .inner
            .lock()
            .map_err(|_| PyRuntimeError::new_err("env lock poisoned"))?;
        let projection = env.hidden_hand_constraints(viewer).map_err(map_agent_err)?;
        serde_json::to_string(&projection)
            .map_err(|error| PyRuntimeError::new_err(error.to_string()))
    }

    /// Diagnostic count of full-support constructions on this Env.
    fn possible_world_space_construction_count(&self) -> PyResult<u64> {
        let env = self
            .inner
            .lock()
            .map_err(|_| PyRuntimeError::new_err("env lock poisoned"))?;
        Ok(env.possible_world_space_construction_count())
    }

    /// Canonical viewer-relative PossibleWorldSpace as read-only JSON.
    fn possible_world_space_json(&self, viewer: usize) -> PyResult<String> {
        let env = self
            .inner
            .lock()
            .map_err(|_| PyRuntimeError::new_err("env lock poisoned"))?;
        let projection = env.possible_world_space(viewer).map_err(map_agent_err)?;
        serde_json::to_string(&projection)
            .map_err(|error| PyRuntimeError::new_err(error.to_string()))
    }

    /// Prepare one canonical space and retain this exact live root for bounded
    /// indexed materialization across inference batches.
    fn prepare_possible_world_materializer(
        &self,
        viewer: usize,
        expected_space_identity: &str,
        max_batch_size: usize,
    ) -> PyResult<PyPreparedPossibleWorldMaterializer> {
        let prepared = {
            let env = self
                .inner
                .lock()
                .map_err(|_| PyRuntimeError::new_err("env lock poisoned"))?;
            env.prepare_possible_world_materializer(viewer, expected_space_identity, max_batch_size)
                .map_err(map_agent_err)?
        };
        let diagnostics = PreparedMaterializerDiagnostics {
            space_constructions: prepared.construction_count(),
            ..PreparedMaterializerDiagnostics::default()
        };
        Ok(PyPreparedPossibleWorldMaterializer {
            inner: prepared,
            source: Arc::clone(&self.inner),
            diagnostics: Mutex::new(diagnostics),
            branch_leases: Arc::new(PreparedBranchLeaseCounters::default()),
        })
    }

    /// Evaluate one typed WorldQuery against an identity-bound canonical
    /// space and return its canonical support receipt as JSON.
    fn possible_world_support_json(
        &self,
        viewer: usize,
        space_identity: &str,
        query_json: &str,
    ) -> PyResult<String> {
        let query: crate::possible_worlds::WorldQueryWire = serde_json::from_str(query_json)
            .map_err(|error| {
                PyAgentError::new_err(format!("invalid possible-world query: {error}"))
            })?;
        let env = self
            .inner
            .lock()
            .map_err(|_| PyRuntimeError::new_err("env lock poisoned"))?;
        let receipt = env
            .possible_world_support(viewer, space_identity, query)
            .map_err(map_agent_err)?;
        serde_json::to_string(&receipt).map_err(|error| PyRuntimeError::new_err(error.to_string()))
    }

    /// Select canonical world indexes through Rules' typed query evaluator.
    fn possible_world_condition_json(
        &self,
        viewer: usize,
        space_identity: &str,
        query_json: &str,
    ) -> PyResult<String> {
        let query: crate::possible_worlds::WorldQueryWire = serde_json::from_str(query_json)
            .map_err(|error| {
                PyAgentError::new_err(format!("invalid possible-world query: {error}"))
            })?;
        let env = self
            .inner
            .lock()
            .map_err(|_| PyRuntimeError::new_err("env lock poisoned"))?;
        let receipt = env
            .possible_world_condition(viewer, space_identity, query)
            .map_err(map_agent_err)?;
        serde_json::to_string(&receipt).map_err(|error| PyRuntimeError::new_err(error.to_string()))
    }

    /// Proven opponent card counts bound to this viewer's current observation.
    fn known_decklist(&self, viewer: &Bound<'_, PyInt>) -> PyResult<KnownDecklist> {
        let viewer = viewer
            .extract::<usize>()
            .map_err(|_| PyAgentError::new_err("known_decklist: viewer out of range"))?;
        let env = self
            .inner
            .lock()
            .map_err(|_| PyRuntimeError::new_err("env lock poisoned"))?;
        env.known_decklist(viewer).map_err(map_agent_err)
    }

    /// Viewer-safe hidden-slot class requirements not covered by known_decklist(viewer).
    fn hidden_slot_classes(&self, viewer: &Bound<'_, PyInt>) -> PyResult<Vec<HiddenSlotClass>> {
        let viewer = viewer
            .extract::<usize>()
            .map_err(|_| PyAgentError::new_err("hidden_slot_classes: viewer out of range"))?;
        let env = self
            .inner
            .lock()
            .map_err(|_| PyRuntimeError::new_err("env lock poisoned"))?;
        env.hidden_slot_classes(viewer).map_err(map_agent_err)
    }

    /// Fork a search environment dealt from the viewer's proposed opponent deck.
    fn hypothesize_decklist(
        &self,
        known: &KnownDecklist,
        deck: &Deck,
        seed: u64,
    ) -> PyResult<PyEnv> {
        let env = self
            .inner
            .lock()
            .map_err(|_| PyRuntimeError::new_err("env lock poisoned"))?;
        let branch = env
            .hypothesize_decklist(known, deck, seed)
            .map_err(map_hypothesis_err)?;
        Ok(PyEnv::from_live(branch))
    }

    /// Materialize sampled definition counts against a complete public snapshot.
    fn materialize_sampled_hand(
        &self,
        viewer: usize,
        constraints_json: &str,
        hand: std::collections::BTreeMap<String, u32>,
        seed: u64,
    ) -> PyResult<PyEnv> {
        let env = self
            .inner
            .lock()
            .map_err(|_| PyRuntimeError::new_err("env lock poisoned"))?;
        let branch = env
            .materialize_sampled_hand(viewer, constraints_json, &hand, seed)
            .map_err(map_agent_err)?;
        Ok(PyEnv::from_live(branch))
    }

    /// Materialize one identity-bound canonical world into an isolated Env.
    #[pyo3(signature = (viewer, space_identity, world_index, seed, refresh_opponent_commitment=false))]
    fn materialize_possible_world(
        &self,
        viewer: usize,
        space_identity: &str,
        world_index: usize,
        seed: u64,
        refresh_opponent_commitment: bool,
    ) -> PyResult<PyEnv> {
        let env = self
            .inner
            .lock()
            .map_err(|_| PyRuntimeError::new_err("env lock poisoned"))?;
        let branch = env
            .materialize_possible_world(
                viewer,
                space_identity,
                world_index,
                seed,
                refresh_opponent_commitment,
            )
            .map_err(map_agent_err)?;
        Ok(PyEnv::from_live(branch))
    }

    /// Validate and atomically apply one revision-bound semantic Command
    /// (`{"command_id","expected_revision","offer_id","answers"}`), returning
    /// canonical JSON of `{"receipt","observation"}`. Fails closed without
    /// mutation on stale, unknown, or illegal commands.
    fn execute_semantic_command_json(&self, command_json: &str) -> PyResult<String> {
        self.reject_guarded_mutation("Env.execute_semantic_command_json")?;
        let command: SemanticCommand = serde_json::from_str(command_json)
            .map_err(|error| PyAgentError::new_err(format!("invalid semantic command: {error}")))?;
        let mut env = self
            .inner
            .lock()
            .map_err(|_| PyRuntimeError::new_err("env lock poisoned"))?;
        let transition = env
            .execute_semantic_command(&command)
            .map_err(map_agent_err)?;
        serde_json::to_string(&transition)
            .map_err(|error| PyRuntimeError::new_err(error.to_string()))
    }

    /// Apply the shared semantic Command and return the ordinary acting
    /// observation needed by Academy presentation and trace consumers.
    fn step_semantic_command(
        &self,
        py: Python<'_>,
        command_json: &str,
    ) -> PyResult<(String, PyObservation, f64, bool, bool, PyObject)> {
        self.reject_guarded_mutation("Env.step_semantic_command")?;
        let command: SemanticCommand = serde_json::from_str(command_json)
            .map_err(|error| PyAgentError::new_err(format!("invalid semantic command: {error}")))?;
        let mut env = self
            .inner
            .lock()
            .map_err(|_| PyRuntimeError::new_err("env lock poisoned"))?;
        let (transition, observation, reward, terminated, truncated, info) =
            env.step_semantic_command(&command).map_err(map_agent_err)?;
        let transition = serde_json::to_string(&transition)
            .map_err(|error| PyRuntimeError::new_err(error.to_string()))?;
        let py_dict = info_dict_to_pydict(py, &info);
        Ok((
            transition,
            PyObservation::from(observation),
            reward,
            terminated,
            truncated,
            py_dict.into_any().unbind(),
        ))
    }

    /// Cursor over committed semantic events. This is diagnostic identity,
    /// never a mutation or replay API.
    fn semantic_event_cursor(&self) -> PyResult<u64> {
        let env = self
            .inner
            .lock()
            .map_err(|_| PyRuntimeError::new_err("env lock poisoned"))?;
        env.semantic_event_cursor().map_err(map_agent_err)
    }

    fn is_game_over(&self) -> PyResult<bool> {
        let env = self
            .inner
            .lock()
            .map_err(|_| PyRuntimeError::new_err("env lock poisoned"))?;
        Ok(env.is_game_over())
    }

    fn winner_index(&self) -> PyResult<Option<usize>> {
        let env = self
            .inner
            .lock()
            .map_err(|_| PyRuntimeError::new_err("env lock poisoned"))?;
        Ok(env.winner_index())
    }

    /// Number of legal actions in the current action space.
    fn action_count(&self) -> PyResult<usize> {
        let env = self
            .inner
            .lock()
            .map_err(|_| PyRuntimeError::new_err("env lock poisoned"))?;
        env.action_count().map_err(map_agent_err)
    }

    // ------------------------------------------------------------------
    // Scenario / state-injection helpers (flow/scenario.rs).
    //
    // FOR TEST AND MEASUREMENT HARNESSES ONLY — they mutate state directly,
    // bypassing the rules engine (no events, no triggers, no costs). Used by
    // manabot/env/target_practice.py to construct mid-game positions.
    // Priority injections need scenario_refresh() once. The naming fixture
    // instead requires a pending name decision and republishes it directly.
    // ------------------------------------------------------------------

    /// Scenario harness only: install the checked-in large naming vocabulary.
    fn scenario_naming_vocabulary(&self) -> PyResult<Vec<crate::cards::names::NameCandidate>> {
        self.reject_guarded_mutation("scenario_naming_vocabulary")?;
        self.inner
            .lock()
            .map_err(|_| PyRuntimeError::new_err("env lock poisoned"))?
            .scenario_naming_vocabulary()
            .map(|names| names.iter().cloned().collect())
            .map_err(map_agent_err)
    }

    /// Scenario harness: set a player's life total directly.
    fn scenario_set_life(&self, player: usize, life: i32) -> PyResult<()> {
        let mut env = self
            .inner
            .lock()
            .map_err(|_| PyRuntimeError::new_err("env lock poisoned"))?;
        env.scenario_set_life(player, life).map_err(map_agent_err)
    }

    /// Scenario harness: move a player's entire hand to the bottom of their
    /// library.
    fn scenario_clear_hand(&self, player: usize) -> PyResult<()> {
        let mut env = self
            .inner
            .lock()
            .map_err(|_| PyRuntimeError::new_err("env lock poisoned"))?;
        env.scenario_clear_hand(player).map_err(map_agent_err)
    }

    /// Scenario harness: move one card named `name` from the player's
    /// library (or graveyard) into their hand.
    fn scenario_force_card_in_hand(&self, player: usize, name: &str) -> PyResult<()> {
        let mut env = self
            .inner
            .lock()
            .map_err(|_| PyRuntimeError::new_err("env lock poisoned"))?;
        env.scenario_force_card_in_hand(player, name)
            .map_err(map_agent_err)
    }

    /// Scenario harness: put a card named `name` onto the battlefield as a
    /// new permanent (no ETB triggers). `ready` clears summoning sickness.
    /// Returns the new permanent index.
    #[pyo3(signature = (player, name, ready=true))]
    fn scenario_force_battlefield(
        &self,
        player: usize,
        name: &str,
        ready: bool,
    ) -> PyResult<usize> {
        let mut env = self
            .inner
            .lock()
            .map_err(|_| PyRuntimeError::new_err("env lock poisoned"))?;
        env.scenario_force_battlefield(player, name, ready)
            .map_err(map_agent_err)
    }

    /// Scenario harness: recompute the current priority action space after
    /// injections and return a fresh observation.
    fn scenario_refresh(&self) -> PyResult<PyObservation> {
        let mut env = self
            .inner
            .lock()
            .map_err(|_| PyRuntimeError::new_err("env lock poisoned"))?;
        let obs = env.scenario_refresh().map_err(map_agent_err)?;
        Ok(PyObservation::from(obs))
    }

    /// Resample hidden information (opponent hand + both library orders)
    /// consistent with `perspective`'s observation. Defaults to the player
    /// holding the current decision. Public state is preserved.
    #[pyo3(signature = (seed, perspective=None))]
    fn determinize(&self, seed: u64, perspective: Option<usize>) -> PyResult<()> {
        self.reject_guarded_mutation("direct Env.determinize")?;
        let mut env = self
            .inner
            .lock()
            .map_err(|_| PyRuntimeError::new_err("env lock poisoned"))?;
        let perspective = match perspective {
            Some(p) => p,
            None => env.current_agent_index().ok_or_else(|| {
                PyRuntimeError::new_err("determinize: no current decision player")
            })?,
        };
        env.determinize_checked(perspective, seed)
            .map_err(map_determinize_err)
    }

    /// Play both sides uniformly-random-legal to terminal from the current
    /// state. Returns the winner index, or None on draw / step cap.
    #[pyo3(signature = (seed, max_steps=2000))]
    fn random_playout(
        &self,
        py: Python<'_>,
        seed: u64,
        max_steps: usize,
    ) -> PyResult<Option<usize>> {
        self.reject_guarded_mutation("Game::random_playout")?;
        py.allow_threads(|| {
            let mut env = self
                .inner
                .lock()
                .map_err(|_| PyRuntimeError::new_err("env lock poisoned"))?;
            env.random_playout(seed, max_steps).map_err(map_agent_err)
        })
    }

    /// Reference-backend RNG setup. Guarded selected branches must use the
    /// selected runtime method instead.
    fn reseed_rollout(&self, seed: u64) -> PyResult<()> {
        self.reject_guarded_mutation("direct rollout reseed")?;
        let mut env = self
            .inner
            .lock()
            .map_err(|_| PyRuntimeError::new_err("env lock poisoned"))?;
        env.selected_reseed_rollout(seed).map_err(map_agent_err)
    }

    /// Reference-backend uniform policy sampling. This only reads the current
    /// action count and advances the branch-local RNG.
    fn random_action_index(&self) -> PyResult<usize> {
        self.reject_guarded_mutation("direct policy sampling")?;
        let mut env = self
            .inner
            .lock()
            .map_err(|_| PyRuntimeError::new_err("env lock poisoned"))?;
        env.random_action_index().map_err(map_agent_err)
    }

    /// Flat determinized Monte Carlo evaluation of the current action space.
    ///
    /// Returns (scores, simulations, cap_hits): mean playout score per legal
    /// action for the player holding the decision (win 1.0 / loss 0.0 /
    /// draw-or-cap 0.5), total playouts, and playouts that hit the step cap.
    #[pyo3(signature = (worlds, rollouts, seed, max_steps=2000))]
    fn flat_mc_scores(
        &self,
        py: Python<'_>,
        worlds: usize,
        rollouts: usize,
        seed: u64,
        max_steps: usize,
    ) -> PyResult<(Vec<f64>, u64, u64)> {
        py.allow_threads(|| {
            let env = self
                .inner
                .lock()
                .map_err(|_| PyRuntimeError::new_err("env lock poisoned"))?;
            let result = env
                .flat_mc_scores_checked(worlds, rollouts, seed, max_steps)
                .map_err(map_determinize_err)?;
            Ok((result.scores, result.simulations, result.cap_hits))
        })
    }

    /// Score the current world without re-dealing its hidden cards.
    #[pyo3(signature = (rollouts, seed, max_steps=2000))]
    fn flat_mc_scores_fixed_world(
        &self,
        py: Python<'_>,
        rollouts: usize,
        seed: u64,
        max_steps: usize,
    ) -> PyResult<(Vec<f64>, u64, u64)> {
        py.allow_threads(|| {
            let env = self
                .inner
                .lock()
                .map_err(|_| PyRuntimeError::new_err("env lock poisoned"))?;
            let result = env
                .flat_mc_scores_fixed_world(rollouts, seed, max_steps)
                .map_err(map_agent_err)?;
            Ok((result.scores, result.simulations, result.cap_hits))
        })
    }

    /// Flat MC over caller-sampled canonical world indexes. Returns no hidden
    /// hand identities; the authoritative materializer validates each row.
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (viewer, space_identity, world_indexes, world_seeds, rollouts, max_steps=2000))]
    fn flat_mc_scores_for_worlds(
        &self,
        py: Python<'_>,
        viewer: usize,
        space_identity: &str,
        world_indexes: Vec<usize>,
        world_seeds: Vec<u64>,
        rollouts: usize,
        max_steps: usize,
    ) -> PyResult<(Vec<f64>, u64, u64)> {
        py.allow_threads(|| {
            let env = self
                .inner
                .lock()
                .map_err(|_| PyRuntimeError::new_err("env lock poisoned"))?;
            let result = env
                .flat_mc_scores_for_worlds(
                    viewer,
                    space_identity,
                    &world_indexes,
                    &world_seeds,
                    rollouts,
                    max_steps,
                )
                .map_err(map_agent_err)?;
            Ok((result.scores, result.simulations, result.cap_hits))
        })
    }

    /// Batched policy-rollout pool for the current decision point. See
    /// `RolloutPool`: worlds x rollouts simulations per legal action, root
    /// actions pre-applied, ready for batched policy-driven stepping.
    #[pyo3(signature = (worlds, rollouts, seed, max_steps=2000))]
    fn rollout_pool(
        &self,
        py: Python<'_>,
        worlds: usize,
        rollouts: usize,
        seed: u64,
        max_steps: usize,
    ) -> PyResult<crate::python::vector_env_bindings::PyRolloutPool> {
        py.allow_threads(|| {
            let env = self
                .inner
                .lock()
                .map_err(|_| PyRuntimeError::new_err("env lock poisoned"))?;
            let pool = env
                .rollout_pool_checked(worlds, rollouts, seed, max_steps)
                .map_err(map_determinize_err)?;
            Ok(crate::python::vector_env_bindings::PyRolloutPool::from_inner(pool))
        })
    }

    fn decision_memory_enabled(&self) -> PyResult<bool> {
        let env = self
            .inner
            .lock()
            .map_err(|_| PyRuntimeError::new_err("env lock poisoned"))?;
        env.decision_memory_enabled().map_err(map_agent_err)
    }

    fn decision_memory_include_own(&self) -> PyResult<bool> {
        let env = self
            .inner
            .lock()
            .map_err(|_| PyRuntimeError::new_err("env lock poisoned"))?;
        env.decision_memory_include_own().map_err(map_agent_err)
    }

    fn decision_memory_counts(&self) -> PyResult<[[usize; 4]; 2]> {
        self.inner
            .lock()
            .map_err(|_| PyRuntimeError::new_err("env lock poisoned"))?
            .decision_memory_counts()
            .map_err(map_agent_err)
    }
}

#[pyfunction]
#[pyo3(signature = (count, capacity, action_overflow="error"))]
fn policy_action_count(count: usize, capacity: usize, action_overflow: &str) -> PyResult<usize> {
    let overflow = action_overflow.parse().map_err(PyValueError::new_err)?;
    crate::agent::observation_encoder::policy_action_count(count, capacity, overflow)
        .map_err(map_encode_err)
}

/// State in `obs` the policy input cannot represent, if any (see
/// `observation_encoder::unrepresentable_state`); every encoder refuses it.
#[pyfunction]
fn unrepresentable_state(py: Python<'_>, obs: PyObservation) -> PyResult<Option<String>> {
    // compatibility: remove in 0.4.0 (retire-v11-flat)
    crate::agent::observation_limits::warn_retire_v11(py, "unrepresentable_state")?;
    Ok(crate::agent::observation_encoder::unrepresentable_state(
        &Observation::from(obs),
    ))
}

fn authored_setup(name: &str) -> PyResult<&'static crate::cards::setups::AuthoredSetup> {
    crate::cards::setups::authored_setup(name)
        .map_err(|error| PyValueError::new_err(error.to_string()))
}

/// Distinct card names this world does not support for deck entry, sorted.
/// Eligibility only; deck construction policy belongs to deck admission.
#[pyfunction]
fn unsupported_cards(names: Vec<String>) -> Vec<String> {
    crate::world::unsupported_cards(names.iter().map(String::as_str))
}

/// Public naming vocabulary in Command order, with learning definition joins.
#[pyfunction]
fn naming_catalog() -> Vec<crate::cards::names::NameCandidate> {
    crate::cards::content_pack::default_content_pack()
        .name_candidates()
        .iter()
        .cloned()
        .collect()
}

/// Learning tokens for every catalog definition, derived from the engine's card
/// definitions. Rows are `CardDefId`s; `content_digest` names the content they
/// encode.
#[pyfunction]
fn catalog_tokens(py: Python<'_>) -> PyResult<PyObject> {
    let content = crate::cards::content_pack::default_content_pack();
    let catalog = crate::cards::tokens::catalog_tokens(content)
        .map_err(|error| PyValueError::new_err(error.to_string()))?;
    let out = PyDict::new_bound(py);
    out.set_item("content_digest", content.content_digest())?;
    // Binding only: a row's key, or its name when it has none, joins a
    // manifest's CardDefIds to catalog rows.
    out.set_item(
        "keys",
        content
            .definitions()
            .map(|definition| (!definition.key.is_empty()).then_some(definition.key))
            .collect::<Vec<_>>(),
    )?;
    out.set_item(
        "registry_names",
        content
            .definitions()
            .map(|definition| definition.registry_name().to_owned())
            .collect::<Vec<_>>(),
    )?;
    out.set_item("token_kind", catalog.token_kind)?;
    out.set_item("token_value", catalog.token_value)?;
    out.set_item("definition_offsets", catalog.definition_offsets)?;
    out.set_item("program_offsets", catalog.program_offsets)?;
    out.set_item(
        "definition_program_offsets",
        catalog.definition_program_offsets,
    )?;
    out.set_item("definition_program_rows", catalog.definition_program_rows)?;
    out.set_item(
        "definition_ref_source_tokens",
        catalog.definition_ref_source_tokens,
    )?;
    out.set_item(
        "definition_ref_target_rows",
        catalog.definition_ref_target_rows,
    )?;
    Ok(out.into())
}

/// Every catalog definition as the JSON its learning tokens serialize, in
/// `CardDefId` order. A read-only view of the engine's card definitions for
/// Python consumers such as the heuristic player.
#[pyfunction]
fn card_definitions_json() -> PyResult<String> {
    let content = crate::cards::content_pack::default_content_pack();
    let definitions = content.definitions().collect::<Vec<_>>();
    serde_json::to_string(&definitions).map_err(|error| PyValueError::new_err(error.to_string()))
}

/// Stable digest of the referenced card, token, and emblem definitions.
#[pyfunction]
fn definitions_digest(names: &Bound<'_, PyAny>) -> PyResult<String> {
    let names = names
        .iter()?
        .map(|name| name?.extract::<String>())
        .collect::<PyResult<Vec<_>>>()?;
    default_content_pack()
        .definitions_digest_for(names.iter().map(String::as_str))
        .map_err(|name| PyValueError::new_err(format!("unknown card definition: {name}")))
}

/// The stable token value the learning catalog uses for a Rust name
/// (`"Effect::DealDamage"`, a field, or a printed category such as `"Ally"`).
#[pyfunction]
fn catalog_token_value(name: &str) -> i32 {
    crate::cards::tokens::name_value(name)
}

type Renamed<K, N> = (K, N, Option<&'static str>);

/// Historical (token kind, old name, successor) and (record namespace,
/// old name, successor) entries. Definition references instead follow the
/// referenced definition identity.
#[pyfunction]
fn catalog_token_renames() -> (
    Vec<Renamed<u16, &'static str>>,
    Vec<Renamed<&'static str, String>>,
) {
    use crate::cards::token_renames::{record_renames, token_renames};
    (
        token_renames()
            .map(|(kind, old, new)| (kind as u16, old, new))
            .collect(),
        record_renames(),
    )
}

/// `(namespace, name, value, token_kind, token_value)` of one record name.
type RecordNameRow = (&'static str, String, i32, Option<u16>, Option<i32>);

/// Every name the fact and shared-effect encoders hash; the token is the
/// learning token card text uses for the same concept, or `None`.
#[pyfunction]
fn record_vocabulary(py: Python<'_>) -> PyResult<Vec<RecordNameRow>> {
    // compatibility: remove in 0.4.0 (retire-v11-flat)
    crate::agent::observation_limits::warn_retire_v11(py, "record_vocabulary")?;
    Ok(crate::agent::record_vocabulary::record_names()
        .into_iter()
        .map(|name| {
            (
                name.namespace.as_str(),
                name.name,
                name.value,
                name.token.map(|(kind, _)| kind),
                name.token.map(|(_, value)| value),
            )
        })
        .collect())
}

/// Runtime program tokens, as (kind, name, value).
#[pyfunction]
fn runtime_tokens() -> Vec<(u16, String, i32)> {
    crate::agent::record_vocabulary::runtime_tokens()
        .into_iter()
        .map(|token| (token.kind as u16, token.name, token.value))
        .collect()
}

/// Decision-memory names and their stable hashes in the token namespace.
#[pyfunction]
fn decision_memory_names(py: Python<'_>) -> PyResult<Vec<(String, i32)>> {
    // compatibility: remove in 0.4.0 (retire-v11-flat)
    crate::agent::observation_limits::warn_retire_v11(py, "decision_memory_names")?;
    Ok(crate::agent::decision_memory::decision_memory_names())
}

/// The world pool by its public name (`"world"`, the only pool).
#[pyfunction]
fn content_pool(py: Python<'_>, name: &str) -> PyResult<PyObject> {
    let pool =
        crate::cards::content_pool(name).map_err(|e| PyValueError::new_err(e.to_string()))?;
    let out = PyDict::new_bound(py);
    out.set_item("content_digest", &pool.content_digest)?;
    out.set_item("definitions", pool_rows(py, &pool.definitions)?)?;
    Ok(out.into())
}

/// Printed characteristics for the catalog keys accepted by GameStateEdit.create_token.
#[pyfunction]
fn token_definitions(py: Python<'_>) -> PyResult<Bound<'_, PyList>> {
    let definitions = PyList::empty_bound(py);
    for (_, row) in default_content_pack().rows() {
        if row.kind != DefinitionKind::Token {
            continue;
        }
        let token = &row.definition;
        let item = PyDict::new_bound(py);
        item.set_item("key", token.key)?;
        item.set_item("name", &token.name)?;
        item.set_item("power", token.power)?;
        item.set_item("toughness", token.toughness)?;
        item.set_item(
            "colors",
            token
                .colors()
                .into_iter()
                .map(|color| color.symbol())
                .collect::<Vec<_>>(),
        )?;
        item.set_item(
            "types",
            token
                .types
                .types
                .iter()
                .map(|kind| format!("{kind:?}"))
                .collect::<Vec<_>>(),
        )?;
        item.set_item("supertypes", &token.supertypes)?;
        item.set_item("subtypes", &token.subtypes)?;
        item.set_item("keywords", token.keywords.names())?;
        item.set_item("text_box", token.text_box.as_ref())?;
        definitions.append(item)?;
    }
    Ok(definitions)
}

/// The installed world's card digest.
#[pyfunction]
fn world_identity(py: Python<'_>) -> PyResult<PyObject> {
    let identity = crate::world::world_identity();
    let out = PyDict::new_bound(py);
    out.set_item("card_digest", identity.card_digest)?;
    Ok(out.into())
}

/// World pool rows for cards printed in the given set codes, including reprints.
#[pyfunction]
fn set_cards(py: Python<'_>, sets: &Bound<'_, PyAny>) -> PyResult<PyObject> {
    let sets = deck_bindings::set_codes(sets)?;
    let sets = sets.iter().map(String::as_str).collect::<Vec<_>>();
    Ok(pool_rows(py, &crate::world::set_cards(&sets))?.into())
}

fn pool_rows<'py>(
    py: Python<'py>,
    rows: &[crate::cards::PoolDefinition],
) -> PyResult<Bound<'py, PyList>> {
    let definitions = PyList::empty_bound(py);
    for row in rows {
        let item = PyDict::new_bound(py);
        item.set_item("card_def_id", row.card_def_id.0)?;
        item.set_item("key", &row.key)?;
        item.set_item("scryfall_id", &row.scryfall_id)?;
        item.set_item("registry_name", &row.registry_name)?;
        item.set_item(
            "kind",
            match row.kind {
                DefinitionKind::Card => "card",
                DefinitionKind::BackFace => "back_face",
                DefinitionKind::MeldResult => "meld_result",
                DefinitionKind::Token => "token",
                DefinitionKind::Emblem => "emblem",
            },
        )?;
        item.set_item("fixture", row.fixture)?;
        item.set_item(
            "eligibility",
            match row.eligibility {
                crate::cards::Eligibility::Eligible => "eligible",
                crate::cards::Eligibility::Unsupported => "unsupported",
            },
        )?;
        item.set_item("reason", &row.reason)?;
        definitions.append(item)?;
    }
    Ok(definitions)
}

#[pyfunction]
fn parse_continuation_frames_json(
    text: &str,
) -> PyResult<Vec<crate::agent::continuation::ContinuationFrame>> {
    let mut value: serde_json::Value =
        serde_json::from_str(text).map_err(|e| PyValueError::new_err(e.to_string()))?;
    // Only the added nullable fact may be absent in historical captures.
    if let Some(frames) = value.as_array_mut() {
        for frame in frames {
            if let Some(targets) = frame.get_mut("targets").and_then(|v| v.as_array_mut()) {
                for target in targets {
                    if let Some(target) = target.as_object_mut() {
                        target
                            .entry("legal_at_resolution_start")
                            .or_insert(serde_json::Value::Null);
                    }
                }
            }
        }
    }
    let frames: Vec<crate::agent::continuation::ContinuationFrame> =
        serde_json::from_value(value.clone()).map_err(|e| PyValueError::new_err(e.to_string()))?;
    if frames.iter().enumerate().any(|(index, frame)| {
        !(1..=15).contains(&frame.kind)
            || (frame.kind == 15
                && (!(1..=crate::agent::continuation::MAX_OPENING_CODE).contains(&frame.decision)
                    || frame.parent.is_some()
                    || !frame.mode.is_some_and(|mulligans| mulligans <= 7)
                    || (frame.decision == 4) != frame.active_clause.is_some()
                    || frame.active_clause.is_some_and(|remaining| {
                        remaining == 0 || remaining > frame.mode.unwrap()
                    })))
            || (frame.kind == 10
                && (!(1..=crate::agent::continuation::MAX_DELAYED_EVENT_CODE)
                    .contains(&frame.decision)
                    || frame.parent.is_some()))
            || (frame.kind != 10 && frame.this_turn)
            || frame
                .delayed_frequency
                .is_some_and(|frequency| frame.kind != 10 || !(1..=2).contains(&frequency))
            || (frame.kind != 5
                && frame
                    .targets
                    .iter()
                    .any(|t| t.legal_at_resolution_start.is_some()))
            || frame.decision > crate::agent::continuation::MAX_DECISION_CODE
            || frame.parent.is_some_and(|parent| parent >= index)
    }) {
        return Err(PyValueError::new_err(
            "invalid continuation frame relationship",
        ));
    }
    if serde_json::to_value(&frames).unwrap() != value {
        return Err(PyValueError::new_err("noncanonical continuation frames"));
    }
    Ok(frames)
}

#[pyfunction(signature = (text, *, schema_version=crate::decision::SEMANTIC_DECISION_VERSION))]
fn validate_observation_json(text: &str, schema_version: u16) -> PyResult<()> {
    // Historical capture readers explicitly select 7. Live readers keep the
    // current default; validation grants no origin or execution authority.
    if !matches!(
        schema_version,
        7 | crate::decision::SEMANTIC_DECISION_VERSION
    ) {
        return Err(PyValueError::new_err(
            "unsupported semantic observation schema",
        ));
    }
    let value: serde_json::Value =
        serde_json::from_str(text).map_err(|e| PyValueError::new_err(e.to_string()))?;
    let observation: crate::decision::Observation =
        serde_json::from_value(value.clone()).map_err(|e| PyValueError::new_err(e.to_string()))?;
    if serde_json::to_value(&observation).unwrap() != value
        || observation.identity.schema_version != schema_version
        || observation
            .decision
            .as_ref()
            .is_some_and(|frame| frame.schema_version != schema_version)
    {
        return Err(PyValueError::new_err("noncanonical semantic observation"));
    }
    let viewer = crate::agent::observation_json::parse(&observation.viewer_state.to_string())
        .map_err(PyValueError::new_err)?;
    if schema_version == 7
        && viewer.action_space.actions.iter().any(|action| {
            action.name_index.is_some()
                || action.name_definition.is_some()
                || action.name_group.is_some()
        })
    {
        return Err(PyValueError::new_err(
            "schema 7 has no public name references",
        ));
    }
    Ok(())
}

/// One deck of an authored setup, named by preset or evidence key, as a fixed
/// setup over the catalog (not submitted to the world).
#[pyfunction]
fn authored_deck_setup(setup: &str, deck_key: &str) -> PyResult<PyPlayerConfig> {
    Ok(authored_setup(setup)?
        .player_config(deck_key, deck_key)
        .map_err(|error| PyValueError::new_err(error.to_string()))?
        .into())
}

#[pyfunction]
fn authored_deck_keys(setup: &str) -> PyResult<Vec<String>> {
    Ok(authored_setup(setup)?
        .decks
        .iter()
        .map(|deck| deck.key.clone())
        .collect())
}

#[pymodule]
pub fn _managym(py: Python<'_>, m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("__version__", env!("CARGO_PKG_VERSION"))?;
    m.add("NATIVE_ALLOCATOR", crate::allocator::NAME)?;
    m.add("ALLOCATION_COUNTING", crate::allocator::COUNTING)?;
    m.add(
        "MAX_DECISION_CODE",
        crate::agent::continuation::MAX_DECISION_CODE,
    )?;
    m.add(
        "CARD_DEFINITION_COUNT",
        crate::cards::content_pack::default_content_pack().len(),
    )?;
    m.add("NAME_BRANCHING", crate::cards::names::NAME_BRANCHING)?;
    m.add("AgentError", py.get_type_bound::<PyAgentError>())?;
    m.add(
        "InfeasibleHypothesis",
        py.get_type_bound::<InfeasibleHypothesis>(),
    )?;
    m.add(
        "SamplingExhausted",
        py.get_type_bound::<SamplingExhausted>(),
    )?;
    m.add(
        "ObservationCapacity",
        py.get_type_bound::<ObservationCapacity>(),
    )?;

    m.add_class::<ZoneEnum>()?;
    m.add_class::<PhaseEnum>()?;
    m.add_class::<StepEnum>()?;
    m.add_class::<ActionEnum>()?;
    m.add_class::<ActionSpaceEnum>()?;
    m.add_class::<StackObjectKindEnum>()?;
    m.add_class::<StackTargetKindEnum>()?;
    m.add_class::<EventTypeEnum>()?;
    m.add_class::<EventEntityKindEnum>()?;

    m.add_class::<PyPlayerConfig>()?;
    m.add_function(wrap_pyfunction!(resolve_decklists, m)?)?;
    m.add_function(wrap_pyfunction!(authored_deck_setup, m)?)?;
    deck_bindings::register(py, m)?;
    m.add_function(wrap_pyfunction!(authored_deck_keys, m)?)?;
    m.add_function(wrap_pyfunction!(content_pool, m)?)?;
    m.add_function(wrap_pyfunction!(token_definitions, m)?)?;
    m.add_function(wrap_pyfunction!(world_identity, m)?)?;
    m.add_function(wrap_pyfunction!(set_cards, m)?)?;
    m.add_function(wrap_pyfunction!(catalog_tokens, m)?)?;
    m.add_function(wrap_pyfunction!(naming_catalog, m)?)?;
    m.add_class::<crate::cards::names::NameCandidate>()?;
    m.add_function(wrap_pyfunction!(card_definitions_json, m)?)?;
    m.add_function(wrap_pyfunction!(definitions_digest, m)?)?;
    m.add_function(wrap_pyfunction!(reduce_card_capture_json, m)?)?;
    m.add_function(wrap_pyfunction!(catalog_token_value, m)?)?;
    m.add_function(wrap_pyfunction!(catalog_token_renames, m)?)?;
    m.add_function(wrap_pyfunction!(record_vocabulary, m)?)?;
    m.add_function(wrap_pyfunction!(runtime_tokens, m)?)?;
    m.add_function(wrap_pyfunction!(decision_memory_names, m)?)?;
    crate::python::layout_bindings::register(m)?;
    m.add_function(wrap_pyfunction!(unsupported_cards, m)?)?;
    m.add_function(wrap_pyfunction!(validate_observation_json, m)?)?;
    m.add_function(wrap_pyfunction!(policy_action_count, m)?)?;
    m.add_function(wrap_pyfunction!(unrepresentable_state, m)?)?;
    m.add_function(wrap_pyfunction!(parse_continuation_frames_json, m)?)?;
    m.add_class::<PyObservation>()?;
    m.add_class::<crate::agent::continuation::VisibleReference>()?;
    m.add_class::<crate::agent::continuation::ClauseTarget>()?;
    m.add_class::<crate::agent::continuation::ManaOutput>()?;
    m.add_class::<crate::agent::continuation::ContinuationFrame>()?;
    m.add_class::<crate::agent::continuation::UnfundedMana>()?;
    m.add_class::<PyPlayer>()?;
    m.add_class::<PyTurn>()?;
    m.add_class::<PyCard>()?;
    m.add_class::<PyObservationCharacteristics>()?;
    m.add_class::<PyCastPermission>()?;
    m.add_class::<PyRestrictedMana>()?;
    m.add_class::<PyPooledManaClass>()?;
    m.add_class::<PlayerTurnHistory>()?;
    m.add_class::<PySideboardCard>()?;
    m.add_class::<PyCardTypes>()?;
    m.add_class::<PyKeywords>()?;
    m.add_class::<PyManaCost>()?;
    m.add_class::<PyPermanent>()?;
    m.add_class::<PyContinuousEffect>()?;
    m.add_class::<PySharedEffect>()?;
    m.add_class::<crate::agent::shared_effects::EffectObject>()?;
    m.add_class::<crate::agent::shared_effects::EffectMembership>()?;
    m.add_class::<PyCopyEffect>()?;
    m.add_class::<PyAction>()?;
    m.add_class::<PyActionSpace>()?;
    m.add_class::<PyStackTarget>()?;
    m.add_class::<PyStackObject>()?;
    m.add_class::<PyEventData>()?;

    m.add_class::<PyDecisionSurface>()?;
    m.add_class::<PySelectedBranchRuntime>()?;
    m.add_class::<PyPreparedPossibleWorldMaterializer>()?;
    m.add_class::<PyDecisionCapture>()?;
    m.add_class::<PyEnv>()?;
    m.add_class::<super::snapshot_bindings::PyGameSnapshot>()?;
    m.add_class::<PyGameStateEdit>()?;
    m.add_class::<super::snapshot_bindings::PyRestoreOptions>()?;
    m.add_class::<super::snapshot_bindings::PySnapshotMetadata>()?;
    m.add_class::<crate::python::heuristic_bindings::PyHeuristic>()?;
    m.add_class::<HandSnapshot>()?;
    m.add_class::<ObservationRead>()?;
    crate::python::vector_env_bindings::register_vector_env_bindings(m)?;
    super::policy_input_bindings::register(m)?;
    super::scene_input_bindings::register(m)?;
    // add_function also appends to __all__, which managym re-exports.
    m.setattr("_Scene", py.get_type_bound::<crate::Scene>())?;
    m.setattr("_scene", wrap_pyfunction!(_scene, m)?)?;
    m.setattr(
        "_build_external_position",
        wrap_pyfunction!(_build_external_position, m)?,
    )?;
    m.setattr(
        "_external_announced",
        wrap_pyfunction!(_external_announced, m)?,
    )?;
    m.setattr(
        "_external_placed_triggers",
        wrap_pyfunction!(_external_placed_triggers, m)?,
    )?;
    m.setattr("_keyword_names", wrap_pyfunction!(_keyword_names, m)?)?;
    m.setattr(
        "_observation_for_player_with_events",
        wrap_pyfunction!(_observation_for_player_with_events, m)?,
    )?;
    Ok(())
}

pub(crate) fn disclosure_name(value: DecklistDisclosure) -> &'static str {
    match value {
        DecklistDisclosure::Open => "open",
        DecklistDisclosure::Closed => "closed",
    }
}

pub(crate) fn game_setup(value: &Bound<'_, PyAny>) -> PyResult<crate::state::player::GameSetup> {
    use crate::state::player::{DecklistMode, GameSetup};
    let players: Vec<PyPlayerConfig> = value.extract()?;
    let players = players
        .into_iter()
        .map(PlayerConfig::from)
        .collect::<Vec<_>>();
    let setup_type = value.py().import_bound("managym")?.getattr("GameSetup")?;
    if !value.is_instance(&setup_type)? {
        return Ok(GameSetup::from(players));
    }
    let name: String = value.getattr("decklists")?.extract()?;
    let decklists = match name.as_str() {
        "open" => DecklistMode::Open,
        "closed" => DecklistMode::Closed,
        "mixed" => DecklistMode::Mixed,
        other => {
            return Err(PyValueError::new_err(format!(
                "decklists must be 'open', 'closed', or 'mixed', got {other:?}"
            )));
        }
    };
    Ok(GameSetup {
        players,
        decklists,
        mana_floats: seat_modes(value, "mana_floats", ManaFloats::from_name)?,
        mana_payment: seat_modes(value, "mana_payment", ManaPayment::from_name)?,
    })
}

/// Read a `GameSetup` per-seat mode pair by its native names.
fn seat_modes<T>(
    value: &Bound<'_, PyAny>,
    field: &str,
    parse: fn(&str) -> Option<T>,
) -> PyResult<[T; 2]> {
    let seats: [String; 2] = value.getattr(field)?.extract()?;
    let [first, second] = seats.map(|name| {
        parse(&name).ok_or_else(|| PyValueError::new_err(format!("unknown {field} mode {name:?}")))
    });
    Ok([first?, second?])
}

pub(crate) fn python_game_setup(
    py: Python<'_>,
    players: Vec<PlayerConfig>,
    disclosure: DecklistDisclosure,
    mana_floats: [ManaFloats; 2],
    mana_payment: [ManaPayment; 2],
) -> PyResult<PyObject> {
    let players: Vec<PyPlayerConfig> = players.into_iter().map(PyPlayerConfig::from).collect();
    let kwargs = pyo3::types::PyDict::new_bound(py);
    kwargs.set_item("decklists", disclosure_name(disclosure))?;
    kwargs.set_item("mana_floats", mana_floats.map(ManaFloats::name))?;
    kwargs.set_item("mana_payment", mana_payment.map(ManaPayment::name))?;
    Ok(py
        .import_bound("managym")?
        .getattr("GameSetup")?
        .call((players,), Some(&kwargs))?
        .unbind())
}

fn to_group_model<T: serde::Serialize>(
    py: Python<'_>,
    parser_name: &str,
    value: &T,
) -> PyResult<PyObject> {
    let raw =
        serde_json::to_string(value).map_err(|error| PyRuntimeError::new_err(error.to_string()))?;
    Ok(py
        .import_bound("managym.decision_group")?
        .getattr(parser_name)?
        .call1((raw,))?
        .unbind())
}

fn parse_group_json<T: serde::de::DeserializeOwned>(
    group_mod: &Bound<'_, PyModule>,
    dumper_name: &str,
    value: Bound<'_, PyAny>,
) -> PyResult<T> {
    let raw: String = group_mod.getattr(dumper_name)?.call1((value,))?.extract()?;
    serde_json::from_str(&raw).map_err(|error| PyValueError::new_err(error.to_string()))
}

fn parse_choice_and_address(
    py: Python<'_>,
    choice: Bound<'_, PyAny>,
    at: Option<Bound<'_, PyAny>>,
) -> PyResult<(
    crate::flow::decision_group::DecisionChoice,
    Option<crate::flow::decision_group::DecisionAddress>,
)> {
    let group_mod = py.import_bound("managym.decision_group")?;
    let parsed_choice = parse_group_json(&group_mod, "dump_choice", choice)?;
    let parsed_at = match at {
        Some(value) if !value.is_none() => {
            Some(parse_group_json(&group_mod, "dump_address", value)?)
        }
        _ => None,
    };
    Ok((parsed_choice, parsed_at))
}

pub(crate) fn statistics_object(
    py: Python<'_>,
    value: &impl serde::Serialize,
    parser: &str,
) -> PyResult<PyObject> {
    let raw = serde_json::to_string(value).map_err(|e| PyValueError::new_err(e.to_string()))?;
    Ok(py
        .import_bound("managym.statistics")?
        .getattr(parser)?
        .call1((raw,))?
        .unbind())
}

#[pyfunction]
fn resolve_decklists(player_configs: Bound<'_, PyAny>, seed: u64) -> PyResult<&'static str> {
    Ok(disclosure_name(
        game_setup(&player_configs)?.decklists.resolve(seed),
    ))
}

#[pyfunction]
fn reduce_card_capture_json(raw: &str) -> PyResult<String> {
    let rows = crate::flow::statistics::reduce_capture(raw)
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    serde_json::to_string(&rows).map_err(|e| PyValueError::new_err(e.to_string()))
}
