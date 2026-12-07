//! Classify legal offers using their live continuation before the coarse space.

use crate::agent::{
    action::{ActionSpaceKind as Space, ActionType as Action},
    continuation::{kind, obligation, opening, ContinuationFrame},
    observation::{ActionOption, Observation},
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Declaration {
    Attackers,
    Blockers,
}

pub(super) enum Prompt<'a> {
    OpeningKeep { mulligans: usize },
    OpeningBottom { remaining: usize },
    OpeningEntry,
    AnnounceX,
    DivideDamage,
    AssignCombatDamage,
    Declare(Declaration),
    ChooseObject(&'a ContinuationFrame),
    SelectForLoss { announced_cost: bool },
    TapForCost,
    Stun,
    Name,
    Priority,
    Target,
    Mode,
    PayOrNot,
    Learn,
    Discard,
    SelectCard,
    Scry(Option<&'a ContinuationFrame>),
    Surveil,
    OrderLibrary,
    KeepLegend,
    OrderTriggers,
    GameOver,
}

impl<'a> Prompt<'a> {
    pub(super) fn read(obs: &'a Observation, actions: &[ActionOption]) -> Self {
        let seat = obs.agent.player_index as usize;
        if let Some(opening) = obs
            .continuation
            .iter()
            .find(|f| f.kind == kind::OPENING && f.controller == seat)
        {
            match opening.decision {
                opening::KEEP_OR_MULLIGAN => {
                    return Self::OpeningKeep {
                        mulligans: opening.mode.unwrap_or(0),
                    }
                }
                opening::BOTTOM => {
                    return Self::OpeningBottom {
                        remaining: opening.active_clause.unwrap_or(1),
                    }
                }
                opening::ENTRY => return Self::OpeningEntry,
                _ => (),
            }
        }

        let space = obs.action_space.action_space_type;
        let current = obs.continuation.iter().rev().find(|f| {
            matches!(
                f.kind,
                kind::ANNOUNCEMENT
                    | kind::OBLIGATION
                    | kind::TRIGGER_PLACEMENT
                    | kind::PLACING_TRIGGER
            )
        });
        let obligation = current.filter(|f| f.kind == kind::OBLIGATION);
        let code = obligation.map(|f| f.decision);

        if actions.iter().any(|a| a.announces_x) {
            return Self::AnnounceX;
        }
        if actions.iter().any(|a| a.division_amount.is_some()) {
            return Self::DivideDamage;
        }
        if actions.iter().any(is_name) {
            return Self::Name;
        }
        if actions.iter().any(|a| a.pays_directly)
            || actions.iter().all(|a| a.is_mana_ability)
            || space == Space::LookAndSelect && code == Some(obligation::MANA_UPFRONT)
            || matches!(space, Space::PayOrNot | Space::Waterbend)
                && matches!(code, Some(obligation::PAYMENT | obligation::MANA_UPFRONT))
                && actions.iter().any(|a| a.is_mana_ability)
        {
            return Self::TapForCost;
        }
        if space == Space::LookAndSelect
            && current.is_some_and(|f| f.kind == kind::ANNOUNCEMENT)
            && actions.iter().any(|a| a.action_type == Action::SelectCard)
        {
            return Self::SelectForLoss {
                announced_cost: true,
            };
        }
        if let Some(frame) = obligation {
            match frame.decision {
                obligation::ASSIGN_COMBAT_DAMAGE => return Self::AssignCombatDamage,
                obligation::CHOOSE_OBJECT => return Self::ChooseObject(frame),
                obligation::SCRY => return Self::Scry(Some(frame)),
                obligation::SURVEIL => return Self::Surveil,
                obligation::ORDER_LIBRARY_BOTTOM | obligation::ORDER_LIBRARY_TOP => {
                    return Self::OrderLibrary
                }
                obligation::DISCARD_FROM_REVEALED_HAND
                | obligation::EXILE_LINKED
                | obligation::EACH_PLAYER_CHOOSES => {
                    return Self::SelectForLoss {
                        announced_cost: false,
                    }
                }
                obligation::DISTRIBUTE_COUNTERS => return Self::Stun,
                _ => (),
            }
        }

        match space {
            Space::DeclareAttacker => Self::Declare(Declaration::Attackers),
            Space::DeclareBlocker => Self::Declare(Declaration::Blockers),
            Space::Priority => Self::Priority,
            Space::ChooseTarget => Self::Target,
            Space::Modal => Self::Mode,
            Space::PayOrNot => Self::PayOrNot,
            Space::Learn => Self::Learn,
            Space::Discard => Self::Discard,
            Space::LookAndSelect => Self::SelectCard,
            Space::Scry => Self::Scry(None),
            Space::Waterbend => Self::TapForCost,
            Space::LegendRule => Self::KeepLegend,
            Space::OrderTriggers => Self::OrderTriggers,
            Space::GameOver => Self::GameOver,
        }
    }
}

pub(super) fn is_name(action: &ActionOption) -> bool {
    action.name_index.is_some() || action.name_definition.is_some() || action.name_group.is_some()
}
