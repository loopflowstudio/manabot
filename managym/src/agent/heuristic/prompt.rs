//! Classify legal offers using their live holder before the coarse space.

use super::Board;
use crate::{
    agent::{
        action::{ActionSpaceKind as Space, ActionType as Action},
        observation::ActionOption,
    },
    decision_view::{ChosenObjectAction, HolderStep, Obligation, OpeningStep},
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
    ChooseObject(ChosenObjectAction),
    SelectForLoss,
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
    Scry(&'a [i32]),
    Surveil,
    OrderLibrary,
    KeepLegend,
    OrderTriggers,
    GameOver,
}

impl<'a> Prompt<'a> {
    pub(super) fn read(board: &Board<'a>) -> Self {
        let actions = board.actions;
        let step = &board.holder.step;
        if let HolderStep::Opening(opening) = step {
            return match *opening {
                OpeningStep::KeepOrMulligan { mulligans } => Self::OpeningKeep { mulligans },
                OpeningStep::Bottom { remaining } => Self::OpeningBottom { remaining },
                OpeningStep::Entry => Self::OpeningEntry,
            };
        }

        let space = board.space;
        let obligation = match step {
            HolderStep::Obligation(obligation) => Some(obligation),
            _ => None,
        };
        let paying = matches!(
            obligation,
            Some(Obligation::Payment | Obligation::ManaUpfront)
        );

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
            || space == Space::LookAndSelect && obligation == Some(&Obligation::ManaUpfront)
            || matches!(space, Space::PayOrNot | Space::Waterbend)
                && paying
                && actions.iter().any(|a| a.is_mana_ability)
        {
            return Self::TapForCost;
        }
        if space == Space::LookAndSelect
            && *step == HolderStep::Announcement
            && actions.iter().any(|a| a.action_type == Action::SelectCard)
        {
            return Self::SelectForLoss;
        }
        if let Some(obligation) = obligation {
            match obligation {
                Obligation::AssignCombatDamage => return Self::AssignCombatDamage,
                Obligation::ChooseObject(action) => return Self::ChooseObject(*action),
                Obligation::Scry { kept_on_top } => return Self::Scry(kept_on_top),
                Obligation::Surveil => return Self::Surveil,
                Obligation::OrderLibrary => return Self::OrderLibrary,
                Obligation::DiscardFromRevealedHand
                | Obligation::ExileLinked
                | Obligation::EachPlayerChooses => return Self::SelectForLoss,
                Obligation::DistributeCounters => return Self::Stun,
                Obligation::Payment | Obligation::ManaUpfront | Obligation::Other => (),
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
            Space::Scry => Self::Scry(&[]),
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
