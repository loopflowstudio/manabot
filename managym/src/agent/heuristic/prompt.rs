//! Recover the purpose of an offer from the viewer's continuation.

use crate::agent::{
    action::{ActionSpaceKind as Space, ActionType as Action},
    observation::{ActionOption, Observation},
};

pub(super) enum Prompt {
    OpeningKeep { mulligans: usize },
    OpeningBottom { remaining: usize },
    OpeningEntry,
    Obligation(u8),
    AnnounceX,
    DivideDamage,
    ChooseCostObject,
    PayWithObjects,
    ManaAbility,
    Name,
    Space(Space),
}

impl Prompt {
    pub(super) fn read(obs: &Observation, actions: &[ActionOption]) -> Self {
        let seat = obs.agent.player_index as usize;
        if let Some(opening) = obs
            .continuation
            .iter()
            .find(|f| f.kind == 15 && f.controller == seat)
        {
            match opening.decision {
                1 => {
                    return Self::OpeningKeep {
                        mulligans: opening.mode.unwrap_or(0),
                    }
                }
                4 => {
                    return Self::OpeningBottom {
                        remaining: opening.active_clause.unwrap_or(1),
                    }
                }
                5 => return Self::OpeningEntry,
                _ => (),
            }
        }
        if actions.iter().any(|a| a.announces_x) {
            Self::AnnounceX
        } else if actions.iter().any(|a| a.division_amount.is_some()) {
            Self::DivideDamage
        } else if actions
            .iter()
            .any(|a| a.name_definition.is_some() || a.name_group.is_some())
        {
            Self::Name
        } else if let Some(obligation) = actions
            .iter()
            .filter_map(|a| obs.continuation.get(a.continuation_index?))
            .find(|f| f.kind == 6)
            .or_else(|| {
                obs.continuation
                    .iter()
                    .rev()
                    .find(|f| f.kind == 6 && f.controller == seat)
            })
        {
            Self::Obligation(obligation.decision)
        } else if obs.action_space.action_space_type == Space::LookAndSelect
            && obs
                .continuation
                .iter()
                .any(|f| f.kind == 4 && f.controller == seat)
            && actions.iter().any(|a| a.action_type == Action::SelectCard)
        {
            Self::ChooseCostObject
        } else if actions.iter().any(|a| a.pays_directly) {
            Self::PayWithObjects
        } else if actions.iter().all(|a| a.is_mana_ability) {
            Self::ManaAbility
        } else {
            Self::Space(obs.action_space.action_space_type)
        }
    }
}
