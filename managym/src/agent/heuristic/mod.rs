//! Deterministic opponent shared by scalar and batch play. The selector reads
//! only live viewer observations and typed profiles of public card definitions.
//! Its only memory is the uncommitted part of the current combat declaration.

mod combat;
mod knowledge;
mod priority;
mod prompt;
mod value;

use crate::{
    agent::{
        action::{ActionSpaceKind as Space, ActionType as Action, AgentError},
        observation::{ActionOption, CardData, ObjectData, Observation, PermanentData},
    },
    flow::turn::StepKind,
    state::zone::ZoneType,
};
use knowledge::{profile, Polarity};
use prompt::Prompt;

struct Board<'a> {
    raw: &'a Observation,
    actions: &'a [ActionOption],
}

impl<'a> Board<'a> {
    fn permanents(&self, own: bool) -> &'a [PermanentData] {
        if own {
            &self.raw.agent_permanents
        } else {
            &self.raw.opponent_permanents
        }
    }

    fn creatures(&self, own: bool) -> impl Iterator<Item = &'a PermanentData> {
        self.permanents(own)
            .iter()
            .filter(|p| value::is_creature(p))
    }

    fn permanent(&self, id: i32) -> Option<&'a PermanentData> {
        self.permanents(true)
            .iter()
            .chain(self.permanents(false))
            .find(|p| p.id == id)
    }

    fn object(&self, id: i32) -> Option<ObjectData<'a>> {
        self.raw.object_records().find(|c| c.id == id)
    }

    fn own(&self, p: &PermanentData) -> bool {
        p.controller_id == self.raw.agent.id
    }

    fn own_turn(&self) -> bool {
        self.raw.turn.active_player_id == self.raw.agent.id
    }

    fn lands(&self, untapped: bool) -> i32 {
        self.permanents(true)
            .iter()
            .filter(|p| (!untapped || !p.tapped) && p.card_types.is_land)
            .count() as i32
    }

    fn hand(&self) -> impl Iterator<Item = &'a CardData> + Clone {
        self.raw
            .agent_cards
            .iter()
            .filter(|c| c.zone == ZoneType::Hand)
    }

    fn opponent_tricks(&self) -> bool {
        self.raw.opponent.zone_counts[ZoneType::Hand as usize] > 0
            && (self.raw.opponent.mana.iter().any(|&n| n > 0)
                || self
                    .permanents(false)
                    .iter()
                    .any(|p| !p.tapped && p.card_types.is_land))
    }

    fn first(&self, action: Action) -> Option<usize> {
        self.actions.iter().position(|a| a.action_type == action)
    }

    fn declared(&self, yes: bool) -> Option<usize> {
        self.actions.iter().position(|a| a.declared == Some(yes))
    }

    fn card_choice(&self, rank: impl Fn(ObjectData<'a>) -> f32) -> Option<usize> {
        self.actions
            .iter()
            .enumerate()
            .filter_map(|(i, a)| Some((rank(self.object(*a.focus.first()?)?), i)))
            .max_by(|a, b| a.0.total_cmp(&b.0))
            .map(|(_, i)| i)
    }
}

/// Keep one selector per chooser. Env clones it when it forks and clears it
/// on reset. A declaration can span several visible decisions.
#[derive(Clone, Debug, Default)]
pub struct Heuristic {
    declaration: Option<((u32, StepKind, Space), combat::Plan)>,
}

impl Heuristic {
    pub fn reset(&mut self) {
        *self = Self::default();
    }

    /// Return an original legal-offer index. The first-legal cap is opt-in.
    pub fn select_action(
        &mut self,
        obs: &Observation,
        max_actions: Option<usize>,
    ) -> Result<usize, AgentError> {
        if max_actions == Some(0) {
            return Err(AgentError("heuristic max_actions must be positive".into()));
        }
        let actions = &obs.action_space.actions;
        let actions = &actions[..max_actions.unwrap_or(actions.len()).min(actions.len())];
        if actions.is_empty() {
            return Err(AgentError("heuristic received no legal offers".into()));
        }

        let board = Board { raw: obs, actions };
        let space = obs.action_space.action_space_type;
        let key = (obs.turn.turn_number, obs.turn.step, space);
        if self
            .declaration
            .as_ref()
            .is_some_and(|(step, _)| *step != key)
        {
            self.declaration = None;
        }
        let choice = match Prompt::read(obs, actions) {
            Prompt::OpeningKeep { mulligans } => opening_keep(&board, mulligans),
            Prompt::OpeningBottom { remaining } => opening_bottom(&board, remaining),
            Prompt::OpeningEntry => board.first(Action::SelectCard),
            Prompt::Obligation(12) => discard(&board),
            Prompt::Obligation(9) => select_card(&board),
            Prompt::Space(Space::DeclareAttacker | Space::DeclareBlocker) => {
                let (_, plan) = self.declaration.get_or_insert_with(|| {
                    (
                        key,
                        match space {
                            Space::DeclareAttacker => combat::attacks(&board),
                            _ => combat::blocks(&board),
                        },
                    )
                });
                plan.consume(&board)
            }
            _ => match space {
                Space::Priority => priority::select(&board),
                Space::ChooseTarget => priority::target(&board),
                Space::Modal => priority::mode(&board),
                Space::PayOrNot => pay(&board),
                Space::Learn => learn(&board),
                Space::Discard => discard(&board),
                Space::LookAndSelect => select_card(&board),
                _ => None,
            },
        };
        Ok(choice.unwrap_or_else(|| fallback(&board)))
    }
}

fn opening_keep(b: &Board<'_>, mulligans: usize) -> Option<usize> {
    let lands = b.hand().filter(|c| c.card_types.is_land).count();
    let spells = b.hand().filter(|c| !c.card_types.is_land).count();
    let early = b
        .hand()
        .any(|c| !c.card_types.is_land && c.mana_cost.mana_value <= 3);
    let keep = (mulligans >= 2 && lands >= 1 && spells >= 1)
        || ((2..=5).contains(&lands) && (early || mulligans > 0))
        || mulligans >= 4;
    b.actions
        .iter()
        .position(|a| a.mode_index == Some(usize::from(!keep)))
}

fn opening_bottom(b: &Board<'_>, remaining: usize) -> Option<usize> {
    let lands = b.hand().filter(|c| c.card_types.is_land).count();
    let cards = b.hand().count();
    let desired = ((cards.saturating_sub(remaining) + 1) / 2).clamp(2, 4);
    b.card_choice(|c| {
        if c.card_types.is_land {
            if lands > desired {
                100.0
            } else {
                -100.0
            }
        } else {
            -value::card(c.characteristics, c.registry_key)
                - 0.55 * f32::from(c.mana_cost.mana_value.saturating_sub(3))
        }
    })
}

fn pay(b: &Board<'_>) -> Option<usize> {
    if let Some(c) = b
        .raw
        .action_space
        .focus
        .first()
        .and_then(|id| b.object(*id))
    {
        if c.zone != ZoneType::Battlefield && c.kicker_cost > 0 && c.owner_id == b.raw.agent.id {
            if b.lands(true) < i32::from(c.mana_cost.mana_value) + c.kicker_cost {
                return b.first(Action::DeclineChoice);
            }
        } else if c.ward_life > 0 && c.ward_life >= b.raw.agent.life {
            return b.first(Action::DeclineChoice);
        }
    }
    b.first(Action::PayCost)
}

fn learn(b: &Board<'_>) -> Option<usize> {
    let removal_wanted = b.creatures(false).next().is_some();
    b.actions
        .iter()
        .enumerate()
        .filter_map(|(i, a)| {
            if a.action_type != Action::LearnTakeLesson {
                return None;
            }
            let c = b
                .raw
                .agent_sideboard
                .iter()
                .find(|c| Some(&c.candidate_id) == a.focus.first())?;
            let removal = profile(c.registry_key, 0)
                .is_some_and(|p| p.spell.polarity() == Some(Polarity::Harmful));
            Some((removal == removal_wanted, std::cmp::Reverse(i)))
        })
        .max()
        .map(|(_, std::cmp::Reverse(i))| i)
        .or_else(|| discard(b))
}

fn discard(b: &Board<'_>) -> Option<usize> {
    let spare_land = b.lands(false) >= 5;
    let decline = b.first(Action::DeclineChoice);
    b.card_choice(|c| {
        if c.card_types.is_land {
            if spare_land {
                100.0
            } else {
                -100.0
            }
        } else {
            -value::card(c.characteristics, c.registry_key)
        }
    })
    .filter(|&i| {
        decline.is_none()
            || (spare_land
                && b.actions[i]
                    .focus
                    .first()
                    .and_then(|id| b.object(*id))
                    .is_some_and(|c| c.card_types.is_land))
    })
    .or(decline)
}

fn select_card(b: &Board<'_>) -> Option<usize> {
    let short = b.lands(false) + (b.hand().filter(|c| c.card_types.is_land).count() as i32) < 4;
    b.card_choice(|c| {
        if c.card_types.is_land {
            if short {
                100.0
            } else {
                -1.0
            }
        } else {
            value::card(c.characteristics, c.registry_key)
        }
    })
}

fn fallback(b: &Board<'_>) -> usize {
    let desired = match b.raw.action_space.action_space_type {
        Space::Priority => b.first(Action::PriorityPassPriority),
        Space::DeclareAttacker | Space::DeclareBlocker => b.declared(false),
        _ => None,
    };
    desired
        .or_else(|| {
            b.actions
                .iter()
                .position(|a| a.action_type != Action::DeclineChoice)
        })
        .unwrap_or(b.actions.len() - 1)
}

#[cfg(test)]
mod tests;
#[cfg(test)]
mod v3;
