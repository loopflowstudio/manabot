//! Deterministic opponent shared by scalar and batch play. The selector reads
//! only live viewer observations and typed profiles of public card definitions.
//! Its memory stays inside the current combat decision.

mod choices;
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

    fn permanent_object(&self, id: i32) -> Option<&'a PermanentData> {
        self.permanent(id).or_else(|| {
            self.permanents(true)
                .iter()
                .chain(self.permanents(false))
                .find(|p| p.object_id == Some(id))
        })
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
    damage_assignment: Option<combat::DamageAssignment>,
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
        let prompt = Prompt::read(obs, actions);
        if !matches!(prompt, Prompt::Obligation(32)) {
            self.damage_assignment = None;
        }
        let choice = match prompt {
            Prompt::OpeningKeep { mulligans } => choices::opening_keep(&board, mulligans),
            Prompt::OpeningBottom { remaining } => choices::opening_bottom(&board, remaining),
            Prompt::OpeningEntry => board.first(Action::SelectCard),
            Prompt::AnnounceX => priority::announce_x(&board),
            Prompt::DivideDamage => choices::divide_damage(&board),
            Prompt::Obligation(32) => combat::assign_damage(&board, &mut self.damage_assignment),
            Prompt::Obligation(22) => choices::surveil(&board),
            Prompt::Obligation(23 | 27) => choices::order_library(&board),
            Prompt::ChooseCostObject | Prompt::Obligation(4 | 16 | 18 | 26)
                if space == Space::LookAndSelect =>
            {
                choices::select_for_loss(&board)
            }
            Prompt::Obligation(19) => choices::place_stun_counter(&board),
            Prompt::PayWithObjects | Prompt::ManaAbility => choices::tap_for_cost(&board),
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
                Space::PayOrNot => priority::pay(&board),
                Space::Learn => choices::learn(&board),
                Space::Discard => choices::discard(&board),
                Space::LookAndSelect => choices::select_card(&board),
                Space::Scry => choices::scry(&board),
                Space::Waterbend => choices::tap_for_cost(&board),
                Space::LegendRule => choices::keep_legend(&board),
                Space::OrderTriggers => priority::trigger_order(&board),
                _ => None,
            },
        };
        Ok(choice.unwrap_or_else(|| fallback(&board)))
    }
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
