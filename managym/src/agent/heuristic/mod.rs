//! Deterministic opponent shared by scalar and batch play. The selector reads
//! only live viewer observations and typed profiles of public card definitions.
//! Its memory stays inside the current combat decision.

mod choices;
mod combat;
mod impact;
mod knowledge;
mod mana;
mod priority;
mod prompt;
mod value;

use crate::{
    agent::{
        action::{ActionType as Action, AgentError},
        observation::{ActionOption, CardData, ObjectData, Observation, PermanentData},
    },
    flow::turn::StepKind,
    state::zone::ZoneType,
};
use prompt::Prompt;

struct Board<'a> {
    raw: &'a Observation,
    actions: &'a [ActionOption],
    levers: Levers,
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

    fn main_phase(&self) -> bool {
        self.own_turn()
            && matches!(
                self.raw.turn.step,
                StepKind::Main | StepKind::PostcombatMain
            )
    }

    fn precombat_main(&self) -> bool {
        self.own_turn() && self.raw.turn.step == StepKind::Main
    }

    fn in_combat(&self) -> bool {
        matches!(
            self.raw.turn.step,
            StepKind::BeginningOfCombat
                | StepKind::DeclareAttackers
                | StepKind::DeclareBlockers
                | StepKind::FirstStrikeCombatDamage
        )
    }

    fn lands(&self) -> i32 {
        self.permanents(true)
            .iter()
            .filter(|p| p.card_types.is_land)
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

    /// Priority, mode and target choices keep the first offer at equal score.
    fn preferred_offer(
        &self,
        score: impl Fn(&ActionOption) -> Option<f32>,
    ) -> Option<(usize, f32)> {
        self.actions
            .iter()
            .enumerate()
            .filter_map(|(i, a)| Some((i, score(a)?)))
            .min_by(|(_, a), (_, b)| b.total_cmp(a))
    }

    fn card_choice(&self, rank: impl Fn(ObjectData<'a>) -> f32) -> Option<usize> {
        self.actions
            .iter()
            .enumerate()
            .filter_map(|(i, a)| Some((rank(self.object(*a.focus.first()?)?), i)))
            .max_by(|a, b| a.0.total_cmp(&b.0))
            .map(|(_, i)| i)
    }

    fn permanent_choice(&self, rank: impl Fn(&PermanentData) -> f32) -> Option<usize> {
        self.actions
            .iter()
            .enumerate()
            .filter_map(|(i, a)| Some((rank(self.permanent_object(*a.focus.first()?)?), i)))
            .max_by(|a, b| a.0.total_cmp(&b.0))
            .map(|(_, i)| i)
    }
}

/// Temporary treatments for the paired Rust heuristic benchmark.
#[doc(hidden)]
#[derive(Clone, Copy, Debug, Default)]
pub struct Levers {
    pub reply_losses: bool,
    pub attack_ties: bool,
    pub wide_search: bool,
    pub combat_triggers: bool,
    pub trick_timing: bool,
    pub removal_timing: bool,
    pub own_end_step: bool,
    pub sweeper_patience: bool,
    pub flash_ambush: bool,
    pub open_mana: bool,
    pub doomed_sacrifice: bool,
}

/// Keep one selector per chooser. Env clones it when it forks and clears
/// combat memory on reset. A declaration can span several visible decisions.
#[derive(Clone, Debug, Default)]
pub struct Heuristic {
    levers: Levers,
    declaration: Option<combat::Plan>,
    damage_assignment: Option<combat::DamageAssignment>,
}

impl Heuristic {
    #[doc(hidden)]
    pub fn with_levers(levers: Levers) -> Self {
        Self {
            levers,
            ..Self::default()
        }
    }

    pub fn reset(&mut self) {
        self.declaration = None;
        self.damage_assignment = None;
    }

    /// Instant-speed offers the benchmark can track after a main-phase pass.
    /// The benchmark samples this outside the timed selector for both seats.
    #[doc(hidden)]
    pub fn main_phase_instants(obs: &Observation, max_actions: usize) -> Vec<(i32, u8)> {
        let board = Board {
            raw: obs,
            actions: &obs.action_space.actions[..max_actions.min(obs.action_space.actions.len())],
            levers: Levers::default(),
        };
        if !board.main_phase() || !obs.stack_objects.is_empty() {
            return Vec::new();
        }
        board
            .actions
            .iter()
            .filter_map(|offer| {
                if offer.action_type != Action::PriorityCastSpell {
                    return None;
                }
                let id = *offer.focus.first()?;
                let p = knowledge::profile(board.object(id)?.registry_key, offer.spell_profile)?;
                p.printed
                    .is_instant_speed()
                    .then_some((id, offer.spell_profile))
            })
            .collect()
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

        let board = Board {
            raw: obs,
            actions,
            levers: self.levers,
        };
        let prompt = Prompt::read(obs, actions);
        if !matches!(prompt, Prompt::Declare(_)) {
            self.declaration = None;
        }
        if !matches!(prompt, Prompt::AssignCombatDamage) {
            self.damage_assignment = None;
        }
        let choice = match prompt {
            Prompt::OpeningKeep { mulligans } => choices::opening_keep(&board, mulligans),
            Prompt::OpeningBottom { remaining } => choices::opening_bottom(&board, remaining),
            Prompt::OpeningEntry => board.first(Action::SelectCard),
            Prompt::AnnounceX => priority::announce_x(&board),
            Prompt::DivideDamage => choices::divide_damage(&board),
            Prompt::AssignCombatDamage => {
                combat::assign_damage(&board, &mut self.damage_assignment)
            }
            Prompt::ChooseObject(frame) => choices::choose_object(&board, frame),
            Prompt::Scry(frame) => choices::scry(&board, frame),
            Prompt::Surveil => choices::surveil(&board),
            Prompt::OrderLibrary => choices::order_library(&board),
            Prompt::SelectForLoss { announced_cost } => {
                choices::select_for_loss(&board, announced_cost)
            }
            Prompt::Stun => choices::place_stun_counter(&board),
            Prompt::TapForCost => choices::tap_for_cost(&board),
            Prompt::Declare(declaration) => {
                combat::declare(&board, declaration, &mut self.declaration)
            }
            Prompt::Name => board.actions.iter().position(prompt::is_name),
            Prompt::Priority => priority::select(&board),
            Prompt::Target => priority::target(&board),
            Prompt::Mode => priority::mode(&board),
            Prompt::PayOrNot => priority::pay(&board),
            Prompt::Learn => choices::learn(&board),
            Prompt::Discard => choices::discard(&board),
            Prompt::SelectCard => choices::select_card(&board),
            Prompt::KeepLegend => choices::keep_legend(&board),
            Prompt::OrderTriggers => priority::trigger_order(&board),
            Prompt::GameOver => None,
        };
        Ok(choice.unwrap_or_else(|| {
            actions
                .iter()
                .position(|a| a.action_type != Action::DeclineChoice)
                .unwrap_or(actions.len() - 1)
        }))
    }
}

#[cfg(test)]
mod tests;
