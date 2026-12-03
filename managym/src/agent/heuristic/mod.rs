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

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[doc(hidden)]
pub enum RemovalTiming {
    #[default]
    Immediate,
    Hold,
    HoldWithExceptions,
}

impl RemovalTiming {
    #[doc(hidden)]
    pub fn parse(name: &str) -> Option<Self> {
        match name {
            "v4" => Some(Self::Immediate),
            "hold" => Some(Self::Hold),
            "hold+exceptions" => Some(Self::HoldWithExceptions),
            _ => None,
        }
    }

    pub(crate) fn name(self) -> &'static str {
        match self {
            Self::Immediate => "v4",
            Self::Hold => "hold",
            Self::HoldWithExceptions => "hold+exceptions",
        }
    }
}

struct Board<'a> {
    raw: &'a Observation,
    actions: &'a [ActionOption],
    removal_timing: RemovalTiming,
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

    fn opponent_open_mana(&self) -> i32 {
        mana::Mana::visible(self, false).total + self.raw.opponent.lesson_mana.iter().sum::<i32>()
    }

    fn opponent_shown_blue(&self) -> bool {
        use crate::state::mana::Color;

        let blue = Color::Blue.bit();
        let all_colors = Color::COLORS
            .iter()
            .fold(0, |bits, color| bits | color.bit());
        let shows_blue = |key| {
            knowledge::profile(key, 0).is_some_and(|p| {
                p.color_bits & blue != 0
                    || p.mana_colors & blue != 0 && p.mana_colors & all_colors != all_colors
            })
        };
        self.permanents(false)
            .iter()
            .any(|p| !p.face_down && shows_blue(p.registry_key))
            || self.raw.opponent_cards.iter().any(|c| {
                !c.face_down
                    && matches!(c.zone, ZoneType::Graveyard | ZoneType::Exile)
                    && shows_blue(c.registry_key)
            })
            || self.raw.stack_objects.iter().any(|s| {
                s.controller_id == self.raw.opponent.id
                    && s.spell
                        .as_ref()
                        .is_some_and(|spell| shows_blue(spell.registry_key))
            })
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

/// Keep one selector per chooser. Env clones it when it forks and clears it
/// on reset. A declaration can span several visible decisions.
#[derive(Clone, Debug, Default)]
pub struct Heuristic {
    declaration: Option<combat::Plan>,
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
        self.select_with_timing(obs, max_actions, RemovalTiming::Immediate)
    }

    #[doc(hidden)]
    pub fn select_with_timing(
        &mut self,
        obs: &Observation,
        max_actions: Option<usize>,
        removal_timing: RemovalTiming,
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
            removal_timing,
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
            Prompt::SelectForLoss => choices::select_for_loss(&board),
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

    /// Diagnostics on hand copies with a worthwhile removal target, including
    /// those for which no cast is offered because their mana is committed.
    #[doc(hidden)]
    pub fn removal_opportunities(
        obs: &Observation,
        removal_timing: RemovalTiming,
    ) -> Vec<(i32, bool, bool)> {
        let board = Board {
            raw: obs,
            actions: &obs.action_space.actions,
            removal_timing,
        };
        if !matches!(Prompt::read(obs, board.actions), Prompt::Priority)
            || !obs.stack_objects.is_empty()
        {
            return Vec::new();
        }
        let mana = mana::Mana::visible(&board, true);
        board
            .hand()
            .filter_map(|card| {
                let profile = knowledge::profile(card.registry_key, 0)?;
                if !profile.printed.types.is_instant() {
                    return None;
                }
                let ctx = impact::EffectContext {
                    board: &board,
                    profile,
                    source: None,
                    x: 0,
                    instant_spell: true,
                };
                let (ungated, open) = ctx.removal_opportunity(&profile.spell);
                if !ungated {
                    return None;
                }
                let offered = board.actions.iter().any(|offer| {
                    offer.action_type == Action::PriorityCastSpell
                        && offer.focus.first() == Some(&card.id)
                });
                let has_mana = offered
                    || profile.printed.mana_cost.as_ref().is_none_or(|cost| {
                        mana.fits(
                            mana::Price::printed(cost),
                            mana::Price::printed(&Default::default()),
                        )
                    });
                Some((card.id, open, has_mana))
            })
            .collect()
    }
}

#[cfg(test)]
mod tests;
