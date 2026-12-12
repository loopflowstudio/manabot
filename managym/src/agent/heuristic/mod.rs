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
        action::ActionSpaceKind as Space,
        action::{ActionType as Action, AgentError},
        observation::{
            object_records, ActionOption, CardData, ObjectData, Observation, PermanentData,
            PlayerData, SideboardCardData, StackObjectData, TurnData,
        },
    },
    decision_view::{DecisionHolder, DecisionView, PendingPrograms},
    flow::turn::StepKind,
    state::zone::ZoneType,
};
use prompt::Prompt;

/// Borrowed from a `DecisionView`, or from a live v11 observation.
struct Board<'a> {
    turn: &'a TurnData,
    agent: &'a PlayerData,
    agent_cards: &'a [CardData],
    agent_sideboard: &'a [SideboardCardData],
    agent_permanents: &'a [PermanentData],
    opponent: &'a PlayerData,
    opponent_cards: &'a [CardData],
    opponent_permanents: &'a [PermanentData],
    stack_objects: &'a [StackObjectData],
    space: Space,
    focus: &'a [i32],
    actions: &'a [ActionOption],
    holder: &'a DecisionHolder,
    pending: &'a PendingPrograms,
}

impl<'a> From<&'a DecisionView> for Board<'a> {
    fn from(view: &'a DecisionView) -> Self {
        let board = &view.board;
        Self {
            turn: &board.turn,
            agent: &board.agent,
            agent_cards: &board.agent_cards,
            agent_sideboard: &board.agent_sideboard,
            agent_permanents: &board.agent_permanents,
            opponent: &board.opponent,
            opponent_cards: &board.opponent_cards,
            opponent_permanents: &board.opponent_permanents,
            stack_objects: &board.stack_objects,
            space: view.space,
            focus: &view.focus,
            actions: &view.offers,
            holder: &view.holder,
            pending: &view.pending,
        }
    }
}

impl<'a> Board<'a> {
    fn permanents(&self, own: bool) -> &'a [PermanentData] {
        if own {
            self.agent_permanents
        } else {
            self.opponent_permanents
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
        object_records(
            self.agent_cards,
            self.opponent_cards,
            self.agent_permanents,
            self.opponent_permanents,
            self.stack_objects,
        )
        .find(|c| c.id == id)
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
        p.controller_id == self.agent.id
    }

    fn own_turn(&self) -> bool {
        self.turn.active_player_id == self.agent.id
    }

    fn main_phase(&self) -> bool {
        self.own_turn() && matches!(self.turn.step, StepKind::Main | StepKind::PostcombatMain)
    }

    fn precombat_main(&self) -> bool {
        self.own_turn() && self.turn.step == StepKind::Main
    }

    fn in_combat(&self) -> bool {
        matches!(
            self.turn.step,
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
        self.agent_cards.iter().filter(|c| c.zone == ZoneType::Hand)
    }

    fn opponent_tricks(&self) -> bool {
        self.opponent.zone_counts[ZoneType::Hand as usize] > 0
            && (self.opponent.mana.iter().any(|&n| n > 0)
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
    pub fn select_action_from_view(
        &mut self,
        view: &DecisionView,
        max_actions: Option<usize>,
    ) -> Result<usize, AgentError> {
        self.select(view.into(), max_actions)
    }

    /// [`Self::select_action_from_view`] for a live v11 observation. One that
    /// was serialized has lost its holder and is refused.
    // compatibility: remove in 0.4.0 (retire-v11-flat)
    pub fn select_action(
        &mut self,
        obs: &Observation,
        max_actions: Option<usize>,
    ) -> Result<usize, AgentError> {
        let Some((holder, pending)) = obs.decision.as_deref() else {
            return Err(AgentError(
                "heuristic needs a live observation; this one lost its decision holder".into(),
            ));
        };
        self.select(
            Board {
                turn: &obs.turn,
                agent: &obs.agent,
                agent_cards: &obs.agent_cards,
                agent_sideboard: &obs.agent_sideboard,
                agent_permanents: &obs.agent_permanents,
                opponent: &obs.opponent,
                opponent_cards: &obs.opponent_cards,
                opponent_permanents: &obs.opponent_permanents,
                stack_objects: &obs.stack_objects,
                space: obs.action_space.action_space_type,
                focus: &obs.action_space.focus,
                actions: &obs.action_space.actions,
                holder,
                pending,
            },
            max_actions,
        )
    }

    fn select(
        &mut self,
        mut board: Board<'_>,
        max_actions: Option<usize>,
    ) -> Result<usize, AgentError> {
        if max_actions == Some(0) {
            return Err(AgentError("heuristic max_actions must be positive".into()));
        }
        let actions = board.actions;
        let actions = &actions[..max_actions.unwrap_or(actions.len()).min(actions.len())];
        if actions.is_empty() {
            return Err(AgentError("heuristic received no legal offers".into()));
        }

        board.actions = actions;
        let prompt = Prompt::read(&board);
        if !matches!(prompt, Prompt::Declare(_)) {
            self.declaration = None;
        }
        if !matches!(prompt, Prompt::AssignCombatDamage) {
            self.damage_assignment = None;
        }
        let choice = match prompt {
            Prompt::OpeningKeep { mulligans } => choices::opening_keep(&board, mulligans),
            Prompt::OpeningBottom { remaining } => choices::opening_bottom(&board, remaining),
            Prompt::OpeningEntry | Prompt::OpeningExile => board.first(Action::SelectCard),
            Prompt::AnnounceX => priority::announce_x(&board),
            Prompt::DivideDamage => choices::divide_damage(&board),
            Prompt::AssignCombatDamage => {
                combat::assign_damage(&board, &mut self.damage_assignment)
            }
            Prompt::ChooseObject(action) => choices::choose_object(&board, action),
            Prompt::Scry(kept_on_top) => choices::scry(&board, kept_on_top),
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
}

#[cfg(test)]
mod tests;
