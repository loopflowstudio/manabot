//! Deterministic opponent shared by scalar and batch play. The selector reads
//! only live viewer observations and typed profiles of public card definitions.
//! Its only memory is the uncommitted part of the current combat declaration.

mod combat;
mod knowledge;
mod prompt;
mod value;

use crate::{
    agent::{
        action::{ActionSpaceKind as Space, ActionType as Action, AgentError},
        observation::{
            ActionOption, CardData, ObjectData, Observation, PermanentData, StackObjectKindData,
        },
    },
    flow::turn::StepKind,
    state::{ability::TargetSpec, zone::ZoneType},
};
use knowledge::{profile, Effects, Polarity};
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

    fn hand(&self) -> impl Iterator<Item = &'a CardData> {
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

    fn spell_on_stack(&self, own: bool) -> bool {
        self.raw.stack_objects.iter().any(|o| {
            o.kind == StackObjectKindData::Spell && (o.controller_id == self.raw.agent.id) == own
        })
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

    fn damage(&self, effects: &Effects, kicked: bool) -> i32 {
        effects.damage
            + effects.lesson_damage * self.raw.agent.graveyard_lessons
            + if kicked { effects.kicker_damage } else { 0 }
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
                Space::Priority => priority(&board),
                Space::ChooseTarget => target(&board),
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

fn priority(b: &Board<'_>) -> Option<usize> {
    if let Some(land) = b.first(Action::PriorityPlayLand) {
        return Some(land);
    }
    let passing = b.first(Action::PriorityPassPriority);
    if b.spell_on_stack(true) {
        return passing;
    }
    let activations = b.actions.iter().enumerate().filter_map(|(i, a)| {
        if a.action_type != Action::PriorityActivateAbility || a.is_mana_ability {
            return None;
        }
        let p = b.permanent(*a.focus.first()?)?;
        let effects = profile(p.registry_key, 0)?
            .ability(a.ability_index)
            .next()?;
        Some((i, p, effects))
    });
    if let Some((i, _, _)) = activations.clone().find(|(_, _, effects)| effects.fetch) {
        return Some(i);
    }
    let combat = b.raw.turn.step == StepKind::DeclareBlockers;
    if combat {
        if let Some((i, _, _)) = activations.clone().find(|(_, p, effects)| {
            effects.self_pump && combat::pump_gain(b, p.id, effects.pump) > 0.17
        }) {
            return Some(i);
        }
    }
    let casts = b.actions.iter().enumerate().filter_map(|(i, a)| {
        if a.action_type != Action::PriorityCastSpell {
            return None;
        }
        let c = b.object(*a.focus.first()?)?;
        let p = profile(c.registry_key, a.spell_profile);
        let mv = a.route_mana_value.unwrap_or(c.mana_cost.mana_value);
        if let Some(p) = p {
            let spell = &p.spell;
            if p.instant
                && b.own_turn()
                && matches!(b.raw.turn.step, StepKind::Upkeep | StepKind::Draw)
            {
                return None;
            }
            let worthwhile = match spell.polarity() {
                _ if spell.counter => b.spell_on_stack(false),
                Some(Polarity::Beneficial) if spell.pump != (0, 0) => {
                    combat
                        && b.creatures(true)
                            .any(|p| combat::pump_gain(b, p.id, spell.pump) > 0.17)
                }
                Some(Polarity::Harmful) => {
                    let damage = b.damage(
                        spell,
                        c.kicker_cost > 0 && b.lands(true) >= i32::from(mv) + c.kicker_cost,
                    );
                    (damage > 0
                        && matches!(
                            spell.target,
                            Some(TargetSpec::AnyTarget | TargetSpec::Player | TargetSpec::Opponent)
                        )
                        && damage >= b.raw.opponent.life)
                        || b.permanents(false).iter().any(|p| {
                            !p.card_types.is_land
                                && !p.keywords.hexproof
                                && (damage == 0 || lethal_damage(p, damage))
                        })
                }
                _ => !p.instant || combat || (!b.own_turn() && b.raw.turn.step == StepKind::End),
            };
            if !worthwhile {
                return None;
            }
        }
        Some((mv, std::cmp::Reverse(i)))
    });
    if let Some((_, std::cmp::Reverse(i))) = casts.max() {
        return Some(i);
    }
    if !b.own_turn() && b.raw.turn.step == StepKind::End {
        if let Some((i, _, _)) = activations
            .into_iter()
            .find(|(_, _, effects)| effects.cards > 0.0 || effects.life)
        {
            return Some(i);
        }
    }
    passing
}

fn lethal_damage(p: &PermanentData, damage: i32) -> bool {
    value::is_creature(p) && !p.keywords.indestructible && damage >= p.toughness - p.damage
}

fn target(b: &Board<'_>) -> Option<usize> {
    let source = b.raw.action_space.focus.iter().find_map(|id| b.object(*id));
    let frame = b.raw.continuation.iter().rev().find(|frame| {
        matches!(frame.kind, 4 | 5 | 8) && frame.controller == b.raw.agent.player_index as usize
    });
    let key = frame
        .and_then(|f| f.source.definition)
        .map(|id| id as i32)
        .or_else(|| source.as_ref().map(|c| c.registry_key))?;
    let p = profile(key, frame.map_or(0, |f| f.spell_profile))?;
    let effects = if let Some(ability) = frame.and_then(|f| f.ability) {
        p.ability(Some(ability)).next()?
    } else {
        frame.and_then(|f| p.modes.get(f.mode?)).unwrap_or(&p.spell)
    };
    let beneficial = effects.polarity()? == Polarity::Beneficial;
    let kicked = frame.is_some_and(|f| f.kicked)
        || source.is_some_and(|source| {
            b.raw.stack_objects.iter().any(|s| {
                s.kicked
                    && s.spell
                        .as_ref()
                        .is_some_and(|spell| spell.object_id == source.id)
            })
        });
    let damage = b.damage(effects, kicked);
    let decline = b.first(Action::DeclineChoice);
    b.actions
        .iter()
        .enumerate()
        .filter_map(|(i, a)| {
            if a.action_type != Action::ChooseTarget {
                return None;
            }
            let id = *a.focus.first()?;
            let score = if let Some(p) = b.permanent(id).filter(|p| b.own(p) == beneficial) {
                if beneficial {
                    let gain = if b.raw.turn.step == StepKind::DeclareBlockers {
                        combat::pump_gain(b, id, effects.pump)
                    } else {
                        0.0
                    };
                    value::permanent(p) * 0.2 + gain
                } else if damage > 0 && !lethal_damage(p, damage) {
                    -1.0
                } else {
                    value::permanent(p)
                }
            } else if let Some(s) = b
                .raw
                .stack_objects
                .iter()
                .find(|s| s.stack_object_id == id && s.controller_id != b.raw.agent.id)
            {
                if !beneficial {
                    4.0 + s.effective_mana_value().unwrap_or(0) as f32
                } else {
                    -3.0
                }
            } else if id == b.raw.opponent.id && !beneficial {
                if damage >= b.raw.opponent.life {
                    100.0
                } else {
                    0.1
                }
            } else if let Some(c) = b
                .object(id)
                .filter(|c| (c.owner_id == b.raw.agent.id) == beneficial)
            {
                value::card(c.characteristics, c.registry_key)
            } else {
                -10.0
            };
            Some((score, std::cmp::Reverse(i)))
        })
        .max_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)))
        .filter(|(value, _)| *value >= 0.0 || decline.is_none())
        .map(|(_, std::cmp::Reverse(i))| i)
        .or(decline)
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
