//! Estimate how a play changes the visible position, from casting through
//! resolution. Target prompts and priority use the same effect valuations.

use super::{
    combat::{self, Change},
    knowledge::{profile, Activation, Boost, Damage, Effects, Polarity, Profile, Removal, Sweep},
    mana::Mana,
    value, Board, RemovalTiming,
};
use crate::{
    agent::{
        action::ActionType as Action,
        continuation::ContinuationFrame,
        observation::{CharacteristicsData, PermanentData, StackObjectData, StackObjectKindData},
    },
    flow::turn::StepKind,
    state::{
        ability::{EffectValue, Scope, TargetSpec},
        card::{CardType, Keyword, LoyaltyCost},
        mana::ManaCost,
        predicate::CardPredicate,
        zone::ZoneType,
    },
};

pub(super) fn development(p: &Profile, board: &Board<'_>) -> f32 {
    let printed = p.printed;
    let types = &printed.types.types;
    if types.contains(&CardType::Creature) {
        let power = printed.power.unwrap_or(1);
        let toughness = printed.toughness.unwrap_or(2);
        let body = value::body(
            power,
            toughness,
            &crate::agent::observation::KeywordData::from_keywords(&printed.keywords),
        );
        let ramp = if p.mana_colors != 0 && board.lands() < 5 {
            0.9
        } else {
            0.0
        };
        let tempo = if board.creatures(true).take(2).count() < 2 {
            0.75
        } else {
            0.0
        };
        0.92 * body + p.entry_bonus + p.board_bonus + ramp + tempo
    } else if types.contains(&CardType::Planeswalker) {
        3.4 + 0.45 * printed.loyalty.unwrap_or(0) as f32 + p.board_bonus
    } else if printed.subtypes.iter().any(|s| s == "Equipment") {
        if board.creatures(true).next().is_some() {
            1.2 + 0.62 * boost_value(p.attachment) + p.entry_bonus
        } else {
            0.8
        }
    } else if printed.subtypes.iter().any(|s| s == "Vehicle") {
        0.42 * (printed.power.unwrap_or(0) + printed.toughness.unwrap_or(0)) as f32 + p.entry_bonus
    } else if p.spell.parts().any(|e| e.attach) {
        0.0
    } else if types.contains(&CardType::Enchantment) || types.contains(&CardType::Artifact) {
        1.0 + p.entry_bonus + p.board_bonus + if p.mana_colors != 0 { 1.2 } else { 0.0 }
    } else {
        0.0
    }
}

fn boost_value(boost: Boost) -> f32 {
    0.75 * boost.power.abs() as f32
        + 0.5 * boost.toughness.abs() as f32
        + 0.75
            * boost
                .keywords
                .iter()
                .filter(|k| {
                    matches!(
                        k,
                        Keyword::Flying
                            | Keyword::FirstStrike
                            | Keyword::DoubleStrike
                            | Keyword::Lifelink
                            | Keyword::Trample
                            | Keyword::Vigilance
                            | Keyword::Menace
                            | Keyword::Deathtouch
                            | Keyword::Indestructible
                    )
                })
                .count() as f32
}

pub(super) struct EffectContext<'a, 'b> {
    pub(super) board: &'b Board<'a>,
    pub(super) profile: &'static Profile,
    pub(super) source: Option<&'a PermanentData>,
    pub(super) x: i32,
    pub(super) instant_spell: bool,
}

#[derive(Clone, Copy, Default)]
struct Impact {
    score: f32,
    removes_creature: bool,
    opens_priority: bool,
    closed_removal: bool,
}

impl Impact {
    fn best(self, other: Self) -> Self {
        Self {
            closed_removal: self.closed_removal || other.closed_removal,
            ..if other.score > self.score {
                other
            } else {
                self
            }
        }
    }
}

impl EffectContext<'_, '_> {
    pub(super) fn choose_x(
        &self,
        effects: &Effects,
        offers: impl Iterator<Item = i32>,
    ) -> Option<i32> {
        if !effects.parts().any(|e| {
            e.damage.x != 0
                || e.burn.x != 0
                || e.sweep
                    .is_some_and(|s| matches!(s.max_mana_value, Some(EffectValue::X)))
        }) {
            return offers.max();
        }
        offers
            .map(|x| {
                let ctx = EffectContext { x, ..*self };
                let impact = if ctx.lethal(effects) {
                    10_000.0
                } else {
                    ctx.impact(effects)
                };
                (impact - 0.17 * x as f32, std::cmp::Reverse(x))
            })
            .max_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)))
            .map(|(_, std::cmp::Reverse(x))| x)
    }

    pub(super) fn wants_kicker(&self, cost: &ManaCost) -> bool {
        let Some(kicked) = &self.profile.kicked else {
            return false;
        };
        let base = &self.profile.spell;
        if self.lethal(base) {
            return false;
        }
        self.impact(kicked) - self.impact(base) > 0.17 * f32::from(cost.mana_value)
    }

    fn damage(&self, damage: &Damage) -> i32 {
        damage.amount(
            self.board.raw.agent.graveyard_lessons,
            if damage.creatures != 0 {
                self.board.creatures(true).count() as i32
            } else {
                0
            },
            if damage.lands != 0 {
                self.board.lands()
            } else {
                0
            },
            self.x,
        )
    }

    fn lethal(&self, effects: &Effects) -> bool {
        effects.parts().map(|e| self.face_damage(e)).sum::<i32>() >= self.board.raw.opponent.life
    }

    fn face_damage(&self, effects: &Effects) -> i32 {
        self.damage(&effects.burn)
            + if effects.target(0).is_some_and(target_player) && !self.board.raw.opponent.hexproof {
                self.damage(&effects.damage)
            } else {
                0
            }
    }

    pub(super) fn playable_now(&self, effects: &Effects) -> bool {
        self.board.main_phase()
            || self.board.raw.turn.step == StepKind::End
            || self.lethal(effects)
            || self.board.in_combat() && self.combat_play(effects)
    }

    pub(super) fn cast_impact(&self, effects: &Effects) -> Option<f32> {
        let timed = self.scored_impact(effects, true);
        if !(timed.opens_priority || self.playable_now(effects))
            || timed.closed_removal
                && !timed.removes_creature
                && self.scored_impact(effects, false).removes_creature
        {
            return None;
        }
        Some(timed.score)
    }

    pub(super) fn removal_opportunity(&self, effects: &Effects) -> (bool, bool) {
        let ungated = self.scored_impact(effects, false);
        let timed = self.scored_impact(effects, true);
        (
            ungated.removes_creature && ungated.score > 0.65,
            timed.removes_creature
                && timed.score > 0.65
                && (timed.opens_priority || self.playable_now(effects)),
        )
    }

    fn window(&self, target: &PermanentData, score: f32) -> Option<bool> {
        let board = self.board;
        let exceptions = match board.removal_timing {
            RemovalTiming::Immediate => return None,
            RemovalTiming::Hold => false,
            RemovalTiming::HoldWithExceptions => true,
        };
        if !board.raw.stack_objects.is_empty() {
            return None;
        }
        let step = board.raw.turn.step;
        if !board.own_turn()
            && match step {
                StepKind::DeclareAttackers
                | StepKind::DeclareBlockers
                | StepKind::FirstStrikeCombatDamage => target.attacking,
                StepKind::End => score > 0.65,
                StepKind::BeginningOfCombat if exceptions => {
                    combat::active_attack_trigger(board, target)
                }
                _ => false,
            }
        {
            return Some(true);
        }
        Some(
            exceptions
                && (board.own_turn()
                    && step == StepKind::BeginningOfCombat
                    && combat::blocker_relief(board, target) > 0.0
                    || score > 0.65
                        && board.opponent_shown_blue()
                        && board.opponent_open_mana() == 0),
        )
    }

    fn combat_play(&self, effects: &Effects) -> bool {
        effects.parts().any(|e| {
            e.polarity == Polarity::Harmful
                || e.self_pump
                || e.pump.present()
                || e.tokens > 0.0 && self.board.raw.turn.step == StepKind::DeclareAttackers
        }) || effects.modes.iter().any(|mode| self.combat_play(mode))
    }

    pub(super) fn response(&self, effects: &Effects, stack: &StackObjectData) -> f32 {
        if !effects.modes.is_empty() {
            return effects
                .modes
                .iter()
                .map(|mode| self.response(mode, stack))
                .fold(0.0, f32::max);
        }
        if self.lethal(effects) {
            return 10_000.0;
        }
        effects.parts().map(|e| self.response_part(e, stack)).sum()
    }

    fn response_part(&self, effects: &Effects, stack: &StackObjectData) -> f32 {
        if effects.counter && stack.controller_id != self.board.raw.agent.id {
            return self
                .stack_target(effects, effects.target(0), stack)
                .max(0.0);
        }
        if stack.controller_id == self.board.raw.agent.id
            || !(effects.pump.present() || effects.untap)
        {
            return 0.0;
        }
        stack
            .targets
            .iter()
            .filter_map(|t| self.board.permanent(t.permanent_id?))
            .filter(|p| self.board.own(p))
            .filter(|p| effects.target(0).is_none_or(|spec| accepts(spec, p, true)))
            .map(|p| self.rescue(effects, p, stack))
            .fold(0.0, f32::max)
    }

    fn rescue(&self, effects: &Effects, target: &PermanentData, stack: &StackObjectData) -> f32 {
        if !stack
            .targets
            .iter()
            .any(|t| t.permanent_id == Some(target.id))
        {
            return 0.0;
        }
        // A targeting spell or ability loses this target to hexproof.
        // Otherwise the boost must actually keep the creature alive.
        let hostile = profile(stack.source_card_registry_key, 0)
            .and_then(|p| match stack.kind {
                StackObjectKindData::Spell => Some(p.spell(stack.kicked)),
                StackObjectKindData::ActivatedAbility => Some(
                    &p.ability(stack.ability_index.and_then(|i| usize::try_from(i).ok()))?
                        .effects,
                ),
                StackObjectKindData::TriggeredAbility => {
                    p.trigger(stack.ability_index.and_then(|i| usize::try_from(i).ok()))
                }
            })
            .map(|p| {
                stack
                    .chosen_mode
                    .and_then(|mode| p.modes.get(mode))
                    .unwrap_or(p)
            });
        let savable = effects.pump.keywords.has(Keyword::Hexproof)
            || hostile.is_some_and(|hostile| {
                hostile.parts().any(|e| {
                    if e.target(0)
                        .is_some_and(|spec| !accepts(spec, target, false))
                    {
                        return false;
                    }
                    let damage = e.damage.amount(
                        self.board.raw.opponent.graveyard_lessons,
                        self.board.creatures(false).count() as i32,
                        self.board
                            .permanents(false)
                            .iter()
                            .filter(|p| p.card_types.is_land)
                            .count() as i32,
                        stack.x,
                    );
                    damage > 0
                        && damage >= target.toughness - target.damage
                        && (damage < target.toughness - target.damage + effects.pump.toughness
                            || effects.pump.keywords.has(Keyword::Indestructible))
                        || matches!(e.removal, Some(Removal::Destroy))
                            && effects.pump.keywords.has(Keyword::Indestructible)
                })
            });
        if savable {
            0.9 * value::permanent(target)
        } else {
            0.0
        }
    }

    pub(super) fn impact(&self, effects: &Effects) -> f32 {
        self.scored_impact(effects, true).score
    }

    fn scored_impact(&self, effects: &Effects, apply_window: bool) -> Impact {
        let apply_window = apply_window && self.instant_spell && !self.lethal(effects);
        let mut result = effects
            .modes
            .iter()
            .map(|mode| self.scored_impact(mode, apply_window))
            .fold(Impact::default(), Impact::best);
        let shared = effects
            .parts()
            .map(|part| self.impact_part(part, apply_window, &mut result))
            .sum::<f32>();
        result.score += shared;
        result
    }

    fn impact_part(&self, effects: &Effects, apply_window: bool, result: &mut Impact) -> f32 {
        let board = self.board;
        let face = self.face_damage(effects);
        let setup = if effects.fetch && !self.source.is_some_and(|p| p.card_types.is_land) {
            let lands = board.lands();
            let upcoming = board.hand().filter(|c| c.card_types.is_land).count() as i32;
            if lands < 5 && lands + upcoming < 6 {
                1.9 - 0.24 * (lands + upcoming - 2).max(0) as f32
            } else {
                0.3
            }
        } else {
            0.0
        };
        let filter_payoff = if effects.filters_draws
            && board.permanents(true).iter().any(|p| {
                !p.face_down
                    && !p.abilities_lost
                    && p.once_each_turn_used == 0
                    && profile(p.registry_key, 0).is_some_and(|p| p.rewards_filtering)
            }) {
            1.8
        } else {
            0.0
        };
        let face_value = value::life_loss(board.raw.opponent.life, face);
        let base = setup
            + filter_payoff
            + face_value
            + effects.cards
                * if board.creatures(true).next().is_none() {
                    0.8
                } else {
                    1.30
                }
            + (effects.tokens + effects.tokens_per_x * self.x as f32) * 1.85
            + (effects.life
                * if board.raw.agent.life <= 6 {
                    0.40
                } else {
                    0.12
                });
        if effects.counter {
            return board
                .raw
                .stack_objects
                .iter()
                .map(|stack| self.stack_target(effects, effects.target(0), stack))
                .fold(0.0, f32::max);
        }
        if let Some(sweep) = effects.sweep {
            let player =
                target_side(effects.target(0)).unwrap_or(effects.polarity == Polarity::Beneficial);
            return base + self.sweep_impact(effects, sweep, player);
        }
        if effects.self_pump {
            if effects.animates_source {
                return base
                    + self
                        .source
                        .filter(|p| !value::is_creature(p))
                        .map_or(0.0, |p| {
                            value::body(
                                p.power + effects.pump.power,
                                p.toughness + effects.pump.toughness,
                                &p.keywords,
                            )
                        });
            }
            return base + self.source.map_or(0.0, |p| self.benefit(effects, p));
        }
        if effects.removes_attached {
            return base
                + self
                    .source
                    .and_then(|p| p.attached_to)
                    .and_then(|id| board.permanent(id))
                    .map_or(0.0, |p| {
                        self.harm(effects, p) * if board.own(p) { -1.0 } else { 1.0 }
                    });
        }
        if effects.fight || effects.bite {
            return base
                + board
                    .creatures(false)
                    .take(12)
                    .filter(|p| !p.keywords.hexproof)
                    .map(|enemy| {
                        board
                            .creatures(true)
                            .take(12)
                            .map(|own| combat::fight_gain(own, enemy, effects.fight))
                            .fold(0.0, f32::max)
                    })
                    .fold(0.0, f32::max);
        }
        if effects.bite_sources > 0 {
            let viable = board
                .creatures(false)
                .filter(|p| !p.keywords.hexproof && !p.keywords.indestructible);
            let best = viable
                .map(|enemy| self.bite_target(effects, enemy, &[], None, apply_window))
                .fold(Impact::default(), Impact::best);
            result.removes_creature |= best.removes_creature;
            result.opens_priority |= best.opens_priority;
            result.closed_removal |= best.closed_removal;
            return base + best.score;
        }
        if let Some(spec) = effects.target(0) {
            let beneficial = match effects.polarity {
                Polarity::Beneficial => true,
                Polarity::Harmful => false,
                Polarity::Mixed | Polarity::Unknown => return base,
            };
            let target = board
                .permanents(beneficial)
                .iter()
                .filter(|p| {
                    accepts(spec, p, beneficial)
                        && (beneficial
                            || (!p.keywords.hexproof && p.ward_life < board.raw.agent.life))
                })
                .map(|p| {
                    if beneficial {
                        Impact {
                            score: self.benefit(effects, p),
                            ..Impact::default()
                        }
                    } else {
                        self.opposing_target(effects, p, apply_window)
                    }
                })
                .fold(
                    Impact {
                        score: f32::NEG_INFINITY,
                        ..Impact::default()
                    },
                    Impact::best,
                );
            let graveyard = if matches!(
                spec,
                TargetSpec::GraveyardCardYouOwn { .. }
                    | TargetSpec::GraveyardCardYouOwnWithinSourcePower { .. }
                    | TargetSpec::GraveyardCard { .. }
            ) {
                board
                    .raw
                    .agent_cards
                    .iter()
                    .filter(|c| c.zone == ZoneType::Graveyard && !c.card_types.is_land)
                    .map(|c| {
                        if effects.recurs_to_battlefield {
                            profile(c.registry_key, 0).map_or(0.0, |p| development(p, board))
                        } else {
                            0.62 * value::card(&c.characteristics, c.registry_key)
                        }
                    })
                    .fold(0.0, f32::max)
            } else {
                f32::NEG_INFINITY
            };
            let best = target.score.max(graveyard);
            if beneficial {
                return base + best.max(0.0);
            }
            if target.score >= graveyard && (!target_player(spec) || target.score >= face_value) {
                result.removes_creature |= target.removes_creature;
                result.opens_priority |= target.opens_priority;
            }
            result.closed_removal |= target.closed_removal;
            return base - face_value
                + if target_player(spec) {
                    best.max(face_value)
                } else {
                    best
                };
        }
        base
    }

    fn sweep_impact(&self, effects: &Effects, sweep: Sweep, target_ours: bool) -> f32 {
        let board = self.board;
        let harmful = effects.polarity == Polarity::Harmful
            || effects.damage.present()
            || effects.removal.is_some();
        [true, false]
            .into_iter()
            .filter(|&own| match sweep.scope {
                Scope::YouControl => own,
                Scope::OpponentsControl => !own,
                Scope::Battlefield => true,
                Scope::TargetPlayerControls => target_ours == own,
                _ => false,
            })
            .flat_map(|own| board.permanents(own))
            .filter(|p| {
                predicate(p, sweep.predicate)
                    && match sweep.max_mana_value {
                        Some(EffectValue::X) => i32::from(p.mana_value()) <= self.x,
                        Some(EffectValue::Fixed(n)) => i32::from(p.mana_value()) <= *n,
                        _ => true,
                    }
            })
            .map(|p| {
                if harmful {
                    self.harm(effects, p) * if board.own(p) { -1.0 } else { 1.0 }
                } else if board.own(p) && effects.pump.present() {
                    self.benefit(effects, p)
                } else {
                    0.0
                }
            })
            .sum()
    }

    pub(super) fn activation(&self, activation: &Activation) -> f32 {
        let a = activation.printed;
        let effects = &activation.effects;
        let board = self.board;
        if let Some(s) = board.raw.stack_objects.first() {
            let response = self.response(effects, s);
            let source_threatened = self.source.is_some_and(|p| {
                s.controller_id != board.raw.agent.id
                    && s.targets
                        .iter()
                        .any(|target| target.permanent_id == Some(p.id))
            });
            if effects.parts().any(|e| e.filters_draws) && source_threatened {
                return response
                    .max(self.impact(effects) - 0.17 * f32::from(a.mana_cost.mana_value));
            }
            return response;
        }
        let mut impact = self.impact(effects);
        if effects.parts().any(|e| e.fetch)
            && self.source.is_some_and(|p| p.card_types.is_land)
            && matches!(board.raw.turn.step, StepKind::Main | StepKind::End)
        {
            return 6.0;
        }
        if let Some(attach) = effects.parts().find(|e| e.attach) {
            // Moving a perfectly good Equipment back and forth is not a sink.
            let current = self
                .source
                .and_then(|s| s.attached_to)
                .and_then(|id| board.permanent(id));
            impact -= current.map_or(0.0, |p| self.benefit(attach, p) + 1.0);
        }
        if let Some(crew) = a.crew {
            let Some(vehicle) = self.source.filter(|p| !value::is_creature(p) && !p.tapped) else {
                return 0.0;
            };
            let taking_turn = board.own_turn();
            if taking_turn
                && (board.raw.turn.step != StepKind::BeginningOfCombat
                    || vehicle.entered_this_turn && !vehicle.keywords.haste)
                || !taking_turn
                    && (board.raw.turn.step != StepKind::DeclareAttackers
                        || !board.creatures(false).any(|p| p.attacking))
            {
                return 0.0;
            }
            let crew_available: i32 = board
                .creatures(true)
                .filter(|p| {
                    !p.tapped && (p.is_summoning_sick && taking_turn || p.power < vehicle.power)
                })
                .map(|p| p.power.max(0))
                .sum();
            return if vehicle.power > crew && crew_available >= crew {
                1.1
            } else {
                0.0
            };
        }
        if a.saddle.is_some() || a.station {
            return 0.0;
        }
        let draw_sink = self.source.is_some_and(|p| {
            p.is_token
                && p.card_types.is_artifact
                && a.sacrifice_source
                && effects.parts().any(|e| e.cards > 0.0)
                && !effects.parts().any(|e| e.fetch)
        });
        if let Some(p) = self.source {
            if a.sacrifice_source || a.exile_source || a.return_source {
                impact -= if p.card_types.is_land {
                    if board.lands() >= 7 {
                        0.65
                    } else {
                        2.25
                    }
                } else if value::is_creature(p) {
                    0.85 * value::permanent(p)
                } else if draw_sink {
                    // Spending the token converts stored value into a card.
                    // Defer when a spell can still use this turn's mana.
                    0.0
                } else {
                    0.55
                };
            }
            if a.tap_source
                && value::is_creature(p)
                && (board.precombat_main() || board.in_combat())
                && !p.is_summoning_sick
            {
                impact -= 0.5 * p.power as f32;
            }
        }
        if let Some(LoyaltyCost::Fixed(n)) = a.loyalty {
            impact += f32::from(n) * 0.35 + 0.65;
        }
        if a.discard_source || a.discard_card.is_some() || a.sacrifice.is_some() {
            impact -= 1.25;
        }
        if a.life_cost > 0 {
            impact -= value::life_loss(board.raw.agent.life, a.life_cost as i32);
        }
        if !self.playable_now(effects) {
            return 0.0;
        }
        if board.main_phase()
            && !(draw_sink
                && !board
                    .actions
                    .iter()
                    .any(|a| a.action_type == Action::PriorityCastSpell))
            && a.loyalty.is_none()
            && !effects
                .parts()
                .any(|e| e.attach || e.lasting || e.fight || e.bite)
            && !effects.has_harm()
        {
            // Keep mana for visible spells and take the sink at their end step.
            impact *= 0.35;
        }
        impact - if draw_sink { 0.07 } else { 0.17 } * f32::from(a.mana_cost.mana_value)
    }

    fn harm(&self, effects: &Effects, p: &PermanentData) -> f32 {
        self.harm_impact(effects, p).score
    }

    fn opposing_target(&self, effects: &Effects, p: &PermanentData, apply_window: bool) -> Impact {
        self.windowed_target(p, self.harm_impact(effects, p), apply_window)
    }

    fn windowed_target(&self, p: &PermanentData, mut harm: Impact, apply_window: bool) -> Impact {
        if apply_window && harm.removes_creature {
            match self.window(p, harm.score) {
                Some(true) => harm.opens_priority = true,
                Some(false) => {
                    return Impact {
                        score: f32::NEG_INFINITY,
                        closed_removal: true,
                        ..Impact::default()
                    }
                }
                None => (),
            }
        }
        harm
    }

    fn harm_impact(&self, effects: &Effects, p: &PermanentData) -> Impact {
        let board = self.board;
        let damage = self.damage(&effects.damage);
        let v = value::permanent(p);
        let shrinks = effects.pump.power < 0 || effects.pump.toughness < 0;
        let kills = value::is_creature(p)
            && (p.toughness + effects.pump.toughness <= 0
                || !p.keywords.indestructible && damage > 0 && damage >= p.toughness - p.damage)
            || matches!(effects.removal, Some(Removal::Destroy)) && !p.keywords.indestructible
            || matches!(effects.removal, Some(Removal::Exile));
        let live = matches!(
            board.raw.turn.step,
            StepKind::DeclareAttackers
                | StepKind::DeclareBlockers
                | StepKind::FirstStrikeCombatDamage
        );
        let combat = if live
            && (kills
                || matches!(
                    effects.removal,
                    Some(Removal::Bounce | Removal::Airbend | Removal::Control)
                )) {
            combat::live_gain(board, p, Change::Remove)
        } else if live && shrinks {
            combat::live_gain(board, p, Change::Boost(effects.pump))
        } else {
            0.0
        };
        let (material, clears_lane) = if kills {
            (0.95 * v - if p.is_token { 0.25 } else { 0.0 }, true)
        } else {
            match effects.removal {
                Some(Removal::Bounce) => (
                    if p.is_token {
                        0.90 * v
                    } else {
                        0.40 * v + 0.15 * f32::from(p.mana_value())
                    },
                    true,
                ),
                Some(Removal::Airbend) => {
                    let entry = if p.face_down {
                        0.0
                    } else {
                        profile(p.registry_key, 0).map_or(0.0, |p| p.entry_bonus)
                    };
                    let tempo = if p.is_token {
                        0.90 * v
                    } else {
                        1.45 - 0.8 * entry
                    };
                    (tempo, true)
                }
                Some(Removal::Control) => (
                    if effects.lasting {
                        1.65 * v
                    } else {
                        0.28 * v + 0.4 * p.power.max(0) as f32
                    },
                    true,
                ),
                Some(Removal::Tap) if !p.tapped => (0.11 * v, true),
                Some(Removal::Disable) => (0.65 * v, true),
                Some(Removal::Freeze) => (if p.tapped { 0.57 } else { 0.22 } * v, false),
                Some(Removal::CantBlock) => (0.0, !p.tapped),
                _ if damage > 0 && p.card_types.is_planeswalker => {
                    (v.min(0.8 * damage as f32), false)
                }
                _ if shrinks && effects.lasting => (0.50 * v.min(boost_value(effects.pump)), false),
                _ => (0.0, false),
            }
        };
        let tempo = if clears_lane
            && board.own_turn()
            && matches!(
                board.raw.turn.step,
                StepKind::Main | StepKind::BeginningOfCombat
            ) {
            combat::blocker_relief(board, p)
        } else {
            0.0
        };
        // The option is worth keeping when it removes only a small body.
        let scarcity =
            if kills && p.power < 3 && board.raw.agent.life > 7 && tempo <= 0.0 && combat <= 0.0 {
                1.5
            } else {
                0.0
            };
        Impact {
            score: material + tempo + combat - scarcity - 0.38 * p.ward_cost as f32,
            removes_creature: value::is_creature(p)
                && (kills
                    || matches!(
                        effects.removal,
                        Some(
                            Removal::Bounce
                                | Removal::Airbend
                                | Removal::Control
                                | Removal::Disable
                        )
                    )),
            opens_priority: false,
            closed_removal: false,
        }
    }

    fn benefit(&self, effects: &Effects, p: &PermanentData) -> f32 {
        let board = self.board;
        let mana = if effects.untap && p.tapped && p.card_types.is_land {
            0.6
        } else {
            0.0
        };
        let boost = if effects.attach && self.profile.attachment.present() {
            self.profile.attachment
        } else {
            effects.pump
        };
        if !value::is_creature(p) && !boost.keywords.has(Keyword::Haste) {
            return mana;
        }
        let lasting = effects.lasting || effects.attach;
        let live = matches!(
            board.raw.turn.step,
            StepKind::DeclareBlockers | StepKind::FirstStrikeCombatDamage
        );
        let mut gain = if live {
            combat::live_gain(board, p, Change::Boost(boost))
        } else {
            0.0
        };
        if lasting {
            gain += boost_value(boost) + 0.20 * value::permanent(p);
            if !p.tapped
                && !p.is_summoning_sick
                && board.own_turn()
                && board.raw.turn.step == StepKind::Main
            {
                gain += 0.65;
            }
        }
        if effects.untap
            && p.tapped
            && !board.own_turn()
            && matches!(
                board.raw.turn.step,
                StepKind::BeginningOfCombat | StepKind::DeclareAttackers
            )
        {
            gain += 0.45 * value::permanent(p);
        }
        if let Some(top) = board
            .raw
            .stack_objects
            .first()
            .filter(|s| s.controller_id != board.raw.agent.id)
        {
            gain += self.rescue(effects, p, top);
        }
        gain + mana
    }

    fn stack_target(
        &self,
        effects: &Effects,
        spec: Option<&TargetSpec>,
        stack: &StackObjectData,
    ) -> f32 {
        if stack.controller_id == self.board.raw.agent.id
            || !accepts_stack(spec, stack)
            || effects.counter_tax > 0
                && Mana::visible(self.board, false).total >= effects.counter_tax
        {
            return -1.0;
        }
        stack.spell.as_ref().map_or(2.3, |spell| {
            1.0 + 0.42 * value::card(&spell.characteristics, spell.registry_key)
                + 0.28 * f32::from(stack.effective_mana_value().unwrap_or(0))
        })
    }

    pub(super) fn target(
        &self,
        effects: &Effects,
        id: i32,
        frame: Option<&ContinuationFrame>,
    ) -> f32 {
        let board = self.board;
        let active = frame.and_then(|f| f.active_clause).unwrap_or(0);
        let (effects, spec) = if effects.clauses.is_empty() {
            (effects, effects.target(active))
        } else if let Some(clause) = effects.clauses.get(active) {
            (clause, clause.target(0))
        } else {
            return uncertain_target(board, id, false);
        };
        let permanent = board.permanent(id);
        let object = board.object(id);
        let player = if id == board.raw.agent.id {
            Some(true)
        } else if id == board.raw.opponent.id {
            Some(false)
        } else {
            None
        };
        let side = permanent
            .map(|p| match spec {
                Some(TargetSpec::PermanentYouOwn { .. }) => p.owner_id == board.raw.agent.id,
                _ => board.own(p),
            })
            .or_else(|| object.map(|c| c.owner_id == board.raw.agent.id))
            .or(player);
        let required_side = target_side(spec);
        if required_side
            .zip(side)
            .is_some_and(|(required, own)| required != own)
        {
            return f32::NEG_INFINITY;
        }
        if effects.counter {
            return board
                .raw
                .stack_objects
                .iter()
                .find(|s| s.stack_object_id == id)
                .map_or(-10.0, |s| self.stack_target(effects, spec, s));
        }
        if effects.bite_sources > 0 {
            let Some(p) = permanent else {
                return -10.0;
            };
            let chosen: Vec<_> = frame
                .into_iter()
                .flat_map(|f| &f.targets)
                .filter_map(|t| board.permanent(t.reference.object?))
                .filter(|p| board.own(p))
                .collect();
            return if active == 0 && board.own(p) {
                board
                    .creatures(false)
                    .filter(|enemy| !enemy.keywords.hexproof)
                    .map(|enemy| {
                        self.bite_target(effects, enemy, &chosen, Some(p), self.instant_spell)
                            .score
                    })
                    .fold(0.0, f32::max)
            } else if !board.own(p) && !chosen.is_empty() {
                self.bite_target(effects, p, &chosen, None, self.instant_spell)
                    .score
            } else {
                -10.0
            };
        }
        if effects.fight || effects.bite {
            if let Some(p) = permanent {
                let other = frame.and_then(|f| {
                    f.targets.iter().find_map(|t| {
                        board
                            .permanent(t.reference.object?)
                            .filter(|q| board.own(q) != board.own(p))
                    })
                });
                let own = board.own(p);
                let gain = |q: &PermanentData| {
                    let (ours, theirs) = if own { (p, q) } else { (q, p) };
                    combat::fight_gain(ours, theirs, effects.fight)
                };
                return other.map_or_else(
                    || board.creatures(!own).map(gain).fold(-0.1, f32::max),
                    gain,
                );
            }
        }
        let polarity = effects.polarity;
        let known_side = required_side.is_some() && side.is_some();
        if let Some(p) = permanent {
            let own = board.own(p);
            if own
                && polarity == Polarity::Harmful
                && matches!(effects.removal, Some(Removal::Airbend))
            {
                // Own cards can be worth recasting to escape removal or reuse an ETB.
                let threatened = board.raw.stack_objects.iter().any(|s| {
                    s.controller_id != board.raw.agent.id
                        && s.targets.iter().any(|t| t.permanent_id == Some(p.id))
                });
                return if p.is_token {
                    -10.0
                } else {
                    let entry = profile(p.registry_key, 0).map_or(0.0, |p| p.entry_bonus);
                    entry - 2.0 + if threatened { value::permanent(p) } else { 0.0 }
                };
            }
            let material = value::permanent(p);
            return match (polarity, own) {
                (Polarity::Beneficial, true) => self.benefit(effects, p) + 0.05 * material,
                (Polarity::Harmful, false) => {
                    let apply_window = self.instant_spell && !self.lethal(effects);
                    self.opposing_target(effects, p, apply_window).score + 0.02 * material
                }
                (Polarity::Beneficial, false) => -10.0 - self.benefit(effects, p).max(0.0),
                (Polarity::Harmful, true) => {
                    -10.0 - self.harm(effects, p).max(0.0) - 0.02 * material
                }
                (Polarity::Mixed | Polarity::Unknown, _) => uncertain_target(board, id, known_side),
            };
        }
        if let Some(c) = object {
            let own = c.owner_id == board.raw.agent.id;
            return match (polarity, own) {
                (Polarity::Beneficial, true) | (Polarity::Harmful, false) => {
                    value::card(c.characteristics, c.registry_key)
                }
                (Polarity::Mixed | Polarity::Unknown, _) => uncertain_target(board, id, known_side),
                _ => -10.0,
            };
        }
        if let Some(s) = board
            .raw
            .stack_objects
            .iter()
            .find(|s| s.stack_object_id == id)
        {
            return self.stack_target(effects, spec, s);
        }
        if let Some(own) = player {
            match (polarity, own) {
                (Polarity::Beneficial, true) => return 1.0,
                (Polarity::Harmful, false) => {
                    return value::life_loss(board.raw.opponent.life, self.damage(&effects.damage))
                }
                (Polarity::Beneficial, false) | (Polarity::Harmful, true) => return -10.0,
                _ => (),
            }
        }
        uncertain_target(board, id, known_side)
    }

    fn bite_target(
        &self,
        effects: &Effects,
        enemy: &PermanentData,
        chosen: &[&PermanentData],
        fighter: Option<&PermanentData>,
        apply_window: bool,
    ) -> Impact {
        let score = self.bite_gain(effects, enemy, chosen, fighter);
        self.windowed_target(
            enemy,
            Impact {
                score,
                removes_creature: score > 0.0,
                ..Impact::default()
            },
            apply_window,
        )
    }

    fn bite_gain(
        &self,
        effects: &Effects,
        enemy: &PermanentData,
        chosen: &[&PermanentData],
        fighter: Option<&PermanentData>,
    ) -> f32 {
        if enemy.keywords.indestructible {
            return 0.0;
        }
        let committed: i32 = chosen.iter().map(|p| combat::bite_damage(p, enemy)).sum();
        let lethal = (enemy.toughness - enemy.damage).max(1);
        if fighter.is_some() && committed >= lethal {
            return 0.0;
        }
        let mut damage = committed + fighter.map_or(0, |p| combat::bite_damage(p, enemy));
        if chosen.is_empty() || fighter.is_some() {
            let mut others: Vec<_> = self
                .board
                .creatures(true)
                .filter(|p| {
                    !chosen.iter().any(|other| p.id == other.id)
                        && fighter.is_none_or(|other| p.id != other.id)
                })
                .map(|p| combat::bite_damage(p, enemy))
                .collect();
            others.sort_unstable_by(|a, b| b.cmp(a));
            let slots = effects
                .bite_sources
                .saturating_sub(chosen.len() + usize::from(fighter.is_some()));
            damage += others.into_iter().take(slots).sum::<i32>();
        }
        if damage >= lethal {
            value::permanent(enemy)
        } else {
            0.0
        }
    }
}

fn target_player(spec: &TargetSpec) -> bool {
    matches!(
        spec,
        TargetSpec::AnyTarget
            | TargetSpec::Player
            | TargetSpec::Opponent
            | TargetSpec::PlayerOrPlaneswalker
            | TargetSpec::OpponentOrPlaneswalker
    )
}

// Legal target pools can be narrower than the effect's preferred side.
fn target_side(spec: Option<&TargetSpec>) -> Option<bool> {
    match spec? {
        TargetSpec::CreatureYouControl
        | TargetSpec::LandYouControl
        | TargetSpec::PermanentYouControl { .. }
        | TargetSpec::PermanentYouOwn { .. }
        | TargetSpec::GraveyardCardYouOwn { .. }
        | TargetSpec::GraveyardCardYouOwnWithinSourcePower { .. } => Some(true),
        TargetSpec::CreatureOpponentControls
        | TargetSpec::PermanentOpponentControls { .. }
        | TargetSpec::GraveyardCardOpponentOwns { .. }
        | TargetSpec::Opponent => Some(false),
        _ => None,
    }
}

pub(super) fn uncertain_target(board: &Board<'_>, id: i32, known_side: bool) -> f32 {
    if let Some(p) = board.permanent(id) {
        let cost = 0.02 * value::permanent(p).max(0.0);
        if known_side {
            return 1.0 + cost;
        }
        return if board.own(p) { -1.0 - cost } else { 1.0 };
    }
    if known_side {
        return 1.0;
    }
    if let Some(c) = board.object(id) {
        return if c.owner_id == board.raw.agent.id {
            -1.0
        } else {
            1.0
        };
    }
    if id == board.raw.opponent.id
        || board
            .raw
            .stack_objects
            .iter()
            .any(|s| s.stack_object_id == id && s.controller_id != board.raw.agent.id)
    {
        1.0
    } else {
        -1.0
    }
}

fn accepts(spec: &TargetSpec, p: &PermanentData, own: bool) -> bool {
    match spec {
        TargetSpec::Creature | TargetSpec::CreatureOrSpell => value::is_creature(p),
        TargetSpec::CreatureYouControl => own && value::is_creature(p),
        TargetSpec::CreatureOpponentControls => !own && value::is_creature(p),
        TargetSpec::LandYouControl => own && p.card_types.is_land,
        TargetSpec::AnyTarget => {
            value::is_creature(p) || p.card_types.is_planeswalker || p.card_types.is_battle
        }
        TargetSpec::PlayerOrPlaneswalker | TargetSpec::OpponentOrPlaneswalker => {
            p.card_types.is_planeswalker
        }
        TargetSpec::Permanent { predicate: rule } => predicate(p, rule),
        TargetSpec::PermanentYouControl { predicate: rule }
        | TargetSpec::PermanentYouOwn { predicate: rule } => own && predicate(p, rule),
        TargetSpec::PermanentOpponentControls { predicate: rule } => !own && predicate(p, rule),
        TargetSpec::SpellOrPermanent { min_mana_value } => p.mana_value() >= *min_mana_value,
        _ => false,
    }
}

fn accepts_stack(spec: Option<&TargetSpec>, stack: &StackObjectData) -> bool {
    let spell = stack.kind == StackObjectKindData::Spell;
    match spec {
        Some(TargetSpec::Spell | TargetSpec::CreatureOrSpell) => spell,
        Some(TargetSpec::Ability) => !spell,
        Some(TargetSpec::SpellOrAbilityWithSingleTarget) => stack.targets.len() == 1,
        Some(TargetSpec::SpellOrPermanent { min_mana_value }) => stack
            .effective_mana_value()
            .is_some_and(|mv| mv >= *min_mana_value),
        Some(TargetSpec::SpellMatching { predicate }) => stack.spell.as_ref().is_some_and(|card| {
            predicate_truth(predicate, &|rule| {
                observed_predicate_atoms(rule, &card.characteristics, None)
            })
            .unwrap_or(true)
        }),
        _ => false,
    }
}

/// Only read restrictions represented by the visible effective
/// characteristics. The offers remain authoritative when a choice opens.
pub(super) fn predicate(p: &PermanentData, rule: &CardPredicate) -> bool {
    predicate_truth(rule, &|rule| {
        observed_predicate_atoms(rule, &p.characteristics, Some(p))
    })
    .unwrap_or(true)
}

fn observed_predicate_atoms(
    rule: &CardPredicate,
    c: &CharacteristicsData,
    permanent: Option<&PermanentData>,
) -> Option<bool> {
    let CardPredicate {
        source_relation,
        named,
        keyword,
        no_counters,
        in_combat,
        token,
        with_counter,
        attacking,
        tapped,
        entered_this_turn,
        from_battlefield_this_turn,
        put_into_graveyard_this_turn,
        subtypes_any,
        colors_any,
        no_abilities,
        even_mana_value,
        supertype,
        any_of: _,
        none_of: _,
        min_power,
        min_toughness,
        max_toughness,
        card_type: _,
        card_types_any: _,
        subtype,
        max_power,
        min_mana_value,
        max_mana_value,
    } = rule;
    let unknown = source_relation.is_some()
        || subtype.is_some()
        || !subtypes_any.is_empty()
        || !colors_any.is_empty()
        || *no_abilities
        || *no_counters
        || *with_counter
        || keyword.is_some_and(|k| k != Keyword::Flying);
    let creature = permanent.map_or(c.card_types.is_creature, value::is_creature);
    let types = types_match(c, rule, creature);
    let known = (!unknown).then_some(true);
    let Some(p) = permanent else {
        // Stack targeting reads only the spell's type flags.
        let type_only = named.is_none()
            && keyword.is_none()
            && !in_combat
            && !token
            && !attacking
            && !tapped
            && !entered_this_turn
            && !from_battlefield_this_turn
            && !put_into_graveyard_this_turn
            && supertype.is_none()
            && min_power.is_none()
            && max_power.is_none()
            && min_toughness.is_none()
            && max_toughness.is_none()
            && min_mana_value.is_none()
            && max_mana_value.is_none()
            && !even_mana_value;
        return conjunction([types, known, type_only.then_some(true)]);
    };
    let supertype_matches = match supertype.as_deref() {
        None => Some(true),
        Some("legendary") => Some(p.is_legendary),
        Some("basic") => profile(p.registry_key, 0).map(|p| {
            p.printed
                .supertypes
                .iter()
                .any(|s| s.eq_ignore_ascii_case("basic"))
        }),
        _ => None,
    };
    if !min_mana_value.is_none_or(|n| p.mana_value() >= n)
        || !max_mana_value.is_none_or(|n| p.mana_value() <= n)
        || (*even_mana_value && !p.mana_value().is_multiple_of(2))
        || !min_power.is_none_or(|n| p.power >= n)
        || !max_power.is_none_or(|n| p.power <= n)
        || !min_toughness.is_none_or(|n| p.toughness >= i32::from(n))
        || !max_toughness.is_none_or(|n| p.toughness <= n)
        || (*entered_this_turn && !p.entered_this_turn)
        || (*tapped && !p.tapped)
        || (*attacking && !p.attacking)
        || (*in_combat && !p.attacking && p.blocking.is_none())
        || (*keyword == Some(Keyword::Flying) && !p.keywords.flying)
        || (*token && !p.is_token)
        || *from_battlefield_this_turn
        || *put_into_graveyard_this_turn
        || !rule.accepts_name(&p.characteristics.name)
    {
        return Some(false);
    }
    conjunction([types, known, supertype_matches])
}

/// A missing fact stays unknown when a branch negates it.
fn predicate_truth(
    rule: &CardPredicate,
    atoms: &impl Fn(&CardPredicate) -> Option<bool>,
) -> Option<bool> {
    let positive = atoms(rule);
    if positive == Some(false) {
        return positive;
    }
    let alternative = if rule.any_of.is_empty() {
        Some(true)
    } else {
        disjunction(
            rule.any_of
                .iter()
                .map(|child| predicate_truth(child, atoms)),
        )
    };
    let excluded = disjunction(
        rule.none_of
            .iter()
            .map(|child| predicate_truth(child, atoms)),
    );
    conjunction([positive, alternative, excluded.map(std::ops::Not::not)])
}

fn conjunction<const N: usize>(terms: [Option<bool>; N]) -> Option<bool> {
    if terms.contains(&Some(false)) {
        Some(false)
    } else if terms.contains(&None) {
        None
    } else {
        Some(true)
    }
}

fn disjunction(terms: impl IntoIterator<Item = Option<bool>>) -> Option<bool> {
    let mut result = Some(false);
    for term in terms {
        match term {
            Some(true) => return Some(true),
            None => result = None,
            Some(false) => {}
        }
    }
    result
}

fn types_match(c: &CharacteristicsData, rule: &CardPredicate, creature: bool) -> Option<bool> {
    let has = |kind| {
        Some(match kind {
            CardType::Creature => creature,
            CardType::Artifact => c.card_types.is_artifact,
            CardType::Enchantment => c.card_types.is_enchantment,
            CardType::Land => c.card_types.is_land,
            CardType::Planeswalker => c.card_types.is_planeswalker,
            CardType::Battle => c.card_types.is_battle,
            CardType::Kindred => c.card_types.is_kindred,
            // The public type flags combine these two types.
            CardType::Instant | CardType::Sorcery if c.card_types.is_spell => return None,
            CardType::Instant | CardType::Sorcery => false,
        })
    };
    let required = rule.card_type.map_or(Some(true), has);
    let either_spell_type = c.card_types.is_spell
        && rule.card_types_any.contains(&CardType::Instant)
        && rule.card_types_any.contains(&CardType::Sorcery);
    let alternative = if rule.card_types_any.is_empty() || either_spell_type {
        Some(true)
    } else {
        disjunction(rule.card_types_any.iter().copied().map(has))
    };
    conjunction([required, alternative])
}

#[cfg(test)]
mod predicate_tests {
    use super::*;

    #[test]
    fn heuristic_predicate_keeps_an_exclusion_with_unknown_facts_possible() {
        let p = PermanentData::default();
        assert!(predicate(
            &p,
            &CardPredicate::excluding(CardPredicate::subtype("Angel"))
        ));
        assert!(!predicate(
            &p,
            &CardPredicate::excluding(CardPredicate::default())
        ));
    }
}
