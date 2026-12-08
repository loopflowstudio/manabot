//! Estimate how a play changes the visible position, from casting through
//! resolution. Target prompts and priority use the same effect valuations.

use super::{
    combat::{self, Change},
    knowledge::{profile, Activation, Boost, Damage, Effects, Polarity, Profile, Removal, Sweep},
    mana::Mana,
    value, Board,
};
use crate::{
    agent::{
        action::ActionType as Action,
        continuation::ContinuationFrame,
        observation::{CharacteristicsData, PermanentData, StackObjectData, StackObjectKindData},
    },
    flow::turn::StepKind,
    state::{
        ability::{
            Actor, BoundController, EffectValue, ObjectSelector, StackAbilityKind, TargetSpec,
        },
        card::{CardType, Keyword, LoyaltyCost},
        game_object::PlayerId,
        mana::ManaCost,
        payment::Toward,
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

    pub(super) fn lethal(&self, effects: &Effects) -> bool {
        effects.parts().map(|e| self.face_damage(e)).sum::<i32>() >= self.board.raw.opponent.life
    }

    fn face_damage(&self, effects: &Effects) -> i32 {
        self.damage(&effects.burn)
            + if effects.target(0).is_some_and(TargetSpec::accepts_players)
                && !self.board.raw.opponent.hexproof
            {
                self.damage(&effects.damage)
            } else {
                0
            }
    }

    pub(super) fn preattack_boost(&self, effects: &Effects, before_attack: bool) -> f32 {
        let board = self.board;
        effects
            .parts()
            .filter(|e| e.pump.present())
            .map(|e| {
                board
                    .creatures(true)
                    .filter(|p| {
                        e.target(0)
                            .is_none_or(|spec| accepts(spec, p, board.raw.agent.id))
                    })
                    .take(12)
                    .map(|p| combat::preblock_boost(board, p, e.pump, before_attack))
                    .fold(0.0, f32::max)
            })
            .chain(
                effects
                    .modes
                    .iter()
                    .map(|mode| self.preattack_boost(mode, before_attack)),
            )
            .fold(0.0, f32::max)
    }

    pub(super) fn removal_matters(&self, effects: &Effects, precombat: bool) -> bool {
        let board = self.board;
        effects.parts().any(|e| {
            e.target(0).is_some_and(|spec| {
                board
                    .creatures(false)
                    .filter(|p| {
                        accepts(spec, p, board.raw.agent.id)
                            && !p.keywords.has(Keyword::Hexproof)
                            && p.ward_life < board.raw.agent.life
                    })
                    .any(|p| {
                        if precombat {
                            self.precombat_removal(e, p)
                        } else {
                            self.removes_creature(e, p)
                                && combat::live_gain(board, p, Change::Remove) > 0.0
                                || e.pump.power < 0
                                    && combat::live_gain(board, p, Change::Boost(e.pump)) > 0.0
                        }
                    })
            })
        }) || effects
            .modes
            .iter()
            .any(|mode| self.removal_matters(mode, precombat))
    }

    fn precombat_removal(&self, effects: &Effects, p: &PermanentData) -> bool {
        !p.tapped
            && value::is_creature(p)
            && (self.removes_creature(effects, p)
                || matches!(effects.removal, Some(Removal::Tap | Removal::CantBlock)))
            && combat::blocker_relief(self.board, p) > 0.0
    }

    fn removes_creature(&self, effects: &Effects, p: &PermanentData) -> bool {
        kills(effects, p, self.damage(&effects.damage))
            || matches!(
                effects.removal,
                Some(Removal::Bounce | Removal::Airbend | Removal::Control)
            )
            || effects.fight
                && self
                    .board
                    .creatures(true)
                    .take(12)
                    .any(|own| combat::fight_gain(own, p, true) > 0.0)
            || effects.bite
                && self
                    .board
                    .creatures(true)
                    .take(12)
                    .any(|own| combat::fight_gain(own, p, false) > 0.0)
            || effects.bite_sources > 0 && self.bite_gain(effects, p, &[], None) > 0.0
    }

    pub(super) fn poor_sweep(&self, effects: &Effects) -> bool {
        let life = self.board.raw.agent.life;
        let threshold = if life <= 6 { 0.5 } else { 1.5 };
        let mut has_sweep = false;
        let mut swing = 0.0;
        for (e, sweep) in effects.parts().filter_map(|e| Some((e, e.sweep?))) {
            if e.polarity != Polarity::Harmful && !e.damage.present() && e.removal.is_none() {
                continue;
            }
            has_sweep = true;
            let damage = self.damage(&e.damage);
            let target_ours = target_side(e.target(0)).unwrap_or(false);
            swing += self
                .sweep_victims(sweep, target_ours)
                .filter(|p| {
                    kills(e, p, damage)
                        || matches!(e.removal, Some(Removal::Bounce | Removal::Airbend))
                })
                .map(|p| {
                    let weight = if matches!(e.removal, Some(Removal::Bounce | Removal::Airbend))
                        && !p.is_token
                    {
                        0.45
                    } else {
                        1.0
                    };
                    weight * value::permanent(p) * if self.board.own(p) { -1.0 } else { 1.0 }
                })
                .sum::<f32>();
        }
        has_sweep && swing < threshold
            || !effects.modes.is_empty() && effects.modes.iter().all(|mode| self.poor_sweep(mode))
    }

    pub(super) fn playable_now(&self, effects: &Effects) -> bool {
        self.board.main_phase()
            || self.board.raw.turn.step == StepKind::End
            || self.lethal(effects)
            || self.board.in_combat() && self.combat_play(effects)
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
            .filter(|p| {
                effects
                    .target(0)
                    .is_none_or(|spec| accepts(spec, p, self.board.raw.agent.id))
            })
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
        let hostile = stack_effects(self.board, stack);
        let savable = effects.pump.keywords.has(Keyword::Hexproof)
            || hostile.is_some_and(|hostile| {
                hostile.parts().any(|e| {
                    if e.target(0)
                        .is_some_and(|spec| !accepts(spec, target, stack.controller_id))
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
        let selections = effects
            .modes
            .iter()
            .map(|mode| self.impact(mode))
            .fold(0.0, f32::max);
        selections
            + effects
                .parts()
                .map(|part| self.impact_part(part))
                .sum::<f32>()
    }

    fn impact_part(&self, effects: &Effects) -> f32 {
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
                    .filter(|p| {
                        !p.keywords.has(Keyword::Hexproof) && !p.keywords.has(Keyword::Shroud)
                    })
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
            let viable = board.creatures(false).filter(|p| {
                !p.keywords.has(Keyword::Hexproof)
                    && !p.keywords.has(Keyword::Shroud)
                    && !p.keywords.has(Keyword::Indestructible)
            });
            return base
                + viable
                    .map(|enemy| self.bite_gain(effects, enemy, &[], None))
                    .fold(0.0, f32::max);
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
                    accepts(spec, p, board.raw.agent.id)
                        && (beneficial
                            || (!p.keywords.has(Keyword::Hexproof)
                                && p.ward_life < board.raw.agent.life))
                })
                .map(|p| {
                    if beneficial {
                        self.benefit(effects, p)
                    } else {
                        self.harm(effects, p)
                    }
                })
                .fold(f32::NEG_INFINITY, f32::max);
            let graveyard = if spec.accepts_zone(ZoneType::Graveyard) {
                let you = PlayerId(board.raw.agent.id as usize);
                let cards = if spec.graveyard_predicates(you, you).next().is_some() {
                    &board.raw.agent_cards
                } else {
                    &board.raw.opponent_cards
                };
                cards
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
            let best = target.max(graveyard);
            if beneficial {
                return base + best.max(0.0);
            }
            return base - face_value
                + if spec.accepts_players() {
                    best.max(face_value)
                } else {
                    best
                };
        }
        base
    }

    fn sweep_victims(
        &self,
        sweep: Sweep,
        target_ours: bool,
    ) -> impl Iterator<Item = &PermanentData> {
        let board = self.board;
        let you = PlayerId(board.raw.agent.id as usize);
        [true, false]
            .into_iter()
            .filter(move |&own| match sweep.controller {
                None => true,
                Some(BoundController::TargetPlayer) => target_ours == own,
                _ => false,
            })
            .flat_map(move |own| board.permanents(own))
            .filter(move |p| {
                sweep
                    .clause
                    .permanent_predicates(
                        you,
                        PlayerId(p.controller_id as usize),
                        PlayerId(p.owner_id as usize),
                    )
                    .any(|filter| predicate(p, filter))
                    && match sweep.max_mana_value {
                        Some(EffectValue::X) => i32::from(p.mana_value()) <= self.x,
                        Some(EffectValue::Fixed(n)) => i32::from(p.mana_value()) <= *n,
                        _ => true,
                    }
            })
    }

    fn sweep_impact(&self, effects: &Effects, sweep: Sweep, target_ours: bool) -> f32 {
        let board = self.board;
        let harmful = effects.polarity == Polarity::Harmful
            || effects.damage.present()
            || effects.removal.is_some();
        self.sweep_victims(sweep, target_ours)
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
        if let Some((crew, Toward::Crew)) = a.tap_power() {
            let Some(vehicle) = self.source.filter(|p| !value::is_creature(p) && !p.tapped) else {
                return 0.0;
            };
            let taking_turn = board.own_turn();
            if taking_turn
                && (board.raw.turn.step != StepKind::BeginningOfCombat
                    || vehicle.entered_this_turn && !vehicle.keywords.has(Keyword::Haste))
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
        if a.tap_power().is_some() || a.stations() {
            return 0.0;
        }
        let draw_sink = self.source.is_some_and(|p| {
            p.is_token
                && p.card_types.is_artifact
                && a.sacrifices_source()
                && effects.parts().any(|e| e.cards > 0.0)
                && !effects.parts().any(|e| e.fetch)
        });
        if let Some(p) = self.source {
            if a.source_leaves() {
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
            if a.taps_source()
                && value::is_creature(p)
                && (board.precombat_main() || board.in_combat())
                && !p.is_summoning_sick
            {
                impact -= 0.5 * p.power as f32;
            }
        }
        if let Some(LoyaltyCost::Fixed(n)) = a.loyalty_cost() {
            impact += f32::from(n) * 0.35 + 0.65;
        }
        if a.discards_source()
            || a.discards_card()
            || a.sacrifice().is_some()
            || a.has_graveyard_exile_cost()
        {
            impact -= 1.25;
        }
        if a.life_cost() > 0 {
            impact -= value::life_loss(board.raw.agent.life, a.life_cost() as i32);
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
            && a.loyalty_cost().is_none()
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
        let board = self.board;
        let damage = self.damage(&effects.damage);
        let v = value::permanent(p);
        let shrinks = effects.pump.power < 0 || effects.pump.toughness < 0;
        let kills = kills(effects, p, damage);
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
        material + tempo + combat - scarcity - 0.38 * p.ward_cost as f32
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

    /// The {X} a soft counter asks for. A count of every card in your
    /// graveyard reads the visible graveyard, before anything the spell's
    /// earlier instructions add; other resolution-time values read as the
    /// announced X.
    fn counter_tax_x(&self, effects: &Effects) -> i32 {
        match effects.counter_tax_x {
            Some(EffectValue::Objects { of, in_zone: None })
                if matches!(of.as_ref(), ObjectSelector::Each { clause, controller: None, .. }
                    if clause.sole_zone_owner_predicate(ZoneType::Graveyard)
                        .is_some_and(|(owner, predicate)| owner == Actor::You && predicate.is_default())) =>
            {
                self.board.raw.agent.zone_counts[ZoneType::Graveyard as usize]
            }
            _ => self.x,
        }
    }

    fn stack_target(
        &self,
        effects: &Effects,
        spec: Option<&TargetSpec>,
        stack: &StackObjectData,
    ) -> f32 {
        if stack.controller_id == self.board.raw.agent.id
            || !accepts_stack(spec, stack, self.board.raw.agent.id)
            || effects
                .counter_tax(self.counter_tax_x(effects))
                .is_some_and(|tax| Mana::visible(self.board, false).total >= tax)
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
        // For a multi-mode spell, the announced target clauses are the
        // concatenation of the chosen bullets' clauses in printed order.
        let selected = frame
            .filter(|f| !effects.modes.is_empty() && !f.effect_execution.is_empty())
            .into_iter()
            .flat_map(crate::agent::effect_execution::chosen_spell_modes)
            .filter_map(|index| effects.modes.get(index))
            .flat_map(|mode| &mode.clauses)
            .nth(active);
        let (effects, spec) = if let Some(clause) = selected {
            (clause, clause.target(0))
        } else if effects.clauses.is_empty() {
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
        if spec.is_some_and(|spec| {
            let you = PlayerId(board.raw.agent.id as usize);
            if let Some(p) = permanent {
                p.keywords.has(Keyword::Shroud)
                    || spec.permanent_clause().is_none_or(|clause| {
                        clause
                            .permanent_predicates(
                                you,
                                PlayerId(p.controller_id as usize),
                                PlayerId(p.owner_id as usize),
                            )
                            .next()
                            .is_none()
                    })
            } else if player.is_some() {
                !spec.matches_player(you, PlayerId(id as usize))
            } else if let Some(card) = object.filter(|card| card.zone == ZoneType::Graveyard) {
                spec.graveyard_predicates(you, PlayerId(card.owner_id as usize))
                    .next()
                    .is_none()
            } else {
                false
            }
        }) {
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
                    .filter(|enemy| {
                        !enemy.keywords.has(Keyword::Hexproof)
                            && !enemy.keywords.has(Keyword::Shroud)
                    })
                    .map(|enemy| self.bite_gain(effects, enemy, &chosen, Some(p)))
                    .fold(0.0, f32::max)
            } else if !board.own(p) && !chosen.is_empty() {
                self.bite_gain(effects, p, &chosen, None)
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
        let known_side = target_side(spec).is_some()
            && (permanent.is_some() || object.is_some() || player.is_some());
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
                (Polarity::Beneficial, true) => {
                    let before_attack = board.precombat_main()
                        || board.own_turn() && board.raw.turn.step == StepKind::BeginningOfCombat;
                    let boost = if board.levers.trick_timing
                        && self.profile.printed.is_instant_speed()
                        && effects.pump.present()
                        && board.raw.stack_objects.is_empty()
                    {
                        combat::preblock_boost(board, p, effects.pump, before_attack)
                    } else {
                        0.0
                    };
                    self.benefit(effects, p) + 0.05 * material + boost
                }
                (Polarity::Harmful, false) => {
                    let lane = board.levers.removal_timing
                        && self.profile.printed.is_instant_speed()
                        && board.own_turn()
                        && matches!(
                            board.raw.turn.step,
                            StepKind::Main | StepKind::BeginningOfCombat
                        )
                        && self.precombat_removal(effects, p);
                    self.harm(effects, p) + 0.02 * material + if lane { 10.0 } else { 0.0 }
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

    fn bite_gain(
        &self,
        effects: &Effects,
        enemy: &PermanentData,
        chosen: &[&PermanentData],
        fighter: Option<&PermanentData>,
    ) -> f32 {
        if enemy.keywords.has(Keyword::Indestructible) {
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

fn kills(effects: &Effects, p: &PermanentData, damage: i32) -> bool {
    value::is_creature(p)
        && (p.toughness + effects.pump.toughness <= 0
            || !p.keywords.has(Keyword::Indestructible)
                && damage > 0
                && damage >= p.toughness - p.damage)
        || matches!(effects.removal, Some(Removal::Destroy))
            && !p.keywords.has(Keyword::Indestructible)
        || matches!(effects.removal, Some(Removal::Exile))
}

fn stack_effects(board: &Board<'_>, stack: &StackObjectData) -> Option<&'static Effects> {
    let definition = if stack.kind == StackObjectKindData::TriggeredAbility {
        board
            .raw
            .stack_objects
            .iter()
            .zip(&board.raw.continuation)
            .find(|(entry, _)| entry.stack_object_id == stack.stack_object_id)
            .and_then(|(_, frame)| frame.ability_definition())
            .unwrap_or(stack.source_card_registry_key)
    } else {
        stack.source_card_registry_key
    };
    let p = profile(definition, 0)?;
    let index = stack.ability_index.and_then(|i| usize::try_from(i).ok());
    let effects = match stack.kind {
        StackObjectKindData::Spell => p.spell(stack.kicked),
        StackObjectKindData::ActivatedAbility => &p.ability(index)?.effects,
        StackObjectKindData::TriggeredAbility => p.trigger(index)?,
    };
    Some(
        stack
            .chosen_mode
            .and_then(|mode| effects.modes.get(mode))
            .unwrap_or(effects),
    )
}

pub(super) fn doomed_to_removal(board: &Board<'_>, p: &PermanentData) -> bool {
    if p.keywords.has(Keyword::Hexproof)
        || !p.protection_from.is_empty()
        || !p.hexproof_from.is_empty()
        || p.counters.get("shield").is_some_and(|&n| n > 0)
    {
        return false;
    }
    board.raw.stack_objects.iter().any(|stack| {
        // Do not apply one clause's damage to another clause's target.
        stack.controller_id != board.raw.agent.id
            && matches!(stack.targets.as_slice(), [target] if target.permanent_id == Some(p.id))
            && stack_effects(board, stack).is_some_and(|effects| {
                effects.parts().any(|e| {
                    e.target(0)
                        .is_some_and(|spec| accepts(spec, p, stack.controller_id))
                        && kills(
                            e,
                            p,
                            e.damage.amount(
                                board.raw.opponent.graveyard_lessons,
                                board.creatures(false).count() as i32,
                                board
                                    .permanents(false)
                                    .iter()
                                    .filter(|p| p.card_types.is_land)
                                    .count() as i32,
                                stack.x,
                            ),
                        )
                })
            })
    })
}

fn target_side(spec: Option<&TargetSpec>) -> Option<bool> {
    spec?.preferred_actor().map(|actor| actor == Actor::You)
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

fn accepts(spec: &TargetSpec, permanent: &PermanentData, agent: i32) -> bool {
    !permanent.keywords.has(Keyword::Shroud)
        && spec.permanent_clause().is_some_and(|clause| {
            clause
                .permanent_predicates(
                    PlayerId(agent as usize),
                    PlayerId(permanent.controller_id as usize),
                    PlayerId(permanent.owner_id as usize),
                )
                .any(|rule| predicate(permanent, rule))
        })
}

fn accepts_stack(spec: Option<&TargetSpec>, stack: &StackObjectData, agent: i32) -> bool {
    let Some(spec) = spec else { return false };
    let you = PlayerId(agent as usize);
    let controller = PlayerId(stack.controller_id as usize);
    let targets = stack.targets.len();
    let ability_kind = match stack.kind {
        StackObjectKindData::ActivatedAbility => Some(StackAbilityKind::Activated),
        StackObjectKindData::TriggeredAbility => Some(StackAbilityKind::Triggered),
        StackObjectKindData::Spell => None,
    };
    if let Some(kind) = ability_kind {
        return spec.admits_ability(you, controller, kind, targets);
    }
    let Some(spell) = &stack.spell else {
        return false;
    };
    let mana_value = stack.effective_mana_value();
    // The observation does not distinguish spells cast from hand and exile.
    spec.spell_predicates(
        you,
        controller,
        PlayerId(spell.owner_id as usize),
        targets,
        None,
    )
    .any(|rule| observed_predicate(rule, &spell.characteristics, None, mana_value))
}

/// Only read restrictions represented by the visible effective
/// characteristics. The offers remain authoritative when a choice opens.
pub(super) fn predicate(p: &PermanentData, rule: &CardPredicate) -> bool {
    observed_predicate(rule, &p.characteristics, Some(p), Some(p.mana_value()))
}

fn observed_predicate(
    rule: &CardPredicate,
    characteristics: &CharacteristicsData,
    permanent: Option<&PermanentData>,
    mana_value: Option<u8>,
) -> bool {
    predicate_truth(rule, &|rule| {
        observed_predicate_atoms(rule, characteristics, permanent, mana_value)
    })
    .unwrap_or(true)
}

fn observed_predicate_atoms(
    rule: &CardPredicate,
    c: &CharacteristicsData,
    permanent: Option<&PermanentData>,
    mana_value: Option<u8>,
) -> Option<bool> {
    let CardPredicate {
        source_relation,
        named,
        keyword,
        no_counters,
        in_combat,
        attacking_alone,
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
        has_flashback,
        even_mana_value,
        supertype,
        any_of: _,
        none_of: _,
        min_power,
        min_toughness,
        max_toughness,
        toughness_greater_than_power,
        attacked_this_turn,
        dealt_damage_this_turn,
        has_dealt_damage_this_turn,
        counter_put_by_you_this_turn,
        equipped,
        card_type: _,
        card_types_any: _,
        subtype,
        max_power,
        min_mana_value,
        max_mana_value,
    } = rule;
    // Whether an Equipment is attached needs the other permanents' rows.
    let unknown = *equipped
        || *attacking_alone
        || source_relation.is_some()
        || subtype.is_some()
        || !subtypes_any.is_empty()
        || !colors_any.is_empty()
        || *no_abilities
        || *has_flashback
        || *no_counters
        || with_counter.is_some()
        || keyword.is_some_and(|k| k != Keyword::Flying);
    let creature = permanent.map_or(c.card_types.is_creature, value::is_creature);
    let types = types_match(c, rule, creature);
    let known = (!unknown).then_some(true);
    if mana_value.is_some_and(|value| {
        min_mana_value.is_some_and(|n| value < n)
            || max_mana_value.is_some_and(|n| value > n)
            || (*even_mana_value && !value.is_multiple_of(2))
    }) {
        return Some(false);
    }
    let Some(p) = permanent else {
        // Other spell restrictions may need facts the heuristic does not read.
        let type_only = named.is_none()
            && keyword.is_none()
            && !in_combat
            && !attacking_alone
            && !token
            && !attacking
            && !attacked_this_turn
            && !dealt_damage_this_turn
            && !has_dealt_damage_this_turn
            && counter_put_by_you_this_turn.is_none()
            && !tapped
            && !entered_this_turn
            && !from_battlefield_this_turn
            && !put_into_graveyard_this_turn
            && supertype.is_none()
            && min_power.is_none()
            && max_power.is_none()
            && min_toughness.is_none()
            && max_toughness.is_none()
            && !toughness_greater_than_power;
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
    if !min_power.is_none_or(|n| p.power >= n)
        || !max_power.is_none_or(|n| p.power <= n)
        || !min_toughness.is_none_or(|n| p.toughness >= i32::from(n))
        || !max_toughness.is_none_or(|n| p.toughness <= n)
        || (*toughness_greater_than_power && p.toughness <= p.power)
        || (*entered_this_turn && !p.entered_this_turn)
        || (*tapped && !p.tapped)
        || (*attacking && !p.attacking)
        || (*attacked_this_turn && !p.attacked_this_turn)
        || (*dealt_damage_this_turn && !p.dealt_damage_this_turn)
        || (*in_combat && !p.attacking && p.blocking.is_none())
        || (*keyword == Some(Keyword::Flying) && !p.keywords.has(Keyword::Flying))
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
