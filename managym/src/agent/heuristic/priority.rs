//! Compare the board impact and timing of legal plays. Mana estimates only
//! rank plans of up to two plays; the native offer still decides legality.

use super::{
    combat::{self, Change},
    knowledge::{profile, Activation, Boost, Damage, Effects, Polarity, Profile, Removal, Sweep},
    value, Board,
};
use crate::{
    agent::{
        action::ActionType as Action,
        continuation::{kind, ContinuationFrame},
        observation::{CharacteristicsData, PermanentData, StackObjectData, StackObjectKindData},
    },
    flow::turn::StepKind,
    state::{
        ability::{EffectValue, Scope, TargetSpec},
        card::{CardType, Keyword, LoyaltyCost, ReplacementEffect},
        mana::{Color, ManaCost},
        predicate::CardPredicate,
        zone::ZoneType,
    },
};

#[derive(Default)]
struct Mana {
    total: i32,
    colors: [i32; 6],
    flexible: Vec<u8>,
}

impl Mana {
    fn visible(board: &Board<'_>, own: bool) -> Self {
        let player = if own {
            &board.raw.agent
        } else {
            &board.raw.opponent
        };
        let mut available = Self {
            total: player.mana.iter().sum(),
            colors: player.mana,
            flexible: Vec::new(),
        };
        for p in board.permanents(own).iter().filter(|p| {
            !p.tapped
                && !p.abilities_lost
                && (!value::is_creature(p) || !p.is_summoning_sick || p.keywords.haste)
        }) {
            let colors = profile(p.registry_key, 0).map_or(0, |p| p.mana_colors);
            if colors != 0 || p.card_types.is_land {
                available.total += 1;
                match colors.count_ones() {
                    0 => {}
                    1 => available.colors[colors.trailing_zeros() as usize] += 1,
                    _ => available.flexible.push(colors),
                }
            }
        }
        available
    }

    fn fits(&self, first: Price<'_>, second: Price<'_>) -> bool {
        if first.total + second.total > self.total {
            return false;
        }
        let costs = [first.cost, first.kicker, second.cost, second.kicker];
        let fixed: [i32; 6] = std::array::from_fn(|color| {
            costs
                .iter()
                .flatten()
                .map(|cost| i32::from(cost.cost[color]))
                .sum()
        });
        let hybrid = || {
            costs
                .iter()
                .flatten()
                .flat_map(|cost| cost.hybrid.iter())
                .map(|[a, b]| a.bit() | b.bit())
        };
        if hybrid().next().is_none() && fixed.iter().zip(self.colors).all(|(&n, have)| n <= have) {
            return true;
        }
        // Hall's condition for the pip-to-source matching. All pips whose
        // payment colors lie in a subset must fit sources offering that subset.
        // There are at most 63 subsets, regardless of the number of sources.
        let mut colors = hybrid().fold(0, |all, pip| all | pip);
        for (i, (&want, have)) in fixed.iter().zip(self.colors).enumerate() {
            if want > have {
                colors |= 1 << i;
            }
        }
        // A color with only fixed demand and enough fixed output cannot
        // constrain any remaining matching once those fixed pips are paid.
        let mut subset = colors;
        while subset != 0 {
            let mut balance = self.flexible.iter().filter(|&&m| m & subset != 0).count() as i32;
            for (i, (&want, have)) in fixed.iter().zip(self.colors).enumerate() {
                if subset & (1 << i) != 0 {
                    balance += have - want;
                }
            }
            if balance < hybrid().filter(|&pip| pip & subset == pip).count() as i32 {
                return false;
            }
            subset = (subset - 1) & colors;
        }
        true
    }

    fn color_capacity(&self, color: Color) -> i32 {
        self.colors[color as usize]
            + self
                .flexible
                .iter()
                .filter(|&&source| source & color.bit() != 0)
                .count() as i32
    }
}

#[derive(Clone, Copy)]
struct Price<'a> {
    cost: Option<&'a ManaCost>,
    kicker: Option<&'a ManaCost>,
    total: i32,
}

impl<'a> Price<'a> {
    fn printed(cost: &'a ManaCost) -> Self {
        Self {
            cost: Some(cost),
            kicker: None,
            total: i32::from(cost.mana_value),
        }
    }
}

struct Play<'a> {
    index: usize,
    object: i32,
    price: Price<'a>,
    impact: f32,
    wait_until_after_combat: bool,
}

pub(super) fn select(board: &Board<'_>) -> Option<usize> {
    let pass = board.first(Action::PriorityPassPriority);
    if board.actions.len() == 1 {
        return Some(0);
    }
    if board.first(Action::PriorityPlayLand).is_some() {
        return land(board);
    }
    let stack = board.raw.stack_objects.first();
    let main = board.own_turn()
        && matches!(
            board.raw.turn.step,
            StepKind::Main | StepKind::PostcombatMain
        );
    let precombat = main && board.raw.turn.step == StepKind::Main;
    let end_step = board.raw.turn.step == StepKind::End;
    let combat = in_combat(board);
    let mana = Mana::visible(board, true);
    let early_development = board.creatures(true).count() < 2;
    let mut plays = Vec::new();
    for (index, offer) in board.actions.iter().enumerate() {
        let Some(&id) = offer.focus.first() else {
            continue;
        };
        if offer.is_mana_ability {
            continue;
        }
        match offer.action_type {
            Action::PriorityCastSpell => {
                let Some(card) = board.object(id) else {
                    continue;
                };
                let Some(p) = profile(card.registry_key, offer.spell_profile) else {
                    continue;
                };
                let cost = p.cost().unwrap_or(&card.characteristics.mana_cost);
                let total = i32::from(offer.route_mana_value.unwrap_or(cost.mana_value));
                // Only the total for an alternative cost is projected.
                let price = Price {
                    cost: (total == i32::from(cost.mana_value)).then_some(cost),
                    kicker: None,
                    total,
                };
                let x_pips = price.cost.map_or(0, |cost| i32::from(cost.x));
                let waterbend_x = if x_pips == 0 {
                    p.printed
                        .required_waterbend()
                        .map_or(0, |cost| i32::from(cost.x))
                } else {
                    0
                };
                let helpers = || {
                    board
                        .permanents(true)
                        .iter()
                        .filter(|p| {
                            !p.tapped
                                && (value::is_creature(p) || p.card_types.is_artifact)
                                && !profile(p.registry_key, 0).is_some_and(|p| p.mana_colors != 0)
                        })
                        .count() as i32
                };
                let spare = (mana.total - total).max(0);
                let limit = if waterbend_x > 0 {
                    (spare + helpers()) / waterbend_x
                } else {
                    spare / x_pips.max(1)
                };
                let ctx = Context {
                    board,
                    profile: p,
                    source: None,
                    x: 0,
                    clause: 0,
                };
                let ctx = Context {
                    x: if x_pips > 0 || waterbend_x > 0 {
                        ctx.choose_x(p.spell(false), 0..=limit.min(i32::from(u8::MAX)))
                            .unwrap_or(0)
                    } else {
                        0
                    },
                    ..ctx
                };
                let mut price = Price {
                    total: total + (x_pips + waterbend_x) * ctx.x,
                    ..price
                };
                let kick = p.printed.optional_cost().filter(|kick| {
                    mana.fits(price, Price::printed(kick)) && ctx.wants_kicker(kick)
                });
                if let Some(kick) = kick {
                    price.total += i32::from(kick.mana_value);
                    price.kicker = Some(kick);
                }
                let effects = p.spell(kick.is_some());
                let body = development(p, board);
                let ready = p.printed.keywords.has(Keyword::Haste)
                    || p.entry_interacts
                    || p.attachment.present() && p.printed.subtypes.iter().any(|s| s == "Aura")
                    || p.spell.parts().any(|e| e.lasting)
                    || p.entry_bonus >= 1.35;
                let impact;
                let wait = if let Some(s) = stack {
                    impact = ctx.response(effects, s);
                    false
                } else if main {
                    impact = ctx.impact(effects) + body;
                    if precombat
                        && !early_development
                        && !ready
                        && (body > 0.0 || effects.parts().any(|e| e.cards > 0.0))
                    {
                        // A second main still has the same mana. Holding a
                        // spell here can preserve a blocking or bluff option.
                        true
                    } else {
                        precombat
                            && is_instant(p)
                            && effects
                                .parts()
                                .any(|e| matches!(e.removal, Some(Removal::Tap)))
                            && impact <= 1.3
                    }
                } else {
                    if !combat && !end_step && !ctx.lethal(effects) {
                        continue;
                    }
                    impact = ctx.impact(effects) + body;
                    if combat && !ctx.lethal(effects) && !ctx.combat_play(effects) {
                        continue;
                    }
                    false
                };
                if impact > 0.65 {
                    plays.push(Play {
                        index,
                        object: id,
                        price,
                        impact,
                        wait_until_after_combat: wait,
                    });
                }
            }
            Action::PriorityActivateAbility => {
                // A battlefield offer names the permanent, while other
                // activations name the physical card in its current zone.
                let source = board.permanent(id);
                let identity = source
                    .map(|p| (p.registry_key, ZoneType::Battlefield))
                    .or_else(|| board.object(id).map(|c| (c.registry_key, c.zone)));
                let Some((definition, zone)) = identity else {
                    continue;
                };
                let Some(p) = profile(definition, 0) else {
                    continue;
                };
                let Some(activation) = p.ability(offer.ability_index) else {
                    continue;
                };
                if source.is_some_and(|p| p.abilities_lost || p.face_down)
                    || activation.printed.zone.zone() != zone
                {
                    continue;
                }
                let cost = &activation.printed.mana_cost;
                let ctx = Context {
                    board,
                    profile: p,
                    source,
                    x: (mana.total - i32::from(cost.mana_value)).max(0) / i32::from(cost.x.max(1)),
                    clause: 0,
                };
                let impact = ctx.activation(activation, main, precombat, end_step, stack);
                if impact > 0.65 {
                    plays.push(Play {
                        index,
                        object: id,
                        price: Price::printed(cost),
                        impact,
                        wait_until_after_combat: false,
                    });
                }
            }
            _ => (),
        }
    }
    // Consider only the strongest dozen eligible first and second plays.
    // Stable ordering picks the earlier native offer whenever ranks tie.
    plays.sort_by(|a, b| b.impact.total_cmp(&a.impact));
    plays.truncate(12);
    let mut best = None;
    let mut best_score = 0.0;
    for first in plays.iter().filter(|p| !p.wait_until_after_combat) {
        // Two casts require an empty stack in a main phase. An activation
        // can consume a mana source or the target of a second play, so
        // only pack casts, through two distinct offered card identities.
        let followup = if main
            && stack.is_none()
            && board.actions[first.index].action_type == Action::PriorityCastSpell
        {
            plays
                .iter()
                .filter(|second| {
                    first.object != second.object
                        && board.actions[second.index].action_type == Action::PriorityCastSpell
                        && mana.fits(first.price, second.price)
                })
                .map(|p| 0.76 * p.impact)
                .fold(0.0, f32::max)
        } else {
            0.0
        };
        let score = first.impact + followup;
        if score > best_score {
            best = Some(first.index);
            best_score = score;
        }
    }
    best.or(pass)
}

fn land(board: &Board<'_>) -> Option<usize> {
    let hand = board.hand().filter(|c| !c.card_types.is_land);
    let available = Mana::visible(board, true);
    board
        .actions
        .iter()
        .enumerate()
        .filter(|(_, offer)| offer.action_type == Action::PriorityPlayLand)
        .map(|(i, offer)| {
            let profile = offer
                .focus
                .first()
                .and_then(|&id| board.object(id))
                .and_then(|land| profile(land.registry_key, offer.spell_profile));
            let colors = profile.map_or(0, |p| p.mana_colors);
            let tapped = profile.is_some_and(|p| {
                p.printed.replacement_effects.iter().any(|r| match r {
                    ReplacementEffect::EntersTapped => true,
                    ReplacementEffect::EntersTappedUnlessControls { predicate: rule } => {
                        !board.permanents(true).iter().any(|p| predicate(p, rule))
                    }
                    _ => false,
                })
            });
            let score = Color::COLORS
                .iter()
                .filter(|&&color| colors & color.bit() != 0)
                .map(|&color| {
                    let index = color as usize;
                    let demand = hand
                        .clone()
                        .map(|c| {
                            let cost = &c.mana_cost;
                            let shortage =
                                i32::from(cost.cost[index]) - available.color_capacity(color);
                            if shortage > 0 {
                                3.0 / f32::from(cost.mana_value.max(1))
                            } else {
                                0.05
                            }
                        })
                        .sum::<f32>();
                    demand + 0.2
                })
                .sum::<f32>();
            (
                score
                    - if tapped && board.lands(false) < 4 {
                        1.15
                    } else {
                        0.0
                    },
                std::cmp::Reverse(i),
            )
        })
        .max_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)))
        .map(|(_, std::cmp::Reverse(i))| i)
}

fn is_instant(p: &Profile) -> bool {
    p.printed.is_instant_speed()
}

fn development(p: &Profile, board: &Board<'_>) -> f32 {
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
        let ramp = if p.mana_colors != 0 && board.lands(false) < 5 {
            0.9
        } else {
            0.0
        };
        let tempo = if board.creatures(true).count() < 2 {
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

fn in_combat(board: &Board<'_>) -> bool {
    matches!(
        board.raw.turn.step,
        StepKind::BeginningOfCombat
            | StepKind::DeclareAttackers
            | StepKind::DeclareBlockers
            | StepKind::FirstStrikeCombatDamage
    )
}

struct Context<'a, 'b> {
    board: &'b Board<'a>,
    profile: &'static Profile,
    source: Option<&'a PermanentData>,
    x: i32,
    clause: usize,
}

impl Context<'_, '_> {
    fn choose_x(&self, effects: &Effects, offers: impl Iterator<Item = i32>) -> Option<i32> {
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
                let ctx = Context { x, ..*self };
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

    fn wants_kicker(&self, cost: &ManaCost) -> bool {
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
                self.board.lands(false)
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

    fn combat_play(&self, effects: &Effects) -> bool {
        effects.parts().any(|e| {
            e.polarity() == Polarity::Harmful
                || e.self_pump
                || e.pump.present()
                || e.tokens > 0.0 && self.board.raw.turn.step == StepKind::DeclareAttackers
        }) || effects.modes.iter().any(|mode| self.combat_play(mode))
    }

    fn response(&self, effects: &Effects, stack: &StackObjectData) -> f32 {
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

    fn impact(&self, effects: &Effects) -> f32 {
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
            let lands = board.lands(false);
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
        let base = setup
            + filter_payoff
            + value::life_loss(board.raw.opponent.life, face)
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
            let player = target_side(effects.target(0))
                .unwrap_or(effects.polarity() == Polarity::Beneficial);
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
            return base
                + viable
                    .map(|enemy| self.bite_gain(effects, enemy, &[], None))
                    .fold(0.0, f32::max);
        }
        if let Some(spec) = effects.target(0) {
            let beneficial = match effects.polarity() {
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
                        self.benefit(effects, p)
                    } else {
                        self.harm(effects, p)
                    }
                })
                .fold(f32::NEG_INFINITY, f32::max);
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
            let face_value = value::life_loss(board.raw.opponent.life, face);
            let best = target.max(graveyard);
            if beneficial {
                return base + best.max(0.0);
            }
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
        let harmful = effects.polarity() == Polarity::Harmful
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

    fn activation(
        &self,
        activation: &Activation,
        main: bool,
        precombat: bool,
        end_step: bool,
        stack: Option<&StackObjectData>,
    ) -> f32 {
        let a = activation.printed;
        let effects = &activation.effects;
        let board = self.board;
        if let Some(s) = stack {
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
                    if board.lands(false) >= 7 {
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
                && (precombat || in_combat(board))
                && !p.is_summoning_sick
            {
                impact -= 0.5 * p.power as f32;
            }
        }
        if let Some(LoyaltyCost::Fixed(n)) = a.loyalty {
            impact += f32::from(n) * 0.35 + 0.65;
        }
        if a.discard_source || a.discard_card || a.sacrifice.is_some() {
            impact -= 1.25;
        }
        if a.life_cost > 0 {
            impact -= value::life_loss(board.raw.agent.life, a.life_cost as i32);
        }
        if !main
            && !end_step
            && !self.lethal(effects)
            && !(in_combat(board) && self.combat_play(effects))
        {
            return 0.0;
        }
        if main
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

    fn target(&self, effects: &Effects, id: i32, frame: Option<&ContinuationFrame>) -> f32 {
        let board = self.board;
        let (effects, spec) = if effects.clauses.is_empty() {
            (effects, effects.target(self.clause))
        } else if let Some(clause) = effects.clauses.get(self.clause) {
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
            let Some(p) = board.permanent(id) else {
                return -10.0;
            };
            let chosen: Vec<_> = frame
                .into_iter()
                .flat_map(|f| &f.targets)
                .filter_map(|t| board.permanent(t.reference.object?))
                .filter(|p| board.own(p))
                .collect();
            return if self.clause == 0 && board.own(p) {
                board
                    .creatures(false)
                    .filter(|enemy| !enemy.keywords.hexproof)
                    .map(|enemy| self.bite_gain(effects, enemy, &chosen, Some(p)))
                    .fold(0.0, f32::max)
            } else if !board.own(p) && !chosen.is_empty() {
                self.bite_gain(effects, p, &chosen, None)
            } else {
                -10.0
            };
        }
        if effects.fight || effects.bite {
            if let Some(p) = board.permanent(id) {
                let other = frame.and_then(|f| {
                    f.targets.iter().find_map(|t| {
                        board
                            .permanent(t.reference.object?)
                            .filter(|q| board.own(q) != board.own(p))
                    })
                });
                return if board.own(p) {
                    other.map_or_else(
                        || {
                            board
                                .creatures(false)
                                .map(|q| combat::fight_gain(p, q, effects.fight))
                                .fold(-0.1, f32::max)
                        },
                        |q| combat::fight_gain(p, q, effects.fight),
                    )
                } else {
                    other.map_or_else(
                        || {
                            board
                                .creatures(true)
                                .map(|q| combat::fight_gain(q, p, effects.fight))
                                .fold(-0.1, f32::max)
                        },
                        |q| combat::fight_gain(q, p, effects.fight),
                    )
                };
            }
        }
        let polarity = effects.polarity();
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
                (Polarity::Harmful, false) => self.harm(effects, p) + 0.02 * material,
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

fn uncertain_target(board: &Board<'_>, id: i32, known_side: bool) -> f32 {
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
        TargetSpec::PlayerOrPlaneswalker => p.card_types.is_planeswalker,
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
            types_match(
                &card.characteristics,
                predicate,
                card.card_types.is_creature,
            )
        }),
        _ => false,
    }
}

/// Only read restrictions represented by the visible effective
/// characteristics. The offers remain authoritative when a choice opens.
fn predicate(p: &PermanentData, rule: &CardPredicate) -> bool {
    types_match(&p.characteristics, rule, value::is_creature(p))
        && rule.min_mana_value.is_none_or(|n| p.mana_value() >= n)
        && rule.max_mana_value.is_none_or(|n| p.mana_value() <= n)
        && rule.min_power.is_none_or(|n| p.power >= n)
        && rule.max_power.is_none_or(|n| p.power <= n)
        && rule
            .min_toughness
            .is_none_or(|n| p.toughness >= i32::from(n))
        && (!rule.tapped || p.tapped)
        && (!rule.attacking || p.attacking)
        && (!rule.in_combat || p.attacking || p.blocking.is_some())
        && (!rule.not_flying || !p.keywords.flying)
        && (rule.keyword != Some(Keyword::Flying) || p.keywords.flying)
        && (!rule.nonbasic
            || !profile(p.registry_key, 0).is_some_and(|p| {
                p.printed
                    .supertypes
                    .iter()
                    .any(|s| s.eq_ignore_ascii_case("basic"))
            }))
        && rule.token.is_none_or(|is_token| p.is_token == is_token)
        && (rule.any_of.is_empty() || rule.any_of.iter().any(|rule| predicate(p, rule)))
}

fn types_match(c: &CharacteristicsData, rule: &CardPredicate, creature: bool) -> bool {
    let has = |kind| match kind {
        CardType::Creature => creature,
        CardType::Artifact => c.card_types.is_artifact,
        CardType::Enchantment => c.card_types.is_enchantment,
        CardType::Land => c.card_types.is_land,
        CardType::Planeswalker => c.card_types.is_planeswalker,
        CardType::Battle => c.card_types.is_battle,
        CardType::Kindred => c.card_types.is_kindred,
        CardType::Instant | CardType::Sorcery => c.card_types.is_spell,
    };
    rule.card_type.is_none_or(has)
        && (rule.card_types_any.is_empty() || rule.card_types_any.iter().copied().any(has))
        && !rule.not_card_types.iter().copied().any(has)
}

fn prompt_context<'a, 'b>(
    board: &'b Board<'a>,
) -> Option<(Context<'a, 'b>, &'a Effects, Option<&'a ContinuationFrame>)> {
    let frame = board.raw.continuation.iter().rev().find(|f| {
        matches!(
            f.kind,
            kind::ANNOUNCEMENT | kind::RESOLUTION | kind::PLACING_TRIGGER
        ) && f.controller == board.raw.agent.player_index as usize
    });
    let source_id = frame
        .and_then(|f| f.source.object)
        .or_else(|| board.raw.action_space.focus.first().copied());
    let key = frame
        .and_then(|f| f.source.definition)
        .map(|id| id as i32)
        .or_else(|| board.object(source_id?).map(|c| c.registry_key))?;
    let p = profile(key, frame.map_or(0, |f| f.spell_profile))?;
    let effects = match frame {
        Some(f) if f.kind == kind::PLACING_TRIGGER => p.trigger(f.ability)?,
        Some(f) if f.kind == kind::RESOLUTION && f.ability.is_some() => p
            .ability(f.ability)
            .map(|a| &a.effects)
            .or_else(|| p.trigger(f.ability))?,
        Some(f) if f.ability.is_some() => &p.ability(f.ability)?.effects,
        _ => p.spell(frame.is_some_and(|f| f.kicked)),
    };
    let ctx = Context {
        board,
        profile: p,
        source: source_id.and_then(|id| board.permanent_object(id)),
        x: frame.map_or(0, |f| f.x),
        clause: frame.and_then(|f| f.active_clause).unwrap_or(0),
    };
    Some((ctx, effects, frame))
}

pub(super) fn announce_x(board: &Board<'_>) -> Option<usize> {
    let amounts = || {
        board.actions.iter().enumerate().filter_map(|(i, a)| {
            a.announces_x.then_some(())?;
            Some((i, i32::try_from(a.mode_index?).ok()?))
        })
    };
    let x = if let Some((ctx, effects, _)) = prompt_context(board) {
        ctx.choose_x(effects, amounts().map(|(_, x)| x))
    } else {
        amounts().map(|(_, x)| x).max()
    }?;
    amounts().find_map(|(i, amount)| (amount == x).then_some(i))
}

pub(super) fn pay(board: &Board<'_>) -> Option<usize> {
    let source = board
        .raw
        .action_space
        .focus
        .first()
        .and_then(|&id| board.object(id));
    if let Some((ctx, _, Some(frame))) = prompt_context(board) {
        if frame.kind == kind::ANNOUNCEMENT
            && frame.cost.is_none()
            && frame.ability.is_none()
            && source.is_some_and(|c| {
                c.zone != ZoneType::Battlefield && c.owner_id == board.raw.agent.id
            })
            && ctx
                .profile
                .printed
                .optional_cost()
                .is_some_and(|cost| !ctx.wants_kicker(cost))
        {
            return board.first(Action::DeclineChoice);
        }
    }
    if source.is_some_and(|c| c.ward_life > 0 && c.ward_life >= board.raw.agent.life) {
        return board.first(Action::DeclineChoice);
    }
    board.first(Action::PayCost)
}

pub(super) fn trigger_order(board: &Board<'_>) -> Option<usize> {
    board
        .actions
        .iter()
        .enumerate()
        .filter_map(|(i, a)| {
            let frame = board.raw.continuation.get(a.continuation_index?)?;
            let p = profile(frame.source.definition? as i32, 0)?;
            let ctx = Context {
                board,
                profile: p,
                source: None,
                x: frame.x,
                clause: 0,
            };
            let impact = ctx.impact(p.trigger(frame.ability)?);
            Some((impact, i))
        })
        .min_by(|a, b| a.0.total_cmp(&b.0))
        .map(|(_, i)| i)
}

pub(super) fn target(board: &Board<'_>) -> Option<usize> {
    let context = prompt_context(board).map(|(ctx, effects, frame)| {
        let effects = frame
            .and_then(|f| effects.modes.get(f.mode?))
            .unwrap_or(effects);
        (ctx, effects, frame)
    });
    let decline = board.first(Action::DeclineChoice);
    board
        .actions
        .iter()
        .enumerate()
        .filter_map(|(i, offer)| {
            if offer.action_type != Action::ChooseTarget {
                return None;
            }
            let id = *offer.focus.first()?;
            Some((
                context.as_ref().map_or_else(
                    || uncertain_target(board, id, false),
                    |(ctx, effects, frame)| ctx.target(effects, id, *frame),
                ),
                std::cmp::Reverse(i),
            ))
        })
        .max_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)))
        .filter(|(score, _)| *score > 0.0 || decline.is_none())
        .map(|(_, std::cmp::Reverse(i))| i)
        .or(decline)
}

pub(super) fn mode(board: &Board<'_>) -> Option<usize> {
    let (ctx, effects, _) = prompt_context(board)?;
    board
        .actions
        .iter()
        .enumerate()
        .filter_map(|(i, offer)| {
            if offer.action_type != Action::ChooseMode {
                return None;
            }
            let mode = effects.modes.get(offer.mode_index?)?;
            let impact = board
                .raw
                .stack_objects
                .first()
                .filter(|s| s.controller_id != board.raw.agent.id)
                .map_or_else(
                    || ctx.impact(mode),
                    |s| ctx.response(mode, s).max(ctx.impact(mode) * 0.35),
                );
            Some((impact, std::cmp::Reverse(i)))
        })
        .max_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)))
        .map(|(_, std::cmp::Reverse(i))| i)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn heuristic_mana_cannot_spend_one_flexible_source_twice() {
        let red = ManaCost::parse("{R}");
        let blue = ManaCost::parse("{U}");
        let hybrid = ManaCost::parse("{U/R}");
        let mut mana = Mana {
            total: 2,
            colors: [0, 0, 0, 0, 0, 1],
            flexible: vec![Color::Red.bit() | Color::Blue.bit()],
        };
        assert!(!mana.fits(Price::printed(&red), Price::printed(&blue)));
        assert!(!mana.fits(Price::printed(&red), Price::printed(&hybrid)));
        mana.colors[Color::Blue as usize] += 1;
        assert!(mana.fits(Price::printed(&red), Price::printed(&hybrid)));
    }
}
