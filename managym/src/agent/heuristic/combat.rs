//! Score visible combat assignments, then consume the plan through legal offers.
//! Search spends a fixed number of fight evaluations even on wide boards.

use super::{
    knowledge::{profile, Boost},
    value, Board,
};
use crate::{
    agent::observation::{KeywordData, PermanentData},
    state::{
        card::{CardType, Keyword, SourceQuality},
        mana::Color,
    },
};

const FIGHTS: usize = 1024;
const BOARD_WIDTH: usize = 12;
const MULTIBLOCK_WIDTH: usize = 7;

#[derive(Clone, Copy)]
struct Fighter<'a> {
    body: &'a PermanentData,
    power: i32,
    toughness: i32,
    damage: i32,
    colors: u8,
    value: f32,
    boost: Boost,
}

impl<'a> Fighter<'a> {
    fn new(body: &'a PermanentData) -> Self {
        let colors = body.colors.as_ref().map_or_else(
            || {
                profile(body.registry_key, 0)
                    .map_or_else(|| body.mana_cost.color_bits(), |p| p.color_bits)
            },
            |colors| {
                Color::COLORS.iter().fold(0, |bits, &color| {
                    if colors.iter().any(|name| {
                        name.eq_ignore_ascii_case(SourceQuality::Color(color).wire_name())
                    }) {
                        bits | color.bit()
                    } else {
                        bits
                    }
                })
            },
        );
        Self {
            body,
            power: body.power.max(0),
            toughness: body.toughness,
            damage: body.damage,
            colors,
            value: value::permanent(body),
            boost: Boost::default(),
        }
    }

    fn boosted(self, boost: Boost) -> Self {
        Self {
            power: (self.body.power + boost.power).max(0),
            toughness: self.toughness + boost.toughness,
            boost,
            ..self
        }
    }

    fn keyword(self, keyword: Keyword, printed: impl FnOnce(&KeywordData) -> bool) -> bool {
        printed(&self.body.keywords) || self.boost.keywords.has(keyword)
    }

    fn attacks(self) -> bool {
        !self.body.tapped
            && !self.body.keywords.defender
            && (!self.body.is_summoning_sick || self.body.keywords.haste)
    }

    fn protected_from(self, source: Self) -> bool {
        self.body.protection_from.iter().any(|name| {
            SourceQuality::ALL.iter().any(|quality| {
                name == quality.wire_name()
                    && match quality {
                        SourceQuality::Everything => true,
                        SourceQuality::Color(color) => source.colors & color.bit() != 0,
                        SourceQuality::CardType(kind) => match kind {
                            CardType::Creature => value::is_creature(source.body),
                            CardType::Artifact => source.body.card_types.is_artifact,
                            CardType::Land => source.body.card_types.is_land,
                            CardType::Enchantment => source.body.card_types.is_enchantment,
                            CardType::Planeswalker => source.body.card_types.is_planeswalker,
                            CardType::Battle => source.body.card_types.is_battle,
                            CardType::Kindred => source.body.card_types.is_kindred,
                            CardType::Instant | CardType::Sorcery => false,
                        },
                    }
            })
        })
    }

    fn can_block(self, attacker: Self) -> bool {
        !attacker.body.cant_be_blocked_this_turn
            && !attacker.protected_from(self)
            && (!attacker.body.keywords.flying
                || self.body.keywords.flying
                || self.body.keywords.reach)
    }

    fn strikes(self, first: bool) -> bool {
        self.keyword(Keyword::DoubleStrike, |k| k.double_strike)
            || self.keyword(Keyword::FirstStrike, |k| k.first_strike) == first
    }

    fn destroyed(self, marked: i32, touch: bool) -> bool {
        self.toughness <= 0
            || (!self.keyword(Keyword::Indestructible, |k| k.indestructible)
                && (marked >= self.toughness || touch))
    }
}

#[derive(Clone, Copy, Default)]
struct CombatOutcome {
    face_damage: i32,
    attacker_life: i32,
    defender_life: i32,
    attacker_died: bool,
    blocker_losses: f32,
}

/// Assign lethal in increasing toughness order for hypothetical damage splits.
/// A blocked attacker stays blocked when its last blocker leaves (CR 509.1h).
fn outcome(
    attacker: Fighter<'_>,
    blockers: &[Fighter<'_>],
    blocked: bool,
    dead: &mut [bool],
) -> CombatOutcome {
    let mut inline = [0; 3];
    let mut overflow = Vec::new();
    let marked = if blockers.len() <= inline.len() {
        &mut inline[..blockers.len()]
    } else {
        overflow.resize(blockers.len(), 0);
        overflow.as_mut_slice()
    };
    for (damage, fighter) in marked.iter_mut().zip(blockers) {
        *damage = fighter.damage;
    }
    let mut result = CombatOutcome::default();
    let mut attacker_damage = attacker.damage;
    for first in [true, false] {
        if result.attacker_died {
            break;
        }
        let mut remaining = if attacker.strikes(first) {
            attacker.power
        } else {
            0
        };
        let mut touch = false;
        for (i, &blocker) in blockers.iter().enumerate() {
            if dead[i] {
                continue;
            }
            if blocker.strikes(first) && !attacker.protected_from(blocker) {
                attacker_damage += blocker.power;
                touch |=
                    blocker.power > 0 && blocker.keyword(Keyword::Deathtouch, |k| k.deathtouch);
                if blocker.keyword(Keyword::Lifelink, |k| k.lifelink) {
                    result.defender_life += blocker.power;
                }
            }
            let lethal = if attacker.keyword(Keyword::Deathtouch, |k| k.deathtouch) {
                1
            } else {
                (blocker.toughness - marked[i]).max(0)
            };
            let more = dead[i + 1..].contains(&false);
            let assigned = if more || attacker.keyword(Keyword::Trample, |k| k.trample) {
                remaining.min(lethal)
            } else {
                remaining
            };
            remaining -= assigned;
            if !blocker.protected_from(attacker) {
                marked[i] += assigned;
                dead[i] = blocker.destroyed(
                    marked[i],
                    assigned > 0 && attacker.keyword(Keyword::Deathtouch, |k| k.deathtouch),
                );
                if dead[i] {
                    result.blocker_losses += blocker.value;
                }
                if attacker.keyword(Keyword::Lifelink, |k| k.lifelink) {
                    result.attacker_life += assigned;
                }
            }
        }
        if !blocked || attacker.keyword(Keyword::Trample, |k| k.trample) {
            result.face_damage += remaining;
            if attacker.keyword(Keyword::Lifelink, |k| k.lifelink) {
                result.attacker_life += remaining;
            }
        }
        result.attacker_died = attacker.destroyed(attacker_damage, touch);
    }
    result
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Lane {
    Player,
    Permanent(i32),
}

#[derive(Clone, Copy)]
struct Attack<'a> {
    fighter: Fighter<'a>,
    lane: Lane,
}

#[derive(Clone)]
struct Fight<'a> {
    attack: Attack<'a>,
    blockers: Vec<Fighter<'a>>,
    dead: Vec<bool>,
    outcome: CombatOutcome,
}

impl<'a> Fight<'a> {
    fn new(attack: Attack<'a>, blockers: Vec<Fighter<'a>>) -> Self {
        let mut fight = Self {
            attack,
            blockers,
            dead: Vec::new(),
            outcome: CombatOutcome::default(),
        };
        fight.evaluate(false);
        fight
    }

    fn evaluate(&mut self, already_blocked: bool) {
        self.blockers
            .sort_unstable_by_key(|p| (p.toughness - p.damage, p.body.id));
        self.dead.clear();
        self.dead.resize(self.blockers.len(), false);
        self.outcome = outcome(
            self.attack.fighter,
            &self.blockers,
            already_blocked || !self.blockers.is_empty(),
            &mut self.dead,
        );
    }
}

struct Defense<'a> {
    life: i32,
    attacker_life: i32,
    permanents: &'a [PermanentData],
    tricks: bool,
}

#[derive(Clone, Copy, Default)]
struct Exchange {
    player_damage: i32,
    attacker_life: i32,
    defender_life: i32,
    attack_losses: f32,
    block_losses: f32,
    permanent_damage_value: f32,
}

impl Exchange {
    fn include(&mut self, attack: Attack<'_>, fight: CombatOutcome, defense: &Defense<'_>) {
        self.player_damage += if attack.lane == Lane::Player {
            fight.face_damage
        } else {
            0
        };
        self.attacker_life += fight.attacker_life;
        self.defender_life += fight.defender_life;
        if fight.attacker_died {
            self.attack_losses += attack.fighter.value;
        }
        self.block_losses += fight.blocker_losses;
        if let Lane::Permanent(id) = attack.lane {
            if defense.permanents.iter().any(|p| p.id == id) {
                self.permanent_damage_value += 0.7 * fight.face_damage as f32;
            }
        }
    }

    fn score(self, defense: &Defense<'_>) -> f32 {
        let damage = self.player_damage - self.defender_life;
        let race = if self.attacker_life > 0 {
            value::life_loss(
                defense.attacker_life + self.attacker_life,
                self.attacker_life,
            )
        } else {
            0.0
        };
        value::life_loss(defense.life, damage)
            + race
            + self.block_losses
            + self.permanent_damage_value
            - self.attack_losses
    }
}

fn exchange(fights: &[Fight<'_>], defense: &Defense<'_>) -> Exchange {
    let mut total = Exchange::default();
    for fight in fights {
        total.include(fight.attack, fight.outcome, defense);
    }
    for p in defense
        .permanents
        .iter()
        .filter(|p| p.card_types.is_planeswalker)
    {
        let damage = fights
            .iter()
            .filter(|fight| fight.attack.lane == Lane::Permanent(p.id))
            .map(|fight| fight.outcome.face_damage)
            .sum::<i32>();
        let loyalty = p
            .counters
            .get("loyalty")
            .copied()
            .or(p.printed_loyalty)
            .unwrap_or(1);
        if damage >= loyalty.max(1) {
            total.permanent_damage_value += value::permanent(p) - 0.7 * damage as f32;
        }
    }
    total
}

/// Greedily improve one attacker's block group at a time. Test single blockers
/// across the bounded board and pairs/triples among the best available blockers.
/// Evaluate every addition by what it does to the whole exchange, including lethal.
fn best_blocks<'a>(
    attacks: &[Attack<'a>],
    blockers: &[Fighter<'a>],
    defense: &Defense<'_>,
    budget: &mut usize,
    permitted: impl Fn(Fighter<'a>, Attack<'a>) -> bool,
) -> Vec<Fight<'a>> {
    let mut fights: Vec<_> = attacks
        .iter()
        .map(|&attack| {
            let assigned = blockers
                .iter()
                .copied()
                .filter(|b| b.body.blocking == Some(attack.fighter.body.id))
                .collect();
            Fight::new(attack, assigned)
        })
        .collect();
    let mut free: Vec<_> = blockers
        .iter()
        .copied()
        .filter(|b| b.body.blocking.is_none())
        .collect();
    free.sort_by(|a, b| b.value.total_cmp(&a.value));
    free.truncate(BOARD_WIDTH);
    let mut candidate = Fight::new(
        match attacks.first() {
            Some(attack) => *attack,
            None => return fights,
        },
        Vec::with_capacity(3),
    );
    while *budget > 0 && !free.is_empty() {
        let current = exchange(&fights, defense);
        let mut best_gain = 0.001;
        let mut best = None;
        for i in 0..fights.len().min(BOARD_WIDTH) {
            let fight = &fights[i];
            let capable: Vec<_> = free
                .iter()
                .enumerate()
                .filter(|(_, b)| b.can_block(fight.attack.fighter) && permitted(**b, fight.attack))
                .map(|(i, _)| i)
                .collect();
            if capable.is_empty() {
                continue;
            }
            candidate.attack = fight.attack;
            let min = if fight.blockers.is_empty() && fight.attack.fighter.body.keywords.menace {
                2
            } else {
                1
            };
            let max = 3usize
                .saturating_sub(fight.blockers.len())
                .min(capable.len());
            let mut base = current;
            let mut old = Exchange::default();
            old.include(fight.attack, fight.outcome, defense);
            base.player_damage -= old.player_damage;
            base.attacker_life -= old.attacker_life;
            base.defender_life -= old.defender_life;
            base.attack_losses -= old.attack_losses;
            base.block_losses -= old.block_losses;
            base.permanent_damage_value -= old.permanent_damage_value;
            let multi = capable.len().min(MULTIBLOCK_WIDTH);
            let mut consider = |group: &[usize]| {
                if *budget == 0 {
                    return;
                }
                *budget -= 1;
                candidate.blockers.clear();
                candidate.blockers.extend_from_slice(&fight.blockers);
                candidate
                    .blockers
                    .extend(group.iter().map(|&j| free[capable[j]]));
                candidate.evaluate(false);
                let mut after = base;
                after.include(fight.attack, candidate.outcome, defense);
                let risk = if defense.tricks && candidate.outcome.attacker_died {
                    (if candidate.outcome.blocker_losses > 0.0 {
                        0.35
                    } else {
                        0.17
                    }) * fight.attack.fighter.value
                } else {
                    0.0
                };
                let gain = current.score(defense) - after.score(defense) - risk;
                if gain > best_gain {
                    best_gain = gain;
                    best = Some((i, candidate.clone()));
                }
            };
            if min == 1 && max >= 1 {
                for a in 0..capable.len() {
                    consider(&[a]);
                }
            }
            if max >= 2 {
                for a in 0..multi {
                    for b in a + 1..multi {
                        consider(&[a, b]);
                        if max >= 3 && (min == 2 || capable.len() <= 4) {
                            for c in b + 1..multi {
                                consider(&[a, b, c]);
                            }
                        }
                    }
                }
            }
        }
        let Some((i, selected)) = best else {
            break;
        };
        free.retain(|b| !selected.blockers.iter().any(|p| p.body.id == b.body.id));
        fights[i] = selected;
    }
    fights
}

#[derive(Clone, Debug, Default)]
pub(super) struct Plan(Vec<(i32, Lane)>);

impl Plan {
    pub(super) fn consume(&mut self, board: &Board<'_>) -> Option<usize> {
        let id = board
            .actions
            .iter()
            .find_map(|a| a.focus.first().copied())?;
        let current = board.permanent(id)?;
        let assigned = self
            .0
            .iter()
            .enumerate()
            .find_map(|(slot, &(planned, lane))| {
                let same = planned == id
                    || board
                        .permanent(planned)
                        .is_some_and(|p| interchangeable(current, p));
                if !same {
                    return None;
                }
                let offer = board.actions.iter().position(|a| {
                    a.declared == Some(true)
                        && match lane {
                            Lane::Player => a.focus.len() == 1,
                            Lane::Permanent(target) => a.focus.get(1) == Some(&target),
                        }
                })?;
                Some((slot, offer))
            });
        if let Some((slot, offer)) = assigned {
            self.0.remove(slot);
            return Some(offer);
        }
        board.declared(false).or_else(|| board.declared(true))
    }
}

fn interchangeable(a: &PermanentData, b: &PermanentData) -> bool {
    a.registry_key == b.registry_key
        && a.owner_id == b.owner_id
        && a.controller_id == b.controller_id
        && a.characteristics == b.characteristics
        && a.damage == b.damage
        && a.tapped == b.tapped
        && a.is_summoning_sick == b.is_summoning_sick
        && a.attached_to == b.attached_to
        && a.counters == b.counters
        && a.effects == b.effects
        && a.face_down == b.face_down
        && a.protection_from == b.protection_from
        && a.colors == b.colors
}

fn declared_attack(p: Fighter<'_>) -> Attack<'_> {
    Attack {
        fighter: p,
        lane: p
            .body
            .attacked_permanent
            .map_or(Lane::Player, Lane::Permanent),
    }
}

pub(super) fn blocks(board: &Board<'_>) -> Plan {
    let attackers: Vec<_> = board
        .creatures(false)
        .filter(|p| p.attacking)
        .map(Fighter::new)
        .map(declared_attack)
        .collect();
    let blockers: Vec<_> = board
        .creatures(true)
        .filter(|p| !p.tapped)
        .map(Fighter::new)
        .collect();
    let defense = Defense {
        life: board.raw.agent.life,
        attacker_life: board.raw.opponent.life,
        permanents: &board.raw.agent_permanents,
        tricks: board.opponent_tricks(),
    };
    let prompted = board.actions.iter().find_map(|a| a.focus.first()).copied();
    let mut budget = FIGHTS;
    let fights = best_blocks(
        &attackers,
        &blockers,
        &defense,
        &mut budget,
        |blocker, attack| {
            Some(blocker.body.id) != prompted
                || board
                    .actions
                    .iter()
                    .any(|a| a.focus.get(1) == Some(&attack.fighter.body.id))
        },
    );
    Plan(
        fights
            .into_iter()
            .flat_map(|fight| {
                let id = fight.attack.fighter.body.id;
                fight
                    .blockers
                    .into_iter()
                    .filter(|p| p.body.blocking.is_none())
                    .map(move |p| (p.body.id, Lane::Permanent(id)))
            })
            .collect(),
    )
}

pub(super) fn attacks(board: &Board<'_>) -> Plan {
    let own: Vec<_> = board.creatures(true).map(Fighter::new).collect();
    let theirs: Vec<_> = board.creatures(false).map(Fighter::new).collect();
    let enemy_blockers: Vec<_> = theirs.iter().copied().filter(|p| !p.body.tapped).collect();
    let declared: Vec<_> = own
        .iter()
        .copied()
        .filter(|p| p.body.attacking)
        .map(declared_attack)
        .collect();
    let mut candidates: Vec<_> = own
        .iter()
        .copied()
        .filter(|p| p.attacks() && !p.body.attacking)
        .collect();
    candidates.sort_by(|a, b| b.value.total_cmp(&a.value));
    candidates.truncate(BOARD_WIDTH);
    let mut targets = vec![Lane::Player];
    targets.extend(
        board
            .actions
            .iter()
            .filter_map(|a| a.focus.get(1))
            .copied()
            .map(Lane::Permanent),
    );
    let defense = Defense {
        life: board.raw.opponent.life,
        attacker_life: board.raw.agent.life,
        permanents: &board.raw.opponent_permanents,
        tricks: false,
    };
    let reply_defense = Defense {
        life: board.raw.agent.life,
        attacker_life: board.raw.opponent.life,
        permanents: &board.raw.agent_permanents,
        tricks: board.opponent_tricks(),
    };
    let n = candidates.len();
    let all = (1usize << n) - 1;
    let masks: Vec<_> = if n <= 4 {
        std::iter::once(0).chain((1..=all).rev()).collect()
    } else {
        [0, all]
            .into_iter()
            .chain((0..n).flat_map(|i| [(1 << i), all ^ (1 << i), (1 << i) - 1]))
            .collect()
    };
    let mut best = (f32::NEG_INFINITY, Plan::default());
    let mut budget = FIGHTS;
    let mut line = declared.clone();
    for mask in masks {
        // Keep a little budget for a counterattack even on the widest boards.
        let allowance = budget.min(96);
        if allowance == 0 {
            break;
        }
        for &target in &targets {
            line.truncate(declared.len());
            line.extend(
                candidates
                    .iter()
                    .enumerate()
                    .filter(|(i, _)| mask & (1 << i) != 0)
                    .map(|(_, &fighter)| Attack {
                        fighter,
                        lane: target,
                    }),
            );
            let mut blocks_budget = allowance.min(budget);
            let defenses = best_blocks(
                &line,
                &enemy_blockers,
                &defense,
                &mut blocks_budget,
                |_, _| true,
            );
            budget -= (allowance.min(budget) - blocks_budget).max(1).min(budget);
            let exchange_now = exchange(&defenses, &defense);
            let mut score = exchange_now.score(&defense);
            if exchange_now.player_damage - exchange_now.defender_life < defense.life {
                let dead = |id| {
                    defenses.iter().any(|fight| {
                        fight
                            .blockers
                            .iter()
                            .zip(&fight.dead)
                            .any(|(p, &dead)| dead && p.body.id == id)
                    })
                };
                let replies: Vec<_> = theirs
                    .iter()
                    .copied()
                    .filter(|p| !p.body.keywords.defender && p.power > 0 && !dead(p.body.id))
                    .map(|fighter| Attack {
                        fighter: Fighter {
                            damage: 0,
                            ..fighter
                        },
                        lane: Lane::Player,
                    })
                    .collect();
                let guards: Vec<_> = own
                    .iter()
                    .copied()
                    .filter(|p| {
                        let fight = defenses
                            .iter()
                            .find(|f| f.attack.fighter.body.id == p.body.id);
                        !p.body.tapped
                            && fight.is_none_or(|f| {
                                !f.outcome.attacker_died && p.body.keywords.vigilance
                            })
                    })
                    .map(|fighter| Fighter {
                        damage: 0,
                        ..fighter
                    })
                    .collect();
                let mut counter_budget = budget.min(48);
                let blocks = best_blocks(
                    &replies,
                    &guards,
                    &reply_defense,
                    &mut counter_budget,
                    |_, _| true,
                );
                budget -= budget.min(48) - counter_budget;
                let reply = exchange(&blocks, &reply_defense);
                let incoming = reply.player_damage - reply.defender_life;
                let life = reply_defense.life + exchange_now.attacker_life;
                score -= value::life_loss(life, incoming) * 0.75;
            }
            if mask != 0 && board.opponent_tricks() {
                score -= defenses
                    .iter()
                    .filter(|f| !f.blockers.is_empty() && !f.outcome.attacker_died)
                    .map(|f| f.attack.fighter.value * 0.06)
                    .sum::<f32>();
            }
            if score > best.0 {
                best = (
                    score,
                    Plan(
                        line[declared.len()..]
                            .iter()
                            .map(|a| (a.fighter.body.id, a.lane))
                            .collect(),
                    ),
                );
            }
        }
    }
    best.1
}

#[derive(Clone, Copy)]
pub(super) enum Change {
    Boost(Boost),
    Remove,
}

/// Return the material and race gain of changing one participant. The attack
/// lane remains blocked after its last blocker is removed.
pub(super) fn live_gain(board: &Board<'_>, target: &PermanentData, change: Change) -> f32 {
    let Some(attacker) = (if target.attacking {
        Some(target)
    } else {
        target.blocking.and_then(|id| board.permanent(id))
    }) else {
        return 0.0;
    };
    let own = board.own(attacker);
    let (attack_life, defend_life) = if own {
        (board.raw.agent.life, board.raw.opponent.life)
    } else {
        (board.raw.opponent.life, board.raw.agent.life)
    };
    let defense = Defense {
        life: defend_life,
        attacker_life: attack_life,
        permanents: board.permanents(!own),
        tricks: false,
    };
    let mut before = Exchange::default();
    let mut after = Exchange::default();
    for p in board.creatures(own).filter(|p| p.attacking) {
        let attack = declared_attack(Fighter::new(p));
        let blockers: Vec<_> = board
            .creatures(!own)
            .filter(|b| b.blocking == Some(p.id))
            .map(Fighter::new)
            .collect();
        let mut fight = Fight::new(attack, blockers);
        if p.blocked && fight.blockers.is_empty() {
            fight.evaluate(true);
        }
        before.include(fight.attack, fight.outcome, &defense);
        if p.id == target.id && matches!(change, Change::Remove) {
            continue;
        }
        if p.id == attacker.id {
            match change {
                Change::Remove => fight.blockers.retain(|b| b.body.id != target.id),
                Change::Boost(boost) if p.id == target.id => {
                    fight.attack.fighter = fight.attack.fighter.boosted(boost);
                }
                Change::Boost(boost) => {
                    for blocker in &mut fight.blockers {
                        if blocker.body.id == target.id {
                            *blocker = blocker.boosted(boost);
                        }
                    }
                }
            }
            fight.evaluate(p.blocked);
        }
        after.include(fight.attack, fight.outcome, &defense);
    }
    let delta = after.score(&defense) - before.score(&defense);
    // The spell pays for the removed creature. Cancel the apparent benefit
    // of preserving it if it would already die in the original exchange.
    if own {
        delta
    } else {
        -delta
    }
}

/// Estimate how much tempo removing one untapped threat buys before combat.
pub(super) fn blocker_relief(board: &Board<'_>, target: &PermanentData) -> f32 {
    let blocker = Fighter::new(target);
    if target.tapped || !value::is_creature(target) {
        return 0.0;
    }
    let mut best = 0.0_f32;
    for attacker in board
        .creatures(true)
        .map(Fighter::new)
        .filter(|f| f.attacks())
        .take(BOARD_WIDTH)
    {
        if !blocker.can_block(attacker) || attacker.power == 0 {
            continue;
        }
        let held = outcome(attacker, &[blocker], true, &mut [false]);
        if !held.attacker_died && held.blocker_losses > 0.0 {
            continue;
        }
        let alternative = board.creatures(false).any(|p| {
            p.id != target.id
                && !p.tapped
                && p.toughness - p.damage >= target.toughness - target.damage
                && Fighter::new(p).can_block(attacker)
        });
        if !alternative {
            best =
                best.max(0.35 * attacker.power as f32 + if held.attacker_died { 0.8 } else { 0.0 });
        }
    }
    best
}

pub(super) fn fight_gain(own: &PermanentData, enemy: &PermanentData, fight: bool) -> f32 {
    let a = Fighter::new(own);
    let b = Fighter::new(enemy);
    if b.protected_from(a) || a.power <= 0 {
        return 0.0;
    }
    let won = b.destroyed(b.damage + a.power, own.keywords.deathtouch);
    let lost = fight
        && !a.protected_from(b)
        && b.power > 0
        && a.destroyed(a.damage + b.power, enemy.keywords.deathtouch);
    (if won { b.value } else { 0.0 }) - if lost { a.value } else { 0.0 }
}
