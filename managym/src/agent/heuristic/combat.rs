//! Score visible combat assignments, then consume the plan through legal offers.
//! Search spends a fixed number of fight evaluations even on wide boards.

use super::{
    knowledge::{profile, Boost, Effects, Profile, Removal},
    prompt::Declaration,
    value, Board,
};
use crate::{
    agent::observation::PermanentData,
    cards::content_pack::default_content_pack,
    flow::{resolution::matches_source_quality, turn::StepKind},
    state::{
        ability::{Actor, AttackSize, AttackedKind, TriggerCondition},
        card::{CardDefId, CardType, Keyword, Restriction, SourceQuality},
        mana::Color,
        subtype::is_creature_type,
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
        let boost = Boost {
            power: self.boost.power + boost.power,
            toughness: self.boost.toughness + boost.toughness,
            keywords: self.boost.keywords.union(boost.keywords),
        };
        Self {
            power: (self.body.power + boost.power).max(0),
            toughness: self.body.toughness + boost.toughness,
            boost,
            ..self
        }
    }

    fn keyword(self, keyword: Keyword) -> bool {
        self.body.keywords.has(keyword) || self.boost.keywords.has(keyword)
    }

    fn attacks(self) -> bool {
        !self.body.tapped
            && !self.body.keywords.has(Keyword::Defender)
            && (!self.body.is_summoning_sick || self.keyword(Keyword::Haste))
    }

    fn protected_from(self, source: Self) -> bool {
        let body = source.body;
        let has_type = |kind| match kind {
            CardType::Creature => value::is_creature(body),
            CardType::Artifact => body.card_types.is_artifact,
            CardType::Land => body.card_types.is_land,
            CardType::Enchantment => body.card_types.is_enchantment,
            CardType::Planeswalker => body.card_types.is_planeswalker,
            CardType::Battle => body.card_types.is_battle,
            CardType::Kindred => body.card_types.is_kindred,
            CardType::Instant | CardType::Sorcery => false,
        };
        self.body
            .protection_from
            .iter()
            .filter_map(|name| SourceQuality::from_wire_name(name))
            .any(|quality| {
                matches_source_quality(quality, source.colors, has_type, |name| {
                    has_subtype(body, name)
                })
            })
    }

    fn can_block(self, attacker: Self) -> bool {
        !attacker.body.cant_be_blocked_this_turn
            && !attacker.protected_from(self)
            && (!attacker.keyword(Keyword::Flying)
                || self.keyword(Keyword::Flying)
                || self.keyword(Keyword::Reach))
    }

    fn combat_triggers(
        self,
    ) -> impl Iterator<Item = (&'static TriggerCondition, &'static Effects)> {
        (!self.body.face_down && !self.body.abilities_lost)
            .then(|| profile(self.body.registry_key, 0))
            .flatten()
            .into_iter()
            .flat_map(|p| p.combat_triggers())
    }

    fn strikes(self, first: bool) -> bool {
        self.keyword(Keyword::DoubleStrike) || self.keyword(Keyword::FirstStrike) == first
    }

    fn destroyed(self, marked: i32, touch: bool) -> bool {
        self.toughness <= 0
            || (!self.keyword(Keyword::Indestructible) && (marked >= self.toughness || touch))
    }
}

/// Set creature types replace both printed creature types and changeling.
fn has_subtype(body: &PermanentData, subtype: &str) -> bool {
    if body.temp_subtypes.iter().any(|name| name == subtype) {
        return true;
    }
    if is_creature_type(subtype) {
        if let Some(types) = &body.creature_types {
            return types.iter().any(|name| name == subtype);
        }
        if body.keywords.has(Keyword::Changeling) {
            return true;
        }
    }
    u32::try_from(body.registry_key)
        .ok()
        .and_then(|key| default_content_pack().definition(CardDefId(key)))
        .is_some_and(|definition| {
            definition
                .printed
                .subtypes
                .iter()
                .any(|name| name == subtype)
        })
}

#[derive(Clone, Copy, Default)]
struct CombatOutcome {
    face_damage: i32,
    player_burn: i32,
    attacker_life: i32,
    defender_life: i32,
    attacker_died: bool,
    blocker_losses: f32,
    trigger_value: f32,
}

impl CombatOutcome {
    fn project(&mut self, source: &mut Fighter<'_>, effects: &Effects, attacking: bool) {
        if effects.pump.present() {
            *source = source.boosted(effects.pump);
        }
        // Tokens (even ones entering attacking) are material here. They
        // aren't added to an existing damage lane or guaranteed to hit face.
        let material = 0.85 * effects.tokens;
        if attacking {
            self.player_burn += effects.burn.fixed;
            self.attacker_life += effects.life as i32;
            self.trigger_value += material;
        } else {
            self.attacker_life -= effects.burn.fixed;
            self.defender_life += effects.life as i32;
            self.trigger_value -= material;
        }
    }
}

/// Assign lethal in increasing toughness order for hypothetical damage splits.
/// A blocked attacker stays blocked when its last blocker leaves (CR 509.1h).
fn outcome(
    attacker: Fighter<'_>,
    blockers: &[Fighter<'_>],
    blocked: bool,
    dead: &mut [bool],
    mut result: CombatOutcome,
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
                touch |= blocker.power > 0 && blocker.keyword(Keyword::Deathtouch);
                if blocker.keyword(Keyword::Lifelink) {
                    result.defender_life += blocker.power;
                }
            }
            let lethal = lethal_damage(attacker, blocker, marked[i]);
            let more = dead[i + 1..].contains(&false);
            let assigned = if more || attacker.keyword(Keyword::Trample) {
                remaining.min(lethal)
            } else {
                remaining
            };
            remaining -= assigned;
            if !blocker.protected_from(attacker) {
                marked[i] += assigned;
                dead[i] = blocker.destroyed(
                    marked[i],
                    assigned > 0 && attacker.keyword(Keyword::Deathtouch),
                );
                if dead[i] {
                    result.blocker_losses += blocker.value;
                }
                if attacker.keyword(Keyword::Lifelink) {
                    result.attacker_life += assigned;
                }
            }
        }
        if !blocked || attacker.keyword(Keyword::Trample) {
            result.face_damage += remaining;
            if attacker.keyword(Keyword::Lifelink) {
                result.attacker_life += remaining;
            }
        }
        result.attacker_died = attacker.destroyed(attacker_damage, touch);
    }
    result
}

fn lethal_damage(attacker: Fighter<'_>, blocker: Fighter<'_>, marked: i32) -> i32 {
    let remaining = (blocker.toughness - marked).max(0);
    if attacker.keyword(Keyword::Deathtouch) {
        remaining.min(1)
    } else {
        remaining
    }
}

/// The native prompt names one blocker at a time. Remember earlier
/// recipients so remaining damage is only reserved for unassigned blockers.
#[derive(Clone, Debug)]
pub(super) struct DamageAssignment {
    key: (u32, StepKind, i32),
    assigned: Vec<i32>,
    can_trample: bool,
}

pub(super) fn assign_damage(
    board: &Board<'_>,
    plan: &mut Option<DamageAssignment>,
) -> Option<usize> {
    let [attacker_id, blocker_id, ..] = board.actions.first()?.focus.as_slice() else {
        return None;
    };
    let attacker = Fighter::new(board.permanent(*attacker_id)?);
    let blocker = Fighter::new(board.permanent(*blocker_id)?);
    let key = (
        board.raw.turn.turn_number,
        board.raw.turn.step,
        *attacker_id,
    );
    if plan.as_ref().is_none_or(|plan| {
        plan.key != key
            || plan.assigned.contains(blocker_id)
            || !plan.assigned.iter().any(|&id| {
                board
                    .permanent(id)
                    .is_some_and(|p| p.blocking == Some(*attacker_id))
            })
    }) {
        *plan = Some(DamageAssignment {
            key,
            assigned: Vec::new(),
            can_trample: attacker.body.keywords.has(Keyword::Trample),
        });
    }
    let plan = plan.as_mut()?;
    let amounts = || {
        board
            .actions
            .iter()
            .filter_map(|a| i32::try_from(a.mode_index?).ok())
    };
    let remaining = amounts().max()?;
    let minimum = amounts().min()?;
    let lethal = lethal_damage(attacker, blocker, blocker.damage);
    let kill = |b: Fighter<'_>| {
        if b.body.keywords.has(Keyword::Indestructible) || b.protected_from(attacker) {
            0.0
        } else {
            b.value
        }
    };
    let others = board
        .creatures(false)
        .filter(|p| {
            p.blocking == Some(*attacker_id)
                && p.id != *blocker_id
                && !plan.assigned.contains(&p.id)
        })
        .map(Fighter::new)
        .filter(|b| {
            board.raw.turn.step == StepKind::FirstStrikeCombatDamage
                || b.damage < b.toughness
                || b.body.keywords.has(Keyword::Indestructible)
        });
    let mut trample_cost = lethal;
    let mut trample_kills = kill(blocker);
    // Damage beyond 128 is rare. Keep the size of the optimization bounded
    // and still consider every single kill and an all-blockers trample line.
    let capacity = remaining.min(128) as usize;
    let mut gains = vec![0.0f32; capacity + 1];
    let mut best_single = 0.0f32;
    for other in others {
        let needed = lethal_damage(attacker, other, other.damage);
        let gain = kill(other);
        trample_cost = trample_cost.saturating_add(needed);
        trample_kills += gain;
        if needed <= remaining {
            best_single = best_single.max(gain);
        }
        for damage in (needed as usize..=capacity).rev() {
            gains[damage] = gains[damage].max(gains[damage - needed as usize] + gain);
        }
    }
    let mut desired = minimum;
    let mut best = f32::NEG_INFINITY;
    for amount in [minimum, minimum.max(lethal)] {
        if amount > remaining {
            continue;
        }
        let spare = remaining - amount;
        let mut score = gains[(spare as usize).min(capacity)];
        if spare > capacity as i32 {
            score = score.max(best_single);
        }
        if amount >= lethal {
            score += kill(blocker);
            if plan.can_trample && remaining >= trample_cost {
                let through = remaining - trample_cost;
                let damage = if attacker.body.attacked_permanent.is_some() {
                    0.7 * through as f32
                } else {
                    value::life_loss(board.raw.opponent.life, through)
                };
                score = score.max(trample_kills + damage);
            }
        }
        if score > best || score == best && amount >= lethal && kill(blocker) > 0.0 {
            best = score;
            desired = amount;
        }
    }
    let (index, amount) = board
        .actions
        .iter()
        .enumerate()
        .filter_map(|(i, a)| Some((i, i32::try_from(a.mode_index?).ok()?)))
        .min_by_key(|&(_, amount)| amount.abs_diff(desired))?;
    plan.assigned.push(*blocker_id);
    plan.can_trample &= amount >= lethal;
    Some(index)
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
    projected: CombatOutcome,
}

impl<'a> Attack<'a> {
    fn new(fighter: Fighter<'a>, lane: Lane) -> Self {
        Self {
            fighter,
            lane,
            projected: CombatOutcome::default(),
        }
    }
}

/// Predict attack triggers at the declaration boundary, before assigning
/// any blockers. A tapped creature is still available for the next turn's reply.
fn project_attacks<'a>(
    line: &mut [Attack<'a>],
    blockers: &[Fighter<'a>],
) -> Option<Vec<Fighter<'a>>> {
    let count = line.len();
    let max_power = line.iter().map(|a| a.fighter.power).max().unwrap_or(0);
    let total_power: i32 = line.iter().map(|a| a.fighter.power).sum();
    let mut remaining: Option<Vec<Fighter<'_>>> = None;
    for i in 0..count {
        let mut attack = line[i];
        let base_power = attack.fighter.power;
        for (condition, effects) in attack.fighter.combat_triggers() {
            let TriggerCondition::Attacks {
                attackers,
                attacked: Actor::AnyPlayer | Actor::Opponent,
                attacked_kind,
                nth: None,
                ..
            } = condition
            else {
                continue;
            };
            if *attacked_kind == AttackedKind::Player && attack.lane != Lane::Player {
                continue;
            }
            let size = match *attackers {
                AttackSize::Any => true,
                AttackSize::Alone => count == 1,
                AttackSize::AloneAtDefender => {
                    line.iter().filter(|b| b.lane == attack.lane).count() == 1
                }
                AttackSize::AtLeast(n) => count >= usize::from(n),
                AttackSize::Exact(n) => count == usize::from(n),
                AttackSize::WithGreaterPower => base_power < max_power,
                AttackSize::TotalPowerAtLeast(n) => i64::from(total_power) >= i64::from(n),
            };
            if !size {
                continue;
            }
            attack.projected.project(&mut attack.fighter, effects, true);
            if matches!(effects.removal, Some(Removal::Tap)) {
                let eligible = remaining.as_deref().unwrap_or(blockers);
                if let Some((index, _)) = eligible
                    .iter()
                    .enumerate()
                    .filter(|(_, p)| {
                        !p.keyword(Keyword::Hexproof)
                            && !p.keyword(Keyword::Shroud)
                            && p.body.hexproof_from.is_empty()
                            && !p.protected_from(attack.fighter)
                            && (p.body.abilities_lost
                                || !profile(p.body.registry_key, 0)
                                    .is_some_and(|p| p.printed.ward().is_some()))
                    })
                    .max_by(|(_, a), (_, b)| a.value.total_cmp(&b.value))
                {
                    remaining
                        .get_or_insert_with(|| blockers.to_vec())
                        .remove(index);
                }
            }
        }
        line[i] = attack;
    }
    remaining
}

#[derive(Clone)]
struct Fight<'a> {
    attack: Attack<'a>,
    blockers: Vec<Fighter<'a>>,
    dead: Vec<bool>,
    outcome: CombatOutcome,
}

impl<'a> Fight<'a> {
    fn new(attack: Attack<'a>, blockers: Vec<Fighter<'a>>, project_blocks: bool) -> Self {
        let mut fight = Self {
            attack,
            blockers,
            dead: Vec::new(),
            outcome: CombatOutcome::default(),
        };
        fight.evaluate(false, project_blocks);
        fight
    }

    fn evaluate(&mut self, already_blocked: bool, project_blocks: bool) {
        self.blockers
            .sort_unstable_by_key(|p| (p.toughness - p.damage, p.body.id));
        self.dead.clear();
        self.dead.resize(self.blockers.len(), false);
        let mut attacker = self.attack.fighter;
        let mut projected = self.attack.projected;
        let mut projected_blockers: Option<Vec<Fighter<'_>>> = None;
        if project_blocks && !self.blockers.is_empty() {
            for (condition, effects) in attacker.combat_triggers() {
                if matches!(condition, TriggerCondition::BecomesBlocked { by: None, .. }) {
                    projected.project(&mut attacker, effects, true);
                }
            }
            for (i, &blocker) in self.blockers.iter().enumerate() {
                let mut boosted = blocker;
                for (condition, effects) in blocker.combat_triggers() {
                    if matches!(condition, TriggerCondition::Blocks { attacker: None, .. }) {
                        projected.project(&mut boosted, effects, false);
                    }
                }
                if boosted.boost != blocker.boost {
                    projected_blockers.get_or_insert_with(|| self.blockers.clone())[i] = boosted;
                }
            }
        }
        self.outcome = outcome(
            attacker,
            projected_blockers.as_deref().unwrap_or(&self.blockers),
            already_blocked || !self.blockers.is_empty(),
            &mut self.dead,
            projected,
        );
    }
}

struct Defense<'a> {
    life: i32,
    attacker_life: i32,
    permanents: &'a [PermanentData],
    tricks: bool,
    project_blocks: bool,
}

#[derive(Clone, Copy, Default)]
struct Exchange {
    player_damage: i32,
    attacker_life: i32,
    defender_life: i32,
    attack_losses: f32,
    block_losses: f32,
    permanent_damage_value: f32,
    trigger_value: f32,
}

impl Exchange {
    fn include(&mut self, attack: Attack<'_>, fight: CombatOutcome, defense: &Defense<'_>) {
        self.player_damage += fight.player_burn
            + if attack.lane == Lane::Player {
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
        self.trigger_value += fight.trigger_value;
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
        } else if self.attacker_life < 0 {
            -value::life_loss(defense.attacker_life, -self.attacker_life)
        } else {
            0.0
        };
        value::life_loss(defense.life, damage)
            + race
            + self.block_losses
            + self.permanent_damage_value
            + self.trigger_value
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
            Fight::new(attack, assigned, defense.project_blocks)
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
        false,
    );
    while !free.is_empty() {
        let current = exchange(&fights, defense);
        let current_score = current.score(defense);
        let mut best_gain = 0.001;
        let mut best = None;
        let lanes = fights
            .iter()
            .filter(|fight| fight.blockers.len() < 3)
            .count()
            .max(1);
        let upgrades_per_lane = *budget / lanes;
        for (i, fight) in fights.iter().enumerate() {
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
            let min = if fight.blockers.is_empty() && fight.attack.fighter.keyword(Keyword::Menace)
            {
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
            base.trigger_value -= old.trigger_value;
            let multi = capable.len().min(MULTIBLOCK_WIDTH);
            let mut consider = |group: &[usize]| {
                candidate.blockers.clear();
                candidate.blockers.extend_from_slice(&fight.blockers);
                candidate
                    .blockers
                    .extend(group.iter().map(|&j| free[capable[j]]));
                candidate.evaluate(false, defense.project_blocks);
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
                let gain = current_score - after.score(defense) - risk;
                if gain > best_gain {
                    best_gain = gain;
                    best = Some((i, candidate.clone()));
                }
            };
            if min > max {
                continue;
            }
            // Every lane gets a legal baseline, including a pair for menace.
            // Each successful round removes at least one of BOARD_WIDTH free blockers.
            let seed = [0, 1];
            consider(&seed[..min]);
            if upgrades_per_lane == 0 {
                continue;
            }
            let mut upgrades = upgrades_per_lane;
            let mut improve = |group: &[usize]| {
                if upgrades > 0 {
                    upgrades -= 1;
                    *budget -= 1;
                    consider(group);
                }
            };
            if min == 1 {
                for a in 1..capable.len() {
                    improve(&[a]);
                }
            }
            if max >= 2 {
                for a in 0..multi {
                    for b in a + 1..multi {
                        if min == 1 || (a, b) != (0, 1) {
                            improve(&[a, b]);
                        }
                        if max >= 3 && (min == 2 || capable.len() <= 4) {
                            for c in b + 1..multi {
                                improve(&[a, b, c]);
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

#[derive(Clone, Debug)]
pub(super) struct Plan {
    turn: u32,
    step: StepKind,
    declaration: Declaration,
    slots: Vec<(i32, Lane)>,
    equivalents: Vec<(i32, i32)>,
    has_declared: bool,
}

impl Plan {
    fn new(board: &Board<'_>, declaration: Declaration, slots: Vec<(i32, Lane)>) -> Self {
        let planned: Vec<_> = slots
            .iter()
            .filter_map(|&(id, _)| board.permanent(id))
            .collect();
        let equivalents = board
            .creatures(true)
            .filter_map(|p| {
                let representative = planned.iter().find(|other| interchangeable(p, other))?;
                Some((p.id, representative.id))
            })
            .collect();
        Self {
            turn: board.raw.turn.turn_number,
            step: board.raw.turn.step,
            declaration,
            slots,
            equivalents,
            has_declared: false,
        }
    }

    fn applies(&self, board: &Board<'_>, declaration: Declaration) -> bool {
        self.turn == board.raw.turn.turn_number && self.step == board.raw.turn.step
            && self.declaration == declaration
            // In an extra combat the same step can recur without an intervening
            // prompt to this seat. Earlier declarations have then cleared.
            && (!self.has_declared || board.permanents(true).iter().any(|p| match declaration {
                Declaration::Attackers => p.attacking,
                Declaration::Blockers => p.blocking.is_some(),
            }))
    }

    fn consume(&mut self, board: &Board<'_>) -> Option<usize> {
        let id = board
            .actions
            .iter()
            .find_map(|a| a.focus.first().copied())?;
        let class = |id| {
            self.equivalents
                .iter()
                .find(|&&(member, _)| id == member)
                .map(|&(_, representative)| representative)
        };
        let current_class = class(id);
        let assigned = self
            .slots
            .iter()
            .enumerate()
            .filter_map(|(slot, &(planned, lane))| {
                let exact = planned == id;
                if !exact && !(current_class.is_some() && current_class == class(planned)) {
                    return None;
                }
                let offer = board.actions.iter().position(|a| {
                    a.declared == Some(true)
                        && match lane {
                            Lane::Player => a.focus.len() == 1,
                            Lane::Permanent(target) => a.focus.get(1) == Some(&target),
                        }
                })?;
                Some((exact, slot, offer))
            })
            .min_by_key(|&(exact, slot, _)| (!exact, slot));
        if let Some((_, slot, offer)) = assigned {
            self.slots.remove(slot);
            self.has_declared = true;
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
        && a.is_summoning_sick == b.is_summoning_sick
        && a.is_animated == b.is_animated
        && a.abilities_lost == b.abilities_lost
        && a.cant_be_blocked_this_turn == b.cant_be_blocked_this_turn
        && a.is_token == b.is_token
        && a.attached_to == b.attached_to
        && a.counters == b.counters
        && a.effects == b.effects
        && a.face_down == b.face_down
        && a.protection_from == b.protection_from
        && a.colors == b.colors
}

fn attached_restriction(board: &Board<'_>, victim: i32, kind: Restriction) -> bool {
    [true, false]
        .into_iter()
        .flat_map(|own| board.permanents(own))
        .filter(|p| p.attached_to == Some(victim) && !p.abilities_lost && !p.face_down)
        .any(|p| {
            profile(p.registry_key, 0).is_some_and(|p| p.attached_restrictions.contains(&kind))
        })
}

fn returns_next_turn(board: &Board<'_>, p: &PermanentData) -> bool {
    !p.keywords.has(Keyword::Defender)
        && !attached_restriction(board, p.id, Restriction::CantAttackOrBlock)
        && (!p.tapped
            || (p.counters.get("stun").copied().unwrap_or(0) == 0
                && !p.effects.iter().any(|e| {
                    matches!(
                        e.modification.as_str(),
                        "DoesntUntap" | "CantBecomeUntapped"
                    ) && e.duration != "EndOfTurn"
                })
                && !attached_restriction(board, p.id, Restriction::DoesntUntap)
                && !attached_restriction(board, p.id, Restriction::CantBecomeUntapped)))
}

fn declared_attack(p: Fighter<'_>) -> Attack<'_> {
    Attack::new(
        p,
        p.body
            .attacked_permanent
            .map_or(Lane::Player, Lane::Permanent),
    )
}

#[cfg(test)]
mod tests {
    use super::{super::tests::creature, *};

    #[test]
    fn heuristic_wide_combat_tests_the_last_lane_with_no_upgrade_budget() {
        let mut attackers: Vec<_> = (1..=12).map(|id| creature(id, 10, 1, 2)).collect();
        attackers[11].characteristics.power = 16;
        attackers[11]
            .characteristics
            .keywords
            .0
            .insert(Keyword::Flying);
        let mut blocker = creature(13, 20, 0, 1);
        blocker.characteristics.keywords.0.insert(Keyword::Reach);
        let blockers = [Fighter::new(&blocker)];
        let attacks: Vec<_> = attackers
            .iter()
            .map(Fighter::new)
            .map(declared_attack)
            .collect();
        let defense = Defense {
            life: 15,
            attacker_life: 20,
            permanents: &[],
            tricks: false,
            project_blocks: false,
        };
        let fights = best_blocks(&attacks, &blockers, &defense, &mut 0, |_, _| true);
        assert_eq!(fights[11].blockers[0].body.id, 13);
        assert_eq!(exchange(&fights, &defense).player_damage, 11);
    }

    #[test]
    fn heuristic_protection_from_colorless_reads_the_blockers_colors() {
        let mut attacker = creature(1, 10, 3, 3);
        attacker.protection_from = vec!["colorless".into()];
        let mut blocker = creature(2, 20, 2, 2);
        blocker.colors = Some(vec![]);
        assert!(!Fighter::new(&blocker).can_block(Fighter::new(&attacker)));
        blocker.colors = Some(vec!["red".into()]);
        assert!(Fighter::new(&blocker).can_block(Fighter::new(&attacker)));
    }

    /// Katilda's protection from Vampires reads the blocker's subtypes as
    /// effects leave them, not its printed row.
    #[test]
    fn heuristic_protection_from_vampires_reads_effect_subtypes() {
        let mut katilda = creature(1, 10, 3, 3);
        katilda.protection_from = vec![SourceQuality::Subtype("Vampire").wire_name().into()];
        let katilda = Fighter::new(&katilda);
        let plain = creature(2, 20, 2, 2);
        assert!(Fighter::new(&plain).can_block(katilda));

        let mut printed = plain.clone();
        printed.registry_key = default_content_pack()
            .definition_id("Olivia Voldaren")
            .unwrap()
            .0 as i32;
        assert!(!Fighter::new(&printed).can_block(katilda));
        printed.creature_types = Some(vec!["Human".into()]);
        assert!(Fighter::new(&printed).can_block(katilda));

        let mut added = creature(3, 20, 2, 2);
        added.temp_subtypes = vec!["Vampire".into()];
        assert!(!Fighter::new(&added).can_block(katilda));

        let mut set = creature(4, 20, 2, 2);
        set.creature_types = Some(vec!["Vampire".into()]);
        assert!(!Fighter::new(&set).can_block(katilda));

        let mut changeling = creature(5, 20, 2, 2);
        changeling.keywords.0.insert(Keyword::Changeling);
        assert!(!Fighter::new(&changeling).can_block(katilda));
        changeling.creature_types = Some(vec!["Human".into()]);
        assert!(Fighter::new(&changeling).can_block(katilda));
    }
}

pub(super) fn declare(
    board: &Board<'_>,
    declaration: Declaration,
    plan: &mut Option<Plan>,
) -> Option<usize> {
    if plan.as_ref().is_none_or(|p| !p.applies(board, declaration)) {
        *plan = Some(match declaration {
            Declaration::Attackers => attacks(board),
            Declaration::Blockers => blocks(board),
        });
    }
    plan.as_mut()?
        .consume(board)
        .or_else(|| board.declared(false))
}

fn blocks(board: &Board<'_>) -> Plan {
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
        project_blocks: board.levers.combat_triggers,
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
    Plan::new(
        board,
        Declaration::Blockers,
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

fn attacks(board: &Board<'_>) -> Plan {
    let own: Vec<_> = board.creatures(true).map(Fighter::new).collect();
    let theirs: Vec<_> = board.creatures(false).map(Fighter::new).collect();
    let enemy_blockers: Vec<_> = theirs
        .iter()
        .copied()
        .filter(|p| {
            !p.body.tapped
                && !attached_restriction(board, p.body.id, Restriction::CantAttackOrBlock)
        })
        .collect();
    let enemy_attackers: Vec<_> = theirs
        .iter()
        .copied()
        .filter(|p| p.power > 0 && returns_next_turn(board, p.body))
        .collect();
    let declared: Vec<_> = own
        .iter()
        .copied()
        .filter(|p| p.body.attacking)
        .map(declared_attack)
        .collect();
    let mut candidates: Vec<_> = own
        .iter()
        .copied()
        .filter(|p| {
            p.attacks()
                && !p.body.attacking
                && !attached_restriction(board, p.body.id, Restriction::CantAttackOrBlock)
        })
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
        project_blocks: board.levers.combat_triggers,
    };
    let reply_defense = Defense {
        life: board.raw.agent.life,
        attacker_life: board.raw.opponent.life,
        permanents: &board.raw.agent_permanents,
        tricks: board.opponent_tricks(),
        project_blocks: board.levers.combat_triggers,
    };
    let n = candidates.len();
    let all = (1usize << n) - 1;
    let wide_search = board.levers.wide_search && n > 4;
    let attack_ties = board.levers.attack_ties
        && (defense.attacker_life > defense.life
            || own.iter().map(|p| p.value).sum::<f32>()
                > theirs.iter().map(|p| p.value).sum::<f32>());
    let mut seen = [false; 1 << BOARD_WIDTH];
    let mut masks: Vec<_> = if n <= 4 {
        std::iter::once(0).chain((1..=all).rev()).collect()
    } else {
        let evasive = candidates
            .iter()
            .enumerate()
            .filter(|(_, p)| {
                p.body.keywords.has(Keyword::Flying)
                    || p.body.keywords.has(Keyword::Menace)
                    || p.body.cant_be_blocked_this_turn
            })
            .fold(0, |mask, (i, _)| mask | (1 << i));
        let triggers = candidates
            .iter()
            .enumerate()
            .filter(|(_, p)| {
                !p.body.abilities_lost
                    && (p.body.granted_firebending > 0
                        || profile(p.body.registry_key, 0)
                            .is_some_and(|profile| profile.attacks_trigger()))
            })
            .fold(0, |mask, (i, _)| mask | (1 << i));
        let seeds = [0, evasive | triggers, evasive, triggers, all].into_iter();
        if wide_search {
            seeds
                .filter(|&mask| !std::mem::replace(&mut seen[mask], true))
                .collect()
        } else {
            seeds
                .chain((0..n).flat_map(|i| [(1 << i), all ^ (1 << i), (1 << i) - 1]))
                .filter(|&mask| !std::mem::replace(&mut seen[mask], true))
                .collect()
        }
    };
    let mut best = (f32::NEG_INFINITY, 0_usize, Vec::new());
    let mut budget = FIGHTS;
    let mut line = declared.clone();
    let mut next = 0;
    while budget > 0 {
        if next == masks.len() {
            if !wide_search {
                break;
            }
            // Explore all one-bit neighbors of the best line in this round.
            // A mask costs the same budget regardless of how we reached it.
            let seed = best.1;
            masks.extend(
                (0..n)
                    .map(|bit| seed ^ (1 << bit))
                    .filter(|&mask| !std::mem::replace(&mut seen[mask], true)),
            );
            if next == masks.len() {
                break;
            }
        }
        let mask = masks[next];
        next += 1;
        // Keep a little budget for a counterattack even on the widest boards.
        let allowance = budget.min(96);
        if allowance == 0 {
            break;
        }
        for &target in &targets {
            line.truncate(declared.len());
            if board.levers.combat_triggers {
                // The previous hypothetical line did not change visible state.
                line.copy_from_slice(&declared);
            }
            line.extend(
                candidates
                    .iter()
                    .enumerate()
                    .filter(|(i, _)| mask & (1 << i) != 0)
                    .map(|(_, &fighter)| Attack::new(fighter, target)),
            );
            let unblocked = board
                .levers
                .combat_triggers
                .then(|| project_attacks(&mut line, &enemy_blockers))
                .flatten();
            let allowed = allowance.min(budget);
            let mut blocks_budget = allowed;
            let defenses = best_blocks(
                &line,
                unblocked.as_deref().unwrap_or(&enemy_blockers),
                &defense,
                &mut blocks_budget,
                |_, _| true,
            );
            budget = budget.saturating_sub((allowed - blocks_budget).max(1));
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
                let mut replies: Vec<_> = enemy_attackers
                    .iter()
                    .copied()
                    .filter(|p| !dead(p.body.id))
                    .map(|fighter| {
                        Attack::new(
                            Fighter {
                                damage: 0,
                                ..fighter
                            },
                            Lane::Player,
                        )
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
                                !f.outcome.attacker_died && p.body.keywords.has(Keyword::Vigilance)
                            })
                    })
                    .map(|fighter| Fighter {
                        damage: 0,
                        ..fighter
                    })
                    .collect();
                let allowed = budget.min(48);
                let mut counter_budget = allowed;
                let untapped = board
                    .levers
                    .combat_triggers
                    .then(|| project_attacks(&mut replies, &guards))
                    .flatten();
                let blocks = best_blocks(
                    &replies,
                    untapped.as_deref().unwrap_or(&guards),
                    &reply_defense,
                    &mut counter_budget,
                    |_, _| true,
                );
                budget -= allowed - counter_budget;
                let reply = exchange(&blocks, &reply_defense);
                let incoming = reply.player_damage - reply.defender_life;
                let life = reply_defense.life + exchange_now.attacker_life;
                let mut pressure = value::life_loss(life, incoming);
                if board.levers.reply_losses && incoming < life {
                    // Keeping a blocker does not make a costly trade free.
                    // The opponent can also pass instead of making a bad swing.
                    pressure = (pressure + reply.block_losses - reply.attack_losses).max(0.0);
                }
                score -= pressure * 0.75;
            }
            if mask != 0 && !enemy_blockers.is_empty() && reply_defense.tricks {
                score -= defenses
                    .iter()
                    .filter(|f| !f.blockers.is_empty() && !f.outcome.attacker_died)
                    .map(|f| f.attack.fighter.value * 0.06)
                    .sum::<f32>();
            }
            if score > best.0
                || attack_ties && score == best.0 && mask.count_ones() > best.1.count_ones()
            {
                best = (
                    score,
                    mask,
                    line[declared.len()..]
                        .iter()
                        .map(|a| (a.fighter.body.id, a.lane))
                        .collect(),
                );
            }
        }
    }
    Plan::new(board, Declaration::Attackers, best.2)
}

#[derive(Clone, Copy)]
pub(super) enum Change {
    Boost(Boost),
    Remove,
}

pub(super) fn preblock_boost(
    board: &Board<'_>,
    target: &PermanentData,
    boost: Boost,
    before_attack: bool,
) -> f32 {
    let declared = board.raw.turn.step == StepKind::DeclareAttackers;
    if !before_attack && !(board.own_turn() && declared) {
        return 0.0;
    }
    let hits = |f: Fighter<'_>| {
        if !(if declared {
            f.body.attacking && f.body.attacked_permanent.is_none()
        } else {
            f.attacks()
        }) {
            return 0;
        }
        let needed = if f.keyword(Keyword::Menace) { 2 } else { 1 };
        if board
            .creatures(false)
            .filter(|b| !b.tapped && Fighter::new(b).can_block(f))
            .take(needed)
            .count()
            == needed
        {
            return 0;
        }
        f.power
            * if f.keyword(Keyword::DoubleStrike) {
                2
            } else {
                1
            }
    };
    let fighter = Fighter::new(target);
    let current = hits(fighter);
    let boosted = hits(fighter.boosted(boost));
    let added = boosted - current;
    if added <= 0 {
        return 0.0;
    }
    let face = current
        + board
            .creatures(true)
            .filter(|p| p.id != target.id)
            .take(BOARD_WIDTH)
            .map(|p| hits(Fighter::new(p)))
            .sum::<i32>();
    if face < board.raw.opponent.life && face + added >= board.raw.opponent.life {
        return 10_000.0;
    }
    if before_attack
        && current == 0
        && [Keyword::Flying, Keyword::Menace, Keyword::Haste]
            .into_iter()
            .any(|k| boost.keywords.has(k))
    {
        return 0.65 + 0.24 * added as f32;
    }
    0.0
}

pub(super) fn flash_block(board: &Board<'_>, profile: &Profile) -> bool {
    let Some(toughness) = profile.printed.toughness.filter(|&t| t > 0) else {
        return false;
    };
    let body = PermanentData {
        controller_id: board.raw.agent.id,
        characteristics: crate::agent::observation::CharacteristicsData {
            power: profile.printed.power.unwrap_or(0),
            toughness,
            keywords: crate::agent::observation::KeywordData(profile.printed.keywords),
            ..Default::default()
        },
        is_animated: true,
        ..Default::default()
    };
    let blocker = Fighter {
        colors: profile.color_bits,
        ..Fighter::new(&body)
    };
    board
        .creatures(false)
        .filter(|p| p.attacking)
        .take(BOARD_WIDTH)
        .any(|p| {
            let attack = declared_attack(Fighter::new(p));
            if !blocker.can_block(attack.fighter)
                || p.keywords.has(Keyword::Menace)
                    && !board
                        .creatures(true)
                        .any(|b| !b.tapped && Fighter::new(b).can_block(attack.fighter))
            {
                return false;
            }
            let mut dead = [false];
            let blocked = outcome(
                attack.fighter,
                &[blocker],
                true,
                &mut dead,
                CombatOutcome::default(),
            );
            blocked.attacker_died
                || !dead[0]
                || p.attacked_permanent.is_none()
                    && attack.fighter.power >= board.raw.agent.life
                    && blocked.face_damage < board.raw.agent.life
        })
}

pub(super) fn doomed(board: &Board<'_>, victim: &PermanentData) -> bool {
    if board.raw.turn.step != StepKind::DeclareBlockers {
        return false;
    }
    let Some(attacker) = (if victim.attacking {
        Some(victim)
    } else {
        victim.blocking.and_then(|id| board.permanent(id))
    }) else {
        return false;
    };
    let blockers = board
        .creatures(!board.own(attacker))
        .filter(|p| p.blocking == Some(attacker.id))
        .map(Fighter::new)
        .collect();
    let fight = Fight::new(declared_attack(Fighter::new(attacker)), blockers, false);
    if victim.attacking {
        fight.outcome.attacker_died
    } else {
        fight
            .blockers
            .iter()
            .zip(fight.dead)
            .any(|(p, dead)| p.body.id == victim.id && dead)
    }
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
        project_blocks: false,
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
        let mut fight = Fight::new(attack, blockers, false);
        if p.blocked && fight.blockers.is_empty() {
            fight.evaluate(true, false);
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
            fight.evaluate(p.blocked, false);
        }
        after.include(fight.attack, fight.outcome, &defense);
    }
    let delta = after.score(&defense) - before.score(&defense);
    // Exchanges are scored for the attacker. Rank the play for its chooser.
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
        let held = outcome(
            attacker,
            &[blocker],
            true,
            &mut [false],
            CombatOutcome::default(),
        );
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
    let won = b.destroyed(b.damage + a.power, own.keywords.has(Keyword::Deathtouch));
    let lost = fight
        && !a.protected_from(b)
        && b.power > 0
        && a.destroyed(a.damage + b.power, enemy.keywords.has(Keyword::Deathtouch));
    (if won { b.value } else { 0.0 }) - if lost { a.value } else { 0.0 }
}

pub(super) fn bite_damage(own: &PermanentData, enemy: &PermanentData) -> i32 {
    let source = Fighter::new(own);
    if source.power == 0 || Fighter::new(enemy).protected_from(source) {
        0
    } else if own.keywords.has(Keyword::Deathtouch) {
        source.power.max(enemy.toughness - enemy.damage)
    } else {
        source.power
    }
}
