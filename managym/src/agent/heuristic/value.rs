//! Compare board material and life in the same units (a 2/2 is worth about 3).

use super::knowledge::{profile, Polarity};
use crate::agent::observation::{CharacteristicsData, KeywordData, PermanentData};

pub(super) fn is_creature(p: &PermanentData) -> bool {
    p.is_animated || p.card_types.is_creature
}

pub(super) fn body(power: i32, toughness: i32, k: &KeywordData) -> f32 {
    let power = power.max(0) as f32;
    let attack = if k.defender { 0.35 } else { 0.78 }
        + if k.flying { 0.4 } else { 0.0 }
        + if k.double_strike { 0.5 } else { 0.0 }
        + if k.lifelink { 0.22 } else { 0.0 }
        + if k.first_strike { 0.2 } else { 0.0 }
        + if k.trample || k.menace { 0.15 } else { 0.0 };
    0.3 + power * attack
        + 0.55 * toughness.max(0) as f32
        + if k.deathtouch { 1.05 } else { 0.0 }
        + if k.reach || k.vigilance { 0.4 } else { 0.0 }
        + if k.indestructible { 1.5 } else { 0.0 }
}

pub(super) fn permanent(p: &PermanentData) -> f32 {
    let bonus = if p.abilities_lost || p.face_down {
        0.0
    } else {
        profile(p.registry_key, 0).map_or(0.0, |p| {
            p.board_bonus + f32::from(u8::from(p.mana_colors != 0)) * 0.6
        })
    };
    let body = if is_creature(p) {
        body(p.power, p.toughness, &p.keywords)
    } else if p.card_types.is_planeswalker {
        2.6 + 0.45
            * p.counters
                .get("loyalty")
                .copied()
                .or(p.printed_loyalty)
                .unwrap_or(0) as f32
    } else {
        1.0 + 0.55 * f32::from(p.mana_value())
    };
    let detached = if p.attached_to.is_none() { 0.0 } else { 0.5 };
    body + bonus - detached + if p.has_exile_link { 1.0 } else { 0.0 }
}

pub(super) fn card(c: &CharacteristicsData, definition: i32) -> f32 {
    let mv = f32::from(c.mana_cost.mana_value);
    let quality = profile(definition, 0).map_or(0.0, |p| {
        if c.card_types.is_creature {
            p.entry_bonus + p.board_bonus
        } else {
            p.spell.cards
                + p.spell.tokens
                + if p.spell.polarity() == Some(Polarity::Harmful) {
                    2.4
                } else {
                    0.0
                }
        }
    });
    if c.card_types.is_creature {
        body(c.power, c.toughness, &c.keywords) + quality - 0.32 * mv
    } else {
        1.1 + 0.18 * mv + quality
    }
}

/// The closer either player is to lethal, the more a life point matters.
pub(super) fn life_loss(life: i32, damage: i32) -> f32 {
    if damage <= 0 {
        return damage as f32 * 0.2;
    }
    if damage >= life {
        return 10_000.0 + 50.0 * (damage - life) as f32;
    }
    0.2 * damage as f32
        + 2.3 * (damage as f32 / life.max(1) as f32).powi(2)
        + 0.24 * (8 - (life - damage)).max(0) as f32
        - 0.24 * (8 - life).max(0) as f32
}
