//! Rank cards and payment objects at the choice that actually names them.

use super::{
    knowledge::{profile, Polarity},
    value, Board,
};
use crate::{
    agent::{
        action::ActionType as Action,
        continuation::{ContinuationFrame, VisibleReference},
        effect_execution::{chosen_object_effect, scry_kept_on_top},
        observation::ObjectData,
    },
    cards::tokens::name_value,
    state::mana::Color,
};

pub(super) fn opening_keep(b: &Board<'_>, mulligans: usize) -> Option<usize> {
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

pub(super) fn opening_bottom(b: &Board<'_>, remaining: usize) -> Option<usize> {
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

pub(super) fn learn(b: &Board<'_>) -> Option<usize> {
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
            let removal =
                profile(c.registry_key, 0).is_some_and(|p| p.spell.polarity() == Polarity::Harmful);
            Some((removal == removal_wanted, std::cmp::Reverse(i)))
        })
        .max()
        .map(|(_, std::cmp::Reverse(i))| i)
        .or_else(|| discard(b))
}

pub(super) fn discard(b: &Board<'_>) -> Option<usize> {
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

pub(super) fn select_card(b: &Board<'_>) -> Option<usize> {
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

fn next_draw(board: &Board<'_>, c: ObjectData<'_>, kept_lands: i32) -> f32 {
    let hand = board.hand();
    let lands = board.lands(false);
    let land_drops =
        lands + hand.clone().filter(|c| c.card_types.is_land).count() as i32 + kept_lands;
    if c.card_types.is_land {
        let gain_color = profile(c.registry_key, 0).is_some_and(|land| {
            let demand = hand
                .clone()
                .fold(0u8, |bits, c| bits | c.mana_cost.color_bits());
            let supplied = board
                .permanents(true)
                .iter()
                .filter_map(|p| profile(p.registry_key, 0))
                .chain(
                    hand.clone()
                        .filter(|c| c.card_types.is_land)
                        .filter_map(|c| profile(c.registry_key, 0)),
                )
                .fold(0u8, |bits, p| bits | p.mana_colors);
            land.mana_colors & demand & !supplied != 0
        });
        return if land_drops < 4 || land_drops < 7 && gain_color {
            5.0
        } else if land_drops < 6
            && hand
                .clone()
                .any(|c| i32::from(c.mana_cost.mana_value) > land_drops)
        {
            3.0
        } else {
            -1.0
        };
    }
    let cost = i32::from(c.mana_cost.mana_value);
    let delay = (cost - (lands + 1)).max(0);
    value::card(c.characteristics, c.registry_key)
        - 1.8 * delay as f32
        - if c.card_types.is_creature && board.creatures(true).next().is_none() && delay == 0 {
            0.0
        } else {
            2.0
        }
}

pub(super) fn scry(board: &Board<'_>, frame: Option<&ContinuationFrame>) -> Option<usize> {
    // An inspected land already kept contributes to the next land drop.
    let kept_lands = frame
        .into_iter()
        .flat_map(scry_kept_on_top)
        .filter_map(|id| board.object(id))
        .filter(|c| c.card_types.is_land)
        .count() as i32;
    board.actions.iter().enumerate().find_map(|(i, a)| {
        let c = board.object(*a.focus.first()?)?;
        let desired = if next_draw(board, c, kept_lands) > 0.0 {
            Action::ScryKeep
        } else {
            Action::ScryBottom
        };
        (a.action_type == desired).then_some(i)
    })
}

pub(super) fn surveil(board: &Board<'_>) -> Option<usize> {
    board
        .actions
        .iter()
        .enumerate()
        .filter_map(|(i, a)| {
            let score = next_draw(board, board.object(*a.focus.first()?)?, 0);
            (score <= 0.0).then_some((score, i))
        })
        .min_by(|a, b| a.0.total_cmp(&b.0))
        .map(|(_, i)| i)
        .or_else(|| board.first(Action::DeclineChoice))
}

pub(super) fn order_library(board: &Board<'_>) -> Option<usize> {
    // Both native orders present the closest draw of the group first.
    board.card_choice(|c| next_draw(board, c, 0))
}

pub(super) fn choose_object(board: &Board<'_>, frame: &ContinuationFrame) -> Option<usize> {
    let effect = chosen_object_effect(frame);
    let untap = effect == Some(name_value("Effect::Untap"));
    if !untap && effect != Some(name_value("Effect::Prepare")) {
        return select_for_loss(board);
    }
    board
        .actions
        .iter()
        .enumerate()
        .filter_map(|(i, a)| {
            let p = board.permanent_object(*a.focus.first()?)?;
            let gain = if !untap || p.tapped {
                value::permanent(p)
            } else {
                0.0
            };
            Some((gain * if board.own(p) { 1.0 } else { -1.0 }, i))
        })
        .max_by(|a, b| a.0.total_cmp(&b.0))
        .map(|(_, i)| i)
}

pub(super) fn select_for_loss(board: &Board<'_>) -> Option<usize> {
    let decline = board.first(Action::DeclineChoice);
    board
        .actions
        .iter()
        .enumerate()
        .filter_map(|(i, a)| {
            let id = *a.focus.first()?;
            let score = if let Some(p) = board.permanent_object(id) {
                value::permanent(p) * if board.own(p) { -1.0 } else { 1.0 }
            } else {
                let c = board.object(id)?;
                value::card(c.characteristics, c.registry_key)
                    * if c.owner_id == board.raw.agent.id {
                        -1.0
                    } else {
                        1.0
                    }
            };
            Some((score, i))
        })
        .max_by(|a, b| a.0.total_cmp(&b.0))
        .filter(|(score, _)| *score >= -1.5 || decline.is_none())
        .map(|(_, i)| i)
        .or(decline)
}

pub(super) fn keep_legend(board: &Board<'_>) -> Option<usize> {
    board
        .actions
        .iter()
        .enumerate()
        .filter_map(|(i, a)| {
            let p = board.permanent_object(*a.focus.first()?)?;
            Some((
                value::permanent(p)
                    + if p.is_summoning_sick || p.tapped {
                        0.0
                    } else {
                        0.6
                    },
                i,
            ))
        })
        .max_by(|a, b| a.0.total_cmp(&b.0))
        .map(|(_, i)| i)
}

pub(super) fn tap_for_cost(board: &Board<'_>) -> Option<usize> {
    board
        .actions
        .iter()
        .enumerate()
        .filter_map(|(i, a)| {
            if a.action_type == Action::PayCost {
                return Some((0.65, i));
            }
            let p = if a.action_type == Action::SelectCard {
                board.permanent_object(*a.focus.first()?)?
            } else if a.is_mana_ability || a.pays_directly || a.action_type == Action::TapForCost {
                board.permanent(*a.focus.first()?)?
            } else {
                return None;
            };
            let tap_cost = if !value::is_creature(p) {
                0.0
            } else if board.own_turn() && p.is_summoning_sick {
                0.1
            } else {
                0.2 * value::permanent(p)
            };
            let cost = if a.is_mana_ability {
                let mana = profile(p.registry_key, 0).map_or(0, |p| p.mana_colors);
                let scarce = Color::COLORS
                    .iter()
                    .filter(|color| mana & color.bit() != 0)
                    .map(|&color| board.raw.agent.mana[color as usize])
                    .min()
                    .unwrap_or(0);
                tap_cost + 0.8 + 0.1 * mana.count_ones() as f32 + 0.1 * scarce as f32
            } else {
                tap_cost
            };
            Some((cost, i))
        })
        .min_by(|a, b| a.0.total_cmp(&b.0))
        .map(|(_, i)| i)
}

pub(super) fn place_stun_counter(board: &Board<'_>) -> Option<usize> {
    board
        .actions
        .iter()
        .enumerate()
        .filter_map(|(i, a)| {
            let p = board.permanent_object(*a.focus.first()?)?;
            let stun = p.counters.get("stun").copied().unwrap_or(0);
            Some((value::permanent(p) / (1 + stun) as f32, i))
        })
        .max_by(|a, b| a.0.total_cmp(&b.0))
        .map(|(_, i)| i)
}

pub(super) fn divide_damage(board: &Board<'_>) -> Option<usize> {
    let frame = board
        .raw
        .continuation
        .iter()
        .rev()
        .find(|f| f.division_remaining > 0)?;
    let current = frame.context.as_ref()?;
    let threshold = |r: &VisibleReference| {
        if let Some(p) = r.object.and_then(|id| board.permanent_object(id)) {
            if p.keywords.indestructible || board.own(p) {
                (i32::MAX, 0.0)
            } else if p.card_types.is_planeswalker {
                (
                    p.counters.get("loyalty").copied().unwrap_or(1),
                    value::permanent(p),
                )
            } else {
                ((p.toughness - p.damage).max(1), value::permanent(p))
            }
        } else if r.player == Some(board.raw.opponent.player_index as usize) {
            (board.raw.opponent.life, 10_000.0)
        } else {
            (i32::MAX, 0.0)
        }
    };
    let (need, worth) = threshold(current);
    let mut future: Vec<_> = frame
        .targets
        .iter()
        .filter(|t| {
            t.clause == frame.active_clause.unwrap_or(0)
                && t.division == 0
                && &t.reference != current
        })
        .map(|t| threshold(&t.reference))
        .collect();
    future.sort_by(|a, b| b.1.total_cmp(&a.1));
    board
        .actions
        .iter()
        .enumerate()
        .filter_map(|(i, a)| {
            let amount = a.division_amount?;
            let mut score = if amount >= need { worth } else { 0.0 };
            let mut spare = frame.division_remaining - amount - future.len() as i32;
            for &(need, worth) in &future {
                if need - 1 <= spare {
                    score += worth;
                    spare -= need - 1;
                }
            }
            Some((score, std::cmp::Reverse(amount), i))
        })
        .max_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)))
        .map(|(_, _, i)| i)
}
