//! Rank cards and payment objects at the choice that actually names them.

use super::{knowledge::profile, value, Board};
use crate::state::card::Keyword;
use crate::{
    agent::{
        action::ActionType as Action,
        continuation::{kind, ContinuationFrame, VisibleReference},
        effect_execution::{chosen_object_action, scry_kept_on_top, ChosenObjectAction},
        observation::{ObjectData, PermanentData},
    },
    flow::mana::{choose_fixed_taps, PaymentProbe, Reluctance, FOLLOWUPS},
    state::{
        card::{ActivationZone, CardType},
        mana::{Color, Mana, ManaCost, SpendingContext},
    },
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
    let desired = cards.saturating_sub(remaining).div_ceil(2).clamp(2, 4);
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
            let removal = profile(c.registry_key, 0).is_some_and(|p| p.spell.has_harm());
            Some((removal == removal_wanted, std::cmp::Reverse(i)))
        })
        .max()
        .map(|(_, std::cmp::Reverse(i))| i)
        .or_else(|| discard(b))
}

pub(super) fn discard(b: &Board<'_>) -> Option<usize> {
    let spare_land = b.lands() >= 5;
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
    let short = b.lands() + (b.hand().filter(|c| c.card_types.is_land).count() as i32) < 4;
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
    let lands = board.lands();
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
    let untap = match chosen_object_action(frame) {
        ChosenObjectAction::Untap => true,
        ChosenObjectAction::Prepare => false,
        ChosenObjectAction::Other => return select_for_loss(board, false),
    };
    board.permanent_choice(|p| {
        let gain = if !untap || p.tapped {
            value::permanent(p)
        } else {
            0.0
        };
        gain * if board.own(p) { 1.0 } else { -1.0 }
    })
}

pub(super) fn select_for_loss(board: &Board<'_>, announced_cost: bool) -> Option<usize> {
    let decline = board.first(Action::DeclineChoice);
    // The announcement for a sacrifice offers battlefield objects without a
    // source focus. Counter-removal choices retain the source in focus.
    let sacrifice =
        board.levers.doomed_sacrifice && announced_cost && board.raw.action_space.focus.is_empty();
    board
        .actions
        .iter()
        .enumerate()
        .filter_map(|(i, a)| {
            let id = *a.focus.first()?;
            let score = if let Some(p) = board.permanent_object(id) {
                let mut price = value::permanent(p);
                if sacrifice
                    && board.own(p)
                    && p.object_id == Some(id)
                    && value::is_creature(p)
                    && (super::combat::doomed(board, p)
                        || super::impact::doomed_to_removal(board, p))
                {
                    price *= 0.01;
                }
                price * if board.own(p) { -1.0 } else { 1.0 }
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
    board.permanent_choice(|p| {
        value::permanent(p)
            + if p.is_summoning_sick || p.tapped {
                0.0
            } else {
                0.6
            }
    })
}

pub(super) fn tap_for_cost(board: &Board<'_>) -> Option<usize> {
    if let Some(choice) = shared_mana_tap(board) {
        return Some(choice);
    }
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

/// Delegate fixed-source manual mana tapping to the engine's pure-arithmetic
/// autotapper (`flow::mana::choose_fixed_taps`) using only viewer-safe
/// `Observation` data (pool, pending payment cost, visible sources, and hand /
/// battlefield follow-ups). Falls back to per-offer ranking when direct taps
/// (Waterbend/Convoke), choice-output lands, or restricted mana are involved.
fn shared_mana_tap(board: &Board<'_>) -> Option<usize> {
    if board.actions.iter().any(|a| a.pays_directly)
        || !board.actions.iter().any(|a| a.is_mana_ability)
    {
        return None;
    }
    let frame = board
        .actions
        .iter()
        .filter_map(|a| board.raw.continuation.get(a.continuation_index?))
        .find(|f| f.cost.is_some())
        .or_else(|| {
            board
                .raw
                .continuation
                .iter()
                .rev()
                .find(|f| f.kind == kind::OBLIGATION && f.cost.is_some())
        })?;
    if frame.waterbend {
        return None;
    }
    let cost_arr = frame.cost?;
    let hybrid: Vec<[Color; 2]> = frame
        .hybrid
        .iter()
        .map(|&[a, b]| {
            Some([
                *Color::COLORS.get(usize::from(a))?,
                *Color::COLORS.get(usize::from(b))?,
            ])
        })
        .collect::<Option<Vec<_>>>()?;
    let mana_value = cost_arr
        .iter()
        .copied()
        .chain(frame.phyrexian)
        .chain([frame.phyrexian_any])
        .fold(0u8, u8::saturating_add)
        .saturating_add(hybrid.len() as u8);
    let cost = ManaCost {
        purpose: SpendingContext::Resolving,
        cost: cost_arr,
        mana_value,
        hybrid,
        monocolored_hybrid: None,
        x: 0,
        phyrexian: frame.phyrexian,
        phyrexian_any: frame.phyrexian_any,
    };
    let pool = Mana {
        mana: std::array::from_fn(|i| board.raw.agent.mana[i].clamp(0, i32::from(u8::MAX)) as u8),
        classes: None,
    };
    if let Some(pay) = board.first(Action::PayCost) {
        if pool.can_pay(&cost) {
            return Some(pay);
        }
    }

    let perms = &board.raw.agent_permanents;
    let mut outputs = Vec::with_capacity(perms.len());
    let mut reluctance = Vec::with_capacity(perms.len());
    for p in perms {
        reluctance.push(source_reluctance(p));
        let fixed = (!p.tapped
            && !p.abilities_lost
            && (!value::is_creature(p) || !p.is_summoning_sick || p.keywords.has(Keyword::Haste)))
        .then(|| {
            let prof = profile(p.registry_key, 0)?;
            if prof.printed.mana_abilities.len() == 1 {
                let mana = &prof.printed.mana_abilities[0].mana;
                mana.classes().is_empty().then(|| mana.clone())
            } else {
                None
            }
        })
        .flatten();
        outputs.push(fixed);
    }

    let paying_object = frame.source.object.or_else(|| {
        board
            .raw
            .continuation
            .get(frame.parent?)
            .and_then(|parent| parent.source.object)
    });
    let probe = visible_payment_probe(board, paying_object);
    let choice = choose_fixed_taps(&pool, &cost, &outputs, reluctance, probe)?;
    let chosen_ids: Vec<i32> = choice.taps.into_iter().map(|i| perms[i].id).collect();
    board.actions.iter().position(|a| {
        a.is_mana_ability && a.focus.first().is_some_and(|id| chosen_ids.contains(id))
    })
}

fn source_reluctance(p: &PermanentData) -> Reluctance {
    if value::is_creature(p) {
        Reluctance::Creature
    } else if !p.card_types.is_land {
        Reluctance::Permanent
    } else if let Some(prof) = profile(p.registry_key, 0) {
        if !p.abilities_lost
            && prof
                .printed
                .activated_abilities
                .iter()
                .any(|ability| ability.zone == ActivationZone::Battlefield)
        {
            Reluctance::UtilityLand
        } else if prof
            .printed
            .supertypes
            .iter()
            .any(|s| s.eq_ignore_ascii_case("basic"))
        {
            Reluctance::BasicLand
        } else {
            Reluctance::Land
        }
    } else {
        Reluctance::Land
    }
}

fn visible_payment_probe(board: &Board<'_>, paying_object: Option<i32>) -> PaymentProbe {
    let mut probe = PaymentProbe::default();
    let mut skipped_paying = false;
    for card in board.hand() {
        if probe.followups.len() >= FOLLOWUPS {
            break;
        }
        if !skipped_paying && paying_object == Some(card.id) {
            skipped_paying = true;
            continue;
        }
        if card.card_types.is_land || !card.card_types.is_castable {
            continue;
        }
        let cost = profile(card.registry_key, 0)
            .and_then(|p| p.printed.mana_cost.as_ref())
            .unwrap_or(&card.mana_cost);
        if cost.mana_value == 0 {
            continue;
        }
        let is_instant = card.keywords.has(Keyword::Flash)
            || profile(card.registry_key, 0)
                .is_some_and(|p| p.printed.types.types.contains(&CardType::Instant));
        if let Some(pos) = probe.followups.iter().position(|existing| existing == cost) {
            if is_instant {
                probe.instant |= 1u64 << pos;
            }
            continue;
        }
        let idx = probe.followups.len();
        probe.followups.push(cost.clone());
        probe.hand |= 1u64 << idx;
        if is_instant {
            probe.instant |= 1u64 << idx;
        }
        probe.tapping.push(None);
    }

    for (src_idx, p) in board.raw.agent_permanents.iter().enumerate() {
        if p.tapped || p.abilities_lost {
            continue;
        }
        let Some(prof) = profile(p.registry_key, 0) else {
            continue;
        };
        for ability in &prof.printed.activated_abilities {
            if probe.followups.len() >= FOLLOWUPS {
                break;
            }
            if ability.zone != ActivationZone::Battlefield || ability.mana_cost.mana_value == 0 {
                continue;
            }
            if ability.taps_source()
                && value::is_creature(p)
                && p.is_summoning_sick
                && !p.keywords.has(Keyword::Haste)
            {
                continue;
            }
            let idx = probe.followups.len();
            probe.followups.push(ability.mana_cost.clone());
            if !ability.restrictions.sorcery_timing {
                probe.instant |= 1u64 << idx;
            }
            probe.tapping.push(ability.taps_source().then_some(src_idx));
        }
    }
    probe
}

pub(super) fn place_stun_counter(board: &Board<'_>) -> Option<usize> {
    board.permanent_choice(|p| {
        let stun = p.counters.get("stun").copied().unwrap_or(0);
        value::permanent(p) / (1 + stun) as f32
    })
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
            if p.keywords.has(Keyword::Indestructible) || board.own(p) {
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
