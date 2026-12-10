//! Rank legal plays, then use the same printed effects at subsequent prompts.

use super::{
    impact::{development, predicate, uncertain_target, EffectContext},
    knowledge::{profile, Effects, Removal},
    mana::{Mana, Price},
    value, Board,
};
use crate::{
    agent::{
        action::ActionType as Action,
        continuation::{kind, ContinuationFrame},
        observation::ActionOption,
    },
    state::{
        ability::EffectValue,
        card::{Keyword, ReplacementEffect},
        mana::Color,
        zone::ZoneType,
    },
};

struct Play<'a> {
    index: usize,
    object: i32,
    price: Price<'a>,
    impact: f32,
    wait_until_after_combat: bool,
}

pub(super) fn select(board: &Board<'_>) -> Option<usize> {
    if board.actions.len() == 1 {
        return Some(0);
    }
    let mana = Mana::visible(board, true);
    if let Some(index) = land(board, &mana) {
        return Some(index);
    }
    let can_follow_up = board.main_phase() && board.raw.stack_objects.is_empty();
    let mut plays: Vec<_> = board
        .actions
        .iter()
        .enumerate()
        .filter_map(|(index, offer)| {
            let &id = offer.focus.first()?;
            if offer.is_mana_ability {
                return None;
            }
            match offer.action_type {
                Action::PriorityCastSpell => cast(board, &mana, index, id),
                Action::PriorityActivateAbility => activate(board, &mana, index, id),
                _ => None,
            }
        })
        .filter(|play| play.impact > 0.65)
        .collect();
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
        let followup = if can_follow_up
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
    best.or_else(|| board.first(Action::PriorityPassPriority))
}

fn cast<'a>(board: &Board<'a>, mana: &Mana, index: usize, id: i32) -> Option<Play<'a>> {
    let offer = &board.actions[index];
    let card = board.object(id)?;
    let p = profile(card.registry_key, offer.spell_profile)?;
    let cost = p
        .printed
        .mana_cost
        .as_ref()
        .unwrap_or(&card.characteristics.mana_cost);
    let total = i32::from(offer.route_mana_value.unwrap_or(cost.mana_value));
    let optional_cost = p.printed.optional_cost();
    // Only the total for an alternative cost is projected.
    let mut price = Price {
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
    let mut ctx = EffectContext {
        board,
        profile: p,
        source: None,
        x: 0,
    };
    let variable_pips = x_pips + waterbend_x;
    if variable_pips > 0 {
        let helpers = if waterbend_x > 0 {
            board
                .permanents(true)
                .iter()
                .filter(|p| {
                    !p.tapped
                        && (value::is_creature(p) || p.card_types.is_artifact)
                        && !profile(p.registry_key, 0).is_some_and(|p| p.mana_colors != 0)
                })
                .count() as i32
        } else {
            0
        };
        let limit = ((mana.total - total).max(0) + helpers) / variable_pips;
        ctx.x = ctx
            .choose_x(&p.spell, 0..=limit.min(i32::from(u8::MAX)))
            .unwrap_or(0);
        price.total += variable_pips * ctx.x;
    }
    // An optional waterbend is generic mana only, so it adds no colored
    // requirement for `Price` to carry.
    let mut kicked = false;
    if let Some(kick) = optional_cost
        .as_deref()
        .filter(|kick| mana.fits(price, Price::printed(kick)) && ctx.wants_kicker(kick))
    {
        price.total += i32::from(kick.mana_value);
        price.kicker = p.printed.kicker_mana();
        kicked = true;
    }

    let effects = p.spell(kicked);
    let (impact, wait_until_after_combat) = if let Some(top) = board.raw.stack_objects.first() {
        (ctx.response(effects, top), false)
    } else {
        if !ctx.playable_now(effects) {
            return None;
        }
        let body = development(p, board);
        let impact = ctx.impact(effects) + body;
        // A second main has the same mana. Only develop before combat
        // when short on creatures or when the play can affect this attack.
        let wait = board.precombat_main() && {
            let ready = p.printed.keywords.has(Keyword::Haste)
                || p.entry_interacts
                || p.attachment.present() && p.printed.subtypes.iter().any(|s| s == "Aura")
                || p.spell.parts().any(|e| e.lasting)
                || p.entry_bonus >= 1.35;
            let development_can_wait = !ready
                && board.creatures(true).take(2).count() == 2
                && (body > 0.0 || effects.parts().any(|e| e.cards > 0.0));
            development_can_wait
                || (p.printed.is_instant_speed()
                    && impact <= 1.3
                    && effects
                        .parts()
                        .any(|e| matches!(e.removal, Some(Removal::Tap))))
        };
        (impact, wait)
    };
    Some(Play {
        index,
        object: id,
        price,
        impact,
        wait_until_after_combat,
    })
}

fn activate(board: &Board<'_>, mana: &Mana, index: usize, id: i32) -> Option<Play<'static>> {
    // Battlefield activations name the permanent. Other zones name the card.
    let source = board.permanent(id);
    let (definition, zone) = source
        .map(|p| (p.registry_key, ZoneType::Battlefield))
        .or_else(|| board.object(id).map(|c| (c.registry_key, c.zone)))?;
    let p = profile(definition, 0)?;
    let activation = p.ability(board.actions[index].ability_index)?;
    if source.is_some_and(|p| p.abilities_lost || p.face_down)
        || activation.printed.zone.zone() != zone
    {
        return None;
    }
    let cost = &activation.printed.mana_cost;
    let ctx = EffectContext {
        board,
        profile: p,
        source,
        x: (mana.total - i32::from(cost.mana_value)).max(0) / i32::from(cost.x.max(1)),
    };
    Some(Play {
        index,
        object: id,
        price: Price::printed(cost),
        impact: ctx.activation(activation),
        wait_until_after_combat: false,
    })
}

fn land(board: &Board<'_>, available: &Mana) -> Option<usize> {
    let hand = board.hand().filter(|c| !c.card_types.is_land);
    board
        .preferred_offer(|offer| {
            if offer.action_type != Action::PriorityPlayLand {
                return None;
            }
            let profile = offer
                .focus
                .first()
                .and_then(|&id| board.object(id))
                .and_then(|land| profile(land.registry_key, offer.spell_profile));
            let colors = profile.map_or(0, |p| p.mana_colors);
            let tapped = profile.is_some_and(|p| {
                p.printed.replacement_effects.iter().any(|r| match r {
                    ReplacementEffect::EntersTapped {
                        on: crate::state::card::EntryScope::This,
                    } => true,
                    ReplacementEffect::EntersTappedUnless(
                        crate::state::card::EntryUnless::Condition(condition),
                    ) => condition
                        .control_count_threshold()
                        .is_some_and(|(rule, count)| {
                            let count = count.max(0) as usize;
                            board
                                .permanents(true)
                                .iter()
                                .filter(|p| predicate(p, rule))
                                .take(count)
                                .count()
                                < count
                        }),
                    _ => false,
                })
            });
            let score = Color::COLORS
                .iter()
                .filter(|&&color| colors & color.bit() != 0)
                .map(|&color| {
                    let index = color as usize;
                    let capacity = available.color_capacity(color);
                    let demand = hand
                        .clone()
                        .map(|c| {
                            let cost = &c.mana_cost;
                            let shortage = i32::from(cost.cost[index]) - capacity;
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
            Some(
                score
                    - if tapped && board.lands() < 4 {
                        1.15
                    } else {
                        0.0
                    },
            )
        })
        .map(|(index, _)| index)
}

fn prompt_context<'a, 'b>(
    board: &'b Board<'a>,
) -> Option<(
    EffectContext<'a, 'b>,
    &'a Effects,
    Option<&'a ContinuationFrame>,
)> {
    let frame = board.raw.continuation.iter().rev().find(|f| {
        matches!(
            f.kind,
            kind::ANNOUNCEMENT | kind::RESOLUTION | kind::PLACING_TRIGGER
        ) && f.controller == board.raw.agent.player_index as usize
    });
    let source_id = frame
        .and_then(|f| f.source.object)
        .or_else(|| board.raw.action_space.focus.first().copied());
    let trigger = frame.is_some_and(|f| {
        f.kind == kind::PLACING_TRIGGER
            || (f.kind == kind::RESOLUTION && f.inherited_from.is_some() && f.ability.is_some())
    });
    let key = frame
        .and_then(|f| {
            if trigger {
                f.ability_definition()
            } else {
                f.source.definition.map(|id| id as i32)
            }
        })
        .or_else(|| board.object(source_id?).map(|c| c.registry_key))?;
    let p = profile(key, frame.map_or(0, |f| f.spell_profile))?;
    let effects = match frame {
        Some(f) if trigger => p.trigger(f.ability)?,
        Some(f) if f.kind == kind::RESOLUTION && f.ability.is_some() => p
            .ability(f.ability)
            .map(|a| &a.effects)
            .or_else(|| p.trigger(f.ability))?,
        Some(f) if f.ability.is_some() => &p.ability(f.ability)?.effects,
        _ => p.spell(frame.is_some_and(|f| f.kicked)),
    };
    let ctx = EffectContext {
        board,
        profile: p,
        source: source_id.and_then(|id| board.permanent_object(id)),
        x: frame.map_or(0, |f| f.x),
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
                .is_some_and(|cost| !ctx.wants_kicker(&cost))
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
            let p = profile(frame.ability_definition()?, 0)?;
            let ctx = EffectContext {
                board,
                profile: p,
                source: None,
                x: frame.x,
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
        .preferred_offer(|offer| {
            if offer.action_type != Action::ChooseTarget {
                return None;
            }
            let id = *offer.focus.first()?;
            Some(context.as_ref().map_or_else(
                || uncertain_target(board, id, false),
                |(ctx, effects, frame)| ctx.target(effects, id, *frame),
            ))
        })
        .filter(|(_, score)| *score > 0.0 || decline.is_none())
        .map(|(index, _)| index)
        .or(decline)
}

pub(super) fn mode(board: &Board<'_>) -> Option<usize> {
    let (ctx, effects, frame) = prompt_context(board)?;
    let impact = |offer: &ActionOption| {
        if offer.action_type != Action::ChooseMode {
            return None;
        }
        let mode = effects.modes.get(offer.mode_index?)?;
        Some(
            board
                .raw
                .stack_objects
                .first()
                .filter(|s| s.controller_id != board.raw.agent.id)
                .map_or_else(
                    || ctx.impact(mode),
                    |s| ctx.response(mode, s).max(ctx.impact(mode) * 0.35),
                ),
        )
    };
    // When every bullet can be taken, choosing a later one first would
    // discard all earlier benefits. Take the first useful bullet in print.
    let rule = frame
        .filter(|f| f.kind == kind::ANNOUNCEMENT && f.ability.is_none())
        .and_then(|_| ctx.profile.printed.spell_modes());
    if rule.is_some_and(
        |rule| matches!(rule.up_to, Some(EffectValue::Fixed(n)) if n as usize == rule.modes.len()),
    ) {
        let first = board
            .actions
            .iter()
            .enumerate()
            .filter(|(_, offer)| impact(offer).is_some_and(|score| score > 0.0))
            .min_by_key(|(_, offer)| offer.mode_index)
            .map(|(index, _)| index);
        if let Some(index) = first.or_else(|| board.first(Action::DeclineChoice)) {
            return Some(index);
        }
    }
    board.preferred_offer(impact).map(|(index, _)| index)
}
