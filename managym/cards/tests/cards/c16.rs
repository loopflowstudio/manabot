//! Tests for cards filed in `src/c16.rs`, in card order.

use crate::support::{
    game::{clear_summoning_sickness, five_color_setup, five_color_unfunded_setup, pin_top},
    inspect::{counters, hand, keywords, zone_of},
    play::{activate, cast, choose, pass_until, resolve_top, settle, spend_colorless},
};
use managym::{
    agent::action::{Action, ActionSpaceKind},
    state::{card::Keyword, zone::ZoneType},
};

/// Each opposing cast adds a counter, even a spell that is then countered
/// or one that is not a creature; Ishai's own controller's casts add none.
#[test]
fn ishai_grows_for_each_opposing_spell_only() {
    let mut s = five_color_setup(&["Ishai, Ojutai Dragonspeaker", "Gray Ogre", "Opt"]);
    let ishai = s.force_permanent_on_battlefield(1, "Ishai, Ojutai Dragonspeaker");
    cast(&mut s, "Gray Ogre");
    spend_colorless(&mut s);
    settle(&mut s);
    assert_eq!(counters(&s, ishai), 1);
    cast(&mut s, "Opt");
    settle(&mut s);
    assert_eq!(counters(&s, ishai), 2);
}

/// Only an opponent's second spell each turn draws; the first does not.
#[test]
fn kraum_draws_on_the_opponents_second_spell_only() {
    let mut s = five_color_setup(&["Kraum, Ludevic's Opus", "Gray Ogre", "Hill Giant"]);
    s.force_permanent_on_battlefield(1, "Kraum, Ludevic's Opus");
    let before = hand(&s, 1).len();
    cast(&mut s, "Gray Ogre");
    spend_colorless(&mut s);
    settle(&mut s);
    assert_eq!(hand(&s, 1).len(), before, "first spell: no draw");
    cast(&mut s, "Hill Giant");
    spend_colorless(&mut s);
    settle(&mut s);
    assert_eq!(hand(&s, 1).len(), before + 1, "second spell draws");
}

/// Kraum triggers once per turn: a third spell draws nothing more.
#[test]
fn kraum_triggers_only_once_each_turn() {
    let mut s = five_color_setup(&[
        "Kraum, Ludevic's Opus",
        "Gray Ogre",
        "Hill Giant",
        "Swiftfoot Boots",
    ]);
    s.force_permanent_on_battlefield(1, "Kraum, Ludevic's Opus");
    let before = hand(&s, 1).len();
    for name in ["Gray Ogre", "Hill Giant", "Swiftfoot Boots"] {
        cast(&mut s, name);
        spend_colorless(&mut s);
        settle(&mut s);
    }
    assert_eq!(hand(&s, 1).len(), before + 1, "only the second spell draws");
}

/// The second spell of the turn counts even if the first was cast before
/// Kraum entered the battlefield.
#[test]
fn kraum_counts_a_spell_cast_before_it_entered() {
    let mut s = five_color_setup(&["Kraum, Ludevic's Opus", "Gray Ogre", "Hill Giant"]);
    let before = hand(&s, 1).len();
    cast(&mut s, "Gray Ogre");
    spend_colorless(&mut s);
    settle(&mut s);
    s.force_permanent_on_battlefield(1, "Kraum, Ludevic's Opus");
    cast(&mut s, "Hill Giant");
    spend_colorless(&mut s);
    settle(&mut s);
    assert_eq!(hand(&s, 1).len(), before + 1);
}

/// Kraum's draw resolves while the second spell is still on the stack.
#[test]
fn kraum_trigger_resolves_before_the_second_spell() {
    let mut s = five_color_setup(&["Kraum, Ludevic's Opus", "Gray Ogre", "Hill Giant"]);
    s.force_permanent_on_battlefield(1, "Kraum, Ludevic's Opus");
    cast(&mut s, "Gray Ogre");
    spend_colorless(&mut s);
    settle(&mut s);
    let before = hand(&s, 1).len();
    let second = cast(&mut s, "Hill Giant");
    spend_colorless(&mut s);
    resolve_top(&mut s);
    assert_eq!(hand(&s, 1).len(), before + 1);
    assert_eq!(zone_of(&s, second), Some(ZoneType::Stack));
}

/// Scry, then reveal the new top: a land enters tapped, otherwise draw.
#[test]
fn thrasios_puts_a_revealed_land_onto_the_battlefield_tapped_else_draws() {
    for land in [true, false] {
        let mut s = five_color_unfunded_setup(&["Thrasios, Triton Hero", "Forest", "Gray Ogre"]);
        let thrasios = s.force_permanent_on_battlefield(0, "Thrasios, Triton Hero");
        clear_summoning_sickness(&mut s, thrasios);
        let top = pin_top(
            &mut s,
            &[if land { "Forest" } else { "Gray Ogre" }, "Forest"],
        );
        s.set_player_mana_pool(0, "4");
        s.game_mut().scenario_refresh_priority().unwrap();
        let cards = hand(&s, 0).len();
        activate(&mut s, thrasios, 0);
        resolve_top(&mut s);
        // Keep the card on top when asked about the scry.
        for _ in 0..4 {
            if s.action_space().kind == ActionSpaceKind::Priority {
                break;
            }
            choose(&mut s, |_| true);
        }
        settle(&mut s);
        if land {
            assert_eq!(zone_of(&s, top[0]), Some(ZoneType::Battlefield));
            assert_eq!(hand(&s, 0).len(), cards);
        } else {
            assert_eq!(zone_of(&s, top[0]), Some(ZoneType::Hand));
            assert_eq!(hand(&s, 0).len(), cards + 1);
        }
    }
}

/// Nobody receives priority between the scry and the reveal: the first
/// priority window after Thrasios's ability starts resolving already shows the
/// land on the battlefield, with only the scry choice offered before it.
#[test]
fn thrasios_resolves_without_a_priority_window_between_scry_and_reveal() {
    let mut s = five_color_unfunded_setup(&["Thrasios, Triton Hero", "Forest"]);
    let thrasios = s.force_permanent_on_battlefield(0, "Thrasios, Triton Hero");
    clear_summoning_sickness(&mut s, thrasios);
    let top = pin_top(&mut s, &["Forest", "Forest"]);
    s.set_player_mana_pool(0, "4");
    s.game_mut().scenario_refresh_priority().unwrap();
    activate(&mut s, thrasios, 0);
    resolve_top(&mut s);
    let mut windows = Vec::new();
    for _ in 0..4 {
        if s.action_space().kind == ActionSpaceKind::Priority {
            break;
        }
        windows.push(s.action_space().kind);
        choose(&mut s, |_| true);
    }
    assert_eq!(s.action_space().kind, ActionSpaceKind::Priority);
    assert!(!windows.contains(&ActionSpaceKind::Priority));
    assert_eq!(zone_of(&s, top[0]), Some(ZoneType::Battlefield));
    assert!(s.game().state.stack_objects.is_empty());
}

/// Entering and attacking each give a creature double strike and lifelink
/// until end of turn; the target may be Bruse himself.
#[test]
fn bruse_tarl_grants_double_strike_and_lifelink_on_entry() {
    let mut s = five_color_setup(&["Bruse Tarl, Boorish Herder", "Gray Ogre"]);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    cast(&mut s, "Bruse Tarl, Boorish Herder");
    spend_colorless(&mut s);
    pass_until(&mut s, ActionSpaceKind::ChooseTarget);
    choose(
        &mut s,
        |a| matches!(a, Action::ChooseTarget { target: managym::state::game_object::Target::Permanent(p), .. } if *p == ogre),
    );
    settle(&mut s);
    let k = keywords(&s, ogre);
    assert!(k.has(Keyword::DoubleStrike) && k.has(Keyword::Lifelink));
}

/// Attacking retargets the grant: the attack trigger may pick another creature.
#[test]
fn bruse_tarl_attack_trigger_grants_to_a_chosen_creature() {
    use crate::support::play::attack_with;
    use managym::{flow::turn::StepKind, state::game_object::Target};

    let mut s = five_color_setup(&["Bruse Tarl, Boorish Herder", "Gray Ogre"]);
    let bruse = s.force_permanent_on_battlefield(0, "Bruse Tarl, Boorish Herder");
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    clear_summoning_sickness(&mut s, bruse);
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    attack_with(&mut s, bruse);
    assert!(s.choose_target(Target::Permanent(ogre)));
    settle(&mut s);
    let k = keywords(&s, ogre);
    assert!(k.has(Keyword::DoubleStrike) && k.has(Keyword::Lifelink));
    assert!(!keywords(&s, bruse).has(Keyword::DoubleStrike));
}

/// The controller's own spells add no counter.
#[test]
fn ishai_ignores_its_controllers_own_spells() {
    let mut s = five_color_setup(&["Ishai, Ojutai Dragonspeaker", "Opt"]);
    let ishai = s.force_permanent_on_battlefield(0, "Ishai, Ojutai Dragonspeaker");
    cast(&mut s, "Opt");
    settle(&mut s);
    assert_eq!(counters(&s, ishai), 0);
}

/// Conqueror's Flail counts each color among your permanents once (colorless
/// is none), and updates as the permanents change.
#[test]
fn conquerors_flail_counts_colors_among_your_permanents() {
    use crate::support::play::activate;
    use managym::state::target::Target;
    let mut s = five_color_setup(&[
        "Conqueror's Flail",
        "Gray Ogre",
        "Llanowar Elves",
        "Hill Giant",
    ]);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let flail = s.force_permanent_on_battlefield(0, "Conqueror's Flail");
    s.set_player_mana_pool(0, "2");
    activate(&mut s, flail, 0);
    assert!(s.choose_target(Target::Permanent(ogre)));
    settle(&mut s);
    // Red Ogre alone: one color, +1/+1 (the colorless Flail adds none).
    assert_eq!(s.game().characteristics(ogre).power, 3);
    s.force_permanent_on_battlefield(0, "Hill Giant");
    assert_eq!(
        s.game().characteristics(ogre).power,
        3,
        "a second red permanent adds no color"
    );
    s.force_permanent_on_battlefield(0, "Llanowar Elves");
    assert_eq!(s.game().characteristics(ogre).power, 4);
    assert_eq!(s.game().characteristics(ogre).toughness, 4);
    // Only your permanents count.
    s.force_permanent_on_battlefield(1, "Llanowar Elves");
    assert_eq!(s.game().characteristics(ogre).power, 4);
}

/// Your opponents cannot cast spells during your turn only while the Flail
/// is attached to a creature.
#[test]
fn conquerors_flail_locks_opponent_casting_only_while_attached() {
    use crate::support::{game::force_new_card_in_hand, inspect::can_cast, play::activate};
    use managym::state::target::Target;
    let mut s = five_color_setup(&[
        "Conqueror's Flail",
        "Gray Ogre",
        "Hill Giant",
        "Hill Giant",
        "Lightning Bolt",
    ]);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let flail = s.force_permanent_on_battlefield(0, "Conqueror's Flail");
    let bolt = force_new_card_in_hand(&mut s, 1, "Lightning Bolt");
    // Give the opponent priority by casting a spell on our turn.
    cast(&mut s, "Hill Giant");
    spend_colorless(&mut s);
    s.pass_priority();
    assert!(can_cast(&s, bolt), "unattached Flail does not lock");
    settle(&mut s);
    s.set_player_mana_pool(0, "2");
    activate(&mut s, flail, 0);
    assert!(s.choose_target(Target::Permanent(ogre)));
    settle(&mut s);
    s.set_player_mana_pool(0, "20RRRR");
    cast(&mut s, "Hill Giant");
    spend_colorless(&mut s);
    s.pass_priority();
    assert!(
        !can_cast(&s, bolt),
        "attached Flail locks our opponent out of our turn"
    );
}

fn mark_damage(
    s: &mut crate::support::game::Scenario,
    id: managym::state::game_object::PermanentId,
    damage: i32,
) {
    s.game_mut().state.permanents[id].as_mut().unwrap().damage = damage;
}

/// When a color leaves the battlefield the Flail's bonus shrinks; damage
/// already marked on the equipped creature becomes lethal.
#[test]
fn conquerors_flail_losing_a_color_makes_marked_damage_lethal() {
    use managym::state::target::Target;
    let mut s = five_color_setup(&["Conqueror's Flail", "Gray Ogre", "Llanowar Elves"]);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let elves = s.force_permanent_on_battlefield(0, "Llanowar Elves");
    let flail = s.force_permanent_on_battlefield(0, "Conqueror's Flail");
    s.set_player_mana_pool(0, "2");
    activate(&mut s, flail, 0);
    assert!(s.choose_target(Target::Permanent(ogre)));
    settle(&mut s);
    assert_eq!(s.game().characteristics(ogre).toughness, 4);
    mark_damage(&mut s, ogre, 3);
    mark_damage(&mut s, elves, 1);
    s.pass_priority();
    s.pass_priority();
    assert!(s.game().state.permanents[elves].is_none(), "elves died");
    assert!(
        s.game().state.permanents[ogre].is_none(),
        "the Ogre falls to 3/3 with 3 damage marked and dies"
    );
}

/// Re-equipping moves the Flail on resolution, so it is attached to a
/// creature before, during and after and the opponents' lock never lapses.
#[test]
fn conquerors_flail_reequip_leaves_no_unattached_gap() {
    use crate::support::{game::force_new_card_in_hand, inspect::can_cast};
    use managym::state::target::Target;
    let mut s = five_color_setup(&[
        "Conqueror's Flail",
        "Gray Ogre",
        "Hill Giant",
        "Lightning Bolt",
    ]);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let giant = s.force_permanent_on_battlefield(0, "Hill Giant");
    let flail = s.force_permanent_on_battlefield(0, "Conqueror's Flail");
    let bolt = force_new_card_in_hand(&mut s, 1, "Lightning Bolt");
    s.set_player_mana_pool(0, "4");
    activate(&mut s, flail, 0);
    assert!(s.choose_target(Target::Permanent(ogre)));
    settle(&mut s);
    activate(&mut s, flail, 0);
    assert!(s.choose_target(Target::Permanent(giant)));
    s.pass_priority();
    assert!(
        !can_cast(&s, bolt),
        "with the second equip on the stack the Flail is still attached"
    );
    settle(&mut s);
    assert_eq!(s.game().characteristics(giant).power, 4);
    assert_eq!(s.game().characteristics(ogre).power, 2);
}

/// The bonus counts at most five colors; gold permanents count each of
/// their colors once while artifacts and lands add none.
#[test]
fn conquerors_flail_caps_at_five_colors_and_ignores_colorless() {
    use managym::state::target::Target;
    let mut s = five_color_setup(&[
        "Conqueror's Flail",
        "Gray Ogre",
        "Llanowar Elves",
        "Ishai, Ojutai Dragonspeaker",
        "Hungry Ghoul",
        "Sol Ring",
        "Savannah Lions",
    ]);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let flail = s.force_permanent_on_battlefield(0, "Conqueror's Flail");
    s.set_player_mana_pool(0, "2");
    activate(&mut s, flail, 0);
    assert!(s.choose_target(Target::Permanent(ogre)));
    settle(&mut s);
    s.force_permanent_on_battlefield(0, "Sol Ring");
    s.force_permanent_on_battlefield(0, "Forest");
    assert_eq!(s.game().characteristics(ogre).power, 3, "red only");
    s.force_permanent_on_battlefield(0, "Ishai, Ojutai Dragonspeaker");
    assert_eq!(
        s.game().characteristics(ogre).power,
        5,
        "red + white + blue"
    );
    s.force_permanent_on_battlefield(0, "Llanowar Elves");
    s.force_permanent_on_battlefield(0, "Hungry Ghoul");
    assert_eq!(s.game().characteristics(ogre).power, 7, "all five colors");
    s.force_permanent_on_battlefield(0, "Savannah Lions");
    assert_eq!(s.game().characteristics(ogre).power, 7, "no sixth color");
}

/// Vial Smasher the Fierce's controller (seat 1) with an opponent (seat 0)
/// who casts Gray Ogre, mana value 3, after `walkers` planeswalkers (each
/// at 4 loyalty) enter under that opponent.
fn vial_smasher_scenario(
    walkers: usize,
) -> (
    crate::support::game::Scenario,
    Vec<managym::state::game_object::PermanentId>,
) {
    use crate::support::game::set_counters;
    use managym::state::permanent::CounterKind;
    let mut s = five_color_setup(&[
        "Vial Smasher the Fierce",
        "Gray Ogre",
        "Hill Giant",
        "Ajani, Caller of the Pride",
        "Chandra, Torch of Defiance",
    ]);
    s.force_permanent_on_battlefield(1, "Vial Smasher the Fierce");
    let ids = (0..walkers)
        .map(|i| {
            let name = ["Ajani, Caller of the Pride", "Chandra, Torch of Defiance"][i];
            let id = s.force_permanent_on_battlefield(0, name);
            set_counters(&mut s, id, CounterKind::Loyalty, 4);
            id
        })
        .collect();
    (s, ids)
}

/// With no planeswalker the only recipient is the opponent: damage equal to
/// the spell's mana value arrives with no prompt, before the spell resolves.
#[test]
fn vial_smasher_hits_the_opponent_for_the_spells_mana_value() {
    let (mut s, _) = vial_smasher_scenario(0);
    let life = s.life(0);
    cast(&mut s, "Gray Ogre");
    spend_colorless(&mut s);
    settle(&mut s);
    assert_eq!(s.life(0), life - 3);
}

/// Only the opponent's first spell each turn triggers it.
#[test]
fn vial_smasher_ignores_the_second_spell() {
    let (mut s, _) = vial_smasher_scenario(0);
    let life = s.life(0);
    for name in ["Gray Ogre", "Hill Giant"] {
        cast(&mut s, name);
        spend_colorless(&mut s);
        settle(&mut s);
    }
    assert_eq!(s.life(0), life - 3);
}

/// With planeswalkers the controller chooses the player or one of them on
/// resolution; the unchosen recipients take nothing.
#[test]
fn vial_smasher_may_hit_a_planeswalker_instead() {
    use managym::state::permanent::CounterKind;
    let (mut s, walkers) = vial_smasher_scenario(2);
    let life = s.life(0);
    cast(&mut s, "Gray Ogre");
    spend_colorless(&mut s);
    resolve_top(&mut s);
    choose(&mut s, |a| matches!(a, Action::ChooseMode { mode: 1, .. }));
    let walker_object = s.game().permanent_object(walkers[1]).unwrap();
    choose(
        &mut s,
        |a| matches!(a, Action::SelectCard { object, .. } if *object == walker_object),
    );
    assert_eq!(s.life(0), life);
    assert_eq!(
        crate::support::inspect::counters_of(&s, walkers[0], CounterKind::Loyalty),
        4
    );
    assert_eq!(
        crate::support::inspect::counters_of(&s, walkers[1], CounterKind::Loyalty),
        1
    );
}

/// Choosing the player with planeswalkers around still reaches the player.
#[test]
fn vial_smasher_may_hit_the_player_despite_planeswalkers() {
    use managym::state::permanent::CounterKind;
    let (mut s, walkers) = vial_smasher_scenario(1);
    let life = s.life(0);
    cast(&mut s, "Gray Ogre");
    spend_colorless(&mut s);
    resolve_top(&mut s);
    choose(&mut s, |a| matches!(a, Action::ChooseMode { mode: 0, .. }));
    assert_eq!(s.life(0), life - 3);
    assert_eq!(
        crate::support::inspect::counters_of(&s, walkers[0], CounterKind::Loyalty),
        4
    );
}

/// Vial Smasher must already be on the battlefield when the spell is cast: a
/// spell cast before it entered deals nothing, and the next one is no longer
/// the turn's first.
#[test]
fn vial_smasher_must_be_on_the_battlefield_when_the_spell_is_cast() {
    let mut s = five_color_setup(&["Vial Smasher the Fierce", "Gray Ogre", "Hill Giant"]);
    let life = s.life(0);
    cast(&mut s, "Gray Ogre");
    spend_colorless(&mut s);
    settle(&mut s);
    s.force_permanent_on_battlefield(1, "Vial Smasher the Fierce");
    cast(&mut s, "Hill Giant");
    spend_colorless(&mut s);
    settle(&mut s);
    assert_eq!(s.life(0), life);
}

/// Vial Smasher's trigger resolves while the spell that caused it is still
/// on the stack.
#[test]
fn vial_smasher_trigger_resolves_before_the_spell() {
    let (mut s, _) = vial_smasher_scenario(0);
    let life = s.life(0);
    let ogre = cast(&mut s, "Gray Ogre");
    spend_colorless(&mut s);
    resolve_top(&mut s);
    choose(&mut s, |a| matches!(a, Action::ChooseMode { mode: 0, .. }));
    assert_eq!(s.life(0), life - 3);
    assert_eq!(zone_of(&s, ogre), Some(ZoneType::Stack));
}

/// The trigger is not limited to the opponent's own turn: an opponent's
/// first spell cast during Vial Smasher's controller's turn still triggers it.
#[test]
fn vial_smasher_triggers_on_a_spell_cast_during_its_controllers_turn() {
    use crate::support::game::force_new_card_in_hand;
    use managym::state::target::Target;
    let mut s = five_color_setup(&["Vial Smasher the Fierce", "Hill Giant", "Lightning Bolt"]);
    s.force_permanent_on_battlefield(0, "Vial Smasher the Fierce");
    let bolt = force_new_card_in_hand(&mut s, 1, "Lightning Bolt");
    let (life, life0) = (s.life(1), s.life(0));
    cast(&mut s, "Hill Giant");
    spend_colorless(&mut s);
    s.pass_priority();
    let i = s
        .action_space()
        .actions
        .iter()
        .position(|a| matches!(a, Action::CastSpell { object, .. } if *object == bolt))
        .expect("seat 1 may respond with Lightning Bolt on seat 0's turn");
    s.step_action(i);
    assert!(s.choose_target(Target::Player(managym::state::game_object::PlayerId(0))));
    spend_colorless(&mut s);
    settle(&mut s);
    assert_eq!(s.life(1), life - 1, "Smasher deals the Bolt's mana value");
    assert_eq!(s.life(0), life0 - 3, "the Bolt resolved too");
}

/// Tymna's second-main trigger offers no payment when no opponent was dealt
/// combat damage this turn.
#[test]
fn tymna_offers_no_payment_without_combat_damage() {
    use crate::support::{game::five_color_setup, play::settle};
    use managym::agent::action::ActionSpaceKind;
    use managym::state::game_object::PlayerId;
    let mut s = five_color_setup(&["Tymna the Weaver"]);
    s.force_permanent_on_battlefield(0, "Tymna the Weaver");
    let life = s.life(0);
    s.advance_to_active_step(0, managym::flow::turn::StepKind::PostcombatMain);
    settle(&mut s);
    assert_ne!(s.action_space().kind, ActionSpaceKind::PayOrNot);
    assert_eq!(s.life(0), life);
    let _ = PlayerId(0);
}

/// Tymna's trigger pays 1 life per opponent dealt combat damage this turn and
/// draws that many cards.
#[test]
fn tymna_pays_life_to_draw_after_combat_damage() {
    use crate::support::{
        game::{clear_summoning_sickness, five_color_setup},
        inspect::hand,
        play::{attack_with, choose, settle},
    };
    use managym::agent::action::{Action, ActionSpaceKind};
    let mut s = five_color_setup(&["Tymna the Weaver", "Gray Ogre"]);
    s.force_permanent_on_battlefield(0, "Tymna the Weaver");
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    clear_summoning_sickness(&mut s, ogre);
    s.advance_to_active_step(0, managym::flow::turn::StepKind::DeclareAttackers);
    attack_with(&mut s, ogre);
    s.advance_to_active_step(0, managym::flow::turn::StepKind::PostcombatMain);
    assert!(s.life(1) < 20, "the opponent was dealt combat damage");
    let life = s.life(0);
    let cards = hand(&s, 0).len();
    for _ in 0..3 {
        if s.action_space().kind == ActionSpaceKind::PayOrNot {
            break;
        }
        s.pass_priority();
    }
    assert_eq!(s.action_space().kind, ActionSpaceKind::PayOrNot);
    choose(&mut s, |a| matches!(a, Action::PayCost { .. }));
    settle(&mut s);
    assert_eq!(s.life(0), life - 1);
    assert_eq!(hand(&s, 0).len(), cards + 1);
}

/// An additional main phase after an additional combat is a second
/// postcombat main phase, so Tymna's beginning-of-main trigger offers payment
/// in each of them.
#[test]
fn tymna_triggers_in_an_additional_main_phase_after_an_additional_combat() {
    use crate::support::{
        game::{clear_summoning_sickness, five_color_setup},
        play::{attack_with, pay_rest},
    };
    use managym::flow::turn::StepKind;
    let mut s = five_color_setup(&["Tymna the Weaver", "Gray Ogre", "Waves of Aggression"]);
    s.force_permanent_on_battlefield(0, "Tymna the Weaver");
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    clear_summoning_sickness(&mut s, ogre);
    cast(&mut s, "Waves of Aggression");
    pay_rest(&mut s);
    settle(&mut s);
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    attack_with(&mut s, ogre);
    let mut windows = 0;
    for _ in 0..80 {
        if s.active_player() != 0 || s.game().is_game_over() {
            break;
        }
        if s.action_space().kind == ActionSpaceKind::PayOrNot {
            windows += 1;
            choose(&mut s, |a| matches!(a, Action::Decline { .. }));
        } else {
            s.pass_priority();
        }
    }
    assert_eq!(windows, 2);
}
