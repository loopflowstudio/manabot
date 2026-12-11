//! Commander 2020 card behavior.
use crate::support::game::{five_color_setup, move_card, set_counters, Scenario};
use crate::support::inspect::{counters_of, has_action, mode_labels, offered_targets, permanent};
use crate::support::play::{activate, choose_mode, offers_ability, resolve_top};
use managym::agent::action::{Action, ActionSpaceKind};
use managym::flow::turn::StepKind;
use managym::state::{
    game_object::{PermanentId, Target},
    permanent::CounterKind,
    zone::ZoneType,
};

fn counter_count(s: &Scenario, id: PermanentId, kind: CounterKind) -> i32 {
    counters_of(s, id, kind)
}

/// Nesting Grounds, a countered Gray Ogre to take from, and an opponent's
/// Llanowar Elves to give to.
fn board() -> (Scenario, PermanentId, PermanentId, PermanentId) {
    let mut s = five_color_setup(&["Nesting Grounds", "Gray Ogre", "Llanowar Elves"]);
    let grounds = s.force_permanent_on_battlefield(0, "Nesting Grounds");
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let elves = s.force_permanent_on_battlefield(1, "Llanowar Elves");
    set_counters(&mut s, ogre, CounterKind::PlusOnePlusOne, 2);
    s.set_player_mana_pool(0, "1");
    s.game_mut().scenario_refresh_priority().unwrap();
    (s, grounds, ogre, elves)
}

/// Activate the counter move and name its two targets.
fn move_counter(s: &mut Scenario, grounds: PermanentId, from: PermanentId, to: PermanentId) {
    activate(s, grounds, 0);
    for target in [from, to] {
        if s.action_space().kind == ActionSpaceKind::ChooseTarget {
            assert!(s.choose_target(Target::Permanent(target)));
        }
    }
}

#[test]
fn nesting_grounds_moves_the_only_kind_onto_an_opponents_permanent() {
    let (mut s, grounds, ogre, elves) = board();
    move_counter(&mut s, grounds, ogre, elves);
    resolve_top(&mut s);
    assert_eq!(s.action_space().kind, ActionSpaceKind::Priority);
    assert_eq!(counter_count(&s, ogre, CounterKind::PlusOnePlusOne), 1);
    assert_eq!(counter_count(&s, elves, CounterKind::PlusOnePlusOne), 1);
}

/// Oracle ruling (2020-04-17): both permanents are chosen on activation and
/// the kind of counter as the ability resolves.
#[test]
fn nesting_grounds_chooses_the_kind_as_it_resolves() {
    let (mut s, grounds, ogre, elves) = board();
    move_counter(&mut s, grounds, ogre, elves);
    // A kind that arrives after activation is offered.
    set_counters(&mut s, ogre, CounterKind::Stun, 1);
    resolve_top(&mut s);
    let labels = mode_labels(&s);
    assert_eq!(labels.len(), 2, "{labels:?}");
    let stun = labels.iter().position(|l| l.contains("stun")).unwrap();
    choose_mode(&mut s, stun);
    assert_eq!(counter_count(&s, elves, CounterKind::Stun), 1);
    assert_eq!(counter_count(&s, ogre, CounterKind::Stun), 0);
    assert_eq!(counter_count(&s, ogre, CounterKind::PlusOnePlusOne), 2);
}

/// Oracle ruling (2020-04-17): if either target is illegal as the ability
/// resolves, no counter is removed or put.
#[test]
fn nesting_grounds_moves_nothing_when_either_target_is_illegal() {
    for bounce_source in [true, false] {
        let (mut s, grounds, ogre, elves) = board();
        set_counters(&mut s, elves, CounterKind::PlusOnePlusOne, 1);
        move_counter(&mut s, grounds, ogre, elves);
        let (gone, stays, had) = if bounce_source {
            (ogre, elves, 1)
        } else {
            (elves, ogre, 2)
        };
        let card = crate::support::inspect::card_of(&s, gone);
        move_card(&mut s, card, ZoneType::Hand);
        resolve_top(&mut s);
        assert_eq!(counter_count(&s, stays, CounterKind::PlusOnePlusOne), had);
    }
}

/// Oracle ruling (2020-04-17): the two permanents need not share a type; a
/// +1/+1 counter sits on a land without effect.
#[test]
fn nesting_grounds_puts_counters_on_a_permanent_that_cannot_use_them() {
    let (mut s, grounds, ogre, _) = board();
    let forest = s.force_permanent_on_battlefield(0, "Forest");
    move_counter(&mut s, grounds, ogre, forest);
    resolve_top(&mut s);
    assert_eq!(counter_count(&s, forest, CounterKind::PlusOnePlusOne), 1);
    assert!(permanent(&s, forest).damage == 0);
}

/// Oracle ruling (2020-04-17): moving a counter removes it from one permanent
/// and puts it on the other, so abilities about putting counters apply.
#[test]
fn nesting_grounds_move_is_replaced_like_any_counter_placement() {
    let mut s = five_color_setup(&["Nesting Grounds", "Gray Ogre", "Doubling Season"]);
    let grounds = s.force_permanent_on_battlefield(0, "Nesting Grounds");
    let from = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let to = s.force_permanent_on_battlefield(0, "Gray Ogre");
    s.force_permanent_on_battlefield(0, "Doubling Season");
    set_counters(&mut s, from, CounterKind::PlusOnePlusOne, 1);
    s.set_player_mana_pool(0, "1");
    s.game_mut().scenario_refresh_priority().unwrap();
    move_counter(&mut s, grounds, from, to);
    resolve_top(&mut s);
    assert_eq!(counter_count(&s, from, CounterKind::PlusOnePlusOne), 0);
    assert_eq!(counter_count(&s, to, CounterKind::PlusOnePlusOne), 2);
}

#[test]
fn nesting_grounds_without_counters_does_nothing_and_needs_two_permanents() {
    let (mut s, grounds, ogre, elves) = board();
    set_counters(&mut s, ogre, CounterKind::PlusOnePlusOne, 0);
    activate(&mut s, grounds, 0);
    assert!(s.choose_target(Target::Permanent(ogre)));
    assert!(!offered_targets(&s).contains(&Target::Permanent(ogre)));
    assert!(s.choose_target(Target::Permanent(elves)));
    resolve_top(&mut s);
    assert_eq!(s.action_space().kind, ActionSpaceKind::Priority);
    assert_eq!(counter_count(&s, elves, CounterKind::PlusOnePlusOne), 0);
}

#[test]
fn nesting_grounds_activates_only_as_a_sorcery() {
    let (mut s, grounds, _, _) = board();
    assert!(offers_ability(&mut s, grounds, 0));
    s.advance_to_active_step(1, StepKind::Upkeep);
    s.pass_priority();
    s.set_player_mana_pool(0, "1");
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(!has_action(&s, |a| matches!(
        a,
        Action::ActivateAbility { permanent, .. } if *permanent == grounds
    )));
}
