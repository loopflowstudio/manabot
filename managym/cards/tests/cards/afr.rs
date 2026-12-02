//! Tests for cards filed in `src/afr.rs`, in card order.

use crate::support::game::move_card;
use crate::support::inspect::zone_of;
use crate::support::{
    game::{five_color_setup, ready},
    inspect::{can_cast, library_card, permanent_named},
    play::{
        activate_first, activate_named, cast, choose, enter_and_settle, play_and_settle,
        select_card, settle, spend_colorless,
    },
};
use managym::{
    agent::action::Action,
    state::{
        game_object::{PlayerId, Target},
        zone::ZoneType,
    },
};

#[test]
fn dispute_sacrifices_before_responses_draws_two_and_makes_live_treasure() {
    let mut s = five_color_setup(&["Deadly Dispute", "Unlucky Cabbage Merchant"]);
    s.allow_priority_floats();
    play_and_settle(&mut s, "Unlucky Cabbage Merchant");
    let food = permanent_named(&s, "Food Token");
    let food_card = s.game().state.permanents[food].as_ref().unwrap().object;
    cast(&mut s, "Deadly Dispute");
    // Measured with Dispute already on the stack (CR 601.2a).
    let hand = s.game().state.zones.size(ZoneType::Hand, PlayerId(0));
    select_card(&mut s, food_card);
    spend_colorless(&mut s);
    assert_ne!(zone_of(&s, food_card), Some(ZoneType::Battlefield));
    settle(&mut s);
    assert_eq!(
        s.game().state.zones.size(ZoneType::Hand, PlayerId(0)),
        hand + 2
    );
    let treasure = permanent_named(&s, "Treasure Token");
    let stack = s.game().state.stack_objects.len();
    activate_first(&mut s, treasure);
    assert_eq!(s.game().state.stack_objects.len(), stack);
    choose(&mut s, |a| matches!(a, Action::ChooseMode { mode: 4, .. }));
    assert!(s
        .battlefield_permanents_named(0, "Treasure Token")
        .is_empty());
}

#[test]
fn selected_sacrifice_cannot_also_fund_the_announced_spell() {
    for mode in 0..3 {
        let mut s = five_color_setup(&[
            "Deadly Dispute",
            "Tireless Provisioner",
            "Callous Inspector",
        ]);
        if mode == 2 {
            enter_and_settle(&mut s, "Callous Inspector");
        }
        s.game_mut().create_token("token.treasure", PlayerId(0));
        let treasure = permanent_named(&s, "Treasure Token");
        let treasure_card = s.game().state.permanents[treasure].as_ref().unwrap().object;
        s.set_player_mana_pool(0, if mode == 1 { "BB" } else { "B" });
        let dispute = library_card(&s, 0, "Deadly Dispute");
        let dispute = move_card(&mut s, dispute, ZoneType::Hand);
        s.game_mut().scenario_refresh_priority().unwrap();
        assert_eq!(
            can_cast(&s, dispute),
            mode > 0,
            "one Treasure cannot be both mana and sacrifice"
        );
        if mode == 0 {
            continue;
        }
        choose(
            &mut s,
            |a| matches!(a, Action::CastSpell { object, .. } if *object == dispute),
        );
        let offers_treasure = |s: &crate::support::game::Scenario| {
            s.action_space()
                .actions
                .iter()
                .any(|a| matches!(a, Action::SelectCard { object, .. } if *object == treasure_card))
        };
        if mode == 1 {
            // The pool pays the mana, so the window holds nothing and the
            // Treasure is the sacrifice chosen after it.
            crate::support::play::close_mana_window(&mut s);
            assert!(offers_treasure(&s));
            choose(
                &mut s,
                |a| matches!(a, Action::SelectCard { object, .. } if *object == treasure_card),
            );
        } else {
            // The window comes first (CR 601.2g): the Treasure makes the
            // {1}; the Inspector is then the only sacrifice left.
            activate_named(&mut s, "Treasure Token", 0);
            choose(&mut s, |a| matches!(a, Action::ChooseMode { mode: 1, .. }));
            assert!(!offers_treasure(&s));
            let inspector = permanent_named(&s, "Callous Inspector");
            let inspector_card = s.game().state.permanents[inspector]
                .as_ref()
                .unwrap()
                .object;
            choose(
                &mut s,
                |a| matches!(a, Action::SelectCard { object, .. } if *object == inspector_card),
            );
        }
        assert!(s.game().state.permanents[treasure].is_none());
        assert_eq!(zone_of(&s, dispute), Some(ZoneType::Stack));
        assert_eq!(s.game().state.players[0].mana_pool.total(), 0);
    }
}

/// Either of two Treasures can make the {1} while the other is kept for the
/// sacrifice (CR 601.2g-h): the window offers both, and whichever made the
/// mana, the other is what is left to sacrifice. A +1/+1 counter keeps the
/// two from being interchangeable.
#[test]
fn either_treasure_can_make_the_mana_while_the_other_is_kept() {
    for marked_first in [false, true] {
        let mut s = five_color_setup(&["Deadly Dispute"]);
        let plain = s
            .game_mut()
            .create_token("token.treasure", PlayerId(0))
            .unwrap();
        let marked = s
            .game_mut()
            .create_token("token.treasure", PlayerId(0))
            .unwrap();
        s.game_mut().state.permanents[marked]
            .as_mut()
            .unwrap()
            .counters
            .change(managym::state::permanent::CounterKind::PlusOnePlusOne, 1);
        let object = |s: &crate::support::game::Scenario,
                      id: managym::state::game_object::PermanentId| {
            s.game().state.permanents[id].as_ref().unwrap().object
        };
        let (plain_card, marked_card) = (object(&s, plain), object(&s, marked));
        s.set_player_mana_pool(0, "B");
        let dispute = library_card(&s, 0, "Deadly Dispute");
        let dispute = move_card(&mut s, dispute, ZoneType::Hand);
        s.game_mut().scenario_refresh_priority().unwrap();
        choose(
            &mut s,
            |a| matches!(a, Action::CastSpell { object, .. } if *object == dispute),
        );
        let activates = |s: &crate::support::game::Scenario, treasure| {
            s.action_space().actions.iter().any(|a| {
                matches!(a, Action::ActivateAbility { permanent, .. } if *permanent == treasure)
            })
        };
        assert!(activates(&s, plain) && activates(&s, marked));
        let (used, kept, kept_card) = if marked_first {
            (marked, plain, plain_card)
        } else {
            (plain, marked, marked_card)
        };
        choose(
            &mut s,
            |a| matches!(a, Action::ActivateAbility { permanent, .. } if *permanent == used),
        );
        choose(&mut s, |a| matches!(a, Action::ChooseMode { mode: 1, .. }));
        assert!(s.game().state.permanents[used].is_none());
        assert!(!activates(&s, kept));
        let sacrifices: Vec<_> = s
            .action_space()
            .actions
            .iter()
            .filter_map(|a| match a {
                Action::SelectCard { object, .. } => Some(*object),
                _ => None,
            })
            .collect();
        assert_eq!(sacrifices, vec![kept_card]);
        choose(
            &mut s,
            |a| matches!(a, Action::SelectCard { object, .. } if *object == kept_card),
        );
        assert!(s.game().state.permanents[kept].is_none());
        assert_eq!(zone_of(&s, dispute), Some(ZoneType::Stack));
        assert_eq!(s.game().state.players[0].mana_pool.total(), 0);
    }
}

#[test]
fn a_mana_tap_can_precede_a_distinct_sacrifice_cost() {
    for pool in ["0", "B"] {
        let mut s = five_color_setup(&["Deadly Dispute", "Llanowar Elves"]);
        let elves_card = enter_and_settle(&mut s, "Llanowar Elves");
        ready(&mut s, "Llanowar Elves");
        let elves = permanent_named(&s, "Llanowar Elves");
        s.set_player_mana_pool(0, pool);
        let dispute = library_card(&s, 0, "Deadly Dispute");
        let dispute = move_card(&mut s, dispute, ZoneType::Hand);
        s.game_mut().scenario_refresh_priority().unwrap();
        assert_eq!(can_cast(&s, dispute), pool == "B");
        if pool == "B" {
            choose(
                &mut s,
                |a| matches!(a, Action::CastSpell { object, .. } if *object == dispute),
            );
            choose(
                &mut s,
                |a| matches!(a, Action::SelectCard { object, .. } if *object == elves_card),
            );
            // Tap and sacrifice are different costs: G plus pooled B pays 1B,
            // then the still-present tapped creature pays the sacrifice.
            assert!(s.game().state.permanents[elves].is_none());
            assert_eq!(zone_of(&s, elves_card), Some(ZoneType::Graveyard));
            assert_eq!(zone_of(&s, dispute), Some(ZoneType::Stack));
            assert_eq!(s.game().state.players[0].mana_pool.total(), 0);
        }
    }
}

#[test]
fn removal_respects_mana_value_and_excluded_creature_types() {
    for name in ["Power Word Kill", "Epic Downfall"] {
        let mut s = five_color_setup(&[name, "Eyetwitch", "Gnarled Professor"]);
        let small = s.force_permanent_on_battlefield(1, "Eyetwitch");
        let big = s.force_permanent_on_battlefield(1, "Gnarled Professor");
        if name == "Power Word Kill" {
            let object = s.game().state.permanents[small].as_ref().unwrap().object;
            s.game_mut().state[object].subtypes.push("Dragon".into());
        }
        cast(&mut s, name);
        assert!(!s.action_space().actions.iter().any(|action| matches!(
        action,
        Action::ChooseTarget { target: managym::state::target::Target::Permanent(id), .. } if *id == small
    )));
        let target_card = s.game().state.permanents[big].as_ref().unwrap().object;
        assert!(s.choose_target(Target::Permanent(big)));
        settle(&mut s);
        assert_eq!(
            zone_of(&s, target_card),
            Some(if name == "Epic Downfall" {
                ZoneType::Exile
            } else {
                ZoneType::Graveyard
            })
        );
    }
}

#[test]
fn foundations_5f_vampire_spawn() {
    use crate::support::game::five_color_setup;
    use crate::support::play::enter_and_settle;
    let mut s = five_color_setup(&["Vampire Spawn"]);
    enter_and_settle(&mut s, "Vampire Spawn");
    assert_eq!((s.life(0), s.life(1)), (22, 18));
}

#[test]
fn cr_111_4_minsc_names_the_hamster_boo() {
    use crate::support::{
        inspect::{card_of, offered_targets},
        play::{activate, choose_mode},
    };
    use managym::state::{
        card::Keyword,
        game_object::{ObjectKind, Target},
        mana::{Color, Colors},
    };

    let mut s = five_color_setup(&["Minsc, Beloved Ranger", "Gray Ogre"]);
    cast(&mut s, "Minsc, Beloved Ranger");
    settle(&mut s);
    let minsc = permanent_named(&s, "Minsc, Beloved Ranger");
    let boo = permanent_named(&s, "Boo");
    let original = s.game().characteristics(boo);
    assert_eq!(s.game().state[card_of(&s, boo)].kind(), ObjectKind::Token);
    assert_eq!(original.name, "Boo");
    assert_eq!(original.subtypes, ["Hamster"]);
    assert_eq!(original.pt(), (1, 1));
    assert_eq!(original.colors, Colors::from_iter([Color::Red]));
    assert!(original.is_legendary);
    assert!(original.keywords.has(Keyword::Trample));
    assert!(original.keywords.has(Keyword::Haste));

    let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
    activate(&mut s, minsc, 0);
    choose_mode(&mut s, 3);
    assert!(!offered_targets(&s).contains(&Target::Permanent(ogre)));
    assert!(s.choose_target(Target::Permanent(boo)));
    spend_colorless(&mut s);
    settle(&mut s);
    let changed = s.game().characteristics(boo);
    assert_eq!(changed.name, "Boo");
    assert!(changed.creature_types.contains("Hamster"));
    assert!(changed.creature_types.contains("Giant"));
    assert_eq!(changed.pt(), (3, 3));
}
