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
    let hand = s.game().state.zones.size(ZoneType::Hand, PlayerId(0));
    select_card(&mut s, food_card);
    spend_colorless(&mut s);
    assert_ne!(zone_of(&s, food_card), Some(ZoneType::Battlefield));
    settle(&mut s);
    // Deadly Dispute left the hand as it was announced (CR 601.2a).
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
fn deadly_dispute_additional_sacrifice_uses_delve_from_teval() {
    use crate::support::{
        game::{five_color_unfunded_setup, force_new_card_in_hand, move_from_library},
        inspect::{card_of, now, offered_cards, top_spell},
        play::cast_card,
    };
    use managym::state::payment::{How, Toward};
    let mut s = five_color_unfunded_setup(&[
        "Deadly Dispute",
        "Teval, Arbiter of Virtue",
        "Gray Ogre",
        "Hill Giant",
    ]);
    s.force_permanent_on_battlefield(0, "Teval, Arbiter of Virtue");
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let ogre = card_of(&s, ogre);
    s.force_permanent_on_battlefield(0, "Swamp");
    let dispute = force_new_card_in_hand(&mut s, 0, "Deadly Dispute");
    let giant = move_from_library(&mut s, 0, "Hill Giant", ZoneType::Graveyard);
    cast_card(&mut s, dispute);
    select_card(&mut s, ogre);
    // The Ogre the cost sacrifices can be delved too (CR 601.2h).
    assert_eq!(offered_cards(&s), [giant, ogre]);
    select_card(&mut s, giant);
    let spell = top_spell(&s);
    assert_eq!(spell.spent.total(), 1);
    assert_eq!(
        spell
            .spent
            .contributed(How::Exiled, Toward::Delve)
            .collect::<Vec<_>>(),
        [now(&s, giant)]
    );
    assert_eq!(zone_of(&s, ogre), Some(ZoneType::Graveyard));
}

/// With an empty graveyard, Deadly Dispute ({1}{B}, sacrifice an artifact
/// or creature) under Teval delves the creature its own cost sacrifices: the
/// costs are paid in any order once mana abilities are done (CR 601.2g-h,
/// 702.66a). Picking the Ogre for delve sacrifices it first.
#[test]
fn deadly_dispute_delves_the_creature_it_sacrifices() {
    use crate::support::{
        game::{five_color_unfunded_setup, force_new_card_in_hand},
        inspect::{card_of, now, offered_cards, top_spell},
        play::{cast_card, castable},
    };
    use managym::state::payment::{How, Toward};
    let mut s =
        five_color_unfunded_setup(&["Deadly Dispute", "Teval, Arbiter of Virtue", "Gray Ogre"]);
    s.force_permanent_on_battlefield(0, "Teval, Arbiter of Virtue");
    s.force_permanent_on_battlefield(0, "Swamp");
    let dispute = force_new_card_in_hand(&mut s, 0, "Deadly Dispute");
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let ogre = card_of(&s, ogre);
    assert!(castable(&mut s, dispute));
    cast_card(&mut s, dispute);
    select_card(&mut s, ogre);
    // Chosen, not yet sacrificed: mana abilities come first (CR 601.2g).
    assert_eq!(zone_of(&s, ogre), Some(ZoneType::Battlefield));
    assert_eq!(offered_cards(&s), [ogre]);
    select_card(&mut s, ogre);
    let spell = top_spell(&s);
    assert_eq!(spell.spent.total(), 1);
    assert_eq!(
        spell
            .spent
            .contributed(How::Exiled, Toward::Delve)
            .collect::<Vec<_>>(),
        [now(&s, ogre)]
    );
    assert_eq!(zone_of(&s, ogre), Some(ZoneType::Exile));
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
        let offers_treasure =
            s.action_space().actions.iter().any(
                |a| matches!(a, Action::SelectCard { object, .. } if *object == treasure_card),
            );
        assert_eq!(offers_treasure, mode == 1);
        if mode == 1 {
            choose(
                &mut s,
                |a| matches!(a, Action::SelectCard { object, .. } if *object == treasure_card),
            );
        } else {
            let inspector = permanent_named(&s, "Callous Inspector");
            let inspector_card = s.game().state.permanents[inspector]
                .as_ref()
                .unwrap()
                .object;
            choose(
                &mut s,
                |a| matches!(a, Action::SelectCard { object, .. } if *object == inspector_card),
            );
            activate_named(&mut s, "Treasure Token", 0);
            choose(&mut s, |a| matches!(a, Action::ChooseMode { mode: 1, .. }));
        }
        assert!(s.game().state.permanents[treasure].is_none());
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

/// A changeling has every creature type, Angel, Demon and Dragon included,
/// so it is never a legal Power Word Kill target.
#[test]
fn power_word_kill_cannot_target_a_changeling() {
    use crate::support::{game::move_to_hand, play::castable};
    let mut s = five_color_setup(&["Power Word Kill", "Taurean Mauler", "Gray Ogre"]);
    s.force_permanent_on_battlefield(1, "Taurean Mauler");
    let kill = move_to_hand(&mut s, "Power Word Kill");
    assert!(!castable(&mut s, kill));
    s.force_permanent_on_battlefield(1, "Gray Ogre");
    assert!(castable(&mut s, kill));
}

#[test]
fn minsc_sets_new_base_power_below_pumps_and_counters() {
    use crate::support::{
        game::{five_color_unfunded_setup, set_counters, until_end_of_turn},
        play::{activate, choose_mode, pay_rest, settle},
    };
    use managym::state::{effect::Modification, game_object::Target, permanent::CounterKind};

    let mut s = five_color_unfunded_setup(&["Minsc, Beloved Ranger", "Gray Ogre"]);
    let minsc = s.force_permanent_on_battlefield(0, "Minsc, Beloved Ranger");
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    until_end_of_turn(
        &mut s,
        ogre,
        Modification::SetBasePt {
            power: Some(7),
            toughness: Some(7),
        },
    );
    until_end_of_turn(&mut s, ogre, Modification::pump(2, 3));
    set_counters(&mut s, ogre, CounterKind::PlusOnePlusOne, 1);
    assert_eq!(s.game().characteristics(ogre).pt(), (10, 11));
    s.set_player_mana_pool(0, "4");
    activate(&mut s, minsc, 0);
    choose_mode(&mut s, 4);
    assert!(s.choose_target(Target::Permanent(ogre)));
    pay_rest(&mut s);
    settle(&mut s);
    assert_eq!(s.game().characteristics(ogre).pt(), (7, 8));
}

#[test]
fn teleportation_circle_blinks_a_target_at_your_end_step_or_nothing() {
    use crate::support::{
        game::set_counters,
        inspect::{counters_of, now, permanent},
    };
    use managym::{
        agent::action::ActionSpaceKind, flow::turn::StepKind, state::permanent::CounterKind,
    };
    for decline in [false, true] {
        let mut s = five_color_setup(&["Teleportation Circle", "Gray Ogre", "Plains"]);
        s.force_permanent_on_battlefield(0, "Teleportation Circle");
        let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
        set_counters(&mut s, ogre, CounterKind::PlusOnePlusOne, 1);
        let before = s.game().state.permanents[ogre].as_ref().unwrap().object;
        // Lands are neither artifacts nor creatures.
        s.force_permanent_on_battlefield(0, "Plains");
        s.advance_to_step(StepKind::End);
        assert_eq!(s.action_space().kind, ActionSpaceKind::ChooseTarget);
        if decline {
            choose(&mut s, |a| matches!(a, Action::Decline { .. }));
            settle(&mut s);
            assert_eq!(now(&s, before), before, "up to one: no target, no blink");
            assert_eq!(counters_of(&s, ogre, CounterKind::PlusOnePlusOne), 1);
        } else {
            assert!(s.choose_target(Target::Permanent(ogre)));
            settle(&mut s);
            let returned = now(&s, before);
            assert_ne!(returned, before, "exiled and returned as a new object");
            let id = s.game().state.permanent_of(returned).unwrap();
            assert_eq!(permanent(&s, id).controller, PlayerId(0));
            assert_eq!(counters_of(&s, id, CounterKind::PlusOnePlusOne), 0);
        }
    }
}
