//! Tests for cards filed in `src/zen.rs`, in card order.

use crate::support::game::move_card;
use crate::support::{
    game::five_color_setup,
    inspect::{card_of, counters, library_card, permanent_named},
    play::{activate_first, choose, play_and_settle, settle, spend_colorless},
};
use managym::{
    agent::action::{Action, ActionSpaceKind},
    state::{
        game_object::{ObjectId, PlayerId},
        zone::ZoneType,
    },
};

#[test]
fn lotus_cobra_landfall_gives_opponent_priority_before_producing_mana() {
    use crate::support::{
        game::five_color_unfunded_setup,
        play::{choose_mode, play_land},
    };
    use managym::state::{
        mana::{Color, Mana},
        stack_object::StackObject,
    };

    let mut s = five_color_unfunded_setup(&["Lotus Cobra"]);
    s.force_permanent_on_battlefield(0, "Lotus Cobra");
    play_land(&mut s, "Forest");
    assert!(matches!(
        s.game().state.stack_objects.as_slice(),
        [StackObject::TriggeredAbility(_)]
    ));
    s.pass_priority();
    assert_eq!(s.action_space().kind, ActionSpaceKind::Priority);
    assert_eq!(s.action_space().player, Some(PlayerId(1)));
    assert_eq!(s.game().state.players[0].mana_pool.total(), 0);
    s.pass_priority();
    choose_mode(&mut s, Color::Blue as usize);
    assert_eq!(s.game().state.players[0].mana_pool, Mana::parse("U"));
    assert!(s.game().state.stack_objects.is_empty());
}

#[test]
fn landfall_creates_resources_and_counters() {
    let mut s = five_color_setup(&[
        "Sazh's Chocobo",
        "Tireless Tracker",
        "Lotus Cobra",
        "Tireless Provisioner",
    ]);
    for name in [
        "Sazh's Chocobo",
        "Tireless Tracker",
        "Lotus Cobra",
        "Tireless Provisioner",
    ] {
        play_and_settle(&mut s, name);
    }
    // The Cobra's color and Provisioner's token are separate resolution choices.
    let land = library_card(&s, 0, "Forest");
    move_card(&mut s, land, ZoneType::Battlefield);
    s.game_mut().scenario_refresh_priority().unwrap();
    s.pass_priority();
    for _ in 0..20 {
        if s.action_space().kind == ActionSpaceKind::Modal {
            choose(&mut s, |a| matches!(a, Action::ChooseMode { mode: 0, .. }));
        } else if s.action_space().kind == ActionSpaceKind::OrderTriggers {
            s.step_action(0);
        } else if s.game().state.stack_objects.is_empty()
            && s.action_space().kind == ActionSpaceKind::Priority
        {
            break;
        } else {
            s.pass_priority();
        }
    }
    assert_eq!(counters(&s, permanent_named(&s, "Sazh's Chocobo")), 1);
    assert_eq!(s.battlefield_permanents_named(0, "Clue Token").len(), 1);
    assert_eq!(s.battlefield_permanents_named(0, "Food Token").len(), 1);
    let clue = permanent_named(&s, "Clue Token");
    activate_first(&mut s, clue);
    settle(&mut s);
    assert_eq!(counters(&s, permanent_named(&s, "Tireless Tracker")), 1);
}

#[test]
fn beastmaster_ascension_collects_quest_counters_and_pumps_at_seven() {
    use crate::support::{
        game::{clear_summoning_sickness, set_counters},
        inspect::counters_of,
        play::{attack_with, choose, pass_until, resolve_everything},
    };
    use managym::{
        agent::action::{Action, ActionSpaceKind},
        state::permanent::CounterKind,
    };
    let mut s = five_color_setup(&["Beastmaster Ascension", "Gray Ogre"]);
    let ascension = s.force_permanent_on_battlefield(0, "Beastmaster Ascension");
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    clear_summoning_sickness(&mut s, ogre);
    s.game_mut().scenario_refresh_priority().unwrap();
    pass_until(&mut s, ActionSpaceKind::DeclareAttacker);
    attack_with(&mut s, ogre);
    for _ in 0..8 {
        if s.action_space()
            .actions
            .iter()
            .any(|a| matches!(a, Action::PayCost { .. }))
        {
            break;
        }
        s.pass_priority();
    }
    choose(&mut s, |a| matches!(a, Action::PayCost { .. }));
    resolve_everything(&mut s);
    assert_eq!(counters_of(&s, ascension, CounterKind::Quest), 1);
    assert_eq!(s.game().characteristics(ogre).power, 2);
    set_counters(&mut s, ascension, CounterKind::Quest, 7);
    let view = s.game().characteristics(ogre);
    assert_eq!((view.power, view.toughness), (7, 7));
}

#[test]
fn beastmaster_ascension_triggers_once_for_each_attacker() {
    use crate::support::{
        game::clear_summoning_sickness,
        inspect::counters_of,
        play::{choose, pass_until, resolve_everything},
    };
    use managym::{
        agent::action::{Action, ActionSpaceKind},
        state::permanent::CounterKind,
    };
    let mut s = five_color_setup(&["Beastmaster Ascension", "Gray Ogre"]);
    let ascension = s.force_permanent_on_battlefield(0, "Beastmaster Ascension");
    let ogres = [
        s.force_permanent_on_battlefield(0, "Gray Ogre"),
        s.force_permanent_on_battlefield(0, "Gray Ogre"),
    ];
    for ogre in ogres {
        clear_summoning_sickness(&mut s, ogre);
    }
    s.game_mut().scenario_refresh_priority().unwrap();
    pass_until(&mut s, ActionSpaceKind::DeclareAttacker);
    s.declare_attack();
    s.declare_attack();
    let mut paid = 0;
    for _ in 0..16 {
        if s.action_space()
            .actions
            .iter()
            .any(|a| matches!(a, Action::PayCost { .. }))
        {
            choose(&mut s, |a| matches!(a, Action::PayCost { .. }));
            paid += 1;
        } else if s.game().state.stack_objects.is_empty() && paid > 0 {
            break;
        } else if s.action_space().kind == ActionSpaceKind::OrderTriggers {
            // Two attackers put two of its triggers on the stack at once.
            s.step_action(0);
        } else {
            s.pass_priority();
        }
    }
    resolve_everything(&mut s);
    assert_eq!(paid, 2);
    assert_eq!(counters_of(&s, ascension, CounterKind::Quest), 2);
}

#[test]
fn valakut_deals_three_when_a_sixth_mountain_enters() {
    use crate::support::play::choose;
    use managym::{
        agent::action::Action,
        state::game_object::{PlayerId, Target},
    };
    for others in [4, 5] {
        let mut s = five_color_setup(&["Valakut, the Molten Pinnacle"]);
        s.force_permanent_on_battlefield(0, "Valakut, the Molten Pinnacle");
        for _ in 0..others {
            s.force_permanent_on_battlefield(0, "Mountain");
        }
        s.game_mut().scenario_refresh_priority().unwrap();
        let id = crate::support::inspect::library_card(&s, 0, "Mountain");
        move_card(&mut s, id, managym::state::zone::ZoneType::Battlefield);
        s.game_mut().scenario_refresh_priority().unwrap();
        for _ in 0..8 {
            let space = s.action_space();
            if space
                .actions
                .iter()
                .any(|a| matches!(a, Action::ChooseTarget { .. }))
            {
                assert!(s.choose_target(Target::Player(PlayerId(1))));
            } else if space
                .actions
                .iter()
                .any(|a| matches!(a, Action::PayCost { .. }))
            {
                choose(&mut s, |a| matches!(a, Action::PayCost { .. }));
            } else if s.game().state.stack_objects.is_empty()
                && s.game().state.pending_triggers.is_empty()
            {
                break;
            } else {
                s.pass_priority();
            }
        }
        s.assert_life(1, if others == 5 { 17 } else { 20 });
    }
    let (mut s, _, others) = valakut_trigger_waiting();
    move_card(&mut s, others[0], ZoneType::Hand);
    settle_valakut(&mut s);
    s.assert_life(1, 20);
}

#[test]
fn valakut_chooses_its_target_before_asking_to_deal_damage() {
    use crate::support::play::{choose, pass_until};
    use managym::agent::action::{Action, ActionSpaceKind};

    let (mut s, _, _) = valakut_trigger_waiting();
    pass_until(&mut s, ActionSpaceKind::PayOrNot);
    choose(&mut s, |action| matches!(action, Action::Decline { .. }));
    settle_valakut(&mut s);
    s.assert_life(1, 20);
}

/// Resolve Valakut triggers aimed at player 1, accepting each "you may".
fn settle_valakut(s: &mut crate::support::game::Scenario) {
    use crate::support::play::choose;
    use managym::{
        agent::action::{Action, ActionSpaceKind},
        state::game_object::Target,
    };
    for _ in 0..80 {
        let space = s.action_space();
        if space
            .actions
            .iter()
            .any(|a| matches!(a, Action::ChooseTarget { .. }))
        {
            assert!(s.choose_target(Target::Player(PlayerId(1))));
        } else if space
            .actions
            .iter()
            .any(|a| matches!(a, Action::PayCost { .. }))
        {
            choose(s, |a| matches!(a, Action::PayCost { .. }));
        } else if space.kind == ActionSpaceKind::OrderTriggers {
            s.step_action(0);
        } else if s.game().state.stack_objects.is_empty()
            && s.game().state.pending_triggers.is_empty()
        {
            return;
        } else {
            s.pass_priority();
        }
    }
    panic!("Valakut triggers did not settle");
}

/// Valakut, five other Mountains and a sixth entering, with its trigger on the
/// stack aimed at player 1. Returns the entering Mountain and the others.
fn valakut_trigger_waiting() -> (crate::support::game::Scenario, ObjectId, Vec<ObjectId>) {
    use managym::state::game_object::Target;
    let mut s = five_color_setup(&["Valakut, the Molten Pinnacle"]);
    s.force_permanent_on_battlefield(0, "Valakut, the Molten Pinnacle");
    let others = (0..5)
        .map(|_| {
            let mountain = s.force_permanent_on_battlefield(0, "Mountain");
            card_of(&s, mountain)
        })
        .collect();
    let entering = library_card(&s, 0, "Mountain");
    let entering = move_card(&mut s, entering, ZoneType::Battlefield);
    s.game_mut().scenario_refresh_priority().unwrap();
    for _ in 0..4 {
        if s.choose_target(Target::Player(PlayerId(1))) {
            break;
        }
        s.pass_priority();
    }
    assert_eq!(s.game().state.stack_objects.len(), 1);
    (s, entering, others)
}

/// The intervening "if" counts Mountains other than the one that entered, so
/// it still holds on resolution after that Mountain has left the battlefield.
#[test]
fn valakut_resolves_after_the_entering_mountain_leaves() {
    let (mut s, entering, _) = valakut_trigger_waiting();
    let entering = move_card(&mut s, entering, ZoneType::Hand);
    settle_valakut(&mut s);
    assert_eq!(
        crate::support::inspect::zone_of(&s, entering),
        Some(ZoneType::Hand)
    );
    s.assert_life(1, 17);
}

/// The intervening "if" is checked again on resolution: when one of the five
/// other Mountains leaves, four others remain and the trigger does nothing.
#[test]
fn valakut_does_nothing_after_another_mountain_leaves() {
    let (mut s, _, others) = valakut_trigger_waiting();
    move_card(&mut s, others[0], ZoneType::Hand);
    settle_valakut(&mut s);
    assert_eq!(s.battlefield_permanents_named(0, "Mountain").len(), 5);
    s.assert_life(1, 20);
}

/// Six Mountains enter together and one returns to hand before the triggers
/// resolve. Only the departed Mountain's trigger still sees five others; each
/// remaining trigger excludes its own Mountain and sees four.
#[test]
fn valakut_counts_five_others_for_only_the_departed_mountain() {
    use crate::support::{game::plant_in_graveyard, play::cast};
    use managym::state::game_object::Target;
    let valakut = "Valakut, the Molten Pinnacle";
    let mut s = five_color_setup(&[valakut, "Splendid Reclamation"]);
    for _ in 0..6 {
        plant_in_graveyard(&mut s, 0, "Mountain");
    }
    s.force_permanent_on_battlefield(0, valakut);
    cast(&mut s, "Splendid Reclamation");
    spend_colorless(&mut s);
    for _ in 0..80 {
        let space = s.action_space();
        if space
            .actions
            .iter()
            .any(|a| matches!(a, Action::ChooseTarget { .. }))
        {
            assert!(s.choose_target(Target::Player(PlayerId(1))));
        } else if space.kind == ActionSpaceKind::OrderTriggers {
            s.step_action(0);
        } else if s.game().state.stack_objects.len() == 6
            && s.game().state.pending_triggers.is_empty()
        {
            break;
        } else {
            s.pass_priority();
        }
    }
    assert_eq!(s.game().state.stack_objects.len(), 6);
    let departed = s.battlefield_permanents_named(0, "Mountain")[0];
    let departed = card_of(&s, departed);
    move_card(&mut s, departed, ZoneType::Hand);
    settle_valakut(&mut s);
    assert_eq!(s.battlefield_permanents_named(0, "Mountain").len(), 5);
    s.assert_life(1, 17);
}

/// Energybending makes Valakut a Mountain, so with four Mountains beside it a
/// fifth entering sees five others.
#[test]
fn valakut_counts_itself_when_it_is_a_mountain() {
    use crate::support::{game::five_color_unfunded_setup, play::cast};
    let valakut = "Valakut, the Molten Pinnacle";
    let mut s = five_color_unfunded_setup(&[valakut, "Energybending"]);
    s.force_permanent_on_battlefield(0, valakut);
    for _ in 0..4 {
        s.force_permanent_on_battlefield(0, "Mountain");
    }
    s.set_player_mana_pool(0, "2");
    cast(&mut s, "Energybending");
    settle(&mut s);
    let mountain = library_card(&s, 0, "Mountain");
    move_card(&mut s, mountain, ZoneType::Battlefield);
    s.game_mut().scenario_refresh_priority().unwrap();
    settle_valakut(&mut s);
    s.assert_life(1, 17);
}

/// Six Mountains entering at once each see the other five, so each of the
/// six Valakut triggers deals 3. A Valakut entering with them sees them
/// enter, and nonbasic Mountains count like basic ones.
#[test]
fn valakut_triggers_for_each_of_six_mountains_entering_together() {
    use crate::support::{game::plant_in_graveyard, play::cast};
    let valakut = "Valakut, the Molten Pinnacle";
    let lonely = "The Lonely Mountain";
    let arms: [(&[&str], bool); 3] = [
        (&["Mountain"; 6], false),
        (&["Mountain"; 6], true),
        (
            &["Mountain", "Mountain", "Mountain", lonely, lonely, lonely],
            true,
        ),
    ];
    for (lands, valakut_returns) in arms {
        let mut s = five_color_setup(&[valakut, lonely, "Splendid Reclamation"]);
        for land in lands {
            plant_in_graveyard(&mut s, 0, land);
        }
        if valakut_returns {
            plant_in_graveyard(&mut s, 0, valakut);
        } else {
            s.force_permanent_on_battlefield(0, valakut);
        }
        cast(&mut s, "Splendid Reclamation");
        spend_colorless(&mut s);
        settle_valakut(&mut s);
        let mountains = lands.iter().filter(|land| **land == "Mountain").count();
        assert_eq!(
            s.battlefield_permanents_named(0, "Mountain").len(),
            mountains
        );
        assert_eq!(s.battlefield_permanents_named(0, valakut).len(), 1);
        s.assert_life(1, 2);
    }
}

/// Drive the stack to rest, accepting each "you may" (an optional payment of
/// no mana) when `accept`, declining it otherwise.
fn settle_choosing(s: &mut crate::support::game::Scenario, accept: bool) {
    use managym::agent::action::{Action, ActionSpaceKind};
    for _ in 0..40 {
        let space = s.action_space();
        if space.kind == ActionSpaceKind::Priority
            && s.game().state.stack_objects.is_empty()
            && s.game().state.pending_triggers.is_empty()
        {
            return;
        }
        let pay = space
            .actions
            .iter()
            .position(|a| matches!(a, Action::PayCost { .. }));
        let decline = space
            .actions
            .iter()
            .position(|a| matches!(a, Action::Decline { .. }));
        match (pay, decline) {
            (Some(index), _) if accept => s.step_action(index),
            (_, Some(index)) => s.step_action(index),
            _ if space.kind == ActionSpaceKind::OrderTriggers => s.step_action(0),
            _ => s.pass_priority(),
        }
    }
    panic!("stack did not settle");
}

#[test]
fn bloodchief_ascension_counts_life_lost_this_turn_at_each_end_step() {
    use crate::support::{inspect::counters_of, play::cast};
    use managym::{
        flow::turn::StepKind,
        state::{
            game_object::{PlayerId, Target},
            permanent::CounterKind,
        },
    };
    for (strike, expected) in [(false, 0), (true, 1)] {
        let mut s = five_color_setup(&["Bloodchief Ascension", "Lightning Strike"]);
        if strike {
            cast(&mut s, "Lightning Strike");
            assert!(s.choose_target(Target::Player(PlayerId(1))));
            spend_colorless(&mut s);
            settle_choosing(&mut s, true);
            assert_eq!(s.game().state.turn.history[1].life_lost, 3);
        }
        let ascension = s.force_permanent_on_battlefield(0, "Bloodchief Ascension");
        s.advance_to_active_step(0, StepKind::End);
        if strike {
            assert_eq!(s.game().state.stack_objects.len(), 1);
        } else {
            assert!(s.game().state.stack_objects.is_empty());
        }
        settle_choosing(&mut s, true);
        assert_eq!(
            counters_of(&s, ascension, CounterKind::Quest),
            expected,
            "opponent struck: {strike}"
        );
    }
}

#[test]
fn bloodchief_ascension_drains_for_each_card_put_into_an_opponents_graveyard() {
    use crate::support::{
        game::{move_from_library, set_counters},
        inspect::counters_of,
    };
    use managym::state::permanent::CounterKind;
    for (quests, accept, drained) in [(3, true, true), (3, false, false), (2, true, false)] {
        let mut s = five_color_setup(&["Bloodchief Ascension", "Gray Ogre"]);
        let ascension = s.force_permanent_on_battlefield(0, "Bloodchief Ascension");
        set_counters(&mut s, ascension, CounterKind::Quest, quests);
        s.game_mut().scenario_refresh_priority().unwrap();
        let (mine, theirs) = (s.life(0), s.life(1));
        // A card of the Ascension's controller triggers nothing.
        move_from_library(&mut s, 0, "Gray Ogre", ZoneType::Graveyard);
        move_from_library(&mut s, 1, "Gray Ogre", ZoneType::Graveyard);
        s.game_mut().scenario_refresh_priority().unwrap();
        settle_choosing(&mut s, accept);
        let delta = if drained { 2 } else { 0 };
        assert_eq!((s.life(0), s.life(1)), (mine + delta, theirs - delta));
        assert_eq!(counters_of(&s, ascension, CounterKind::Quest), quests);
    }
}

/// Burst Lightning deals 2, or 4 when its {4} kicker was paid; the receipt
/// holds the kicker mana.
// Release notes: fdn/kicker #1–2, #6 (CR 702.33a, 702.33d, 601.2f)
#[test]
fn burst_lightning_deals_four_only_when_kicked() {
    use crate::support::{
        game::{five_color_unfunded_setup, force_lands, force_new_card_in_hand},
        inspect::top_spell,
        play::{cast_card, choose, settle},
    };
    use managym::{
        agent::action::{Action, ActionSpaceKind},
        state::{
            game_object::{PlayerId, Target},
            player::ManaPayment,
        },
    };
    for kicked in [false, true] {
        let mut s = five_color_unfunded_setup(&[
            "Burst Lightning",
            "Thalia, Guardian of Thraben",
            "Archmage of Runes",
        ]);
        force_lands(&mut s, 0, "Mountain", 9);
        s.force_permanent_on_battlefield(1, "Thalia, Guardian of Thraben");
        for _ in 0..2 {
            s.force_permanent_on_battlefield(0, "Archmage of Runes");
        }
        s.game_mut().mana_payment[0] = ManaPayment::Auto;
        let burst = force_new_card_in_hand(&mut s, 0, "Burst Lightning");
        s.game_mut().scenario_refresh_priority().unwrap();
        cast_card(&mut s, burst);
        assert_eq!(s.action_space().kind, ActionSpaceKind::PayOrNot);
        choose(&mut s, |a| {
            if kicked {
                matches!(a, Action::PayCost { .. })
            } else {
                matches!(a, Action::Decline { .. })
            }
        });
        assert!(s.choose_target(Target::Player(PlayerId(1))));
        let spell = top_spell(&s);
        assert_eq!(spell.kicked, kicked);
        assert_eq!(spell.spent.total(), if kicked { 4 } else { 1 });
        assert_eq!(s.game().state[spell.object].mana_value_with_x(spell.x), 1);
        settle(&mut s);
        s.assert_life(1, if kicked { 16 } else { 18 });
    }
}

/// Into the Roil returns a nonland permanent to its owner's hand and draws a
/// card only when kicked; a land is no target.
#[test]
fn into_the_roil_bounces_a_nonland_permanent_and_draws_only_when_kicked() {
    use crate::support::{
        game::{five_color_unfunded_setup, force_lands, force_new_card_in_hand},
        inspect::{card_of, has_action, zone_of},
        play::{cast_card, choose, settle},
    };
    use managym::{
        agent::action::Action,
        state::{game_object::Target, player::ManaPayment, zone::ZoneType},
    };
    for kicked in [false, true] {
        let mut s = five_color_unfunded_setup(&["Into the Roil", "Gray Ogre"]);
        force_lands(&mut s, 0, "Island", 4);
        let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
        let ogre_card = card_of(&s, ogre);
        let plains = s.force_permanent_on_battlefield(1, "Plains");
        s.game_mut().mana_payment[0] = ManaPayment::Auto;
        let roil = force_new_card_in_hand(&mut s, 0, "Into the Roil");
        s.game_mut().scenario_refresh_priority().unwrap();
        cast_card(&mut s, roil);
        choose(&mut s, |a| {
            if kicked {
                matches!(a, Action::PayCost { .. })
            } else {
                matches!(a, Action::Decline { .. })
            }
        });
        assert!(!has_action(&s, |a| {
            matches!(a, Action::ChooseTarget { target: Target::Permanent(land), .. } if *land == plains)
        }));
        assert!(s.choose_target(Target::Permanent(ogre)));
        let hand = s.zone_size(0, ZoneType::Hand);
        settle(&mut s);
        assert_eq!(zone_of(&s, ogre_card), Some(ZoneType::Hand));
        assert_eq!(
            s.zone_size(0, ZoneType::Hand),
            hand + usize::from(kicked),
            "kicked {kicked}"
        );
    }
}

/// Expedition Map pays {2}, its tap and itself for any land card, nonbasic
/// included, put into its controller's hand.
#[test]
fn expedition_map_sacrifices_itself_for_any_land_into_hand() {
    use crate::support::{
        game::{five_color_unfunded_setup, force_lands},
        inspect::{card_of, has_action, library_card, zone_of},
        play::{activate, pass_until, select_card, settle},
    };
    use managym::{
        agent::action::{Action, ActionSpaceKind},
        state::{player::ManaPayment, zone::ZoneType},
    };
    let mut s = five_color_unfunded_setup(&["Expedition Map", "Rumble Arena", "Gray Ogre"]);
    let map = s.force_permanent_on_battlefield(0, "Expedition Map");
    let map_card = card_of(&s, map);
    force_lands(&mut s, 0, "Mountain", 2);
    s.game_mut().mana_payment[0] = ManaPayment::Auto;
    activate(&mut s, map, 0);
    pass_until(&mut s, ActionSpaceKind::LookAndSelect);
    assert_eq!(zone_of(&s, map_card), Some(ZoneType::Graveyard));
    let arena = library_card(&s, 0, "Rumble Arena");
    let ogre = library_card(&s, 0, "Gray Ogre");
    assert!(!has_action(
        &s,
        |a| matches!(a, Action::SelectCard { object, .. } if *object == ogre)
    ));
    select_card(&mut s, arena);
    settle(&mut s);
    assert_eq!(zone_of(&s, arena), Some(ZoneType::Hand));
}

#[test]
fn kicked_into_the_roil_does_not_draw_if_the_target_is_gone() {
    use crate::support::{
        game::five_color_setup,
        inspect::{card_of, hand, zone_of},
        play::{cast, choose, settle, spend_colorless},
    };
    use managym::{
        agent::action::Action,
        state::{game_object::Target, zone::ZoneType},
    };
    let mut s = five_color_setup(&["Into the Roil", "Gray Ogre"]);
    let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
    let spell = cast(&mut s, "Into the Roil");
    choose(&mut s, |a| matches!(a, Action::PayCost { .. }));
    assert!(s.choose_target(Target::Permanent(ogre)));
    spend_colorless(&mut s);
    assert!(crate::support::inspect::top_spell(&s).kicked);
    let opening = hand(&s, 0).len();
    let object = card_of(&s, ogre);
    move_card(&mut s, object, ZoneType::Graveyard);
    settle(&mut s);
    assert_eq!(zone_of(&s, spell), Some(ZoneType::Graveyard));
    assert_eq!(hand(&s, 0).len(), opening);
}

#[test]
fn token_producer_rampaging_baloths() {
    use crate::support::{game::five_color_setup, play::enter_and_settle};
    let mut s = five_color_setup(&["Rampaging Baloths"]);
    enter_and_settle(&mut s, "Rampaging Baloths");
    enter_and_settle(&mut s, "Forest");
    crate::assert_creature_tokens(
        &s,
        "Beast",
        1,
        (4, 4),
        &[managym::state::mana::Color::Green],
        &[],
    );
}

#[test]
fn printed_creature_vampire_nighthawk() {
    use managym::state::card::Keyword;
    crate::printed_creature_combat(
        "Vampire Nighthawk",
        2,
        3,
        &[Keyword::Deathtouch, Keyword::Flying, Keyword::Lifelink],
    );
}

#[test]
fn foundations_spell_day_of_judgment() {
    use crate::support::game::five_color_setup;
    use crate::support::inspect::{card_of, counters_of, zone_of};
    use crate::support::play::{cast, settle};
    use managym::state::permanent::CounterKind;
    use managym::state::zone::ZoneType;
    let mut s = five_color_setup(&[
        "Day of Judgment",
        "Gray Ogre",
        "Hill Giant",
        "Beifong's Bounty Hunters",
    ]);
    let hunters = s.force_permanent_on_battlefield(0, "Beifong's Bounty Hunters");
    let forest = s.force_permanent_on_battlefield(0, "Forest");
    let mine = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let theirs = s.force_permanent_on_battlefield(1, "Hill Giant");
    let victims = [card_of(&s, hunters), card_of(&s, mine), card_of(&s, theirs)];
    cast(&mut s, "Day of Judgment");
    settle(&mut s);
    // The dying Hunters see both their own four power and the Ogre's two.
    assert_eq!(counters_of(&s, forest, CounterKind::PlusOnePlusOne), 6);
    for victim in victims {
        assert_eq!(zone_of(&s, victim), Some(ZoneType::Graveyard));
    }
}

#[test]
fn foundations_5d_adventuring_gear() {
    use crate::support::game::{five_color_setup, move_card};
    use crate::support::inspect::card_of;
    use crate::support::play::{activate, play_land, settle};
    use managym::flow::turn::StepKind;
    use managym::state::game_object::Target;
    use managym::state::zone::ZoneType;
    let mut s = five_color_setup(&["Adventuring Gear", "Gray Ogre", "Hill Giant"]);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let giant = s.force_permanent_on_battlefield(0, "Hill Giant");
    let gear = s.force_permanent_on_battlefield(0, "Adventuring Gear");
    s.set_player_mana_pool(0, "1");
    activate(&mut s, gear, 0);
    assert!(s.choose_target(Target::Permanent(ogre)));
    settle(&mut s);
    play_land(&mut s, "Forest");
    assert_eq!(s.game().state.stack_objects.len(), 1);
    let mut moved = s.clone();
    let new_wearer = card_of(&moved, giant);
    moved.game_mut().state.permanents[gear]
        .as_mut()
        .unwrap()
        .attached_to = Some(managym::state::game_object::AttachmentTarget::Permanent(
        new_wearer,
    ));
    let mut gone = moved.clone();
    let source = card_of(&gone, gear);
    move_card(&mut gone, source, ZoneType::Graveyard);
    let mut unattached = s.clone();
    unattached.game_mut().state.permanents[gear]
        .as_mut()
        .unwrap()
        .attached_to = None;
    move_card(&mut unattached, source, ZoneType::Graveyard);
    let after_resolution = s.clone();
    for (branch, old, new) in [
        (&mut s, 4, 3),
        (&mut moved, 2, 5),
        (&mut gone, 2, 5),
        (&mut unattached, 2, 3),
    ] {
        settle(branch);
        assert_eq!(branch.game().characteristics(ogre).power, old);
        assert_eq!(branch.game().characteristics(giant).power, new);
        branch.advance_to_active_step(1, StepKind::Main);
        assert_eq!(branch.game().characteristics(giant).power, 3);
    }
    let mut s = after_resolution;
    settle(&mut s);
    s.set_player_mana_pool(0, "1");
    activate(&mut s, gear, 0);
    assert!(s.choose_target(Target::Permanent(giant)));
    settle(&mut s);
    assert_eq!(s.game().characteristics(ogre).pt(), (4, 4));
    assert_eq!(s.game().characteristics(giant).pt(), (3, 3));
    let source = card_of(&s, gear);
    move_card(&mut s, source, ZoneType::Graveyard);
    assert_eq!(s.game().characteristics(ogre).pt(), (4, 4));
}

#[test]
fn gatekeeper_of_malakir_triggers_only_when_kicked() {
    use crate::support::game::{five_color_setup, move_to_hand};
    use crate::support::play::{cast_card, choose, pass_until, settle, target_opponent};
    use managym::agent::action::{Action, ActionSpaceKind};

    for kicked in [false, true] {
        let mut s = five_color_setup(&["Gatekeeper of Malakir", "Gray Ogre"]);
        let foe = s.force_permanent_on_battlefield(1, "Gray Ogre");
        let card = move_to_hand(&mut s, "Gatekeeper of Malakir");
        cast_card(&mut s, card);
        if kicked {
            choose(&mut s, |action| matches!(action, Action::PayCost { .. }));
            pass_until(&mut s, ActionSpaceKind::ChooseTarget);
            target_opponent(&mut s);
            settle(&mut s);
            assert!(s.game().state.permanents[foe].is_none());
        } else {
            choose(&mut s, |action| matches!(action, Action::Decline { .. }));
            settle(&mut s);
            assert!(s.game().state.permanents[foe].is_some());
        }
    }
}

#[test]
fn goblin_bushwhacker_only_pumps_creatures_present_when_the_kicked_trigger_resolves() {
    use crate::support::{
        game::{five_color_unfunded_setup, force_new_card_in_hand},
        inspect::{keywords, permanent_of, top_spell},
        play::{attack_with_group, cast, cast_card, resolve_top},
    };
    use managym::{
        agent::action::ActionType,
        flow::turn::StepKind,
        state::{card::Keyword, game_object::Target},
    };

    let mut s = five_color_unfunded_setup(&[
        "Goblin Bushwhacker",
        "Gray Ogre",
        "Lightning Bolt",
        "Embercleave",
    ]);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let opponent = s.force_permanent_on_battlefield(1, "Gray Ogre");
    s.set_player_mana_pool(0, "RR");
    let card = cast(&mut s, "Goblin Bushwhacker");
    assert_eq!(s.action_space().kind, ActionSpaceKind::PayOrNot);

    let mut unkicked = s.clone();
    assert!(unkicked.take_action_by_type(ActionType::DeclineChoice));
    resolve_top(&mut unkicked);
    assert!(unkicked.game().state.stack_objects.is_empty());
    let plain = permanent_of(&unkicked, card).unwrap();
    assert_eq!(unkicked.game().characteristics(plain).pt(), (1, 1));
    assert!(!keywords(&unkicked, plain).has(Keyword::Haste));

    assert!(s.take_action_by_type(ActionType::PayCost));
    assert_eq!(s.game().state.players[0].mana_pool.total(), 0);
    resolve_top(&mut s);
    let goblin = permanent_of(&s, card).unwrap();
    assert_eq!(s.game().characteristics(goblin).pt(), (1, 1));

    let mut removal = s.clone();
    let bolt = force_new_card_in_hand(&mut removal, 1, "Lightning Bolt");
    removal.set_player_mana_pool(1, "R");
    removal.pass_priority();
    cast_card(&mut removal, bolt);
    assert!(removal.choose_target(Target::Permanent(goblin)));
    settle(&mut removal);
    assert!(permanent_of(&removal, card).is_none());
    assert_eq!(removal.game().characteristics(ogre).pt(), (3, 2));
    assert!(keywords(&removal, ogre).has(Keyword::Haste));

    settle(&mut s);
    let late = s.force_permanent_on_battlefield(0, "Gray Ogre");
    for (id, pt, haste) in [
        (goblin, (2, 1), true),
        (ogre, (3, 2), true),
        (late, (2, 2), false),
        (opponent, (2, 2), false),
    ] {
        assert_eq!(s.game().characteristics(id).pt(), pt);
        assert_eq!(keywords(&s, id).has(Keyword::Haste), haste);
    }
    s.advance_to_step(StepKind::DeclareAttackers);
    attack_with_group(&mut s, &[goblin, ogre]);
    let mut combat = s.clone();
    combat.set_player_mana_pool(0, "2RR");
    cast(&mut combat, "Embercleave");
    assert_eq!(top_spell(&combat).spent.total(), 4);

    s.advance_to_active_step(1, StepKind::Upkeep);
    assert_eq!(s.game().characteristics(goblin).pt(), (1, 1));
    assert_eq!(s.game().characteristics(ogre).pt(), (2, 2));
    assert!(!keywords(&s, goblin).has(Keyword::Haste));
    assert!(!keywords(&s, ogre).has(Keyword::Haste));
}

#[test]
fn cr_603_4_felidar_sovereign_checks_life_at_upkeep_and_resolution() {
    use crate::support::{game::five_color_setup, play::resolve_top};
    use managym::{flow::turn::StepKind, state::game_object::PlayerId};

    let setup = |life| {
        let mut s = five_color_setup(&["Felidar Sovereign"]);
        s.force_permanent_on_battlefield(0, "Felidar Sovereign");
        s.game_mut().scenario_set_life(PlayerId(0), life);
        s.advance_to_active_step(1, StepKind::Upkeep);
        assert!(s.game().state.stack_objects.is_empty(), "only your upkeep");
        s.advance_to_active_step(0, StepKind::Upkeep);
        s
    };

    let low = setup(39);
    assert!(low.game().state.stack_objects.is_empty());

    let mut high = setup(40);
    assert_eq!(high.game().state.stack_objects.len(), 1);
    let mut lowered = high.clone();
    lowered.game_mut().scenario_set_life(PlayerId(0), 39);
    resolve_top(&mut lowered);
    assert!(lowered.game().state.stack_objects.is_empty());
    lowered.assert_life(0, 39);
    assert!(!lowered.game().is_game_over());

    resolve_top(&mut high);
    high.assert_winner(0);
}

#[test]
fn cr_111_4_rite_of_replication_copies_a_token_name() {
    use crate::support::{inspect::card_of, play::cast};
    use managym::state::game_object::{ObjectKind, Target};

    // A Cadet is a Wizard Soldier named Cadet: a copy that re-derived its name
    // from those subtypes would be "Wizard Soldier Token".
    let mut s = five_color_setup(&["Rite of Replication"]);
    let cadet = s
        .game_mut()
        .create_token("token.cadet", PlayerId(0))
        .unwrap();
    cast(&mut s, "Rite of Replication");
    choose(&mut s, |action| matches!(action, Action::Decline { .. }));
    assert!(s.choose_target(Target::Permanent(cadet)));
    settle(&mut s);
    // CR 707.2: the copy takes the copied token's name, not one of its own.
    let cadets = s.battlefield_permanents_named(0, "Cadet");
    assert_eq!(cadets.len(), 2);
    for id in cadets {
        assert_eq!(s.game().state[card_of(&s, id)].kind(), ObjectKind::Token);
        assert_eq!(s.game().characteristics(id).name, "Cadet");
    }
}

/// With Doubling Season and Quina, Rite of Replication's copy waits on the
/// controller's replacement order. Its pending line names the copy, and
/// either order makes two new Cadets (CR 616.1, 707.2).
#[test]
fn rite_of_replication_pending_copy_names_cadet_in_either_order() {
    use crate::support::{inspect::card_of, play::cast};
    use managym::state::game_object::{ObjectKind, Target};
    use std::collections::BTreeSet;

    for order in [0, 1] {
        let mut s = five_color_setup(&[
            "Rite of Replication",
            "Doubling Season",
            "Quina, Qu Gourmet",
        ]);
        // Placed before the replacements, whose order the direct creation can't ask.
        let cadet = s
            .game_mut()
            .create_token("token.cadet", PlayerId(0))
            .unwrap();
        s.force_permanent_on_battlefield(0, "Doubling Season");
        s.force_permanent_on_battlefield(0, "Quina, Qu Gourmet");
        cast(&mut s, "Rite of Replication");
        choose(&mut s, |action| matches!(action, Action::Decline { .. }));
        assert!(s.choose_target(Target::Permanent(cadet)));
        let mut pending = Vec::new();
        for _ in 0..20 {
            let context = s.game().decision_context(PlayerId(0));
            let ordering = context
                .as_ref()
                .is_some_and(|context| context.stage == "order_replacement");
            if ordering {
                pending.extend(context.unwrap().pending);
                s.step_action(order);
                continue;
            }
            if s.action_space().kind == ActionSpaceKind::Priority
                && s.game().state.stack_objects.is_empty()
            {
                break;
            }
            let index = s
                .action_space()
                .actions
                .iter()
                .position(|a| matches!(a, Action::PassPriority { .. }))
                .unwrap_or(0);
            s.step_action(index);
        }
        assert!(
            pending.contains(&"Pending: create 1 token copy of Cadet.".to_owned()),
            "order {order}: {pending:?}"
        );
        let cadets = s.battlefield_permanents_named(0, "Cadet");
        let distinct: BTreeSet<_> = cadets.iter().copied().collect();
        assert_eq!((cadets.len(), distinct.len()), (3, 3), "order {order}");
        for id in cadets {
            assert_eq!(s.game().state[card_of(&s, id)].kind(), ObjectKind::Token);
            assert_eq!(s.game().characteristics(id).name, "Cadet");
        }
    }
}

#[test]
fn rite_of_replication_copies_values_and_replays_entry() {
    crate::support::cards::check_creature_token_copy("Rite of Replication", false);
}

#[test]
fn bloodchief_ascension_sees_life_lost_even_when_the_opponent_gained_more() {
    use crate::support::{
        game::force_new_card_in_hand,
        inspect::counters_of,
        play::{cast, cast_card},
    };
    use managym::{
        flow::turn::StepKind,
        state::{
            game_object::{PlayerId, Target},
            permanent::CounterKind,
            player::ManaPayment,
        },
    };

    let mut s = five_color_setup(&[
        "Bloodchief Ascension",
        "Lightning Bolt",
        "Moment of Triumph",
        "Gray Ogre",
    ]);
    s.game_mut().mana_payment = [ManaPayment::Auto; 2];
    let ascension = s.force_permanent_on_battlefield(0, "Bloodchief Ascension");
    s.advance_to_active_step(1, StepKind::Main);
    let target = s.force_permanent_on_battlefield(1, "Gray Ogre");
    s.set_player_mana_pool(1, "WW");
    for _ in 0..2 {
        let spell = force_new_card_in_hand(&mut s, 1, "Moment of Triumph");
        cast_card(&mut s, spell);
        assert!(s.choose_target(Target::Permanent(target)));
        settle_choosing(&mut s, true);
    }
    s.set_player_mana_pool(0, "R");
    s.pass_priority();
    cast(&mut s, "Lightning Bolt");
    assert!(s.choose_target(Target::Player(PlayerId(1))));
    settle_choosing(&mut s, true);
    s.assert_life(1, 21);
    s.advance_to_active_step(1, StepKind::End);
    settle_choosing(&mut s, true);
    assert_eq!(counters_of(&s, ascension, CounterKind::Quest), 1);
}

#[test]
fn bloodchief_ascension_does_not_look_back_when_it_dies_with_an_opposing_card() {
    use crate::support::{
        game::{move_to_hand, set_counters},
        inspect::{card_of, zone_of},
        play::{cast_card, spend_colorless},
    };
    use managym::state::{
        ability::{Effect, ObjectClause, ObjectSelector},
        permanent::CounterKind,
        predicate::CardPredicate,
        zone::ZoneType,
    };
    for destroy_ascension in [false, true] {
        let mut s = five_color_setup(&["Bloodchief Ascension", "Gray Ogre", "Day of Judgment"]);
        let ascension = s.force_permanent_on_battlefield(0, "Bloodchief Ascension");
        set_counters(&mut s, ascension, CounterKind::Quest, 3);
        let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
        let ogre = card_of(&s, ogre);
        let wrath = move_to_hand(&mut s, "Day of Judgment");
        if destroy_ascension {
            s.game_mut().state[wrath].spell_effects = vec![Effect::destroy(ObjectSelector::each(
                ObjectClause::permanent(CardPredicate::nonland()),
            ))]
            .into();
        }
        cast_card(&mut s, wrath);
        spend_colorless(&mut s);
        settle_choosing(&mut s, true);
        assert_eq!(zone_of(&s, ogre), Some(ZoneType::Graveyard));
        s.assert_life(0, if destroy_ascension { 20 } else { 22 });
        s.assert_life(1, if destroy_ascension { 20 } else { 18 });
    }
}

/// Spell Pierce counters a noncreature spell unless its controller pays {2}
/// (CR 701.5 / 118.12a); paying lets the spell resolve.
mod spell_pierce {
    use crate::support::{
        game::five_color_unfunded_setup,
        inspect::{stack_spell_card, zone_of},
        play::{cast, settle, spend_colorless, target_opponent},
    };
    use managym::{
        agent::action::{ActionSpaceKind, ActionType},
        state::{game_object::Target, zone::ZoneType},
    };

    fn pierce_bolt(
        spare: usize,
    ) -> (
        crate::support::game::Scenario,
        managym::state::game_object::ObjectId,
    ) {
        let mut s = five_color_unfunded_setup(&["Spell Pierce", "Lightning Bolt"]);
        s.set_player_mana_pool(0, "R");
        cast(&mut s, "Lightning Bolt");
        target_opponent(&mut s);
        let bolt = stack_spell_card(&s, "Lightning Bolt");
        s.set_player_mana_pool(0, "U");
        cast(&mut s, "Spell Pierce");
        assert!(s.choose_target(Target::StackSpell(bolt)));
        s.set_player_mana_pool(0, &spare.to_string());
        s.pass_priority();
        s.pass_priority();
        assert_eq!(s.action_space().kind, ActionSpaceKind::PayOrNot);
        (s, bolt)
    }

    #[test]
    fn declining_counters_and_paying_resolves() {
        let (mut s, bolt) = pierce_bolt(2);
        assert!(s.take_action_by_type(ActionType::DeclineChoice));
        settle(&mut s);
        assert_eq!(zone_of(&s, bolt), Some(ZoneType::Graveyard));
        assert_eq!(s.life(1), 20);

        let (mut s, _) = pierce_bolt(2);
        assert!(s.take_action_by_type(ActionType::PayCost));
        spend_colorless(&mut s);
        settle(&mut s);
        assert_eq!(s.life(1), 17);
    }

    /// Spell Pierce targets only noncreature spells: a creature spell on the stack is not offered.
    #[test]
    fn creature_spell_is_not_a_legal_target() {
        let mut s = five_color_unfunded_setup(&["Spell Pierce", "Gray Ogre", "Lightning Bolt"]);
        s.set_player_mana_pool(0, "2R");
        cast(&mut s, "Gray Ogre");
        s.set_player_mana_pool(0, "R");
        cast(&mut s, "Lightning Bolt");
        target_opponent(&mut s);
        s.set_player_mana_pool(0, "U");
        cast(&mut s, "Spell Pierce");
        assert_eq!(crate::support::inspect::offered_targets(&s).len(), 1);
    }
}

const BLOODGHAST: &str = "Bloodghast";

/// Play a Forest and answer Bloodghast's offer to return.
fn landfall(accept: bool) -> (crate::support::game::Scenario, ObjectId) {
    use crate::support::{game::plant_in_graveyard, play::play_land};
    let mut s = five_color_setup(&[BLOODGHAST, "Forest"]);
    let ghast = plant_in_graveyard(&mut s, 0, BLOODGHAST);
    play_land(&mut s, "Forest");
    answer(&mut s, accept);
    (s, ghast)
}

fn answer(s: &mut crate::support::game::Scenario, accept: bool) {
    for _ in 0..12 {
        match s.action_space().kind {
            ActionSpaceKind::Priority if s.game().state.stack_objects.is_empty() => return,
            ActionSpaceKind::Priority => s.pass_priority(),
            _ => {
                let index = s
                    .action_space()
                    .actions
                    .iter()
                    .position(|a| matches!(a, Action::Decline { .. }) != accept)
                    .expect("an answer");
                s.step_action(index);
            }
        }
    }
}

/// WotC: the card must already be in the graveyard when the land enters.
#[test]
fn bloodghast_returns_from_the_graveyard_only_if_you_choose_to() {
    for accept in [false, true] {
        let (s, ghast) = landfall(accept);
        let zone = s.game().state.zones.zone_of(ghast);
        assert_eq!(zone == Some(ZoneType::Graveyard), !accept);
        assert_eq!(
            s.battlefield_permanents_named(0, BLOODGHAST).len(),
            usize::from(accept)
        );
    }
    // A land that entered before the card arrived offers nothing.
    let mut s = five_color_setup(&[BLOODGHAST, "Forest"]);
    crate::support::play::play_land(&mut s, "Forest");
    let ghast = crate::support::game::plant_in_graveyard(&mut s, 0, BLOODGHAST);
    s.pass_priority();
    assert_eq!(
        s.game().state.zones.zone_of(ghast),
        Some(ZoneType::Graveyard)
    );
    assert!(s.game().state.stack_objects.is_empty());
}

/// WotC: a land put onto the battlefield by an effect triggers landfall; a
/// permanent that becomes a land does not.
#[test]
fn bloodghast_sees_lands_enter_not_permanents_becoming_lands() {
    use crate::support::game::{plant_in_graveyard, put_onto_battlefield, until_end_of_turn};
    use managym::state::{card::CardType, effect::Modification};
    let mut s = five_color_setup(&[BLOODGHAST, "Gray Ogre", "Forest"]);
    let ogre = put_onto_battlefield(&mut s, 0, "Gray Ogre");
    let ghast = plant_in_graveyard(&mut s, 0, BLOODGHAST);
    until_end_of_turn(&mut s, ogre, Modification::AddTypes(vec![CardType::Land]));
    s.pass_priority();
    assert!(s.game().state.stack_objects.is_empty());
    put_onto_battlefield(&mut s, 0, "Forest");
    s.pass_priority();
    answer(&mut s, true);
    assert_ne!(
        s.game().state.zones.zone_of(ghast),
        Some(ZoneType::Graveyard)
    );
}

/// WotC: each landfall ability triggers, and its controller orders them.
#[test]
fn bloodghast_landfall_orders_with_another_landfall() {
    use crate::support::{
        game::{plant_in_graveyard, put_onto_battlefield},
        play::play_land,
    };
    let mut s = five_color_setup(&[BLOODGHAST, "Lotus Cobra", "Forest"]);
    put_onto_battlefield(&mut s, 0, "Lotus Cobra");
    plant_in_graveyard(&mut s, 0, BLOODGHAST);
    play_land(&mut s, "Forest");
    assert_eq!(s.action_space().kind, ActionSpaceKind::OrderTriggers);
    assert_eq!(s.action_space().actions.len(), 2);
}

#[test]
fn bloodghast_has_haste_at_ten_life_and_never_blocks() {
    use crate::support::game::put_onto_battlefield;
    use managym::{flow::turn::StepKind, state::card::Keyword};
    let mut s = five_color_setup(&[BLOODGHAST, "Gray Ogre"]);
    let ghast = put_onto_battlefield(&mut s, 0, BLOODGHAST);
    for (life, haste) in [(11, false), (10, true)] {
        s.game_mut().scenario_set_life(PlayerId(1), life);
        s.game_mut().scenario_refresh_priority().unwrap();
        assert_eq!(
            crate::support::inspect::keywords(&s, ghast).has(Keyword::Haste),
            haste
        );
    }
    let ogre = put_onto_battlefield(&mut s, 1, "Gray Ogre");
    crate::support::game::clear_summoning_sickness(&mut s, ogre);
    s.advance_to_active_step(1, StepKind::DeclareAttackers);
    crate::support::play::attack_with(&mut s, ogre);
    s.advance_to_step(StepKind::CombatDamage);
    assert_eq!(s.life(0), 18);
}

#[test]
fn zendikar_fetchlands_pay_life_for_a_nonbasic_dual() {
    for (fetch, dual) in [
        ("Arid Mesa", "Sacred Foundry"),
        ("Marsh Flats", "Godless Shrine"),
        ("Misty Rainforest", "Breeding Pool"),
        ("Scalding Tarn", "Steam Vents"),
        ("Verdant Catacombs", "Overgrown Tomb"),
    ] {
        let mut s = five_color_setup(&[fetch, dual]);
        let land = s.force_permanent_on_battlefield(0, fetch);
        let card = card_of(&s, land);
        let found = library_card(&s, 0, dual);
        activate_first(&mut s, land);
        assert_eq!(s.life(0), 19, "{fetch}");
        crate::support::play::resolve_top(&mut s);
        crate::support::play::select_card(&mut s, found);
        settle(&mut s);
        let permanent = permanent_named(&s, dual);
        assert_eq!(
            s.game().state.permanents[permanent]
                .as_ref()
                .map(|p| p.controller),
            Some(PlayerId(0)),
            "{fetch}"
        );
        assert_eq!(
            s.game()
                .state
                .zones
                .zone_of(crate::support::inspect::now(&s, card)),
            Some(ZoneType::Graveyard),
            "{fetch}"
        );
    }
}
