//! Tests for cards filed in `src/msh.rs`, in card order.

use crate::support::{
    game::{five_color_unfunded_setup, force_new_card_in_hand},
    inspect::{can_cast, card_of, has_action, tapped, top_spell},
    play::{cast_card, choose, choose_mode, settle},
};
use managym::{
    agent::action::Action,
    state::{
        game_object::PlayerId,
        mana::Color,
        payment::{How, Toward},
        player::ManaPayment,
    },
};

/// Ironheart's improvise: each artifact tapped pays {1}, never the {U}. With
/// Ironheart on the battlefield a noncreature spell has improvise too, and a
/// creature spell does not.
#[test]
fn ironheart_improvises_with_artifacts_and_grants_it_to_noncreature_spells() {
    for auto in [false, true] {
        let mut s = five_color_unfunded_setup(&[
            "Ironheart, Clever Champion",
            "Glider Staff",
            "Dramatic Reversal",
            "Gray Ogre",
        ]);
        let staffs: Vec<_> = (0..4)
            .map(|_| s.force_permanent_on_battlefield(0, "Glider Staff"))
            .collect();
        if auto {
            s.game_mut().mana_payment[0] = ManaPayment::Auto;
        }
        let ironheart = force_new_card_in_hand(&mut s, 0, "Ironheart, Clever Champion");
        // Four artifacts pay {4}; nothing but blue mana pays the {U}.
        s.game_mut().scenario_refresh_priority().unwrap();
        assert!(!can_cast(&s, ironheart), "auto={auto}");
        let island = s.force_permanent_on_battlefield(0, "Island");
        cast_card(&mut s, ironheart);
        // The Island pays only the {U}: which artifacts tap is the player's
        // pick, with the automatic payer as by hand.
        for staff in &staffs {
            assert!(has_action(&s, |a| {
                matches!(a, Action::WaterbendTap { permanent, .. } if permanent == staff)
            }));
        }
        assert!(!has_action(&s, |a| matches!(a, Action::PayCost { .. })));
        let frame = s.game().semantic_decision_frame().unwrap();
        assert!(
            frame
                .offers
                .iter()
                .any(|offer| offer.label == "Tap Glider Staff to pay {1} (improvise)"),
            "{:?}",
            frame.offers
        );
        // A fork at the first improvise tap: only the Staff chosen taps.
        for chosen in &staffs[..2] {
            let fork = crate::support::play::fork_choosing(
                &s,
                |a| matches!(a, Action::WaterbendTap { permanent, .. } if permanent == chosen),
            );
            for staff in &staffs {
                assert_eq!(tapped(&fork, *staff), staff == chosen);
                assert!(!tapped(&s, *staff));
            }
        }
        for staff in &staffs {
            choose(
                &mut s,
                |a| matches!(a, Action::WaterbendTap { permanent, .. } if permanent == staff),
            );
        }
        let spell = top_spell(&s);
        assert_eq!(spell.spent.total(), 1, "auto={auto}");
        assert_eq!(spell.spent.amounts()[Color::Blue as usize], 1);
        let mut improvised: Vec<_> = spell
            .spent
            .contributed(How::Tapped, Toward::Improvise)
            .collect();
        improvised.sort();
        let mut expected: Vec<_> = staffs.iter().map(|staff| card_of(&s, *staff)).collect();
        expected.sort();
        assert_eq!(improvised, expected, "auto={auto}");
        assert!(tapped(&s, island));
        let context = s.game().decision_context(PlayerId(0)).unwrap();
        assert!(
            context
                .pending
                .iter()
                .any(|line| line.contains("tapped Glider Staff to improvise")),
            "{:?}",
            context.pending
        );
        settle(&mut s);

        // Ironheart is an artifact itself. It pays {1} of Dramatic Reversal
        // ({1}{U}) beside a second Island, and never helps a creature spell.
        let ironheart = crate::support::inspect::permanent_named(&s, "Ironheart, Clever Champion");
        let reversal = force_new_card_in_hand(&mut s, 0, "Dramatic Reversal");
        let ogre = force_new_card_in_hand(&mut s, 0, "Gray Ogre");
        s.force_permanent_on_battlefield(0, "Mountain");
        s.game_mut().scenario_refresh_priority().unwrap();
        assert!(!can_cast(&s, reversal), "no untapped blue source yet");
        assert!(
            !can_cast(&s, ogre),
            "a creature spell has no improvise: one Mountain for {{2}}{{R}}"
        );
        s.force_permanent_on_battlefield(0, "Island");
        cast_card(&mut s, reversal);
        if !auto {
            choose(
                &mut s,
                |a| matches!(a, Action::WaterbendTap { permanent, .. } if *permanent == ironheart),
            );
        }
        // The Mountain could pay the {1}. By hand the player improvises
        // instead; the automatic payer pays with mana and asks nothing.
        let spell = top_spell(&s);
        let improvised: Vec<_> = spell
            .spent
            .contributed(How::Tapped, Toward::Improvise)
            .collect();
        if auto {
            assert!(improvised.is_empty());
            assert_eq!(spell.spent.total(), 2);
        } else {
            assert_eq!(improvised, vec![card_of(&s, ironheart)]);
            assert_eq!(spell.spent.total(), 1);
        }
        // Reversal untaps its controller's nonland permanents as it resolves.
        settle(&mut s);
        assert!(!tapped(&s, ironheart));
    }
}

#[test]
fn quicksilver_power_up_discounts_only_normal_entry_and_is_spent_on_activation() {
    use crate::support::{game::enter_battlefield, play::activate};
    use managym::state::{card::Keyword, permanent::CounterKind};
    let name = "Quicksilver, Brash Blur";
    let mut s = five_color_unfunded_setup(&[name]);
    let permanent = enter_battlefield(&mut s, name);
    let view = s.game().characteristics(permanent);
    assert!(view.keywords.has(Keyword::Haste));
    assert_eq!(view.activated_abilities[0].mana_cost.mana_value, 4);
    s.set_player_mana_pool(0, "4");
    activate(&mut s, permanent, 0);
    settle(&mut s);
    let source = s.game().state.permanents[permanent].as_ref().unwrap();
    for kind in [CounterKind::PlusOnePlusOne, CounterKind::DoubleStrike] {
        assert_eq!(source.counter_count(kind), 1);
    }
    s.set_player_mana_pool(0, "4R");
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(!has_action(
        &s,
        |action| matches!(action, Action::ActivateAbility { permanent: id,.. } if *id == permanent)
    ));
}

#[test]
fn construct_a_cosmic_cube_requires_the_plan_to_be_sacrificed() {
    use crate::support::{
        game::{move_card, set_counters},
        inspect::zone_of,
    };
    use managym::{
        flow::turn::StepKind,
        state::{permanent::CounterKind, zone::ZoneType},
    };
    let mut s =
        five_color_unfunded_setup(&["Construct a Cosmic Cube", "Doubling Season", "Gray Ogre"]);
    let plan = s.force_permanent_on_battlefield(0, "Construct a Cosmic Cube");
    s.force_permanent_on_battlefield(0, "Doubling Season");
    let object = card_of(&s, plan);
    set_counters(&mut s, plan, CounterKind::Plan, 6);
    let drawn = s.game().state.turn.history[0].cards_drawn;
    s.game_mut().draw_cards(PlayerId(0), (2 - drawn) as usize);
    s.pass_priority();
    for _ in 0..4 {
        if crate::support::inspect::counters_of(&s, plan, CounterKind::Plan) != 6 {
            break;
        }
        s.pass_priority();
    }
    assert_eq!(
        crate::support::inspect::counters_of(&s, plan, CounterKind::Plan),
        8
    );
    for seat in 0..2 {
        let obs = managym::agent::observation::Observation::for_player(s.game(), PlayerId(seat));
        let permanents = if seat == 0 {
            obs.agent_permanents
        } else {
            obs.opponent_permanents
        };
        assert!(permanents
            .iter()
            .any(|p| p.counters.get("plan") == Some(&8)));
    }
    let villains = s.battlefield_permanents_named(0, "Villain Token");
    assert_eq!(villains.len(), 2);
    let view = s.game().characteristics(villains[0]);
    assert_eq!(view.pt(), (2, 1));
    assert!(view.keywords.has(managym::state::card::Keyword::Menace));

    let mut removed = s.clone();
    move_card(&mut removed, object, ZoneType::Exile);
    settle(&mut removed);
    assert_eq!(zone_of(&removed, object), Some(ZoneType::Exile));
    removed.advance_to_active_step(1, StepKind::Upkeep);
    assert_eq!(removed.game().decision_controller(PlayerId(1)), PlayerId(1));

    crate::support::play::resolve_top(&mut s);
    assert!(s.choose_target(managym::state::target::Target::Player(PlayerId(1))));
    assert_eq!(zone_of(&s, object), Some(ZoneType::Graveyard));
    let mut countered = s.clone();
    crate::support::play::counter_stacked_ability(&mut countered);
    countered.advance_to_active_step(1, StepKind::Upkeep);
    assert_eq!(
        countered.game().decision_controller(PlayerId(1)),
        PlayerId(1)
    );

    settle(&mut s);
    s.advance_to_active_step(1, StepKind::Upkeep);
    assert_eq!(s.game().decision_controller(PlayerId(1)), PlayerId(0));
    s.advance_to_active_step(1, StepKind::Main);
    let ogre = force_new_card_in_hand(&mut s, 1, "Gray Ogre");
    let mountain = s.force_permanent_on_battlefield(1, "Mountain");
    s.force_permanent_on_battlefield(1, "Mountain");
    s.game_mut().mana_payment[1] = ManaPayment::Manual;
    s.set_player_mana_pool(1, "2");
    s.set_player_mana_pool(0, "RRR");
    cast_card(&mut s, ogre);
    let frame = s.game().semantic_decision_frame().unwrap();
    assert_eq!(frame.actor, 0);
    let victim = managym::agent::observation::Observation::for_player(s.game(), PlayerId(1));
    assert!(victim.action_space.actions.is_empty());
    let tap = Action::TapForMana {
        player: PlayerId(1),
        permanent: mountain,
    };
    let index = s
        .action_space()
        .actions
        .iter()
        .position(|a| a == &tap)
        .unwrap();
    let command = managym::decision::Command {
        command_id: "controlled-payment".into(),
        expected_revision: frame.revision,
        offer_id: frame.offers[index].id.0,
        object_preconditions: vec![],
    };
    let root = s.game().state.deterministic_hash();
    let mut first = s.game().clone();
    let mut replay = s.game().clone();
    for game in [&mut first, &mut replay] {
        game.execute_semantic_command(&command).unwrap();
        assert!(game.state.permanents[mountain].as_ref().unwrap().tapped);
        assert_eq!(game.state.players[0].mana_pool.total(), 3);
        assert_eq!(game.state.players[1].mana_pool.total(), 0);
    }
    assert_eq!(
        first.state.deterministic_hash(),
        replay.state.deterministic_hash()
    );
    assert_eq!(s.game().state.deterministic_hash(), root);
    assert!(!tapped(&s, mountain));
}

#[test]
fn monica_and_photon_cast_for_their_own_cost_and_keep_the_chosen_face() {
    use crate::support::{
        game::{move_card, move_from_library},
        inspect::permanent_of,
        play::{activate, fork_choosing},
    };
    use managym::state::{card::SpellProfile, zone::ZoneType};
    let mut s = five_color_unfunded_setup(&["Monica Rambeau", "Gray Ogre", "Think Twice"]);
    s.game_mut().mana_payment[0] = managym::state::player::ManaPayment::Auto;
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let card = move_from_library(&mut s, 0, "Monica Rambeau", ZoneType::Hand);
    let draw = move_from_library(&mut s, 0, "Think Twice", ZoneType::Hand);
    s.set_player_mana_pool(0, "8RWWU");
    s.game_mut().scenario_refresh_priority().unwrap();
    for (profile, name, price) in [
        (SpellProfile::Front, "Monica Rambeau", 3),
        (SpellProfile::BackFace, "Photon, Living Light", 5),
    ] {
        let mut branch = fork_choosing(
            &s,
            |a| matches!(a, Action::CastSpell { object, profile: chosen, .. } if *object == card && *chosen == profile),
        );
        let stacked = top_spell(&branch);
        assert_eq!(branch.game().state[stacked.object].name, name);
        assert_eq!(stacked.spent.mana().len(), price);
        settle(&mut branch);
        let permanent = permanent_of(&branch, card).unwrap();
        let object = card_of(&branch, permanent);
        assert_eq!(branch.game().state[object].name, name);
        assert_eq!(
            usize::from(
                branch.game().state[object]
                    .mana_value_cost()
                    .unwrap()
                    .mana_value
            ),
            price
        );
        if profile.is_front() {
            branch.set_player_mana_pool(0, "2RWW");
            branch.game_mut().scenario_refresh_priority().unwrap();
            activate(&mut branch, permanent, 0);
            settle(&mut branch);
            assert_eq!(card_of(&branch, permanent), object);
            assert_eq!(branch.game().state[object].name, "Photon, Living Light");
        }
        branch.set_player_mana_pool(0, "1U");
        branch.game_mut().scenario_refresh_priority().unwrap();
        cast_card(&mut branch, draw);
        settle(&mut branch);
        assert_eq!(branch.game().characteristics(ogre).pt(), (3, 3));
        assert_eq!(branch.game().characteristics(permanent).pt(), (5, 5));
        let grave = move_card(&mut branch, object, ZoneType::Graveyard);
        assert_eq!(branch.game().state[grave].name, "Monica Rambeau");
    }
}

use managym::state::game_object::{ObjectId, PermanentId, Target};

/// Take the teamwork option, choose `targets` in order, then tap `taps`.
fn cast_with_teamwork(
    s: &mut crate::support::game::Scenario,
    targets: &[PermanentId],
    taps: &[ObjectId],
) {
    choose(s, |a| matches!(a, Action::PayCost { .. }));
    for &target in targets {
        choose(
            s,
            |a| matches!(a, Action::ChooseTarget { target: Target::Permanent(p), .. } if *p == target),
        );
    }
    for &object in taps {
        choose(
            s,
            |a| matches!(a, Action::SelectCard { object: o, .. } if *o == object),
        );
    }
    // Spare creatures may still be tapped, so the selection stays open.
    if offers_teamwork(s) {
        choose(s, |a| matches!(a, Action::PayCost { .. }));
    }
}

#[test]
fn go_nuts_with_teamwork_chooses_both_and_maria_hill_trips_on_the_tap() {
    use crate::support::inspect::counters_of;
    use managym::state::permanent::CounterKind;
    let mut s = five_color_unfunded_setup(&["Go Nuts!", "Agent Maria Hill", "Gray Ogre"]);
    let maria = s.force_permanent_on_battlefield(0, "Agent Maria Hill");
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let foe = s.force_permanent_on_battlefield(1, "Gray Ogre");
    let card = force_new_card_in_hand(&mut s, 0, "Go Nuts!");
    s.set_player_mana_pool(0, "G");
    s.game_mut().scenario_refresh_priority().unwrap();
    cast_card(&mut s, card);
    let maria_object = card_of(&s, maria);
    let ogre_object = card_of(&s, ogre);
    cast_with_teamwork(&mut s, &[ogre, ogre, foe], &[maria_object, ogre_object]);
    settle(&mut s);
    assert!(tapped(&s, maria) && tapped(&s, ogre));
    assert_eq!(counters_of(&s, maria, CounterKind::PlusOnePlusOne), 1);
    assert_eq!(counters_of(&s, ogre, CounterKind::PlusOnePlusOne), 1);
    assert!(
        s.game().state.permanents[foe].is_none(),
        "the fight killed the opposing Ogre"
    );
}

type Table = crate::support::game::Scenario;

/// Whether the teamwork option is on offer right now.
fn offers_teamwork(s: &Table) -> bool {
    has_action(s, |a| matches!(a, Action::PayCost { .. }))
}

fn hand_card(s: &mut Table, name: &str, pool: &str) -> ObjectId {
    let card = force_new_card_in_hand(s, 0, name);
    s.set_player_mana_pool(0, pool);
    s.game_mut().scenario_refresh_priority().unwrap();
    cast_card(s, card);
    card
}

#[test]
fn maria_hill_ignores_taps_that_are_not_teamwork_and_declined_teamwork() {
    use crate::support::inspect::counters_of;
    use managym::state::permanent::CounterKind;
    let mut s = five_color_unfunded_setup(&["Go Nuts!", "Agent Maria Hill", "Hill Giant", "Gray Ogre"]);
    let maria = s.force_permanent_on_battlefield(0, "Agent Maria Hill");
    let ogre = s.force_permanent_on_battlefield(0, "Hill Giant");
    let foe = s.force_permanent_on_battlefield(1, "Gray Ogre");
    // Tapping only the Ogre (3 power) pays teamwork 3; Maria stays untapped.
    let before = s.snapshot();
    hand_card(&mut s, "Go Nuts!", "G");
    let ogre_object = card_of(&s, ogre);
    cast_with_teamwork(&mut s, &[ogre, ogre, foe], &[ogre_object]);
    settle(&mut s);
    assert!(tapped(&s, ogre) && !tapped(&s, maria));
    assert_eq!(counters_of(&s, maria, CounterKind::PlusOnePlusOne), 0);
    assert_eq!(counters_of(&s, ogre, CounterKind::PlusOnePlusOne), 1);
    s.restore(&before);
    // Declining teamwork chooses one mode and taps nothing.
    hand_card(&mut s, "Go Nuts!", "G");
    choose(&mut s, |a| matches!(a, Action::Decline { .. }));
    choose_mode(&mut s, 0);
    choose(&mut s, |a| {
        matches!(a, Action::ChooseTarget { target: Target::Permanent(p), .. } if *p == maria)
    });
    settle(&mut s);
    assert!(!tapped(&s, maria) && !tapped(&s, ogre));
    assert_eq!(counters_of(&s, maria, CounterKind::PlusOnePlusOne), 1);
    assert_eq!(counters_of(&s, foe, CounterKind::PlusOnePlusOne), 0);
}

/// A mana creature's tap cannot pay both teamwork and the spell's mana.
#[test]
fn teamwork_is_not_offered_when_the_mana_creature_must_pay_the_mana() {
    let mut s = five_color_unfunded_setup(&["Go Nuts!", "Llanowar Elves", "Runeclaw Bear", "Forest"]);
    s.force_permanent_on_battlefield(0, "Runeclaw Bear");
    let elves = s.force_permanent_on_battlefield(0, "Llanowar Elves");
    crate::support::game::clear_summoning_sickness(&mut s, elves);
    s.force_permanent_on_battlefield(1, "Runeclaw Bear");
    let before = s.snapshot();
    hand_card(&mut s, "Go Nuts!", "");
    assert!(!offers_teamwork(&s), "Elves must tap for {{G}}: only 2 power remains");
    s.restore(&before);
    s.force_permanent_on_battlefield(0, "Forest");
    hand_card(&mut s, "Go Nuts!", "");
    assert!(offers_teamwork(&s), "the Forest pays {{G}}, freeing the Elves");
}
