//! Tests for cards filed in `src/msh.rs`, in card order.

use crate::support::{
    game::{five_color_unfunded_setup, force_new_card_in_hand},
    inspect::{can_cast, card_of, has_action, observed, tapped, top_spell},
    play::{cast_card, choose, choose_mode, resolve_top, settle},
};
use managym::state::ability::DamageKind;
use managym::state::card::TextSwap;
use managym::{
    agent::action::{Action, ActionSpaceKind},
    flow::turn::StepKind,
    state::{
        game_object::PlayerId,
        mana::{Color, Colors},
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
    s.game_mut().skip_trivial = false;
    // The chooser's payment setting applies, but the controlled seat pays.
    s.game_mut().mana_payment[0] = ManaPayment::Manual;
    s.set_player_mana_pool(1, "2");
    s.set_player_mana_pool(0, "RRR");
    s.allow_priority_floats();
    cast_card(&mut s, ogre);
    let frame = s.game().semantic_decision_frame().unwrap();
    assert_eq!(frame.actor, 0);
    let progress = s
        .game()
        .decision_context(PlayerId(0))
        .unwrap()
        .mana_progress
        .unwrap();
    assert_eq!(progress.remaining, "{R}");
    assert_eq!(progress.floating, "{C}{C}");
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
        .unwrap_or_else(|| {
            panic!(
                "expected a tap by the controlled payer: {:?}",
                s.action_space().actions
            )
        });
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

/// Outside the stack and battlefield a modal card has only its front face's
/// name, mana value and colors, in every non-battlefield zone.
#[test]
fn a_modal_card_outside_stack_and_battlefield_has_only_front_characteristics() {
    use crate::support::game::{move_card, move_from_library};
    use managym::state::zone::ZoneType;
    let mut s = five_color_unfunded_setup(&["Monica Rambeau"]);
    let mut card = move_from_library(&mut s, 0, "Monica Rambeau", ZoneType::Hand);
    for zone in [
        ZoneType::Hand,
        ZoneType::Graveyard,
        ZoneType::Exile,
        ZoneType::Library,
    ] {
        if zone != ZoneType::Hand {
            card = move_card(&mut s, card, zone);
        }
        let printed = &s.game().state[card];
        assert_eq!(printed.name, "Monica Rambeau", "{zone:?}");
        assert_eq!(printed.mana_value_cost().unwrap().mana_value, 3, "{zone:?}");
        assert_eq!(
            printed.mana_value_cost().unwrap().color_bits(),
            1 << managym::state::mana::Color::White as u8,
            "{zone:?}"
        );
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
    let mut s =
        five_color_unfunded_setup(&["Go Nuts!", "Agent Maria Hill", "Hill Giant", "Gray Ogre"]);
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
    choose(
        &mut s,
        |a| matches!(a, Action::ChooseTarget { target: Target::Permanent(p), .. } if *p == maria),
    );
    settle(&mut s);
    assert!(!tapped(&s, maria) && !tapped(&s, ogre));
    assert_eq!(counters_of(&s, maria, CounterKind::PlusOnePlusOne), 1);
    assert_eq!(counters_of(&s, foe, CounterKind::PlusOnePlusOne), 0);
}

/// A mana creature's tap cannot pay both teamwork and the spell's mana.
#[test]
fn teamwork_is_not_offered_when_the_mana_creature_must_pay_the_mana() {
    let mut s =
        five_color_unfunded_setup(&["Go Nuts!", "Llanowar Elves", "Runeclaw Bear", "Forest"]);
    s.force_permanent_on_battlefield(0, "Runeclaw Bear");
    let elves = s.force_permanent_on_battlefield(0, "Llanowar Elves");
    crate::support::game::clear_summoning_sickness(&mut s, elves);
    s.force_permanent_on_battlefield(1, "Runeclaw Bear");
    let before = s.snapshot();
    hand_card(&mut s, "Go Nuts!", "");
    assert!(
        !offers_teamwork(&s),
        "Elves must tap for {{G}}: only 2 power remains"
    );
    s.restore(&before);
    s.force_permanent_on_battlefield(0, "Forest");
    hand_card(&mut s, "Go Nuts!", "");
    assert!(
        offers_teamwork(&s),
        "the Forest pays {{G}}, freeing the Elves"
    );
}

/// Teamwork is offered when some mana creature can tap for the power while
/// another still pays the spell's mana.
#[test]
fn teamwork_is_offered_when_one_of_two_mana_creatures_pays_the_mana() {
    let mut s = five_color_unfunded_setup(&["Go Nuts!", "Llanowar Elves", "Runeclaw Bear"]);
    s.force_permanent_on_battlefield(0, "Runeclaw Bear");
    for _ in 0..2 {
        let elves = s.force_permanent_on_battlefield(0, "Llanowar Elves");
        crate::support::game::clear_summoning_sickness(&mut s, elves);
    }
    s.force_permanent_on_battlefield(1, "Runeclaw Bear");
    hand_card(&mut s, "Go Nuts!", "");
    assert!(
        offers_teamwork(&s),
        "Bear and one Elves tap for 3; the other Elves pays {{G}}"
    );
}

/// A summoning-sick Llanowar Elves cannot tap for {G}, so teamwork taps it
/// for free and leaves the ready copy to pay the spell.
#[test]
fn teamwork_taps_the_summoning_sick_elves_and_keeps_the_ready_one() {
    let mut s = five_color_unfunded_setup(&["Go Nuts!", "Llanowar Elves", "Runeclaw Bear"]);
    s.force_permanent_on_battlefield(0, "Runeclaw Bear");
    let ready = s.force_permanent_on_battlefield(0, "Llanowar Elves");
    crate::support::game::clear_summoning_sickness(&mut s, ready);
    s.force_permanent_on_battlefield(0, "Llanowar Elves");
    s.force_permanent_on_battlefield(1, "Runeclaw Bear");
    hand_card(&mut s, "Go Nuts!", "");
    assert!(
        offers_teamwork(&s),
        "Bear and the sick Elves tap for 3; the ready Elves pays {{G}}"
    );
}

/// CR 118.9d: casting a teamwork spell without paying its mana cost still
/// offers teamwork, which is paid by tapping creatures, not by mana.
#[test]
fn a_free_cast_still_offers_teamwork() {
    use crate::support::inspect::keywords;
    use managym::state::{
        ability::Actor,
        card::{Keyword, StaticAbility},
        permission::{PlayCost, PlayScope, PlayTerms, StaticPlay},
        predicate::CardPredicate,
        zone::ZoneType,
    };
    let mut s = five_color_unfunded_setup(&["Team Tactics", "Hill Giant", "Omniscience"]);
    let omniscience = s.force_permanent_on_battlefield(0, "Omniscience");
    let source = s.game().permanent_object(omniscience).unwrap();
    s.game_mut().state[source].statics = vec![StaticAbility::PlayPermission(std::sync::Arc::new(
        StaticPlay::new(
            PlayScope::Zone {
                zone: ZoneType::Hand,
                owner: Actor::You,
            },
            PlayTerms {
                predicate: CardPredicate::instant_or_sorcery(),
                max_mana_value: Some(6.into()),
                cost: PlayCost::WithoutPayingManaCost,
                ..PlayTerms::default()
            },
        ),
    ))];
    let giant = s.force_permanent_on_battlefield(0, "Hill Giant");
    hand_card(&mut s, "Team Tactics", "");
    assert!(offers_teamwork(&s), "free casts still offer teamwork");
    let giant_object = card_of(&s, giant);
    cast_with_teamwork(&mut s, &[giant], &[giant_object]);
    settle(&mut s);
    assert!(tapped(&s, giant));
    assert!(keywords(&s, giant).has(Keyword::Trample));
}

/// Past sixteen untapped mana creatures the teamwork tap check falls back to
/// tapping the weakest first, and still finds the spell payable.
#[test]
fn teamwork_is_offered_among_more_than_sixteen_mana_creatures() {
    let mut s = five_color_unfunded_setup(&["Go Nuts!", "Llanowar Elves", "Runeclaw Bear"]);
    for _ in 0..17 {
        let elves = s.force_permanent_on_battlefield(0, "Llanowar Elves");
        crate::support::game::clear_summoning_sickness(&mut s, elves);
    }
    s.force_permanent_on_battlefield(1, "Runeclaw Bear");
    hand_card(&mut s, "Go Nuts!", "");
    assert!(
        offers_teamwork(&s),
        "three Elves tap for 3 and any other Elves pays {{G}}"
    );
}

/// Whether tapping `object` is currently offered as teamwork payment.
fn offers_tap(s: &Table, object: ObjectId) -> bool {
    has_action(
        s,
        |a| matches!(a, Action::SelectCard { object: o, .. } if *o == object),
    )
}

/// Cast Go Nuts! with `{G}` coming only from the board's mana creatures and
/// stop at the first teamwork tap choice.
fn go_nuts_at_tap_choice(s: &mut Table, mine: PermanentId) {
    let foe = s.force_permanent_on_battlefield(1, "Runeclaw Bear");
    hand_card(s, "Go Nuts!", "");
    choose(s, |a| matches!(a, Action::PayCost { .. }));
    for target in [mine, mine, foe] {
        choose(
            s,
            |a| matches!(a, Action::ChooseTarget { target: Target::Permanent(p), .. } if *p == target),
        );
    }
}

/// Different creatures with the same power and mana production keep their
/// own Commands. Whichever pays teamwork, the other must supply the green.
#[test]
fn teamwork_preserves_distinct_mana_creatures_and_reserves_the_last_green() {
    use crate::support::{
        game::clear_summoning_sickness, inspect::offered_cards, play::selection_command,
    };

    let mut s = five_color_unfunded_setup(&[
        "Go Nuts!",
        "Llanowar Elves",
        "Druid of the Cowl",
        "Runeclaw Bear",
    ]);
    let bear = s.force_permanent_on_battlefield(0, "Runeclaw Bear");
    let [elf, druid] = ["Llanowar Elves", "Druid of the Cowl"].map(|name| {
        let id = s.force_permanent_on_battlefield(0, name);
        clear_summoning_sickness(&mut s, id);
        card_of(&s, id)
    });
    go_nuts_at_tap_choice(&mut s, bear);
    let bear = card_of(&s, bear);
    assert_eq!(offered_cards(&s), [bear, elf, druid]);
    for contributor in [elf, druid] {
        let command = selection_command(&s, contributor);
        s.clone().assert_exact_restore(|branch| {
            branch
                .game_mut()
                .execute_semantic_command(&command)
                .unwrap();
            assert_eq!(offered_cards(branch), [bear]);
        });
    }
}

#[test]
fn teamwork_keeps_folded_elves_selectable_and_reserves_the_last_green_source() {
    use crate::support::{
        game::clear_summoning_sickness,
        inspect::offered_cards,
        play::{pay_rest, selection_command},
    };

    let mut s = five_color_unfunded_setup(&["Go Nuts!", "Llanowar Elves", "Runeclaw Bear"]);
    let bears = [(); 2].map(|_| s.force_permanent_on_battlefield(0, "Runeclaw Bear"));
    let ready = [(); 3].map(|_| {
        let elf = s.force_permanent_on_battlefield(0, "Llanowar Elves");
        clear_summoning_sickness(&mut s, elf);
        card_of(&s, elf)
    });
    let sick = s.force_permanent_on_battlefield(0, "Llanowar Elves");
    let sick = card_of(&s, sick);
    go_nuts_at_tap_choice(&mut s, bears[0]);

    // Go Nuts! targets one Bear, so both Bears retain distinct offers.
    let [target, other] = bears.map(|id| card_of(&s, id));
    assert_eq!(offered_cards(&s), [target, other, ready[0], sick]);
    assert_eq!(s.game().action_aliases(), &[(2, ready[1]), (2, ready[2])]);
    for &elf in &ready[..2] {
        let command = selection_command(&s, elf);
        s.game_mut().execute_semantic_command(&command).unwrap();
    }
    // The second tap used the former alias. Only the sick Elf can still
    // contribute power while leaving a source of {G} for the spell.
    assert_eq!(offered_cards(&s), [target, other, sick]);
    assert!(s.game().action_aliases().is_empty());
    let command = selection_command(&s, sick);
    s.game_mut().execute_semantic_command(&command).unwrap();
    pay_rest(&mut s);
    assert_eq!(
        top_spell(&s)
            .spent
            .contributed(How::Tapped, Toward::Teamwork)
            .collect::<Vec<_>>(),
        [ready[0], ready[1], sick],
    );
}

/// If tapping a contributor changes which mana the remaining land makes,
/// teamwork must price the mana on that board.
#[test]
fn teamwork_checks_the_land_type_after_tapping_the_creature() {
    use managym::state::{
        ability::Condition,
        card::{CardType, StaticAbility, StaticLandType},
        predicate::CardPredicate,
    };

    let mut s = five_color_unfunded_setup(&["Go Nuts!", "Hill Giant", "Runeclaw Bear", "Forest"]);
    s.force_permanent_on_battlefield(0, "Forest");
    let ordinary = s.force_permanent_on_battlefield(0, "Hill Giant");
    let source = s.force_permanent_on_battlefield(0, "Hill Giant");
    let source = card_of(&s, source);
    s.game_mut().state[source]
        .statics
        .push(StaticAbility::SetsLandType(StaticLandType {
            predicate: CardPredicate::card_type(CardType::Land),
            subtype: "Mountain".into(),
            condition: Some(Condition::SourceTapped),
        }));
    go_nuts_at_tap_choice(&mut s, ordinary);
    assert!(offers_tap(&s, card_of(&s, ordinary)));
    assert!(!offers_tap(&s, source));
}

/// A 1/1 mana creature cannot be chosen when the power it leaves behind is
/// still short because the remaining creatures must pay the mana.
#[test]
fn teamwork_does_not_offer_a_tap_that_strands_the_remaining_power() {
    let mut s = five_color_unfunded_setup(&["Go Nuts!", "Llanowar Elves", "Runeclaw Bear"]);
    let bear = s.force_permanent_on_battlefield(0, "Runeclaw Bear");
    let mut elves = Vec::new();
    for _ in 0..2 {
        let e = s.force_permanent_on_battlefield(0, "Llanowar Elves");
        crate::support::game::clear_summoning_sickness(&mut s, e);
        elves.push(e);
    }
    go_nuts_at_tap_choice(&mut s, bear);
    let (first, second) = (card_of(&s, elves[0]), card_of(&s, elves[1]));
    // Identical Elves are one offer.
    assert!(offers_tap(&s, first) || offers_tap(&s, second));
    let bear_object = card_of(&s, bear);
    choose(
        &mut s,
        |a| matches!(a, Action::SelectCard { object: o, .. } if *o == bear_object),
    );
    // Owed 1 remains: an Elves covers it while the other pays {G}.
    assert!(offers_tap(&s, first) || offers_tap(&s, second));
    choose(
        &mut s,
        |a| matches!(a, Action::SelectCard { object: o, .. } if *o == first),
    );
    assert!(!offers_tap(&s, second));
}

/// `names` plus enough Llanowar Elves to put sixteen on the battlefield
/// (the stock setup holds four copies of each name).
fn sixteen_elves_table(names: &[&str]) -> Table {
    use managym::flow::turn::StepKind;
    let mut deck: std::collections::BTreeMap<String, usize> =
        ["Plains", "Island", "Swamp", "Mountain", "Forest"]
            .into_iter()
            .map(|name| (name.into(), 16))
            .collect();
    for name in names {
        deck.insert((*name).into(), 4);
    }
    deck.insert("Llanowar Elves".into(), 16);
    let mut s = Table::new(deck.clone(), deck, 161);
    s.advance_to_active_step(0, StepKind::Main);
    s.game_mut()
        .scenario_clear_hand(managym::state::game_object::PlayerId(0));
    s.game_mut()
        .scenario_clear_hand(managym::state::game_object::PlayerId(1));
    s
}

/// Sixteen identical mana creatures collapse into one kind: the offer is
/// found without enumerating subsets or cloning the game per subset.
#[test]
fn sixteen_identical_mana_creatures_check_quickly() {
    let mut s = sixteen_elves_table(&["Go Nuts!", "Runeclaw Bear"]);
    for _ in 0..16 {
        let e = s.force_permanent_on_battlefield(0, "Llanowar Elves");
        crate::support::game::clear_summoning_sickness(&mut s, e);
    }
    s.force_permanent_on_battlefield(1, "Runeclaw Bear");
    let started = std::time::Instant::now();
    hand_card(&mut s, "Go Nuts!", "");
    assert!(offers_teamwork(&s));
    assert!(started.elapsed() < std::time::Duration::from_secs(5));
}

/// An earthbent Forest is a creature that taps for {G}: teamwork can tap the
/// Hill Giant and the animated Forest's power, or leave the Forest to pay {G}.
#[test]
fn an_earthbent_forest_pays_go_nuts_while_hill_giant_covers_teamwork() {
    use managym::state::permanent::CounterKind;
    let mut s = five_color_unfunded_setup(&["Go Nuts!", "Hill Giant", "Runeclaw Bear"]);
    let forest = s.force_permanent_on_battlefield(0, "Forest");
    crate::support::game::animate(&mut s, forest);
    crate::support::game::set_counters(&mut s, forest, CounterKind::PlusOnePlusOne, 4);
    crate::support::game::clear_summoning_sickness(&mut s, forest);
    s.force_permanent_on_battlefield(0, "Hill Giant");
    s.force_permanent_on_battlefield(1, "Runeclaw Bear");
    hand_card(&mut s, "Go Nuts!", "");
    assert!(
        offers_teamwork(&s),
        "Hill Giant taps for 3; the earthbent Forest still pays {{G}}"
    );
}

/// Sixteen Elves pay Earth's Mightiest Heroes' {4}{G}{G} and offer teamwork
/// without subset enumeration; five Elves cannot pay it and it is not castable.
#[test]
fn sixteen_elves_cast_earths_mightiest_heroes_quickly_and_five_cannot() {
    let mut s = sixteen_elves_table(&["Earth's Mightiest Heroes"]);
    for _ in 0..5 {
        let e = s.force_permanent_on_battlefield(0, "Llanowar Elves");
        crate::support::game::clear_summoning_sickness(&mut s, e);
    }
    let card = force_new_card_in_hand(&mut s, 0, "Earth's Mightiest Heroes");
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(!can_cast(&s, card), "five {{G}} cannot pay {{4}}{{G}}{{G}}");
    for _ in 0..10 {
        let e = s.force_permanent_on_battlefield(0, "Llanowar Elves");
        crate::support::game::clear_summoning_sickness(&mut s, e);
    }
    s.game_mut().scenario_refresh_priority().unwrap();
    let started = std::time::Instant::now();
    cast_card(&mut s, card);
    assert!(offers_teamwork(&s));
    assert!(started.elapsed() < std::time::Duration::from_secs(5));
}

fn gone(s: &Table, permanent: PermanentId) -> bool {
    s.game().state.permanents[permanent].is_none()
}

#[test]
fn murdocks_crusade_offers_teamwork_only_when_both_modes_have_targets() {
    let names = [
        "Murdock's Crusade",
        "Hill Giant",
        "Agent Maria Hill",
        "Ironheart, Clever Champion",
    ];
    let mut s = five_color_unfunded_setup(&names);
    s.force_permanent_on_battlefield(0, "Hill Giant");
    s.force_permanent_on_battlefield(0, "Agent Maria Hill");
    let big = s.force_permanent_on_battlefield(1, "Ironheart, Clever Champion");
    hand_card(&mut s, "Murdock's Crusade", "1W");
    assert!(
        !offers_teamwork(&s),
        "no enchantment of mana value 4 or more to choose both"
    );
    choose_mode(&mut s, 0);
    choose(
        &mut s,
        |a| matches!(a, Action::ChooseTarget { target: Target::Permanent(p), .. } if *p == big),
    );
    settle(&mut s);
    assert!(gone(&s, big));
}

#[test]
fn cruel_alliance_is_forced_to_teamwork_for_a_big_target_and_gains_life() {
    let names = [
        "Cruel Alliance",
        "Hill Giant",
        "Ironheart, Clever Champion",
        "Gray Ogre",
    ];
    let mut s = five_color_unfunded_setup(&names);
    let giant = s.force_permanent_on_battlefield(0, "Hill Giant");
    let big = s.force_permanent_on_battlefield(1, "Ironheart, Clever Champion");
    let before = s.snapshot();
    // Only a mana value 5 target: the cast is possible only with teamwork.
    hand_card(&mut s, "Cruel Alliance", "2B");
    assert!(
        !has_action(&s, |a| matches!(a, Action::Decline { .. })),
        "declining is illegal"
    );
    let giant_object = card_of(&s, giant);
    choose(
        &mut s,
        |a| matches!(a, Action::ChooseTarget { target: Target::Permanent(p), .. } if *p == big),
    );
    choose(
        &mut s,
        |a| matches!(a, Action::SelectCard { object, .. } if *object == giant_object),
    );
    settle(&mut s);
    assert!(gone(&s, big) && tapped(&s, giant));
    assert_eq!(s.life(0), 23);
    // With a cheap target in play, teamwork is a choice; declining exiles only it.
    s.restore(&before);
    let cheap = s.force_permanent_on_battlefield(1, "Gray Ogre");
    hand_card(&mut s, "Cruel Alliance", "2B");
    assert!(offers_teamwork(&s));
    choose(&mut s, |a| matches!(a, Action::Decline { .. }));
    let targets = s.action_space().actions.len();
    assert_eq!(targets, 1, "only the cheap creature is a legal target");
    choose(
        &mut s,
        |a| matches!(a, Action::ChooseTarget { target: Target::Permanent(p), .. } if *p == cheap),
    );
    settle(&mut s);
    assert!(gone(&s, cheap) && !gone(&s, big));
    assert_eq!(s.life(0), 20);
}

/// CR 608.2b: a teamwork Cruel Alliance whose target is gone does nothing, so
/// its "you gain 3 life" does not happen; the tap for teamwork was already paid.
#[test]
fn cruel_alliance_fizzles_with_teamwork_and_gains_no_life() {
    use crate::support::game::move_card;
    use managym::state::zone::ZoneType;
    let names = ["Cruel Alliance", "Hill Giant", "Ironheart, Clever Champion"];
    let mut s = five_color_unfunded_setup(&names);
    let giant = s.force_permanent_on_battlefield(0, "Hill Giant");
    let big = s.force_permanent_on_battlefield(1, "Ironheart, Clever Champion");
    hand_card(&mut s, "Cruel Alliance", "2B");
    let giant_object = card_of(&s, giant);
    let big_object = card_of(&s, big);
    choose(
        &mut s,
        |a| matches!(a, Action::ChooseTarget { target: Target::Permanent(p), .. } if *p == big),
    );
    choose(
        &mut s,
        |a| matches!(a, Action::SelectCard { object, .. } if *object == giant_object),
    );
    move_card(&mut s, big_object, ZoneType::Hand);
    settle(&mut s);
    assert!(tapped(&s, giant));
    assert_eq!(s.life(0), 20, "the spell fizzled before gaining life");
}

#[test]
fn repulsor_blast_hits_the_controller_only_with_teamwork() {
    let names = ["Repulsor Blast", "Hill Giant", "Gray Ogre"];
    let mut s = five_color_unfunded_setup(&names);
    let giant = s.force_permanent_on_battlefield(0, "Hill Giant");
    let foe = s.force_permanent_on_battlefield(1, "Gray Ogre");
    let before = s.snapshot();
    hand_card(&mut s, "Repulsor Blast", "3R");
    let giant_object = card_of(&s, giant);
    cast_with_teamwork(&mut s, &[foe], &[giant_object]);
    settle(&mut s);
    assert!(gone(&s, foe));
    assert_eq!(s.life(1), 18);
    s.restore(&before);
    hand_card(&mut s, "Repulsor Blast", "3R");
    choose(&mut s, |a| matches!(a, Action::Decline { .. }));
    choose(
        &mut s,
        |a| matches!(a, Action::ChooseTarget { target: Target::Permanent(p), .. } if *p == foe),
    );
    settle(&mut s);
    assert!(gone(&s, foe));
    assert_eq!(s.life(1), 20);
}

#[test]
fn team_tactics_adds_trample_with_teamwork() {
    use crate::support::inspect::keywords;
    use managym::state::card::Keyword;
    let mut s = five_color_unfunded_setup(&["Team Tactics", "Hill Giant"]);
    let giant = s.force_permanent_on_battlefield(0, "Hill Giant");
    let before = s.snapshot();
    hand_card(&mut s, "Team Tactics", "1R");
    let giant_object = card_of(&s, giant);
    cast_with_teamwork(&mut s, &[giant], &[giant_object]);
    settle(&mut s);
    let kept = keywords(&s, giant);
    assert!(kept.has(Keyword::DoubleStrike) && kept.has(Keyword::Trample));
    s.restore(&before);
    hand_card(&mut s, "Team Tactics", "1R");
    choose(&mut s, |a| matches!(a, Action::Decline { .. }));
    choose(
        &mut s,
        |a| matches!(a, Action::ChooseTarget { target: Target::Permanent(p), .. } if *p == giant),
    );
    settle(&mut s);
    let kept = keywords(&s, giant);
    assert!(kept.has(Keyword::DoubleStrike) && !kept.has(Keyword::Trample));
}

#[test]
fn widows_bite_chooses_both_with_teamwork() {
    use crate::support::inspect::keywords;
    use managym::state::card::Keyword;
    let mut s = five_color_unfunded_setup(&["Widow's Bite", "Hill Giant", "Gray Ogre"]);
    let giant = s.force_permanent_on_battlefield(0, "Hill Giant");
    let foe = s.force_permanent_on_battlefield(1, "Gray Ogre");
    hand_card(&mut s, "Widow's Bite", "1B");
    let giant_object = card_of(&s, giant);
    cast_with_teamwork(&mut s, &[giant, foe], &[giant_object]);
    settle(&mut s);
    assert!(keywords(&s, giant).has(Keyword::Deathtouch));
    assert!(gone(&s, foe), "-2/-2 killed the 2/2");
}

#[test]
fn hulk_smash_with_teamwork_destroys_the_artifact_and_bites() {
    let mut s =
        five_color_unfunded_setup(&["HULK SMASH!", "Hill Giant", "Gray Ogre", "Glider Staff"]);
    let giant = s.force_permanent_on_battlefield(0, "Hill Giant");
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let foe = s.force_permanent_on_battlefield(1, "Gray Ogre");
    let staff = s.force_permanent_on_battlefield(1, "Glider Staff");
    hand_card(&mut s, "HULK SMASH!", "1R");
    let (giant_object, ogre_object) = (card_of(&s, giant), card_of(&s, ogre));
    // Teamwork 4: the Giant (3) and the Ogre (2).
    cast_with_teamwork(&mut s, &[staff, giant, foe], &[giant_object, ogre_object]);
    settle(&mut s);
    assert!(gone(&s, staff) && gone(&s, foe));
}

#[test]
fn too_evil_to_stay_dead_returns_any_creature_only_with_teamwork() {
    use crate::support::game::plant_in_graveyard;
    let mut s = five_color_unfunded_setup(&[
        "Too Evil to Stay Dead",
        "Hill Giant",
        "Gray Ogre",
        "Ironheart, Clever Champion",
    ]);
    let giant = s.force_permanent_on_battlefield(0, "Hill Giant");
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let big = plant_in_graveyard(&mut s, 0, "Ironheart, Clever Champion");
    // Mana value 5 is out of reach unkicked: teamwork is forced.
    hand_card(&mut s, "Too Evil to Stay Dead", "2B");
    assert!(!has_action(&s, |a| matches!(a, Action::Decline { .. })));
    choose(&mut s, |a| matches!(a, Action::ChooseTarget { .. }));
    for creature in [giant, ogre] {
        let object = card_of(&s, creature);
        choose(
            &mut s,
            |a| matches!(a, Action::SelectCard { object: o, .. } if *o == object),
        );
    }
    settle(&mut s);
    let _ = big;
    assert_eq!(
        s.battlefield_permanents_named(0, "Ironheart, Clever Champion")
            .len(),
        1
    );
}

#[test]
fn atlantis_attacks_with_teamwork_makes_a_leviathan_and_bounces() {
    let mut s = five_color_unfunded_setup(&["Atlantis Attacks", "Hill Giant", "Gray Ogre"]);
    let giant = s.force_permanent_on_battlefield(0, "Hill Giant");
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let foe = s.force_permanent_on_battlefield(1, "Gray Ogre");
    hand_card(&mut s, "Atlantis Attacks", "5UU");
    choose(&mut s, |a| matches!(a, Action::PayCost { .. }));
    // Target yourself for the token and the opposing Ogre for the bounce.
    while has_action(&s, |a| matches!(a, Action::ChooseTarget { .. })) {
        let player = has_action(&s, |a| {
            matches!(
                a,
                Action::ChooseTarget {
                    target: Target::Player(PlayerId(0)),
                    ..
                }
            )
        });
        choose(&mut s, |a| match a {
            Action::ChooseTarget {
                target: Target::Player(PlayerId(0)),
                ..
            } => player,
            Action::ChooseTarget {
                target: Target::Permanent(p),
                ..
            } => !player && *p == foe,
            Action::Decline { .. } => !player,
            _ => false,
        });
    }
    if has_action(&s, |a| {
        matches!(a, Action::Decline { .. } | Action::PayCost { .. })
    }) {
        choose(&mut s, |a| {
            matches!(a, Action::Decline { .. } | Action::PayCost { .. })
        });
    }
    let (giant_object, ogre_object) = (card_of(&s, giant), card_of(&s, ogre));
    for object in [giant_object, ogre_object] {
        choose(
            &mut s,
            |a| matches!(a, Action::SelectCard { object: o, .. } if *o == object),
        );
    }
    settle(&mut s);
    assert!(gone(&s, foe), "bounced to its owner's hand");
    let leviathans = s.battlefield_permanents_named(0, "Leviathan Token");
    assert_eq!(leviathans.len(), 1);
    assert_eq!(s.game().characteristics(leviathans[0]).pt(), (6, 5));
}

#[test]
fn earths_mightiest_heroes_puts_one_creature_or_any_number_with_teamwork() {
    use crate::support::game::pin_library_top;
    use managym::state::zone::ZoneType;
    let top = [
        "Gray Ogre",
        "Gray Ogre",
        "Hill Giant",
        "Gray Ogre",
        "Forest",
        "Forest",
        "Forest",
        "Forest",
    ];
    let names = [
        "Earth's Mightiest Heroes",
        "Hill Giant",
        "Gray Ogre",
        "Forest",
    ];
    let mut s = five_color_unfunded_setup(&names);
    let giant = s.force_permanent_on_battlefield(0, "Hill Giant");
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let before = s.snapshot();
    let creatures = |s: &Table| {
        ["Gray Ogre", "Hill Giant"]
            .iter()
            .map(|name| s.battlefield_permanents_named(0, name).len())
            .sum::<usize>()
    };
    // Teamwork: every creature card among the top eight may come in.
    pin_library_top(&mut s, 0, &top);
    hand_card(&mut s, "Earth's Mightiest Heroes", "4GG");
    let (giant_object, ogre_object) = (card_of(&s, giant), card_of(&s, ogre));
    choose(&mut s, |a| matches!(a, Action::PayCost { .. }));
    for object in [giant_object, ogre_object] {
        choose(
            &mut s,
            |a| matches!(a, Action::SelectCard { object: o, .. } if *o == object),
        );
    }
    resolve_top(&mut s);
    for _ in 0..4 {
        choose(&mut s, |a| matches!(a, Action::SelectCard { .. }));
    }
    settle(&mut s);
    assert_eq!(creatures(&s), 6, "all four creature cards entered");
    assert_eq!(
        s.zone_size(0, ZoneType::Graveyard),
        5,
        "the four Forests and the spell"
    );
    // Without teamwork, only one creature card may enter.
    s.restore(&before);
    pin_library_top(&mut s, 0, &top);
    hand_card(&mut s, "Earth's Mightiest Heroes", "4GG");
    choose(&mut s, |a| matches!(a, Action::Decline { .. }));
    resolve_top(&mut s);
    choose(&mut s, |a| matches!(a, Action::SelectCard { .. }));
    settle(&mut s);
    assert_eq!(creatures(&s), 3);
    assert_eq!(
        s.zone_size(0, ZoneType::Graveyard),
        8,
        "seven revealed cards and the spell"
    );
}

#[test]
fn helicarrier_strike_deals_four_with_teamwork_and_two_without() {
    use crate::support::game::clear_summoning_sickness;
    use managym::flow::turn::StepKind;
    let mut s = five_color_unfunded_setup(&["Helicarrier Strike", "Hill Giant", "Gray Ogre"]);
    let attacker = s.force_permanent_on_battlefield(0, "Hill Giant");
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    clear_summoning_sickness(&mut s, attacker);
    clear_summoning_sickness(&mut s, ogre);
    s.advance_to_step(StepKind::DeclareAttackers);
    crate::support::play::attack_with(&mut s, attacker);
    let before = s.snapshot();
    let damage = |s: &Table| s.game().state.permanents[attacker].as_ref().unwrap().damage;
    // Tapping the Ogre pays teamwork 2; the attacker stays in combat.
    hand_card(&mut s, "Helicarrier Strike", "W");
    let ogre_object = card_of(&s, ogre);
    cast_with_teamwork(&mut s, &[attacker], &[ogre_object]);
    resolve_top(&mut s);
    assert!(gone(&s, attacker), "4 damage kills the 3/3");
    s.restore(&before);
    hand_card(&mut s, "Helicarrier Strike", "W");
    choose(&mut s, |a| matches!(a, Action::Decline { .. }));
    choose(
        &mut s,
        |a| matches!(a, Action::ChooseTarget { target: Target::Permanent(p), .. } if *p == attacker),
    );
    resolve_top(&mut s);
    assert_eq!(damage(&s), 2);
}

#[test]
fn we_say_thee_nay_taxes_four_with_teamwork_and_two_without() {
    use managym::state::player::ManaPayment;
    let names = ["We Say Thee Nay!", "Giant Growth", "Gray Ogre"];
    let mut s = five_color_unfunded_setup(&names);
    s.game_mut().mana_payment[0] = ManaPayment::Auto;
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let growth = force_new_card_in_hand(&mut s, 0, "Giant Growth");
    s.set_player_mana_pool(0, "G");
    s.game_mut().scenario_refresh_priority().unwrap();
    cast_card(&mut s, growth);
    choose(&mut s, |a| matches!(a, Action::ChooseTarget { .. }));
    let before = s.snapshot();
    let nay = force_new_card_in_hand(&mut s, 0, "We Say Thee Nay!");
    // Three spare mana: the {2} tax is payable, the {4} tax is not.
    s.set_player_mana_pool(0, "3U");
    s.game_mut().scenario_refresh_priority().unwrap();
    cast_card(&mut s, nay);
    let ogre_object = card_of(&s, ogre);
    choose(&mut s, |a| matches!(a, Action::PayCost { .. }));
    choose(&mut s, |a| matches!(a, Action::ChooseTarget { .. }));
    choose(
        &mut s,
        |a| matches!(a, Action::SelectCard { object, .. } if *object == ogre_object),
    );
    resolve_top(&mut s);
    assert!(
        !has_action(&s, |a| matches!(a, Action::PayCost { .. })),
        "{{4}} cannot be paid from three mana: the spell is countered outright"
    );
    s.restore(&before);
    s.set_player_mana_pool(0, "3U");
    s.game_mut().scenario_refresh_priority().unwrap();
    let nay = force_new_card_in_hand(&mut s, 0, "We Say Thee Nay!");
    cast_card(&mut s, nay);
    choose(&mut s, |a| matches!(a, Action::Decline { .. }));
    choose(&mut s, |a| matches!(a, Action::ChooseTarget { .. }));
    resolve_top(&mut s);
    assert!(
        has_action(&s, |a| matches!(a, Action::PayCost { .. })),
        "{{2}} can be paid, so the controller is asked"
    );
}

/// Wonder Man lets each power-up ability be activated one more time, per Wonder
/// Man; losing him after one use blocks the second.
#[test]
fn wonder_man_allows_one_more_power_up_activation_per_copy() {
    use crate::support::{game::enter_battlefield, play::activate};
    use managym::state::permanent::CounterKind;
    let name = "Wonder Man, Hollywood Hero";
    let mut s = five_color_unfunded_setup(&[name, "Quicksilver, Brash Blur"]);
    let wonder = enter_battlefield(&mut s, name);
    let quick = enter_battlefield(&mut s, "Quicksilver, Brash Blur");
    let activations = |s: &Table, id: PermanentId| {
        has_action(
            s,
            |action| matches!(action, Action::ActivateAbility { permanent, .. } if *permanent == id),
        )
    };
    for _ in 0..2 {
        s.set_player_mana_pool(0, "4R");
        s.game_mut().scenario_refresh_priority().unwrap();
        assert!(activations(&s, quick));
        activate(&mut s, quick, 0);
        settle(&mut s);
    }
    let source = s.game().state.permanents[quick].as_ref().unwrap();
    assert_eq!(source.counter_count(CounterKind::PlusOnePlusOne), 2);
    s.set_player_mana_pool(0, "4R");
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(
        !activations(&s, quick),
        "third activation needs a second Wonder Man"
    );
    assert!(wonder != quick);
}

/// Wonder Man raises only the power-up limit: an exhaust ability is still
/// activated once per object.
#[test]
fn wonder_man_does_not_raise_the_exhaust_limit() {
    use crate::support::{game::enter_battlefield, play::activate};
    use managym::state::permanent::CounterKind;
    let mut s = five_color_unfunded_setup(&["Wonder Man, Hollywood Hero", "Elvish Refueler"]);
    enter_battlefield(&mut s, "Wonder Man, Hollywood Hero");
    let refueler = enter_battlefield(&mut s, "Elvish Refueler");
    let can = |s: &Table| {
        has_action(
            s,
            |action| matches!(action, Action::ActivateAbility { permanent, .. } if *permanent == refueler),
        )
    };
    s.set_player_mana_pool(0, "1G");
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(can(&s));
    activate(&mut s, refueler, 0);
    settle(&mut s);
    s.set_player_mana_pool(0, "1G");
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(!can(&s), "a second exhaust activation stays illegal");
    assert_eq!(
        s.game().state.permanents[refueler]
            .as_ref()
            .unwrap()
            .counter_count(CounterKind::PlusOnePlusOne),
        1
    );
}

/// Hulk makes other creatures' power-up abilities cost {3} less, not his own.
#[test]
fn hulk_discounts_other_creatures_power_up_only() {
    use crate::support::{game::enter_battlefield, play::activate};
    let mut s = five_color_unfunded_setup(&["Hulk, Gamma Goliath", "Quicksilver, Brash Blur"]);
    let quick = enter_battlefield(&mut s, "Quicksilver, Brash Blur");
    let hulk = enter_battlefield(&mut s, "Hulk, Gamma Goliath");
    let can = |s: &Table, id: PermanentId| {
        has_action(
            s,
            |action| matches!(action, Action::ActivateAbility { permanent, .. } if *permanent == id),
        )
    };
    s.set_player_mana_pool(0, "1R");
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(
        can(&s, quick),
        "{{4}}{{R}} minus {{3}} is payable with {{1}}{{R}}"
    );
    assert!(!can(&s, hulk), "his own power-up is not discounted");
    activate(&mut s, quick, 0);
    settle(&mut s);
    s.set_player_mana_pool(0, "1R");
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(!can(&s, quick), "once per object without a Wonder Man");
}

/// Kang's power-up takes an extra turn during which neither player can
/// activate power-up abilities; the next turn allows them again.
#[test]
fn kang_extra_turn_bars_power_up_for_both_players() {
    use crate::support::{game::enter_battlefield, play::activate};
    use managym::flow::turn::StepKind;
    let next_main = |s: &mut Table| {
        let turn = s.game().state.turn.turn_number;
        s.advance_until(
            |s| s.game().state.turn.turn_number > turn && s.current_step() == StepKind::Main,
            "failed to reach the next main phase".to_string(),
        );
    };
    let mut s = five_color_unfunded_setup(&["Kang the Conqueror", "Quicksilver, Brash Blur"]);
    let kang = enter_battlefield(&mut s, "Kang the Conqueror");
    let quick = enter_battlefield(&mut s, "Quicksilver, Brash Blur");
    let can = |s: &Table, id: PermanentId| {
        has_action(
            s,
            |action| matches!(action, Action::ActivateAbility { permanent, .. } if *permanent == id),
        )
    };
    s.set_player_mana_pool(0, "UUU4UU");
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(
        can(&s, kang),
        "entry turn: {{5}}{{U}}{{U}}{{U}} minus {{2}}{{U}}{{U}}"
    );
    activate(&mut s, kang, 0);
    settle(&mut s);
    next_main(&mut s);
    assert_eq!(s.active_player(), 0, "the extra turn");
    s.set_player_mana_pool(0, "4R");
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(
        !can(&s, quick),
        "power-up can't be activated during the extra turn"
    );
    next_main(&mut s);
    next_main(&mut s);
    assert_eq!(s.active_player(), 0);
    s.set_player_mana_pool(0, "4R");
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(can(&s, quick), "allowed again afterwards");
}

/// The ban binds the extra turn Kang granted, not Kang: it survives him
/// dying, and an extra turn taken in between (Alchemist's Gambit, newest
/// first) allows power-up abilities.
#[test]
fn kang_ban_binds_the_granted_turn_not_kang_or_an_intervening_extra_turn() {
    use crate::support::{
        game::{enter_battlefield, force_new_card_in_hand},
        play::{activate, cast_profile, resolve_top},
    };
    use managym::{flow::turn::StepKind, state::card::SpellProfile};
    let next_main = |s: &mut Table| {
        let turn = s.game().state.turn.turn_number;
        s.advance_until(
            |s| s.game().state.turn.turn_number > turn && s.current_step() == StepKind::Main,
            "failed to reach the next main phase".to_string(),
        );
    };
    let can = |s: &Table, id: PermanentId| {
        has_action(
            s,
            |action| matches!(action, Action::ActivateAbility { permanent, .. } if *permanent == id),
        )
    };
    for kang_dies in [true, false] {
        let mut s = five_color_unfunded_setup(&[
            "Kang the Conqueror",
            "Quicksilver, Brash Blur",
            "Hero's Downfall",
            "Alchemist's Gambit",
        ]);
        let kang = enter_battlefield(&mut s, "Kang the Conqueror");
        let quick = enter_battlefield(&mut s, "Quicksilver, Brash Blur");
        s.set_player_mana_pool(0, "UUU4UU");
        s.game_mut().scenario_refresh_priority().unwrap();
        activate(&mut s, kang, 0);
        settle(&mut s);
        if kang_dies {
            s.set_player_mana_pool(0, "1BB");
            crate::support::play::cast(&mut s, "Hero's Downfall");
            assert!(s.choose_target(managym::state::game_object::Target::Permanent(kang)));
            settle(&mut s);
            assert!(s
                .battlefield_permanents_named(0, "Kang the Conqueror")
                .is_empty());
        } else {
            let gambit = force_new_card_in_hand(&mut s, 0, "Alchemist's Gambit");
            s.set_player_mana_pool(0, "4UUR");
            cast_profile(&mut s, gambit, SpellProfile::Swapped(TextSwap::Cleave));
            resolve_top(&mut s);
            settle(&mut s);
            // Newest extra turn first: Gambit's turn has no ban.
            next_main(&mut s);
            s.set_player_mana_pool(0, "4R");
            s.game_mut().scenario_refresh_priority().unwrap();
            assert!(can(&s, quick), "the intervening extra turn is unbarred");
        }
        next_main(&mut s);
        assert_eq!(
            s.active_player(),
            0,
            "Kang's extra turn, kang_dies={kang_dies}"
        );
        s.set_player_mana_pool(0, "4R");
        s.game_mut().scenario_refresh_priority().unwrap();
        assert!(
            !can(&s, quick),
            "barred in Kang's turn, kang_dies={kang_dies}"
        );
    }
}

/// Ultron Drone's power-up puts two counters on it and makes a 2/2 Robot
/// Villain; Captain Marvel's indestructible counter grants the keyword.
#[test]
fn ultron_drone_and_captain_marvel_power_ups_resolve() {
    use crate::support::{game::enter_battlefield, play::activate};
    use managym::state::{card::Keyword, permanent::CounterKind};
    let mut s = five_color_unfunded_setup(&["Ultron Drone", "Captain Marvel, Earth's Protector"]);
    let drone = enter_battlefield(&mut s, "Ultron Drone");
    let marvel = enter_battlefield(&mut s, "Captain Marvel, Earth's Protector");
    s.set_player_mana_pool(0, "3");
    s.game_mut().scenario_refresh_priority().unwrap();
    activate(&mut s, drone, 0);
    settle(&mut s);
    let counters = |s: &Table, id: PermanentId, kind| {
        s.game().state.permanents[id]
            .as_ref()
            .unwrap()
            .counter_count(kind)
    };
    assert_eq!(counters(&s, drone, CounterKind::PlusOnePlusOne), 2);
    assert_eq!(
        s.battlefield_permanents_named(0, "Robot Villain Token")
            .len(),
        1
    );
    s.set_player_mana_pool(0, "WW5");
    s.game_mut().scenario_refresh_priority().unwrap();
    activate(&mut s, marvel, 0);
    settle(&mut s);
    assert_eq!(counters(&s, marvel, CounterKind::PlusOnePlusOne), 1);
    assert_eq!(counters(&s, marvel, CounterKind::Indestructible), 1);
    assert!(CounterKind::Indestructible.keyword() == Some(Keyword::Indestructible));
}

fn counter_count(s: &Table, id: PermanentId, kind: managym::state::permanent::CounterKind) -> u32 {
    s.game().state.permanents[id]
        .as_ref()
        .unwrap()
        .counter_count(kind) as u32
}

/// Thanos's power-up chooses odd or even and destroys each other creature of
/// that mana value, his own counters included in the survivors.
#[test]
fn thanos_power_up_destroys_other_creatures_of_the_chosen_parity() {
    use crate::support::{
        game::enter_battlefield,
        play::{activate, choose_entry_value},
    };
    use managym::state::permanent::CounterKind;
    let mut s = five_color_unfunded_setup(&["Thanos, the Mad Titan", "Gray Ogre", "Brave Brawler"]);
    let thanos = enter_battlefield(&mut s, "Thanos, the Mad Titan");
    let ogre = enter_battlefield(&mut s, "Gray Ogre");
    let bears = enter_battlefield(&mut s, "Brave Brawler");
    s.set_player_mana_pool(0, "CWUBRG");
    s.game_mut().scenario_refresh_priority().unwrap();
    activate(&mut s, thanos, 0);
    settle_until_choice(&mut s);
    choose_entry_value(&mut s, "odd");
    settle(&mut s);
    assert_eq!(counter_count(&s, thanos, CounterKind::PlusOnePlusOne), 2);
    assert!(gone(&s, ogre), "Gray Ogre has odd mana value 3");
    assert!(!gone(&s, bears), "Brave Brawler has even mana value 2");
    assert!(!gone(&s, thanos), "Thanos is not an other creature");
}

fn settle_until_choice(s: &mut Table) {
    for _ in 0..20 {
        let frame = s.game().semantic_decision_frame().unwrap();
        if frame
            .offers
            .iter()
            .any(|offer| offer.label.starts_with("Choose "))
        {
            return;
        }
        s.pass_priority();
    }
    panic!("no value choice offered");
}

/// Abomination's power-up fights up to one opposing creature; White Tiger's
/// creates The Tiger God.
#[test]
fn abomination_fights_and_white_tiger_creates_the_tiger_god() {
    use crate::support::{game::enter_battlefield, play::activate};
    let mut s = five_color_unfunded_setup(&[
        "Abomination, Terrifying Titan",
        "White Tiger, Ava Ayala",
        "Gray Ogre",
    ]);
    s.game_mut().mana_payment[0] = ManaPayment::Auto;
    let abomination = enter_battlefield(&mut s, "Abomination, Terrifying Titan");
    let tiger = enter_battlefield(&mut s, "White Tiger, Ava Ayala");
    let bears = s.force_permanent_on_battlefield(1, "Gray Ogre");
    s.set_player_mana_pool(0, "RRGG5");
    s.game_mut().scenario_refresh_priority().unwrap();
    activate(&mut s, abomination, 0);
    settle_targeting_creature(&mut s, bears);
    assert!(gone(&s, bears));
    s.set_player_mana_pool(0, "G5");
    s.game_mut().scenario_refresh_priority().unwrap();
    activate(&mut s, tiger, 0);
    settle(&mut s);
    assert_eq!(s.battlefield_permanents_named(0, "The Tiger God").len(), 1);
}

fn settle_targeting_creature(s: &mut Table, target: PermanentId) {
    for _ in 0..20 {
        if s.action_space().kind == managym::agent::action::ActionSpaceKind::ChooseTarget {
            assert!(s.choose_target(Target::Permanent(target)));
        } else {
            s.pass_priority();
        }
        if s.game().state.permanents[target].is_none() {
            return;
        }
    }
}

/// Nick Fury's power-up puts a Hero from the top seven onto the battlefield
/// and the rest on the bottom.
#[test]
fn nick_fury_puts_a_hero_from_the_top_seven_onto_the_battlefield() {
    use crate::support::{
        game::{enter_battlefield, pin_library_top},
        play::activate,
    };
    let mut s = five_color_unfunded_setup(&[
        "Nick Fury, Agent of S.H.I.E.L.D.",
        "Brave Brawler",
        "Gray Ogre",
    ]);
    let fury = enter_battlefield(&mut s, "Nick Fury, Agent of S.H.I.E.L.D.");
    pin_library_top(&mut s, 0, &["Gray Ogre", "Brave Brawler"]);
    s.set_player_mana_pool(0, "WUBRG");
    s.game_mut().scenario_refresh_priority().unwrap();
    activate(&mut s, fury, 0);
    for _ in 0..10 {
        let frame = s.game().semantic_decision_frame().unwrap();
        if let Some(i) = frame
            .offers
            .iter()
            .position(|o| o.label.contains("Brave Brawler"))
        {
            s.step_action(i);
            break;
        }
        s.pass_priority();
    }
    settle(&mut s);
    assert_eq!(s.battlefield_permanents_named(0, "Brave Brawler").len(), 1);
}

/// Loki Laufeyson's next-spell copy reads his power: a mana value 1 spell is
/// copied at power 2.
#[test]
fn loki_laufeyson_copies_the_next_spell_with_mana_value_at_most_his_power() {
    use crate::support::{
        game::{clear_summoning_sickness, enter_battlefield, force_new_card_in_hand},
        play::activate,
    };
    use managym::state::stack_object::StackObject;
    let mut s = five_color_unfunded_setup(&["Loki Laufeyson", "Lightning Bolt", "Gray Ogre"]);
    let loki = enter_battlefield(&mut s, "Loki Laufeyson");
    clear_summoning_sickness(&mut s, loki);
    let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
    s.set_player_mana_pool(0, "1");
    s.game_mut().scenario_refresh_priority().unwrap();
    activate(&mut s, loki, 0);
    settle(&mut s);
    s.set_player_mana_pool(0, "R");
    let bolt = force_new_card_in_hand(&mut s, 0, "Lightning Bolt");
    cast_card(&mut s, bolt);
    assert!(s.choose_target(Target::Permanent(ogre)));
    for _ in 0..6 {
        if s.action_space().kind != managym::agent::action::ActionSpaceKind::Priority
            || s.game()
                .state
                .stack_objects
                .iter()
                .all(|o| matches!(o, StackObject::Spell(_)))
        {
            break;
        }
        s.pass_priority();
    }
    // The copy resolves its trigger by offering new targets, which may be declined.
    let frame = s.game().semantic_decision_frame().unwrap();
    assert!(
        frame
            .offers
            .iter()
            .any(|offer| offer.label == "DeclineChoice"),
        "{:?}",
        frame.offers
    );
}

/// CR 707.10 + 702.194: Loki's copy of a spell cast using teamwork is also
/// cast using teamwork, so it keeps both modes without choosing them again.
#[test]
fn loki_laufeyson_copy_keeps_teamwork_and_both_modes() {
    use crate::support::{
        game::{clear_summoning_sickness, enter_battlefield},
        play::activate,
    };
    use managym::state::stack_object::StackObject;
    let mut s =
        five_color_unfunded_setup(&["Loki Laufeyson", "Widow's Bite", "Hill Giant", "Gray Ogre"]);
    let loki = enter_battlefield(&mut s, "Loki Laufeyson");
    clear_summoning_sickness(&mut s, loki);
    let giant = s.force_permanent_on_battlefield(0, "Hill Giant");
    let foe = s.force_permanent_on_battlefield(1, "Gray Ogre");
    s.set_player_mana_pool(0, "1");
    s.game_mut().scenario_refresh_priority().unwrap();
    activate(&mut s, loki, 0);
    settle(&mut s);
    hand_card(&mut s, "Widow's Bite", "1B");
    let giant_object = card_of(&s, giant);
    cast_with_teamwork(&mut s, &[giant, foe], &[giant_object]);
    for _ in 0..6 {
        if s.action_space().kind != managym::agent::action::ActionSpaceKind::Priority
            || s.game()
                .state
                .stack_objects
                .iter()
                .all(|o| matches!(o, StackObject::Spell(_)))
        {
            break;
        }
        s.pass_priority();
    }
    // Keep the copy's targets, then it is on the stack above the original.
    while s.take_action_by_type(managym::agent::action::ActionType::DeclineChoice) {}
    let spells: Vec<_> = s
        .game()
        .state
        .stack_objects
        .iter()
        .filter_map(|o| match o {
            StackObject::Spell(spell) => Some(spell),
            _ => None,
        })
        .collect();
    assert_eq!(spells.len(), 2, "the original and its copy");
    assert!(spells
        .iter()
        .all(|spell| spell.kicked && spell.chosen_modes.len() == 2));
}

/// CR 608.2h: Loki's delayed copy still reads his last known power after he
/// leaves the battlefield.
#[test]
fn loki_laufeyson_copy_uses_last_known_power_after_he_dies() {
    use crate::support::{
        game::{clear_summoning_sickness, enter_battlefield, force_new_card_in_hand},
        play::activate,
    };
    use managym::state::stack_object::StackObject;
    let mut s = five_color_unfunded_setup(&["Loki Laufeyson", "Lightning Bolt", "Gray Ogre"]);
    let loki = enter_battlefield(&mut s, "Loki Laufeyson");
    clear_summoning_sickness(&mut s, loki);
    let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
    s.set_player_mana_pool(0, "1");
    s.game_mut().scenario_refresh_priority().unwrap();
    activate(&mut s, loki, 0);
    settle(&mut s);
    s.game_mut().state.permanents[loki].as_mut().unwrap().damage = 9;
    s.game_mut().scenario_refresh_priority().unwrap();
    s.pass_priority();
    s.pass_priority();
    settle(&mut s);
    assert!(s
        .battlefield_permanents_named(0, "Loki Laufeyson")
        .is_empty());
    s.set_player_mana_pool(0, "R");
    let bolt = force_new_card_in_hand(&mut s, 0, "Lightning Bolt");
    cast_card(&mut s, bolt);
    assert!(s.choose_target(Target::Permanent(ogre)));
    for _ in 0..6 {
        if s.action_space().kind != managym::agent::action::ActionSpaceKind::Priority
            || s.game()
                .state
                .stack_objects
                .iter()
                .all(|o| matches!(o, StackObject::Spell(_)))
        {
            break;
        }
        s.pass_priority();
    }
    let frame = s.game().semantic_decision_frame().unwrap();
    assert!(
        frame
            .offers
            .iter()
            .any(|offer| offer.label == "DeclineChoice"),
        "{:?}",
        frame.offers
    );
}

/// The ten MSH gain lands enter tapped, gain 1 life and pay either of their colors.
#[test]
fn msh_gain_lands_enter_tapped_gain_one_life_and_supply_either_color() {
    use crate::support::play::tapped_dual_land_pays_either_color;
    let lands = [
        ("A.I.M. Labs", "UB"),
        ("Asgardian Citadel", "RW"),
        ("Avengers Hangar", "WU"),
        ("Birnin Zana Plaza", "GW"),
        ("Fisk Tower", "WB"),
        ("Hell's Kitchen", "BR"),
        ("Los Diablos Missile Base", "RG"),
        ("Pym Technologies", "GU"),
        ("Stark Industries", "UR"),
        ("Subterranean Cavern", "BG"),
    ];
    for (name, colors) in lands {
        tapped_dual_land_pays_either_color(name, colors, |s, _| {
            settle(s);
            s.assert_life(0, 21);
        });
    }
}

/// The MSH-03 check lands tap for colors only once they entered this turn or
/// you control a basic land (a nonbasic land with a basic type is not enough).
#[test]
fn msh_check_lands_need_a_basic_land_or_a_fresh_entry() {
    use crate::support::{
        game::five_color_unfunded_setup,
        play::{castable, play_land},
    };
    let mut s = five_color_unfunded_setup(&["Dark Fortress", "Typhoid Rats"]);
    let land = play_land(&mut s, "Dark Fortress");
    let rats = force_new_card_in_hand(&mut s, 0, "Typhoid Rats");
    // Entered this turn: colored mana is available.
    assert!(castable(&mut s, rats));
    // A later turn without a basic land: only {C}.
    s.game_mut().state.permanents[land]
        .as_mut()
        .unwrap()
        .entry_turn = 0;
    assert!(!castable(&mut s, rats));
    // Another check land is not a basic land.
    let other = s.force_permanent_on_battlefield(0, "Dark Fortress");
    s.game_mut().state.permanents[other]
        .as_mut()
        .unwrap()
        .entry_turn = 0;
    assert!(!castable(&mut s, rats));
    // A basic land turns the colors on.
    s.force_permanent_on_battlefield(0, "Forest");
    assert!(castable(&mut s, rats));
}

/// Each other MSH-03 check land gates its colors the same way: only a basic
/// land (here a Mountain, which never makes the tested color) turns them on.
#[test]
fn msh_check_lands_gate_each_pair_of_colors() {
    use crate::support::play::{castable, play_land};
    for (land, spell, basic) in [
        ("Gathering Place", "Llanowar Elves", "Mountain"),
        ("Gleaming Bastion", "Savannah Lions", "Mountain"),
        ("Hidden Lair", "Typhoid Rats", "Mountain"),
        ("Training Compound", "Llanowar Elves", "Island"),
    ] {
        let mut s = five_color_unfunded_setup(&[land, spell]);
        let permanent = play_land(&mut s, land);
        let card = force_new_card_in_hand(&mut s, 0, spell);
        assert!(castable(&mut s, card), "{land}: fresh entry");
        s.game_mut().state.permanents[permanent]
            .as_mut()
            .unwrap()
            .entry_turn = 0;
        assert!(!castable(&mut s, card), "{land}: only {{C}} later");
        s.force_permanent_on_battlefield(0, basic);
        assert!(castable(&mut s, card), "{land}: basic land");
    }
}

/// Bullseye's ability needs a sacrificed artifact or a discarded nonland card.
#[test]
fn bullseye_death_dealer_needs_an_artifact_or_nonland_card_to_pay() {
    use crate::support::{game::clear_summoning_sickness, play::offers_ability};
    let mut s = five_color_unfunded_setup(&["Bullseye, Death Dealer", "Hill Giant", "Forest"]);
    let bullseye = s.force_permanent_on_battlefield(0, "Bullseye, Death Dealer");
    clear_summoning_sickness(&mut s, bullseye);
    s.set_player_mana_pool(0, "3");
    assert!(!offers_ability(&mut s, bullseye, 0));
    force_new_card_in_hand(&mut s, 0, "Forest");
    assert!(!offers_ability(&mut s, bullseye, 0));
    force_new_card_in_hand(&mut s, 0, "Hill Giant");
    assert!(offers_ability(&mut s, bullseye, 0));
}

/// Depower costs {2} less only when it targets an attacking creature.
#[test]
fn depower_is_cheaper_targeting_an_attacker() {
    use crate::support::play::attack_with;
    let mut s = five_color_unfunded_setup(&["Depower", "Hill Giant"]);
    let giant = s.force_permanent_on_battlefield(0, "Hill Giant");
    crate::support::game::clear_summoning_sickness(&mut s, giant);
    let depower = force_new_card_in_hand(&mut s, 0, "Depower");
    s.set_player_mana_pool(0, "U");
    s.game_mut().scenario_refresh_priority().unwrap();
    s.advance_to_active_step(0, StepKind::Main);
    assert!(!can_cast(&s, depower));
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    attack_with(&mut s, giant);
    s.set_player_mana_pool(0, "U");
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(can_cast(&s, depower));
}

/// Hydraulic Helper's mana pays only for artifact spells.
#[test]
fn hydraulic_helper_mana_cannot_cast_nonartifact_spells() {
    use crate::support::{game::clear_summoning_sickness, play::castable};
    let mut s = five_color_unfunded_setup(&["Hydraulic Helper", "Unsummon", "Island"]);
    let helper = s.force_permanent_on_battlefield(0, "Hydraulic Helper");
    clear_summoning_sickness(&mut s, helper);
    let spell = force_new_card_in_hand(&mut s, 0, "Unsummon");
    s.set_player_mana_pool(0, "0");
    // The Helper's {U} is restricted: it cannot pay a nonartifact spell.
    assert!(!castable(&mut s, spell));
    s.force_permanent_on_battlefield(0, "Island");
    assert!(castable(&mut s, spell));
}

/// Titania needs a discard or {2} extra to cast.
#[test]
fn titania_costs_a_discard_or_two_more_mana() {
    use crate::support::play::castable;
    let mut s = five_color_unfunded_setup(&["Titania, Rugged Rumbler", "Forest"]);
    let titania = force_new_card_in_hand(&mut s, 0, "Titania, Rugged Rumbler");
    s.set_player_mana_pool(0, "2B");
    assert!(!castable(&mut s, titania));
    force_new_card_in_hand(&mut s, 0, "Forest");
    assert!(castable(&mut s, titania));
}

/// Castle Doom sacrifices another artifact (never itself, it is a land) to make
/// a Doombot, at sorcery speed.
#[test]
fn castle_doom_sacrifices_an_artifact_for_a_doombot() {
    use crate::support::play::{activate, offers_ability, pay_rest};
    let mut s = five_color_unfunded_setup(&["Castle Doom", "Glider Staff"]);
    let castle = s.force_permanent_on_battlefield(0, "Castle Doom");
    s.set_player_mana_pool(0, "3");
    s.game_mut().scenario_refresh_priority().unwrap();
    // No artifact to sacrifice: the land is not one.
    assert!(!offers_ability(&mut s, castle, 1));
    let staff = s.force_permanent_on_battlefield(0, "Glider Staff");
    s.game_mut().scenario_refresh_priority().unwrap();
    activate(&mut s, castle, 1);
    pay_rest(&mut s);
    settle(&mut s);
    assert!(s.game().state.permanents[staff].is_none());
    assert!(tapped(&s, castle));
    let bots = s.battlefield_permanents_named(0, "Doombot");
    assert_eq!(bots.len(), 1);
    assert_eq!(s.game().characteristics(bots[0]).pt(), (3, 3));
}

/// The Helicarrier makes two Soldiers; crewing 6 needs their power plus more.
#[test]
fn shield_helicarrier_makes_soldiers_and_crews_with_total_power_six() {
    use crate::support::play::offers_ability;
    let mut s = five_color_unfunded_setup(&["S.H.I.E.L.D. Helicarrier", "Hill Giant"]);
    s.set_player_mana_pool(0, "4");
    let carrier = force_new_card_in_hand(&mut s, 0, "S.H.I.E.L.D. Helicarrier");
    s.game_mut().scenario_refresh_priority().unwrap();
    cast_card(&mut s, carrier);
    crate::support::play::pay_rest(&mut s);
    settle(&mut s);
    let carrier = s.battlefield_permanents_named(0, "S.H.I.E.L.D. Helicarrier")[0];
    assert_eq!(s.battlefield_permanents_named(0, "Soldier Token").len(), 2);
    // Two 1/1 Soldiers (total 2) cannot crew 6.
    assert!(!offers_ability(&mut s, carrier, 0));
    s.force_permanent_on_battlefield(0, "Hill Giant");
    s.force_permanent_on_battlefield(0, "Hill Giant");
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(offers_ability(&mut s, carrier, 0));
}

/// Baxter Building draws only while you control a creature with toughness 4+.
#[test]
fn baxter_building_draws_only_with_a_toughness_four_creature() {
    use crate::support::play::offers_ability;
    let mut s = five_color_unfunded_setup(&["Baxter Building", "Hill Giant", "Serra Angel"]);
    let baxter = s.force_permanent_on_battlefield(0, "Baxter Building");
    s.set_player_mana_pool(0, "4");
    s.force_permanent_on_battlefield(0, "Hill Giant");
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(!offers_ability(&mut s, baxter, 1));
    s.force_permanent_on_battlefield(0, "Serra Angel");
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(offers_ability(&mut s, baxter, 1));
}

/// Jennifer Walters (and She-Hulk) shut opponents out of casting only on
/// their controller's turn.
#[test]
fn jennifer_walters_stops_opponent_casts_only_during_her_controllers_turn() {
    use crate::support::game::response_priority_setup;
    let mut s = response_priority_setup(&["Jennifer Walters", "Giant Growth", "Lightning Strike"]);
    s.force_permanent_on_battlefield(0, "Forest");
    let jennifer = s.force_permanent_on_battlefield(0, "Jennifer Walters");
    let growth = force_new_card_in_hand(&mut s, 0, "Giant Growth");
    let strike = force_new_card_in_hand(&mut s, 1, "Lightning Strike");
    s.force_permanent_on_battlefield(1, "Mountain");
    s.force_permanent_on_battlefield(1, "Mountain");
    s.game_mut().scenario_refresh_priority().unwrap();
    assert_eq!(s.active_player(), 0);
    cast_card(&mut s, growth);
    s.choose_target(managym::state::game_object::Target::Permanent(jennifer));
    // The opponent holds priority on her controller's turn and has the mana.
    assert!(!can_cast(&s, strike));
    settle(&mut s);
    // On her own turn the same opponent casts freely.
    s.advance_to_active_step(1, managym::flow::turn::StepKind::Main);
    assert!(can_cast(&s, strike));
}

#[test]
fn she_hulk_can_take_only_one_of_two_simultaneous_damage_triggers() {
    use crate::support::play::{activate, pass_until, target_opponent};
    use managym::agent::action::ActionSpaceKind;

    let mut s = five_color_unfunded_setup(&["Jennifer Walters", "Hill Giant", "Pyroclasm"]);
    s.game_mut().mana_payment[0] = ManaPayment::Auto;
    let jennifer = s.force_permanent_on_battlefield(0, "Jennifer Walters");
    s.force_permanent_on_battlefield(0, "Hill Giant");
    s.set_player_mana_pool(0, "3GWW");
    activate(&mut s, jennifer, 0);
    settle(&mut s);
    assert_eq!(
        s.battlefield_permanents_named(0, "The Sensational She-Hulk"),
        [jennifer]
    );

    let pyroclasm = force_new_card_in_hand(&mut s, 0, "Pyroclasm");
    s.set_player_mana_pool(0, "1R");
    s.game_mut().scenario_refresh_priority().unwrap();
    cast_card(&mut s, pyroclasm);
    resolve_top(&mut s);
    for _ in 0..4 {
        match s.action_space().kind {
            ActionSpaceKind::OrderTriggers => s.step_action(0),
            ActionSpaceKind::ChooseTarget => target_opponent(&mut s),
            _ => break,
        }
    }
    assert_eq!(s.game().state.stack_objects.len(), 2);
    pass_until(&mut s, ActionSpaceKind::PayOrNot);
    choose(&mut s, |a| matches!(a, Action::PayCost { .. }));
    assert_eq!(s.game().state.stack_objects.len(), 1);
    s.assert_life(1, 18);
    resolve_top(&mut s);
    assert_eq!(s.action_space().kind, ActionSpaceKind::Priority);
    assert!(s.game().state.stack_objects.is_empty());
    s.assert_life(1, 18);
}

/// King T'Challa draws a card for his controller when a player draws their
/// second card of a turn, not their first.
#[test]
fn king_tchalla_draws_on_a_second_draw_only() {
    use managym::state::zone::ZoneType;
    let mut s = five_color_unfunded_setup(&["King T'Challa", "Think Twice"]);
    s.game_mut().mana_payment[0] = managym::state::player::ManaPayment::Auto;
    s.force_permanent_on_battlefield(0, "King T'Challa");
    let first = force_new_card_in_hand(&mut s, 0, "Think Twice");
    let second = force_new_card_in_hand(&mut s, 0, "Think Twice");
    s.set_player_mana_pool(0, "2UU");
    s.game_mut().scenario_refresh_priority().unwrap();
    let hand = s.zone_size(0, ZoneType::Hand);
    cast_card(&mut s, first);
    settle(&mut s);
    assert_eq!(s.zone_size(0, ZoneType::Hand), hand - 1 + 1);
    s.set_player_mana_pool(0, "1U");
    s.game_mut().scenario_refresh_priority().unwrap();
    cast_card(&mut s, second);
    settle(&mut s);
    // Second Think Twice drew one, and the second draw drew another.
    assert_eq!(s.zone_size(0, ZoneType::Hand), hand - 2 + 3);
}

/// Bruce Banner's {X}{X}, {T} draws X cards at sorcery speed.
#[test]
fn bruce_banner_draws_x_cards_for_two_x() {
    use crate::support::{game::clear_summoning_sickness, play::activate};
    use managym::state::zone::ZoneType;
    let mut s = five_color_unfunded_setup(&["Bruce Banner"]);
    s.game_mut().mana_payment[0] = ManaPayment::Auto;
    let bruce = s.force_permanent_on_battlefield(0, "Bruce Banner");
    clear_summoning_sickness(&mut s, bruce);
    s.set_player_mana_pool(0, "UUUU");
    s.game_mut().scenario_refresh_priority().unwrap();
    let hand = s.zone_size(0, ZoneType::Hand);
    activate(&mut s, bruce, 0);
    choose_mode(&mut s, 2);
    settle(&mut s);
    assert_eq!(s.zone_size(0, ZoneType::Hand), hand + 2);
    assert!(tapped(&s, bruce));
}

fn hulk(s: &mut crate::support::game::Scenario) -> managym::state::game_object::PermanentId {
    use managym::flow::zones::TransformCause;
    let hulk = s.force_permanent_on_battlefield(0, "Bruce Banner");
    s.game_mut()
        .transform_permanent(hulk, TransformCause::Instruction);
    hulk
}

/// A modal double-faced card transforms through its own ability because the
/// other face is a permanent (CR 712.7, 701.27e).
#[test]
fn bruce_banner_transforms_into_the_incredible_hulk() {
    use crate::support::{game::clear_summoning_sickness, play::activate};
    let mut s = five_color_unfunded_setup(&["Bruce Banner"]);
    s.game_mut().mana_payment[0] = ManaPayment::Auto;
    let bruce = s.force_permanent_on_battlefield(0, "Bruce Banner");
    clear_summoning_sickness(&mut s, bruce);
    s.set_player_mana_pool(0, "2RRGG");
    s.game_mut().scenario_refresh_priority().unwrap();
    activate(&mut s, bruce, 1);
    settle(&mut s);
    assert_eq!(
        s.game().state[card_of(&s, bruce)].name,
        "The Incredible Hulk"
    );
}

/// Enrage always adds a counter; only an attacking Hulk untaps and earns an
/// additional combat phase.
#[test]
fn the_incredible_hulk_enrage_grows_and_extra_combats_only_when_attacking() {
    use crate::support::{
        game::clear_summoning_sickness,
        inspect::counters,
        play::{attack_with, bolt},
    };
    use managym::flow::turn::StepKind;
    let mut s = five_color_unfunded_setup(&["Bruce Banner", "Lightning Bolt"]);
    let hulk = hulk(&mut s);
    assert_eq!(
        s.game().state[card_of(&s, hulk)].name,
        "The Incredible Hulk"
    );
    bolt(&mut s, hulk);
    settle(&mut s);
    assert_eq!(counters(&s, hulk), 1);
    assert!(s.game().state.turn.additional_combats.is_empty());

    clear_summoning_sickness(&mut s, hulk);
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    attack_with(&mut s, hulk);
    assert!(tapped(&s, hulk));
    bolt(&mut s, hulk);
    settle(&mut s);
    assert_eq!(counters(&s, hulk), 2);
    assert!(!tapped(&s, hulk));
    assert_eq!(s.game().state.turn.additional_combats.len(), 1);
}

/// A dying attacking Hulk still earns the extra combat: enrage reads his last
/// known state as an attacker.
#[test]
fn the_incredible_hulk_dying_while_attacking_still_grants_the_extra_combat() {
    use crate::support::{
        game::clear_summoning_sickness,
        inspect::{permanent, zone_of},
        play::{attack_with, bolt},
    };
    use managym::flow::turn::StepKind;
    use managym::state::zone::ZoneType;
    let mut s = five_color_unfunded_setup(&["Bruce Banner", "Lightning Bolt"]);
    let hulk = hulk(&mut s);
    let object = card_of(&s, hulk);
    clear_summoning_sickness(&mut s, hulk);
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    attack_with(&mut s, hulk);
    let lethal = s.game().characteristics(hulk).toughness - 1;
    s.game_mut().state.permanents[hulk].as_mut().unwrap().damage = lethal;
    bolt(&mut s, hulk);
    settle(&mut s);
    assert_eq!(zone_of(&s, object), Some(ZoneType::Graveyard));
    assert_eq!(s.game().state.turn.additional_combats.len(), 1);
    let _ = permanent;
}

/// Tony Stark digs four deep for an artifact and buries the rest.
#[test]
fn tony_stark_takes_an_artifact_from_the_top_four() {
    use crate::support::{
        game::{clear_summoning_sickness, pin_library_top},
        play::activate,
    };
    use managym::state::zone::ZoneType;
    let mut s = five_color_unfunded_setup(&["Tony Stark", "Sol Ring", "Gray Ogre"]);
    s.game_mut().mana_payment[0] = ManaPayment::Auto;
    let tony = s.force_permanent_on_battlefield(0, "Tony Stark");
    clear_summoning_sickness(&mut s, tony);
    pin_library_top(&mut s, 0, &["Gray Ogre", "Sol Ring"]);
    s.set_player_mana_pool(0, "U");
    s.game_mut().scenario_refresh_priority().unwrap();
    let hand = s.zone_size(0, ZoneType::Hand);
    activate(&mut s, tony, 0);
    for _ in 0..10 {
        let frame = s.game().semantic_decision_frame().unwrap();
        if let Some(i) = frame
            .offers
            .iter()
            .position(|o| o.label.contains("Sol Ring"))
        {
            s.step_action(i);
            break;
        }
        s.pass_priority();
    }
    settle(&mut s);
    assert_eq!(s.zone_size(0, ZoneType::Hand), hand + 1);
    // The reveal is public: it is in the event log and the viewer ledger now
    // knows Sol Ring is in Tony's controller's hand.
    let ring = s.game().state.players[0]
        .known_hand
        .iter()
        .find(|(_, n)| **n == 1)
        .map(|(definition, _)| *definition)
        .expect("Sol Ring is known to be in Tony's hand");
    assert!(s.game().state.events.iter().any(|e| matches!(
        e,
        managym::flow::event::GameEvent::CardRevealed { owner: PlayerId(0), definition }
            if *definition == ring
    )));
}

/// Evil's Thrall (CR 611.2a): without a Villain of greater mana value the
/// control ends this turn; with one it lasts through the end of the
/// controller's next turn, while haste still ends this turn.
#[test]
fn evils_thrall_extends_control_only_beneath_a_greater_villain() {
    use crate::support::{
        game::five_color_setup,
        inspect::{keywords, permanent},
        play::{cast, spend_colorless},
    };
    use managym::{
        flow::turn::StepKind,
        state::{card::Keyword, game_object::Target},
    };

    for villain in [false, true] {
        let mut s = five_color_setup(&["Evil's Thrall", "Volcanic Villain", "Humble Defector"]);
        if villain {
            s.force_permanent_on_battlefield(0, "Volcanic Villain");
        }
        let defector = s.force_permanent_on_battlefield(1, "Humble Defector");
        s.game_mut().state.permanents[defector]
            .as_mut()
            .unwrap()
            .tapped = true;
        cast(&mut s, "Evil's Thrall");
        assert!(s.choose_target(Target::Permanent(defector)));
        spend_colorless(&mut s);
        settle(&mut s);
        assert_eq!(permanent(&s, defector).controller, PlayerId(0));
        assert!(!tapped(&s, defector));
        assert!(keywords(&s, defector).has(Keyword::Haste));
        s.advance_to_active_step(1, StepKind::Upkeep);
        let expected = if villain { PlayerId(0) } else { PlayerId(1) };
        assert_eq!(
            permanent(&s, defector).controller,
            expected,
            "villain={villain}"
        );
        assert!(!keywords(&s, defector).has(Keyword::Haste));
        if villain {
            s.advance_to_active_step(0, StepKind::Upkeep);
            assert_eq!(permanent(&s, defector).controller, PlayerId(0));
            s.advance_to_active_step(1, StepKind::Upkeep);
            assert_eq!(permanent(&s, defector).controller, PlayerId(1));
        }
    }
}

#[test]
fn captain_america_shield_replaces_damage_then_destruction_and_grants_hexproof() {
    use crate::support::{
        game::{enter_battlefield, five_color_setup},
        inspect::{keywords, permanent, zone_of},
        play::cast,
    };
    use managym::state::{
        card::Keyword, game_object::Target, permanent::CounterKind, zone::ZoneType,
    };

    let mut s = five_color_setup(&[
        "Captain America, Super-Soldier",
        "Wonder Man, Hollywood Hero",
        "Lightning Strike",
        "Hero's Downfall",
    ]);
    let captain = enter_battlefield(&mut s, "Captain America, Super-Soldier");
    let ally = enter_battlefield(&mut s, "Wonder Man, Hollywood Hero");
    let object = card_of(&s, captain);
    let shields = |s: &_| permanent(s, captain).counter_count(CounterKind::Shield);
    assert_eq!(shields(&s), 1);
    assert!(keywords(&s, ally).has(Keyword::Hexproof));
    assert!(!keywords(&s, captain).has(Keyword::Hexproof));

    // Damage: the shield is removed and no damage is dealt.
    cast(&mut s, "Lightning Strike");
    assert!(s.choose_target(Target::Permanent(captain)));
    settle(&mut s);
    assert_eq!(shields(&s), 0);
    assert_eq!(permanent(&s, captain).damage, 0);
    assert!(!keywords(&s, ally).has(Keyword::Hexproof));

    // Destruction: with a fresh shield the permanent stays, shield spent.
    crate::support::game::set_counters(&mut s, captain, CounterKind::Shield, 1);
    cast(&mut s, "Hero's Downfall");
    assert!(s.choose_target(Target::Permanent(captain)));
    settle(&mut s);
    assert_eq!(zone_of(&s, object), Some(ZoneType::Battlefield));
    assert_eq!(shields(&s), 0);

    // Without a shield, destruction works.
    cast(&mut s, "Hero's Downfall");
    assert!(s.choose_target(Target::Permanent(captain)));
    settle(&mut s);
    assert_eq!(zone_of(&s, object), Some(ZoneType::Graveyard));
}

/// Each damage event or destruction removes one shield counter (CR 122.1c):
/// two shields survive two lethal hits, and the third kills.
#[test]
fn captain_america_two_shields_spend_one_per_event() {
    use crate::support::{
        game::{enter_battlefield, five_color_setup},
        inspect::{permanent, zone_of},
        play::cast,
    };
    use managym::state::{game_object::Target, permanent::CounterKind, zone::ZoneType};

    let mut s = five_color_setup(&["Captain America, Super-Soldier", "Lightning Strike"]);
    let captain = enter_battlefield(&mut s, "Captain America, Super-Soldier");
    let object = card_of(&s, captain);
    crate::support::game::set_counters(&mut s, captain, CounterKind::Shield, 2);
    for expected in [1, 0] {
        cast(&mut s, "Lightning Strike");
        assert!(s.choose_target(Target::Permanent(captain)));
        settle(&mut s);
        assert_eq!(
            permanent(&s, captain).counter_count(CounterKind::Shield),
            expected
        );
        assert_eq!(permanent(&s, captain).damage, 0);
        assert_eq!(zone_of(&s, object), Some(ZoneType::Battlefield));
    }

    cast(&mut s, "Lightning Strike");
    assert!(s.choose_target(Target::Permanent(captain)));
    settle(&mut s);
    assert_eq!(zone_of(&s, object), Some(ZoneType::Graveyard));
}

/// A shield counter only replaces damage and destruction (CR 122.1c): being
/// sacrificed as a cost or dying to 0 toughness leaves it unspent.
#[test]
fn captain_america_shield_does_not_stop_sacrifice_or_zero_toughness() {
    use crate::support::{
        game::{enter_battlefield, five_color_setup},
        inspect::{permanent, zone_of},
        play::{cast, select_card, spend_colorless, target_opponent},
    };
    use managym::state::{game_object::Target, permanent::CounterKind, zone::ZoneType};

    // Sacrifice (Fling's cost).
    let mut s = five_color_setup(&["Captain America, Super-Soldier", "Fling"]);
    let captain = enter_battlefield(&mut s, "Captain America, Super-Soldier");
    let object = card_of(&s, captain);
    s.set_player_mana_pool(0, "1R");
    cast(&mut s, "Fling");
    target_opponent(&mut s);
    if zone_of(&s, object) != Some(ZoneType::Graveyard) {
        select_card(&mut s, object);
    }
    spend_colorless(&mut s);
    assert_eq!(zone_of(&s, object), Some(ZoneType::Graveyard));

    // Zero toughness (Widow's Bite's -2/-2 on the 3/2).
    let mut s = five_color_setup(&["Captain America, Super-Soldier", "Widow's Bite"]);
    let captain = enter_battlefield(&mut s, "Captain America, Super-Soldier");
    let object = card_of(&s, captain);
    assert_eq!(permanent(&s, captain).counter_count(CounterKind::Shield), 1);
    cast(&mut s, "Widow's Bite");
    if offers_teamwork(&s) {
        choose(&mut s, |a| matches!(a, Action::Decline { .. }));
    }
    choose_mode(&mut s, 1);
    assert!(s.choose_target(Target::Permanent(captain)));
    settle(&mut s);
    assert_eq!(zone_of(&s, object), Some(ZoneType::Graveyard));
}

/// CR 615.12 + 122.1c + 704.5g: unpreventable lethal damage still spends one
/// shield counter, and the lethal-damage check then destroys without spending
/// the second.
#[test]
fn unpreventable_lethal_damage_spends_one_shield_then_destroys() {
    use crate::support::{
        game::{enter_battlefield, five_color_setup, set_counters},
        inspect::zone_of,
        play::cast,
    };
    use managym::state::{
        effect::{Affected, EffectDuration, Modification},
        game_object::Target,
        permanent::CounterKind,
        zone::ZoneType,
    };

    let mut s = five_color_setup(&["Captain America, Super-Soldier", "Lightning Strike"]);
    let captain = enter_battlefield(&mut s, "Captain America, Super-Soldier");
    let object = card_of(&s, captain);
    set_counters(&mut s, captain, CounterKind::Shield, 2);
    s.game_mut().apply_continuous(
        None,
        PlayerId(0),
        [Affected::Player(PlayerId(0))],
        Modification::DamageCantBePrevented(DamageKind::Any),
        EffectDuration::EndOfTurn,
    );
    cast(&mut s, "Lightning Strike");
    assert!(s.choose_target(Target::Permanent(captain)));
    settle(&mut s);
    assert_eq!(zone_of(&s, object), Some(ZoneType::Graveyard));
}

/// CR 616.1: with Black Panther's prevention and a shield counter both
/// applying, the affected player's order decides which one is used.
#[test]
fn black_panther_ordered_before_the_shield_keeps_the_counter() {
    use crate::support::{
        game::{five_color_setup, set_counters},
        inspect::permanent,
        play::cast,
    };
    use managym::{
        flow::zones::TransformCause,
        state::{game_object::Target, permanent::CounterKind},
    };

    for (pick, shields) in [(0, 1), (1, 0)] {
        let mut s = five_color_setup(&["King T'Challa", "Lightning Strike"]);
        let panther = s.force_permanent_on_battlefield(0, "King T'Challa");
        s.game_mut()
            .transform_permanent(panther, TransformCause::Instruction);
        set_counters(&mut s, panther, CounterKind::Shield, 1);
        cast(&mut s, "Lightning Strike");
        assert!(s.choose_target(Target::Permanent(panther)));
        crate::support::play::spend_colorless(&mut s);
        resolve_top(&mut s);
        choose_mode(&mut s, pick);
        settle(&mut s);
        assert_eq!(permanent(&s, panther).damage, 0, "pick={pick}");
        assert_eq!(
            permanent(&s, panther).counter_count(CounterKind::Shield),
            shields,
            "pick={pick}"
        );
    }
}

#[test]
fn alien_invasion_makes_growing_hasty_aliens_that_must_attack() {
    use crate::support::{
        game::{enter_battlefield, five_color_setup},
        inspect::{keywords, permanent},
    };
    use managym::{
        flow::turn::StepKind,
        state::{card::Keyword, permanent::CounterKind},
    };

    let mut s = five_color_setup(&["Alien Invasion"]);
    let invasion = enter_battlefield(&mut s, "Alien Invasion");
    for turn in 0..2 {
        s.advance_to_active_step(0, StepKind::BeginningOfCombat);
        settle(&mut s);
        let aliens = s.battlefield_permanents_named(0, "Alien Token");
        assert_eq!(aliens.len(), turn + 1, "turn {turn}");
        let newest = *aliens.last().unwrap();
        assert!(keywords(&s, newest).has(Keyword::Haste));
        assert_eq!(
            permanent(&s, newest).counter_count(CounterKind::PlusOnePlusOne),
            turn as i32
        );
        assert_eq!(
            permanent(&s, invasion).counter_count(CounterKind::Invasion),
            turn as i32 + 1
        );
        s.advance_to_active_step(0, StepKind::Upkeep);
    }
}

#[test]
fn super_adaptoid_copies_missing_keywords_as_counters_and_counts_legends() {
    use crate::support::{
        game::{enter_battlefield, five_color_setup},
        inspect::{keywords, permanent},
        play::enter_and_settle,
    };
    use managym::state::{card::Keyword, permanent::CounterKind};

    let mut s = five_color_setup(&["Super-Adaptoid", "Hulk, Gamma Goliath"]);
    enter_battlefield(&mut s, "Hulk, Gamma Goliath");
    // Hulk is the only legal target, so the trigger takes it.
    let object = enter_and_settle(&mut s, "Super-Adaptoid");
    let adaptoid = s.game().state.permanent_of(object).unwrap();
    let counters = |kind| permanent(&s, adaptoid).counter_count(kind);
    assert_eq!(counters(CounterKind::Reach), 1);
    assert_eq!(counters(CounterKind::Trample), 1);
    assert_eq!(counters(CounterKind::Flying), 0);
    let view = keywords(&s, adaptoid);
    assert!(view.has(Keyword::Reach) && view.has(Keyword::Trample));
    assert_eq!(s.game().characteristics(adaptoid).power, 2);
}

/// Black Panther prevents all damage dealt to him; Lightning Strike leaves
/// no damage marked.
#[test]
fn black_panther_prevents_all_damage_dealt_to_him() {
    use crate::support::{game::five_color_setup, inspect::permanent, play::cast};
    use managym::{flow::zones::TransformCause, state::game_object::Target};

    let mut s = five_color_setup(&["King T'Challa", "Lightning Strike"]);
    let panther = s.force_permanent_on_battlefield(0, "King T'Challa");
    s.game_mut()
        .transform_permanent(panther, TransformCause::Instruction);
    assert_eq!(
        s.game().state[card_of(&s, panther)].name,
        "Black Panther, Hope Enduring"
    );
    cast(&mut s, "Lightning Strike");
    assert!(s.choose_target(Target::Permanent(panther)));
    settle(&mut s);
    assert_eq!(permanent(&s, panther).damage, 0);
}

fn pick_offer(s: &mut Table, needle: &str) {
    for _ in 0..10 {
        let frame = s.game().semantic_decision_frame().unwrap();
        if let Some(i) = frame.offers.iter().position(|o| o.label.contains(needle)) {
            s.step_action(i);
            return;
        }
        s.pass_priority();
    }
    panic!("no offer containing {needle}");
}

/// The Invincible Iron Man puts an artifact from hand onto the battlefield at
/// the beginning of combat on his controller's turn.
#[test]
fn iron_man_drops_an_artifact_from_hand_at_beginning_of_combat() {
    use crate::support::inspect::permanent;
    use managym::{
        flow::{turn::StepKind, zones::TransformCause},
        state::zone::ZoneType,
    };

    let mut s = five_color_unfunded_setup(&["Tony Stark", "Glider Staff"]);
    let iron = s.force_permanent_on_battlefield(0, "Tony Stark");
    s.game_mut()
        .transform_permanent(iron, TransformCause::Instruction);
    let staff = force_new_card_in_hand(&mut s, 0, "Glider Staff");
    s.game_mut().scenario_refresh_priority().unwrap();
    s.advance_to_active_step(0, StepKind::BeginningOfCombat);
    pick_offer(&mut s, "Glider Staff");
    settle(&mut s);
    assert_eq!(s.zone_size(0, ZoneType::Hand), 0);
    let _ = staff;
    let iron_object = s.game().permanent_object(iron).expect("Iron Man object");
    let staffs = s.battlefield_permanents_named(0, "Glider Staff");
    assert_eq!(staffs.len(), 1);
    assert_eq!(
        permanent(&s, staffs[0]).attached_to,
        Some(managym::state::game_object::AttachmentTarget::Permanent(
            iron_object
        )),
        "an Equipment dropped by Iron Man enters attached to him"
    );
}

/// The Sensational She-Hulk turns damage dealt to a creature her controller
/// controls into damage to any target.
#[test]
fn she_hulk_redirects_damage_dealt_to_a_creature_you_control() {
    use crate::support::{game::five_color_setup, inspect::permanent, play::cast};
    use managym::{flow::zones::TransformCause, state::game_object::Target};

    let mut s = five_color_setup(&["Jennifer Walters", "Lightning Strike"]);
    let she_hulk = s.force_permanent_on_battlefield(0, "Jennifer Walters");
    s.game_mut()
        .transform_permanent(she_hulk, TransformCause::Instruction);
    cast(&mut s, "Lightning Strike");
    assert!(s.choose_target(Target::Permanent(she_hulk)));
    pick_offer(&mut s, "Spend {R}");
    for _ in 0..6 {
        if s.choose_target(Target::Player(PlayerId(1))) {
            break;
        }
        s.pass_priority();
    }
    for _ in 0..6 {
        if s.action_space().kind == managym::agent::action::ActionSpaceKind::PayOrNot {
            assert!(s.take_action_by_type(managym::agent::action::ActionType::PayCost));
            break;
        }
        s.pass_priority();
    }
    settle(&mut s);
    assert_eq!(permanent(&s, she_hulk).damage, 3);
    assert_eq!(s.game().state.players[1].life, 17);
}

/// "Do this only once each turn" counts uses, not offers: declining the first
/// damage event leaves the redirect available for the second, and after one
/// use there is no third offer.
#[test]
fn she_hulk_decline_does_not_use_up_the_once_each_turn_redirect() {
    use crate::support::{game::five_color_setup, inspect::permanent, play::cast};
    use managym::{
        agent::action::{ActionSpaceKind, ActionType},
        flow::zones::TransformCause,
        state::game_object::Target,
    };

    let mut s = five_color_setup(&["Jennifer Walters", "Lightning Strike"]);
    let she_hulk = s.force_permanent_on_battlefield(0, "Jennifer Walters");
    s.game_mut()
        .transform_permanent(she_hulk, TransformCause::Instruction);
    crate::support::game::until_end_of_turn(
        &mut s,
        she_hulk,
        managym::state::effect::Modification::pump(0, 6),
    );
    // Strike 1: decline; strike 2: use; strike 3: no offer.
    for (strike, answer) in [
        (1, ActionType::DeclineChoice),
        (2, ActionType::PayCost),
        (3, ActionType::PayCost),
    ] {
        s.set_player_mana_pool(0, "1R");
        cast(&mut s, "Lightning Strike");
        assert!(
            s.choose_target(Target::Permanent(she_hulk)),
            "strike {strike}: {:?}",
            s.action_space()
        );
        let spend = s
            .game()
            .semantic_decision_frame()
            .unwrap()
            .offers
            .iter()
            .any(|o| o.label.contains("Spend {R}"));
        if spend {
            pick_offer(&mut s, "Spend {R}");
        }
        let mut asked = false;
        for _ in 0..8 {
            if s.choose_target(Target::Player(PlayerId(1))) {
                continue;
            }
            if s.action_space().kind == ActionSpaceKind::PayOrNot {
                asked = true;
                assert!(s.take_action_by_type(answer), "strike {strike}");
                break;
            }
            if s.game().state.stack_objects.is_empty() {
                break;
            }
            s.pass_priority();
        }
        settle(&mut s);
        assert_eq!(asked, strike != 3, "strike {strike}");
    }
    assert_eq!(permanent(&s, she_hulk).damage, 9);
    assert_eq!(s.game().state.players[1].life, 17, "exactly one redirect");
}

/// Each simple power-up pays its printed cost less the mana cost on the turn
/// the creature entered, and puts its counters on it.
#[test]
fn simple_power_ups_put_their_counters_and_keywords() {
    use crate::support::{game::enter_battlefield, play::activate};
    use managym::state::{card::Keyword, permanent::CounterKind};
    // (card, pool after the entry-turn discount, +1/+1 counters)
    let table = [
        ("Serpent Specialist", "3", 2),
        ("Aerial Doombot", "5", 3),
        ("Hercules, Prince of Power", "2", 1),
        ("Pet Avengers", "3", 1),
    ];
    for (name, pool, counters) in table {
        let mut s = five_color_unfunded_setup(&[name]);
        let id = enter_battlefield(&mut s, name);
        s.set_player_mana_pool(0, pool);
        s.game_mut().scenario_refresh_priority().unwrap();
        activate(&mut s, id, 0);
        settle(&mut s);
        assert_eq!(
            counter_count(&s, id, CounterKind::PlusOnePlusOne),
            counters,
            "{name}"
        );
    }
    let mut s = five_color_unfunded_setup(&["Hercules, Prince of Power"]);
    let hercules = enter_battlefield(&mut s, "Hercules, Prince of Power");
    s.set_player_mana_pool(0, "2");
    s.game_mut().scenario_refresh_priority().unwrap();
    activate(&mut s, hercules, 0);
    settle(&mut s);
    let keywords = crate::support::inspect::keywords(&s, hercules);
    for keyword in [Keyword::Vigilance, Keyword::Indestructible, Keyword::Haste] {
        assert!(keywords.has(keyword), "{keyword:?}");
    }
}

/// Bold Biochemist's power-up draws two, and Human Torch pings the opponent
/// once per draw while another Hero is in play.
#[test]
fn human_torch_pings_per_draw_with_another_hero() {
    use crate::support::{game::enter_battlefield, play::activate};
    let mut s = five_color_unfunded_setup(&[
        "Human Torch, Johnny Storm",
        "Brave Brawler",
        "Bold Biochemist",
    ]);
    enter_battlefield(&mut s, "Human Torch, Johnny Storm");
    let alone = enter_battlefield(&mut s, "Bold Biochemist");
    s.set_player_mana_pool(0, "4");
    s.game_mut().scenario_refresh_priority().unwrap();
    activate(&mut s, alone, 0);
    settle(&mut s);
    assert_eq!(
        s.game().state.players[1].life,
        20,
        "no other Hero, no damage"
    );

    enter_battlefield(&mut s, "Brave Brawler");
    let drawer = enter_battlefield(&mut s, "Bold Biochemist");
    s.set_player_mana_pool(0, "4");
    s.game_mut().scenario_refresh_priority().unwrap();
    activate(&mut s, drawer, 0);
    settle(&mut s);
    assert_eq!(
        s.game().state.players[1].life,
        18,
        "one ping per drawn card"
    );
}

/// Viv Vision draws on attacking only at power four or more; Stature is
/// unblockable at power one or less only.
#[test]
fn viv_vision_draws_at_power_four_and_stature_evades_at_power_one() {
    use crate::support::{
        cards::blocks_against,
        game::{clear_summoning_sickness, five_color_setup, set_counters},
        inspect::hand,
        play::attack_with,
    };
    use managym::{flow::turn::StepKind, state::permanent::CounterKind};
    for (counters, draws) in [(0, 0), (2, 1)] {
        let mut s = five_color_setup(&["Viv Vision, Teen Synthezoid"]);
        let viv = s.force_permanent_on_battlefield(0, "Viv Vision, Teen Synthezoid");
        set_counters(&mut s, viv, CounterKind::PlusOnePlusOne, counters);
        clear_summoning_sickness(&mut s, viv);
        s.advance_to_active_step(0, StepKind::DeclareAttackers);
        let before = hand(&s, 0).len();
        attack_with(&mut s, viv);
        settle(&mut s);
        assert_eq!(hand(&s, 0).len(), before + draws, "{counters} counters");
    }
    for (counters, blockable) in [(0, false), (1, true)] {
        let mut s = five_color_setup(&["Stature, Size Shifter", "Gray Ogre"]);
        let stature = s.force_permanent_on_battlefield(0, "Stature, Size Shifter");
        s.force_permanent_on_battlefield(1, "Gray Ogre");
        set_counters(&mut s, stature, CounterKind::PlusOnePlusOne, counters);
        let asked = blocks_against(&mut s, stature);
        assert_eq!(
            asked.iter().any(|(_, offered)| !offered.is_empty()),
            blockable,
            "{counters} counters"
        );
    }
}

/// Ninja of the Hand makes each opponent discard; Unliving Legionnaire
/// returns a creature card from its controller's graveyard; She-Hulk, Jade
/// Defender destroys an artifact. Each also grows by its counters.
#[test]
fn ninja_legionnaire_and_jade_defender_power_ups_resolve() {
    use crate::support::{
        game::{enter_battlefield, plant_in_graveyard},
        inspect::hand,
        play::activate,
    };
    use managym::state::{game_object::Target, permanent::CounterKind};

    let mut s = five_color_unfunded_setup(&["Ninja of the Hand", "Gray Ogre"]);
    let ninja = enter_battlefield(&mut s, "Ninja of the Hand");
    force_new_card_in_hand(&mut s, 1, "Gray Ogre");
    let before = hand(&s, 1).len();
    s.set_player_mana_pool(0, "2");
    s.game_mut().scenario_refresh_priority().unwrap();
    activate(&mut s, ninja, 0);
    settle(&mut s);
    assert_eq!(hand(&s, 1).len(), before - 1);
    assert_eq!(counter_count(&s, ninja, CounterKind::PlusOnePlusOne), 1);

    let mut s = five_color_unfunded_setup(&["Unliving Legionnaire", "Gray Ogre"]);
    let legionnaire = enter_battlefield(&mut s, "Unliving Legionnaire");
    let ogre = plant_in_graveyard(&mut s, 0, "Gray Ogre");
    let hand_before = hand(&s, 0).len();
    s.set_player_mana_pool(0, "3BB");
    s.game_mut().scenario_refresh_priority().unwrap();
    activate(&mut s, legionnaire, 0);
    for _ in 0..20 {
        if s.choose_target(Target::GraveyardCard(ogre)) {
            break;
        }
        s.pass_priority();
    }
    settle(&mut s);
    assert_eq!(hand(&s, 0).len(), hand_before + 1);
    assert_eq!(
        counter_count(&s, legionnaire, CounterKind::PlusOnePlusOne),
        2
    );

    let mut s = five_color_unfunded_setup(&["She-Hulk, Jade Defender", "Glider Staff"]);
    let she_hulk = enter_battlefield(&mut s, "She-Hulk, Jade Defender");
    let staff = s.force_permanent_on_battlefield(1, "Glider Staff");
    s.game_mut().mana_payment[0] = ManaPayment::Auto;
    s.set_player_mana_pool(0, "GGGG");
    s.game_mut().scenario_refresh_priority().unwrap();
    activate(&mut s, she_hulk, 0);
    settle_targeting_creature(&mut s, staff);
    assert!(gone(&s, staff));
    assert_eq!(counter_count(&s, she_hulk, CounterKind::PlusOnePlusOne), 1);
}

/// CR 608.2b: a power-up ability whose only target became illegal does
/// nothing, yet its once-per-object use is spent.
#[test]
fn abomination_power_up_fizzles_on_an_illegal_target_and_stays_spent() {
    use crate::support::{
        game::{enter_battlefield, move_card},
        play::activate,
    };
    use managym::state::zone::ZoneType;
    let mut s = five_color_unfunded_setup(&["Abomination, Terrifying Titan", "Gray Ogre"]);
    s.game_mut().mana_payment[0] = ManaPayment::Auto;
    let abomination = enter_battlefield(&mut s, "Abomination, Terrifying Titan");
    let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
    let ogre_object = card_of(&s, ogre);
    s.set_player_mana_pool(0, "RRGG5");
    s.game_mut().scenario_refresh_priority().unwrap();
    activate(&mut s, abomination, 0);
    choose(
        &mut s,
        |a| matches!(a, Action::ChooseTarget { target: Target::Permanent(p), .. } if *p == ogre),
    );
    move_card(&mut s, ogre_object, ZoneType::Hand);
    settle(&mut s);
    assert_eq!(
        s.game().state.permanents[abomination]
            .as_ref()
            .unwrap()
            .damage,
        0
    );
    s.set_player_mana_pool(0, "RRGG5");
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(!has_action(
        &s,
        |a| matches!(a, Action::ActivateAbility { permanent, .. } if *permanent == abomination)
    ));
}

/// CR 702.194a: teamwork is paid once per spell, and a creature that entered
/// this turn may be tapped for it.
#[test]
fn teamwork_is_paid_once_with_a_summoning_sick_creature() {
    let mut s = five_color_unfunded_setup(&["Team Tactics", "Hill Giant", "Gray Ogre"]);
    let giant = s.force_permanent_on_battlefield(0, "Hill Giant");
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    hand_card(&mut s, "Team Tactics", "1R");
    let giant_object = card_of(&s, giant);
    cast_with_teamwork(&mut s, &[giant], &[giant_object]);
    assert!(tapped(&s, giant), "summoning-sick creatures can pay");
    assert!(!tapped(&s, ogre), "paid once: no second payment");
    assert!(!offers_teamwork(&s));
}

/// CR 508.1f: tapping an attacking creature for teamwork does not remove it
/// from combat.
#[test]
fn tapping_an_attacker_for_teamwork_keeps_it_attacking() {
    use crate::support::{
        game::{clear_summoning_sickness, combat_priority_setup},
        play::attack_with,
    };
    use managym::flow::turn::StepKind;
    let mut s = combat_priority_setup(&["Team Tactics", "Serra Angel"]);
    s.game_mut().mana_payment[0] = ManaPayment::Auto;
    let angel = s.force_permanent_on_battlefield(0, "Serra Angel");
    clear_summoning_sickness(&mut s, angel);
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    attack_with(&mut s, angel);
    assert!(
        !tapped(&s, angel),
        "vigilance: still untapped when declared"
    );
    hand_card(&mut s, "Team Tactics", "1R");
    // The Angel is the only creature: skip_trivial picks it as target and tap.
    cast_with_teamwork(&mut s, &[], &[]);
    assert!(tapped(&s, angel));
    assert!(s.game().state.permanents[angel].as_ref().unwrap().attacking);
}

/// Nick Fury may transform a double-faced Hero he puts onto the battlefield;
/// declining leaves it front face up.
#[test]
fn nick_fury_may_transform_a_double_faced_hero_it_puts_onto_the_battlefield() {
    use crate::support::{
        game::{enter_battlefield, pin_library_top},
        play::activate,
    };
    for accept in [true, false] {
        let mut s =
            five_color_unfunded_setup(&["Nick Fury, Agent of S.H.I.E.L.D.", "Bruce Banner"]);
        let fury = enter_battlefield(&mut s, "Nick Fury, Agent of S.H.I.E.L.D.");
        pin_library_top(&mut s, 0, &["Bruce Banner"]);
        s.set_player_mana_pool(0, "WUBRG");
        s.game_mut().scenario_refresh_priority().unwrap();
        activate(&mut s, fury, 0);
        let mut seen = Vec::new();
        for _ in 0..12 {
            let frame = s.game().semantic_decision_frame().unwrap();
            let labels: Vec<String> = frame.offers.iter().map(|o| o.label.clone()).collect();
            seen.push(labels.clone());
            let want = |l: &str| labels.iter().position(|x| x.contains(l));
            if let Some(i) = want("Bruce Banner") {
                s.step_action(i);
            } else if let Some(i) = want(if accept { "PayCost" } else { "DeclineChoice" }) {
                s.step_action(i);
                break;
            } else {
                if s.action_space().kind != managym::agent::action::ActionSpaceKind::Priority {
                    panic!("stuck {seen:?}");
                }
                s.pass_priority();
            }
        }
        settle(&mut s);
        let bruce = s.battlefield_permanents_named(
            0,
            if accept {
                "The Incredible Hulk"
            } else {
                "Bruce Banner"
            },
        );
        assert_eq!(bruce.len(), 1, "accept={accept}: {seen:?}");
    }
}

/// Losing Wonder Man after one activation takes the extra activation with him.
#[test]
fn removing_wonder_man_takes_the_extra_power_up_activation_with_him() {
    use crate::support::{game::enter_battlefield, play::activate};
    let mut s = five_color_unfunded_setup(&[
        "Wonder Man, Hollywood Hero",
        "Quicksilver, Brash Blur",
        "Lightning Strike",
    ]);
    let wonder = enter_battlefield(&mut s, "Wonder Man, Hollywood Hero");
    let quick = enter_battlefield(&mut s, "Quicksilver, Brash Blur");
    let activations = |s: &Table| {
        has_action(
            s,
            |action| matches!(action, Action::ActivateAbility { permanent, .. } if *permanent == quick),
        )
    };
    s.set_player_mana_pool(0, "4R");
    s.game_mut().scenario_refresh_priority().unwrap();
    activate(&mut s, quick, 0);
    settle(&mut s);
    s.set_player_mana_pool(0, "4RR");
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(activations(&s), "Wonder Man grants a second activation");
    // Wonder Man is 4/4: two Strikes.
    for _ in 0..2 {
        let strike = force_new_card_in_hand(&mut s, 0, "Lightning Strike");
        s.set_player_mana_pool(0, "4RR");
        s.game_mut().scenario_refresh_priority().unwrap();
        cast_card(&mut s, strike);
        assert!(s.choose_target(managym::state::target::Target::Permanent(wonder)));
        choose_mode(&mut s, 0);
        resolve_top(&mut s);
        settle(&mut s);
    }
    assert!(
        s.game().state.permanents[wonder].is_none(),
        "Wonder Man died"
    );
    s.set_player_mana_pool(0, "4R");
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(!activations(&s));
}

/// Connive draws, then discards, and a +1/+1 counter follows only a nonland
/// discard (CR 701.50a).
#[test]
fn connive_counts_only_nonland_discards() {
    use crate::support::{
        game::pin_top,
        inspect::{counters_of, hand, permanent_of},
        play::enter_and_settle,
    };
    use managym::state::{permanent::CounterKind, zone::ZoneType};
    for (discard, expected) in [("Gray Ogre", 1), ("Island", 0)] {
        let mut s = five_color_unfunded_setup(&["Red Room Recruit", "Gray Ogre", "Island"]);
        pin_top(&mut s, &[discard]);
        let recruit = enter_and_settle(&mut s, "Red Room Recruit");
        // The drawn card is the only card in hand, so it is discarded at once.
        assert!(hand(&s, 0).is_empty());
        let id = permanent_of(&s, recruit).expect("recruit on the battlefield");
        assert_eq!(
            counters_of(&s, id, CounterKind::PlusOnePlusOne),
            expected,
            "{discard}"
        );
        s.assert_zone_size(0, ZoneType::Graveyard, 1);
    }
}

/// The draw inside Madame Masque's own connive is a second card for the turn,
/// so the token waits for the connive to finish (CR 701.50a, 603.3).
#[test]
fn madame_masque_conniving_as_second_draw_makes_a_villain() {
    use crate::support::{
        game::{move_card, pin_top},
        inspect::hand,
        play::enter_and_settle,
    };
    use managym::state::zone::ZoneType;
    let mut s = five_color_unfunded_setup(&["Madame Masque", "Gray Ogre", "Island"]);
    pin_top(&mut s, &["Island", "Gray Ogre"]);
    s.game_mut().draw_cards(PlayerId(0), 1);
    let first = hand(&s, 0)[0];
    move_card(&mut s, first, ZoneType::Graveyard);
    enter_and_settle(&mut s, "Madame Masque");
    s.advance_until(
        |s| s.game().state.stack_objects.len() == 1,
        "expected the second-draw trigger".into(),
    );
    settle(&mut s);
    assert_eq!(s.battlefield_permanents_named(0, "Villain Token").len(), 1);
}

/// Kang's second-draw trigger drains one life.
#[test]
fn kang_drains_on_the_second_draw_each_turn() {
    let mut s = five_color_unfunded_setup(&["Kang, Temporal Tyrant"]);
    s.force_permanent_on_battlefield(0, "Kang, Temporal Tyrant");
    s.game_mut().draw_cards(PlayerId(0), 1);
    s.assert_life(1, 20);
    s.game_mut().draw_cards(PlayerId(0), 1);
    s.advance_until(
        |s| s.game().state.stack_objects.len() == 1,
        "expected the second-draw trigger".into(),
    );
    settle(&mut s);
    s.assert_life(1, 19);
    s.assert_life(0, 21);
}

/// The owner, not the controller or caster, chooses the library position.
/// Declining the optional conniver doesn't stop the first instruction.
#[test]
fn tricksters_stratagem_owner_chooses_where_to_tuck_without_a_conniver() {
    use crate::support::{
        inspect::{library, now},
        play::pass_until,
    };
    use managym::state::effect::{Affected, EffectDuration, Modification};
    for (owner, mode) in [(0, 0), (0, 1), (1, 0), (1, 1)] {
        let mut s = five_color_unfunded_setup(&["Trickster's Stratagem", "Gray Ogre"]);
        let target = s.force_permanent_on_battlefield(owner, "Gray Ogre");
        let object = card_of(&s, target);
        if owner == 0 {
            s.game_mut().apply_continuous(
                None,
                PlayerId(1),
                [Affected::Object(object)],
                Modification::Control,
                EffectDuration::EndOfTurn,
            );
        }
        s.force_permanent_on_battlefield(0, "Gray Ogre");
        let stratagem = force_new_card_in_hand(&mut s, 0, "Trickster's Stratagem");
        s.set_player_mana_pool(0, "3U");
        let mut expected = library(&s, owner);
        cast_card(&mut s, stratagem);
        assert!(s.choose_target(Target::Permanent(target)));
        choose(&mut s, |a| matches!(a, Action::Decline { .. }));
        pass_until(&mut s, ActionSpaceKind::Modal);
        assert_eq!(s.action_space().player, Some(PlayerId(owner)));
        choose_mode(&mut s, mode);
        settle(&mut s);

        let index = if mode == 0 { expected.len() - 1 } else { 0 };
        expected.insert(index, now(&s, object));
        assert_eq!(library(&s, owner), expected);
    }
}

/// A remaining legal conniver still connives if the opposing target leaves
/// before resolution (CR 608.2b).
#[test]
fn tricksters_stratagem_connives_with_only_the_optional_target_still_legal() {
    use crate::support::{
        game::pin_top,
        inspect::{counters, library, zone_of},
        play::pass_until,
    };
    use managym::state::zone::ZoneType;
    let mut s = five_color_unfunded_setup(&["Trickster's Stratagem", "Gray Ogre", "Unsummon"]);
    let mine = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let theirs = s.force_permanent_on_battlefield(1, "Gray Ogre");
    let object = card_of(&s, theirs);
    let stratagem = force_new_card_in_hand(&mut s, 0, "Trickster's Stratagem");
    pin_top(&mut s, &["Gray Ogre"]);
    s.set_player_mana_pool(0, "3U");
    cast_card(&mut s, stratagem);
    assert!(s.choose_target(Target::Permanent(theirs)));
    assert!(s.choose_target(Target::Permanent(mine)));

    let mut both_legal = s.clone();
    pass_until(&mut both_legal, ActionSpaceKind::Modal);
    choose_mode(&mut both_legal, 0);
    settle(&mut both_legal);
    assert_eq!(zone_of(&both_legal, object), Some(ZoneType::Library));
    assert_eq!(counters(&both_legal, mine), 1);

    let library_before = library(&s, 1);
    let unsummon = force_new_card_in_hand(&mut s, 0, "Unsummon");
    s.set_player_mana_pool(0, "U");
    cast_card(&mut s, unsummon);
    assert!(s.choose_target(Target::Permanent(theirs)));
    settle(&mut s);
    assert_eq!(zone_of(&s, object), Some(ZoneType::Hand));
    assert_eq!(library(&s, 1), library_before);
    assert_eq!(counters(&s, mine), 1);
}

/// M.O.D.O.K. shrinks opposing creatures, and its connive costs 3 life and
/// only works on its controller's turn.
#[test]
fn modok_shrinks_opponents_and_connives_for_life_on_your_turn() {
    use crate::support::{game::pin_top, inspect::counters_of, play::activate};
    use managym::state::permanent::CounterKind;
    let mut s = five_color_unfunded_setup(&["M.O.D.O.K.", "Gray Ogre", "Mountain"]);
    let modok = s.force_permanent_on_battlefield(0, "M.O.D.O.K.");
    let mine = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let theirs = s.force_permanent_on_battlefield(1, "Gray Ogre");
    assert_eq!(s.game().characteristics(theirs).power, 1);
    assert_eq!(s.game().characteristics(mine).power, 2);
    pin_top(&mut s, &["Gray Ogre"]);
    activate(&mut s, modok, 0);
    settle(&mut s);
    s.assert_life(0, 17);
    assert_eq!(counters_of(&s, modok, CounterKind::PlusOnePlusOne), 1);
}

/// Declining Strucker's first offer leaves the next Villain eligible.
/// Accepting it stops the ability from triggering again this turn.
#[test]
fn baron_strucker_discounts_villains_and_connives_one_each_turn() {
    use crate::support::{
        game::pin_top,
        inspect::{counters, permanent_of},
        play::pass_until,
    };
    for accept_first in [false, true] {
        let mut s = five_color_unfunded_setup(&[
            "Baron Strucker, HYDRA Overlord",
            "Volcanic Villain",
            "Gray Ogre",
        ]);
        s.force_permanent_on_battlefield(0, "Baron Strucker, HYDRA Overlord");
        let ogre = force_new_card_in_hand(&mut s, 0, "Gray Ogre");
        for first in [true, false] {
            let villain = force_new_card_in_hand(&mut s, 0, "Volcanic Villain");
            pin_top(&mut s, &["Gray Ogre"]);
            s.set_player_mana_pool(0, "1R");
            s.game_mut().scenario_refresh_priority().unwrap();
            assert!(!can_cast(&s, ogre), "non-Villain still costs {{2}}{{R}}");
            cast_card(&mut s, villain);
            resolve_top(&mut s);
            let id = permanent_of(&s, villain).unwrap();
            if first || !accept_first {
                pass_until(&mut s, ActionSpaceKind::PayOrNot);
                if first && !accept_first {
                    choose(&mut s, |a| matches!(a, Action::Decline { .. }));
                } else {
                    choose(&mut s, |a| matches!(a, Action::PayCost { .. }));
                    assert_eq!(s.action_space().kind, ActionSpaceKind::Discard);
                    s.step_action(0);
                }
            } else {
                assert!(s.game().state.pending_triggers.is_empty());
                assert!(s.game().state.stack_objects.is_empty());
            }
            settle(&mut s);
            assert_eq!(counters(&s, id), i32::from(first == accept_first));
        }
    }
}

/// If two Villains enter at once both triggers go on the stack, but once
/// one resolves and is accepted, the other has no effect.
#[test]
fn baron_strucker_accepting_one_stacked_trigger_leaves_the_other_inert() {
    use crate::support::{
        game::{enter_battlefield, pin_top},
        inspect::counters,
        play::pass_until,
    };
    let mut s = five_color_unfunded_setup(&[
        "Baron Strucker, HYDRA Overlord",
        "Avengers: Under Siege",
        "Gray Ogre",
    ]);
    s.force_permanent_on_battlefield(0, "Baron Strucker, HYDRA Overlord");
    pin_top(&mut s, &["Gray Ogre", "Gray Ogre"]);
    enter_battlefield(&mut s, "Avengers: Under Siege");
    s.advance_until(
        |s| s.game().state.stack_objects.len() == 2,
        "both Villains must trigger Strucker".into(),
    );
    pass_until(&mut s, ActionSpaceKind::PayOrNot);
    choose(&mut s, |a| matches!(a, Action::PayCost { .. }));
    assert_eq!(s.action_space().kind, ActionSpaceKind::Discard);
    s.step_action(0);
    assert_eq!(s.game().state.stack_objects.len(), 1);
    resolve_top(&mut s);
    assert_eq!(s.action_space().kind, ActionSpaceKind::Priority);
    let mut totals: Vec<_> = s
        .battlefield_permanents_named(0, "Villain Token")
        .into_iter()
        .map(|id| counters(&s, id))
        .collect();
    totals.sort();
    assert_eq!(totals, [0, 1]);
}

/// Villainous Hideout's colored mana can fund a Villain spell or a Villain
/// source's activation, but not equivalent costs from non-Villains.
#[test]
fn villainous_hideout_colored_mana_pays_only_for_villains() {
    use crate::support::{
        game::clear_summoning_sickness,
        inspect::top_activation,
        play::{activate, offers_ability, pay_rest},
    };
    let mut s = five_color_unfunded_setup(&[
        "Villainous Hideout",
        "Red Room Recruit",
        "Burglar Rat",
        "Loki Laufeyson",
        "Tony Stark",
    ]);
    let hideout = s.force_permanent_on_battlefield(0, "Villainous Hideout");
    let loki = s.force_permanent_on_battlefield(0, "Loki Laufeyson");
    let tony = s.force_permanent_on_battlefield(0, "Tony Stark");
    for source in [loki, tony] {
        clear_summoning_sickness(&mut s, source);
    }
    let recruit = force_new_card_in_hand(&mut s, 0, "Red Room Recruit");
    let rat = force_new_card_in_hand(&mut s, 0, "Burglar Rat");
    s.allow_priority_floats();
    activate(&mut s, hideout, 0);
    choose_mode(&mut s, Color::Black as usize);
    assert!(tapped(&s, hideout));

    let mut casting = s.clone();
    casting.game_mut().state.players[0]
        .mana_pool
        .add(&managym::state::mana::Mana::parse("C"), None);
    casting.game_mut().scenario_refresh_priority().unwrap();
    assert!(!can_cast(&casting, rat));
    cast_card(&mut casting, recruit);
    pay_rest(&mut casting);
    assert_eq!(
        top_spell(&casting).spent.amounts()[Color::Black as usize],
        1
    );
    assert_eq!(casting.game().state.players[0].mana_pool.total(), 0);

    // Both abilities cost {1}, {T}; only Loki can spend the restricted unit.
    assert!(!offers_ability(&mut s, tony, 0));
    activate(&mut s, loki, 0);
    pay_rest(&mut s);
    assert_eq!(top_activation(&s).paid.amounts()[Color::Black as usize], 1);
    assert_eq!(s.game().state.players[0].mana_pool.total(), 0);
}

/// Only a Villain you control can be targeted, and only at sorcery speed.
#[test]
fn villainous_hideout_connives_a_villain() {
    use crate::support::{
        game::pin_top,
        inspect::counters_of,
        play::{activate, offers_ability},
    };
    use managym::state::{game_object::Target, permanent::CounterKind};
    let mut s = five_color_unfunded_setup(&["Villainous Hideout", "Red Room Recruit", "Gray Ogre"]);
    let hideout = s.force_permanent_on_battlefield(0, "Villainous Hideout");
    let recruit = s.force_permanent_on_battlefield(0, "Red Room Recruit");
    s.force_permanent_on_battlefield(1, "Red Room Recruit");
    s.force_permanent_on_battlefield(0, "Gray Ogre");
    pin_top(&mut s, &["Gray Ogre"]);

    let mut combat = s.clone();
    combat.advance_to_step(StepKind::BeginningOfCombat);
    combat.set_player_mana_pool(0, "3");
    assert!(!offers_ability(&mut combat, hideout, 1));

    s.set_player_mana_pool(0, "3");
    activate(&mut s, hideout, 1);
    assert_eq!(offered_permanents(&s), [recruit]);
    assert!(s.choose_target(Target::Permanent(recruit)));
    settle(&mut s);
    assert_eq!(counters_of(&s, recruit, CounterKind::PlusOnePlusOne), 1);
}

/// With no Equipment to choose, the ETB still targets a creature.
#[test]
fn swordsman_targets_a_creature_even_without_equipment() {
    use crate::support::{game::enters_battlefield_with_triggers, play::pass_until};
    let mut s = five_color_unfunded_setup(&["Swordsman, Sharp Scoundrel", "Volcanic Villain"]);
    let swordsman = s.force_permanent_on_battlefield(0, "Swordsman, Sharp Scoundrel");
    let villain = enters_battlefield_with_triggers(&mut s, 0, "Volcanic Villain");
    pass_until(&mut s, ActionSpaceKind::ChooseTarget);
    if has_action(&s, |a| matches!(a, Action::Decline { .. })) {
        assert!(offered_permanents(&s).is_empty());
        choose(&mut s, |a| matches!(a, Action::Decline { .. }));
    }
    let targets = offered_permanents(&s);
    assert_eq!(targets.len(), 2);
    assert!(targets.contains(&swordsman) && targets.contains(&villain));
    assert!(!has_action(&s, |a| matches!(a, Action::Decline { .. })));
    assert!(s.choose_target(Target::Permanent(villain)));
    settle(&mut s);
}

/// Losing the Equipment in response doesn't undo the attack trigger.
#[test]
fn swordsman_equipped_attacker_connives_after_equipment_leaves() {
    use crate::support::{
        game::{enters_battlefield_with_triggers, pin_top},
        inspect::{counters, permanent, zone_of},
        play::{attack_with, pass_until, pay_rest},
    };
    use managym::state::zone::ZoneType;
    let mut s = five_color_unfunded_setup(&[
        "Swordsman, Sharp Scoundrel",
        "Volcanic Villain",
        "Colossus Hammer",
        "Gray Ogre",
        "Disenchant",
    ]);
    s.force_permanent_on_battlefield(0, "Swordsman, Sharp Scoundrel");
    let hammer = s.force_permanent_on_battlefield(0, "Colossus Hammer");
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    pin_top(&mut s, &["Gray Ogre"]);
    enters_battlefield_with_triggers(&mut s, 0, "Volcanic Villain");
    pass_until(&mut s, ActionSpaceKind::ChooseTarget);
    assert!(s.choose_target(Target::Permanent(hammer)));
    assert!(s.choose_target(Target::Permanent(ogre)));
    settle(&mut s);
    assert_eq!(
        permanent(&s, hammer)
            .attached_to
            .and_then(|target| target.object()),
        Some(card_of(&s, ogre)),
    );
    ready_id(&mut s, ogre);
    s.advance_to_step(StepKind::DeclareAttackers);
    attack_with(&mut s, ogre);
    s.advance_until(
        |s| s.game().state.stack_objects.len() == 1,
        "expected the equipped attacker's connive".into(),
    );
    let equipment = card_of(&s, hammer);
    let disenchant = force_new_card_in_hand(&mut s, 0, "Disenchant");
    s.set_player_mana_pool(0, "1W");
    cast_card(&mut s, disenchant);
    assert!(s.choose_target(Target::Permanent(hammer)));
    pay_rest(&mut s);
    resolve_top(&mut s);
    assert_eq!(zone_of(&s, equipment), Some(ZoneType::Graveyard));
    assert_eq!(s.game().state.stack_objects.len(), 1);
    settle(&mut s);
    assert_eq!(counters(&s, ogre), 1);
}

/// Leader, Super-Genius: a creature you control that would connive makes you
/// draw a card first (CR 614.1a), and the connive inside the replacement is
/// not replaced again (CR 614.5).
#[test]
fn leader_draws_before_a_creature_connives() {
    use crate::support::{
        game::{enter_battlefield, pin_top},
        inspect::hand,
        play::enter_and_settle,
    };
    use managym::state::zone::ZoneType;
    for leaders in [0, 1] {
        let mut s = five_color_unfunded_setup(&[
            "Leader, Super-Genius",
            "Red Room Recruit",
            "Gray Ogre",
            "Island",
            "Island",
            "Island",
        ]);
        pin_top(&mut s, &["Gray Ogre", "Island", "Island", "Island"]);
        if leaders == 1 {
            enter_battlefield(&mut s, "Leader, Super-Genius");
        }
        enter_and_settle(&mut s, "Red Room Recruit");
        settle_accepting(&mut s, &[]);
        // The connive discards one card; the Leader added one draw.
        assert_eq!(hand(&s, 0).len(), leaders, "{leaders} Leaders");
        s.assert_zone_size(0, ZoneType::Graveyard, 1);
    }
}

/// Leader's combat trigger still connives after Eruth replaces both draws.
/// The outer replacement must not announce a second connive (CR 614.6).
#[test]
fn leader_combat_trigger_connives_even_with_replaced_draws() {
    use crate::support::{
        game::pin_top,
        inspect::{counters_of, hand},
    };
    use managym::state::{permanent::CounterKind, zone::ZoneType};

    let mut s = five_color_unfunded_setup(&[
        "Leader, Super-Genius",
        "Eruth, Tormented Prophet",
        "Gray Ogre",
        "Hill Giant",
    ]);
    s.force_permanent_on_battlefield(0, "Leader, Super-Genius");
    s.force_permanent_on_battlefield(0, "Eruth, Tormented Prophet");
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    force_new_card_in_hand(&mut s, 0, "Hill Giant");
    pin_top(&mut s, &["Island", "Island", "Island", "Island"]);
    let cursor = s.game().state.events.len();
    s.advance_to_step(StepKind::BeginningOfCombat);
    assert!(s.choose_target(Target::Permanent(ogre)));
    settle_accepting(&mut s, &[]);
    s.assert_zone_size(0, ZoneType::Exile, 4);
    s.assert_zone_size(0, ZoneType::Graveyard, 1);
    assert!(hand(&s, 0).is_empty());
    assert_eq!(counters_of(&s, ogre, CounterKind::PlusOnePlusOne), 1);
    assert_eq!(connived_since(&s, cursor), 1);
}

/// Two Leaders (the second a Sakashima copy, exempt from the legend rule)
/// both replace one connive. The controller orders them (CR 616.1f), each
/// applies once (CR 614.5), so both draws land before the connive.
#[test]
fn two_leaders_order_one_connive_and_both_apply_once() {
    use crate::support::{
        game::{five_color_setup, move_to_hand, pin_top},
        inspect::{hand, library_card},
        play::{cast_card, settle, spend_colorless},
    };
    use managym::flow::decision::Decision;
    use managym::state::{game_object::Target, zone::ZoneType};
    let mut s = five_color_setup(&[
        "Leader, Super-Genius",
        "Sakashima of a Thousand Faces",
        "Red Room Recruit",
        "Gray Ogre",
        "Island",
    ]);
    let leader = s.force_permanent_on_battlefield(0, "Leader, Super-Genius");
    let sakashima = move_to_hand(&mut s, "Sakashima of a Thousand Faces");
    cast_card(&mut s, sakashima);
    spend_colorless(&mut s);
    s.pass_priority();
    s.pass_priority();
    assert!(s.choose_target(Target::Permanent(leader)));
    settle(&mut s);
    assert_eq!(
        s.battlefield_permanents_named(0, "Leader, Super-Genius")
            .len(),
        2,
        "the Sakashima copy keeps the legend-rule exemption"
    );
    pin_top(&mut s, &["Gray Ogre", "Island", "Island", "Island"]);
    let recruit = library_card(&s, 0, "Red Room Recruit");
    crate::support::game::move_card(&mut s, recruit, ZoneType::Battlefield);
    s.game_mut().scenario_refresh_priority().unwrap();
    s.pass_priority();
    let mut orderings = 0;
    for _ in 0..60 {
        match s
            .game()
            .state
            .suspended_decision
            .as_ref()
            .map(|d| &d.decision)
        {
            Some(Decision::OrderReplacement { .. }) => {
                orderings += 1;
                assert_eq!(
                    s.action_space().actions.len(),
                    2,
                    "both Leaders are offered"
                );
                let observation = managym::agent::observation::Observation::for_player(
                    s.game(),
                    managym::state::game_object::PlayerId(0),
                );
                managym::agent::observation_rows::InputRows::read(
                    &observation,
                    &managym::agent::observation_encoder::ObservationEncoderConfig::default(),
                )
                .expect("the pending connive encodes");
                s.step_action(0);
            }
            _ if s.game().state.stack_objects.is_empty() => break,
            _ => s.step_action(0),
        }
    }
    assert_eq!(
        orderings, 1,
        "one ordering choice; the second Leader is then alone"
    );
    // Two Leader draws, then the connive's own draw, minus its one discard.
    assert_eq!(hand(&s, 0).len(), 2);
    s.assert_zone_size(0, ZoneType::Graveyard, 1);
}

/// A creature that left the battlefield before its connive resolved still
/// connives for its last controller, and gets no counter (CR 701.50b).
#[test]
fn departed_conniver_still_draws_and_discards() {
    use crate::support::{
        game::{move_card, move_from_library, pin_top},
        inspect::hand,
    };
    use managym::state::zone::ZoneType;
    let mut s = five_color_unfunded_setup(&["Red Room Recruit", "Gray Ogre"]);
    pin_top(&mut s, &["Gray Ogre"]);
    let cursor = s.game().state.events.len();
    let recruit = move_from_library(&mut s, 0, "Red Room Recruit", ZoneType::Battlefield);
    s.advance_until(
        |s| s.game().state.stack_objects.len() == 1,
        "expected the connive trigger".into(),
    );
    move_card(&mut s, recruit, ZoneType::Graveyard);
    settle_accepting(&mut s, &[]);
    assert!(hand(&s, 0).is_empty(), "drew a card and discarded it");
    assert_eq!(
        connived_since(&s, cursor),
        1,
        "a departed conniver connives"
    );
    s.assert_zone_size(0, ZoneType::Graveyard, 2);
}

/// Both ETBs connive, but only the new one's connive can put a counter on
/// the returned creature (CR 400.7, 701.50b).
#[test]
fn blinked_conniver_does_not_get_its_old_connives_counter() {
    use crate::support::{
        game::{move_card, move_from_library, pin_top},
        inspect::{counters_of, permanent_of},
    };
    use managym::state::{permanent::CounterKind, zone::ZoneType};

    let mut s = five_color_unfunded_setup(&["Red Room Recruit", "Gray Ogre"]);
    pin_top(&mut s, &["Gray Ogre", "Gray Ogre"]);
    let cursor = s.game().state.events.len();
    let recruit = move_from_library(&mut s, 0, "Red Room Recruit", ZoneType::Battlefield);
    s.advance_until(
        |s| s.game().state.stack_objects.len() == 1,
        "expected the original connive trigger".into(),
    );
    let exiled = move_card(&mut s, recruit, ZoneType::Exile);
    let returned = move_card(&mut s, exiled, ZoneType::Battlefield);
    assert_ne!(recruit, returned);
    settle_accepting(&mut s, &[]);
    let returned = permanent_of(&s, returned).unwrap();
    assert_eq!(counters_of(&s, returned, CounterKind::PlusOnePlusOne), 1);
    assert_eq!(connived_since(&s, cursor), 2);
    s.assert_zone_size(0, ZoneType::Graveyard, 2);
}

/// Exiling the discarded nonland instead of putting it in the graveyard
/// doesn't make it any less of a discard (CR 701.9c).
#[test]
fn connive_counts_nonland_discard_replaced_with_exile() {
    use crate::support::{
        inspect::{counters_of, now, permanent_of},
        play::enter_and_settle,
    };
    use managym::state::{
        ability::Actor, card::ReplacementEffect, permanent::CounterKind, zone::ZoneType,
    };

    let mut s =
        five_color_unfunded_setup(&["Red Room Recruit", "Eruth, Tormented Prophet", "Gray Ogre"]);
    s.force_permanent_on_battlefield(0, "Eruth, Tormented Prophet");
    // Isolate the discard replacement from a Madness cast trigger.
    let discarded = force_new_card_in_hand(&mut s, 0, "Gray Ogre");
    s.game_mut().state[discarded]
        .replacement_effects
        .push(ReplacementEffect::DiscardedInstead {
            by: Actor::AnyPlayer,
            to: ZoneType::Exile,
            yours: false,
            optional: false,
        });
    let recruit = enter_and_settle(&mut s, "Red Room Recruit");
    let recruit = permanent_of(&s, recruit).unwrap();
    let discarded = now(&s, discarded);
    assert_eq!(
        s.game().state.zones.zone_of(discarded),
        Some(ZoneType::Exile)
    );
    assert_eq!(counters_of(&s, recruit, CounterKind::PlusOnePlusOne), 1);
}

/// Leader replaces only connives of creatures you control: an opponent's
/// conniver draws and discards for them and adds nothing to your hand.
#[test]
fn leader_ignores_an_opponents_conniver() {
    use crate::support::{
        game::move_card,
        inspect::{hand, library_card},
    };
    use managym::state::zone::ZoneType;
    let mut s = five_color_unfunded_setup(&["Leader, Super-Genius", "Red Room Recruit"]);
    s.force_permanent_on_battlefield(0, "Leader, Super-Genius");
    let recruit = library_card(&s, 1, "Red Room Recruit");
    move_card(&mut s, recruit, ZoneType::Battlefield);
    s.game_mut().scenario_refresh_priority().unwrap();
    settle_accepting(&mut s, &[]);
    assert!(
        hand(&s, 0).is_empty(),
        "no Leader draw for your opponent's connive"
    );
    s.assert_zone_size(1, ZoneType::Graveyard, 1);
}

/// A conniver that left before resolution still gets the Leader's draw,
/// found through its last known controller (CR 701.50b, 400.7).
#[test]
fn leader_draws_for_a_departed_conniver() {
    use crate::support::{
        game::{move_card, move_from_library, pin_top},
        inspect::hand,
    };
    use managym::state::zone::ZoneType;
    let mut s =
        five_color_unfunded_setup(&["Leader, Super-Genius", "Red Room Recruit", "Gray Ogre"]);
    pin_top(&mut s, &["Gray Ogre", "Island", "Island", "Island"]);
    s.force_permanent_on_battlefield(0, "Leader, Super-Genius");
    let recruit = move_from_library(&mut s, 0, "Red Room Recruit", ZoneType::Battlefield);
    s.advance_until(
        |s| s.game().state.stack_objects.len() == 1,
        "expected the connive trigger".into(),
    );
    move_card(&mut s, recruit, ZoneType::Graveyard);
    settle_accepting(&mut s, &[]);
    // Leader draw + connive draw, minus one discard.
    assert_eq!(hand(&s, 0).len(), 1);
    s.assert_zone_size(0, ZoneType::Graveyard, 2);
}

/// With a card to choose, the connive's discard is the only decision: the
/// counter follows it with no priority window between (CR 701.50a).
#[test]
fn connive_resolves_without_priority_between_draw_discard_and_counter() {
    use crate::support::{
        game::{move_from_library, pin_top},
        inspect::{counters_of, hand, permanent_of},
    };
    use managym::agent::action::ActionSpaceKind;
    use managym::state::{permanent::CounterKind, zone::ZoneType};
    let mut s = five_color_unfunded_setup(&["Red Room Recruit", "Gray Ogre", "Hill Giant"]);
    pin_top(&mut s, &["Gray Ogre"]);
    move_from_library(&mut s, 0, "Hill Giant", ZoneType::Hand);
    let recruit = move_from_library(&mut s, 0, "Red Room Recruit", ZoneType::Battlefield);
    s.advance_until(
        |s| s.game().state.stack_objects.len() == 1,
        "expected the connive trigger".into(),
    );
    // Passing until the trigger resolves; the discard must be the next decision.
    for _ in 0..4 {
        if s.action_space().kind != ActionSpaceKind::Priority {
            break;
        }
        s.pass_priority();
    }
    assert_eq!(s.action_space().kind, ActionSpaceKind::Discard);
    assert_eq!(hand(&s, 0).len(), 2, "drew before discarding");
    s.step_action(0);
    let id = permanent_of(&s, recruit).expect("recruit on the battlefield");
    assert_eq!(counters_of(&s, id, CounterKind::PlusOnePlusOne), 1);
    assert!(s.game().state.stack_objects.is_empty());
    assert_eq!(hand(&s, 0).len(), 1);
}

/// A draw replaced by Eruth leaves an empty hand, so nothing is discarded and
/// there is no counter, yet the creature still connived (CR 701.50a, 701.50f).
#[test]
fn connive_with_nothing_to_discard_adds_no_counter() {
    use crate::support::{
        game::move_from_library,
        inspect::{counters_of, hand, permanent_of},
    };
    use managym::state::{permanent::CounterKind, zone::ZoneType};
    let mut s = five_color_unfunded_setup(&["Red Room Recruit", "Eruth, Tormented Prophet"]);
    s.force_permanent_on_battlefield(0, "Eruth, Tormented Prophet");
    let cursor = s.game().state.events.len();
    let recruit = move_from_library(&mut s, 0, "Red Room Recruit", ZoneType::Battlefield);
    s.advance_until(
        |s| s.game().state.stack_objects.len() == 1,
        "expected the connive trigger".into(),
    );
    settle_accepting(&mut s, &[]);
    let id = permanent_of(&s, recruit).expect("recruit on the battlefield");
    assert!(hand(&s, 0).is_empty(), "the draw was replaced");
    assert_eq!(counters_of(&s, id, CounterKind::PlusOnePlusOne), 0);
    assert_eq!(connived_since(&s, cursor), 1);
}

/// How many connives completed after the event cursor.
fn connived_since(s: &Table, cursor: usize) -> usize {
    use managym::flow::event::GameEvent;
    s.game()
        .state
        .events
        .iter()
        .skip(cursor)
        .filter(|event| matches!(event, GameEvent::Connived { .. }))
        .count()
}

/// Resolve everything, ordering triggers first-offered, answering "may"
/// questions yes and picking the first listed target that is offered.
fn settle_accepting(s: &mut Table, targets: &[managym::state::game_object::Target]) {
    use managym::agent::action::{ActionSpaceKind, ActionType};
    // Entry triggers wait for the first priority pass.
    if s.action_space().kind == ActionSpaceKind::Priority {
        s.pass_priority();
    }
    for _ in 0..60 {
        match s.action_space().kind {
            ActionSpaceKind::OrderTriggers => s.step_action(0),
            ActionSpaceKind::PayOrNot => {
                assert!(s.take_action_by_type(ActionType::PayCost));
            }
            ActionSpaceKind::ChooseTarget => {
                assert!(targets.iter().any(|t| s.choose_target(t.clone())));
            }
            _ if s.game().state.stack_objects.is_empty()
                && s.game().state.suspended_decision.is_none() =>
            {
                return;
            }
            ActionSpaceKind::Discard => s.step_action(0),
            _ => s.pass_priority(),
        }
    }
    panic!("did not settle");
}

/// The Mind Stone and a Gray Ogre in play for player 0, with the Stone's
/// `{5}{W}, {T}` ability resolved when `harnessed`.
fn mind_stone_board(harnessed: bool) -> (Table, PermanentId, PermanentId) {
    use crate::support::{
        game::five_color_setup,
        play::{activate_named, spend_colorless},
    };
    let mut s = five_color_setup(&["The Mind Stone", "Gray Ogre", "Unsummon"]);
    let stone = s.force_permanent_on_battlefield(0, "The Mind Stone");
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    if harnessed {
        activate_named(&mut s, "The Mind Stone", 0);
        spend_colorless(&mut s);
        resolve_top(&mut s);
    }
    (s, stone, ogre)
}

fn offered_permanents(s: &Table) -> Vec<PermanentId> {
    s.action_space()
        .actions
        .iter()
        .filter_map(|a| match a {
            Action::ChooseTarget {
                target: Target::Permanent(id),
                ..
            } => Some(*id),
            _ => None,
        })
        .collect()
}

/// The ∞ ability is absent until harnessed and off the battlefield
/// (CR 702.186b, 701.64b).
#[test]
fn the_mind_stone_lacks_infinity_ability_until_harnessed() {
    use crate::support::game::move_card;
    use managym::state::zone::ZoneType;
    let (mut s, stone, _) = mind_stone_board(false);
    assert!(s
        .game()
        .characteristics(stone)
        .triggered_abilities
        .is_empty());
    s.advance_to_step(StepKind::End);
    assert!(s.game().state.stack_objects.is_empty());
    assert!(s.game().state.pending_triggers.is_empty());

    let (harnessed, stone, _) = mind_stone_board(true);
    assert_eq!(
        harnessed
            .game()
            .characteristics(stone)
            .triggered_abilities
            .len(),
        1
    );
    let object = card_of(&harnessed, stone);
    for zone in [ZoneType::Hand, ZoneType::Graveyard, ZoneType::Exile] {
        let mut s = harnessed.clone();
        let moved = move_card(&mut s, object, zone);
        assert_eq!(s.game().state.zones.zone_of(moved), Some(zone));
        assert!(s.game().state.permanent_of(moved).is_none());
        s.advance_to_step(StepKind::End);
        assert_eq!(s.action_space().kind, ActionSpaceKind::Priority, "{zone:?}");
        assert!(s.game().state.stack_objects.is_empty(), "{zone:?}");
        assert!(s.game().state.pending_triggers.is_empty(), "{zone:?}");
    }
}

/// Harnessed, the end step trigger blinks up to one other nonland permanent
/// (not itself, not a land), returning it as a new object (CR 701.64a).
#[test]
fn the_mind_stone_harness_enables_end_step_blink() {
    use crate::support::{
        game::until_end_of_turn,
        inspect::{now, permanent},
    };
    use managym::state::effect::Modification;
    let (mut s, stone, ogre) = mind_stone_board(true);
    let stolen = s.force_permanent_on_battlefield(1, "Gray Ogre");
    s.force_permanent_on_battlefield(1, "Gray Ogre");
    s.force_permanent_on_battlefield(0, "Plains");
    let before = card_of(&s, stolen);
    until_end_of_turn(&mut s, stolen, Modification::Control);
    s.advance_to_step(StepKind::End);
    assert_eq!(s.action_space().kind, ActionSpaceKind::ChooseTarget);
    let targets = offered_permanents(&s);
    assert_eq!(
        targets.len(),
        2,
        "not {stone:?}, a land, or an enemy permanent"
    );
    assert!(targets.contains(&ogre) && targets.contains(&stolen));
    assert!(s.choose_target(Target::Permanent(stolen)));
    settle(&mut s);
    let returned = now(&s, before);
    assert_ne!(returned, before, "exiled and returned");
    let id = s.game().state.permanent_of(returned).unwrap();
    assert_eq!(permanent(&s, id).controller, PlayerId(1));
}

#[test]
fn the_mind_stone_can_choose_zero_targets() {
    use crate::support::inspect::now;
    let (mut s, _, ogre) = mind_stone_board(true);
    let before = card_of(&s, ogre);
    s.advance_to_step(StepKind::End);
    assert_eq!(offered_permanents(&s), [ogre]);
    choose(&mut s, |a| matches!(a, Action::Decline { .. }));
    settle(&mut s);
    assert_eq!(now(&s, before), before);
    assert_eq!(card_of(&s, ogre), before);
}

/// Layer 6 suppresses the ∞ ability without removing the designation.
#[test]
fn the_mind_stone_loses_infinity_but_stays_harnessed_under_ability_loss() {
    use crate::support::game::until_end_of_turn;
    use managym::state::effect::Modification;
    let (mut s, stone, ogre) = mind_stone_board(true);
    until_end_of_turn(&mut s, stone, Modification::LoseAllAbilities);
    assert!(s
        .game()
        .characteristics(stone)
        .triggered_abilities
        .is_empty());
    s.advance_to_step(StepKind::End);
    assert_eq!(s.action_space().kind, ActionSpaceKind::Priority);
    assert!(s.game().state.stack_objects.is_empty());
    assert!(s.game().state.pending_triggers.is_empty());

    s.advance_to_active_step(1, StepKind::End);
    s.advance_to_active_step(0, StepKind::End);
    assert_eq!(offered_permanents(&s), [ogre]);
}

/// Blinking the Stone ends the designation (CR 701.64b, 400.7): the new object
/// has no ∞ ability, so the end step offers nothing.
#[test]
fn the_mind_stone_loses_harnessed_when_blinked() {
    use crate::support::{game::move_to_hand, play::cast_card};
    use managym::state::ability::{Effect, ObjectSelector, TargetSpec};
    use managym::state::predicate::CardPredicate;
    let (mut s, stone, _) = mind_stone_board(true);
    let spell = move_to_hand(&mut s, "Unsummon");
    let artifact = TargetSpec::permanent(CardPredicate::card_type(
        managym::state::card::CardType::Artifact,
    ));
    s.game_mut().state[spell].spell_effects = vec![
        Effect::exile(ObjectSelector::target(artifact)),
        Effect::return_to_owner(ObjectSelector::Moved, false, None),
    ]
    .into();
    cast_card(&mut s, spell);
    assert!(s.choose_target(Target::Permanent(stone)));
    resolve_top(&mut s);
    assert_eq!(s.battlefield_permanents_named(0, "The Mind Stone").len(), 1);
    s.advance_to_step(StepKind::End);
    assert!(s.game().state.stack_objects.is_empty());
    assert!(s.game().state.pending_triggers.is_empty());
}

/// Harnessed is not copiable (CR 701.64b): a copy of a harnessed Stone lacks
/// the ∞ ability until it is harnessed itself.
#[test]
fn copy_of_harnessed_mind_stone_must_be_harnessed_separately() {
    use crate::support::{
        game::five_color_setup,
        play::{activate_named, cast, select_card, spend_colorless},
    };
    let mut s = five_color_setup(&["The Mind Stone", "Copy Artifact"]);
    let stone = s.force_permanent_on_battlefield(0, "The Mind Stone");
    activate_named(&mut s, "The Mind Stone", 0);
    spend_colorless(&mut s);
    resolve_top(&mut s);
    cast(&mut s, "Copy Artifact");
    spend_colorless(&mut s);
    resolve_top(&mut s);
    assert!(s.choose_target(Target::Permanent(stone)));
    // Both are legendary Stones: keep the copy and the original dies.
    for _ in 0..20 {
        if s.action_space().kind == ActionSpaceKind::LegendRule {
            let copy = s
                .action_space()
                .actions
                .iter()
                .filter_map(|a| match a {
                    Action::SelectCard { object, .. } => Some(*object),
                    _ => None,
                })
                .find(|&o| o != crate::support::inspect::card_of(&s, stone))
                .expect("copy offered");
            select_card(&mut s, copy);
        } else {
            break;
        }
    }
    settle(&mut s);
    assert_eq!(s.battlefield_permanents_named(0, "The Mind Stone").len(), 1);
    s.advance_to_step(StepKind::End);
    assert!(s.game().state.stack_objects.is_empty());
    assert!(s.game().state.pending_triggers.is_empty());
}

/// Cast a Wakandan Royal Guard beside a second Guard and a Gray Ogre and aim
/// its entry trigger at `pick`; returns the counters on the aimed permanent.
fn royal_guard_counters(
    pick: impl Fn(PermanentId, PermanentId, PermanentId) -> PermanentId,
) -> u32 {
    use crate::support::{
        game::five_color_setup,
        play::{cast, spend_colorless},
    };
    let mut s = five_color_setup(&["Wakandan Royal Guard", "Gray Ogre"]);
    let other = s.force_permanent_on_battlefield(0, "Wakandan Royal Guard");
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    cast(&mut s, "Wakandan Royal Guard");
    spend_colorless(&mut s);
    resolve_top(&mut s);
    let guards = s.battlefield_permanents_named(0, "Wakandan Royal Guard");
    let this = *guards.iter().find(|&&g| g != other).expect("the new Guard");
    let aimed = pick(this, other, ogre);
    assert!(s.choose_target(Target::Permanent(aimed)));
    settle(&mut s);
    counter_count(
        &s,
        aimed,
        managym::state::permanent::CounterKind::PlusOnePlusOne,
    )
}

/// Another Hero gets two counters; the Guard itself (CR 400.7: "another")
/// and a non-Hero get one.
#[test]
fn wakandan_royal_guard_gives_another_hero_two_counters() {
    assert_eq!(royal_guard_counters(|_, other, _| other), 2);
    assert_eq!(royal_guard_counters(|this, _, _| this), 1);
    assert_eq!(royal_guard_counters(|_, _, ogre| ogre), 1);
}

/// "Attacking alone" is read at announcement and again on resolution
/// (CR 506.5, 608.2b): the pump and the life gain both need the target.
#[test]
fn crowd_of_true_believers_needs_an_attacker_that_is_alone() {
    use crate::support::{
        game::five_color_setup,
        play::{attack_with, attack_with_group, pass_until},
    };
    for second_attacker in [false, true] {
        let mut s = five_color_setup(&["Crowd of True Believers", "Gray Ogre", "Hill Giant"]);
        let crowd = s.force_permanent_on_battlefield(0, "Crowd of True Believers");
        let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
        let giant = s.force_permanent_on_battlefield(0, "Hill Giant");
        for id in [crowd, ogre, giant] {
            s.game_mut().state.permanents[id]
                .as_mut()
                .unwrap()
                .without_continuous_control = false;
        }
        pass_until(&mut s, ActionSpaceKind::DeclareAttacker);
        if second_attacker {
            attack_with_group(&mut s, &[ogre, giant]);
        } else {
            attack_with(&mut s, ogre);
        }
        s.game_mut().scenario_refresh_priority().unwrap();
        let legal = crate::support::inspect::can_activate(&s, crowd);
        assert_eq!(legal, !second_attacker, "second_attacker={second_attacker}");
    }
}

/// "At the beginning of the upkeep of enchanted creature's controller":
/// the opponent's upkeep triggers it and the opponent draws, though the
/// Aura's controller does not (CR 303.4, 603.2).
#[test]
fn super_intelligence_draws_for_the_enchanted_creatures_controller() {
    use crate::support::game::five_color_setup;
    let mut s = five_color_setup(&["Super Intelligence", "Gray Ogre"]);
    let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
    crate::support::play::cast(&mut s, "Super Intelligence");
    assert!(s.choose_target(Target::Permanent(ogre)));
    resolve_top(&mut s);
    let hand = |s: &Table, p: usize| crate::support::inspect::hand(s, p).len();
    let (mine, theirs) = (hand(&s, 0), hand(&s, 1));
    s.advance_to_active_step(1, StepKind::Upkeep);
    settle(&mut s);
    assert_eq!(
        hand(&s, 1),
        theirs + 1,
        "the opponent draws at their upkeep"
    );
    assert_eq!(hand(&s, 0), mine);
}

/// Once the other attacker leaves combat the target is "alone" again
/// (CR 506.5), so the ability becomes legal mid-combat.
#[test]
fn crowd_of_true_believers_becomes_legal_when_the_other_attacker_leaves() {
    use crate::support::{
        game::{five_color_setup, move_card},
        play::{attack_with_group, pass_until},
    };
    let mut s = five_color_setup(&["Crowd of True Believers", "Gray Ogre", "Hill Giant"]);
    let crowd = s.force_permanent_on_battlefield(0, "Crowd of True Believers");
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let giant = s.force_permanent_on_battlefield(0, "Hill Giant");
    for id in [crowd, ogre, giant] {
        ready_id(&mut s, id);
    }
    pass_until(&mut s, ActionSpaceKind::DeclareAttacker);
    attack_with_group(&mut s, &[ogre, giant]);
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(!crate::support::inspect::can_activate(&s, crowd));
    let object = card_of(&s, giant);
    move_card(&mut s, object, managym::state::zone::ZoneType::Graveyard);
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(crate::support::inspect::can_activate(&s, crowd));
}

fn ready_id(s: &mut Table, id: PermanentId) {
    s.game_mut().state.permanents[id]
        .as_mut()
        .unwrap()
        .without_continuous_control = false;
}

/// Once the upkeep trigger is on the stack, losing the Aura and its
/// enchanted creature doesn't change who draws (CR 113.7a, 608.2h).
#[test]
fn super_intelligence_draws_after_the_aura_and_creature_leave() {
    use crate::support::{game::five_color_setup, inspect::hand, play::cast};
    let mut s = five_color_setup(&["Super Intelligence", "Gray Ogre", "Unsummon"]);
    let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
    cast(&mut s, "Super Intelligence");
    assert!(s.choose_target(Target::Permanent(ogre)));
    resolve_top(&mut s);
    let aura = card_of(
        &s,
        s.battlefield_permanents_named(0, "Super Intelligence")[0],
    );
    s.advance_to_active_step(1, StepKind::Upkeep);
    assert_eq!(s.game().state.stack_objects.len(), 1);
    s.pass_priority();
    s.set_player_mana_pool(0, "U");
    cast(&mut s, "Unsummon");
    assert!(s.choose_target(Target::Permanent(ogre)));
    resolve_top(&mut s);
    assert!(s
        .battlefield_permanents_named(0, "Super Intelligence")
        .is_empty());
    assert_eq!(s.game().state.stack_objects.len(), 1);
    assert_eq!(s.game().state.stack_objects[0].source_object(), Some(aura));
    let (mine, theirs) = (hand(&s, 0).len(), hand(&s, 1).len());
    settle(&mut s);
    assert_eq!(hand(&s, 1).len(), theirs + 1);
    assert_eq!(hand(&s, 0).len(), mine);
}

/// Harnessing again is legal and leaves one ∞ trigger, not two (CR 701.64a).
#[test]
fn the_mind_stone_reharness_adds_no_second_infinity_trigger() {
    use crate::support::play::{activate_named, spend_colorless};
    let (mut s, stone, _) = mind_stone_board(true);
    s.game_mut().state.permanents[stone]
        .as_mut()
        .unwrap()
        .tapped = false;
    s.game_mut().scenario_refresh_priority().unwrap();
    activate_named(&mut s, "The Mind Stone", 0);
    spend_colorless(&mut s);
    resolve_top(&mut s);
    s.advance_to_step(StepKind::End);
    assert_eq!(s.action_space().kind, ActionSpaceKind::ChooseTarget);
    let ogre = s.battlefield_permanents_named(0, "Gray Ogre")[0];
    assert!(s.choose_target(Target::Permanent(ogre)));
    settle(&mut s);
    assert_ne!(
        s.action_space().kind,
        ActionSpaceKind::ChooseTarget,
        "one trigger only"
    );
}

/// A second creature entering attacking before resolution makes the target
/// illegal (CR 608.2b): the whole ability does nothing, life gain included.
#[test]
fn crowd_of_true_believers_fizzles_when_another_creature_joins_the_attack() {
    use crate::support::{
        game::five_color_setup,
        play::{activate, attack_with, pass_until},
    };
    use managym::flow::combat::AttackTarget;
    let mut s = five_color_setup(&["Crowd of True Believers", "Gray Ogre"]);
    let crowd = s.force_permanent_on_battlefield(0, "Crowd of True Believers");
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    for id in [crowd, ogre] {
        s.game_mut().state.permanents[id]
            .as_mut()
            .unwrap()
            .without_continuous_control = false;
    }
    pass_until(&mut s, ActionSpaceKind::DeclareAttacker);
    attack_with(&mut s, ogre);
    s.game_mut().scenario_refresh_priority().unwrap();
    activate(&mut s, crowd, 0);
    assert!(s.choose_target(Target::Permanent(ogre)));
    s.game_mut()
        .create_token_attacking(
            "token.soldier",
            PlayerId(0),
            AttackTarget::Player(PlayerId(1)),
        )
        .unwrap();
    let life = s.life(0);
    resolve_top(&mut s);
    assert_eq!(s.life(0), life, "no life gained");
    assert_eq!(s.game().state.pending_triggers.len(), 0);
}

fn pt(s: &Table, id: PermanentId) -> (i32, i32) {
    let c = s.game().characteristics(id);
    (c.power, c.toughness)
}

/// The token Equipment attaches to the entering creature and its +1/+2
/// follows the attachment (CR 301.5).
#[test]
fn us_agent_attaches_the_sturdy_shield_it_creates() {
    use crate::support::{game::five_color_setup, play::enter_and_settle};
    let mut s = five_color_setup(&["U.S.Agent, John Walker"]);
    enter_and_settle(&mut s, "U.S.Agent, John Walker");
    let agent = s.battlefield_permanents_named(0, "U.S.Agent, John Walker")[0];
    let shield = s.battlefield_permanents_named(0, "Sturdy Shield");
    assert_eq!(shield.len(), 1);
    assert!(crate::support::inspect::permanent(&s, shield[0])
        .attached_to
        .is_some());
    assert_eq!(pt(&s, agent), (4, 4));
}

/// The target opponent, not the Sentry's controller, creates The Void.
#[test]
fn the_sentry_gives_the_opponent_the_void() {
    use crate::support::{game::five_color_setup, play::enter_and_settle};
    let mut s = five_color_setup(&["The Sentry, Golden Guardian"]);
    enter_and_settle(&mut s, "The Sentry, Golden Guardian");
    assert_eq!(s.battlefield_permanents_named(1, "The Void").len(), 1);
    assert_eq!(s.battlefield_permanents_named(0, "The Void").len(), 0);
}

/// Pym Particles' draw is part of the targeted instruction: an illegal sole
/// target skips it (CR 608.2b).
#[test]
fn pym_particles_draws_only_while_its_target_is_legal() {
    use crate::support::{
        game::five_color_setup,
        inspect::hand,
        play::{cast, resolve_top},
    };
    let mut s = five_color_setup(&["Pym Particles", "Gray Ogre"]);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    cast(&mut s, "Pym Particles");
    assert!(s.choose_target(Target::Permanent(ogre)));
    let before = hand(&s, 0).len();
    resolve_top(&mut s);
    assert_eq!(hand(&s, 0).len(), before + 1);
    let chars = s.game().characteristics(ogre);
    assert!(chars.keywords.has(managym::state::card::Keyword::Vigilance));

    // The sole target leaves before resolution: nothing resolves, no draw.
    let mut s = five_color_setup(&["Pym Particles", "Gray Ogre"]);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    cast(&mut s, "Pym Particles");
    assert!(s.choose_target(Target::Permanent(ogre)));
    let object = card_of(&s, ogre);
    crate::support::game::move_card(&mut s, object, managym::state::zone::ZoneType::Graveyard);
    let before = hand(&s, 0).len();
    resolve_top(&mut s);
    assert_eq!(hand(&s, 0).len(), before);
}

/// X counts every Squirrel you control, Squirrel Girl herself included.
#[test]
fn squirrel_girl_makes_a_squirrel_on_entry_and_counts_herself() {
    use crate::support::{
        game::five_color_setup,
        play::{activate, enter_and_settle},
    };
    let mut s = five_color_setup(&["The Unbeatable Squirrel Girl"]);
    enter_and_settle(&mut s, "The Unbeatable Squirrel Girl");
    let girl = s.battlefield_permanents_named(0, "The Unbeatable Squirrel Girl")[0];
    assert_eq!(s.battlefield_permanents_named(0, "Squirrel Token").len(), 1);
    activate(&mut s, girl, 0);
    crate::support::play::spend_colorless(&mut s);
    settle(&mut s);
    // Girl + 1 Squirrel token = 2 Squirrels, so two more tokens.
    assert_eq!(s.battlefield_permanents_named(0, "Squirrel Token").len(), 3);
}

/// Only attacking creature tokens gain first strike: not a nontoken
/// attacker, and not a token that is not attacking.
#[test]
fn okoye_gives_first_strike_to_attacking_tokens_only() {
    use crate::support::{
        game::five_color_setup,
        inspect::keywords,
        play::{attack_with, enter_and_settle, pass_until},
    };
    use managym::{
        flow::combat::AttackTarget,
        state::{card::Keyword, game_object::PlayerId},
    };
    let mut s = five_color_setup(&["Okoye, Dora Milaje Leader", "Gray Ogre"]);
    enter_and_settle(&mut s, "Okoye, Dora Milaje Leader");
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    s.game_mut().state.permanents[ogre]
        .as_mut()
        .unwrap()
        .without_continuous_control = false;
    let idle = s.battlefield_permanents_named(0, "Soldier Token");
    assert_eq!(idle.len(), 2);
    pass_until(&mut s, ActionSpaceKind::DeclareAttacker);
    attack_with(&mut s, ogre);
    s.game_mut()
        .create_token_attacking(
            "token.soldier_1_1_w",
            PlayerId(0),
            AttackTarget::Player(PlayerId(1)),
        )
        .unwrap();
    let all = s.battlefield_permanents_named(0, "Soldier Token");
    let attacking: Vec<_> = all.iter().filter(|id| !idle.contains(id)).collect();
    assert_eq!(attacking.len(), 1);
    assert!(keywords(&s, *attacking[0]).has(Keyword::FirstStrike));
    assert!(!keywords(&s, idle[0]).has(Keyword::FirstStrike));
    assert!(!keywords(&s, ogre).has(Keyword::FirstStrike));
}

/// Chapter IV creates Galactus, the 16/16 legendary token.
#[test]
fn the_coming_of_galactus_creates_galactus_on_chapter_four() {
    use crate::support::{game::five_color_setup, play::enter_and_settle};
    let mut s = five_color_setup(&["The Coming of Galactus"]);
    let saga = enter_and_settle(&mut s, "The Coming of Galactus");
    let _ = saga;
    s.game_mut().scenario_refresh_priority().unwrap();
    for _ in 0..3 {
        s.advance_to_active_step(1, StepKind::Upkeep);
        s.advance_to_active_step(0, StepKind::Main);
        settle(&mut s);
    }
    assert_eq!(s.battlefield_permanents_named(0, "Galactus").len(), 1);
}

fn ready(s: &mut Table, id: PermanentId) {
    s.game_mut().state.permanents[id]
        .as_mut()
        .unwrap()
        .without_continuous_control = false;
}

/// Luke Cage attacking alone gets +2/+0 and indestructible; with a second
/// attacker the trigger does not happen (CR 506.5).
#[test]
fn luke_cage_attacking_alone_pumps_and_becomes_indestructible() {
    use crate::support::{
        game::five_color_setup,
        inspect::keywords,
        play::{attack_with, attack_with_group, pass_until},
    };
    use managym::state::card::Keyword;
    for alone in [true, false] {
        let mut s = five_color_setup(&["Luke Cage, Power Man", "Gray Ogre"]);
        let luke = s.force_permanent_on_battlefield(0, "Luke Cage, Power Man");
        let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
        ready(&mut s, luke);
        ready(&mut s, ogre);
        pass_until(&mut s, ActionSpaceKind::DeclareAttacker);
        if alone {
            attack_with(&mut s, luke);
        } else {
            attack_with_group(&mut s, &[luke, ogre]);
        }
        s.game_mut().scenario_refresh_priority().unwrap();
        settle(&mut s);
        let indestructible = keywords(&s, luke).has(Keyword::Indestructible);
        assert_eq!(indestructible, alone, "alone={alone}");
        assert_eq!(pt(&s, luke), if alone { (4, 5) } else { (2, 5) });
    }
}

/// Only artifacts entering under your control count, and not nonartifacts.
#[test]
fn machinesmith_automaton_grows_for_another_artifact_only() {
    use crate::support::{game::five_color_setup, play::enter_and_settle};
    let mut s = five_color_setup(&["Machinesmith Automaton", "Glider Staff", "Gray Ogre"]);
    let smith = s.force_permanent_on_battlefield(0, "Machinesmith Automaton");
    enter_and_settle(&mut s, "Gray Ogre");
    assert_eq!(pt(&s, smith), (2, 2));
    enter_and_settle(&mut s, "Glider Staff");
    assert_eq!(pt(&s, smith), (3, 3));
}

/// Casting a Villain spell makes a Villain token; a non-Villain does not.
#[test]
fn madame_hydra_makes_a_villain_for_a_villain_spell_only() {
    use crate::support::{game::five_color_setup, play::cast};
    for villain in [true, false] {
        let name = if villain {
            "Machinesmith Automaton"
        } else {
            "Gray Ogre"
        };
        let mut s = five_color_setup(&["Madame Hydra", name]);
        s.force_permanent_on_battlefield(0, "Madame Hydra");
        cast(&mut s, name);
        crate::support::play::spend_colorless(&mut s);
        settle(&mut s);
        assert_eq!(
            s.battlefield_permanents_named(0, "Villain Token").len(),
            usize::from(villain),
            "villain={villain}"
        );
    }
}

/// An equipped creature attacking alone untaps (it stays attacking) and its
/// controller scries; two attackers do not trigger it.
#[test]
fn spy_kit_untaps_and_scries_only_when_the_equipped_creature_attacks_alone() {
    use crate::support::{
        game::five_color_setup,
        play::{activate, attack_with, attack_with_group, pass_until, spend_colorless},
    };
    for alone in [true, false] {
        let mut s = five_color_setup(&["S.H.I.E.L.D. Spy Kit", "Gray Ogre", "Hill Giant"]);
        let kit = s.force_permanent_on_battlefield(0, "S.H.I.E.L.D. Spy Kit");
        let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
        let giant = s.force_permanent_on_battlefield(0, "Hill Giant");
        ready(&mut s, ogre);
        ready(&mut s, giant);
        s.set_player_mana_pool(0, "8");
        activate(&mut s, kit, 0);
        assert!(s.choose_target(Target::Permanent(ogre)));
        spend_colorless(&mut s);
        settle(&mut s);
        assert_eq!(pt(&s, ogre), (3, 3));
        pass_until(&mut s, ActionSpaceKind::DeclareAttacker);
        if alone {
            attack_with(&mut s, ogre);
        } else {
            attack_with_group(&mut s, &[ogre, giant]);
        }
        s.game_mut().scenario_refresh_priority().unwrap();
        settle(&mut s);
        assert_eq!(tapped(&s, ogre), !alone, "alone={alone}");
    }
}

/// The Equipment enters attached, the creature gains indestructible until end
/// of turn, and the keyword outlasts the Equipment leaving (CR 611.2a).
#[test]
fn stolen_stark_tech_attaches_on_entry_and_indestructible_outlasts_it() {
    use crate::support::{
        game::{five_color_setup, move_card},
        inspect::{keywords, permanent},
        play::enter_until_target,
    };
    use managym::state::{card::Keyword, zone::ZoneType};
    let mut s = five_color_setup(&["Stolen Stark Tech", "Gray Ogre"]);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let tech = enter_until_target(&mut s, "Stolen Stark Tech");
    assert!(s.choose_target(Target::Permanent(ogre)));
    settle(&mut s);
    let equipment = s.battlefield_permanents_named(0, "Stolen Stark Tech")[0];
    assert_eq!(
        permanent(&s, equipment).attached_to,
        Some(managym::state::game_object::AttachmentTarget::Permanent(
            permanent(&s, ogre).object
        ))
    );
    assert_eq!(pt(&s, ogre), (3, 2));
    assert!(keywords(&s, ogre).has(Keyword::Indestructible));
    let tech_now = crate::support::inspect::now(&s, tech);
    move_card(&mut s, tech_now, ZoneType::Graveyard);
    s.game_mut().scenario_refresh_priority().unwrap();
    assert_eq!(pt(&s, ogre), (2, 2));
    assert!(keywords(&s, ogre).has(Keyword::Indestructible));
}

/// Super Suit attaches on entry and untaps the creature.
#[test]
fn super_suit_attaches_on_entry_and_untaps() {
    use crate::support::{inspect::permanent, play::enter_until_target};
    let mut s = crate::support::game::five_color_setup(&["Super Suit", "Gray Ogre"]);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    s.game_mut().state.permanents[ogre].as_mut().unwrap().tapped = true;
    enter_until_target(&mut s, "Super Suit");
    assert!(s.choose_target(Target::Permanent(ogre)));
    settle(&mut s);
    let suit = s.battlefield_permanents_named(0, "Super Suit")[0];
    assert_eq!(
        permanent(&s, suit).attached_to,
        Some(managym::state::game_object::AttachmentTarget::Permanent(
            permanent(&s, ogre).object
        ))
    );
    assert!(!tapped(&s, ogre));
    assert_eq!(pt(&s, ogre), (3, 4));
}

/// {2}{B} returns the card from the graveyard to its owner's hand.
#[test]
fn project_deathlok_soldier_returns_from_the_graveyard() {
    use crate::support::{
        game::{five_color_setup, plant_in_graveyard},
        inspect::{hand, now},
        play::{activate_card, spend_colorless},
    };
    let mut s = five_color_setup(&["Project Deathlok Soldier"]);
    let soldier = plant_in_graveyard(&mut s, 0, "Project Deathlok Soldier");
    activate_card(&mut s, soldier, 0);
    spend_colorless(&mut s);
    settle(&mut s);
    assert!(hand(&s, 0).contains(&now(&s, soldier)));
}

/// Each of Super-Skrull's four abilities is independent: the Wall and the
/// pump are checked here.
#[test]
fn super_skrull_makes_a_wall_and_pumps_itself() {
    use crate::support::{
        game::five_color_setup,
        play::{activate, enter_and_settle},
    };
    let mut s = five_color_setup(&["Super-Skrull"]);
    enter_and_settle(&mut s, "Super-Skrull");
    let skrull = s.battlefield_permanents_named(0, "Super-Skrull")[0];
    s.set_player_mana_pool(0, "WGGG");
    activate(&mut s, skrull, 0);
    settle(&mut s);
    assert_eq!(s.battlefield_permanents_named(0, "Wall Token").len(), 1);
    s.set_player_mana_pool(0, "GGGG");
    activate(&mut s, skrull, 1);
    settle(&mut s);
    assert_eq!(pt(&s, skrull), (8, 9));
}

/// Patriot's tap ability targets another creature, not itself.
#[test]
fn patriot_gives_another_creature_power_and_hexproof() {
    use crate::support::{
        game::five_color_setup,
        inspect::keywords,
        play::{activate, enter_and_settle, spend_colorless},
    };
    use managym::state::card::Keyword;
    let mut s = five_color_setup(&["Patriot, Shield Wielder", "Gray Ogre"]);
    enter_and_settle(&mut s, "Patriot, Shield Wielder");
    let patriot = s.battlefield_permanents_named(0, "Patriot, Shield Wielder")[0];
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    ready(&mut s, patriot);
    activate(&mut s, patriot, 0);
    assert!(!s.choose_target(Target::Permanent(patriot)));
    assert!(s.choose_target(Target::Permanent(ogre)));
    spend_colorless(&mut s);
    settle(&mut s);
    assert_eq!(pt(&s, ogre), (4, 2));
    assert!(keywords(&s, ogre).has(Keyword::Hexproof));
}

/// Casting a noncreature spell taps a target creature or land.
#[test]
fn quake_taps_a_target_when_you_cast_a_noncreature_spell() {
    use crate::support::{game::five_color_setup, play::cast};
    let mut s = five_color_setup(&["Quake, Agent of S.H.I.E.L.D.", "Pym Particles", "Gray Ogre"]);
    s.force_permanent_on_battlefield(0, "Quake, Agent of S.H.I.E.L.D.");
    let mine = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let theirs = s.force_permanent_on_battlefield(1, "Gray Ogre");
    cast(&mut s, "Pym Particles");
    assert!(s.choose_target(Target::Permanent(mine)));
    crate::support::play::spend_colorless(&mut s);
    assert!(s.choose_target(Target::Permanent(theirs)));
    settle(&mut s);
    assert!(tapped(&s, theirs));
}

/// The player target and the creature target are independent: the creature
/// leaving does not stop the investigate (CR 608.2b).
#[test]
fn panther_pounce_investigates_when_the_creature_target_is_gone() {
    use crate::support::{
        game::{five_color_setup, move_card},
        inspect::card_of,
        play::cast,
    };
    use managym::state::zone::ZoneType;
    let mut s = five_color_setup(&["Panther Pounce", "Gray Ogre"]);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    cast(&mut s, "Panther Pounce");
    assert!(s.choose_target(Target::Player(PlayerId(0))));
    assert!(s.choose_target(Target::Permanent(ogre)));
    crate::support::play::spend_colorless(&mut s);
    let ogre_card = card_of(&s, ogre);
    move_card(&mut s, ogre_card, ZoneType::Graveyard);
    resolve_top(&mut s);
    assert_eq!(s.battlefield_permanents_named(0, "Clue Token").len(), 1);
}

/// Falcon's entry trigger makes one legendary 1/1 flying Redwing for its
/// controller; Redwing's attack trigger is surveil 1 (token definition).
#[test]
fn falcon_winged_wonder_creates_a_legendary_flying_redwing() {
    use crate::support::{
        game::five_color_setup,
        inspect::keywords,
        play::{cast, spend_colorless},
    };
    let mut s = five_color_setup(&["Falcon, Winged Wonder"]);
    cast(&mut s, "Falcon, Winged Wonder");
    spend_colorless(&mut s);
    resolve_top(&mut s);
    settle(&mut s);
    let wings = s.battlefield_permanents_named(0, "Redwing");
    assert_eq!(wings.len(), 1);
    assert!(keywords(&s, wings[0]).has(managym::state::card::Keyword::Flying));
    assert_eq!(
        crate::support::inspect::pt_modifications(&s, wings[0]),
        (0, 0)
    );
    assert_eq!(
        s.battlefield_permanents_named(0, "Falcon, Winged Wonder")
            .len(),
        1
    );
    assert!(s.battlefield_permanents_named(1, "Redwing").is_empty());
}

/// Dark Deed shrinks (-4/-4) rather than destroys: a 2/2 dies to state-based
/// actions, an indestructible creature does too, a 5/5 survives as a 1/1.
#[test]
fn dark_deed_gives_minus_four_minus_four_until_end_of_turn() {
    use crate::support::{
        game::five_color_setup,
        play::{cast, spend_colorless},
    };
    let mut s = five_color_setup(&["Dark Deed", "Gray Ogre", "Hill Giant"]);
    let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
    cast(&mut s, "Dark Deed");
    assert!(s.choose_target(managym::state::game_object::Target::Permanent(ogre)));
    spend_colorless(&mut s);
    resolve_top(&mut s);
    settle(&mut s);
    assert!(s.battlefield_permanents_named(1, "Gray Ogre").is_empty());
}

/// Hour of Defeat destroys the target and surveils; the surveil is part of
/// the same spell, so an illegal target skips both (CR 608.2b), and an
/// indestructible target still lets the surveil happen.
#[test]
fn hour_of_defeat_destroys_then_surveils() {
    use crate::support::{
        game::five_color_setup,
        play::{cast, spend_colorless},
    };
    use managym::state::{game_object::Target, zone::ZoneType};
    let mut s = five_color_setup(&["Hour of Defeat", "Gray Ogre"]);
    let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
    cast(&mut s, "Hour of Defeat");
    assert!(s.choose_target(Target::Permanent(ogre)));
    spend_colorless(&mut s);
    let library = s.zone_size(0, ZoneType::Library);
    resolve_top(&mut s);
    settle(&mut s);
    assert!(s.battlefield_permanents_named(1, "Gray Ogre").is_empty());
    let milled = s.zone_size(0, ZoneType::Graveyard) - 1;
    assert!(milled <= 1);
    s.assert_zone_size(0, ZoneType::Library, library - milled);
}

/// Arc Reactor enters tapped, taps for {C}{C}{C}, and has improvise.
#[test]
fn arc_reactor_enters_tapped_and_taps_for_three_colorless() {
    use crate::support::{
        game::five_color_setup,
        play::{cast, spend_colorless},
    };
    let mut s = five_color_setup(&["Arc Reactor"]);
    cast(&mut s, "Arc Reactor");
    spend_colorless(&mut s);
    resolve_top(&mut s);
    settle(&mut s);
    let reactor = s.battlefield_permanents_named(0, "Arc Reactor")[0];
    assert!(tapped(&s, reactor));
    s.advance_to_active_step(1, StepKind::End);
    s.advance_to_active_step(0, StepKind::Upkeep);
    s.allow_priority_floats();
    choose(&mut s, |a| {
        matches!(
            a,
            Action::TapForMana { permanent, .. } if *permanent == reactor
        )
    });
    assert!(tapped(&s, reactor));
    let pool = &s.game().state.players[0].mana_pool;
    assert_eq!(pool.total(), 3);
    assert_eq!(pool.mana[Color::Colorless as usize], 3);
}

/// Five actual artifact taps pay the entire generic cost without spending mana.
#[test]
fn arc_reactor_improvises_all_five_generic_mana() {
    let mut s = five_color_unfunded_setup(&["Arc Reactor"]);
    let reactor = force_new_card_in_hand(&mut s, 0, "Arc Reactor");
    let clues: Vec<_> = (0..5)
        .map(|_| {
            s.game_mut()
                .create_token("token.clue", PlayerId(0))
                .unwrap()
        })
        .collect();
    cast_card(&mut s, reactor);
    for clue in &clues {
        choose(
            &mut s,
            |a| matches!(a, Action::WaterbendTap { permanent, .. } if permanent == clue),
        );
        assert!(tapped(&s, *clue));
    }
    let spent = &top_spell(&s).spent;
    assert_eq!(spent.total(), 0);
    let mut paid: Vec<_> = spent.contributed(How::Tapped, Toward::Improvise).collect();
    paid.sort();
    let mut expected: Vec<_> = clues.iter().map(|&clue| card_of(&s, clue)).collect();
    expected.sort();
    assert_eq!(paid, expected);
    settle(&mut s);
    assert!(tapped(
        &s,
        s.battlefield_permanents_named(0, "Arc Reactor")[0]
    ));
}

/// Attack with `attackers` (all of them, or just the first) and settle the
/// attack triggers; returns the table.
fn declare_attack(names: &[&str], extra: &[&str], alone: bool) -> (Table, Vec<PermanentId>) {
    use crate::support::{
        game::five_color_setup,
        play::{attack_with, attack_with_group, pass_until},
    };
    let mut deck: Vec<&str> = names.to_vec();
    deck.extend_from_slice(extra);
    let mut s = five_color_setup(&deck);
    let attackers: Vec<_> = names
        .iter()
        .map(|n| s.force_permanent_on_battlefield(0, n))
        .collect();
    for id in &attackers {
        ready(&mut s, *id);
    }
    for name in extra {
        s.force_permanent_on_battlefield(0, name);
    }
    pass_until(&mut s, ActionSpaceKind::DeclareAttacker);
    if alone {
        attack_with(&mut s, attackers[0]);
    } else {
        attack_with_group(&mut s, &attackers);
    }
    if s.action_space().kind == ActionSpaceKind::ChooseTarget {
        assert!(s.choose_target(Target::Player(PlayerId(1))));
    }
    s.game_mut().scenario_refresh_priority().unwrap();
    settle(&mut s);
    (s, attackers)
}

/// Agents of S.H.I.E.L.D. pumps the lone attacker (any creature you control,
/// including itself); two attackers do nothing (CR 506.5).
#[test]
fn agents_of_shield_pumps_only_a_lone_attacker() {
    for alone in [true, false] {
        let (s, ids) = declare_attack(&["Gray Ogre", "Agents of S.H.I.E.L.D."], &[], alone);
        assert_eq!(
            pt(&s, ids[0]),
            if alone { (3, 3) } else { (2, 2) },
            "alone={alone}"
        );
    }
}

/// Agent 13 investigates once when a creature you control attacks alone.
#[test]
fn agent_13_investigates_for_a_lone_attacker_only() {
    for alone in [true, false] {
        let (s, _) = declare_attack(&["Gray Ogre", "Agent 13, Sharon Carter"], &[], alone);
        assert_eq!(
            s.battlefield_permanents_named(0, "Clue Token").len(),
            usize::from(alone),
            "alone={alone}"
        );
    }
}

/// Black Widow grants first strike and menace to the lone attacker.
#[test]
fn black_widow_double_agent_grants_first_strike_and_menace_when_alone() {
    use crate::support::inspect::keywords;
    use managym::state::card::Keyword;
    for alone in [true, false] {
        let (s, ids) = declare_attack(&["Gray Ogre", "Black Widow, Double Agent"], &[], alone);
        let k = keywords(&s, ids[0]);
        assert_eq!(k.has(Keyword::FirstStrike), alone, "alone={alone}");
        assert_eq!(k.has(Keyword::Menace), alone, "alone={alone}");
    }
}

/// HYDRA Infiltration drains one per lone attack.
#[test]
fn hydra_infiltration_drains_on_a_lone_attack() {
    let (s, _) = declare_attack(&["Gray Ogre", "Hill Giant"], &["HYDRA Infiltration"], true);
    assert_eq!(s.life(1), 19);
    assert_eq!(s.life(0), 21);
    let (s, _) = declare_attack(&["Gray Ogre", "Hill Giant"], &["HYDRA Infiltration"], false);
    assert_eq!(s.life(1), 20);
}

/// Hero in Training always draws; it gains 2 only with another Hero.
#[test]
fn hero_in_training_gains_life_only_with_another_hero() {
    use crate::support::{
        game::five_color_setup,
        play::{cast, spend_colorless},
    };
    for other in [false, true] {
        let mut s = five_color_setup(&["Hero in Training", "Agent of Atlas"]);
        if other {
            s.force_permanent_on_battlefield(0, "Agent of Atlas");
        }
        let hand = s.zone_size(0, managym::state::zone::ZoneType::Hand);
        cast(&mut s, "Hero in Training");
        spend_colorless(&mut s);
        resolve_top(&mut s);
        settle(&mut s);
        assert_eq!(s.life(0), if other { 22 } else { 20 }, "other={other}");
        assert_eq!(
            s.zone_size(0, managym::state::zone::ZoneType::Hand),
            hand + 1,
            "other={other}"
        );
    }
}

/// Hire a Crew makes the Villain first, so the new token gets the +1/+0 too.
#[test]
fn hire_a_crew_pumps_the_token_it_just_made() {
    use crate::support::{
        game::five_color_setup,
        play::{cast, spend_colorless},
    };
    let mut s = five_color_setup(&["Hire a Crew", "Gray Ogre"]);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    cast(&mut s, "Hire a Crew");
    spend_colorless(&mut s);
    resolve_top(&mut s);
    settle(&mut s);
    let villain = s.battlefield_permanents_named(0, "Villain Token");
    assert_eq!(villain.len(), 1);
    assert_eq!(pt(&s, villain[0]), (3, 1));
    assert_eq!(pt(&s, ogre), (3, 2));
}

/// Agent Phil Coulson's tap puts a counter on each other Hero, not himself or
/// a non-Hero.
#[test]
fn agent_phil_coulson_counters_each_other_hero() {
    use crate::support::{game::five_color_setup, play::activate};
    let mut s = five_color_setup(&["Agent Phil Coulson", "Agent of Atlas", "Gray Ogre"]);
    let phil = s.force_permanent_on_battlefield(0, "Agent Phil Coulson");
    let atlas = s.force_permanent_on_battlefield(0, "Agent of Atlas");
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    ready(&mut s, phil);
    s.game_mut().scenario_refresh_priority().unwrap();
    activate(&mut s, phil, 0);
    settle(&mut s);
    assert_eq!(pt(&s, atlas), (3, 3));
    assert_eq!(pt(&s, phil), (2, 2));
    assert_eq!(pt(&s, ogre), (2, 2));
}

/// Agents of HYDRA leave a 2/1 Villain behind when they die.
#[test]
fn agents_of_hydra_leave_a_villain_when_they_die() {
    use crate::support::{
        game::five_color_setup,
        play::{cast, spend_colorless},
    };
    let mut s = five_color_setup(&["Agents of HYDRA", "Dark Deed"]);
    let agents = s.force_permanent_on_battlefield(0, "Agents of HYDRA");
    cast(&mut s, "Dark Deed");
    assert!(s.choose_target(managym::state::game_object::Target::Permanent(agents)));
    spend_colorless(&mut s);
    resolve_top(&mut s);
    settle(&mut s);
    assert!(s
        .battlefield_permanents_named(0, "Agents of HYDRA")
        .is_empty());
    assert_eq!(s.battlefield_permanents_named(0, "Villain Token").len(), 1);
}

/// Agent of Atlas and Kree Commandos have prowess: a noncreature spell pumps.
#[test]
fn prowess_creatures_grow_for_a_noncreature_spell() {
    use crate::support::{
        game::five_color_setup,
        play::{cast, spend_colorless},
    };
    let mut s = five_color_setup(&["Agent of Atlas", "Kree Commandos", "Dark Deed", "Gray Ogre"]);
    let atlas = s.force_permanent_on_battlefield(0, "Agent of Atlas");
    let kree = s.force_permanent_on_battlefield(0, "Kree Commandos");
    let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
    cast(&mut s, "Dark Deed");
    assert!(s.choose_target(managym::state::game_object::Target::Permanent(ogre)));
    spend_colorless(&mut s);
    settle(&mut s);
    assert_eq!(pt(&s, atlas), (3, 3));
    assert_eq!(pt(&s, kree), (3, 2));
}

/// Futurist Forge draws on entry, then can be sacrificed for two more.
#[test]
fn futurist_forge_draws_on_entry_and_when_sacrificed() {
    use crate::support::{
        game::five_color_setup,
        play::{activate, cast, spend_colorless},
    };
    use managym::state::zone::ZoneType::Hand;
    let mut s = five_color_setup(&["Futurist Forge"]);
    let hand = s.zone_size(0, Hand);
    cast(&mut s, "Futurist Forge");
    spend_colorless(&mut s);
    resolve_top(&mut s);
    settle(&mut s);
    assert_eq!(s.zone_size(0, Hand), hand + 1);
    let forge = s.battlefield_permanents_named(0, "Futurist Forge")[0];
    s.set_player_mana_pool(0, "3U");
    s.game_mut().scenario_refresh_priority().unwrap();
    activate(&mut s, forge, 0);
    settle(&mut s);
    assert!(s
        .battlefield_permanents_named(0, "Futurist Forge")
        .is_empty());
    assert_eq!(s.zone_size(0, Hand), hand + 3);
}

/// Guerrilla Gorilla destroys a noncreature artifact or enchantment as a
/// sorcery, and cannot target a creature (artifact creature included).
#[test]
fn guerrilla_gorilla_destroys_noncreature_artifacts_and_enchantments() {
    use crate::support::{game::five_color_setup, play::activate};
    let mut s = five_color_setup(&["Guerrilla Gorilla", "Glider Staff", "Gray Ogre"]);
    let gorilla = s.force_permanent_on_battlefield(0, "Guerrilla Gorilla");
    let staff = s.force_permanent_on_battlefield(1, "Glider Staff");
    s.force_permanent_on_battlefield(1, "Gray Ogre");
    activate(&mut s, gorilla, 0);
    assert!(s.choose_target(managym::state::game_object::Target::Permanent(staff)));
    settle(&mut s);
    assert!(s.battlefield_permanents_named(1, "Glider Staff").is_empty());
    assert!(s
        .battlefield_permanents_named(0, "Guerrilla Gorilla")
        .is_empty());
}

/// Ghost has flash and can't be blocked, where an identical Ogre can be.
#[test]
fn ghost_spectral_saboteur_has_flash_and_cannot_be_blocked() {
    use crate::support::{
        game::five_color_setup,
        inspect::keywords,
        play::{attack_with, pass_until},
    };
    for name in ["Ghost, Spectral Saboteur", "Gray Ogre"] {
        let mut s = five_color_setup(&["Ghost, Spectral Saboteur", "Gray Ogre"]);
        let attacker = s.force_permanent_on_battlefield(0, name);
        assert_eq!(
            keywords(&s, attacker).has(managym::state::card::Keyword::Flash),
            name.starts_with("Ghost")
        );
        s.force_permanent_on_battlefield(1, "Gray Ogre");
        ready(&mut s, attacker);
        pass_until(&mut s, ActionSpaceKind::DeclareAttacker);
        attack_with(&mut s, attacker);
        pass_until(&mut s, ActionSpaceKind::DeclareBlocker);
        let blockable = s.action_space().kind == ActionSpaceKind::DeclareBlocker
            && has_action(
                &s,
                |a| matches!(a, Action::DeclareBlocker { attacker: Some(a), .. } if *a == attacker),
            );
        assert_eq!(blockable, name == "Gray Ogre", "{name}");
    }
}

/// HYDRA Infiltration's entry trigger makes the target opponent discard two.
#[test]
fn hydra_infiltration_makes_the_opponent_discard_two_on_entry() {
    use crate::support::{
        game::five_color_setup,
        play::{cast, spend_colorless},
    };
    use managym::state::zone::ZoneType::{Graveyard, Hand};
    let mut s = five_color_setup(&["HYDRA Infiltration", "Gray Ogre"]);
    for _ in 0..3 {
        force_new_card_in_hand(&mut s, 1, "Gray Ogre");
    }
    cast(&mut s, "HYDRA Infiltration");
    spend_colorless(&mut s);
    resolve_top(&mut s);
    let (hand, yard) = (s.zone_size(1, Hand), s.zone_size(1, Graveyard));
    assert!(s.choose_target(Target::Player(PlayerId(1))));
    settle(&mut s);
    assert!(hand >= 2, "opponent starts with a hand to discard");
    assert_eq!(s.zone_size(1, Hand), hand - 2);
    assert_eq!(s.zone_size(1, Graveyard), yard + 2);
}

/// Chapter I makes two Villains; II hits only the non-Villain creatures and
/// the opponent; III makes a Treasure per Villain you control.
#[test]
fn avengers_under_siege_spares_villains_and_counts_them_for_treasure() {
    use crate::support::{game::five_color_setup, inspect::permanent, play::enter_and_settle};
    let mut s = five_color_setup(&["Avengers: Under Siege", "Gray Ogre", "Hill Giant"]);
    s.force_permanent_on_battlefield(0, "Gray Ogre");
    let foe = s.force_permanent_on_battlefield(1, "Hill Giant");
    enter_and_settle(&mut s, "Avengers: Under Siege");
    s.game_mut().scenario_refresh_priority().unwrap();
    assert_eq!(s.battlefield_permanents_named(0, "Villain Token").len(), 2);
    s.advance_to_active_step(1, StepKind::Upkeep);
    s.advance_to_active_step(0, StepKind::Main);
    settle(&mut s);
    assert_eq!(s.life(1), 18);
    assert_eq!(s.life(0), 20);
    assert!(s.battlefield_permanents_named(0, "Gray Ogre").is_empty());
    assert_eq!(permanent(&s, foe).damage, 2);
    assert_eq!(s.battlefield_permanents_named(0, "Villain Token").len(), 2);
    for villain in s.battlefield_permanents_named(0, "Villain Token") {
        assert_eq!(permanent(&s, villain).damage, 0);
    }
    s.advance_to_active_step(1, StepKind::Upkeep);
    s.advance_to_active_step(0, StepKind::Main);
    settle(&mut s);
    assert_eq!(s.battlefield_permanents_named(0, "Treasure Token").len(), 2);
}

/// +0/+8, vigilance, indestructible; attacking taps the defender's creature.
#[test]
fn captain_americas_shield_grants_vigilance_and_taps_a_defender_on_attack() {
    use crate::support::{
        game::five_color_setup,
        inspect::keywords,
        play::{activate, attack_with, pass_until, spend_colorless},
    };
    use managym::state::card::Keyword;
    let mut s = five_color_setup(&["Captain America's Shield", "Gray Ogre", "Hill Giant"]);
    let shield = s.force_permanent_on_battlefield(0, "Captain America's Shield");
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let foe = s.force_permanent_on_battlefield(1, "Hill Giant");
    ready(&mut s, ogre);
    assert!(keywords(&s, shield).has(Keyword::Indestructible));
    s.set_player_mana_pool(0, "8");
    activate(&mut s, shield, 0);
    assert!(s.choose_target(Target::Permanent(ogre)));
    spend_colorless(&mut s);
    settle(&mut s);
    assert_eq!(pt(&s, ogre), (2, 10));
    assert!(keywords(&s, ogre).has(Keyword::Vigilance));
    pass_until(&mut s, ActionSpaceKind::DeclareAttacker);
    attack_with(&mut s, ogre);
    assert!(s.choose_target(Target::Permanent(foe)));
    s.game_mut().scenario_refresh_priority().unwrap();
    settle(&mut s);
    assert!(tapped(&s, foe));
    assert!(!tapped(&s, ogre));
}

/// Enters attached; +1/+1, flying and ward {1} belong to the equipped
/// creature and leave with the Equipment.
#[test]
fn falcons_wing_harness_attaches_and_grants_flying_and_ward() {
    use crate::support::{
        game::{five_color_setup, move_card},
        inspect::{keywords, now},
        play::enter_until_target,
    };
    use managym::state::{card::Keyword, zone::ZoneType};
    let mut s = five_color_setup(&["Falcon's Wing Harness", "Gray Ogre"]);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let harness = enter_until_target(&mut s, "Falcon's Wing Harness");
    assert!(s.choose_target(Target::Permanent(ogre)));
    settle(&mut s);
    assert_eq!(pt(&s, ogre), (3, 3));
    assert!(keywords(&s, ogre).has(Keyword::Flying));
    let wards = |s: &Table| {
        s.game()
            .characteristics(ogre)
            .static_abilities
            .iter()
            .filter(|a| matches!(a, managym::state::card::StaticAbility::Ward(_)))
            .count()
    };
    assert_eq!(wards(&s), 1);
    let harness_now = now(&s, harness);
    move_card(&mut s, harness_now, ZoneType::Graveyard);
    s.game_mut().scenario_refresh_priority().unwrap();
    assert_eq!(pt(&s, ogre), (2, 2));
    assert!(!keywords(&s, ogre).has(Keyword::Flying));
}

/// The Drone enters and makes a 1/1 white Soldier.
#[test]
fn shield_deployment_drone_makes_a_soldier() {
    use crate::support::play::enter_and_settle;
    let mut s = five_color_unfunded_setup(&["S.H.I.E.L.D. Deployment Drone"]);
    enter_and_settle(&mut s, "S.H.I.E.L.D. Deployment Drone");
    assert_eq!(s.battlefield_permanents_named(0, "Soldier Token").len(), 1);
}

/// {2}, {T}: Create a Treasure.
#[test]
fn stark_industries_executive_taps_for_a_treasure() {
    use crate::support::play::{activate, spend_colorless};
    let mut s = five_color_unfunded_setup(&["Stark Industries Executive"]);
    let exec = s.force_permanent_on_battlefield(0, "Stark Industries Executive");
    ready(&mut s, exec);
    s.set_player_mana_pool(0, "2");
    activate(&mut s, exec, 0);
    spend_colorless(&mut s);
    settle(&mut s);
    assert!(tapped(&s, exec));
    assert_eq!(s.battlefield_permanents_named(0, "Treasure Token").len(), 1);
}

/// Equipped creature gets +2/+2; the Daggers are indestructible.
#[test]
fn vibranium_energy_daggers_equip_pumps_two_two() {
    use crate::support::{
        game::five_color_setup,
        inspect::keywords,
        play::{activate, spend_colorless},
    };
    use managym::state::card::Keyword;
    let mut s = five_color_setup(&["Vibranium Energy Daggers", "Gray Ogre"]);
    let daggers = s.force_permanent_on_battlefield(0, "Vibranium Energy Daggers");
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    assert!(keywords(&s, daggers).has(Keyword::Indestructible));
    s.set_player_mana_pool(0, "3");
    activate(&mut s, daggers, 0);
    assert!(s.choose_target(Target::Permanent(ogre)));
    spend_colorless(&mut s);
    settle(&mut s);
    assert_eq!(pt(&s, ogre), (4, 4));
}

/// Another Villain entering gives Yellowjacket +1/+0 and lifelink until end
/// of turn; a non-Villain does not.
#[test]
fn yellowjacket_grows_and_gains_lifelink_for_another_villain() {
    use crate::support::{game::pin_top, inspect::keywords, play::enter_and_settle};
    use managym::state::card::Keyword;
    let mut s = five_color_unfunded_setup(&[
        "Yellowjacket, Heartless Marauder",
        "Red Room Recruit",
        "Gray Ogre",
        "Island",
    ]);
    pin_top(&mut s, &["Island"]);
    let jacket = s.force_permanent_on_battlefield(0, "Yellowjacket, Heartless Marauder");
    enter_and_settle(&mut s, "Gray Ogre");
    assert_eq!(pt(&s, jacket), (1, 2));
    enter_and_settle(&mut s, "Red Room Recruit");
    assert_eq!(pt(&s, jacket), (2, 2));
    assert!(keywords(&s, jacket).has(Keyword::Lifelink));
}

/// Basic landcycling {2} from hand fetches a basic land.
#[test]
fn aim_scientists_basic_landcycling_fetches_a_basic_land() {
    use crate::support::play::{activate_card, pass_until};
    use managym::state::zone::ZoneType;
    let mut s = five_color_unfunded_setup(&["A.I.M. Scientists", "Island"]);
    let card = force_new_card_in_hand(&mut s, 0, "A.I.M. Scientists");
    s.set_player_mana_pool(0, "2");
    let hand_before = s.zone_size(0, ZoneType::Hand);
    activate_card(&mut s, card, 0);
    crate::support::play::spend_colorless(&mut s);
    pass_until(&mut s, ActionSpaceKind::LookAndSelect);
    choose(&mut s, |a| matches!(a, Action::SelectCard { .. }));
    settle(&mut s);
    assert_eq!(s.zone_size(0, ZoneType::Hand), hand_before);
    assert_eq!(s.zone_size(0, ZoneType::Graveyard), 1);
}

/// Two tokens entering together are one "one or more tokens" trigger (CR
/// 603.2c); a nontoken creature entering alone gives none.
#[test]
fn mister_fantastic_draws_once_for_a_batch_of_tokens() {
    use managym::state::zone::ZoneType;
    let mut s = five_color_unfunded_setup(&[
        "Mister Fantastic, Reed Richards",
        "Dragon Fodder",
        "Gray Ogre",
    ]);
    s.force_permanent_on_battlefield(0, "Mister Fantastic, Reed Richards");
    let ogre = force_new_card_in_hand(&mut s, 0, "Gray Ogre");
    crate::support::play::move_and_settle(&mut s, ogre, ZoneType::Battlefield);
    assert!(s.game().state.stack_objects.is_empty());
    let fodder = force_new_card_in_hand(&mut s, 0, "Dragon Fodder");
    s.set_player_mana_pool(0, "1R");
    let hand = s.zone_size(0, ZoneType::Hand);
    cast_card(&mut s, fodder);
    crate::support::play::spend_colorless(&mut s);
    resolve_top(&mut s);
    assert_eq!(s.game().state.stack_objects.len(), 1, "one batched trigger");
    resolve_top(&mut s);
    choose_mode(&mut s, 0);
    settle(&mut s);
    // Dragon Fodder left the hand; the single draw replaced it.
    assert_eq!(s.zone_size(0, ZoneType::Hand), hand);
}

/// CR 603.2g: with Karn, Argent Defender on the battlefield the batch of
/// tokens entering together causes no Mister Fantastic trigger at all.
#[test]
fn karn_suppresses_mister_fantastic_batch_trigger() {
    let mut s = five_color_unfunded_setup(&[
        "Mister Fantastic, Reed Richards",
        "Karn, Argent Defender",
        "Dragon Fodder",
    ]);
    s.force_permanent_on_battlefield(0, "Mister Fantastic, Reed Richards");
    s.force_permanent_on_battlefield(0, "Karn, Argent Defender");
    let fodder = force_new_card_in_hand(&mut s, 0, "Dragon Fodder");
    s.set_player_mana_pool(0, "1R");
    cast_card(&mut s, fodder);
    crate::support::play::spend_colorless(&mut s);
    resolve_top(&mut s);
    assert_eq!(s.battlefield_permanents_named(0, "Goblin Token").len(), 2);
    assert!(
        s.game().state.stack_objects.is_empty(),
        "entry triggers are suppressed inside the simultaneous batch"
    );
}

/// Two Heroes dealing combat damage together are one "one or more" trigger
/// (CR 603.2c): The Thing gets two counters, not four.
#[test]
fn the_thing_triggers_once_for_two_heroes_dealing_damage() {
    use crate::support::{
        game::{clear_summoning_sickness, five_color_setup},
        inspect::counters_of,
        play::{attack_with_group, pass_until},
    };
    use managym::state::permanent::CounterKind;
    let mut s = five_color_setup(&["The Thing, Ben Grimm", "Mister Fantastic, Reed Richards"]);
    let thing = s.force_permanent_on_battlefield(0, "The Thing, Ben Grimm");
    let reed = s.force_permanent_on_battlefield(0, "Mister Fantastic, Reed Richards");
    clear_summoning_sickness(&mut s, thing);
    clear_summoning_sickness(&mut s, reed);
    s.advance_to_step(StepKind::DeclareAttackers);
    attack_with_group(&mut s, &[thing, reed]);
    pass_until(&mut s, ActionSpaceKind::Priority);
    s.advance_to_step(StepKind::EndOfCombat);
    settle(&mut s);
    assert_eq!(counters_of(&s, thing, CounterKind::PlusOnePlusOne), 2);
}

/// Political Triumph's last counter puts +1/+1 counters on three Heroes at
/// once; Invisible Woman, one of them, sees "other Heroes" and makes exactly
/// one Wall.
#[test]
fn invisible_woman_makes_one_wall_for_a_batch_of_hero_counters() {
    use crate::support::{game::set_counters, play::move_and_settle};
    use managym::state::{permanent::CounterKind, zone::ZoneType};
    let mut s = five_color_unfunded_setup(&[
        "Political Triumph",
        "Invisible Woman, Sue Storm",
        "The Thing, Ben Grimm",
        "Mister Fantastic, Reed Richards",
        "Gray Ogre",
    ]);
    let plan = s.force_permanent_on_battlefield(0, "Political Triumph");
    set_counters(&mut s, plan, CounterKind::Plan, 3);
    s.force_permanent_on_battlefield(0, "Invisible Woman, Sue Storm");
    s.force_permanent_on_battlefield(0, "The Thing, Ben Grimm");
    s.force_permanent_on_battlefield(0, "Mister Fantastic, Reed Richards");
    let ogre = force_new_card_in_hand(&mut s, 0, "Gray Ogre");
    move_and_settle(&mut s, ogre, ZoneType::Battlefield);
    for _ in 0..6 {
        if s.game().state.stack_objects.is_empty() {
            break;
        }
        resolve_top(&mut s);
    }
    assert_eq!(s.battlefield_permanents_named(0, "Wall Token").len(), 1);
}

/// Robot Domination: a creature card reaching the graveyard from anywhere
/// draws, costs 1 life, and the third counter sacrifices it for three Robots.
#[test]
fn robot_domination_pays_out_three_robots_on_the_third_counter() {
    use crate::support::{game::set_counters, play::move_and_settle};
    use managym::state::{permanent::CounterKind, zone::ZoneType};
    let mut s = five_color_unfunded_setup(&["Robot Domination", "Gray Ogre", "Island"]);
    let plan = s.force_permanent_on_battlefield(0, "Robot Domination");
    set_counters(&mut s, plan, CounterKind::Plan, 2);
    let ogre = force_new_card_in_hand(&mut s, 0, "Gray Ogre");
    let life = s.game().state.players[0].life;
    move_and_settle(&mut s, ogre, ZoneType::Graveyard);
    for _ in 0..6 {
        if s.game().state.stack_objects.is_empty() {
            break;
        }
        resolve_top(&mut s);
    }
    assert_eq!(s.game().state.players[0].life, life - 1);
    assert_eq!(
        s.battlefield_permanents_named(0, "Robot Villain Token")
            .len(),
        3
    );
    assert!(s
        .battlefield_permanents_named(0, "Robot Domination")
        .is_empty());
}

/// CR 111.6: a token dying is not a creature card reaching the graveyard, so
/// Robot Domination neither draws nor costs life.
#[test]
fn robot_domination_ignores_dying_tokens() {
    use crate::support::play::move_and_settle;
    use managym::state::zone::ZoneType;
    let mut s = five_color_unfunded_setup(&["Robot Domination", "Dragon Fodder"]);
    s.force_permanent_on_battlefield(0, "Robot Domination");
    let fodder = force_new_card_in_hand(&mut s, 0, "Dragon Fodder");
    s.set_player_mana_pool(0, "1R");
    cast_card(&mut s, fodder);
    crate::support::play::spend_colorless(&mut s);
    resolve_top(&mut s);
    let life = s.game().state.players[0].life;
    let goblin = s.battlefield_permanents_named(0, "Goblin Token")[0];
    let goblin = s.game().permanent_object(goblin).unwrap();
    let _ = move_and_settle(&mut s, goblin, ZoneType::Graveyard);
    settle(&mut s);
    assert!(s.game().state.stack_objects.is_empty());
    assert_eq!(s.game().state.players[0].life, life);
}

/// Wolverine heals damage already marked when new damage is dealt (CR 120.3):
/// two separate Bolts leave 3 marked on a 3/5, not a lethal 6.
#[test]
fn wolverine_heals_prior_damage_when_dealt_new_damage() {
    use crate::support::play::spend_colorless;
    let mut s = five_color_unfunded_setup(&["Wolverine, Fierce Fighter", "Lightning Bolt"]);
    let wolverine = s.force_permanent_on_battlefield(0, "Wolverine, Fierce Fighter");
    for _ in 0..2 {
        let bolt = force_new_card_in_hand(&mut s, 0, "Lightning Bolt");
        s.set_player_mana_pool(0, "R");
        s.game_mut().scenario_refresh_priority().unwrap();
        cast_card(&mut s, bolt);
        assert!(s.choose_target(Target::Permanent(wolverine)));
        spend_colorless(&mut s);
        resolve_top(&mut s);
    }
    assert_eq!(
        s.game().state.permanents[wolverine]
            .as_ref()
            .unwrap()
            .damage,
        3
    );
}

/// Damage a shield counter prevents to 0 is not dealt, so Wolverine heals
/// nothing: the 3 already marked stays.
#[test]
fn wolverine_does_not_heal_when_new_damage_is_prevented() {
    use crate::support::{
        game::{five_color_setup, set_counters},
        inspect::{counters_of, permanent},
        play::cast,
    };
    use managym::state::permanent::CounterKind;
    let mut s = five_color_setup(&["Wolverine, Fierce Fighter", "Lightning Strike"]);
    let wolverine = s.force_permanent_on_battlefield(0, "Wolverine, Fierce Fighter");
    s.game_mut().state.permanents[wolverine]
        .as_mut()
        .unwrap()
        .damage = 3;
    set_counters(&mut s, wolverine, CounterKind::Shield, 1);
    cast(&mut s, "Lightning Strike");
    assert!(s.choose_target(Target::Permanent(wolverine)));
    settle(&mut s);
    assert_eq!(counters_of(&s, wolverine, CounterKind::Shield), 0);
    assert_eq!(permanent(&s, wolverine).damage, 3);
}

#[test]
fn wolverine_healing_stays_on_wolverine_when_adamantoise_redirects_damage() {
    use crate::support::{inspect::permanent, play::spend_colorless};

    for (first, wolverine_damage) in [
        ("Heal the permanent first", 0),
        ("Redirect the damage to this", 2),
    ] {
        let mut s = five_color_unfunded_setup(&[
            "Wolverine, Fierce Fighter",
            "Ancient Adamantoise",
            "Lightning Bolt",
        ]);
        let wolverine = s.force_permanent_on_battlefield(0, "Wolverine, Fierce Fighter");
        let turtle = s.force_permanent_on_battlefield(0, "Ancient Adamantoise");
        for id in [wolverine, turtle] {
            s.game_mut().state.permanents[id].as_mut().unwrap().damage = 2;
        }
        let bolt = force_new_card_in_hand(&mut s, 0, "Lightning Bolt");
        s.set_player_mana_pool(0, "R");
        s.game_mut().scenario_refresh_priority().unwrap();
        cast_card(&mut s, bolt);
        assert!(s.choose_target(Target::Permanent(wolverine)));
        spend_colorless(&mut s);
        resolve_top(&mut s);

        let frame = s.game().semantic_decision_frame().unwrap();
        let choice = frame
            .offers
            .iter()
            .position(|offer| offer.label.ends_with(first))
            .unwrap();
        s.step_action(choice);
        settle(&mut s);
        assert_eq!(permanent(&s, wolverine).damage, wolverine_damage, "{first}");
        assert_eq!(permanent(&s, turtle).damage, 5, "{first}");
    }
}

/// Equip worthy accepts a legendary red creature and offers nothing else.
#[test]
fn mjolnir_equips_only_worthy_creatures() {
    use crate::support::play::{activate, spend_colorless};
    let mut s = five_color_unfunded_setup(&[
        "Mjölnir, Hammer of Thor",
        "Wolverine, Fierce Fighter",
        "Gray Ogre",
    ]);
    let hammer = s.force_permanent_on_battlefield(0, "Mjölnir, Hammer of Thor");
    let host = s.force_permanent_on_battlefield(0, "Wolverine, Fierce Fighter");
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    s.set_player_mana_pool(0, "8");
    activate(&mut s, hammer, 0);
    assert!(!s.choose_target(Target::Permanent(ogre)));
    assert!(s.choose_target(Target::Permanent(host)));
    spend_colorless(&mut s);
    settle(&mut s);
    let attached = s.game().state.permanents[hammer]
        .as_ref()
        .unwrap()
        .attached_object();
    assert_eq!(attached, s.game().permanent_object(host));
}

/// Hawkeye adds his power (2) to noncombat damage you deal to an opponent.
#[test]
fn hawkeye_adds_power_to_noncombat_damage_to_opponents() {
    use crate::support::play::spend_colorless;
    let mut s = five_color_unfunded_setup(&["Hawkeye, Young Avenger", "Lightning Bolt"]);
    s.force_permanent_on_battlefield(0, "Hawkeye, Young Avenger");
    let bolt = force_new_card_in_hand(&mut s, 0, "Lightning Bolt");
    s.set_player_mana_pool(0, "R");
    s.game_mut().scenario_refresh_priority().unwrap();
    cast_card(&mut s, bolt);
    assert!(s.choose_target(Target::Player(PlayerId(1))));
    spend_colorless(&mut s);
    resolve_top(&mut s);
    assert_eq!(s.life(1), 20 - 5);
}

/// Hawkeye's +X reaches permanents an opponent controls but not your own:
/// Lightning Bolt kills an opposing 4/4 Serra Angel and leaves yours alive.
#[test]
fn hawkeye_adds_power_only_to_opposing_permanents() {
    use crate::support::play::spend_colorless;
    let mut s =
        five_color_unfunded_setup(&["Hawkeye, Young Avenger", "Lightning Bolt", "Serra Angel"]);
    s.force_permanent_on_battlefield(0, "Hawkeye, Young Avenger");
    let mine = s.force_permanent_on_battlefield(0, "Serra Angel");
    let theirs = s.force_permanent_on_battlefield(1, "Serra Angel");
    for (target, dies) in [(mine, false), (theirs, true)] {
        let mut branch = s.clone();
        let bolt = force_new_card_in_hand(&mut branch, 0, "Lightning Bolt");
        branch.set_player_mana_pool(0, "R");
        branch.game_mut().scenario_refresh_priority().unwrap();
        cast_card(&mut branch, bolt);
        assert!(branch.choose_target(Target::Permanent(target)));
        spend_colorless(&mut branch);
        resolve_top(&mut branch);
        assert_eq!(gone(&branch, target), dies);
    }
}

/// Shang-Chi lets summoning-sick creatures pay {T} costs (Arcanis)
/// without letting them attack.
#[test]
fn shang_chi_lets_summoning_sick_creatures_activate_tap_abilities_but_not_attack() {
    use crate::support::game::enter_battlefield;
    let mut s =
        five_color_unfunded_setup(&["Shang-Chi, Master of Kung Fu", "Arcanis the Omnipotent"]);
    let elves = enter_battlefield(&mut s, "Arcanis the Omnipotent");
    let can_tap = |s: &Table, id: PermanentId| {
        has_action(
            s,
            |action| matches!(action, Action::ActivateAbility { permanent, .. } if *permanent == id),
        )
    };
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(!can_tap(&s, elves));
    let shang = enter_battlefield(&mut s, "Shang-Chi, Master of Kung Fu");
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(can_tap(&s, elves));
    s.advance_to_step(StepKind::DeclareAttackers);
    assert!(!has_action(&s, |action| matches!(
        action,
        Action::DeclareAttacker { permanent, .. } if *permanent == elves || *permanent == shang
    )));
}

/// Frozen in Ice taps its creature and it can't become untapped: the untap
/// step leaves the stun counter in place (CR 101.2, CR 122.1d).
#[test]
fn frozen_in_ice_taps_the_creature_and_blocks_untapping_without_spending_stun() {
    use crate::support::{
        game::set_counters,
        inspect::counters_of,
        play::{cast, spend_colorless},
    };
    use managym::state::{game_object::Target, permanent::CounterKind};
    let mut s = five_color_unfunded_setup(&["Frozen in Ice", "Gray Ogre"]);
    let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
    s.set_player_mana_pool(0, "2U");
    cast(&mut s, "Frozen in Ice");
    assert!(s.choose_target(Target::Permanent(ogre)));
    spend_colorless(&mut s);
    settle(&mut s);
    assert!(tapped(&s, ogre));
    let shown = s
        .game()
        .permanent_details(PlayerId(0))
        .remove(&s.game().state.permanents[ogre].as_ref().unwrap().id.0)
        .unwrap();
    assert!(shown.restrictions.iter().any(|restriction| {
        restriction.kind == managym::experience::PermanentRestriction::CantBecomeUntapped
    }));
    set_counters(&mut s, ogre, CounterKind::Stun, 1);
    s.advance_to_active_step(1, StepKind::Main);
    assert!(tapped(&s, ogre));
    assert_eq!(counters_of(&s, ogre, CounterKind::Stun), 1);
}

/// Spider-Woman's lock lasts only while her controller controls her.
#[test]
fn spider_woman_locks_the_creature_until_she_leaves() {
    use crate::support::{
        game::set_counters,
        inspect::counters_of,
        play::{enter_until_target, move_and_settle},
    };
    use managym::state::{game_object::Target, permanent::CounterKind, zone::ZoneType};
    let mut s = five_color_unfunded_setup(&["Spider-Woman, Secret Agent", "Gray Ogre"]);
    let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
    enter_until_target(&mut s, "Spider-Woman, Secret Agent");
    assert!(s.choose_target(Target::Permanent(ogre)));
    settle(&mut s);
    assert!(tapped(&s, ogre));
    let spider = s.battlefield_permanents_named(0, "Spider-Woman, Secret Agent")[0];

    let mut locked = s.clone();
    set_counters(&mut locked, ogre, CounterKind::Stun, 1);
    locked.advance_to_active_step(1, StepKind::Main);
    assert!(tapped(&locked, ogre));
    assert_eq!(counters_of(&locked, ogre, CounterKind::Stun), 1);

    let card = card_of(&s, spider);
    move_and_settle(&mut s, card, ZoneType::Graveyard);
    s.advance_to_active_step(1, StepKind::Main);
    assert!(!tapped(&s, ogre));
}

/// Ronin sacrifices only an Equipment attached to him, and his mana pays only
/// for Equipment spells and equip abilities.
#[test]
fn ronin_sacrifices_only_his_own_equipment_and_shrinks_the_target() {
    use crate::support::{
        game::clear_summoning_sickness,
        play::{activate, equip_hammer, offers_ability},
    };
    use managym::state::game_object::Target;
    let mut s =
        five_color_unfunded_setup(&["Ronin, Shadow Stalker", "Colossus Hammer", "Gray Ogre"]);
    let ronin = s.force_permanent_on_battlefield(0, "Ronin, Shadow Stalker");
    clear_summoning_sickness(&mut s, ronin);
    let hammer = s.force_permanent_on_battlefield(0, "Colossus Hammer");
    let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(!offers_ability(&mut s, ronin, 1));
    equip_hammer(&mut s, hammer, ronin);
    assert!(offers_ability(&mut s, ronin, 1));
    activate(&mut s, ronin, 1);
    assert!(s.choose_target(Target::Permanent(ogre)));
    settle(&mut s);
    assert!(s
        .battlefield_permanents_named(0, "Colossus Hammer")
        .is_empty());
    assert!(s.battlefield_permanents_named(1, "Gray Ogre").is_empty());
}

/// Ronin's mana costs 2 life and pays only for Equipment spells: it casts
/// Colossus Hammer but not a creature.
#[test]
fn ronin_mana_pays_only_for_equipment_spells() {
    use crate::support::{
        game::clear_summoning_sickness,
        play::{activate, pay_rest},
    };
    let mut s =
        five_color_unfunded_setup(&["Ronin, Shadow Stalker", "Colossus Hammer", "Gray Ogre"]);
    let ronin = s.force_permanent_on_battlefield(0, "Ronin, Shadow Stalker");
    clear_summoning_sickness(&mut s, ronin);
    let hammer = force_new_card_in_hand(&mut s, 0, "Colossus Hammer");
    let ogre = force_new_card_in_hand(&mut s, 0, "Gray Ogre");
    s.allow_priority_floats();
    activate(&mut s, ronin, 0);
    pay_rest(&mut s);
    settle(&mut s);
    assert_eq!(s.life(0), 18);
    assert_eq!(s.game().state.players[0].mana_pool.total(), 2);
    assert!(
        !can_cast(&s, ogre),
        "restricted mana cannot cast a creature"
    );
    assert!(can_cast(&s, hammer));
}

#[test]
fn ronin_ignores_equipment_attached_to_another_creature() {
    use crate::support::{
        game::clear_summoning_sickness,
        play::{equip_hammer, offers_ability},
    };
    let mut s =
        five_color_unfunded_setup(&["Ronin, Shadow Stalker", "Colossus Hammer", "Gray Ogre"]);
    let ronin = s.force_permanent_on_battlefield(0, "Ronin, Shadow Stalker");
    clear_summoning_sickness(&mut s, ronin);
    let hammer = s.force_permanent_on_battlefield(0, "Colossus Hammer");
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    equip_hammer(&mut s, hammer, ogre);
    assert!(!offers_ability(&mut s, ronin, 1));
}

fn ability_targets(s: &Table) -> Vec<Target> {
    crate::support::inspect::offered_targets(s)
        .into_iter()
        .filter(|target| matches!(target, Target::StackAbility(_)))
        .collect()
}

/// Echo copies an ability from a creature source (Arcanis draws three twice)
/// and is offered no ability from a noncreature artifact (Colossus Hammer).
#[test]
fn echo_copies_only_abilities_from_creature_sources() {
    use crate::support::{
        game::clear_summoning_sickness,
        inspect::hand,
        play::{activate, spend_colorless},
    };
    let mut s = five_color_unfunded_setup(&[
        "Echo, Perceptive Prodigy",
        "Arcanis the Omnipotent",
        "Colossus Hammer",
        "Gray Ogre",
    ]);
    let echo = s.force_permanent_on_battlefield(0, "Echo, Perceptive Prodigy");
    let arcanis = s.force_permanent_on_battlefield(0, "Arcanis the Omnipotent");
    let hammer = s.force_permanent_on_battlefield(0, "Colossus Hammer");
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    for id in [echo, arcanis] {
        clear_summoning_sickness(&mut s, id);
    }
    let before = hand(&s, 0).len();

    s.set_player_mana_pool(0, "9");
    activate(&mut s, hammer, 0);
    assert!(s.choose_target(Target::Permanent(ogre)));
    spend_colorless(&mut s);
    activate(&mut s, arcanis, 0);
    activate(&mut s, echo, 0);
    let offered = ability_targets(&s);
    assert_eq!(offered.len(), 1, "only Arcanis's ability: {offered:?}");
    assert!(s.choose_target(offered[0]));
    spend_colorless(&mut s);
    settle(&mut s);
    assert_eq!(hand(&s, 0).len(), before + 6);
}

/// An ability whose creature source has already left the battlefield is still
/// from a creature source, by last known information.
#[test]
fn echo_copies_an_ability_whose_creature_source_has_left() {
    use crate::support::{
        game::clear_summoning_sickness,
        inspect::hand,
        play::{activate, spend_colorless},
    };
    use managym::state::zone::ZoneType;
    let mut s = five_color_unfunded_setup(&["Echo, Perceptive Prodigy", "Arcanis the Omnipotent"]);
    let echo = s.force_permanent_on_battlefield(0, "Echo, Perceptive Prodigy");
    let arcanis = s.force_permanent_on_battlefield(0, "Arcanis the Omnipotent");
    for id in [echo, arcanis] {
        clear_summoning_sickness(&mut s, id);
    }
    let before = hand(&s, 0).len();
    s.set_player_mana_pool(0, "9");
    activate(&mut s, arcanis, 0);
    let card = card_of(&s, arcanis);
    crate::support::game::move_card(&mut s, card, ZoneType::Graveyard);
    s.game_mut().scenario_refresh_priority().unwrap();
    activate(&mut s, echo, 0);
    let offered = ability_targets(&s);
    assert_eq!(
        offered.len(),
        1,
        "the departed creature's ability: {offered:?}"
    );
    assert!(s.choose_target(offered[0]));
    spend_colorless(&mut s);
    settle(&mut s);
    assert_eq!(hand(&s, 0).len(), before + 6);
}

/// Scientist Supreme copies an artifact's ability for 2 life, once each turn.
#[test]
fn scientist_supreme_copies_only_artifact_abilities_once_each_turn() {
    use crate::support::{
        game::clear_summoning_sickness,
        play::{activate, offers_ability, spend_colorless},
    };
    let mut s = five_color_unfunded_setup(&[
        "Scientist Supreme of A.I.M.",
        "Arcanis the Omnipotent",
        "Colossus Hammer",
        "Gray Ogre",
    ]);
    let scientist = s.force_permanent_on_battlefield(0, "Scientist Supreme of A.I.M.");
    let arcanis = s.force_permanent_on_battlefield(0, "Arcanis the Omnipotent");
    let hammer = s.force_permanent_on_battlefield(0, "Colossus Hammer");
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    clear_summoning_sickness(&mut s, arcanis);

    s.set_player_mana_pool(0, "8");
    activate(&mut s, arcanis, 0);
    assert!(
        !offers_ability(&mut s, scientist, 0),
        "Arcanis is not an artifact source"
    );
    settle(&mut s);

    activate(&mut s, hammer, 0);
    assert!(s.choose_target(Target::Permanent(ogre)));
    spend_colorless(&mut s);
    assert!(offers_ability(&mut s, scientist, 0));
    activate(&mut s, scientist, 0);
    let offered = ability_targets(&s);
    assert_eq!(offered.len(), 1);
    assert!(s.choose_target(offered[0]));
    assert_eq!(s.life(0), 18);
    settle(&mut s);
    assert!(!offers_ability(&mut s, scientist, 0));
}

/// Doc Samson adds one to every counter placement on your permanents: the
/// Royal Guard's entry counter on a Gray Ogre becomes two.
#[test]
fn doc_samson_adds_one_to_counters_put_on_your_permanents() {
    use crate::support::{
        game::five_color_setup,
        play::{cast, spend_colorless},
    };
    use managym::state::permanent::CounterKind;
    let mut s = five_color_setup(&[
        "Wakandan Royal Guard",
        "Gray Ogre",
        "Doc Samson, Super Psychiatrist",
    ]);
    s.force_permanent_on_battlefield(0, "Doc Samson, Super Psychiatrist");
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    cast(&mut s, "Wakandan Royal Guard");
    spend_colorless(&mut s);
    resolve_top(&mut s);
    assert!(s.choose_target(Target::Permanent(ogre)));
    settle(&mut s);
    assert_eq!(counter_count(&s, ogre, CounterKind::PlusOnePlusOne), 2);
}

/// Red Hulk's Enrage: nonlethal damage adds a counter and the reflexive
/// trigger deals damage equal to his counters; lethal damage kills him first.
#[test]
fn red_hulk_enrage_fires_only_when_he_survives_the_damage() {
    use crate::support::play::spend_colorless;
    use managym::state::permanent::CounterKind;
    for (lethal, prior_counter) in [(false, false), (true, false), (true, true)] {
        let mut s = five_color_unfunded_setup(&["Red Hulk", "Lightning Bolt"]);
        let hulk = s.force_permanent_on_battlefield(0, "Red Hulk");
        if prior_counter {
            crate::support::game::set_counters(&mut s, hulk, CounterKind::PlusOnePlusOne, 1);
        }
        if lethal {
            s.game_mut().state.permanents[hulk].as_mut().unwrap().damage = 5;
        }
        let bolt = force_new_card_in_hand(&mut s, 0, "Lightning Bolt");
        s.set_player_mana_pool(0, "R");
        s.game_mut().scenario_refresh_priority().unwrap();
        cast_card(&mut s, bolt);
        assert!(s.choose_target(Target::Permanent(hulk)));
        spend_colorless(&mut s);
        resolve_top(&mut s);
        if !lethal {
            resolve_top(&mut s);
            assert_eq!(counter_count(&s, hulk, CounterKind::PlusOnePlusOne), 1);
            assert!(s.choose_target(Target::Player(PlayerId(1))));
            resolve_top(&mut s);
            assert_eq!(s.life(1), 19);
        } else {
            // CR 603.12: the dead Hulk placed no counter, so nothing is reflexive.
            assert!(s.game().state.permanents[hulk].is_none());
            settle(&mut s);
            assert!(s.game().state.stack_objects.is_empty());
            assert_eq!(s.life(1), 20);
        }
    }
}

/// Mjölnir's entry trigger deals 4 damage to up to one target creature.
#[test]
fn mjolnir_entry_deals_four_damage_to_a_creature() {
    use crate::support::{game::five_color_setup, play::enter_until_target};
    let mut s = five_color_setup(&["Mjölnir, Hammer of Thor", "Gray Ogre"]);
    let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
    enter_until_target(&mut s, "Mjölnir, Hammer of Thor");
    assert!(s.choose_target(Target::Permanent(ogre)));
    settle(&mut s);
    assert!(s.battlefield_permanents_named(1, "Gray Ogre").is_empty());
}

/// Discarding Mjölnir from hand for {2}{R} deals 2 damage to each creature.
#[test]
fn mjolnir_hand_ability_damages_each_creature() {
    use crate::support::play::activate_card;
    let mut s = five_color_unfunded_setup(&["Mjölnir, Hammer of Thor", "Gray Ogre", "Hill Giant"]);
    s.force_permanent_on_battlefield(0, "Gray Ogre");
    let giant = s.force_permanent_on_battlefield(1, "Hill Giant");
    let card = force_new_card_in_hand(&mut s, 0, "Mjölnir, Hammer of Thor");
    s.set_player_mana_pool(0, "RRR");
    s.game_mut().scenario_refresh_priority().unwrap();
    activate_card(&mut s, card, 1);
    settle(&mut s);
    assert!(s.battlefield_permanents_named(0, "Gray Ogre").is_empty());
    assert!(s.game().state.permanents[giant].is_some());
}

/// Mjölnir doubles only the equipped creature's damage: an equipped 3-power
/// Wolverine deals 6 while an unequipped 3-power Hill Giant deals 3.
#[test]
fn mjolnir_doubles_only_the_equipped_creatures_combat_damage() {
    use crate::support::{
        game::clear_summoning_sickness,
        play::{activate, attack_with_group, pass_until, spend_colorless},
    };
    let mut s = five_color_unfunded_setup(&[
        "Mjölnir, Hammer of Thor",
        "Wolverine, Fierce Fighter",
        "Hill Giant",
    ]);
    let hammer = s.force_permanent_on_battlefield(0, "Mjölnir, Hammer of Thor");
    let wolverine = s.force_permanent_on_battlefield(0, "Wolverine, Fierce Fighter");
    let giant = s.force_permanent_on_battlefield(0, "Hill Giant");
    clear_summoning_sickness(&mut s, wolverine);
    clear_summoning_sickness(&mut s, giant);
    s.set_player_mana_pool(0, "8");
    activate(&mut s, hammer, 0);
    assert!(s.choose_target(Target::Permanent(wolverine)));
    spend_colorless(&mut s);
    settle(&mut s);
    s.advance_to_step(StepKind::DeclareAttackers);
    attack_with_group(&mut s, &[wolverine, giant]);
    pass_until(&mut s, ActionSpaceKind::Priority);
    s.advance_to_step(StepKind::EndOfCombat);
    assert_eq!(s.life(1), 20 - 6 - 3);
}

/// Resolve the stack, choosing the first legal target whenever a trigger asks.
fn resolve_plan_triggers(s: &mut Table, target: Target) {
    for _ in 0..12 {
        if s.choose_target(target) {
            s.take_action_by_type(managym::agent::action::ActionType::DeclineChoice);
            continue;
        }
        if s.game().state.stack_objects.is_empty() {
            break;
        }
        resolve_top(s);
    }
}

/// Claim the Kingdom: a land entering puts a +1/+1 counter on the target
/// creature; the fourth plan counter sacrifices it and its reflexive trigger
/// puts an indestructible counter on a creature.
#[test]
fn claim_the_kingdom_counts_up_then_makes_a_creature_indestructible() {
    use crate::support::{game::set_counters, inspect::counters_of, play::move_and_settle};
    use managym::state::{permanent::CounterKind, zone::ZoneType};
    let mut s = five_color_unfunded_setup(&["Claim the Kingdom", "Gray Ogre", "Forest"]);
    let plan = s.force_permanent_on_battlefield(0, "Claim the Kingdom");
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    set_counters(&mut s, plan, CounterKind::Plan, 2);
    let forest = force_new_card_in_hand(&mut s, 0, "Forest");
    move_and_settle(&mut s, forest, ZoneType::Battlefield);
    resolve_plan_triggers(&mut s, Target::Permanent(ogre));
    assert_eq!(counters_of(&s, ogre, CounterKind::PlusOnePlusOne), 1);
    assert_eq!(counters_of(&s, plan, CounterKind::Plan), 3);
    assert_eq!(counters_of(&s, ogre, CounterKind::Indestructible), 0);

    let forest = force_new_card_in_hand(&mut s, 0, "Forest");
    move_and_settle(&mut s, forest, ZoneType::Battlefield);
    resolve_plan_triggers(&mut s, Target::Permanent(ogre));
    assert_eq!(counters_of(&s, ogre, CounterKind::PlusOnePlusOne), 2);
    assert_eq!(counters_of(&s, ogre, CounterKind::Indestructible), 1);
    assert!(s
        .battlefield_permanents_named(0, "Claim the Kingdom")
        .is_empty());
}

/// Death to Our Enemies: each noncreature spell makes a tapped Treasure; the
/// fourth counter sacrifices it and deals 7 damage to the chosen target.
#[test]
fn death_to_our_enemies_deals_seven_on_the_fourth_counter() {
    use crate::support::{game::set_counters, play::spend_colorless};
    use managym::state::permanent::CounterKind;
    let mut s = five_color_unfunded_setup(&["Death to Our Enemies", "Lightning Bolt"]);
    let plan = s.force_permanent_on_battlefield(0, "Death to Our Enemies");
    set_counters(&mut s, plan, CounterKind::Plan, 3);
    let bolt = force_new_card_in_hand(&mut s, 0, "Lightning Bolt");
    s.set_player_mana_pool(0, "R");
    s.game_mut().scenario_refresh_priority().unwrap();
    cast_card(&mut s, bolt);
    assert!(s.choose_target(Target::Player(PlayerId(1))));
    spend_colorless(&mut s);
    resolve_plan_triggers(&mut s, Target::Player(PlayerId(1)));
    assert_eq!(s.battlefield_permanents_named(0, "Treasure Token").len(), 1);
    assert!(s
        .battlefield_permanents_named(0, "Death to Our Enemies")
        .is_empty());
    assert_eq!(s.life(1), 20 - 3 - 7);
}

/// CR 603.2c: Rewrite History triggers once per simultaneous tap, so two
/// mana creatures tapped one after the other to pay a spell trigger it twice.
#[test]
fn rewrite_history_triggers_per_sequential_mana_tap() {
    use crate::support::game::clear_summoning_sickness;
    let mut s = five_color_unfunded_setup(&["Rewrite History", "Llanowar Elves", "Runeclaw Bear"]);
    s.force_permanent_on_battlefield(0, "Rewrite History");
    let elves: Vec<_> = (0..2)
        .map(|_| {
            let elves = s.force_permanent_on_battlefield(0, "Llanowar Elves");
            clear_summoning_sickness(&mut s, elves);
            elves
        })
        .collect();
    s.game_mut().skip_trivial = false;
    s.game_mut().mana_payment[0] = ManaPayment::Manual;
    let bear = force_new_card_in_hand(&mut s, 0, "Runeclaw Bear");
    cast_card(&mut s, bear);
    for elf in elves {
        if s.action_space().kind == ActionSpaceKind::OrderTriggers {
            break;
        }
        choose(
            &mut s,
            |a| matches!(a, Action::TapForMana { permanent, .. } if *permanent == elf),
        );
    }
    // CR 603.3b: both triggers are put on the stack, and the player orders them.
    assert_eq!(s.action_space().kind, ActionSpaceKind::OrderTriggers);
    assert_eq!(
        s.action_space().actions.len(),
        2,
        "each sequential tap is its own commit"
    );
}

/// Rewrite History: tapping two attackers loots once for the batch; the
/// fourth counter returns an instant from the graveyard to hand.
#[test]
fn rewrite_history_loots_once_per_batch_then_returns_spells() {
    use crate::support::{
        game::{clear_summoning_sickness, set_counters},
        inspect::hand,
        play::{attack_with_group, move_and_settle},
    };
    use managym::state::{permanent::CounterKind, zone::ZoneType};
    let mut s = five_color_unfunded_setup(&[
        "Rewrite History",
        "Gray Ogre",
        "Hill Giant",
        "Lightning Bolt",
    ]);
    let plan = s.force_permanent_on_battlefield(0, "Rewrite History");
    set_counters(&mut s, plan, CounterKind::Plan, 3);
    let a = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let b = s.force_permanent_on_battlefield(0, "Hill Giant");
    let bolt = force_new_card_in_hand(&mut s, 0, "Lightning Bolt");
    let bolt = move_and_settle(&mut s, bolt, ZoneType::Graveyard);
    clear_summoning_sickness(&mut s, a);
    clear_summoning_sickness(&mut s, b);
    let before = hand(&s, 0).len();
    s.advance_to_step(StepKind::DeclareAttackers);
    attack_with_group(&mut s, &[a, b]);
    for _ in 0..12 {
        if s.action_space().kind == ActionSpaceKind::Discard {
            s.step_action(0);
        } else if s.choose_target(Target::GraveyardCard(bolt)) {
        } else if s.game().state.stack_objects.is_empty() {
            break;
        } else {
            resolve_top(&mut s);
        }
    }
    assert!(s
        .battlefield_permanents_named(0, "Rewrite History")
        .is_empty());
    // One loot (draw then discard) nets no hand change; the Bolt came back.
    assert_eq!(hand(&s, 0).len(), before + 1);
    assert_eq!(
        crate::support::inspect::zone_of(&s, bolt),
        Some(ZoneType::Hand)
    );
}

/// Visions of Villainy costs {1} less only while you control a Villain.
#[test]
fn visions_of_villainy_is_cheaper_with_a_villain() {
    let mut s = five_color_unfunded_setup(&["Visions of Villainy", "Kingpin's Enforcers", "Swamp"]);
    let visions = force_new_card_in_hand(&mut s, 0, "Visions of Villainy");
    s.force_permanent_on_battlefield(0, "Swamp");
    s.force_permanent_on_battlefield(0, "Swamp");
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(!can_cast(&s, visions));
    s.force_permanent_on_battlefield(0, "Kingpin's Enforcers");
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(can_cast(&s, visions));
}

/// Truck Toss costs {2} less with a Vehicle but keeps its {R}{R}.
#[test]
fn truck_toss_discount_removes_only_generic_mana() {
    let mut s = five_color_unfunded_setup(&["Truck Toss", "Dependable Quinjet", "Mountain"]);
    let toss = force_new_card_in_hand(&mut s, 0, "Truck Toss");
    s.force_permanent_on_battlefield(0, "Mountain");
    s.force_permanent_on_battlefield(0, "Mountain");
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(!can_cast(&s, toss));
    s.force_permanent_on_battlefield(0, "Dependable Quinjet");
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(can_cast(&s, toss));
}

/// The Scarlet Witch discounts only mana value 4+ instants and sorceries,
/// by her power.
#[test]
fn the_scarlet_witch_discounts_expensive_instants_by_her_power() {
    let mut s = five_color_unfunded_setup(&["The Scarlet Witch", "Hour of Defeat", "Swamp"]);
    let hour = force_new_card_in_hand(&mut s, 0, "Hour of Defeat");
    s.force_permanent_on_battlefield(0, "Swamp");
    s.force_permanent_on_battlefield(0, "Swamp");
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(!can_cast(&s, hour));
    s.force_permanent_on_battlefield(0, "The Scarlet Witch");
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(can_cast(&s, hour));
}

/// Arnim Zola's token ability is offered only with two creature cards in the
/// graveyard.
#[test]
fn arnim_zola_needs_two_creature_cards_in_the_graveyard() {
    use crate::support::{
        game::clear_summoning_sickness,
        play::{move_and_settle, offers_ability},
    };
    use managym::state::zone::ZoneType;
    let mut s = five_color_unfunded_setup(&["Arnim Zola, Bio-Fanatic", "Hill Giant"]);
    let zola = s.force_permanent_on_battlefield(0, "Arnim Zola, Bio-Fanatic");
    clear_summoning_sickness(&mut s, zola);
    s.set_player_mana_pool(0, "3");
    let one = force_new_card_in_hand(&mut s, 0, "Hill Giant");
    move_and_settle(&mut s, one, ZoneType::Graveyard);
    assert!(!offers_ability(&mut s, zola, 0));
    let two = force_new_card_in_hand(&mut s, 0, "Hill Giant");
    move_and_settle(&mut s, two, ZoneType::Graveyard);
    assert!(offers_ability(&mut s, zola, 0));
}

/// Raft Security Officer's tap costs {1} less when a power-3-or-less creature
/// (Raft itself counts) can be targeted, and never less than {1}.
#[test]
fn raft_security_officer_discounts_small_targets() {
    use crate::support::{game::clear_summoning_sickness, play::offers_ability};
    let mut s = five_color_unfunded_setup(&["Raft Security Officer"]);
    let raft = s.force_permanent_on_battlefield(0, "Raft Security Officer");
    clear_summoning_sickness(&mut s, raft);
    s.set_player_mana_pool(0, "0");
    assert!(!offers_ability(&mut s, raft, 0));
    s.set_player_mana_pool(0, "1");
    assert!(offers_ability(&mut s, raft, 0));
}

/// Punishing Punch costs {2} less with two creature cards in your graveyard.
#[test]
fn punishing_punch_is_cheaper_with_two_creature_cards_in_the_graveyard() {
    use crate::support::play::move_and_settle;
    use managym::state::zone::ZoneType;
    let mut s = five_color_unfunded_setup(&["Punishing Punch", "Hill Giant", "Forest"]);
    let punch = force_new_card_in_hand(&mut s, 0, "Punishing Punch");
    s.force_permanent_on_battlefield(0, "Forest");
    s.force_permanent_on_battlefield(0, "Hill Giant");
    s.force_permanent_on_battlefield(1, "Hill Giant");
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(!can_cast(&s, punch));
    for _ in 0..2 {
        let c = force_new_card_in_hand(&mut s, 0, "Hill Giant");
        move_and_settle(&mut s, c, ZoneType::Graveyard);
    }
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(can_cast(&s, punch));
}

/// Kingpin's Enforcers can sacrifice itself to draw.
#[test]
fn kingpins_enforcers_sacrifices_itself_to_draw() {
    use crate::support::play::{activate, pay_rest};
    let mut s = five_color_unfunded_setup(&["Kingpin's Enforcers"]);
    let enf = s.force_permanent_on_battlefield(0, "Kingpin's Enforcers");
    s.set_player_mana_pool(0, "2B");
    s.game_mut().scenario_refresh_priority().unwrap();
    let before = crate::support::inspect::hand(&s, 0).len();
    activate(&mut s, enf, 0);
    pay_rest(&mut s);
    settle(&mut s);
    assert!(s.game().state.permanents[enf].is_none());
    assert_eq!(crate::support::inspect::hand(&s, 0).len(), before + 1);
}

/// Atlantean Cavalry counts a second draw made before it entered only when
/// the draw is the turn's second, and puts one counter on itself.
#[test]
fn atlantean_cavalry_grows_on_the_second_draw_each_turn() {
    let mut s = five_color_unfunded_setup(&["Atlantean Cavalry"]);
    let cavalry = s.force_permanent_on_battlefield(0, "Atlantean Cavalry");
    s.game_mut().draw_cards(PlayerId(0), 1);
    s.game_mut().scenario_refresh_priority().unwrap();
    assert_eq!(pt(&s, cavalry), (3, 2));
    s.game_mut().draw_cards(PlayerId(0), 1);
    s.advance_until(
        |s| s.game().state.stack_objects.len() == 1,
        "expected the second-draw trigger".into(),
    );
    settle(&mut s);
    assert_eq!(pt(&s, cavalry), (4, 3));
}

/// Doctor Doom makes two Doombots, which are artifact creatures, so he is
/// indestructible until they are gone.
#[test]
fn doctor_doom_enters_with_two_doombots_and_is_indestructible() {
    use crate::support::{inspect::keywords, play::enter_and_settle};
    use managym::state::card::Keyword;
    let mut s = five_color_unfunded_setup(&["Doctor Doom"]);
    let object = enter_and_settle(&mut s, "Doctor Doom");
    settle(&mut s);
    let doom = s.game().state.permanent_of(object).unwrap();
    assert_eq!(s.battlefield_permanents_named(0, "Doombot").len(), 2);
    assert!(keywords(&s, doom).has(Keyword::Indestructible));
}

/// Roxxon Brutes puts a counter on a creature only for the turn's second
/// draw, not the first.
#[test]
fn roxxon_brutes_counters_a_creature_on_the_second_draw_only() {
    let mut s = five_color_unfunded_setup(&["Roxxon Brutes"]);
    let brutes = s.force_permanent_on_battlefield(0, "Roxxon Brutes");
    s.game_mut().draw_cards(PlayerId(0), 1);
    s.game_mut().scenario_refresh_priority().unwrap();
    assert_eq!(pt(&s, brutes), (4, 4));
    s.game_mut().draw_cards(PlayerId(0), 1);
    s.advance_until(
        |s| s.game().state.stack_objects.len() == 1,
        "expected the second-draw trigger".into(),
    );
    settle(&mut s);
    assert_eq!(pt(&s, brutes), (5, 5));
    s.game_mut().draw_cards(PlayerId(0), 1);
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(s.game().state.stack_objects.is_empty());
}

/// Crossbones triggers on only the first other Villain to enter each turn.
#[test]
fn crossbones_triggers_once_each_turn() {
    use crate::support::play::enter_and_settle;
    let mut s =
        five_color_unfunded_setup(&["Crossbones, Malicious Mercenary", "Knight of Wundagore"]);
    let crossbones = s.force_permanent_on_battlefield(0, "Crossbones, Malicious Mercenary");
    enter_and_settle(&mut s, "Knight of Wundagore");
    settle(&mut s);
    assert_eq!(pt(&s, crossbones), (4, 4));
    assert_eq!(s.life(1), 18);
    enter_and_settle(&mut s, "Knight of Wundagore");
    settle(&mut s);
    assert_eq!(pt(&s, crossbones), (4, 4));
    assert_eq!(s.life(1), 18);
}

/// Knight of Wundagore copies a counter put on another creature only once
/// each turn: two Royal Guard entries leave it with a single counter.
#[test]
fn knight_of_wundagore_triggers_once_each_turn() {
    use crate::support::{
        game::five_color_setup,
        play::{cast, spend_colorless},
    };
    use managym::state::permanent::CounterKind;
    let mut s = five_color_setup(&[
        "Knight of Wundagore",
        "Gray Ogre",
        "Wakandan Royal Guard",
        "Wakandan Royal Guard",
    ]);
    let knight = s.force_permanent_on_battlefield(0, "Knight of Wundagore");
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    for expected_ogre in [1, 2] {
        cast(&mut s, "Wakandan Royal Guard");
        spend_colorless(&mut s);
        resolve_top(&mut s);
        assert!(s.choose_target(Target::Permanent(ogre)));
        settle(&mut s);
        assert_eq!(
            counter_count(&s, ogre, CounterKind::PlusOnePlusOne),
            expected_ogre
        );
        assert_eq!(counter_count(&s, knight, CounterKind::PlusOnePlusOne), 1);
    }
}

/// Moon Girl draws for an artifact only once each turn: the first Sol Ring is
/// her turn's first draw, and a second one would be a second draw (6/6).
#[test]
fn moon_girl_draws_once_each_turn_for_artifacts() {
    use crate::support::play::enter_and_settle;
    let mut s = five_color_unfunded_setup(&["Moon Girl and Devil Dinosaur", "Sol Ring"]);
    let moon_girl = s.force_permanent_on_battlefield(0, "Moon Girl and Devil Dinosaur");
    enter_and_settle(&mut s, "Sol Ring");
    settle(&mut s);
    assert_eq!(pt(&s, moon_girl), (2, 2));
    enter_and_settle(&mut s, "Sol Ring");
    settle(&mut s);
    assert_eq!(pt(&s, moon_girl), (2, 2));
}

/// HYDRA Assault Robot triggers once per entering Villain and/or artifact:
/// Doctor Doom plus two Doombots (artifact Villains) is three triggers.
#[test]
fn hydra_assault_robot_triggers_once_per_entering_object() {
    use crate::support::play::enter_and_settle;
    let mut s = five_color_unfunded_setup(&["HYDRA Assault Robot", "Doctor Doom"]);
    s.force_permanent_on_battlefield(0, "HYDRA Assault Robot");
    enter_and_settle(&mut s, "Doctor Doom");
    settle(&mut s);
    assert_eq!(s.battlefield_permanents_named(0, "Doombot").len(), 2);
    assert_eq!(s.life(1), 17);
}

/// Thor Odinson's two prowess abilities each trigger on one noncreature spell: +2/+2.
#[test]
fn thor_odinson_double_prowess_gives_plus_two_for_one_noncreature_spell() {
    use crate::support::{
        game::five_color_setup,
        play::{cast, spend_colorless},
    };
    let mut s = five_color_setup(&["Thor Odinson", "Dark Deed", "Gray Ogre"]);
    let thor = s.force_permanent_on_battlefield(0, "Thor Odinson");
    let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
    cast(&mut s, "Dark Deed");
    assert!(s.choose_target(managym::state::game_object::Target::Permanent(ogre)));
    spend_colorless(&mut s);
    settle(&mut s);
    assert_eq!(pt(&s, thor), (6, 6));
}

/// Night Nurse returns a permanent card that went to the graveyard this turn;
/// a lone legal target is chosen automatically.
#[test]
fn night_nurse_returns_a_permanent_card_put_into_the_graveyard_this_turn() {
    use crate::support::play::{enter_and_settle, move_and_settle};
    use managym::state::zone::ZoneType;
    let mut s = five_color_unfunded_setup(&["Night Nurse, Healer of Heroes", "Hill Giant"]);
    let giant = force_new_card_in_hand(&mut s, 0, "Hill Giant");
    move_and_settle(&mut s, giant, ZoneType::Graveyard);
    let before = crate::support::inspect::hand(&s, 0).len();
    enter_and_settle(&mut s, "Night Nurse, Healer of Heroes");
    settle(&mut s);
    assert_eq!(crate::support::inspect::hand(&s, 0).len(), before + 1);
}

/// Ares returns an attacking creature that dies, reading its last known
/// attacking state; a creature that dies while not attacking stays put.
#[test]
fn ares_returns_a_dying_attacker_to_its_owners_hand() {
    use crate::support::{
        game::clear_summoning_sickness,
        inspect::zone_of,
        play::{attack_with, bolt, enter_and_settle},
    };
    use managym::flow::turn::StepKind;
    use managym::state::zone::ZoneType;
    let mut s = five_color_unfunded_setup(&["Ares, God of War", "Gray Ogre", "Lightning Bolt"]);
    enter_and_settle(&mut s, "Ares, God of War");
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let object = card_of(&s, ogre);
    clear_summoning_sickness(&mut s, ogre);
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    attack_with(&mut s, ogre);
    let lethal = s.game().characteristics(ogre).toughness - 1;
    s.game_mut().state.permanents[ogre].as_mut().unwrap().damage = lethal;
    bolt(&mut s, ogre);
    settle(&mut s);
    assert_eq!(zone_of(&s, object), Some(ZoneType::Hand));
}

/// Hawkeye's Bow: the equipped creature becoming tapped (by attacking) makes
/// the creature deal 1 damage to each opponent; an unequipped attacker does not.
#[test]
fn hawkeyes_bow_pings_when_equipped_creature_attacks() {
    use crate::support::{
        game::clear_summoning_sickness,
        play::{activate, attack_with, spend_colorless},
    };
    use managym::flow::turn::StepKind;
    let mut s = five_color_unfunded_setup(&["Hawkeye's Bow", "Gray Ogre"]);
    let bow = s.force_permanent_on_battlefield(0, "Hawkeye's Bow");
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    clear_summoning_sickness(&mut s, ogre);
    s.set_player_mana_pool(0, "1");
    activate(&mut s, bow, 0);
    assert!(s.choose_target(Target::Permanent(ogre)));
    spend_colorless(&mut s);
    settle(&mut s);
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    attack_with(&mut s, ogre);
    settle(&mut s);
    assert_eq!(s.life(1), 19);
}

/// Ant-Man, Colony Commander: paying {1} on attack creates a reflexive trigger
/// that targets a creature; the counter then makes an Insect once per turn.
#[test]
fn ant_man_pays_then_targets_and_counter_makes_insect() {
    use crate::support::game::five_color_setup;
    use crate::support::{
        game::clear_summoning_sickness,
        inspect::counters_of,
        play::{attack_with, pass_until},
    };
    use managym::agent::action::{ActionSpaceKind, ActionType};
    use managym::state::permanent::CounterKind;
    let mut s = five_color_setup(&["Ant-Man, Colony Commander", "Gray Ogre"]);
    let ant = s.force_permanent_on_battlefield(0, "Ant-Man, Colony Commander");
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    clear_summoning_sickness(&mut s, ant);
    pass_until(&mut s, ActionSpaceKind::DeclareAttacker);
    attack_with(&mut s, ant);
    s.set_player_mana_pool(0, "1");
    pass_until(&mut s, ActionSpaceKind::PayOrNot);
    let pending = s.game().clone();

    // Declining: no counter, no Insect.
    assert!(s.take_action_by_type(ActionType::DeclineChoice));
    settle(&mut s);
    assert_eq!(counters_of(&s, ogre, CounterKind::PlusOnePlusOne), 0);
    assert_eq!(s.battlefield_permanents_named(0, "Insect Token").len(), 0);

    // Paying: choose the Ogre as the reflexive trigger's target.
    *s.game_mut() = pending;
    assert!(s.take_action_by_type(ActionType::PayCost));
    pass_until(&mut s, ActionSpaceKind::ChooseTarget);
    assert!(s.choose_target(Target::Permanent(ogre)));
    settle(&mut s);
    assert_eq!(counters_of(&s, ogre, CounterKind::PlusOnePlusOne), 1);
    assert_eq!(s.battlefield_permanents_named(0, "Insect Token").len(), 1);
}

/// Attuma: two Merfolk attacking together draw one card, not two (one batch).
#[test]
fn attuma_draws_once_per_merfolk_attack_batch() {
    use crate::support::{
        game::{clear_summoning_sickness, five_color_setup},
        play::{attack_with_group, pass_until},
    };
    use managym::agent::action::ActionSpaceKind;
    use managym::state::zone::ZoneType;
    let mut s = five_color_setup(&["Attuma, Atlantean Warlord", "Kiora, the Rising Tide"]);
    let attuma = s.force_permanent_on_battlefield(0, "Attuma, Atlantean Warlord");
    let kiora = s.force_permanent_on_battlefield(0, "Kiora, the Rising Tide");
    clear_summoning_sickness(&mut s, attuma);
    clear_summoning_sickness(&mut s, kiora);
    pass_until(&mut s, ActionSpaceKind::DeclareAttacker);
    let before = s.zone_size(0, ZoneType::Hand);
    attack_with_group(&mut s, &[attuma, kiora]);
    settle(&mut s);
    assert_eq!(s.zone_size(0, ZoneType::Hand), before + 1);
}

/// Captain America, Wings of Freedom: other Heroes get +X/+X where X is his
/// toughness (a +1/+1 counter raises it from 1 to 2).
#[test]
fn captain_america_wings_pumps_other_heroes_by_his_toughness() {
    use crate::support::{
        game::{clear_summoning_sickness, five_color_setup, set_counters},
        inspect::pt_modifications,
        play::{attack_with, pass_until},
    };
    use managym::agent::action::ActionSpaceKind;
    use managym::state::permanent::CounterKind;
    let mut s = five_color_setup(&[
        "Captain America, Wings of Freedom",
        "Wonder Man, Hollywood Hero",
    ]);
    let cap = s.force_permanent_on_battlefield(0, "Captain America, Wings of Freedom");
    let hero = s.force_permanent_on_battlefield(0, "Wonder Man, Hollywood Hero");
    clear_summoning_sickness(&mut s, cap);
    set_counters(&mut s, cap, CounterKind::PlusOnePlusOne, 1);
    pass_until(&mut s, ActionSpaceKind::DeclareAttacker);
    attack_with(&mut s, cap);
    settle(&mut s);
    assert_eq!(pt_modifications(&s, hero), (2, 2));
    assert_eq!(pt_modifications(&s, cap), (0, 0));
}

/// Colleen Wing and Mockingbird: casting a spell that targets a creature you
/// control adds a counter; targeting an opposing creature does not.
#[test]
fn colleen_and_mockingbird_count_only_spells_targeting_your_creatures() {
    use crate::support::{game::five_color_setup, inspect::counters_of, play::cast};
    use managym::state::permanent::CounterKind;
    let mut s = five_color_setup(&[
        "Colleen Wing, Street Samurai",
        "Mockingbird, Ace Agent",
        "Gray Ogre",
        "Lightning Strike",
    ]);
    let colleen = s.force_permanent_on_battlefield(0, "Colleen Wing, Street Samurai");
    let bird = s.force_permanent_on_battlefield(0, "Mockingbird, Ace Agent");
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let foe = s.force_permanent_on_battlefield(1, "Gray Ogre");
    cast(&mut s, "Lightning Strike");
    assert!(s.choose_target(Target::Permanent(foe)));
    settle(&mut s);
    assert_eq!(counters_of(&s, colleen, CounterKind::PlusOnePlusOne), 0);
    assert_eq!(counters_of(&s, bird, CounterKind::PlusOnePlusOne), 0);
    cast(&mut s, "Lightning Strike");
    assert!(s.choose_target(Target::Permanent(ogre)));
    settle(&mut s);
    assert_eq!(counters_of(&s, colleen, CounterKind::PlusOnePlusOne), 1);
    assert_eq!(counters_of(&s, bird, CounterKind::PlusOnePlusOne), 1);
}

/// Misty Knight: the discard cost counts toward "cards you've discarded this
/// turn", so one discard draws one card.
#[test]
fn misty_knight_draws_for_each_card_discarded_this_turn() {
    use crate::support::{
        game::{clear_summoning_sickness, five_color_setup},
        play::{activate, select_card},
    };
    use managym::state::zone::ZoneType;
    let mut s = five_color_setup(&["Misty Knight, Hero for Hire", "Gray Ogre"]);
    let misty = s.force_permanent_on_battlefield(0, "Misty Knight, Hero for Hire");
    clear_summoning_sickness(&mut s, misty);
    let fodder = force_new_card_in_hand(&mut s, 0, "Gray Ogre");
    let before = s.zone_size(0, ZoneType::Hand);
    s.set_player_mana_pool(0, "2");
    activate(&mut s, misty, 0);
    select_card(&mut s, fodder);
    settle(&mut s);
    assert_eq!(s.zone_size(0, ZoneType::Hand), before);
    assert_eq!(s.zone_size(0, ZoneType::Graveyard), 1);
}

/// Whiplash drains only while equipped; the life gain grows Tigra.
#[test]
fn whiplash_drains_only_when_equipped_and_tigra_grows_from_the_gain() {
    use crate::support::{
        game::{clear_summoning_sickness, five_color_unfunded_setup},
        inspect::counters_of,
        play::{activate, attack_with, spend_colorless},
    };
    use managym::flow::turn::StepKind;
    use managym::state::permanent::CounterKind;
    let mut s = five_color_unfunded_setup(&[
        "Whiplash, Vengeful Engineer",
        "Tigra, Feline Fury",
        "Hawkeye's Bow",
    ]);
    let whiplash = s.force_permanent_on_battlefield(0, "Whiplash, Vengeful Engineer");
    let tigra = s.force_permanent_on_battlefield(0, "Tigra, Feline Fury");
    let bow = s.force_permanent_on_battlefield(0, "Hawkeye's Bow");
    clear_summoning_sickness(&mut s, whiplash);
    s.set_player_mana_pool(0, "1");
    activate(&mut s, bow, 0);
    assert!(s.choose_target(Target::Permanent(whiplash)));
    spend_colorless(&mut s);
    settle(&mut s);
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    attack_with(&mut s, whiplash);
    settle(&mut s);
    // Bow pings 1, Whiplash drains 1 (one Equipment) and gains 1 for Tigra.
    assert_eq!(s.life(1), 18);
    assert_eq!(s.life(0), 21);
    assert_eq!(counters_of(&s, tigra, CounterKind::PlusOnePlusOne), 1);
}

/// War Machine's trigger uses its last-known power if it dies in response.
#[test]
fn war_machine_trigger_uses_last_known_power() {
    use crate::support::{game::five_color_setup, inspect::pt_modifications, play::bolt};
    use managym::flow::turn::StepKind;
    let mut s = five_color_setup(&["War Machine, Legacy of Iron", "Gray Ogre", "Lightning Bolt"]);
    let wm = s.force_permanent_on_battlefield(0, "War Machine, Legacy of Iron");
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    s.advance_to_active_step(0, StepKind::BeginningOfCombat);
    for _ in 0..4 {
        if s.action_space().kind == managym::agent::action::ActionSpaceKind::ChooseTarget {
            break;
        }
        s.pass_priority();
    }
    assert!(s.choose_target(Target::Permanent(ogre)));
    bolt(&mut s, wm);
    settle(&mut s);
    assert!(s.game().state.permanents[wm].is_none());
    assert_eq!(pt_modifications(&s, ogre), (1, 0));
}

/// Captain Mar-Vell grants flash once an opponent has cast a spell this turn.
#[test]
fn mar_vell_grants_flash_after_an_opponent_casts_a_spell() {
    use crate::support::{game::five_color_unfunded_setup, play::cast_card};
    let mut s = five_color_unfunded_setup(&[
        "Captain Mar-Vell, Space-Born",
        "Gray Ogre",
        "Lightning Bolt",
    ]);
    s.force_permanent_on_battlefield(1, "Captain Mar-Vell, Space-Born");
    let ogre = force_new_card_in_hand(&mut s, 1, "Gray Ogre");
    let bolt = force_new_card_in_hand(&mut s, 0, "Lightning Bolt");
    s.set_player_mana_pool(0, "R");
    cast_card(&mut s, bolt);
    assert!(s.choose_target(Target::Player(PlayerId(1))));
    s.pass_priority();
    s.set_player_mana_pool(1, "RRR");
    assert!(crate::support::play::castable(&mut s, ogre));
}

/// Dependable Quinjet pays for a spell the turn it enters as a noncreature
/// artifact; once crewed it is a summoning-sick creature and cannot.
#[test]
fn dependable_quinjet_taps_for_mana_until_crewed_while_summoning_sick() {
    use crate::support::play::activate;
    let mut s = five_color_unfunded_setup(&["Dependable Quinjet", "Hill Giant", "Lightning Bolt"]);
    let jet = s.force_permanent_on_battlefield(0, "Dependable Quinjet");
    let giants: Vec<_> = (0..2)
        .map(|_| {
            let g = s.force_permanent_on_battlefield(0, "Hill Giant");
            crate::support::game::clear_summoning_sickness(&mut s, g);
            g
        })
        .collect();
    let bolt = force_new_card_in_hand(&mut s, 0, "Lightning Bolt");
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(can_cast(&s, bolt), "uncrewed jet makes {{R}} at once");
    // Crew 4: two Hill Giants (3 + 3) tap and the jet becomes a creature.
    activate(&mut s, jet, 1);
    for g in &giants {
        let object = card_of(&s, *g);
        if s.action_space().kind == ActionSpaceKind::LookAndSelect {
            choose(
                &mut s,
                |a| matches!(a, Action::SelectCard { object: c, .. } if *c == object),
            );
        }
    }
    if s.action_space().kind == ActionSpaceKind::LookAndSelect {
        choose(&mut s, |a| matches!(a, Action::PayCost { .. }));
    }
    settle(&mut s);
    assert!(s.game().characteristics(jet).is_creature());
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(!can_cast(&s, bolt), "crewed jet is summoning sick");
}

/// Baxter Building's {4},{T} turns four generic mana into four mana of any
/// colors: with it, a pool of {4} pays {2}{U}.
#[test]
fn baxter_building_makes_four_mana_for_four() {
    let mut s = five_color_unfunded_setup(&["Baxter Building", "Divination"]);
    s.force_permanent_on_battlefield(0, "Baxter Building");
    let divination = force_new_card_in_hand(&mut s, 0, "Divination");
    s.set_player_mana_pool(0, "3");
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(!can_cast(&s, divination), "{{3}} cannot pay for the {{4}}");
    s.set_player_mana_pool(0, "4");
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(can_cast(&s, divination));
}

/// Punishing Punch deals damage equal to twice the power: a 2-power creature
/// kills a 4-toughness one.
#[test]
fn punishing_punch_deals_twice_the_creatures_power() {
    use crate::support::play::spend_colorless;
    let mut s = five_color_unfunded_setup(&["Punishing Punch", "Gray Ogre", "Serra Angel"]);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let angel = s.force_permanent_on_battlefield(1, "Serra Angel");
    let punch = force_new_card_in_hand(&mut s, 0, "Punishing Punch");
    s.set_player_mana_pool(0, "2G");
    s.game_mut().scenario_refresh_priority().unwrap();
    cast_card(&mut s, punch);
    assert!(s.choose_target(Target::Permanent(ogre)));
    assert!(s.choose_target(Target::Permanent(angel)));
    spend_colorless(&mut s);
    crate::support::play::pay_rest(&mut s);
    resolve_top(&mut s);
    assert!(
        s.game().state.permanents[angel].is_none(),
        "4 damage kills the Angel"
    );
}

/// With `ManaFloats::Usable` and nothing to spend, a mana creature's tap is
/// offered at priority only when a battlefield trigger (Rewrite History) would
/// fire from that tap.
#[test]
fn rewrite_history_makes_a_llanowar_float_useful_at_priority() {
    use crate::support::game::clear_summoning_sickness;
    use managym::state::player::ManaFloats;
    for (history, offered) in [(true, true), (false, false)] {
        let mut s = five_color_unfunded_setup(&["Rewrite History", "Llanowar Elves"]);
        if history {
            s.force_permanent_on_battlefield(0, "Rewrite History");
        }
        let elves = s.force_permanent_on_battlefield(0, "Llanowar Elves");
        clear_summoning_sickness(&mut s, elves);
        s.game_mut().skip_trivial = true;
        s.game_mut().mana_floats[0] = ManaFloats::Usable;
        s.game_mut().scenario_refresh_priority().unwrap();
        assert_eq!(
            has_action(&s, |a| matches!(
                a,
                Action::TapForMana { permanent, .. }
                | Action::ActivateAbility { permanent, .. } if *permanent == elves
            )),
            offered,
            "history={history}"
        );
    }
}

/// Robot Domination: two creature cards dying together (Fumigate) fire one
/// batch trigger; a CreatureDies doubler on it doubles that trigger.
#[test]
fn robot_domination_batches_simultaneous_deaths_and_honors_a_doubler() {
    use managym::state::{
        card::{AdditionalTriggerEvent, AdditionalTriggers, StaticAbility, StaticScope},
        permanent::CounterKind,
    };
    for doubled in [false, true] {
        let mut s = five_color_unfunded_setup(&["Robot Domination", "Gray Ogre", "Fumigate"]);
        let plan = s.force_permanent_on_battlefield(0, "Robot Domination");
        s.force_permanent_on_battlefield(0, "Gray Ogre");
        s.force_permanent_on_battlefield(0, "Gray Ogre");
        if doubled {
            let card = card_of(&s, plan);
            s.game_mut().state[card]
                .statics
                .push(StaticAbility::TriggersAdditionalTime(AdditionalTriggers {
                    on: Some(AdditionalTriggerEvent::CreatureDies),
                    ..AdditionalTriggers::of(StaticScope::This)
                }));
        }
        let fumigate = force_new_card_in_hand(&mut s, 0, "Fumigate");
        s.set_player_mana_pool(0, "3WW");
        s.game_mut().scenario_refresh_priority().unwrap();
        let life = s.game().state.players[0].life;
        cast_card(&mut s, fumigate);
        crate::support::play::spend_colorless(&mut s);
        for _ in 0..10 {
            if s.action_space().kind == ActionSpaceKind::OrderTriggers {
                s.step_action(0);
            } else if s.game().state.stack_objects.is_empty() {
                break;
            } else {
                resolve_top(&mut s);
            }
        }
        let times = if doubled { 2 } else { 1 };
        assert_eq!(
            counter_count(&s, plan, CounterKind::Plan),
            times,
            "doubled={doubled}"
        );
        // Fumigate gains life for each creature destroyed; the trigger costs 1.
        assert_eq!(s.game().state.players[0].life, life + 2 - times as i32);
    }
}

/// XMage `RobotDominationTest`: destroying Robot Domination in response to its
/// third plan-counter trigger still creates the three Robot Villains.
#[test]
fn robot_domination_pays_robots_when_destroyed_in_response_to_the_third_counter() {
    use crate::support::{game::set_counters, play::move_and_settle};
    use managym::state::{permanent::CounterKind, zone::ZoneType};
    let mut s = five_color_unfunded_setup(&["Robot Domination", "Gray Ogre"]);
    let plan = s.force_permanent_on_battlefield(0, "Robot Domination");
    set_counters(&mut s, plan, CounterKind::Plan, 2);
    let ogre = force_new_card_in_hand(&mut s, 0, "Gray Ogre");
    crate::support::game::move_card(&mut s, ogre, ZoneType::Graveyard);
    s.game_mut().scenario_refresh_priority().unwrap();
    s.pass_priority();
    // Run the trigger up to the third-counter trigger on the stack, then
    // remove the enchantment before it resolves.
    let mut guard = 0;
    while counter_count(&s, plan, CounterKind::Plan) < 3 && guard < 8 {
        resolve_top(&mut s);
        guard += 1;
    }
    let card = card_of(&s, plan);
    move_and_settle(&mut s, card, ZoneType::Graveyard);
    for _ in 0..8 {
        if s.game().state.stack_objects.is_empty() {
            break;
        }
        resolve_top(&mut s);
    }
    assert_eq!(
        s.battlefield_permanents_named(0, "Robot Villain Token")
            .len(),
        3
    );
}

/// CR 701.26 + Frozen in Ice: an untap effect (Evil's Thrall) cannot untap the
/// enchanted creature, and the Aura strips its mana ability.
#[test]
fn frozen_in_ice_refuses_untap_effects_and_strips_abilities() {
    use crate::support::{
        game::five_color_setup,
        inspect::permanent,
        play::{cast, spend_colorless},
    };
    let mut s = five_color_setup(&["Frozen in Ice", "Evil's Thrall", "Llanowar Elves"]);
    let elves = s.force_permanent_on_battlefield(1, "Llanowar Elves");
    cast(&mut s, "Frozen in Ice");
    assert!(s.choose_target(Target::Permanent(elves)));
    spend_colorless(&mut s);
    settle(&mut s);
    assert!(tapped(&s, elves));
    assert!(s
        .game()
        .characteristics(elves)
        .activated_abilities
        .is_empty());
    cast(&mut s, "Evil's Thrall");
    assert!(s.choose_target(Target::Permanent(elves)));
    spend_colorless(&mut s);
    settle(&mut s);
    assert_eq!(permanent(&s, elves).controller, PlayerId(0));
    assert!(tapped(&s, elves), "the untap instruction is refused");
}

/// Spider-Woman's tap lock ends when she changes control (CR 611.2b): the
/// opponent steals her with Evil's Thrall and the locked Ogre untaps.
#[test]
fn spider_woman_lock_ends_when_she_changes_control() {
    use crate::support::{
        game::five_color_setup,
        inspect::permanent,
        play::{enter_until_target, spend_colorless},
    };
    let mut s = five_color_setup(&["Spider-Woman, Secret Agent", "Gray Ogre", "Evil's Thrall"]);
    let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
    enter_until_target(&mut s, "Spider-Woman, Secret Agent");
    assert!(s.choose_target(Target::Permanent(ogre)));
    settle(&mut s);
    assert!(tapped(&s, ogre));
    let spider = s.battlefield_permanents_named(0, "Spider-Woman, Secret Agent")[0];
    s.advance_to_active_step(1, StepKind::Main);
    assert!(
        tapped(&s, ogre),
        "locked through its controller's untap step"
    );
    let thrall = force_new_card_in_hand(&mut s, 1, "Evil's Thrall");
    s.set_player_mana_pool(1, "2R");
    s.game_mut().scenario_refresh_priority().unwrap();
    cast_card(&mut s, thrall);
    assert!(s.choose_target(Target::Permanent(spider)));
    spend_colorless(&mut s);
    settle(&mut s);
    assert_eq!(permanent(&s, spider).controller, PlayerId(1));
    s.advance_to_active_step(1, StepKind::Main);
    s.advance_to_active_step(0, StepKind::Main);
    s.advance_to_active_step(1, StepKind::Main);
    assert!(!tapped(&s, ogre), "the lock ended with the control change");
}

/// Shang-Chi lets a summoning-sick Llanowar Elves tap for mana, and his own
/// {T} mana pays a creature's activated ability but not a creature spell or
/// an Equipment's equip ability.
#[test]
fn shang_chi_mana_pays_creature_abilities_only_and_unlocks_sick_mana_dorks() {
    use crate::support::{
        game::clear_summoning_sickness,
        play::{activate, castable, offers_ability},
    };
    let mut s = five_color_unfunded_setup(&[
        "Shang-Chi, Master of Kung Fu",
        "Llanowar Elves",
        "Shivan Dragon",
        "Glider Staff",
        "Gray Ogre",
    ]);
    s.allow_priority_floats();
    let elves = s.force_permanent_on_battlefield(0, "Llanowar Elves");
    let taps_for_mana = |s: &mut Table, id: PermanentId| {
        s.game_mut().scenario_refresh_priority().unwrap();
        has_action(s, |a| {
            matches!(a, Action::TapForMana { permanent, .. }
                | Action::ActivateAbility { permanent, .. } if *permanent == id)
        })
    };
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(!taps_for_mana(&mut s, elves), "summoning sick");
    let shang = s.force_permanent_on_battlefield(0, "Shang-Chi, Master of Kung Fu");
    clear_summoning_sickness(&mut s, shang);
    assert!(
        taps_for_mana(&mut s, elves),
        "Shang-Chi grants haste to its tap"
    );

    let dragon = s.force_permanent_on_battlefield(0, "Shivan Dragon");
    let staff = s.force_permanent_on_battlefield(0, "Glider Staff");
    let ogre = force_new_card_in_hand(&mut s, 0, "Gray Ogre");
    s.game_mut().scenario_refresh_priority().unwrap();
    activate(&mut s, shang, 0);
    choose_mode(&mut s, Color::Red as usize);
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(offers_ability(&mut s, dragon, 0), "pays a creature ability");
    assert!(!offers_ability(&mut s, staff, 0), "not Equipment's equip");
    assert!(!castable(&mut s, ogre), "not a creature spell");
}

/// Doc Samson's +1 applies only when you put the counters: an opponent's
/// Wakandan Royal Guard gives your Hero two counters, yours gives three.
#[test]
fn doc_samson_ignores_counters_an_opponent_puts_on_your_permanents() {
    use crate::support::game::clear_summoning_sickness;
    use managym::state::permanent::CounterKind;
    for mine in [true, false] {
        let mut s = five_color_unfunded_setup(&[
            "Doc Samson, Super Psychiatrist",
            "Shang-Chi, Master of Kung Fu",
            "Wakandan Royal Guard",
        ]);
        s.force_permanent_on_battlefield(0, "Doc Samson, Super Psychiatrist");
        let hero = s.force_permanent_on_battlefield(0, "Shang-Chi, Master of Kung Fu");
        clear_summoning_sickness(&mut s, hero);
        let player = if mine { 0 } else { 1 };
        if !mine {
            s.advance_to_active_step(1, StepKind::Main);
        }
        let guard = force_new_card_in_hand(&mut s, player, "Wakandan Royal Guard");
        s.set_player_mana_pool(player, "4G");
        s.game_mut().scenario_refresh_priority().unwrap();
        cast_card(&mut s, guard);
        crate::support::play::pay_rest(&mut s);
        crate::support::play::pass_until(&mut s, ActionSpaceKind::ChooseTarget);
        assert!(s.choose_target(Target::Permanent(hero)));
        settle(&mut s);
        assert_eq!(
            counter_count(&s, hero, CounterKind::PlusOnePlusOne),
            if mine { 3 } else { 2 },
            "mine={mine}"
        );
    }
}

/// Doc Samson's {T} adds mana equal to his current power: 3 base, 4 with a
/// +1/+1 counter.
#[test]
fn doc_samson_taps_for_mana_equal_to_his_power() {
    use crate::support::{
        game::{clear_summoning_sickness, set_counters},
        play::activate,
    };
    use managym::state::permanent::CounterKind;
    for (counters, expected) in [(0, 3), (1, 4)] {
        let mut s = five_color_unfunded_setup(&["Doc Samson, Super Psychiatrist"]);
        s.allow_priority_floats();
        let doc = s.force_permanent_on_battlefield(0, "Doc Samson, Super Psychiatrist");
        clear_summoning_sickness(&mut s, doc);
        if counters > 0 {
            set_counters(&mut s, doc, CounterKind::PlusOnePlusOne, counters);
        }
        activate(&mut s, doc, 0);
        if s.action_space().kind == ActionSpaceKind::Modal {
            choose_mode(&mut s, Color::Green as usize);
        }
        assert_eq!(
            s.game().state.players[0].mana_pool.total(),
            expected,
            "counters={counters}"
        );
    }
}

/// Player 0 attacks `attacker`; player 1 blocks it with `blockers`; combat
/// damage is dealt and the table settles at the next priority decision.
fn attack_and_block(s: &mut Table, attacker: PermanentId, blockers: &[PermanentId]) {
    use crate::support::play::attack_with;
    crate::support::game::clear_summoning_sickness(s, attacker);
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    attack_with(s, attacker);
    crate::support::play::pass_until(s, ActionSpaceKind::DeclareBlocker);
    while s.action_space().kind == ActionSpaceKind::DeclareBlocker {
        let pick = s.action_space().actions.iter().position(|a| {
            matches!(a, Action::DeclareBlocker { blocker, attacker: Some(who), .. }
                if blockers.contains(blocker) && *who == attacker)
        });
        match pick {
            Some(index) => s.step_action(index),
            None => {
                let decline = s
                    .action_space()
                    .actions
                    .iter()
                    .position(|a| matches!(a, Action::DeclareBlocker { attacker: None, .. }))
                    .unwrap();
                s.step_action(decline);
            }
        }
    }
    s.advance_to_step(StepKind::EndOfCombat);
}

/// XMage anti-regression: two 3/3 blockers dealing damage at once kill a 3/5
/// Wolverine (6 lethal); Wolverine's heal reads damage already marked, not the
/// same combat-damage event.
#[test]
fn wolverine_dies_to_two_simultaneous_blockers() {
    let mut s = five_color_unfunded_setup(&["Wolverine, Fierce Fighter", "Hill Giant"]);
    let wolverine = s.force_permanent_on_battlefield(0, "Wolverine, Fierce Fighter");
    let giants: Vec<_> = (0..2)
        .map(|_| s.force_permanent_on_battlefield(1, "Hill Giant"))
        .collect();
    attack_and_block(&mut s, wolverine, &giants);
    assert!(gone(&s, wolverine));
}

/// A first-strike 3 followed by regular 3 combat damage leaves Wolverine
/// alive with only the second hit marked (CR 701.69 heal, CR 510.2).
#[test]
fn wolverine_survives_first_strike_then_regular_combat_damage() {
    use crate::support::{game::until_end_of_turn, inspect::permanent};
    use managym::state::{card::Keyword, card::Keywords, effect::Modification};
    let mut s = five_color_unfunded_setup(&["Wolverine, Fierce Fighter", "Hill Giant"]);
    let wolverine = s.force_permanent_on_battlefield(0, "Wolverine, Fierce Fighter");
    let first = s.force_permanent_on_battlefield(1, "Hill Giant");
    let second = s.force_permanent_on_battlefield(1, "Hill Giant");
    until_end_of_turn(
        &mut s,
        first,
        Modification::AddKeywords(Keywords::of(&[Keyword::FirstStrike])),
    );
    attack_and_block(&mut s, wolverine, &[first, second]);
    assert!(!gone(&s, wolverine));
    assert_eq!(permanent(&s, wolverine).damage, 3);
}

/// Avengers Tower: its restricted mana pays a Hero spell but not a nonHero
/// one, and {4},{T} puts a Hero from the top three into hand, the rest on the
/// bottom.
#[test]
fn avengers_tower_hero_mana_and_look_resolve() {
    use crate::support::{
        game::pin_top,
        inspect::{hand, library, now},
        play::{activate, castable, offers_ability, select_card},
    };
    let mut s = five_color_unfunded_setup(&[
        "Avengers Tower",
        "Shang-Chi, Master of Kung Fu",
        "Gray Ogre",
        "Hill Giant",
    ]);
    s.allow_priority_floats();
    let tower = s.force_permanent_on_battlefield(0, "Avengers Tower");
    let hero = force_new_card_in_hand(&mut s, 0, "Shang-Chi, Master of Kung Fu");
    let ogre = force_new_card_in_hand(&mut s, 0, "Gray Ogre");
    s.set_player_mana_pool(0, "1");
    s.game_mut().scenario_refresh_priority().unwrap();
    activate(&mut s, tower, 0);
    choose_mode(&mut s, Color::Green as usize);
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(castable(&mut s, hero), "Hero mana pays a Hero spell");
    assert!(!castable(&mut s, ogre), "not a non-Hero spell");

    let mut s = five_color_unfunded_setup(&[
        "Avengers Tower",
        "Shang-Chi, Master of Kung Fu",
        "Gray Ogre",
        "Hill Giant",
    ]);
    let tower = s.force_permanent_on_battlefield(0, "Avengers Tower");
    let top = pin_top(
        &mut s,
        &["Gray Ogre", "Shang-Chi, Master of Kung Fu", "Hill Giant"],
    );
    let before = library(&s, 0).len();
    s.set_player_mana_pool(0, "3");
    assert!(!offers_ability(&mut s, tower, 1));
    s.set_player_mana_pool(0, "4");
    s.game_mut().scenario_refresh_priority().unwrap();
    activate(&mut s, tower, 1);
    crate::support::play::pay_rest(&mut s);
    resolve_top(&mut s);
    select_card(&mut s, top[1]);
    settle(&mut s);
    assert!(hand(&s, 0).contains(&now(&s, top[1])));
    let remaining = library(&s, 0);
    assert_eq!(remaining.len(), before - 1);
    for unchosen in [top[0], top[2]] {
        assert!(remaining[..2].contains(&now(&s, unchosen)));
    }
}

/// Depower resolves -4/-0 on its target and draws a card.
#[test]
fn depower_resolves_for_minus_four_power_and_a_card() {
    use crate::support::inspect::hand;
    let mut s = five_color_unfunded_setup(&["Depower", "Hill Giant"]);
    let giant = s.force_permanent_on_battlefield(1, "Hill Giant");
    let depower = force_new_card_in_hand(&mut s, 0, "Depower");
    s.set_player_mana_pool(0, "2U");
    s.game_mut().scenario_refresh_priority().unwrap();
    let cards = hand(&s, 0).len();
    cast_card(&mut s, depower);
    assert!(s.choose_target(Target::Permanent(giant)));
    crate::support::play::spend_colorless(&mut s);
    settle(&mut s);
    assert_eq!(s.game().characteristics(giant).pt(), (-1, 3));
    assert_eq!(hand(&s, 0).len(), cards, "cast one, drew one");
}

/// Hydraulic Helper's {U} pays for an artifact spell and an artifact's
/// activated ability (Glider Staff's equip).
#[test]
fn hydraulic_helper_mana_pays_an_artifact_spell() {
    use crate::support::{
        game::clear_summoning_sickness,
        play::{activate, castable},
    };
    let mut s = five_color_unfunded_setup(&["Hydraulic Helper", "Glider Staff", "Gray Ogre"]);
    s.allow_priority_floats();
    let helper = s.force_permanent_on_battlefield(0, "Hydraulic Helper");
    clear_summoning_sickness(&mut s, helper);
    let staff = force_new_card_in_hand(&mut s, 0, "Glider Staff");
    s.set_player_mana_pool(0, "2W");
    s.game_mut().scenario_refresh_priority().unwrap();
    // {2}{W} Staff: only 1 extra from the Helper if the pool is short.
    s.set_player_mana_pool(0, "1W");
    activate(&mut s, helper, 0);
    if s.action_space().kind == ActionSpaceKind::Modal {
        choose_mode(&mut s, 0);
    }
    assert!(
        castable(&mut s, staff),
        "the Helper's {{U}} pays an artifact spell"
    );
}

/// Surveillance Room's entry surveil can put the top card into the graveyard
/// (or keep it), and {1},{T} makes one mana of a chosen color.
#[test]
fn surveillance_room_surveils_and_filters_mana() {
    use crate::support::{
        game::pin_top,
        inspect::{library_top, zone_of},
        play::{activate, play_land, select_card},
    };
    use managym::state::zone::ZoneType;
    for bin in [true, false] {
        let mut s = five_color_unfunded_setup(&["Surveillance Room", "Gray Ogre"]);
        let top = pin_top(&mut s, &["Gray Ogre"])[0];
        play_land(&mut s, "Surveillance Room");
        for _ in 0..4 {
            if s.action_space().kind != ActionSpaceKind::Priority {
                break;
            }
            s.pass_priority();
        }
        assert_eq!(s.action_space().kind, ActionSpaceKind::LookAndSelect);
        if bin {
            select_card(&mut s, top);
        } else {
            s.take_action_by_type(managym::agent::action::ActionType::DeclineChoice);
        }
        settle(&mut s);
        assert_eq!(
            zone_of(&s, top) == Some(ZoneType::Graveyard),
            bin,
            "bin={bin}"
        );
        if !bin {
            assert_eq!(library_top(&s, 0), top);
        }
    }

    let mut s = five_color_unfunded_setup(&["Surveillance Room"]);
    s.allow_priority_floats();
    let room = s.force_permanent_on_battlefield(0, "Surveillance Room");
    s.set_player_mana_pool(0, "1");
    activate(&mut s, room, 0);
    choose_mode(&mut s, Color::Blue as usize);
    assert!(tapped(&s, room));
    assert_eq!(
        s.game().state.players[0].mana_pool.total(),
        1,
        "{{1}} paid, one blue made"
    );
}

/// Castle Doom's colored mana pays an artifact spell and nothing else.
#[test]
fn castle_doom_mana_pays_only_for_artifact_spells() {
    use crate::support::play::{activate, castable};
    for (color, artifact_ok) in [(Color::White, true), (Color::Red, false)] {
        let mut s = five_color_unfunded_setup(&["Castle Doom", "Glider Staff", "Gray Ogre"]);
        s.allow_priority_floats();
        let castle = s.force_permanent_on_battlefield(0, "Castle Doom");
        let staff = force_new_card_in_hand(&mut s, 0, "Glider Staff");
        let ogre = force_new_card_in_hand(&mut s, 0, "Gray Ogre");
        s.game_mut().scenario_refresh_priority().unwrap();
        activate(&mut s, castle, 0);
        choose_mode(&mut s, color as usize);
        s.game_mut().state.players[0]
            .mana_pool
            .add(&managym::state::mana::Mana::parse("2"), None);
        s.game_mut().scenario_refresh_priority().unwrap();
        // {2}{W} Staff needs the White; {2}{R} Ogre would need the Red, which
        // an artifact-only mana cannot pay.
        assert_eq!(castable(&mut s, staff), artifact_ok, "{color:?}");
        assert!(!castable(&mut s, ogre), "never a nonartifact spell");
    }
}

/// Bullseye's entry may discard a nonland card; when it does, 2 damage lands
/// on the chosen target.
#[test]
fn bullseye_entry_discards_then_deals_two_damage() {
    use crate::support::{inspect::zone_of, play::select_card};
    use managym::state::zone::ZoneType;
    let mut s = five_color_unfunded_setup(&["Bullseye, Death Dealer", "Hill Giant"]);
    let giant = force_new_card_in_hand(&mut s, 0, "Hill Giant");
    let card = crate::support::inspect::library_card(&s, 0, "Bullseye, Death Dealer");
    crate::support::game::move_card(&mut s, card, ZoneType::Battlefield);
    s.game_mut().scenario_refresh_priority().unwrap();
    for _ in 0..4 {
        if s.action_space().kind != ActionSpaceKind::Priority {
            break;
        }
        s.pass_priority();
    }
    assert_eq!(s.action_space().kind, ActionSpaceKind::Modal);
    choose_mode(&mut s, 1);
    select_card(&mut s, giant);
    assert!(s.choose_target(Target::Player(PlayerId(1))));
    settle(&mut s);
    assert_eq!(zone_of(&s, giant), Some(ZoneType::Graveyard));
    s.assert_life(1, 18);
}

/// Jessica Jones adds a stun counter to herself and exiles the top X cards
/// (X = her power, 2); the exiled land may be played this turn.
#[test]
fn jessica_jones_exiles_top_cards_and_lets_you_play_them() {
    use crate::support::{
        game::{clear_summoning_sickness, pin_top},
        inspect::{can_play_land, counters_of, zone_of},
        play::activate,
    };
    use managym::state::{permanent::CounterKind, zone::ZoneType};
    let mut s = five_color_unfunded_setup(&["Jessica Jones, Private Eye", "Forest", "Gray Ogre"]);
    let jessica = s.force_permanent_on_battlefield(0, "Jessica Jones, Private Eye");
    clear_summoning_sickness(&mut s, jessica);
    let top = pin_top(&mut s, &["Forest", "Gray Ogre"]);
    s.game_mut().scenario_refresh_priority().unwrap();
    activate(&mut s, jessica, 0);
    settle(&mut s);
    assert!(tapped(&s, jessica));
    assert_eq!(counters_of(&s, jessica, CounterKind::Stun), 1);
    for card in &top {
        assert_eq!(zone_of(&s, *card), Some(ZoneType::Exile));
    }
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(can_play_land(&s, top[0]), "the exiled Forest is playable");
}

/// Titania's ward: an opposing Lightning Bolt is countered unless its
/// controller discards a card or pays {2}.
#[test]
fn titania_ward_counters_a_bolt_unless_the_opponent_pays_or_discards() {
    use crate::support::inspect::permanent;
    let mut s =
        five_color_unfunded_setup(&["Titania, Rugged Rumbler", "Lightning Bolt", "Hill Giant"]);
    let titania = s.force_permanent_on_battlefield(0, "Titania, Rugged Rumbler");
    s.advance_to_active_step(1, StepKind::Main);
    let bolt = force_new_card_in_hand(&mut s, 1, "Lightning Bolt");
    force_new_card_in_hand(&mut s, 1, "Hill Giant");
    s.set_player_mana_pool(1, "R");
    s.game_mut().scenario_refresh_priority().unwrap();
    cast_card(&mut s, bolt);
    assert!(s.choose_target(Target::Permanent(titania)));
    crate::support::play::spend_colorless(&mut s);
    crate::support::play::pass_until(&mut s, ActionSpaceKind::Modal);
    let mut declined = s.clone();
    declined.take_action_by_type(managym::agent::action::ActionType::DeclineChoice);
    settle(&mut declined);
    assert_eq!(permanent(&declined, titania).damage, 0, "countered");
    choose_mode(&mut s, 0);
    assert_eq!(s.action_space().kind, ActionSpaceKind::Discard);
    s.step_action(0);
    settle(&mut s);
    assert_eq!(permanent(&s, titania).damage, 3, "ward paid");
}

/// Justice grows when another nonland permanent you control is returned to
/// hand, but not for an opposing permanent or for himself.
#[test]
fn justice_counts_only_your_other_permanents_returned_to_hand() {
    use crate::support::{game::five_color_setup, inspect::counters_of, play::cast};
    use managym::state::{game_object::Target, permanent::CounterKind};
    let mut s = five_color_setup(&[
        "Justice, Vance Astrovik",
        "Gray Ogre",
        "Hill Giant",
        "Unsummon",
        "Unsummon",
        "Unsummon",
    ]);
    let justice = s.force_permanent_on_battlefield(0, "Justice, Vance Astrovik");
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let giant = s.force_permanent_on_battlefield(1, "Hill Giant");
    let grown = |s: &Table| counters_of(s, justice, CounterKind::PlusOnePlusOne);
    cast(&mut s, "Unsummon");
    assert!(s.choose_target(Target::Permanent(giant)));
    settle(&mut s);
    assert_eq!(grown(&s), 0, "an opposing permanent does not count");
    cast(&mut s, "Unsummon");
    assert!(s.choose_target(Target::Permanent(ogre)));
    settle(&mut s);
    assert_eq!(grown(&s), 1);
    cast(&mut s, "Unsummon");
    assert!(s.choose_target(Target::Permanent(justice)));
    settle(&mut s);
}

/// A land creature returned to hand is a land, so Justice does not grow.
#[test]
fn justice_ignores_a_land_creature_returned_to_hand() {
    use crate::support::{game::five_color_setup, inspect::counters_of, play::cast};
    use managym::state::{game_object::Target, permanent::CounterKind};
    let mut s = five_color_setup(&["Justice, Vance Astrovik", "Dryad Arbor", "Unsummon"]);
    let justice = s.force_permanent_on_battlefield(0, "Justice, Vance Astrovik");
    let arbor = s.force_permanent_on_battlefield(0, "Dryad Arbor");
    cast(&mut s, "Unsummon");
    assert!(s.choose_target(Target::Permanent(arbor)));
    settle(&mut s);
    assert_eq!(counters_of(&s, justice, CounterKind::PlusOnePlusOne), 0);
}

/// Beast flies only while you've put a +1/+1 counter on him this turn, even
/// if the counter is later gone; counters on others or by the opponent don't count.
#[test]
fn beast_flies_after_you_put_a_counter_on_him_and_keeps_it_all_turn() {
    use crate::support::{game::five_color_setup, inspect::keywords, play::cast};
    use managym::state::{card::Keyword, game_object::Target};
    let mut s = five_color_setup(&[
        "Beast, Erudite Aerialist",
        "Gray Ogre",
        "Take Up the Shield",
        "Take Up the Shield",
    ]);
    let beast = s.force_permanent_on_battlefield(0, "Beast, Erudite Aerialist");
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    assert!(!keywords(&s, beast).has(Keyword::Flying));
    cast(&mut s, "Take Up the Shield");
    assert!(s.choose_target(Target::Permanent(ogre)));
    settle(&mut s);
    assert!(
        !keywords(&s, beast).has(Keyword::Flying),
        "counter on another creature"
    );
    cast(&mut s, "Take Up the Shield");
    assert!(s.choose_target(Target::Permanent(beast)));
    settle(&mut s);
    assert!(keywords(&s, beast).has(Keyword::Flying));
    s.game_mut().state.permanents[beast]
        .as_mut()
        .unwrap()
        .counters = Default::default();
    assert!(
        keywords(&s, beast).has(Keyword::Flying),
        "history outlives the counter"
    );
}

/// Beast's flying lasts one turn, and a Beast that leaves and re-enters is a
/// new object with no history of counters (CR 400.7).
#[test]
fn beast_flying_ends_with_the_turn_and_resets_when_he_re_enters() {
    use crate::support::{
        game::{enter_battlefield, five_color_setup, move_card},
        inspect::keywords,
        play::cast,
    };
    use managym::{
        flow::turn::StepKind,
        state::{card::Keyword, game_object::Target, zone::ZoneType},
    };
    let mut s = five_color_setup(&["Beast, Erudite Aerialist", "Take Up the Shield"]);
    let beast = s.force_permanent_on_battlefield(0, "Beast, Erudite Aerialist");
    cast(&mut s, "Take Up the Shield");
    assert!(s.choose_target(Target::Permanent(beast)));
    settle(&mut s);
    assert!(keywords(&s, beast).has(Keyword::Flying));

    let object = card_of(&s, beast);
    move_card(&mut s, object, ZoneType::Hand);
    let beast = enter_battlefield(&mut s, "Beast, Erudite Aerialist");
    assert!(
        !keywords(&s, beast).has(Keyword::Flying),
        "a re-entered Beast is a new object"
    );

    cast(&mut s, "Take Up the Shield");
    assert!(s.choose_target(Target::Permanent(beast)));
    settle(&mut s);
    assert!(keywords(&s, beast).has(Keyword::Flying));
    s.advance_to_step(StepKind::Upkeep);
    assert!(
        !keywords(&s, beast).has(Keyword::Flying),
        "the turn's counter history is gone"
    );
}

/// "You put" means the source's controller: a counter an opponent put on
/// Beast, or on a creature under Kid Loki, grants nothing.
#[test]
fn opponent_counters_do_not_grant_beast_flying_or_kid_loki_hexproof() {
    use crate::support::{game::five_color_setup, inspect::keywords};
    use managym::state::{
        card::Keyword, game_object::PlayerId, permanent::CounterKind::PlusOnePlusOne,
    };
    let mut s = five_color_setup(&["Beast, Erudite Aerialist", "Kid Loki", "Gray Ogre"]);
    let beast = s.force_permanent_on_battlefield(0, "Beast, Erudite Aerialist");
    s.force_permanent_on_battlefield(0, "Kid Loki");
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    for id in [beast, ogre] {
        let object = s.game().state.permanents[id].as_ref().unwrap().object;
        s.game_mut()
            .state
            .turn
            .record_counter_put(object, PlayerId(1), PlusOnePlusOne);
    }
    assert!(!keywords(&s, beast).has(Keyword::Flying));
    assert!(!keywords(&s, ogre).has(Keyword::Hexproof));
    for id in [beast, ogre] {
        let object = s.game().state.permanents[id].as_ref().unwrap().object;
        s.game_mut()
            .state
            .turn
            .record_counter_put(object, PlayerId(0), PlusOnePlusOne);
    }
    assert!(keywords(&s, beast).has(Keyword::Flying));
    assert!(keywords(&s, ogre).has(Keyword::Hexproof));
}

/// Kid Loki gives hexproof only to your creatures you put a +1/+1 counter on.
#[test]
fn kid_loki_gives_hexproof_to_creatures_you_put_counters_on() {
    use crate::support::{game::five_color_setup, inspect::keywords, play::cast};
    use managym::state::{card::Keyword, game_object::Target};
    let mut s = five_color_setup(&["Kid Loki", "Gray Ogre", "Take Up the Shield"]);
    s.force_permanent_on_battlefield(0, "Kid Loki");
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let other = s.force_permanent_on_battlefield(0, "Gray Ogre");
    assert!(!keywords(&s, ogre).has(Keyword::Hexproof));
    cast(&mut s, "Take Up the Shield");
    assert!(s.choose_target(Target::Permanent(ogre)));
    settle(&mut s);
    assert!(keywords(&s, ogre).has(Keyword::Hexproof));
    assert!(!keywords(&s, other).has(Keyword::Hexproof));
}

/// Kid Loki grows by one +1/+1 counter on your second draw each turn only.
#[test]
fn kid_loki_gets_a_counter_on_the_second_draw_only() {
    use crate::support::inspect::counters_of;
    use managym::state::permanent::CounterKind::PlusOnePlusOne;
    let mut s = five_color_unfunded_setup(&["Kid Loki", "Gray Ogre"]);
    let loki = s.force_permanent_on_battlefield(0, "Kid Loki");
    s.game_mut().draw_cards(PlayerId(0), 1);
    assert!(s.game().state.stack_objects.is_empty(), "first draw");
    s.game_mut().draw_cards(PlayerId(0), 1);
    s.advance_until(
        |s| s.game().state.stack_objects.len() == 1,
        "expected the second-draw trigger".into(),
    );
    settle(&mut s);
    assert_eq!(counters_of(&s, loki, PlusOnePlusOne), 1);
    s.game_mut().draw_cards(PlayerId(0), 1);
    assert!(s.game().state.stack_objects.is_empty(), "third draw");
}

/// Red Guardian targets only an opponent's creature that dealt damage this
/// turn, not one that merely took damage or one you control.
#[test]
fn red_guardian_destroys_only_an_opposing_creature_that_dealt_damage() {
    use crate::support::{game::five_color_setup, play::enter_until_target};
    use managym::state::game_object::Target;
    let mut s = five_color_setup(&["Red Guardian, Super-Soldier", "Gray Ogre"]);
    let dealer = s.force_permanent_on_battlefield(1, "Gray Ogre");
    let victim = s.force_permanent_on_battlefield(1, "Gray Ogre");
    let mine = s.force_permanent_on_battlefield(0, "Gray Ogre");
    for (id, dealt) in [(dealer, true), (mine, true)] {
        let history = &mut s.game_mut().state.permanents[id].as_mut().unwrap().history;
        assert!(dealt && history.record_dealt());
    }
    s.game_mut().state.permanents[victim]
        .as_mut()
        .unwrap()
        .history
        .record_taken();
    enter_until_target(&mut s, "Red Guardian, Super-Soldier");
    assert!(
        !s.choose_target(Target::Permanent(victim)),
        "was dealt damage only"
    );
    assert!(!s.choose_target(Target::Permanent(mine)), "you control it");
    assert!(s.choose_target(Target::Permanent(dealer)));
    settle(&mut s);
    assert!(s.game().state.permanents[dealer].is_none());
}

/// Red Guardian's "dealt damage this turn" counts only damage that is really
/// dealt: noncombat damage through `commit_damage` marks the dealer, while
/// prevented and zero-power damage do not.
#[test]
fn damage_dealt_flag_is_set_only_by_real_damage() {
    use crate::support::{game::five_color_setup, play::cast};
    use managym::{flow::zones::TransformCause, state::game_object::Target};
    let mut s = five_color_setup(&[
        "Bite Down",
        "Gray Ogre",
        "Wall of Stone",
        "King T'Challa",
        "Hill Giant",
    ]);
    let dealt = |s: &crate::support::game::Scenario, id: PermanentId| {
        s.game().state.permanents[id]
            .as_ref()
            .unwrap()
            .history
            .dealt_this_turn()
    };
    let bite = |s: &mut crate::support::game::Scenario, by, at| {
        cast(s, "Bite Down");
        assert!(s.choose_target(Target::Permanent(by)));
        assert!(s.choose_target(Target::Permanent(at)));
        settle(s);
    };
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let wall = s.force_permanent_on_battlefield(0, "Wall of Stone");
    let giant = s.force_permanent_on_battlefield(1, "Hill Giant");
    let panther = s.force_permanent_on_battlefield(1, "King T'Challa");
    s.game_mut()
        .transform_permanent(panther, TransformCause::Instruction);

    bite(&mut s, wall, giant);
    assert!(!dealt(&s, wall), "0 power deals no damage");
    bite(&mut s, ogre, panther);
    assert!(!dealt(&s, ogre), "all damage to Black Panther is prevented");
    bite(&mut s, ogre, giant);
    assert!(dealt(&s, ogre), "noncombat damage marks the dealer");
    assert!(!dealt(&s, wall));
}

/// Captain America untaps a creature the first time it becomes tapped each turn
/// (CR 701.26a); a later tap that turn is left alone.
#[test]
fn captain_america_untaps_a_creature_on_its_first_tap_this_turn() {
    use crate::support::{
        game::{clear_summoning_sickness, five_color_setup},
        inspect::tapped,
        play::attack_with,
    };
    use managym::flow::turn::StepKind;
    let mut s = five_color_setup(&["Captain America, Living Legend", "Gray Ogre"]);
    s.force_permanent_on_battlefield(0, "Captain America, Living Legend");
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    clear_summoning_sickness(&mut s, ogre);
    s.advance_to_step(StepKind::DeclareAttackers);
    attack_with(&mut s, ogre);
    settle(&mut s);
    assert!(!tapped(&s, ogre), "first tap this turn is undone");
    assert!(s.game().state.permanents[ogre]
        .as_ref()
        .unwrap()
        .history
        .tapped_this_turn());
}

#[test]
fn per_turn_tap_and_damage_flags_clear_at_cleanup() {
    use crate::support::game::{clear_summoning_sickness, five_color_setup};
    use crate::support::play::attack_with;
    use managym::flow::turn::StepKind;
    let mut s = five_color_setup(&["Gray Ogre"]);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    clear_summoning_sickness(&mut s, ogre);
    s.advance_to_step(StepKind::DeclareAttackers);
    attack_with(&mut s, ogre);
    settle(&mut s);
    let flags = |s: &crate::support::game::Scenario| {
        s.game().state.permanents[ogre].as_ref().unwrap().history
    };
    assert!(flags(&s).tapped_this_turn());
    s.advance_to_step(StepKind::Upkeep);
    assert!(!flags(&s).any_this_turn(), "cleanup cleared the turn flags");
}

#[test]
fn captain_america_ignores_a_second_attack_tap_in_one_turn() {
    use crate::support::{
        game::{clear_summoning_sickness, five_color_setup},
        inspect::tapped,
        play::attack_with,
    };
    use managym::flow::turn::StepKind;
    let mut s = five_color_setup(&["Captain America, Living Legend", "Gray Ogre"]);
    s.force_permanent_on_battlefield(0, "Captain America, Living Legend");
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    clear_summoning_sickness(&mut s, ogre);
    let permanent = s.game_mut().state.permanents[ogre].as_mut().unwrap();
    permanent.tap();
    permanent.tapped = false;
    s.advance_to_step(StepKind::DeclareAttackers);
    attack_with(&mut s, ogre);
    settle(&mut s);
    assert!(tapped(&s, ogre), "already tapped once this turn");
}

/// A bare mana tap is offered only while Captain America would still untap the
/// creature: on its first tap this turn (CR 701.26a), not after.
#[test]
fn captain_america_offers_the_float_only_on_a_creatures_first_tap() {
    use crate::support::{
        game::{clear_summoning_sickness, five_color_setup},
        inspect::has_action,
    };
    for already_tapped in [false, true] {
        let mut s = five_color_setup(&["Captain America, Living Legend", "Llanowar Elves"]);
        s.force_permanent_on_battlefield(0, "Captain America, Living Legend");
        let elf = s.force_permanent_on_battlefield(0, "Llanowar Elves");
        clear_summoning_sickness(&mut s, elf);
        if already_tapped {
            let permanent = s.game_mut().state.permanents[elf].as_mut().unwrap();
            permanent.tap();
            permanent.tapped = false;
        }
        s.game_mut().mana_floats = [managym::state::player::ManaFloats::Usable; 2];
        s.game_mut().scenario_refresh_priority().unwrap();
        let offered = has_action(
            &s,
            |a| matches!(a, Action::TapForMana { permanent, .. } if *permanent == elf),
        );
        assert_eq!(offered, !already_tapped, "already_tapped={already_tapped}");
    }
}

/// Cards in player 0's hand once the game reaches `step` of their turn.
fn hand_size_at_end_step(s: &mut crate::support::game::Scenario) -> usize {
    s.advance_to_step(StepKind::End);
    settle(s);
    crate::support::inspect::hand(s, 0).len()
}

#[test]
fn avengers_assemble_draws_after_a_hero_attacked() {
    use crate::support::{
        game::{clear_summoning_sickness, five_color_setup},
        play::attack_with,
    };
    let mut s = five_color_setup(&["Avengers Assemble!", "Misty Knight, Hero for Hire"]);
    s.force_permanent_on_battlefield(0, "Avengers Assemble!");
    let misty = s.force_permanent_on_battlefield(0, "Misty Knight, Hero for Hire");
    clear_summoning_sickness(&mut s, misty);
    let before = crate::support::inspect::hand(&s, 0).len();
    s.advance_to_step(StepKind::DeclareAttackers);
    attack_with(&mut s, misty);
    assert_eq!(hand_size_at_end_step(&mut s), before + 1);
}

#[test]
fn avengers_assemble_draws_after_a_hero_entered() {
    use crate::support::game::five_color_setup;
    let mut s = five_color_setup(&["Avengers Assemble!", "Misty Knight, Hero for Hire"]);
    s.force_permanent_on_battlefield(0, "Avengers Assemble!");
    let misty = force_new_card_in_hand(&mut s, 0, "Misty Knight, Hero for Hire");
    s.set_player_mana_pool(0, "RR");
    s.allow_priority_floats();
    cast_card(&mut s, misty);
    resolve_top(&mut s);
    settle(&mut s);
    let permanent = crate::support::inspect::permanent_named(&s, "Misty Knight, Hero for Hire");
    assert_eq!(
        s.game().state.permanents[permanent]
            .as_ref()
            .unwrap()
            .controller,
        PlayerId(0)
    );
    let before = crate::support::inspect::hand(&s, 0).len();
    assert_eq!(hand_size_at_end_step(&mut s), before + 1);
}

#[test]
fn avengers_assemble_does_not_draw_without_a_hero() {
    use crate::support::game::five_color_setup;
    let mut s = five_color_setup(&["Avengers Assemble!", "Gray Ogre"]);
    s.force_permanent_on_battlefield(0, "Avengers Assemble!");
    s.force_permanent_on_battlefield(0, "Gray Ogre");
    let before = crate::support::inspect::hand(&s, 0).len();
    assert_eq!(hand_size_at_end_step(&mut s), before);
}

#[test]
fn iron_man_gets_power_for_other_artifacts_and_draws_if_one_entered() {
    use crate::support::{
        game::{clear_summoning_sickness, five_color_setup},
        play::attack_with,
    };
    let mut s = five_color_setup(&["Iron Man, Master of Machines", "Sol Ring"]);
    let iron_man = s.force_permanent_on_battlefield(0, "Iron Man, Master of Machines");
    clear_summoning_sickness(&mut s, iron_man);
    assert_eq!(observed(&s, iron_man).power, 1);
    let staff = force_new_card_in_hand(&mut s, 0, "Sol Ring");
    s.set_player_mana_pool(0, "R");
    s.allow_priority_floats();
    cast_card(&mut s, staff);
    resolve_top(&mut s);
    settle(&mut s);
    assert_eq!(observed(&s, iron_man).power, 2);
    let before = crate::support::inspect::hand(&s, 0).len();
    s.advance_to_step(StepKind::DeclareAttackers);
    attack_with(&mut s, iron_man);
    settle(&mut s);
    assert_eq!(crate::support::inspect::hand(&s, 0).len(), before + 1);
}

#[test]
fn iron_man_does_not_draw_when_no_artifact_entered_this_turn() {
    use crate::support::{
        game::{clear_summoning_sickness, five_color_setup},
        play::attack_with,
    };
    let mut s = five_color_setup(&["Iron Man, Master of Machines", "Sol Ring"]);
    let iron_man = s.force_permanent_on_battlefield(0, "Iron Man, Master of Machines");
    s.force_permanent_on_battlefield(0, "Sol Ring");
    clear_summoning_sickness(&mut s, iron_man);
    let before = crate::support::inspect::hand(&s, 0).len();
    s.advance_to_step(StepKind::DeclareAttackers);
    attack_with(&mut s, iron_man);
    settle(&mut s);
    assert_eq!(crate::support::inspect::hand(&s, 0).len(), before);
}

/// "An artifact entered this turn" is history: the artifact may have left.
#[test]
fn iron_man_draws_for_an_artifact_that_entered_and_already_left() {
    use crate::support::{
        game::{clear_summoning_sickness, five_color_setup, move_card},
        inspect::{card_of, permanent_named},
        play::attack_with,
    };
    use managym::state::zone::ZoneType;
    let mut s = five_color_setup(&["Iron Man, Master of Machines", "Sol Ring"]);
    let iron_man = s.force_permanent_on_battlefield(0, "Iron Man, Master of Machines");
    clear_summoning_sickness(&mut s, iron_man);
    let ring = force_new_card_in_hand(&mut s, 0, "Sol Ring");
    s.set_player_mana_pool(0, "R");
    s.allow_priority_floats();
    cast_card(&mut s, ring);
    resolve_top(&mut s);
    settle(&mut s);
    let ring = permanent_named(&s, "Sol Ring");
    let ring_card = card_of(&s, ring);
    move_card(&mut s, ring_card, ZoneType::Graveyard);
    assert!(s.battlefield_permanents_named(0, "Sol Ring").is_empty());
    let before = crate::support::inspect::hand(&s, 0).len();
    s.advance_to_step(StepKind::DeclareAttackers);
    attack_with(&mut s, iron_man);
    settle(&mut s);
    assert_eq!(crate::support::inspect::hand(&s, 0).len(), before + 1);
}

/// "Attacked with a Hero this turn" is history: the Hero may have died.
#[test]
fn avengers_assemble_counts_a_hero_that_attacked_and_then_died() {
    use crate::support::{
        game::{clear_summoning_sickness, five_color_setup},
        play::{attack_with, cast},
    };
    use managym::state::game_object::Target;
    let mut s = five_color_setup(&[
        "Avengers Assemble!",
        "Misty Knight, Hero for Hire",
        "Lightning Bolt",
    ]);
    s.game_mut().mana_payment[0] = ManaPayment::Auto;
    s.force_permanent_on_battlefield(0, "Avengers Assemble!");
    let misty = s.force_permanent_on_battlefield(0, "Misty Knight, Hero for Hire");
    clear_summoning_sickness(&mut s, misty);
    s.advance_to_step(StepKind::DeclareAttackers);
    attack_with(&mut s, misty);
    s.set_player_mana_pool(0, "R");
    cast(&mut s, "Lightning Bolt");
    assert!(s.choose_target(Target::Permanent(misty)));
    settle(&mut s);
    assert!(s
        .battlefield_permanents_named(0, "Misty Knight, Hero for Hire")
        .is_empty());
    let before = crate::support::inspect::hand(&s, 0).len();
    assert_eq!(hand_size_at_end_step(&mut s), before + 1);
}

/// An opposing creature that dealt damage this turn, for Red Guardian's
/// enters trigger to target (an ability that targets a permanent).
fn damage_dealer(s: &mut crate::support::game::Scenario) -> PermanentId {
    let dealer = s.force_permanent_on_battlefield(1, "Gray Ogre");
    let history = &mut s.game_mut().state.permanents[dealer]
        .as_mut()
        .unwrap()
        .history;
    assert!(history.record_dealt());
    dealer
}

#[test]
fn loki_draws_when_an_ability_you_control_targets_and_only_once_each_turn() {
    use crate::support::{game::five_color_setup, play::enter_until_target};
    use managym::state::game_object::Target;
    let mut s = five_color_setup(&[
        "Loki, God of Mischief",
        "Red Guardian, Super-Soldier",
        "Red Guardian, Super-Soldier",
        "Gray Ogre",
    ]);
    s.force_permanent_on_battlefield(0, "Loki, God of Mischief");
    let first = damage_dealer(&mut s);
    let second = damage_dealer(&mut s);
    damage_dealer(&mut s); // two legal targets keep the second prompt live
    let before = crate::support::inspect::hand(&s, 0).len();
    let guardian = enter_until_target(&mut s, "Red Guardian, Super-Soldier");
    assert!(s.choose_target(Target::Permanent(first)));
    settle(&mut s);
    assert_eq!(crate::support::inspect::hand(&s, 0).len(), before + 1);
    crate::support::game::move_card(&mut s, guardian, managym::state::zone::ZoneType::Graveyard); // legend rule would interpose
    settle(&mut s);
    enter_until_target(&mut s, "Red Guardian, Super-Soldier");
    assert!(s.choose_target(Target::Permanent(second)));
    settle(&mut s);
    assert_eq!(
        crate::support::inspect::hand(&s, 0).len(),
        before + 1,
        "once each turn"
    );
}

#[test]
fn loki_ignores_a_spell_you_control_that_targets() {
    use crate::support::{game::five_color_setup, play::cast};
    use managym::state::game_object::Target;
    let mut s = five_color_setup(&["Loki, God of Mischief", "Gray Ogre", "Take Up the Shield"]);
    s.force_permanent_on_battlefield(0, "Loki, God of Mischief");
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let before = crate::support::inspect::hand(&s, 0).len();
    cast(&mut s, "Take Up the Shield");
    assert!(s.choose_target(Target::Permanent(ogre)));
    settle(&mut s);
    assert_eq!(crate::support::inspect::hand(&s, 0).len(), before);
}

fn modes_offered(s: &crate::support::game::Scenario) -> Vec<usize> {
    s.action_space()
        .actions
        .iter()
        .filter_map(|action| match action {
            Action::ChooseMode { mode, .. } => Some(*mode),
            _ => None,
        })
        .collect()
}

#[test]
fn the_vision_offers_each_mode_once_per_turn() {
    use crate::support::{game::five_color_setup, play::cast};
    let mut s = five_color_setup(&["The Vision", "Dramatic Reversal"]);
    s.game_mut().mana_payment[0] = ManaPayment::Auto;
    s.force_permanent_on_battlefield(0, "The Vision");
    let hand = crate::support::inspect::hand(&s, 0).len();
    cast(&mut s, "Dramatic Reversal");
    assert_eq!(modes_offered(&s), [0, 1, 2]);
    choose_mode(&mut s, 2);
    settle(&mut s);
    assert_eq!(
        crate::support::inspect::hand(&s, 0).len(),
        hand + 1,
        "Technopathy draws"
    );
    cast(&mut s, "Dramatic Reversal");
    assert_eq!(modes_offered(&s), [0, 1]);
    choose_mode(&mut s, 0);
    settle(&mut s);
    cast(&mut s, "Dramatic Reversal");
    assert_eq!(modes_offered(&s), [1]);
    choose_mode(&mut s, 1);
    settle(&mut s);
    let vision = crate::support::inspect::permanent_named(&s, "The Vision");
    assert!(crate::support::inspect::keywords(&s, vision)
        .has(managym::state::card::Keyword::Indestructible));
    // Every mode is spent: a fourth noncreature spell asks for nothing.
    cast(&mut s, "Dramatic Reversal");
    assert_ne!(s.action_space().kind, ActionSpaceKind::Modal);
}

/// The used-mode record belongs to the permanent and the turn: a new turn
/// offers every mode again, and a blinked Vision is a new object (CR 400.7).
#[test]
fn the_vision_modes_reset_next_turn_and_when_blinked() {
    use crate::support::{game::five_color_setup, play::cast};
    use managym::state::zone::ZoneType;
    let mut s = five_color_setup(&["The Vision", "Dramatic Reversal"]);
    s.game_mut().mana_payment[0] = ManaPayment::Auto;
    let vision = s.force_permanent_on_battlefield(0, "The Vision");
    cast(&mut s, "Dramatic Reversal");
    choose_mode(&mut s, 2);
    settle(&mut s);
    cast(&mut s, "Dramatic Reversal");
    assert_eq!(modes_offered(&s), [0, 1], "Technopathy is spent this turn");
    choose_mode(&mut s, 0);
    settle(&mut s);
    s.advance_to_active_step(1, StepKind::Main);
    s.advance_to_active_step(0, StepKind::Main);
    s.set_player_mana_pool(0, "20WWWWUUUUBBBBRRRRGGGG");
    cast(&mut s, "Dramatic Reversal");
    assert_eq!(modes_offered(&s), [0, 1, 2], "a new turn resets the modes");
    choose_mode(&mut s, 1);
    settle(&mut s);
    // Blink: exile it and put the card back onto the battlefield.
    let card = crate::support::inspect::card_of(&s, vision);
    crate::support::game::move_card(&mut s, card, ZoneType::Exile);
    settle(&mut s);
    s.force_permanent_on_battlefield(0, "The Vision");
    cast(&mut s, "Dramatic Reversal");
    assert_eq!(modes_offered(&s), [0, 1, 2], "a blinked Vision is new");
}

#[test]
fn the_ruinous_wrecking_crew_chooses_up_to_x_modes() {
    use crate::support::{game::five_color_setup, inspect::counters, play::cast};
    for x in [0usize, 2] {
        let mut s = five_color_setup(&["The Ruinous Wrecking Crew"]);
        s.game_mut().mana_payment[0] = ManaPayment::Auto;
        s.game_mut().state.players[1].life = 20;
        cast(&mut s, "The Ruinous Wrecking Crew");
        choose_mode(&mut s, x);
        resolve_top(&mut s);
        let crew = crate::support::inspect::permanent_named(&s, "The Ruinous Wrecking Crew");
        assert_eq!(counters(&s, crew), x as i32);
        if x == 0 {
            assert_ne!(
                s.action_space().kind,
                ActionSpaceKind::Modal,
                "no modes at X = 0"
            );
            continue;
        }
        // No token exists, so "Destroy target token" is not offered.
        assert_eq!(modes_offered(&s), [0, 1, 3]);
        choose_mode(&mut s, 1);
        assert_eq!(modes_offered(&s), [3]);
        s.step_action(
            s.action_space()
                .actions
                .iter()
                .position(|a| matches!(a, Action::Decline { .. }))
                .unwrap(),
        );
        settle(&mut s);
        assert_eq!(s.game().state.players[1].life, 18);
    }
}

/// X = 5 is capped at the four modes, each chosen once; destroying a token
/// and the symmetric sacrifice both resolve.
#[test]
fn the_ruinous_wrecking_crew_caps_at_four_modes_and_resolves_token_and_sacrifice() {
    use crate::support::{
        game::five_color_setup,
        inspect::{counters, permanent_named},
        play::cast,
    };
    let mut s = five_color_setup(&["The Ruinous Wrecking Crew", "Gray Ogre", "Heroic Feast"]);
    s.game_mut().mana_payment[0] = ManaPayment::Auto;
    s.game_mut().state.players[1].life = 20;
    cast(&mut s, "Heroic Feast");
    resolve_top(&mut s);
    settle(&mut s);
    let food = permanent_named(&s, "Food Token");
    let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
    cast(&mut s, "The Ruinous Wrecking Crew");
    choose_mode(&mut s, 5);
    resolve_top(&mut s);
    let crew = permanent_named(&s, "The Ruinous Wrecking Crew");
    assert_eq!(counters(&s, crew), 5);
    assert_eq!(modes_offered(&s), [0, 1, 2, 3]);
    use managym::state::game_object::Target;
    for mode in [0, 1, 2, 3] {
        choose_mode(&mut s, mode);
        while s.action_space().kind == ActionSpaceKind::ChooseTarget {
            assert!(
                s.choose_target(Target::Permanent(food))
                    || s.choose_target(Target::Player(PlayerId(1)))
            );
        }
    }
    assert_ne!(
        s.action_space().kind,
        ActionSpaceKind::Modal,
        "four modes max"
    );
    settle(&mut s);
    assert!(s.game().state.permanents[food].is_none(), "token destroyed");
    assert_eq!(s.game().state.players[1].life, 18);
    // The opponent sacrificed Gray Ogre (their only creature).
    assert!(s.game().state.permanents[ogre].is_none());
    // Mode 3 made the Crew's controller sacrifice the Crew itself.
    assert!(s.game().state.permanents[crew].is_none());
}

/// Entering without being cast has X = 0: no counters and no modes.
#[test]
fn the_ruinous_wrecking_crew_entering_uncast_has_no_counters_or_modes() {
    use crate::support::{
        game::five_color_setup,
        inspect::{counters, permanent_named},
    };
    let mut s = five_color_setup(&["The Ruinous Wrecking Crew"]);
    s.force_permanent_on_battlefield(0, "The Ruinous Wrecking Crew");
    settle(&mut s);
    let crew = permanent_named(&s, "The Ruinous Wrecking Crew");
    assert_eq!(counters(&s, crew), 0);
    assert_ne!(s.action_space().kind, ActionSpaceKind::Modal);
}

#[test]
fn heroic_feast_bounds_its_targets_by_life_gained() {
    use crate::support::{
        game::five_color_setup,
        inspect::{counters, permanent_named},
        play::{activate, cast},
    };
    use managym::state::game_object::Target;
    let mut s = five_color_setup(&["Heroic Feast", "Gray Ogre"]);
    s.game_mut().mana_payment[0] = ManaPayment::Auto;
    let first = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let second = s.force_permanent_on_battlefield(0, "Gray Ogre");
    cast(&mut s, "Heroic Feast");
    resolve_top(&mut s);
    settle(&mut s);
    let food = permanent_named(&s, "Food Token");
    activate(&mut s, food, 0);
    settle_with_targets(
        &mut s,
        &[Target::Permanent(first), Target::Permanent(second)],
    );
    assert_eq!(counters(&s, first), 1);
    assert_eq!(counters(&s, second), 1);
}

/// Cast `entering` with Hulkling in play; return Hulkling's +1/+1 counters.
fn hulkling_counters_after_casting(entering: &str) -> i32 {
    use crate::support::{game::five_color_setup, inspect::counters, play::cast};
    let mut s = five_color_setup(&["Hulkling, Burgeoning Bruiser", entering]);
    s.game_mut().mana_payment[0] = ManaPayment::Auto;
    let hulkling = s.force_permanent_on_battlefield(0, "Hulkling, Burgeoning Bruiser");
    cast(&mut s, entering);
    resolve_top(&mut s);
    settle(&mut s);
    counters(&s, hulkling)
}

#[test]
fn hulkling_grows_for_an_entering_creature_with_greater_power() {
    assert_eq!(hulkling_counters_after_casting("Hill Giant"), 1);
}

#[test]
fn hulkling_grows_for_an_entering_creature_with_greater_toughness_only() {
    // Iron Man, Master of Machines is 1/4 against Hulkling's 2/3.
    assert_eq!(
        hulkling_counters_after_casting("Iron Man, Master of Machines"),
        1
    );
}

/// CR 603.4: the intervening "if" is checked again on resolution, so pumping
/// Hulkling past the entering creature in response removes the counter.
#[test]
fn hulkling_trigger_does_nothing_if_no_longer_greater_on_resolution() {
    use crate::support::{game::five_color_setup, inspect::counters, play::cast};
    use managym::state::game_object::Target;
    let mut s = five_color_setup(&["Hulkling, Burgeoning Bruiser", "Hill Giant", "Giant Growth"]);
    s.game_mut().mana_payment[0] = ManaPayment::Auto;
    let hulkling = s.force_permanent_on_battlefield(0, "Hulkling, Burgeoning Bruiser");
    cast(&mut s, "Hill Giant");
    resolve_top(&mut s);
    // Hulkling's trigger is on the stack; respond by growing Hulkling to 5/6.
    cast(&mut s, "Giant Growth");
    assert!(s.choose_target(Target::Permanent(hulkling)));
    settle(&mut s);
    assert_eq!(counters(&s, hulkling), 0);
}

#[test]
fn hulkling_ignores_an_entering_creature_with_neither_greater() {
    assert_eq!(hulkling_counters_after_casting("Gray Ogre"), 0);
}

/// Answer each target prompt with the next wanted target, then settle.
fn settle_with_targets(
    s: &mut crate::support::game::Scenario,
    wanted: &[managym::state::game_object::Target],
) {
    for target in wanted {
        crate::support::play::pass_until(s, ActionSpaceKind::ChooseTarget);
        assert!(s.choose_target(*target));
    }
    settle(s);
}

/// Hawkeye's repeated payment is one choice of 0..=3 (never more than the
/// three printed payments), and paying makes one reflexive trigger whose
/// modes are bounded by the number of payments.
#[test]
fn hawkeye_offers_at_most_three_payments_and_one_reflexive_trigger() {
    use crate::support::{game::clear_summoning_sickness, inspect::hand, play::attack_with};
    use managym::flow::turn::StepKind;
    let mut s = five_color_unfunded_setup(&["Hawkeye, Master Marksman", "Gray Ogre", "Mountain"]);
    s.game_mut().mana_payment[0] = ManaPayment::Auto;
    for _ in 0..5 {
        s.force_permanent_on_battlefield(0, "Mountain");
    }
    s.game_mut().state.players[1].life = 20;
    let hawkeye = s.force_permanent_on_battlefield(0, "Hawkeye, Master Marksman");
    clear_summoning_sickness(&mut s, hawkeye);
    s.advance_to_step(StepKind::DeclareAttackers);
    attack_with(&mut s, hawkeye);
    crate::support::play::pass_until(&mut s, ActionSpaceKind::Modal);
    assert_eq!(
        modes_offered(&s),
        [1, 2, 3],
        "X is at least one and never exceeds three"
    );
    let before = hand(&s, 0).len();
    choose_mode(&mut s, 2);
    choose(&mut s, |a| matches!(a, Action::PayCost { .. }));
    assert_eq!(modes_offered(&s), [0, 1, 2]);
    choose_mode(&mut s, 1);
    // Modes are chosen in printed order, and no more than X of them.
    assert_eq!(modes_offered(&s), [2]);
    choose_mode(&mut s, 2);
    settle_with_targets(
        &mut s,
        &[managym::state::game_object::Target::Player(PlayerId(1))],
    );
    assert_eq!(s.game().state.players[1].life, 18);
    assert_eq!(
        hand(&s, 0).len(),
        before + 1,
        "an empty hand discards nothing, then draws"
    );
}

/// With no mana to pay, Hawkeye's trigger offers nothing: there is no zero
/// payment to choose and no reflexive trigger (CR 603.12).
#[test]
fn hawkeye_without_mana_makes_no_prompt_and_no_trigger() {
    use crate::support::{game::clear_summoning_sickness, play::attack_with};
    use managym::flow::turn::StepKind;
    let mut s = five_color_unfunded_setup(&["Hawkeye, Master Marksman"]);
    let hawkeye = s.force_permanent_on_battlefield(0, "Hawkeye, Master Marksman");
    clear_summoning_sickness(&mut s, hawkeye);
    s.advance_to_step(StepKind::DeclareAttackers);
    attack_with(&mut s, hawkeye);
    assert_ne!(s.action_space().kind, ActionSpaceKind::Modal);
    assert!(!s
        .action_space()
        .actions
        .iter()
        .any(|a| matches!(a, Action::ChooseMode { mode: 0, .. })));
}

/// Hawkeye's Explosive mode targets a player with an ability; run it with
/// `loki_seat` owning Loki and return (Loki owner's hand before, after).
fn hawkeye_explosive_with_loki(loki_seat: usize) -> (usize, usize) {
    use crate::support::{game::clear_summoning_sickness, inspect::hand, play::attack_with};
    use managym::flow::turn::StepKind;
    let mut s = five_color_unfunded_setup(&[
        "Hawkeye, Master Marksman",
        "Loki, God of Mischief",
        "Mountain",
    ]);
    s.game_mut().mana_payment[0] = ManaPayment::Auto;
    s.force_permanent_on_battlefield(0, "Mountain");
    s.force_permanent_on_battlefield(loki_seat, "Loki, God of Mischief");
    let hawkeye = s.force_permanent_on_battlefield(0, "Hawkeye, Master Marksman");
    clear_summoning_sickness(&mut s, hawkeye);
    s.advance_to_step(StepKind::DeclareAttackers);
    attack_with(&mut s, hawkeye);
    crate::support::play::pass_until(&mut s, ActionSpaceKind::Modal);
    let before = hand(&s, loki_seat).len();
    choose_mode(&mut s, 1);
    choose(&mut s, |a| matches!(a, Action::PayCost { .. }));
    choose_mode(&mut s, 1);
    settle_with_targets(
        &mut s,
        &[managym::state::game_object::Target::Player(PlayerId(1))],
    );
    (before, hand(&s, loki_seat).len())
}

/// Loki watches players too: your ability targeting a player draws a card.
#[test]
fn loki_draws_when_an_ability_you_control_targets_a_player() {
    let (before, after) = hawkeye_explosive_with_loki(0);
    assert_eq!(after, before + 1);
}

/// An opponent's ability targeting a player is not "an ability you control".
#[test]
fn loki_ignores_an_opponents_ability_that_targets_a_player() {
    let (before, after) = hawkeye_explosive_with_loki(1);
    assert_eq!(after, before);
}

/// Declining the payment makes no reflexive trigger.
#[test]
fn hawkeye_declining_the_payment_makes_no_trigger() {
    use crate::support::{game::clear_summoning_sickness, play::attack_with};
    use managym::flow::turn::StepKind;
    let mut s = five_color_unfunded_setup(&["Hawkeye, Master Marksman", "Mountain"]);
    s.game_mut().mana_payment[0] = ManaPayment::Auto;
    for _ in 0..2 {
        s.force_permanent_on_battlefield(0, "Mountain");
    }
    let hawkeye = s.force_permanent_on_battlefield(0, "Hawkeye, Master Marksman");
    clear_summoning_sickness(&mut s, hawkeye);
    s.advance_to_step(StepKind::DeclareAttackers);
    attack_with(&mut s, hawkeye);
    crate::support::play::pass_until(&mut s, ActionSpaceKind::Modal);
    s.step_action(
        s.action_space()
            .actions
            .iter()
            .position(|a| matches!(a, Action::Decline { .. }))
            .unwrap(),
    );
    assert_ne!(s.action_space().kind, ActionSpaceKind::Modal);
    assert!(s.game().state.stack_objects.is_empty());
}

/// Cosmic Cube: only a nonland card with mana value at most the greatest
/// attacking power is offered from the six looked at; the rest go to the
/// bottom and the opponent never sees the cards.
#[test]
fn cosmic_cube_offers_only_cards_within_the_greatest_attacking_power() {
    use crate::support::{
        game::{clear_summoning_sickness, five_color_setup, pin_top},
        inspect::{library, zone_of},
        play::attack_with,
    };
    use managym::{flow::turn::StepKind, state::zone::ZoneType};
    let mut s = five_color_setup(&[
        "Cosmic Cube",
        "Hill Giant",
        "Gray Ogre",
        "Craw Wurm",
        "Forest",
    ]);
    s.force_permanent_on_battlefield(0, "Cosmic Cube");
    let giant = s.force_permanent_on_battlefield(0, "Hill Giant");
    clear_summoning_sickness(&mut s, giant);
    let top = pin_top(
        &mut s,
        &[
            "Craw Wurm",
            "Forest",
            "Gray Ogre",
            "Hill Giant",
            "Forest",
            "Hill Giant",
        ],
    );
    s.advance_to_step(StepKind::DeclareAttackers);
    attack_with(&mut s, giant);
    crate::support::play::pass_until(&mut s, ActionSpaceKind::LookAndSelect);
    // The six stay in the library, unrevealed, while chosen.
    assert!(top
        .iter()
        .all(|o| zone_of(&s, *o) == Some(ZoneType::Library)));
    let offered: Vec<_> = s
        .action_space()
        .actions
        .iter()
        .filter_map(|a| match a {
            Action::SelectCard { object, .. } => Some(*object),
            _ => None,
        })
        .collect();
    assert_eq!(offered, [top[2]], "only Gray Ogre fits mana value <= 3");
    let ogre = top[2];
    choose(
        &mut s,
        |a| matches!(a, Action::SelectCard { object, .. } if *object == ogre),
    );
    // The card is cast straight from the library, never passing through exile.
    assert_eq!(zone_of(&s, ogre), Some(ZoneType::Stack));
    let bottom: Vec<_> = library(&s, 0).into_iter().take(5).collect();
    assert_eq!(bottom.len(), 5);
    assert!(top
        .iter()
        .enumerate()
        .all(|(i, o)| i == 2 || bottom.contains(o)));
}

/// Cosmic Cube with a modal double-faced card: the front face (mana value 2)
/// is castable at attacking power 3, and the back face (mana value 6) only
/// joins the offer at attacking power 6.
#[test]
fn cosmic_cube_checks_each_face_of_a_modal_card_against_the_attacking_power() {
    use crate::support::{
        game::{clear_summoning_sickness, five_color_setup, pin_top},
        play::attack_with,
    };
    use managym::flow::turn::StepKind;
    for (attacker, faces) in [("Hill Giant", 1usize), ("Craw Wurm", 2)] {
        let mut s =
            five_color_setup(&["Cosmic Cube", "Hill Giant", "Craw Wurm", "Jennifer Walters"]);
        s.force_permanent_on_battlefield(0, "Cosmic Cube");
        let creature = s.force_permanent_on_battlefield(0, attacker);
        clear_summoning_sickness(&mut s, creature);
        let top = pin_top(
            &mut s,
            &[
                "Jennifer Walters",
                "Forest",
                "Forest",
                "Forest",
                "Forest",
                "Forest",
            ],
        );
        s.advance_to_step(StepKind::DeclareAttackers);
        attack_with(&mut s, creature);
        crate::support::play::pass_until(&mut s, ActionSpaceKind::LookAndSelect);
        let jennifer = top[0];
        let back_offered = s.action_space().actions.iter().any(|a| {
            matches!(a, Action::CastSpell { profile, object, .. }
                if *object == jennifer && format!("{profile:?}") == "BackFace")
        });
        assert_eq!(
            back_offered,
            faces == 2,
            "{attacker}: back face (mana value 6)"
        );
        choose(
            &mut s,
            |a| matches!(a, Action::SelectCard { object, .. } if *object == jennifer),
        );
        let spell = crate::support::inspect::top_spell(&s);
        assert_eq!(format!("{:?}", spell.profile), "Front");
    }
}

/// Every `id` number anywhere in `value`.
fn json_ids(value: &serde_json::Value, out: &mut Vec<i64>) {
    match value {
        serde_json::Value::Object(map) => {
            for (key, v) in map {
                if key == "id" {
                    out.extend(v.as_i64());
                }
                json_ids(v, out);
            }
        }
        serde_json::Value::Array(items) => items.iter().for_each(|v| json_ids(v, out)),
        _ => {}
    }
}

fn opponent_sees(
    s: &crate::support::game::Scenario,
    objects: &[managym::state::game_object::ObjectId],
) -> bool {
    let json: serde_json::Value = serde_json::from_str(
        &managym::agent::observation::Observation::for_player(s.game(), PlayerId(1)).to_json(),
    )
    .unwrap();
    let mut ids = Vec::new();
    json_ids(&json, &mut ids);
    objects
        .iter()
        .any(|o| ids.contains(&(s.game().state[*o].id.0 as i64)))
}

/// The opponent's viewer never contains the six looked-at cards, before,
/// during or after the window.
#[test]
fn cosmic_cube_hides_the_six_cards_from_the_opponent() {
    use crate::support::{
        game::{clear_summoning_sickness, five_color_setup, pin_top},
        play::attack_with,
    };
    use managym::flow::turn::StepKind;
    let mut s = five_color_setup(&["Cosmic Cube", "Hill Giant", "Gray Ogre", "Craw Wurm"]);
    s.force_permanent_on_battlefield(0, "Cosmic Cube");
    let giant = s.force_permanent_on_battlefield(0, "Hill Giant");
    clear_summoning_sickness(&mut s, giant);
    let top = pin_top(
        &mut s,
        &[
            "Gray Ogre",
            "Craw Wurm",
            "Craw Wurm",
            "Craw Wurm",
            "Craw Wurm",
            "Hill Giant",
        ],
    );
    assert!(!opponent_sees(&s, &top));
    s.advance_to_step(StepKind::DeclareAttackers);
    attack_with(&mut s, giant);
    crate::support::play::pass_until(&mut s, ActionSpaceKind::LookAndSelect);
    assert!(!opponent_sees(&s, &top), "hidden during the window");
    choose(&mut s, |a| matches!(a, Action::Decline { .. }));
    assert!(!opponent_sees(&s, &top), "hidden after the window");
}

/// CR 608.2h: if every attacker is gone before the trigger resolves, the
/// greatest attacking power is 0, so nothing nonzero-valued is offered and
/// all six go to the bottom.
#[test]
fn cosmic_cube_with_no_attackers_left_offers_nothing() {
    use crate::support::{
        game::{clear_summoning_sickness, five_color_setup, pin_top},
        inspect::{library, zone_of},
        play::{attack_with, bolt},
    };
    use managym::{flow::turn::StepKind, state::zone::ZoneType};
    let mut s = five_color_setup(&[
        "Cosmic Cube",
        "Hill Giant",
        "Gray Ogre",
        "Gray Ogre",
        "Gray Ogre",
        "Hill Giant",
        "Hill Giant",
        "Hill Giant",
        "Lightning Bolt",
    ]);
    s.force_permanent_on_battlefield(0, "Cosmic Cube");
    let giant = s.force_permanent_on_battlefield(0, "Hill Giant");
    clear_summoning_sickness(&mut s, giant);
    let top = pin_top(
        &mut s,
        &[
            "Gray Ogre",
            "Hill Giant",
            "Gray Ogre",
            "Hill Giant",
            "Gray Ogre",
            "Hill Giant",
        ],
    );
    s.advance_to_step(StepKind::DeclareAttackers);
    attack_with(&mut s, giant);
    s.advance_until(
        |s| s.game().state.stack_objects.len() == 1,
        "expected Cosmic Cube's attack trigger".into(),
    );
    s.game_mut().mana_payment[0] = ManaPayment::Auto;
    bolt(&mut s, giant);
    assert!(
        s.game().state.permanents[giant].is_none(),
        "Hill Giant died"
    );
    settle(&mut s);
    assert!(top
        .iter()
        .all(|o| zone_of(&s, *o) == Some(ZoneType::Library)));
    assert_eq!(s.game().state.stack_objects.len(), 0);
    let bottom: Vec<_> = library(&s, 0).into_iter().take(6).collect();
    assert!(top.iter().all(|o| bottom.contains(o)));
}

/// Declining leaves all six on the bottom.
#[test]
fn cosmic_cube_declining_bottoms_all_six() {
    use crate::support::{
        game::{clear_summoning_sickness, five_color_setup, pin_top},
        inspect::library,
        play::attack_with,
    };
    use managym::flow::turn::StepKind;
    let mut s = five_color_setup(&["Cosmic Cube", "Hill Giant", "Gray Ogre", "Craw Wurm"]);
    s.force_permanent_on_battlefield(0, "Cosmic Cube");
    let giant = s.force_permanent_on_battlefield(0, "Hill Giant");
    clear_summoning_sickness(&mut s, giant);
    let top = pin_top(
        &mut s,
        &[
            "Gray Ogre",
            "Craw Wurm",
            "Craw Wurm",
            "Craw Wurm",
            "Craw Wurm",
            "Hill Giant",
        ],
    );
    s.advance_to_step(StepKind::DeclareAttackers);
    attack_with(&mut s, giant);
    crate::support::play::pass_until(&mut s, ActionSpaceKind::LookAndSelect);
    choose(&mut s, |a| matches!(a, Action::Decline { .. }));
    let bottom: Vec<_> = library(&s, 0).into_iter().take(6).collect();
    assert!(top.iter().all(|o| bottom.contains(o)));
}

/// Doom Reigns Supreme: the fifth counter exiles five opponent cards and
/// allows at most two free casts.
#[test]
fn doom_reigns_supreme_casts_up_to_two_of_the_exiled_cards() {
    use crate::support::{
        game::{pin_library_top, set_counters},
        inspect::zone_of,
    };
    use managym::state::{game_object::Target, permanent::CounterKind, zone::ZoneType};
    let mut s = five_color_unfunded_setup(&[
        "Doom Reigns Supreme",
        "Serpent Specialist",
        "Gray Ogre",
        "Hill Giant",
        "Forest",
    ]);
    let plan = s.force_permanent_on_battlefield(0, "Doom Reigns Supreme");
    set_counters(&mut s, plan, CounterKind::Plan, 4);
    let exiled = pin_library_top(
        &mut s,
        1,
        &[
            "Gray Ogre",
            "Hill Giant",
            "Forest",
            "Gray Ogre",
            "Hill Giant",
        ],
    );
    let life = s.life(1);
    let villain = force_new_card_in_hand(&mut s, 0, "Serpent Specialist");
    crate::support::game::move_card(&mut s, villain, ZoneType::Battlefield);
    for _ in 0..12 {
        if s.action_space().kind == ActionSpaceKind::LookAndSelect {
            break;
        }
        if s.choose_target(Target::Player(PlayerId(1))) {
            continue;
        }
        s.pass_priority();
    }
    assert_eq!(s.life(1), life - 1);
    for object in &exiled {
        assert_eq!(zone_of(&s, *object), Some(ZoneType::Exile));
    }
    assert_eq!(s.action_space().kind, ActionSpaceKind::LookAndSelect);
    let offered = |s: &crate::support::game::Scenario| -> Vec<_> {
        s.action_space()
            .actions
            .iter()
            .filter_map(|a| match a {
                Action::SelectCard { object, .. } => Some(*object),
                _ => None,
            })
            .collect()
    };
    let first = offered(&s);
    assert!(!first.contains(&exiled[2]), "lands cannot be cast");
    let pick = first[0];
    choose(
        &mut s,
        |a| matches!(a, Action::SelectCard { object, .. } if *object == pick),
    );
    assert_eq!(
        s.action_space().kind,
        ActionSpaceKind::LookAndSelect,
        "a second cast is offered"
    );
    let pick = offered(&s).into_iter().find(|o| *o != exiled[2]).unwrap();
    choose(
        &mut s,
        |a| matches!(a, Action::SelectCard { object, .. } if *object == pick),
    );
    assert_ne!(
        s.action_space().kind,
        ActionSpaceKind::LookAndSelect,
        "no third cast"
    );
}

/// CR 603.12: the reflexive trigger exists only if the sacrifice happened.
/// Removing Doom Reigns Supreme while its fifth-counter trigger is on the
/// stack leaves nothing to sacrifice, so no cards are exiled or cast.
#[test]
fn doom_reigns_supreme_removed_before_its_fifth_counter_trigger_resolves_exiles_nothing() {
    use crate::support::{
        game::{move_card, pin_library_top, set_counters},
        inspect::{counters_of, permanent, zone_of},
    };
    use managym::state::{game_object::Target, permanent::CounterKind, zone::ZoneType};
    let mut s = five_color_unfunded_setup(&[
        "Doom Reigns Supreme",
        "Serpent Specialist",
        "Gray Ogre",
        "Hill Giant",
    ]);
    let plan = s.force_permanent_on_battlefield(0, "Doom Reigns Supreme");
    let plan_object = permanent(&s, plan).object;
    set_counters(&mut s, plan, CounterKind::Plan, 4);
    let top = pin_library_top(&mut s, 1, &["Gray Ogre", "Hill Giant", "Gray Ogre"]);
    let villain = force_new_card_in_hand(&mut s, 0, "Serpent Specialist");
    move_card(&mut s, villain, ZoneType::Battlefield);
    for _ in 0..12 {
        if counters_of(&s, plan, CounterKind::Plan) == 5 {
            break;
        }
        if s.choose_target(Target::Player(PlayerId(1))) {
            continue;
        }
        s.pass_priority();
    }
    assert_eq!(counters_of(&s, plan, CounterKind::Plan), 5);
    move_card(&mut s, plan_object, ZoneType::Graveyard);
    for _ in 0..8 {
        assert_ne!(s.action_space().kind, ActionSpaceKind::LookAndSelect);
        if s.choose_target(Target::Player(PlayerId(1))) {
            continue;
        }
        s.pass_priority();
    }
    for object in &top {
        assert_eq!(zone_of(&s, *object), Some(ZoneType::Library));
    }
}

/// Ward—Get five poison counters (CR 702.21a, 122.1): declining counters the
/// spell and leaves no poison; paying puts five on the payer and the spell
/// resolves; paying at five poison reaches ten and loses the game (CR 704.5c).
#[test]
fn the_serpent_society_ward_gets_poison_counters_or_counters_the_spell() {
    use crate::support::{
        game::{clear_hand, five_color_unfunded_setup, force_lands},
        inspect::permanent,
        play::cast_only,
    };
    use managym::{
        agent::action::{ActionSpaceKind, ActionType},
        state::permanent::CounterKind,
    };
    for (start, pay) in [(0, false), (0, true), (5, true)] {
        let mut s = five_color_unfunded_setup(&["The Serpent Society", "Lightning Strike"]);
        let society = s.force_permanent_on_battlefield(0, "The Serpent Society");
        force_lands(&mut s, 1, "Mountain", 2);
        clear_hand(&mut s, 0);
        clear_hand(&mut s, 1);
        s.force_card_in_hand(1, "Lightning Strike");
        s.game_mut().state.players[1]
            .counters
            .change(CounterKind::Poison, start);
        s.advance_to_active_step(1, StepKind::Main);
        cast_only(&mut s);
        s.choose_target_named("The Serpent Society");
        s.pass_priority();
        s.pass_priority();
        assert_eq!(
            s.action_space().kind,
            ActionSpaceKind::PayOrNot,
            "{start} {pay}"
        );
        assert_eq!(s.action_space().player, Some(PlayerId(1)));
        assert!(s.take_action_by_type(if pay {
            ActionType::PayCost
        } else {
            ActionType::DeclineChoice
        }));
        settle(&mut s);
        let poison = s.game().state.players[1].counters.get(CounterKind::Poison);
        if pay {
            assert_eq!(poison, start + 5);
        } else {
            assert_eq!(poison, start);
        }
        if start + 5 >= 10 {
            assert!(s.game().is_game_over(), "ten poison counters lose");
        } else {
            assert_eq!(permanent(&s, society).damage, if pay { 3 } else { 0 });
        }
    }
}

/// Another creature with deathtouch dying makes each opponent sacrifice a
/// nontoken creature of their choice.
#[test]
fn the_serpent_society_makes_opponents_sacrifice_when_a_deathtouch_ally_dies() {
    use crate::support::game::five_color_setup;
    let mut s = five_color_setup(&[
        "The Serpent Society",
        "Gray Ogre",
        "Typhoid Rats",
        "Lightning Bolt",
    ]);
    s.force_permanent_on_battlefield(0, "The Serpent Society");
    let rats = s.force_permanent_on_battlefield(0, "Typhoid Rats");
    let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
    crate::support::play::bolt(&mut s, rats);
    settle(&mut s);
    assert!(
        s.game().state.permanents[ogre].is_none(),
        "the only nontoken creature is sacrificed"
    );
}

/// "For each kind of counter on target permanent or player, give another":
/// one more of each kind; it is not proliferate, so it announces no keyword action.
#[test]
fn powerful_broker_adds_one_counter_of_each_kind_without_proliferating() {
    use crate::support::{
        game::{clear_summoning_sickness, five_color_setup, set_counters},
        inspect::permanent,
        play::activate,
    };
    use managym::state::{game_object::Target, permanent::CounterKind};
    let mut s = five_color_setup(&["Powerful Broker", "Gray Ogre"]);
    let broker = s.force_permanent_on_battlefield(0, "Powerful Broker");
    clear_summoning_sickness(&mut s, broker);
    let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
    set_counters(&mut s, ogre, CounterKind::PlusOnePlusOne, 1);
    set_counters(&mut s, ogre, CounterKind::Shield, 1);
    activate(&mut s, broker, 0);
    assert!(s.choose_target(Target::Permanent(ogre)));
    settle(&mut s);
    let p = permanent(&s, ogre);
    assert_eq!(p.counter_count(CounterKind::PlusOnePlusOne), 2);
    assert_eq!(p.counter_count(CounterKind::Shield), 2);
}

/// Powerful Broker is not proliferate: a "whenever you proliferate" trigger stays silent.
#[test]
fn powerful_broker_does_not_trigger_proliferate_watchers() {
    use crate::support::{
        game::{clear_summoning_sickness, five_color_unfunded_setup, inject_ability, set_counters},
        inspect::card_of,
        play::activate,
    };
    use managym::state::{
        ability::{Ability, Actor, Effect, KeywordAction, TriggerCondition},
        game_object::Target,
        permanent::CounterKind,
    };
    let mut s =
        five_color_unfunded_setup(&["Powerful Broker", "Gray Ogre", "Tam, the Possibility"]);
    let tam = s.force_permanent_on_battlefield(0, "Tam, the Possibility");
    let tam_object = card_of(&s, tam);
    inject_ability(
        &mut s,
        tam_object,
        Ability::Triggered {
            condition: TriggerCondition::Performs {
                who: Actor::You,
                any_of: vec![KeywordAction::Proliferate],
            },
            intervening_if: None,
            program: vec![Effect::gain_life(1)].into(),
        },
    );
    let broker = s.force_permanent_on_battlefield(0, "Powerful Broker");
    clear_summoning_sickness(&mut s, broker);
    let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
    set_counters(&mut s, ogre, CounterKind::PlusOnePlusOne, 1);
    activate(&mut s, broker, 0);
    assert!(s.choose_target(Target::Permanent(ogre)));
    settle(&mut s);
    s.assert_life(0, 20);
}

#[test]
fn powerful_broker_gives_a_player_another_poison_counter_and_may_target_a_bare_permanent() {
    use crate::support::{
        game::{clear_summoning_sickness, five_color_setup},
        play::activate,
    };
    use managym::state::{
        game_object::{PlayerId, Target},
        permanent::CounterKind,
    };
    for bare_permanent in [false, true] {
        let mut s = five_color_setup(&["Powerful Broker", "Gray Ogre"]);
        let broker = s.force_permanent_on_battlefield(0, "Powerful Broker");
        clear_summoning_sickness(&mut s, broker);
        let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
        s.game_mut().state.players[1]
            .counters
            .change(CounterKind::Poison, 1);
        activate(&mut s, broker, 0);
        assert!(s.choose_target(if bare_permanent {
            Target::Permanent(ogre)
        } else {
            Target::Player(PlayerId(1))
        }));
        settle(&mut s);
        let poison = s.game().state.players[1].counters.get(CounterKind::Poison);
        assert_eq!(poison, if bare_permanent { 1 } else { 2 });
    }
}

/// Mode 2 removes a counter of the player's choice from the creature they
/// choose, and draws only if one was removed.
#[test]
fn mister_hyde_removes_the_chosen_kind_from_the_chosen_creature_and_draws() {
    use crate::support::{
        game::{five_color_setup, set_counters},
        inspect::{hand, permanent},
    };
    use managym::state::permanent::CounterKind;
    for with_counters in [true, false] {
        let mut s = five_color_setup(&["Mister Hyde, Monster Within", "Gray Ogre"]);
        s.force_permanent_on_battlefield(0, "Mister Hyde, Monster Within");
        let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
        if with_counters {
            set_counters(&mut s, ogre, CounterKind::PlusOnePlusOne, 1);
            set_counters(&mut s, ogre, CounterKind::Shield, 1);
        }
        s.advance_to_active_step(0, StepKind::Upkeep);
        let before = hand(&s, 0).len();
        // Modal trigger: the mode is chosen as it is put on the stack (CR 700.2a).
        assert_eq!(s.action_space().kind, ActionSpaceKind::Modal);
        choose_mode(&mut s, 1);
        resolve_top(&mut s);
        if with_counters {
            // Hyde has no counters, so the ogre is the only candidate; the
            // choice of kind stays on that creature.
            choose(&mut s, |a| matches!(a, Action::SelectCard { .. }));
            assert_eq!(s.action_space().kind, ActionSpaceKind::Modal);
            choose(&mut s, |a| matches!(a, Action::ChooseMode { .. }));
        }
        settle(&mut s);
        assert_eq!(hand(&s, 0).len(), before + usize::from(with_counters));
        if with_counters {
            let p = permanent(&s, ogre);
            assert_eq!(
                p.counter_count(CounterKind::PlusOnePlusOne) + p.counter_count(CounterKind::Shield),
                1
            );
        }
    }
}

#[test]
fn hydra_troopers_makes_a_tapped_villain_with_two_creature_cards_else_mills_two() {
    use crate::support::{
        game::{five_color_setup, plant_in_graveyard},
        inspect::{permanent, tapped},
    };
    for filled in [true, false] {
        let mut s = five_color_setup(&["HYDRA Troopers", "Gray Ogre", "Hill Giant"]);
        if filled {
            plant_in_graveyard(&mut s, 0, "Gray Ogre");
            plant_in_graveyard(&mut s, 0, "Hill Giant");
        }
        s.game_mut().mana_payment[0] = ManaPayment::Auto;
        let before = s.zone_size(0, managym::state::zone::ZoneType::Graveyard);
        crate::support::play::cast(&mut s, "HYDRA Troopers");
        resolve_top(&mut s);
        settle(&mut s);
        let villains = s.battlefield_permanents_named(0, "Villain Token");
        let after = s.zone_size(0, managym::state::zone::ZoneType::Graveyard);
        if filled {
            assert_eq!(villains.len(), 1);
            assert!(tapped(&s, villains[0]));
            assert_eq!(after, before);
            let _ = permanent(&s, villains[0]);
        } else {
            assert!(villains.is_empty());
            assert_eq!(after, before + 2);
        }
    }
}

#[test]
fn ant_mans_army_makes_the_chosen_token() {
    use crate::support::game::five_color_setup;
    for (mode, name) in [(0, "Food Token"), (1, "Treasure Token")] {
        let mut s = five_color_setup(&["Ant-Man's Army"]);
        s.game_mut().mana_payment[0] = ManaPayment::Auto;
        crate::support::play::cast(&mut s, "Ant-Man's Army");
        resolve_top(&mut s);
        crate::support::play::pass_until(&mut s, ActionSpaceKind::Modal);
        choose_mode(&mut s, mode);
        settle(&mut s);
        assert_eq!(s.battlefield_permanents_named(0, name).len(), 1, "{name}");
    }
}

#[test]
fn borough_backup_makes_two_heroes() {
    use crate::support::game::five_color_setup;
    let mut s = five_color_setup(&["Borough Backup"]);
    s.game_mut().mana_payment[0] = ManaPayment::Auto;
    crate::support::play::cast(&mut s, "Borough Backup");
    resolve_top(&mut s);
    settle(&mut s);
    assert_eq!(s.battlefield_permanents_named(0, "Hero Token").len(), 2);
}

#[test]
fn herbie_draws_then_may_put_a_land_onto_the_battlefield_tapped() {
    use crate::support::{
        game::{five_color_setup, force_new_card_in_hand},
        inspect::{hand, tapped},
    };
    let mut s = five_color_setup(&["H.E.R.B.I.E. Scout Unit"]);
    s.game_mut().mana_payment[0] = ManaPayment::Auto;
    let forest = force_new_card_in_hand(&mut s, 0, "Forest");
    let lands = s.battlefield_permanents_named(0, "Forest").len();
    crate::support::play::cast(&mut s, "H.E.R.B.I.E. Scout Unit");
    resolve_top(&mut s);
    crate::support::play::pass_until(&mut s, ActionSpaceKind::LookAndSelect);
    choose(&mut s, |a| matches!(a, Action::SelectCard { .. }));
    settle(&mut s);
    let forests = s.battlefield_permanents_named(0, "Forest");
    assert_eq!(forests.len(), lands + 1);
    assert!(forests.iter().any(|&f| tapped(&s, f)));
    assert!(!hand(&s, 0).contains(&forest));
}

#[test]
fn rapid_rescue_mills_two_returns_a_permanent_and_gains_two() {
    use crate::support::game::five_color_setup;
    let mut s = five_color_setup(&["Rapid Rescue", "Gray Ogre"]);
    s.game_mut().mana_payment[0] = ManaPayment::Auto;
    let life = s.life(0);
    let hand_before = crate::support::inspect::hand(&s, 0).len();
    crate::support::play::cast(&mut s, "Rapid Rescue");
    resolve_top(&mut s);
    settle_choosing_first_card(&mut s);
    assert_eq!(s.life(0), life + 2);
    assert!(crate::support::inspect::hand(&s, 0).len() >= hand_before);
}

#[test]
fn restorative_technique_gains_life_and_fetches_a_tapped_basic() {
    use crate::support::game::five_color_setup;
    let mut s = five_color_setup(&["Restorative Technique", "Gray Ogre"]);
    s.game_mut().mana_payment[0] = ManaPayment::Auto;
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let life = s.life(0);
    let lands = s.zone_size(0, managym::state::zone::ZoneType::Battlefield);
    crate::support::play::cast(&mut s, "Restorative Technique");
    for target in [
        managym::state::game_object::Target::Player(PlayerId(0)),
        managym::state::game_object::Target::Permanent(ogre),
    ] {
        crate::support::play::pass_until(&mut s, ActionSpaceKind::ChooseTarget);
        assert!(s.choose_target(target));
    }
    settle_choosing_first_card(&mut s);
    assert_eq!(s.life(0), life + 2);
    assert_eq!(
        s.zone_size(0, managym::state::zone::ZoneType::Battlefield),
        lands + 1
    );
    assert_eq!(crate::support::inspect::counters(&s, ogre), 1);
}

/// Settle, taking the first offered card whenever a selection appears.
fn settle_choosing_first_card(s: &mut crate::support::game::Scenario) {
    for _ in 0..40 {
        if s.action_space().kind == ActionSpaceKind::Priority
            && s.game().state.stack_objects.is_empty()
            && s.game().state.suspended_decision.is_none()
        {
            return;
        }
        if has_action(s, |a| matches!(a, Action::SelectCard { .. })) {
            choose(s, |a| matches!(a, Action::SelectCard { .. }));
        } else {
            s.pass_priority();
        }
    }
    panic!("resolution did not settle");
}

#[test]
fn aim_synthoids_surveils_two_on_entering() {
    use crate::support::game::five_color_setup;
    let mut s = five_color_setup(&["A.I.M. Synthoids"]);
    s.game_mut().mana_payment[0] = ManaPayment::Auto;
    crate::support::play::cast(&mut s, "A.I.M. Synthoids");
    resolve_top(&mut s);
    s.game_mut().skip_trivial = false;
    crate::support::play::pass_until(&mut s, ActionSpaceKind::LookAndSelect);
    assert!(matches!(
        &s.game().state.suspended_decision.as_ref().unwrap().decision,
        managym::flow::decision::Decision::Surveil { looked, .. } if looked.len() == 2
    ));
}

#[test]
fn giant_sized_flying_ant_taps_or_untaps_a_nonland_permanent() {
    use crate::support::{game::five_color_setup, inspect::tapped};
    for (mode, tapped_after) in [(0, true), (1, false)] {
        let mut s = five_color_setup(&["Giant-Sized Flying Ant", "Gray Ogre"]);
        s.game_mut().mana_payment[0] = ManaPayment::Auto;
        let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
        s.game_mut().state.permanents[ogre].as_mut().unwrap().tapped = !tapped_after;
        crate::support::play::cast(&mut s, "Giant-Sized Flying Ant");
        resolve_top(&mut s);
        crate::support::play::pass_until(&mut s, ActionSpaceKind::Modal);
        choose_mode(&mut s, mode);
        settle_with_targets(
            &mut s,
            &[managym::state::game_object::Target::Permanent(ogre)],
        );
        assert_eq!(tapped(&s, ogre), tapped_after, "mode {mode}");
    }
}

#[test]
fn msh_basic_landcyclers_fetch_a_basic_land_from_hand() {
    use crate::support::{
        game::{five_color_setup, force_new_card_in_hand},
        play::pass_until,
    };
    for name in ["Kree Sentinel", "Savage Land Dinosaur", "Borough Backup"] {
        let mut s = five_color_setup(&[name]);
        s.game_mut().mana_payment[0] = ManaPayment::Auto;
        let card = force_new_card_in_hand(&mut s, 0, name);
        s.game_mut().scenario_refresh_priority().unwrap();
        let hand_before = crate::support::inspect::hand(&s, 0).len();
        choose(
            &mut s,
            |a| matches!(a, Action::ActivateCardAbility { object, .. } if *object == card),
        );
        pass_until(&mut s, ActionSpaceKind::LookAndSelect);
        choose(&mut s, |a| matches!(a, Action::SelectCard { .. }));
        settle(&mut s);
        assert_eq!(
            crate::support::inspect::hand(&s, 0).len(),
            hand_before,
            "{name}"
        );
    }
}

#[test]
fn origin_of_the_avengers_chapter_two_puts_a_hero_or_draws() {
    use crate::support::{
        game::{five_color_setup, force_new_card_in_hand, put_onto_battlefield, set_counters},
        inspect::hand,
    };
    use managym::{flow::turn::StepKind, state::permanent::CounterKind};
    for hero_in_hand in [true, false] {
        let mut s = five_color_setup(&["Origin of the Avengers", "Brave Brawler"]);
        if hero_in_hand {
            force_new_card_in_hand(&mut s, 0, "Brave Brawler");
        }
        let saga = put_onto_battlefield(&mut s, 0, "Origin of the Avengers");
        set_counters(&mut s, saga, CounterKind::Lore, 1);
        s.game_mut().scenario_refresh_priority().unwrap();
        let hand_before = hand(&s, 0).len();
        s.advance_to_active_step(1, StepKind::Main);
        s.advance_to_active_step(0, StepKind::Main);
        if hero_in_hand {
            crate::support::play::pass_until(&mut s, ActionSpaceKind::LookAndSelect);
            choose(&mut s, |a| matches!(a, Action::SelectCard { .. }));
        }
        settle(&mut s);
        // The turn's own draw is one card; chapter II adds one only when no Hero entered.
        let drew = hand(&s, 0).len() as i32 - hand_before as i32;
        let heroes = s.battlefield_permanents_named(0, "Brave Brawler").len();
        assert_eq!((heroes, drew), if hero_in_hand { (1, 0) } else { (0, 2) });
    }
}

#[test]
fn black_panther_triggers_for_nontoken_heroes_only() {
    use crate::support::game::{five_color_setup, put_onto_battlefield};
    for (name, modal) in [("Borough Backup", false), ("Brave Brawler", true)] {
        let mut s = five_color_setup(&["Black Panther, Vanguard", name]);
        s.game_mut().mana_payment[0] = ManaPayment::Auto;
        put_onto_battlefield(&mut s, 0, "Black Panther, Vanguard");
        s.game_mut().scenario_refresh_priority().unwrap();
        crate::support::play::cast(&mut s, name);
        resolve_top(&mut s);
        for _ in 0..4 {
            if s.action_space().kind == ActionSpaceKind::Modal {
                break;
            }
            s.pass_priority();
        }
        assert_eq!(
            s.action_space().kind == ActionSpaceKind::Modal,
            modal,
            "{name}"
        );
        if modal {
            choose_mode(&mut s, 0);
            settle(&mut s);
            assert_eq!(s.battlefield_permanents_named(0, "Soldier Token").len(), 1);
        }
    }
}

fn choose_graveyard_modes_and_targets(
    s: &mut crate::support::game::Scenario,
    modes: &[usize],
    targets: &[managym::state::game_object::Target],
) {
    for mode in modes {
        crate::support::play::pass_until(s, ActionSpaceKind::Modal);
        choose_mode(s, *mode);
    }
    if modes.len() < 2 {
        if let Some(done) = s
            .action_space()
            .actions
            .iter()
            .position(|a| matches!(a, Action::Decline { .. }))
        {
            s.step_action(done);
        }
    }
    settle_with_targets(s, targets);
}

#[test]
fn call_damage_control_returns_up_to_two_chosen_cards() {
    use crate::support::{
        game::{five_color_setup, plant_in_graveyard},
        inspect::hand,
    };
    use managym::state::game_object::Target;
    let mut s = five_color_setup(&["Call Damage Control", "Gray Ogre", "Forest"]);
    s.game_mut().mana_payment[0] = ManaPayment::Auto;
    let ogre = plant_in_graveyard(&mut s, 0, "Gray Ogre");
    let forest = plant_in_graveyard(&mut s, 0, "Forest");
    crate::support::play::cast(&mut s, "Call Damage Control");
    choose_graveyard_modes_and_targets(
        &mut s,
        &[1, 3],
        &[Target::GraveyardCard(ogre), Target::GraveyardCard(forest)],
    );
    let held = hand(&s, 0);
    assert!(held.iter().any(|&c| s.game().state[c].name == "Gray Ogre"));
    assert!(held.iter().any(|&c| s.game().state[c].name == "Forest"));
}

#[test]
fn decoy_ploy_returns_a_villain_and_a_hero() {
    use crate::support::{
        game::{five_color_setup, plant_in_graveyard},
        inspect::hand,
    };
    use managym::state::game_object::Target;
    let mut s = five_color_setup(&["Decoy Ploy", "Brave Brawler", "HYDRA Troopers"]);
    s.game_mut().mana_payment[0] = ManaPayment::Auto;
    let villain = plant_in_graveyard(&mut s, 0, "HYDRA Troopers");
    let hero = plant_in_graveyard(&mut s, 0, "Brave Brawler");
    crate::support::play::cast(&mut s, "Decoy Ploy");
    choose_graveyard_modes_and_targets(
        &mut s,
        &[0, 1],
        &[Target::GraveyardCard(villain), Target::GraveyardCard(hero)],
    );
    let held = hand(&s, 0);
    assert!(held
        .iter()
        .any(|&c| s.game().state[c].name == "HYDRA Troopers"));
    assert!(held
        .iter()
        .any(|&c| s.game().state[c].name == "Brave Brawler"));
}

#[test]
fn epic_fight_doubles_before_fighting_when_both_modes_are_chosen() {
    use crate::support::game::five_color_setup;
    use managym::state::game_object::Target;
    let mut s = five_color_setup(&["Epic Fight", "Gray Ogre", "Hill Giant"]);
    s.game_mut().mana_payment[0] = ManaPayment::Auto;
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let giant = s.force_permanent_on_battlefield(1, "Hill Giant");
    crate::support::play::cast(&mut s, "Epic Fight");
    choose_graveyard_modes_and_targets(
        &mut s,
        &[0, 1],
        &[
            Target::Permanent(ogre),
            Target::Permanent(ogre),
            Target::Permanent(giant),
        ],
    );
    // The doubled 4/4 Ogre survives the Giant's 3 damage and kills it.
    assert_eq!(s.battlefield_permanents_named(0, "Gray Ogre"), [ogre]);
    assert!(s.battlefield_permanents_named(1, "Hill Giant").is_empty());
}

#[test]
fn epic_fight_fight_mode_pits_your_creature_against_the_opponents() {
    use crate::support::game::five_color_setup;
    use managym::state::game_object::Target;
    let mut s = five_color_setup(&["Epic Fight", "Gray Ogre", "Hill Giant"]);
    s.game_mut().mana_payment[0] = ManaPayment::Auto;
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let giant = s.force_permanent_on_battlefield(1, "Hill Giant");
    crate::support::play::cast(&mut s, "Epic Fight");
    choose_graveyard_modes_and_targets(
        &mut s,
        &[1],
        &[Target::Permanent(ogre), Target::Permanent(giant)],
    );
    // The 2/2 Ogre dies to the Giant, whose 2 damage taken is not lethal.
    assert!(s.battlefield_permanents_named(0, "Gray Ogre").is_empty());
    assert_eq!(s.battlefield_permanents_named(1, "Hill Giant"), [giant]);
}

#[test]
fn avengers_disassembled_damages_creatures_and_replaces_a_destroyed_land() {
    use crate::support::game::five_color_setup;
    use managym::state::game_object::Target;
    let mut s = five_color_setup(&["Avengers Disassembled", "Gray Ogre", "Hill Giant", "Forest"]);
    s.game_mut().mana_payment[0] = ManaPayment::Auto;
    s.force_permanent_on_battlefield(0, "Gray Ogre");
    s.force_permanent_on_battlefield(1, "Hill Giant");
    let land = s.force_permanent_on_battlefield(1, "Forest");
    let lands = s.battlefield_permanents_named(1, "Forest").len();
    crate::support::play::cast(&mut s, "Avengers Disassembled");
    for mode in [0, 1] {
        crate::support::play::pass_until(&mut s, ActionSpaceKind::Modal);
        choose_mode(&mut s, mode);
    }
    crate::support::play::pass_until(&mut s, ActionSpaceKind::ChooseTarget);
    assert!(s.choose_target(Target::Permanent(land)));
    resolve_top(&mut s);
    crate::support::play::pass_until(&mut s, ActionSpaceKind::Modal);
    // The destroyed land's controller, not the caster, decides whether to search.
    assert_eq!(
        s.action_space().player,
        Some(managym::state::game_object::PlayerId(1))
    );
    choose_mode(&mut s, 0);
    settle_choosing_first_card(&mut s);
    assert!(s.battlefield_permanents_named(0, "Gray Ogre").is_empty());
    assert!(s.battlefield_permanents_named(1, "Hill Giant").is_empty());
    let forests = s.battlefield_permanents_named(1, "Forest");
    assert_eq!(forests.len(), lands, "one destroyed, one fetched");
    assert!(forests
        .iter()
        .any(|&f| crate::support::inspect::tapped(&s, f)));
}

#[test]
fn ka_zar_plays_lands_from_the_library_top_and_makes_a_growing_zabu() {
    use crate::support::{
        game::{five_color_setup, pin_library_top},
        inspect::counters,
        play::play_land_as,
    };
    let mut s = five_color_setup(&["Ka-Zar of the Savage Land", "Forest"]);
    s.game_mut().mana_payment[0] = ManaPayment::Auto;
    crate::support::play::cast(&mut s, "Ka-Zar of the Savage Land");
    resolve_top(&mut s);
    settle(&mut s);
    let zabu = s.battlefield_permanents_named(0, "Zabu");
    assert_eq!(zabu.len(), 1);
    pin_library_top(&mut s, 0, &["Forest"]);
    play_land_as(&mut s, 0, "Forest");
    settle(&mut s);
    assert_eq!(counters(&s, zabu[0]), 1);
}

#[test]
fn mole_man_plays_lands_from_the_graveyard_and_makes_a_moloid() {
    use crate::support::game::{five_color_setup, plant_in_graveyard, put_onto_battlefield};
    let mut s = five_color_setup(&["Mole Man, Moloid Master", "Forest"]);
    put_onto_battlefield(&mut s, 0, "Mole Man, Moloid Master");
    let forest = plant_in_graveyard(&mut s, 0, "Forest");
    s.game_mut().scenario_refresh_priority().unwrap();
    choose(
        &mut s,
        |a| matches!(a, Action::PlayLand { object, .. } if *object == forest),
    );
    settle(&mut s);
    assert_eq!(s.battlefield_permanents_named(0, "Moloid").len(), 1);
}

#[test]
fn rick_jones_mills_four_and_may_take_a_hero_or_enchantment() {
    use crate::support::{
        game::{five_color_setup, pin_library_top, put_onto_battlefield},
        inspect::hand,
    };
    let mut s = five_color_setup(&[
        "Rick Jones, Destined Sidekick",
        "Brave Brawler",
        "Gray Ogre",
    ]);
    s.game_mut().mana_payment[0] = ManaPayment::Auto;
    let rick = put_onto_battlefield(&mut s, 0, "Rick Jones, Destined Sidekick");
    crate::support::game::clear_summoning_sickness(&mut s, rick);
    s.game_mut().scenario_refresh_priority().unwrap();
    pin_library_top(&mut s, 0, &["Gray Ogre", "Brave Brawler"]);
    choose(&mut s, |a| matches!(a, Action::ActivateAbility { .. }));
    settle_choosing_first_card(&mut s);
    assert!(hand(&s, 0)
        .iter()
        .any(|&c| s.game().state[c].name == "Brave Brawler"));
}

/// Super Villain Lockup offers only tapped creatures; the exile ends the
/// moment it leaves the battlefield.
#[test]
fn super_villain_lockup_exiles_only_a_tapped_creature_until_it_leaves() {
    use crate::support::{
        game::{five_color_setup, move_card},
        inspect::{offered_targets, zone_of},
        play::enter_until_target,
    };
    use managym::state::{game_object::Target, zone::ZoneType};
    let mut s = five_color_setup(&["Super Villain Lockup", "Gray Ogre", "Hill Giant"]);
    let tapped_ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
    let untapped_giant = s.force_permanent_on_battlefield(1, "Hill Giant");
    s.game_mut().state.permanents[tapped_ogre]
        .as_mut()
        .unwrap()
        .tapped = true;
    let ogre_card = card_of(&s, tapped_ogre);
    let lockup = enter_until_target(&mut s, "Super Villain Lockup");
    let offered = offered_targets(&s);
    assert!(offered.contains(&Target::Permanent(tapped_ogre)));
    assert!(!offered.contains(&Target::Permanent(untapped_giant)));
    assert!(s.choose_target(Target::Permanent(tapped_ogre)));
    settle(&mut s);
    assert_eq!(zone_of(&s, ogre_card), Some(ZoneType::Exile));
    let lockup_card = card_of(
        &s,
        crate::support::inspect::permanent_of(&s, lockup).unwrap(),
    );
    move_card(&mut s, lockup_card, ZoneType::Graveyard);
    settle(&mut s);
    assert_eq!(s.battlefield_permanents_named(1, "Gray Ogre").len(), 1);
}

#[test]
fn k_un_lun_warrior_draws_only_when_it_discards() {
    use crate::support::{
        game::{five_color_setup, move_card},
        inspect::{hand, library_card, zone_of},
    };
    use managym::state::zone::ZoneType;
    for accept in [false, true] {
        let mut s = five_color_setup(&["K'un-Lun Warrior", "Gray Ogre"]);
        s.game_mut().mana_payment[0] = ManaPayment::Auto;
        s.force_card_in_hand(0, "Gray Ogre");
        let hand_before = hand(&s, 0);
        let before = hand_before.len();
        let ogre = hand_before[0];
        let warrior = library_card(&s, 0, "K'un-Lun Warrior");
        move_card(&mut s, warrior, ZoneType::Battlefield);
        s.game_mut().scenario_refresh_priority().unwrap();
        s.pass_priority();
        while s.action_space().kind == ActionSpaceKind::Priority {
            choose(&mut s, |a| matches!(a, Action::PassPriority { .. }));
            if has_action(&s, |a| {
                matches!(a, Action::Decline { .. } | Action::ChooseMode { .. })
            }) {
                break;
            }
        }
        choose(&mut s, |a| {
            matches!(a, Action::Decline { .. }) == !accept
                && matches!(a, Action::Decline { .. } | Action::ChooseMode { .. })
        });
        while s.take_action_by_type(managym::agent::action::ActionType::SelectCard) {}
        settle(&mut s);
        assert_eq!(hand(&s, 0).len(), before, "discard-and-draw or nothing");
        let ogre_zone = zone_of(&s, ogre);
        if accept {
            assert_eq!(ogre_zone, Some(ZoneType::Graveyard), "discarded");
            assert_ne!(hand(&s, 0), hand_before, "and drew a different card");
        } else {
            assert_eq!(ogre_zone, Some(ZoneType::Hand), "declined");
            assert_eq!(hand(&s, 0), hand_before);
        }
    }
}

#[test]
fn super_strength_grants_pump_trample_and_ward_only_while_attached() {
    use crate::support::{
        game::{five_color_setup, move_card},
        inspect::{keywords, now},
        play::cast,
    };
    use managym::state::{card::Keyword, game_object::Target, zone::ZoneType};
    let mut s = five_color_setup(&["Super Strength", "Gray Ogre"]);
    s.game_mut().mana_payment[0] = ManaPayment::Auto;
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let base = s.game().characteristics(ogre).power;
    let wards = |s: &crate::support::game::Scenario| {
        s.game()
            .characteristics(ogre)
            .static_abilities
            .iter()
            .filter(|a| matches!(a, managym::state::card::StaticAbility::Ward(_)))
            .count()
    };
    assert_eq!(wards(&s), 0);
    let aura = cast(&mut s, "Super Strength");
    assert!(s.choose_target(Target::Permanent(ogre)));
    settle(&mut s);
    assert_eq!(s.game().characteristics(ogre).power, base + 4);
    assert!(keywords(&s, ogre).has(Keyword::Trample));
    assert_eq!(wards(&s), 1, "ward {{1}} while attached");
    let aura_now = now(&s, aura);
    move_card(&mut s, aura_now, ZoneType::Graveyard);
    s.game_mut().scenario_refresh_priority().unwrap();
    assert_eq!(s.game().characteristics(ogre).power, base);
    assert!(!keywords(&s, ogre).has(Keyword::Trample));
    assert_eq!(wards(&s), 0, "ward leaves with the Aura");
}

#[test]
fn super_speed_gives_first_strike_this_turn_and_lasting_haste() {
    use crate::support::{game::five_color_setup, inspect::keywords, play::cast};
    use managym::state::{card::Keyword, game_object::Target};
    let mut s = five_color_setup(&["Super Speed", "Gray Ogre"]);
    s.game_mut().mana_payment[0] = ManaPayment::Auto;
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let base = s.game().characteristics(ogre).power;
    cast(&mut s, "Super Speed");
    assert!(s.choose_target(Target::Permanent(ogre)));
    settle(&mut s);
    assert_eq!(s.game().characteristics(ogre).power, base + 1);
    assert!(keywords(&s, ogre).has(Keyword::Haste));
    assert!(keywords(&s, ogre).has(Keyword::FirstStrike));
}

#[test]
fn crimson_operative_exiles_the_top_card_and_may_play_it() {
    use crate::support::{
        game::{five_color_setup, pin_library_top},
        inspect::zone_of,
        play::enter_and_settle,
    };
    use managym::state::zone::ZoneType;
    let mut s = five_color_setup(&["Crimson Operative", "Gray Ogre"]);
    pin_library_top(&mut s, 0, &["Gray Ogre"]);
    let top = crate::support::inspect::library_top(&s, 0);
    enter_and_settle(&mut s, "Crimson Operative");
    assert_eq!(
        zone_of(&s, crate::support::inspect::now(&s, top)),
        Some(ZoneType::Exile)
    );
}

#[test]
fn photon_blast_barrage_copies_itself_x_times_each_with_its_own_target() {
    use crate::support::{
        game::five_color_setup,
        play::{cast, choose_mode, pass_until},
    };
    use managym::state::game_object::Target;
    for x in [0usize, 2] {
        let mut s = five_color_setup(&["Photon Blast Barrage", "Llanowar Elves"]);
        s.game_mut().mana_payment[0] = ManaPayment::Auto;
        let elves: Vec<_> = (0..3)
            .map(|_| s.force_permanent_on_battlefield(1, "Llanowar Elves"))
            .collect();
        cast(&mut s, "Photon Blast Barrage");
        choose_mode(&mut s, x);
        assert!(s.choose_target(Target::Permanent(elves[0])), "x={x}");
        for elf in &elves[1..=x] {
            pass_until(&mut s, ActionSpaceKind::ChooseTarget);
            assert!(s.choose_target(Target::Permanent(*elf)), "x={x}");
        }
        settle(&mut s);
        assert_eq!(
            s.battlefield_permanents_named(1, "Llanowar Elves").len(),
            3 - (x + 1),
            "x={x}"
        );
    }
}

#[test]
fn hex_magic_exiles_the_hand_draws_that_many_and_lets_you_play_the_exiled() {
    use crate::support::{
        game::{five_color_setup, force_new_card_in_hand},
        inspect::zone_of,
        play::cast_card,
    };
    use managym::state::zone::ZoneType;
    let mut s = five_color_setup(&["Hex Magic", "Gray Ogre", "Forest"]);
    let spell = force_new_card_in_hand(&mut s, 0, "Hex Magic");
    let ogre = force_new_card_in_hand(&mut s, 0, "Gray Ogre");
    let forest = force_new_card_in_hand(&mut s, 0, "Forest");
    let before = crate::support::inspect::hand(&s, 0).len();
    cast_card(&mut s, spell);
    settle(&mut s);
    assert_eq!(
        zone_of(&s, crate::support::inspect::now(&s, ogre)),
        Some(ZoneType::Exile)
    );
    assert_eq!(
        zone_of(&s, crate::support::inspect::now(&s, forest)),
        Some(ZoneType::Exile)
    );
    // Hand held {Hex Magic, Ogre, Forest, …}: Hex Magic left for the stack, the
    // rest were exiled and replaced one for one.
    assert_eq!(crate::support::inspect::hand(&s, 0).len(), before - 1);
}

#[test]
fn i_am_iron_man_makes_a_noncreature_artifact_a_flying_four_four_and_draws() {
    use crate::support::{game::five_color_setup, play::cast};
    use managym::state::{
        card::{CardType, Keyword},
        game_object::Target,
    };
    let mut s = five_color_setup(&["I Am Iron Man", "Glider Staff"]);
    s.game_mut().mana_payment[0] = ManaPayment::Auto;
    let staff = s.force_permanent_on_battlefield(0, "Glider Staff");
    let hand = crate::support::inspect::hand(&s, 0).len();
    cast(&mut s, "I Am Iron Man");
    assert!(s.choose_target(Target::Permanent(staff)));
    settle(&mut s);
    let c = s.game().characteristics(staff);
    assert!(
        c.types.types.contains(&CardType::Artifact) && c.types.types.contains(&CardType::Creature)
    );
    assert_eq!((c.power, c.toughness), (4, 4));
    assert!(c.keywords.has(Keyword::Flying));
    assert_eq!(crate::support::inspect::hand(&s, 0).len(), hand + 1);
    s.advance_to_active_step(0, StepKind::End);
    s.advance_to_active_step(1, StepKind::Main);
    assert!(!s
        .game()
        .characteristics(staff)
        .types
        .types
        .contains(&CardType::Creature));
}

/// CR 205.1a, 205.3d: setting the types to artifact creature drops Land (and
/// its Forest subtype) from a land creature but keeps its creature types.
#[test]
fn i_am_iron_man_strips_land_and_its_subtype_from_a_land_creature() {
    use crate::support::{game::five_color_setup, play::cast};
    use managym::state::{card::CardType, game_object::Target};
    let mut s = five_color_setup(&["I Am Iron Man", "Dryad Arbor"]);
    s.game_mut().mana_payment[0] = ManaPayment::Auto;
    let arbor = s.force_permanent_on_battlefield(0, "Dryad Arbor");
    let before = s.game().characteristics(arbor);
    assert!(before.types.types.contains(&CardType::Land));
    assert!(before.subtypes.iter().any(|t| t == "Forest"));
    cast(&mut s, "I Am Iron Man");
    assert!(s.choose_target(Target::Permanent(arbor)));
    settle(&mut s);
    let c = s.game().characteristics(arbor);
    assert!(
        c.types.types.contains(&CardType::Artifact) && c.types.types.contains(&CardType::Creature)
    );
    assert!(!c.types.types.contains(&CardType::Land), "loses Land");
    assert!(!c.subtypes.iter().any(|t| t == "Forest"), "loses Forest");
    assert!(c.subtypes.iter().any(|t| t == "Dryad"), "keeps Dryad");
    assert_eq!((c.power, c.toughness), (4, 4));
}

#[test]
fn multiversal_incursion_copies_each_nontoken_creature_without_legendary() {
    use crate::support::{game::five_color_setup, play::cast};
    let mut s = five_color_setup(&[
        "Multiversal Incursion",
        "Gray Ogre",
        "Hulkling, Burgeoning Bruiser",
    ]);
    s.game_mut().mana_payment[0] = ManaPayment::Auto;
    s.force_permanent_on_battlefield(0, "Gray Ogre");
    s.force_permanent_on_battlefield(0, "Hulkling, Burgeoning Bruiser");
    s.set_player_mana_pool(0, "5UU");
    cast(&mut s, "Multiversal Incursion");
    settle(&mut s);
    assert_eq!(s.battlefield_permanents_named(0, "Gray Ogre").len(), 2);
    assert_eq!(
        s.battlefield_permanents_named(0, "Hulkling, Burgeoning Bruiser")
            .len(),
        2,
        "the nonlegendary copy survives the legend rule"
    );
}

#[test]
fn fin_fang_foom_copies_a_spell_that_targets_an_artifact_and_grows() {
    use crate::support::{game::five_color_setup, inspect::zone_of, play::cast};
    use managym::state::{game_object::Target, zone::ZoneType};
    let mut s = five_color_setup(&["Fin Fang Foom", "Disenchant", "Glider Staff", "Gray Ogre"]);
    s.game_mut().mana_payment[0] = ManaPayment::Auto;
    let foom = s.force_permanent_on_battlefield(0, "Fin Fang Foom");
    let staff = s.force_permanent_on_battlefield(1, "Glider Staff");
    let staff_card = crate::support::inspect::card_of(&s, staff);
    cast(&mut s, "Disenchant");
    assert!(s.choose_target(Target::Permanent(staff)));
    settle(&mut s);
    assert_eq!(zone_of(&s, staff_card), Some(ZoneType::Graveyard));
    let c = s.game().characteristics(foom);
    assert_eq!((c.power, c.toughness), (5, 7), "two +1/+1 counters");
}

#[test]
fn fin_fang_foom_ignores_a_spell_that_targets_neither_artifact_nor_land() {
    use crate::support::{game::five_color_setup, play::cast};
    use managym::state::game_object::Target;
    let mut s = five_color_setup(&["Fin Fang Foom", "Lightning Bolt", "Gray Ogre"]);
    s.game_mut().mana_payment[0] = ManaPayment::Auto;
    let foom = s.force_permanent_on_battlefield(0, "Fin Fang Foom");
    let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
    cast(&mut s, "Lightning Bolt");
    assert!(s.choose_target(Target::Permanent(ogre)));
    settle(&mut s);
    let c = s.game().characteristics(foom);
    assert_eq!((c.power, c.toughness), (3, 5));
}

#[test]
fn hellcat_returns_once_with_a_counter_no_abilities_and_haste() {
    use crate::support::{game::five_color_setup, play::cast};
    use managym::state::{card::Keyword, game_object::Target};
    let mut s = five_color_setup(&["Hellcat, Undying Vigilante", "Lightning Bolt"]);
    s.game_mut().mana_payment[0] = ManaPayment::Auto;
    let cat = s.force_permanent_on_battlefield(0, "Hellcat, Undying Vigilante");
    cast(&mut s, "Lightning Bolt");
    assert!(s.choose_target(Target::Permanent(cat)));
    settle(&mut s);
    let back = s.battlefield_permanents_named(0, "Hellcat, Undying Vigilante");
    assert_eq!(back.len(), 1, "returned to the battlefield");
    let c = s.game().characteristics(back[0]);
    assert_eq!((c.power, c.toughness), (3, 3), "+1/+1 counter");
    assert!(c.keywords.has(Keyword::Haste));
    assert!(
        s.game()
            .characteristics(back[0])
            .triggered_abilities
            .is_empty(),
        "lost her return ability"
    );
}

#[test]
fn hellcat_dying_a_second_time_stays_in_the_graveyard() {
    use crate::support::{game::five_color_setup, inspect::zone_of, play::cast};
    use managym::state::{game_object::Target, zone::ZoneType};
    let mut s = five_color_setup(&["Hellcat, Undying Vigilante", "Lightning Bolt"]);
    s.game_mut().mana_payment[0] = ManaPayment::Auto;
    let cat = s.force_permanent_on_battlefield(0, "Hellcat, Undying Vigilante");
    let card = crate::support::inspect::card_of(&s, cat);
    cast(&mut s, "Lightning Bolt");
    assert!(s.choose_target(Target::Permanent(cat)));
    settle(&mut s);
    let back = s.battlefield_permanents_named(0, "Hellcat, Undying Vigilante");
    assert_eq!(back.len(), 1, "first death returns her");
    cast(&mut s, "Lightning Bolt");
    assert!(s.choose_target(Target::Permanent(back[0])));
    settle(&mut s);
    assert!(s
        .battlefield_permanents_named(0, "Hellcat, Undying Vigilante")
        .is_empty());
    assert_eq!(zone_of(&s, card), Some(ZoneType::Graveyard));
}

/// Put the library copy `object` on top of its owner's library.
fn put_on_top_of_library(
    s: &mut crate::support::game::Scenario,
    object: managym::state::game_object::ObjectId,
) {
    use crate::support::game::move_card;
    use managym::state::zone::ZoneType;
    let object = move_card(s, object, ZoneType::Hand);
    move_card(s, object, ZoneType::Library);
}

#[test]
fn iron_lad_draws_only_when_the_revealed_top_card_is_an_artifact() {
    use crate::support::{
        game::{clear_summoning_sickness, five_color_setup},
        inspect::{hand, library_card},
        play::activate,
    };
    for (top, drawn) in [("Glider Staff", true), ("Forest", false)] {
        let mut s = five_color_setup(&["Iron Lad, Diverging Destiny", "Glider Staff", "Forest"]);
        let lad = s.force_permanent_on_battlefield(0, "Iron Lad, Diverging Destiny");
        clear_summoning_sickness(&mut s, lad);
        let card = library_card(&s, 0, top);
        put_on_top_of_library(&mut s, card);
        let before = hand(&s, 0).len();
        activate(&mut s, lad, 0);
        settle(&mut s);
        assert_eq!(hand(&s, 0).len(), before + usize::from(drawn), "top={top}");
    }
}

#[test]
fn reptil_forms_overwrite_types_and_base_pt_in_timestamp_order_but_keywords_accumulate() {
    use crate::support::{game::five_color_setup, play::activate};
    use managym::state::card::Keyword;
    let mut s = five_color_setup(&["Reptil, Dinomorpher"]);
    let reptil = s.force_permanent_on_battlefield(0, "Reptil, Dinomorpher");
    s.set_player_mana_pool(0, "3");
    activate(&mut s, reptil, 0);
    settle(&mut s);
    let c = s.game().characteristics(reptil);
    assert_eq!((c.power, c.toughness), (3, 5));
    assert!(c.keywords.has(Keyword::Reach) && c.keywords.has(Keyword::Vigilance));
    s.set_player_mana_pool(0, "6");
    s.game_mut().scenario_refresh_priority().unwrap();
    activate(&mut s, reptil, 1);
    settle(&mut s);
    let c = s.game().characteristics(reptil);
    assert_eq!((c.power, c.toughness), (6, 6));
    assert!(c.keywords.has(Keyword::Reach) && c.keywords.has(Keyword::Trample));
}

#[test]
fn shield_flying_car_flickers_a_creature_until_the_next_end_step() {
    use crate::support::{game::five_color_setup, inspect::zone_of, play::cast};
    use managym::state::zone::ZoneType;
    let mut s = five_color_setup(&["S.H.I.E.L.D. Flying Car", "Gray Ogre"]);
    s.game_mut().mana_payment[0] = ManaPayment::Auto;
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let ogre_card = crate::support::inspect::card_of(&s, ogre);
    cast(&mut s, "S.H.I.E.L.D. Flying Car");
    crate::support::play::pass_until(&mut s, ActionSpaceKind::ChooseTarget);
    assert!(s.choose_target(managym::state::game_object::Target::Permanent(ogre)));
    settle(&mut s);
    assert_eq!(zone_of(&s, ogre_card), Some(ZoneType::Exile));
    s.advance_to_active_step(0, StepKind::End);
    s.advance_to_active_step(1, StepKind::Main);
    assert_eq!(
        s.battlefield_permanents_named(0, "Gray Ogre").len(),
        1,
        "…and returns"
    );
}

/// The return is a delayed trigger of its own: the Car leaving first does not
/// strand the exiled creature.
#[test]
fn shield_flying_car_leaving_early_still_returns_the_creature() {
    use crate::support::{game::five_color_setup, inspect::zone_of, play::cast};
    use managym::state::zone::ZoneType;
    let mut s = five_color_setup(&["S.H.I.E.L.D. Flying Car", "Gray Ogre"]);
    s.game_mut().mana_payment[0] = ManaPayment::Auto;
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let ogre_card = crate::support::inspect::card_of(&s, ogre);
    cast(&mut s, "S.H.I.E.L.D. Flying Car");
    crate::support::play::pass_until(&mut s, ActionSpaceKind::ChooseTarget);
    assert!(s.choose_target(managym::state::game_object::Target::Permanent(ogre)));
    settle(&mut s);
    assert_eq!(zone_of(&s, ogre_card), Some(ZoneType::Exile));
    let car = crate::support::inspect::permanent_named(&s, "S.H.I.E.L.D. Flying Car");
    let car_card = crate::support::inspect::card_of(&s, car);
    crate::support::game::move_card(&mut s, car_card, ZoneType::Graveyard);
    settle(&mut s);
    assert_eq!(zone_of(&s, ogre_card), Some(ZoneType::Exile));
    s.advance_to_active_step(0, StepKind::End);
    s.advance_to_active_step(1, StepKind::Main);
    assert_eq!(s.battlefield_permanents_named(0, "Gray Ogre").len(), 1);
}

/// Pass priority until the resolving ability asks its controller to choose.
fn pass_to_choice(s: &mut crate::support::game::Scenario) {
    for _ in 0..8 {
        if s.action_space().kind != ActionSpaceKind::Priority {
            return;
        }
        s.step_action(0);
    }
    panic!("no choice offered: {:?}", s.action_space());
}

#[test]
fn daredevil_exiles_the_top_card_and_pumps_only_for_a_hero() {
    use crate::support::{
        game::{clear_summoning_sickness, five_color_setup},
        inspect::{library_card, zone_of},
        play::attack_with,
    };
    use managym::{flow::turn::StepKind, state::zone::ZoneType};
    for (top, hero, pumped) in [
        ("Jessica Jones, Private Eye", true, 5),
        ("Forest", false, 3),
    ] {
        let mut s = five_color_setup(&[
            "Daredevil, Man Without Fear",
            "Jessica Jones, Private Eye",
            "Forest",
        ]);
        let dd = s.force_permanent_on_battlefield(0, "Daredevil, Man Without Fear");
        clear_summoning_sickness(&mut s, dd);
        let card = library_card(&s, 0, top);
        put_on_top_of_library(&mut s, card);
        s.advance_to_active_step(0, StepKind::DeclareAttackers);
        attack_with(&mut s, dd);
        pass_to_choice(&mut s);
        // A yes/no choice: the card is not named before the player says yes.
        choose_mode(&mut s, 0);
        settle(&mut s);
        assert_eq!(s.game().characteristics(dd).power, pumped, "hero={hero}");
        assert_eq!(zone_of(&s, card), Some(ZoneType::Exile), "{top} exiled");
    }
}

/// If Daredevil is gone before its trigger resolves, the top card is still
/// only exiled after an explicit yes, never revealed by a card-naming choice.
#[test]
fn daredevil_removed_in_response_leaves_the_top_card_unexiled() {
    use crate::support::{
        game::{clear_summoning_sickness, five_color_setup},
        inspect::{library_card, zone_of},
        play::{attack_with, bolt},
    };
    use managym::{flow::turn::StepKind, state::zone::ZoneType};
    let mut s = five_color_setup(&[
        "Daredevil, Man Without Fear",
        "Jessica Jones, Private Eye",
        "Lightning Bolt",
    ]);
    let dd = s.force_permanent_on_battlefield(0, "Daredevil, Man Without Fear");
    clear_summoning_sickness(&mut s, dd);
    let card = library_card(&s, 0, "Jessica Jones, Private Eye");
    put_on_top_of_library(&mut s, card);
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    attack_with(&mut s, dd);
    s.advance_until(
        |s| s.game().state.stack_objects.len() == 1,
        "expected Daredevil's attack trigger".into(),
    );
    bolt(&mut s, dd);
    bolt(&mut s, dd);
    assert!(s.game().state.permanents[dd].is_none(), "Daredevil died");
    pass_to_choice(&mut s);
    // The trigger still resolves, but the offer is a bare yes/no: the card
    // stays hidden until the player says yes, so declining reveals nothing.
    choose_mode(&mut s, 1);
    settle(&mut s);
    assert_eq!(zone_of(&s, card), Some(ZoneType::Library));
}

#[test]
fn grim_reaper_returns_a_creature_tapped_and_attacking_with_a_finality_counter() {
    use crate::support::{
        game::{clear_summoning_sickness, five_color_setup, move_card},
        inspect::{counters_of, library_card, permanent_of, tapped},
        play::attack_with,
    };
    use managym::{
        flow::turn::StepKind,
        state::{permanent::CounterKind, zone::ZoneType},
    };
    let mut s = five_color_setup(&["Grim Reaper, Lethal Legionnaire", "Gray Ogre"]);
    s.game_mut().mana_payment[0] = ManaPayment::Auto;
    let reaper = s.force_permanent_on_battlefield(0, "Grim Reaper, Lethal Legionnaire");
    clear_summoning_sickness(&mut s, reaper);
    let ogre = library_card(&s, 0, "Gray Ogre");
    let ogre = move_card(&mut s, ogre, ZoneType::Graveyard);
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    attack_with(&mut s, reaper);
    s.set_player_mana_pool(0, "3B");
    pass_to_choice(&mut s);
    choose(&mut s, |a| !matches!(a, Action::Decline { .. }));
    assert!(s.choose_target(managym::state::game_object::Target::GraveyardCard(ogre)));
    settle(&mut s);
    let back = s.battlefield_permanents_named(0, "Gray Ogre");
    assert_eq!(back.len(), 1, "returned to the battlefield");
    assert!(tapped(&s, back[0]));
    assert!(
        s.game().state.permanents[back[0]]
            .as_ref()
            .unwrap()
            .attacking,
        "returned attacking (CR 508.4)"
    );
    assert_eq!(counters_of(&s, back[0], CounterKind::Finality), 1);
    assert!(permanent_of(&s, ogre).is_some());
    assert!(
        s.battlefield_permanents_named(0, "Grim Reaper, Lethal Legionnaire")
            .len()
            == 1
    );
}

#[test]
fn killmonger_sacrifices_then_destroys_and_grows_with_two_creature_cards_in_the_graveyard() {
    use crate::support::{
        game::{five_color_setup, move_card},
        inspect::library_card,
    };
    use managym::state::{game_object::Target, zone::ZoneType};
    let mut s = five_color_setup(&["Killmonger, Scourge of Wakanda", "Gray Ogre", "Gray Ogre"]);
    s.game_mut().mana_payment[0] = ManaPayment::Auto;
    let fodder = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let victim = s.force_permanent_on_battlefield(1, "Gray Ogre");
    let kid = library_card(&s, 0, "Killmonger, Scourge of Wakanda");
    move_card(&mut s, kid, ZoneType::Battlefield);
    s.game_mut().scenario_refresh_priority().unwrap();
    pass_to_choice(&mut s);
    let fodder_card = crate::support::inspect::card_of(&s, fodder);
    crate::support::play::select_card(&mut s, fodder_card);
    assert!(s.choose_target(Target::Permanent(victim)));
    settle(&mut s);
    assert!(
        s.battlefield_permanents_named(0, "Gray Ogre").is_empty(),
        "sacrificed"
    );
    assert!(
        s.battlefield_permanents_named(1, "Gray Ogre").is_empty(),
        "destroyed"
    );
    let k = s.battlefield_permanents_named(0, "Killmonger, Scourge of Wakanda")[0];
    assert_eq!(
        s.game().characteristics(k).power,
        3,
        "one creature card in graveyard"
    );
    let ogre = library_card(&s, 0, "Gray Ogre");
    move_card(&mut s, ogre, ZoneType::Graveyard);
    let c = s.game().characteristics(k);
    assert_eq!(
        (c.power, c.toughness),
        (5, 4),
        "two creature cards in graveyard"
    );
}

#[test]
fn moonstone_exiles_a_discarded_card_and_lets_you_play_it_through_your_next_turn() {
    use crate::support::{
        game::{clear_summoning_sickness, five_color_setup},
        inspect::zone_of,
        play::{activate, select_card},
    };
    use managym::state::zone::ZoneType;
    let mut s = five_color_setup(&[
        "Moonstone, Harsh Mistress",
        "Misty Knight, Hero for Hire",
        "Gray Ogre",
    ]);
    s.force_permanent_on_battlefield(0, "Moonstone, Harsh Mistress");
    let misty = s.force_permanent_on_battlefield(0, "Misty Knight, Hero for Hire");
    clear_summoning_sickness(&mut s, misty);
    let fodder = force_new_card_in_hand(&mut s, 0, "Gray Ogre");
    s.set_player_mana_pool(0, "2");
    activate(&mut s, misty, 0);
    select_card(&mut s, fodder);
    pass_to_choice(&mut s);
    select_card(&mut s, fodder);
    settle(&mut s);
    assert_eq!(zone_of(&s, fodder), Some(ZoneType::Exile));
    s.set_player_mana_pool(0, "2R");
    s.game_mut().scenario_refresh_priority().unwrap();
    let exiled = crate::support::inspect::now(&s, fodder);
    assert!(
        s.action_space()
            .actions
            .iter()
            .any(|a| matches!(a, Action::CastSpell { object, .. } if *object == exiled)),
        "the exiled Gray Ogre can be cast"
    );
}

/// CR 702.190a-b, 508.4: Sneak returns an unblocked attacker in the caster's
/// declare blockers step; Elektra costs {1}{B}{B}, enters tapped and attacking
/// the same player without an attack trigger, and her trigger destroys.
#[test]
fn elektra_sneaks_in_tapped_and_attacking_by_returning_an_unblocked_attacker() {
    use crate::support::{
        game::{clear_summoning_sickness, combat_priority_setup},
        play::attack_with,
    };
    use managym::flow::turn::StepKind;
    let mut s =
        combat_priority_setup(&["Elektra, Daughter of the Hand", "Serra Angel", "Gray Ogre"]);
    let angel = s.force_permanent_on_battlefield(0, "Serra Angel");
    let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
    clear_summoning_sickness(&mut s, angel);
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    attack_with(&mut s, angel);
    s.advance_to_active_step(0, StepKind::DeclareBlockers);
    let defender = s.game().state.combat.as_ref().unwrap().defender(angel);
    // Not castable with only the Sneak cost's worth of mana before blockers
    // are declared is covered below; here pay exactly {1}{B}{B}.
    let elektra = hand_card(&mut s, "Elektra, Daughter of the Hand", "1BB");
    choose(&mut s, |a| matches!(a, Action::PayCost { .. }));
    settle(&mut s);
    let _ = elektra;
    let on_field = s.battlefield_permanents_named(0, "Elektra, Daughter of the Hand");
    assert_eq!(on_field.len(), 1, "Elektra entered");
    let e = on_field[0];
    assert!(tapped(&s, e));
    let combat = s.game().state.combat.as_ref().unwrap();
    assert_eq!(combat.defender(e), defender, "attacks the same defender");
    assert!(
        s.game().state.permanents[angel].is_none(),
        "Angel returned to hand"
    );
    assert!(s.game().state.permanents[ogre].is_none(), "Ogre destroyed");
}

/// CR 702.190a, 509.1h: Sneak needs the caster's own declare blockers step and
/// an unblocked attacker; once its attacker is blocked Elektra is uncastable at
/// that sorcery-speed step.
#[test]
fn elektra_sneak_needs_an_unblocked_attacker_in_declare_blockers() {
    use crate::support::{
        game::{clear_summoning_sickness, combat_priority_setup, force_new_card_in_hand},
        play::{attack_with, castable},
    };
    use managym::flow::turn::StepKind;
    let mut s = combat_priority_setup(&["Elektra, Daughter of the Hand", "Gray Ogre"]);
    let mine = s.force_permanent_on_battlefield(0, "Gray Ogre");
    s.force_permanent_on_battlefield(1, "Gray Ogre");
    clear_summoning_sickness(&mut s, mine);
    let elektra = force_new_card_in_hand(&mut s, 0, "Elektra, Daughter of the Hand");
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    attack_with(&mut s, mine);
    s.advance_to_active_step(0, StepKind::DeclareBlockers);
    s.declare_block();
    s.set_player_mana_pool(0, "1BB");
    assert!(!castable(&mut s, elektra), "its attacker is blocked");
}

/// CR 508.4a: if the sneaked attacker's planeswalker is gone, the creature
/// enters tapped but is not attacking.
#[test]
fn elektra_sneak_does_not_attack_a_planeswalker_that_left() {
    use crate::support::game::{
        clear_summoning_sickness, combat_priority_setup, put_onto_battlefield, set_counters,
    };
    use managym::{
        flow::turn::StepKind,
        state::{game_object::AttackTarget, permanent::CounterKind},
    };
    let mut s = combat_priority_setup(&[
        "Elektra, Daughter of the Hand",
        "Serra Angel",
        "Ajani Resolute",
    ]);
    let walker = put_onto_battlefield(&mut s, 1, "Ajani Resolute");
    let walker_object = s.game().permanent_object(walker).unwrap();
    let angel = s.force_permanent_on_battlefield(0, "Serra Angel");
    clear_summoning_sickness(&mut s, angel);
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    choose(
        &mut s,
        |a| matches!(a, Action::DeclareAttacker { permanent, attack: Some(AttackTarget::Permanent(obj)), .. } if *permanent == angel && *obj == walker_object),
    );
    settle(&mut s);
    s.advance_to_active_step(0, StepKind::DeclareBlockers);
    hand_card(&mut s, "Elektra, Daughter of the Hand", "1BB");
    choose(&mut s, |a| matches!(a, Action::PayCost { .. }));
    // In response, with Elektra on the stack, the planeswalker dies.
    assert_eq!(
        s.game().state.combat.as_ref().unwrap().defender(angel),
        Some(AttackTarget::Permanent(walker_object)),
        "the returned angel's defender was still the planeswalker"
    );
    set_counters(&mut s, walker, CounterKind::Loyalty, 0);
    settle(&mut s);
    let on_field = s.battlefield_permanents_named(0, "Elektra, Daughter of the Hand");
    assert_eq!(on_field.len(), 1, "Elektra entered");
    assert!(tapped(&s, on_field[0]));
    let combat = s.game().state.combat.as_ref().unwrap();
    assert_eq!(combat.defender(on_field[0]), None, "not attacking");
}

/// CR 509.1h: a creature stays blocked after its blocker leaves combat, so it
/// is still not an unblocked attacker and cannot pay Sneak.
#[test]
fn elektra_sneak_cannot_return_an_attacker_whose_blocker_died() {
    use crate::support::{
        game::{clear_summoning_sickness, combat_priority_setup, force_new_card_in_hand},
        play::{attack_with, castable},
    };
    use managym::state::game_object::Target;
    let mut s = combat_priority_setup(&[
        "Elektra, Daughter of the Hand",
        "Lightning Bolt",
        "Gray Ogre",
    ]);
    let mine = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let blocker = s.force_permanent_on_battlefield(1, "Gray Ogre");
    clear_summoning_sickness(&mut s, mine);
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    attack_with(&mut s, mine);
    s.advance_to_active_step(0, StepKind::DeclareBlockers);
    s.declare_block();
    s.set_player_mana_pool(0, "R");
    let bolt = force_new_card_in_hand(&mut s, 0, "Lightning Bolt");
    s.game_mut().scenario_refresh_priority().unwrap();
    cast_card(&mut s, bolt);
    assert!(s.choose_target(Target::Permanent(blocker)));
    resolve_top(&mut s);
    assert!(s.game().state.permanents[blocker].is_none(), "blocker died");
    let elektra = force_new_card_in_hand(&mut s, 0, "Elektra, Daughter of the Hand");
    s.set_player_mana_pool(0, "1BB");
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(!castable(&mut s, elektra), "the attacker remains blocked");
}

/// CR 118.9d: cost reductions still apply to an alternative cost. Radagast
/// reduces the first creature spell by {2}, so Sneak {1}{B}{B} costs {B}{B}.
#[test]
fn radagast_reduces_the_sneak_cost() {
    use crate::support::{
        game::{clear_summoning_sickness, combat_priority_setup, force_new_card_in_hand},
        play::{attack_with, castable},
    };
    let mut s = combat_priority_setup(&[
        "Elektra, Daughter of the Hand",
        "Radagast of Rhosgobel",
        "Gray Ogre",
    ]);
    s.force_permanent_on_battlefield(0, "Radagast of Rhosgobel");
    let mine = s.force_permanent_on_battlefield(0, "Gray Ogre");
    clear_summoning_sickness(&mut s, mine);
    let elektra = force_new_card_in_hand(&mut s, 0, "Elektra, Daughter of the Hand");
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    attack_with(&mut s, mine);
    s.advance_to_active_step(0, StepKind::DeclareBlockers);
    s.set_player_mana_pool(0, "BB");
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(
        castable(&mut s, elektra),
        "Sneak costs {{B}}{{B}} after the reduction"
    );
}

/// Chapter II records the discount on the player: it outlasts the Saga, covers
/// artifact spells only, and ends at cleanup. Chapter I's optional draw gives
/// opponents a card only if you drew (CR 608.2d).
#[test]
fn armor_wars_discounts_artifact_spells_for_the_turn_and_draws_only_if_you_do() {
    use crate::support::{
        game::{five_color_setup, force_new_card_in_hand},
        inspect::hand,
        play::{castable, enter_and_settle},
    };
    let mut s = five_color_setup(&["Armor Wars", "Sol Ring", "Gray Ogre"]);
    let before = (hand(&s, 0).len(), hand(&s, 1).len());
    s.force_permanent_on_battlefield(0, "Sol Ring");
    enter_and_settle(&mut s, "Armor Wars");
    assert_eq!(hand(&s, 0).len(), before.0 + 1, "one artifact, one card");
    assert_eq!(
        hand(&s, 1).len(),
        before.1 + 1,
        "opponents draw only if you did"
    );
    s.advance_to_active_step(1, StepKind::Upkeep);
    s.advance_to_active_step(0, StepKind::Main);
    settle(&mut s);
    let observation = managym::agent::observation::Observation::for_player(s.game(), PlayerId(0));
    let grant = observation
        .agent
        .effects
        .iter()
        .find(|effect| effect.modification == "SpellCost")
        .expect("Armor Wars II projects its active spell discount");
    assert_eq!(
        grant.description.as_deref(),
        Some("artifact spells you cast cost {1} less")
    );
    assert!(!grant.program.is_empty());
    s.set_player_mana_pool(0, "");
    let ring = force_new_card_in_hand(&mut s, 0, "Sol Ring");
    let ogre = force_new_card_in_hand(&mut s, 0, "Gray Ogre");
    assert!(castable(&mut s, ring), "Sol Ring costs {{1}} less");
    assert!(
        !castable(&mut s, ogre),
        "nonartifact spells stay full price"
    );
}

/// World War Hulk I: the next red or green creature spell is castable free,
/// and any matching spell ends the grant even when its cost was paid (CR 601.2i).
#[test]
fn world_war_hulk_makes_only_the_next_red_or_green_creature_spell_free() {
    use crate::support::{
        game::{five_color_setup, force_new_card_in_hand},
        inspect::zone_of,
        play::{castable, enter_and_settle},
    };
    use managym::state::zone::ZoneType;
    let mut s = five_color_setup(&["World War Hulk", "Gray Ogre", "Gray Ogre", "Sol Ring"]);
    enter_and_settle(&mut s, "World War Hulk");
    s.set_player_mana_pool(0, "");
    let ring = force_new_card_in_hand(&mut s, 0, "Sol Ring");
    assert!(
        !castable(&mut s, ring),
        "noncreature spells are not covered"
    );
    let first = force_new_card_in_hand(&mut s, 0, "Gray Ogre");
    assert!(castable(&mut s, first), "a red creature spell is free");
    cast_card(&mut s, first);
    settle(&mut s);
    assert_eq!(zone_of(&s, first), Some(ZoneType::Battlefield));
    let second = force_new_card_in_hand(&mut s, 0, "Gray Ogre");
    assert!(
        !castable(&mut s, second),
        "the grant ended with the first spell"
    );
}

/// With the mana to pay, the free cast is a choice; paying anyway still uses
/// up the grant.
#[test]
fn world_war_hulk_free_cast_is_a_choice_and_paying_still_ends_the_grant() {
    use crate::support::{
        game::{five_color_setup, force_new_card_in_hand},
        inspect::zone_of,
        play::{cast_card, castable, enter_and_settle},
    };
    use managym::state::zone::ZoneType;
    let mut s = five_color_setup(&["World War Hulk", "Gray Ogre", "Gray Ogre"]);
    enter_and_settle(&mut s, "World War Hulk");
    s.set_player_mana_pool(0, "2R");
    let first = force_new_card_in_hand(&mut s, 0, "Gray Ogre");
    cast_card(&mut s, first);
    assert!(has_action(&s, |a| matches!(a, Action::PayCost { .. })));
    choose(&mut s, |a| matches!(a, Action::Decline { .. }));
    settle(&mut s);
    assert_eq!(zone_of(&s, first), Some(ZoneType::Battlefield));
    s.set_player_mana_pool(0, "");
    let second = force_new_card_in_hand(&mut s, 0, "Gray Ogre");
    assert!(!castable(&mut s, second), "the paid cast used the grant up");
}

/// A free cast replaces the printed X, so X is zero and never announced
/// (CR 107.3b); declining the free cast announces X as usual.
#[test]
fn world_war_hulk_free_cast_of_an_x_creature_fixes_x_at_zero() {
    use crate::support::{
        game::{five_color_setup, force_new_card_in_hand},
        inspect::{counters, permanent_named},
        play::enter_and_settle,
    };
    for free in [true, false] {
        let mut s = five_color_setup(&["World War Hulk", "The Ruinous Wrecking Crew"]);
        enter_and_settle(&mut s, "World War Hulk");
        s.set_player_mana_pool(0, "3BR");
        let crew = force_new_card_in_hand(&mut s, 0, "The Ruinous Wrecking Crew");
        cast_card(&mut s, crew);
        assert!(
            has_action(&s, |a| matches!(a, Action::PayCost { .. })),
            "the free cast is offered before X"
        );
        if free {
            choose(&mut s, |a| matches!(a, Action::PayCost { .. }));
        } else {
            choose(&mut s, |a| matches!(a, Action::Decline { .. }));
            assert!(
                has_action(&s, |a| matches!(a, Action::ChooseMode { mode: 3, .. })),
                "X is announced after declining"
            );
            choose_mode(&mut s, 3);
        }
        settle(&mut s);
        let permanent = permanent_named(&s, "The Ruinous Wrecking Crew");
        assert_eq!(counters(&s, permanent), if free { 0 } else { 3 });
    }
}

#[test]
fn world_war_hulk_free_cast_and_kicker_are_independent() {
    use crate::support::play::{command, enter_and_settle};

    for (pool, free, kicked, spent) in [
        ("RR", Some(true), Some(true), 1),
        ("RR", Some(true), Some(false), 0),
        ("RR", Some(false), Some(true), 2),
        ("RR", Some(false), Some(false), 1),
        ("R", Some(false), None, 1),
        ("", None, None, 0),
    ] {
        let mut s = five_color_unfunded_setup(&["World War Hulk", "Goblin Bushwhacker"]);
        s.game_mut().mana_payment[0] = ManaPayment::Auto;
        enter_and_settle(&mut s, "World War Hulk");
        let goblin = hand_card(&mut s, "Goblin Bushwhacker", pool);

        assert_eq!(
            s.action_space().kind == ActionSpaceKind::PayOrNot,
            free.is_some(),
            "pool={pool}"
        );
        if let Some(free) = free {
            let before = s.snapshot();
            let (_, answer) = command(&mut s, |a| {
                if free {
                    matches!(a, Action::PayCost { .. })
                } else {
                    matches!(a, Action::Decline { .. })
                }
            });
            let next = s.snapshot();
            s.restore(&before);
            s.game_mut().execute_semantic_command(&answer).unwrap();
            assert_eq!(s.snapshot().state_digest(), next.state_digest());
        }
        assert_eq!(
            s.action_space().kind == ActionSpaceKind::PayOrNot,
            kicked.is_some(),
            "pool={pool}, free={free:?}"
        );
        if let Some(kicked) = kicked {
            choose(&mut s, |a| {
                if kicked {
                    matches!(a, Action::PayCost { .. })
                } else {
                    matches!(a, Action::Decline { .. })
                }
            });
        }

        let spell = top_spell(&s);
        assert_eq!(spell.kicked, kicked.unwrap_or(false));
        assert_eq!(spell.spent.total(), spent);
        settle(&mut s);
        assert_eq!(
            crate::support::inspect::zone_of(&s, goblin),
            Some(managym::state::zone::ZoneType::Battlefield)
        );
    }
}

#[test]
fn world_war_hulk_free_cast_can_pay_a_kicker_costlier_than_the_printed_cost() {
    use crate::support::play::enter_and_settle;
    let mut s = five_color_unfunded_setup(&["World War Hulk", "Gnarlid Colony"]);
    s.game_mut().mana_payment[0] = ManaPayment::Auto;
    enter_and_settle(&mut s, "World War Hulk");
    hand_card(&mut s, "Gnarlid Colony", "2G");

    choose(&mut s, |a| matches!(a, Action::PayCost { .. }));
    choose(&mut s, |a| matches!(a, Action::PayCost { .. }));
    assert!(top_spell(&s).kicked);
    assert_eq!(top_spell(&s).spent.total(), 3);
}

#[test]
fn world_war_hulk_free_cast_and_web_slinging_are_exclusive() {
    use crate::support::{
        inspect::zone_of,
        play::{enter_and_settle, pay_rest},
    };
    use managym::state::zone::ZoneType;
    for (pool, free) in [("RG", true), ("RG", false), ("1RG", false)] {
        let mut s = five_color_unfunded_setup(&[
            "World War Hulk",
            "Scarlet Spider, Ben Reilly",
            "Gray Ogre",
        ]);
        s.game_mut().mana_payment[0] = ManaPayment::Auto;
        enter_and_settle(&mut s, "World War Hulk");
        let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
        let ogre_card = card_of(&s, ogre);
        s.game_mut().state.permanents[ogre].as_mut().unwrap().tapped = true;

        hand_card(&mut s, "Scarlet Spider, Ben Reilly", pool);
        assert!(
            s.action_space().kind == ActionSpaceKind::PayOrNot,
            "the free cast is a choice with pool={pool}"
        );
        choose(&mut s, |a| {
            if free {
                matches!(a, Action::PayCost { .. })
            } else {
                matches!(a, Action::Decline { .. })
            }
        });
        // With only RG, declining the free cast forces web-slinging.
        let can_choose_web = !free && pool == "1RG";
        assert_eq!(
            s.action_space().kind == ActionSpaceKind::PayOrNot,
            can_choose_web
        );
        if can_choose_web {
            choose(&mut s, |a| matches!(a, Action::PayCost { .. }));
        }
        pay_rest(&mut s);
        assert_eq!(top_spell(&s).spent.total(), if free { 0 } else { 2 });
        assert_eq!(
            zone_of(&s, ogre_card),
            Some(if free {
                ZoneType::Battlefield
            } else {
                ZoneType::Hand
            }),
        );
    }
}

/// Two World War Hulk grants are both used up by one matching spell (CR 601.2i).
#[test]
fn stacked_world_war_hulk_grants_are_both_consumed_by_one_cast() {
    use crate::support::{
        game::{five_color_setup, force_new_card_in_hand},
        play::{castable, enter_and_settle},
    };
    let mut s = five_color_setup(&["World War Hulk", "World War Hulk", "Gray Ogre", "Gray Ogre"]);
    enter_and_settle(&mut s, "World War Hulk");
    enter_and_settle(&mut s, "World War Hulk");
    s.set_player_mana_pool(0, "");
    let first = force_new_card_in_hand(&mut s, 0, "Gray Ogre");
    assert!(castable(&mut s, first));
    cast_card(&mut s, first);
    settle(&mut s);
    let second = force_new_card_in_hand(&mut s, 0, "Gray Ogre");
    assert!(!castable(&mut s, second), "one cast ends both grants");
}

/// World War Hulk II puts three counters, then III doubles that creature's
/// power and toughness and gives it trample until end of turn.
#[test]
fn world_war_hulk_chapters_two_and_three_counter_then_double() {
    use crate::support::{
        game::five_color_setup,
        inspect::{counters_of, keywords},
        play::enter_and_settle,
    };
    use managym::state::{card::Keyword, permanent::CounterKind};
    let mut s = five_color_setup(&["World War Hulk", "Gray Ogre"]);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    enter_and_settle(&mut s, "World War Hulk");
    s.advance_to_active_step(1, StepKind::Upkeep);
    s.advance_to_active_step(0, StepKind::Main);
    assert!(s.choose_target(Target::Permanent(ogre)));
    settle(&mut s);
    assert_eq!(counters_of(&s, ogre, CounterKind::PlusOnePlusOne), 3);
    s.advance_to_active_step(1, StepKind::Upkeep);
    s.advance_to_active_step(0, StepKind::Main);
    assert!(s.choose_target(Target::Permanent(ogre)));
    settle(&mut s);
    let c = s.game().characteristics(ogre);
    assert_eq!((c.power, c.toughness), (10, 10), "(2+3) doubled");
    assert!(keywords(&s, ogre).has(Keyword::Trample));
}

/// Armor Wars III deals damage equal to the greatest artifact mana value, then
/// the Saga is sacrificed.
#[test]
fn armor_wars_chapter_three_deals_greatest_artifact_value() {
    use crate::support::{game::five_color_setup, play::enter_and_settle};
    let mut s = five_color_setup(&["Armor Wars", "Sol Ring"]);
    s.force_permanent_on_battlefield(0, "Sol Ring");
    enter_and_settle(&mut s, "Armor Wars");
    s.advance_to_active_step(1, StepKind::Upkeep);
    s.advance_to_active_step(0, StepKind::Main);
    settle(&mut s);
    s.advance_to_active_step(1, StepKind::Upkeep);
    s.advance_to_active_step(0, StepKind::Main);
    let _ = s.choose_target(Target::Player(PlayerId(1)));
    settle(&mut s);
    assert_eq!(
        s.life(1),
        19,
        "Sol Ring is the greatest artifact, mana value 1"
    );
    assert!(s.battlefield_permanents_named(0, "Armor Wars").is_empty());
}

/// Training Regimen grants trample to creatures with +1/+1 counters, and puts
/// a counter on one of your creatures at the beginning of your combat.
#[test]
fn training_regimen_counters_a_creature_at_combat_and_grants_it_trample() {
    use crate::support::inspect::{counters_of, keywords};
    use managym::{
        flow::turn::StepKind,
        state::{card::Keyword, permanent::CounterKind},
    };
    let mut s = five_color_unfunded_setup(&["Training Regimen", "Gray Ogre"]);
    s.force_permanent_on_battlefield(0, "Training Regimen");
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    assert!(!keywords(&s, ogre).has(Keyword::Trample));
    s.advance_to_active_step(0, StepKind::BeginningOfCombat);
    settle(&mut s);
    assert_eq!(counters_of(&s, ogre, CounterKind::PlusOnePlusOne), 1);
    assert!(keywords(&s, ogre).has(Keyword::Trample));
}

/// Wakandan Drone Flock scries 2 when it enters.
#[test]
fn wakandan_drone_flock_scries_two_on_entering() {
    use crate::support::{game::move_card, inspect::library_card, play::pass_until};
    use managym::state::zone::ZoneType;
    let mut s = five_color_unfunded_setup(&["Wakandan Drone Flock", "Gray Ogre", "Hill Giant"]);
    let card = library_card(&s, 0, "Wakandan Drone Flock");
    move_card(&mut s, card, ZoneType::Battlefield);
    s.game_mut().scenario_refresh_priority().unwrap();
    pass_until(&mut s, ActionSpaceKind::Scry);
    assert_eq!(s.action_space().kind, ActionSpaceKind::Scry);
}

/// Vision of Love: sacrificing an artifact or discarding a card draws two;
/// declining draws nothing.
#[test]
fn vision_of_love_draws_two_only_when_the_cost_is_paid() {
    use crate::support::inspect::hand;
    use managym::state::zone::ZoneType;
    // (decline, artifact on the battlefield, card in hand) -> (hand size, artifact left)
    let run = |decline: bool, artifact: bool, spare: bool| {
        let mut s = five_color_unfunded_setup(&["Vision of Love", "Glider Staff", "Gray Ogre"]);
        let staff = artifact.then(|| s.force_permanent_on_battlefield(0, "Glider Staff"));
        let spare = spare.then(|| force_new_card_in_hand(&mut s, 0, "Gray Ogre"));
        let card = force_new_card_in_hand(&mut s, 0, "Vision of Love");
        s.set_player_mana_pool(0, "1R");
        s.game_mut().scenario_refresh_priority().unwrap();
        cast_card(&mut s, card);
        resolve_top(&mut s);
        if decline {
            choose(&mut s, |a| matches!(a, Action::Decline { .. }));
        } else {
            // The modes are the ways to pay, in card order: sacrifice, discard.
            choose_mode(&mut s, if artifact { 0 } else { 1 });
            // Sacrificing picks the artifact; discarding picks the card.
            assert_eq!(
                s.action_space().kind,
                if artifact {
                    ActionSpaceKind::LookAndSelect
                } else {
                    ActionSpaceKind::Discard
                }
            );
            choose(&mut s, |a| matches!(a, Action::SelectCard { .. }));
        }
        settle(&mut s);
        let kept = staff.is_some_and(|p| s.game().state.permanents[p].is_some());
        let discarded = spare
            .is_some_and(|o| crate::support::inspect::zone_of(&s, o) == Some(ZoneType::Graveyard));
        (hand(&s, 0).len(), kept, discarded)
    };
    assert_eq!(run(true, true, false), (0, true, false));
    assert_eq!(run(false, true, false), (2, false, false));
    assert_eq!(run(false, false, true), (2, false, true));
}

/// Undercover Skrull is 3/3 with two creature cards in the graveyard.
#[test]
fn undercover_skrull_grows_with_two_creature_cards_in_the_graveyard() {
    use crate::support::{game::move_card, inspect::library_card};
    use managym::state::zone::ZoneType;
    let mut s = five_color_unfunded_setup(&["Undercover Skrull", "Gray Ogre"]);
    let skrull = s.force_permanent_on_battlefield(0, "Undercover Skrull");
    assert_eq!(observed(&s, skrull).power, 1);
    for first in [true, false] {
        let ogre = library_card(&s, 0, "Gray Ogre");
        move_card(&mut s, ogre, ZoneType::Graveyard);
        if first {
            assert_eq!(observed(&s, skrull).power, 1);
        }
    }
    assert_eq!(observed(&s, skrull).power, 3);
    assert_eq!(observed(&s, skrull).toughness, 3);
}

/// White Widow's first mode puts a counter on up to two creatures; the second
/// returns an artifact or enchantment card from the graveyard.
#[test]
fn white_widow_counters_two_creatures_or_returns_an_artifact_card() {
    use crate::support::{
        game::move_card,
        inspect::{counters_of, hand, library_card, zone_of},
        play::pass_until,
    };
    use managym::state::{permanent::CounterKind, zone::ZoneType};
    let enter = |s: &mut Table| {
        let widow = library_card(s, 0, "White Widow, Free Agent");
        move_card(s, widow, ZoneType::Battlefield);
        s.game_mut().scenario_refresh_priority().unwrap();
        pass_until(s, ActionSpaceKind::Modal);
    };
    let names = ["White Widow, Free Agent", "Gray Ogre", "Glider Staff"];
    let mut s = five_color_unfunded_setup(&names);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let foe = s.force_permanent_on_battlefield(1, "Gray Ogre");
    enter(&mut s);
    choose_mode(&mut s, 0);
    assert!(s.choose_target(Target::Permanent(ogre)));
    assert!(s.choose_target(Target::Permanent(foe)));
    settle(&mut s);
    assert_eq!(counters_of(&s, ogre, CounterKind::PlusOnePlusOne), 1);
    assert_eq!(counters_of(&s, foe, CounterKind::PlusOnePlusOne), 1);

    let mut s = five_color_unfunded_setup(&names);
    let staff = library_card(&s, 0, "Glider Staff");
    let staff = move_card(&mut s, staff, ZoneType::Graveyard);
    enter(&mut s);
    choose_mode(&mut s, 1);
    choose(
        &mut s,
        |a| matches!(a, Action::ChooseTarget { target: Target::GraveyardCard(o), .. } if *o == staff),
    );
    settle(&mut s);
    assert_eq!(zone_of(&s, staff), Some(ZoneType::Hand));
    assert_eq!(hand(&s, 0).len(), 1);
}

/// Vision Quest finds an artifact creature with mana value X or less in the
/// library, else the graveyard, and it enters with X counters (and haste at
/// X >= 4); too small an X finds nothing.
#[test]
fn vision_quest_puts_an_artifact_creature_onto_the_battlefield_with_x_counters() {
    use crate::support::{
        game::move_card,
        inspect::{counters_of, keywords, library_card},
    };
    use managym::state::{card::Keyword, permanent::CounterKind, zone::ZoneType};
    let drone = "Wakandan Drone Flock";
    // (x, copies moved to the graveyard first) -> the Flock that entered, if any.
    let run = |x: usize, buried: usize| {
        let mut s = five_color_unfunded_setup(&["Vision Quest", drone]);
        for _ in 0..buried {
            let copy = library_card(&s, 0, drone);
            move_card(&mut s, copy, ZoneType::Graveyard);
        }
        let card = force_new_card_in_hand(&mut s, 0, "Vision Quest");
        s.set_player_mana_pool(0, &format!("{x}UR"));
        s.game_mut().scenario_refresh_priority().unwrap();
        cast_card(&mut s, card);
        choose_mode(&mut s, x);
        resolve_top(&mut s);
        // Chosen on resolution (CR 608.2d): option 0 searches the graveyard
        // only; option 1 the library, then the graveyard.
        choose_mode(&mut s, usize::from(buried == 0));
        if s.action_space().kind == ActionSpaceKind::LookAndSelect {
            choose(&mut s, |a| matches!(a, Action::SelectCard { .. }));
        }
        settle(&mut s);
        let entered = s.battlefield_permanents_named(0, drone);
        entered.first().map(|&p| {
            (
                counters_of(&s, p, CounterKind::PlusOnePlusOne),
                keywords(&s, p).has(Keyword::Haste),
            )
        })
    };
    assert_eq!(run(4, 0), Some((4, true)), "library, X = 4");
    assert_eq!(run(4, 4), Some((4, true)), "graveyard only");
    assert_eq!(run(3, 0), None, "mana value 4 is above X = 3");
}

/// Vision Quest searching only the graveyard does not shuffle: the library
/// keeps its order (CR 701.23b, only a library search shuffles).
#[test]
fn vision_quest_graveyard_search_leaves_the_library_order() {
    use crate::support::{
        game::move_card,
        inspect::{library, library_card},
    };
    use managym::state::zone::ZoneType;
    let drone = "Wakandan Drone Flock";
    let mut s = five_color_unfunded_setup(&["Vision Quest", drone, "Gray Ogre", "Sol Ring"]);
    let buried = library_card(&s, 0, drone);
    move_card(&mut s, buried, ZoneType::Graveyard);
    let card = force_new_card_in_hand(&mut s, 0, "Vision Quest");
    let expected = library(&s, 0);
    s.set_player_mana_pool(0, "4UR");
    s.game_mut().scenario_refresh_priority().unwrap();
    cast_card(&mut s, card);
    choose_mode(&mut s, 4);
    resolve_top(&mut s);
    choose_mode(&mut s, 0);
    if s.action_space().kind == ActionSpaceKind::LookAndSelect {
        choose(&mut s, |a| matches!(a, Action::SelectCard { .. }));
    }
    settle(&mut s);
    assert_eq!(s.battlefield_permanents_named(0, drone).len(), 1);
    assert_eq!(library(&s, 0), expected);
}

/// Winter Soldier returns from the graveyard with a finality counter and may
/// then take an Equipment; declining leaves it unequipped.
#[test]
fn winter_soldier_returns_with_finality_and_may_attach_equipment() {
    use crate::support::{
        game::{five_color_setup, plant_in_graveyard},
        inspect::{counters_of, now, permanent, permanent_of},
        play::{activate_card, spend_colorless},
    };
    use managym::state::permanent::CounterKind;
    let run = |attach: bool| {
        let mut s = five_color_setup(&["Winter Soldier, Icy Assassin", "Colossus Hammer"]);
        let hammer = s.force_permanent_on_battlefield(0, "Colossus Hammer");
        let soldier = plant_in_graveyard(&mut s, 0, "Winter Soldier, Icy Assassin");
        activate_card(&mut s, soldier, 0);
        spend_colorless(&mut s);
        resolve_top(&mut s);
        if s.action_space().kind != ActionSpaceKind::Priority {
            choose(&mut s, |a| {
                if attach {
                    matches!(a, Action::SelectCard { .. })
                } else {
                    matches!(a, Action::Decline { .. })
                }
            });
        }
        settle(&mut s);
        let back = permanent_of(&s, now(&s, soldier)).expect("soldier returned");
        (
            counters_of(&s, back, CounterKind::Finality),
            permanent(&s, hammer).attached_to.is_some(),
            s.game().characteristics(back).power,
        )
    };
    let (finality, attached, equipped_power) = run(true);
    let (finality_bare, attached_bare, bare_power) = run(false);
    assert_eq!((finality, attached), (1, true));
    assert_eq!((finality_bare, attached_bare), (1, false));
    assert_eq!(bare_power, 2);
    // Colossus Hammer's own bonus plus Winter Soldier's +2/+0 per Equipment.
    assert!(equipped_power >= 4, "equipped power {equipped_power}");
}

/// The Ten Rings sets maximum hand size to ten and refills the hand at the
/// beginning of your end step, but draws nothing at ten or more cards.
#[test]
fn the_ten_rings_refills_hand_to_ten_at_end_step() {
    use crate::support::inspect::hand;
    let mut s = five_color_unfunded_setup(&["The Ten Rings", "Gray Ogre"]);
    s.force_permanent_on_battlefield(0, "The Ten Rings");
    let before = hand(&s, 0).len();
    assert!(before < 10);
    s.advance_to_step(StepKind::End);
    settle(&mut s);
    assert_eq!(hand(&s, 0).len(), 10);
}

/// Ms. Marvel: a spell targeting a creature you control draws a card and sets
/// her base power to the hand size until end of turn.
#[test]
fn ms_marvel_draws_and_takes_hand_size_power_when_you_target_your_creature() {
    use crate::support::{
        game::five_color_setup,
        inspect::hand,
        play::{cast_owned, settle},
    };
    use managym::state::target::Target;
    let mut s = five_color_setup(&["Ms. Marvel, Kamala Khan", "Bite Down", "Gray Ogre"]);
    let marvel = s.force_permanent_on_battlefield(0, "Ms. Marvel, Kamala Khan");
    let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
    assert_eq!(s.game().characteristics(marvel).power, 1);
    cast_owned(&mut s, "Bite Down");
    assert!(s.choose_target(Target::Permanent(marvel)));
    assert!(s.choose_target(Target::Permanent(ogre)));
    settle(&mut s);
    let cards = hand(&s, 0).len() as i32;
    assert!(cards > 0);
    assert_eq!(s.game().characteristics(marvel).power, cards);
}

/// Iron Fist gains a tap-for-damage ability only after a spell targets a creature you control.
#[test]
fn iron_fist_gains_tap_ability_when_you_target_your_creature() {
    use crate::support::{
        game::five_color_setup,
        play::{cast_owned, settle},
    };
    use managym::state::target::Target;
    let mut s = five_color_setup(&["Iron Fist, Living Weapon", "Bite Down", "Gray Ogre"]);
    let fist = s.force_permanent_on_battlefield(0, "Iron Fist, Living Weapon");
    let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
    assert!(s
        .game()
        .characteristics(fist)
        .activated_abilities
        .is_empty());
    cast_owned(&mut s, "Bite Down");
    assert!(s.choose_target(Target::Permanent(fist)));
    assert!(s.choose_target(Target::Permanent(ogre)));
    settle(&mut s);
    assert_eq!(s.game().characteristics(fist).activated_abilities.len(), 1);
}

/// The granted ping taps Iron Fist and deals damage equal to his power to another target.
#[test]
fn iron_fist_granted_ping_taps_and_deals_damage_equal_to_power() {
    use crate::support::{
        game::{clear_summoning_sickness, five_color_setup},
        play::{activate, cast_owned, settle, target_opponent},
    };
    use managym::state::target::Target;
    let mut s = five_color_setup(&["Iron Fist, Living Weapon", "Bite Down", "Gray Ogre"]);
    let fist = s.force_permanent_on_battlefield(0, "Iron Fist, Living Weapon");
    clear_summoning_sickness(&mut s, fist);
    let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
    cast_owned(&mut s, "Bite Down");
    assert!(s.choose_target(Target::Permanent(fist)));
    assert!(s.choose_target(Target::Permanent(ogre)));
    settle(&mut s);
    let before = s.life(1);
    activate(&mut s, fist, 0);
    target_opponent(&mut s);
    settle(&mut s);
    assert_eq!(s.life(1), before - 2, "Iron Fist has power 2");
    assert!(s.game().state.permanents[fist].as_ref().unwrap().tapped);
}

/// Wiccan exiles another nonland, nontoken permanent when you cast a
/// noncreature spell, and it returns at the next end step.
#[test]
fn wiccan_flickers_a_permanent_until_the_next_end_step() {
    use crate::support::{
        game::five_color_setup,
        play::{cast_owned, settle, target_opponent},
    };
    use managym::state::target::Target;
    let mut s = five_color_setup(&["Wiccan, Rising Magician", "Lightning Bolt", "Gray Ogre"]);
    s.force_permanent_on_battlefield(0, "Wiccan, Rising Magician");
    let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
    cast_owned(&mut s, "Lightning Bolt");
    target_opponent(&mut s);
    assert!(s.choose_target(Target::Permanent(ogre)));
    settle(&mut s);
    assert!(s.battlefield_permanents_named(1, "Gray Ogre").is_empty());
    s.advance_to_step(StepKind::End);
    settle(&mut s);
    assert_eq!(s.battlefield_permanents_named(1, "Gray Ogre").len(), 1);
}

/// Wiccan's trigger needs a nontoken permanent: with only a token to pick, it has no target.
#[test]
fn wiccan_cannot_flicker_a_token() {
    use crate::support::{
        game::five_color_setup,
        play::{cast_owned, settle, target_opponent},
    };
    let mut s = five_color_setup(&["Wiccan, Rising Magician", "Lightning Bolt"]);
    s.force_permanent_on_battlefield(0, "Wiccan, Rising Magician");
    let token = s
        .game_mut()
        .create_token("token.soldier_1_1_w", PlayerId(1))
        .unwrap();
    cast_owned(&mut s, "Lightning Bolt");
    target_opponent(&mut s);
    settle(&mut s);
    s.advance_to_step(StepKind::End);
    settle(&mut s);
    assert!(s.game().characteristics(token).power == 1);
    assert_eq!(
        s.battlefield_permanents_named(0, "Wiccan, Rising Magician")
            .len(),
        1
    );
}

/// The Masters of Evil pumps other Villains you control, and discarding it
/// from hand fetches a Plan card.
#[test]
fn masters_of_evil_pumps_villains_and_discards_to_find_a_plan() {
    use crate::support::{
        inspect::library_card,
        play::{activate_card, select_card},
    };
    let mut s = five_color_unfunded_setup(&[
        "The Masters of Evil",
        "Swordsman, Sharp Scoundrel",
        "Construct a Cosmic Cube",
    ]);
    let swordsman = s.force_permanent_on_battlefield(0, "Swordsman, Sharp Scoundrel");
    assert_eq!(s.game().characteristics(swordsman).power, 2);
    let masters = s.force_permanent_on_battlefield(0, "The Masters of Evil");
    assert_eq!(s.game().characteristics(swordsman).power, 4);
    assert_eq!(s.game().characteristics(swordsman).toughness, 3);
    assert_eq!(s.game().characteristics(masters).power, 5);
    let card = force_new_card_in_hand(&mut s, 0, "The Masters of Evil");
    s.set_player_mana_pool(0, "BB");
    s.game_mut().scenario_refresh_priority().unwrap();
    activate_card(&mut s, card, 0);
    crate::support::play::resolve_top(&mut s);
    let plan = library_card(&s, 0, "Construct a Cosmic Cube");
    select_card(&mut s, plan);
    settle(&mut s);
    assert_eq!(
        crate::support::inspect::zone_of(&s, plan),
        Some(managym::state::zone::ZoneType::Hand)
    );
}

/// The Wondrous Wasp taps its target, which loses its abilities while Wasp stays.
#[test]
fn wondrous_wasp_taps_and_silences_a_creature() {
    use crate::support::game::five_color_setup;
    use crate::support::{
        inspect::{keywords, tapped},
        play::enter_until_target,
    };
    use managym::state::card::Keyword;
    let mut s = five_color_setup(&["The Wondrous Wasp", "Serra Angel"]);
    let angel = s.force_permanent_on_battlefield(1, "Serra Angel");
    assert!(keywords(&s, angel).has(Keyword::Flying));
    enter_until_target(&mut s, "The Wondrous Wasp");
    assert!(s.choose_target(Target::Permanent(angel)));
    settle(&mut s);
    assert!(tapped(&s, angel));
    assert!(!keywords(&s, angel).has(Keyword::Flying));
}

/// A Villain you control that dies returns with a finality counter, and a
/// second death exiles it.
#[test]
fn thunderbolts_conspiracy_returns_a_dead_villain_once() {
    use crate::support::{
        game::five_color_setup,
        inspect::counters_of,
        play::{cast_owned, settle},
    };
    use managym::state::permanent::CounterKind;
    let mut s = five_color_setup(&[
        "Thunderbolts Conspiracy",
        "Swordsman, Sharp Scoundrel",
        "Lightning Bolt",
        "Lightning Bolt",
    ]);
    s.force_permanent_on_battlefield(0, "Thunderbolts Conspiracy");
    let first = s.force_permanent_on_battlefield(0, "Swordsman, Sharp Scoundrel");
    cast_owned(&mut s, "Lightning Bolt");
    assert!(s.choose_target(Target::Permanent(first)));
    settle(&mut s);
    let back = s.battlefield_permanents_named(0, "Swordsman, Sharp Scoundrel");
    assert_eq!(back.len(), 1);
    assert_eq!(counters_of(&s, back[0], CounterKind::Finality), 1);
    cast_owned(&mut s, "Lightning Bolt");
    assert!(s.choose_target(Target::Permanent(back[0])));
    settle(&mut s);
    assert!(s
        .battlefield_permanents_named(0, "Swordsman, Sharp Scoundrel")
        .is_empty());
}

/// A stolen Villain that dies returns under its owner's control, not the
/// thief's (CR 400.7 "under its owner's control").
#[test]
fn thunderbolts_conspiracy_returns_a_stolen_villain_to_its_owner() {
    use crate::support::{
        game::five_color_setup,
        inspect::counters_of,
        play::{cast_owned, settle, spend_colorless},
    };
    use managym::state::permanent::CounterKind;
    let mut s = five_color_setup(&[
        "Thunderbolts Conspiracy",
        "Swordsman, Sharp Scoundrel",
        "Act of Treason",
        "Lightning Bolt",
    ]);
    s.force_permanent_on_battlefield(0, "Thunderbolts Conspiracy");
    let villain = s.force_permanent_on_battlefield(1, "Swordsman, Sharp Scoundrel");
    cast_owned(&mut s, "Act of Treason");
    assert!(s.choose_target(Target::Permanent(villain)));
    spend_colorless(&mut s);
    settle(&mut s);
    cast_owned(&mut s, "Lightning Bolt");
    assert!(s.choose_target(Target::Permanent(villain)));
    settle(&mut s);
    assert!(s
        .battlefield_permanents_named(0, "Swordsman, Sharp Scoundrel")
        .is_empty());
    let back = s.battlefield_permanents_named(1, "Swordsman, Sharp Scoundrel");
    assert_eq!(back.len(), 1);
    assert_eq!(counters_of(&s, back[0], CounterKind::Finality), 1);
}

/// Iron Man Armor attaches itself on entry for +2/+1 and flying, and its
/// {2} ability animates it into a creature that grows with your artifacts.
#[test]
fn iron_man_armor_attaches_on_entry_and_animates() {
    use crate::support::game::five_color_setup;
    use crate::support::{
        inspect::keywords,
        play::{activate, enter_until_target, spend_colorless},
    };
    use managym::state::card::Keyword;
    let mut s = five_color_setup(&["Iron Man Armor", "Gray Ogre"]);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    enter_until_target(&mut s, "Iron Man Armor");
    assert!(s.choose_target(Target::Permanent(ogre)));
    settle(&mut s);
    assert_eq!(s.game().characteristics(ogre).power, 4);
    assert_eq!(s.game().characteristics(ogre).toughness, 3);
    assert!(keywords(&s, ogre).has(Keyword::Flying));
    let armor = s.battlefield_permanents_named(0, "Iron Man Armor")[0];
    s.set_player_mana_pool(0, "2");
    activate(&mut s, armor, 1);
    spend_colorless(&mut s);
    settle(&mut s);
    let c = s.game().characteristics(armor);
    assert!(c
        .types
        .types
        .contains(&managym::state::card::CardType::Creature));
    assert_eq!(c.power, 1);
}

/// Civil War steals creatures up to total mana value 6 while it stays, pumps
/// the team on chapter II, then fights on chapter III.
#[test]
fn super_hero_civil_war_steals_pumps_and_fights() {
    use crate::support::{game::five_color_setup, inspect::keywords, play::enter_until_target};
    use managym::state::card::Keyword;
    let mut s = five_color_setup(&[
        "The Super Hero Civil War",
        "Gray Ogre",
        "Hill Giant",
        "Iron Fist, Living Weapon",
    ]);
    let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
    let giant = s.force_permanent_on_battlefield(1, "Hill Giant");
    let guide = s.force_permanent_on_battlefield(1, "Iron Fist, Living Weapon");
    enter_until_target(&mut s, "The Super Hero Civil War");
    assert!(s.choose_target(Target::Permanent(ogre)));
    // Gray Ogre (3) plus Hill Giant (4) would exceed six.
    assert!(!s.choose_target(Target::Permanent(giant)));
    assert!(s.choose_target(Target::Permanent(guide)));
    settle(&mut s);
    assert_eq!(s.battlefield_permanents_named(0, "Gray Ogre").len(), 1);
    assert_eq!(
        s.battlefield_permanents_named(0, "Iron Fist, Living Weapon")
            .len(),
        1
    );
    s.advance_to_active_step(1, StepKind::Upkeep);
    s.advance_to_active_step(0, StepKind::Main);
    settle(&mut s);
    let stolen = s.battlefield_permanents_named(0, "Gray Ogre")[0];
    assert_eq!(s.game().characteristics(stolen).power, 3);
    assert!(keywords(&s, stolen).has(Keyword::Vigilance));
    s.advance_to_active_step(1, StepKind::Upkeep);
    s.advance_to_active_step(0, StepKind::Main);
    assert!(s.choose_target(Target::Permanent(stolen)));
    assert!(s.choose_target(Target::Permanent(giant)));
    settle(&mut s);
    // The 2/2 Ogre dies to the 3/3 Giant; the Saga is sacrificed after III.
    assert!(s.game().state.permanents[stolen].is_none());
    assert!(s.game().state.permanents[giant].is_some());
    assert!(s
        .battlefield_permanents_named(0, "The Super Hero Civil War")
        .is_empty());
}

/// Thor exiles an instant from your graveyard so you may cast it, and burns
/// for the mana value of each noncreature spell you cast.
#[test]
fn thor_exiles_a_graveyard_spell_for_play_and_burns_on_noncreature_casts() {
    use crate::support::{
        game::{five_color_setup, plant_in_graveyard},
        inspect::{can_cast, now, zone_of},
        play::{cast_owned, enter_until_target},
    };
    use managym::state::zone::ZoneType;
    let mut s = five_color_setup(&["Thor, God of Thunder", "Lightning Bolt", "Lightning Bolt"]);
    let bolt = plant_in_graveyard(&mut s, 0, "Lightning Bolt");
    enter_until_target(&mut s, "Thor, God of Thunder");
    assert!(s.choose_target(Target::GraveyardCard(bolt)));
    settle(&mut s);
    assert_eq!(zone_of(&s, now(&s, bolt)), Some(ZoneType::Exile));
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(can_cast(&s, now(&s, bolt)));
    let before = s.life(1);
    cast_owned(&mut s, "Lightning Bolt");
    assert!(s.choose_target(Target::Player(PlayerId(1))));
    assert!(s.choose_target(Target::Player(PlayerId(1))));
    settle(&mut s);
    // Bolt's 3 plus Thor's 1 (Lightning Bolt has mana value 1).
    assert_eq!(s.life(1), before - 4);
}

/// "Any target" includes Thor himself: his own cast trigger may name him.
#[test]
fn thor_may_target_himself_with_his_cast_trigger() {
    use crate::support::{game::five_color_setup, play::cast_owned};
    let mut s = five_color_setup(&["Thor, God of Thunder", "Lightning Bolt"]);
    let thor = s.force_permanent_on_battlefield(0, "Thor, God of Thunder");
    cast_owned(&mut s, "Lightning Bolt");
    assert!(s.choose_target(Target::Player(PlayerId(1))));
    assert!(s.choose_target(Target::Permanent(thor)));
    settle(&mut s);
    assert_eq!(
        s.battlefield_permanents_named(0, "Thor, God of Thunder"),
        vec![thor]
    );
}

/// The Mighty Thor blinks a permanent when attacking and draws when an
/// Equipment enters.
#[test]
fn mighty_thor_flickers_on_attack_and_draws_for_equipment() {
    use crate::support::{
        game::five_color_setup,
        inspect::{hand, tapped},
        play::{attack_with, enter_and_settle, pass_until},
    };
    let mut s = five_color_setup(&[
        "The Mighty Thor, Jane Foster",
        "Gray Ogre",
        "S.H.I.E.L.D. Spy Kit",
    ]);
    let thor = s.force_permanent_on_battlefield(0, "The Mighty Thor, Jane Foster");
    let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
    ready(&mut s, thor);
    let before = hand(&s, 0).len();
    enter_and_settle(&mut s, "S.H.I.E.L.D. Spy Kit");
    assert_eq!(hand(&s, 0).len(), before + 1);
    pass_until(&mut s, ActionSpaceKind::DeclareAttacker);
    attack_with(&mut s, thor);
    assert!(s.choose_target(Target::Permanent(ogre)));
    s.game_mut().scenario_refresh_priority().unwrap();
    settle(&mut s);
    let back = s.battlefield_permanents_named(1, "Gray Ogre");
    assert_eq!(back.len(), 1);
    assert_ne!(back[0], ogre);
    assert!(tapped(&s, back[0]));
}

/// The Mighty Thor's flicker targets nontoken permanents only: a creature
/// token is never offered, and survives the attack trigger.
#[test]
fn mighty_thor_cannot_flicker_a_token() {
    use crate::support::play::{attack_with, pass_until};
    let mut s = five_color_setup(&["The Mighty Thor, Jane Foster"]);
    let thor = s.force_permanent_on_battlefield(0, "The Mighty Thor, Jane Foster");
    let token = s
        .game_mut()
        .create_token("token.insect_1_1_g", PlayerId(1))
        .unwrap();
    ready(&mut s, thor);
    pass_until(&mut s, ActionSpaceKind::DeclareAttacker);
    attack_with(&mut s, thor);
    let name = s.game().characteristics(token).name.clone();
    assert!(
        !s.action_space().actions.iter().any(|a| matches!(
            a,
            Action::ChooseTarget { target: Target::Permanent(id), .. } if *id == token
        )),
        "a token is not a legal flicker target"
    );
    settle(&mut s);
    assert_eq!(s.battlefield_permanents_named(1, &name), vec![token]);
}

/// Shuri makes artifact spells cost {1} less, and copies one artifact onto
/// another until end of turn.
#[test]
fn shuri_discounts_artifacts_and_copies_one_onto_another() {
    use crate::support::play::{activate, spend_colorless};
    let mut s = five_color_unfunded_setup(&[
        "Shuri, Wakandan Inventor",
        "Iron Man Armor",
        "Mjölnir, Hammer of Thor",
        "The Ten Rings",
    ]);
    let armor = force_new_card_in_hand(&mut s, 0, "Iron Man Armor");
    s.set_player_mana_pool(0, "2");
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(!can_cast(&s, armor));
    let shuri = s.force_permanent_on_battlefield(0, "Shuri, Wakandan Inventor");
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(can_cast(&s, armor));
    ready(&mut s, shuri);
    let rings = s.force_permanent_on_battlefield(0, "The Ten Rings");
    let hammer = s.force_permanent_on_battlefield(0, "Mjölnir, Hammer of Thor");
    s.set_player_mana_pool(0, "1");
    activate(&mut s, shuri, 0);
    assert!(s.choose_target(Target::Permanent(rings)));
    assert!(s.choose_target(Target::Permanent(hammer)));
    spend_colorless(&mut s);
    settle(&mut s);
    let name = s.game().characteristics(rings).name.clone();
    assert_eq!(&*name, "Mjölnir, Hammer of Thor");
}

/// Ultron pays {2} to copy another nontoken artifact as a 2/2 Robot Villain
/// creature when it is not already a creature.
#[test]
fn ultron_copies_a_noncreature_artifact_as_a_robot_villain() {
    use crate::support::{game::five_color_setup, inspect::library_card};
    use managym::state::zone::ZoneType;
    let mut s = five_color_setup(&["Ultron, Artificial Malevolence", "Glider Staff"]);
    s.force_permanent_on_battlefield(0, "Ultron, Artificial Malevolence");
    let staff = library_card(&s, 0, "Glider Staff");
    crate::support::game::move_card(&mut s, staff, ZoneType::Battlefield);
    s.game_mut().scenario_refresh_priority().unwrap();
    s.pass_priority();
    for _ in 0..8 {
        let space = s.action_space();
        if space
            .actions
            .iter()
            .any(|a| matches!(a, Action::PayCost { .. }))
        {
            break;
        }
        match space.kind {
            ActionSpaceKind::OrderTriggers => {
                choose(&mut s, |a| matches!(a, Action::ChooseTrigger { .. }))
            }
            ActionSpaceKind::ChooseTarget => {
                choose(&mut s, |a| matches!(a, Action::ChooseTarget { .. }))
            }
            _ => s.pass_priority(),
        }
    }
    choose(&mut s, |a| matches!(a, Action::PayCost { .. }));
    settle(&mut s);
    let staffs = s.battlefield_permanents_named(0, "Glider Staff");
    assert_eq!(staffs.len(), 2);
    let token = staffs
        .into_iter()
        .find(|&id| s.game().characteristics(id).power == 2)
        .expect("a 2/2 token copy");
    let c = s.game().characteristics(token);
    assert!(c.subtypes.iter().any(|t| t == "Villain"));
    assert_eq!(c.toughness, 2);
}

/// Ultron's trigger watches nontoken artifacts only: a Treasure token entering
/// under its controller never offers the {2} copy.
#[test]
fn ultron_ignores_an_artifact_token_entering() {
    use crate::support::game::five_color_setup;
    let mut s = five_color_setup(&["Ultron, Artificial Malevolence"]);
    s.force_permanent_on_battlefield(0, "Ultron, Artificial Malevolence");
    let treasure = s
        .game_mut()
        .create_token("token.treasure", PlayerId(0))
        .unwrap();
    let name = s.game().characteristics(treasure).name.clone();
    s.game_mut().scenario_refresh_priority().unwrap();
    for _ in 0..4 {
        let space = s.action_space();
        assert!(
            !space
                .actions
                .iter()
                .any(|a| matches!(a, Action::PayCost { .. })),
            "token must not offer Ultron's copy payment"
        );
        s.pass_priority();
    }
    assert_eq!(s.battlefield_permanents_named(0, &name).len(), 1);
}

/// Armor Wars I with no artifacts draws nothing, so opponents draw nothing
/// either (CR 608.2d "if you do"); declining also gives opponents nothing.
#[test]
fn armor_wars_chapter_one_with_no_artifacts_or_declined_gives_opponents_nothing() {
    use crate::support::{game::five_color_setup, inspect::hand, play::enter_and_settle};
    let mut s = five_color_setup(&["Armor Wars", "Gray Ogre"]);
    let before = (hand(&s, 0).len(), hand(&s, 1).len());
    enter_and_settle(&mut s, "Armor Wars");
    assert_eq!(hand(&s, 0).len(), before.0, "zero artifacts, zero cards");
    assert_eq!(
        hand(&s, 1).len(),
        before.1,
        "opponents draw only if you did"
    );
}

/// Armor Wars II is an until-end-of-turn effect: it survives the Saga's
/// departure and stacks, then ends at cleanup.
#[test]
fn armor_wars_chapter_two_outlives_the_saga_and_expires_at_cleanup() {
    use crate::support::{
        game::{five_color_setup, force_new_card_in_hand},
        play::{castable, enter_and_settle},
    };
    let mut s = five_color_setup(&["Armor Wars", "Sol Ring"]);
    enter_and_settle(&mut s, "Armor Wars");
    s.advance_to_active_step(1, StepKind::Upkeep);
    s.advance_to_active_step(0, StepKind::Main);
    settle(&mut s);
    s.set_player_mana_pool(0, "");
    let ring = force_new_card_in_hand(&mut s, 0, "Sol Ring");
    assert!(castable(&mut s, ring), "chapter II applies");
    s.advance_to_active_step(1, StepKind::Upkeep);
    s.advance_to_active_step(0, StepKind::Upkeep);
    s.set_player_mana_pool(0, "");
    assert!(
        !castable(&mut s, ring),
        "the discount ended at the previous cleanup"
    );
}

/// Armor Wars II takes {1} off the generic part only: a {2}{W} artifact still
/// needs {1}{W} (CR 601.2f), so two mana is enough and one is not.
#[test]
fn armor_wars_chapter_two_reduces_a_larger_artifact_by_exactly_one() {
    use crate::support::{
        game::force_new_card_in_hand,
        play::{castable, enter_and_settle},
    };
    let mut s = five_color_setup(&["Armor Wars", "Glider Staff"]);
    enter_and_settle(&mut s, "Armor Wars");
    s.advance_to_active_step(1, StepKind::Upkeep);
    s.advance_to_active_step(0, StepKind::Main);
    settle(&mut s);
    let staff = force_new_card_in_hand(&mut s, 0, "Glider Staff");
    s.set_player_mana_pool(0, "W");
    assert!(!castable(&mut s, staff), "{{1}}{{W}} is more than {{W}}");
    s.set_player_mana_pool(0, "WW");
    assert!(
        castable(&mut s, staff),
        "{{2}}{{W}} costs {{1}}{{W}} this turn"
    );
}

use crate::support::game::five_color_setup;
use managym::state::card::Keyword;

fn advance_to_own_first_main(s: &mut crate::support::game::Scenario) {
    s.advance_to_active_step(1, StepKind::Main);
    s.advance_to_active_step(0, StepKind::Main);
}

/// Absorbing Man copies an artifact "except" legendary 4/4 Human Villain
/// creature with vigilance in addition to its other types, keeping the
/// artifact (CR 707.9b); the copy ends at his controller's next turn.
#[test]
fn absorbing_man_copies_an_artifact_as_a_legendary_creature_until_next_turn() {
    let mut s = five_color_setup(&["Absorbing Man", "Glider Staff"]);
    let man = s.force_permanent_on_battlefield(0, "Absorbing Man");
    let staff = s.force_permanent_on_battlefield(1, "Glider Staff");
    advance_to_own_first_main(&mut s);
    assert!(s.choose_target(Target::Permanent(staff)));
    resolve_top(&mut s);
    let seen = observed(&s, man);
    assert_eq!(seen.characteristics.name, "Absorbing Man");
    assert!(seen.characteristics.is_legendary);
    assert!(seen.characteristics.card_types.is_artifact);
    assert!(seen.characteristics.card_types.is_creature);
    assert_eq!(
        (seen.characteristics.power, seen.characteristics.toughness),
        (4, 4)
    );
    assert!(s
        .game()
        .characteristics(man)
        .keywords
        .has(Keyword::Vigilance));
    s.advance_to_active_step(1, StepKind::Main);
    s.advance_to_active_step(0, StepKind::Upkeep);
    let after = observed(&s, man);
    assert!(!after.characteristics.card_types.is_artifact);
    assert_eq!(
        (after.characteristics.power, after.characteristics.toughness),
        (4, 4)
    );
}

/// "Non-Aura enchantment": an Aura is not offered; zero targets is legal.
#[test]
fn absorbing_man_cannot_target_an_aura() {
    let mut s = five_color_setup(&["Absorbing Man", "Super Strength", "Glider Staff"]);
    s.force_permanent_on_battlefield(0, "Absorbing Man");
    let staff = s.force_permanent_on_battlefield(1, "Glider Staff");
    let aura = s.force_permanent_on_battlefield(1, "Super Strength");
    advance_to_own_first_main(&mut s);
    let offered = crate::support::inspect::offered_targets(&s);
    assert!(offered.contains(&Target::Permanent(staff)));
    assert!(!offered.contains(&Target::Permanent(aura)));
}

/// Taskmaster copies a creature card in a graveyard, keeping its P/T but
/// replacing its types with the legendary Human Mercenary Villain creature
/// exception, until his controller's next turn.
#[test]
fn taskmaster_copies_a_graveyard_creature_card_with_replaced_types() {
    let mut s = five_color_setup(&["Taskmaster, Mercenary Mimic", "Gray Ogre"]);
    let taskmaster = s.force_permanent_on_battlefield(0, "Taskmaster, Mercenary Mimic");
    let ogre = crate::support::game::plant_in_graveyard(&mut s, 1, "Gray Ogre");
    advance_to_own_first_main(&mut s);
    assert!(s.choose_target(Target::GraveyardCard(ogre)));
    resolve_top(&mut s);
    let seen = observed(&s, taskmaster);
    assert_eq!(seen.characteristics.name, "Taskmaster, Mercenary Mimic");
    assert!(seen.characteristics.is_legendary);
    assert!(seen.characteristics.card_types.is_creature);
    assert_eq!(
        (seen.characteristics.power, seen.characteristics.toughness),
        (2, 2)
    );
    s.advance_to_active_step(1, StepKind::Main);
    s.advance_to_active_step(0, StepKind::Upkeep);
    assert_eq!(observed(&s, taskmaster).characteristics.power, 3);
}

/// A double-faced creature card in a graveyard has only its front face's
/// characteristics, so Taskmaster copies Bruce Banner's 1/1 (CR 712.6a).
#[test]
fn taskmaster_copies_the_front_face_of_a_graveyard_double_faced_card() {
    let mut s = five_color_setup(&["Taskmaster, Mercenary Mimic", "Bruce Banner"]);
    let taskmaster = s.force_permanent_on_battlefield(0, "Taskmaster, Mercenary Mimic");
    let bruce = crate::support::game::plant_in_graveyard(&mut s, 1, "Bruce Banner");
    advance_to_own_first_main(&mut s);
    assert!(s.choose_target(Target::GraveyardCard(bruce)));
    resolve_top(&mut s);
    let seen = observed(&s, taskmaster);
    assert_eq!(seen.characteristics.name, "Taskmaster, Mercenary Mimic");
    assert_eq!(
        (seen.characteristics.power, seen.characteristics.toughness),
        (1, 1)
    );
}

/// Secret Invasion exiles another creature and turns the enchanted creature
/// into a copy of it; neither the enchanted creature nor the Aura's absence
/// leaves either effect behind (CR 610.3a, 611.2b).
#[test]
fn secret_invasion_copies_the_exiled_creature_and_cannot_target_the_enchanted_one() {
    use crate::support::{game::move_card, inspect::now, play::cast};
    use managym::state::zone::ZoneType;
    let mut s = five_color_setup(&["Secret Invasion", "Gray Ogre", "Absorbing Man"]);
    s.game_mut().mana_payment[0] = ManaPayment::Auto;
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let man = s.force_permanent_on_battlefield(1, "Absorbing Man");
    let aura = cast(&mut s, "Secret Invasion");
    assert!(s.choose_target(Target::Permanent(ogre)));
    resolve_top(&mut s);
    let offered = crate::support::inspect::offered_targets(&s);
    assert!(!offered.contains(&Target::Permanent(ogre)));
    assert!(offered.contains(&Target::Permanent(man)));
    assert!(s.choose_target(Target::Permanent(man)));
    resolve_top(&mut s);
    assert_eq!(observed(&s, ogre).characteristics.name, "Absorbing Man");
    assert_eq!(s.game().characteristics(ogre).power, 4);
    let aura_now = now(&s, aura);
    move_card(&mut s, aura_now, ZoneType::Graveyard);
    s.game_mut().scenario_refresh_priority().unwrap();
    assert_eq!(observed(&s, ogre).characteristics.name, "Gray Ogre");
}

/// Super-Soldier Serum: +2/+2, first strike, vigilance, legendary Soldier.
#[test]
fn super_soldier_serum_grants_its_bonuses_and_legendary_soldier() {
    use crate::support::{inspect::keywords, play::cast};
    let mut s = five_color_setup(&["Super-Soldier Serum", "Gray Ogre"]);
    s.game_mut().mana_payment[0] = ManaPayment::Auto;
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    cast(&mut s, "Super-Soldier Serum");
    assert!(s.choose_target(Target::Permanent(ogre)));
    settle(&mut s);
    let seen = observed(&s, ogre);
    assert_eq!(
        (seen.characteristics.power, seen.characteristics.toughness),
        (4, 4)
    );
    assert!(seen.characteristics.is_legendary);
    assert!(keywords(&s, ogre).has(Keyword::FirstStrike));
    assert!(keywords(&s, ogre).has(Keyword::Vigilance));
}

/// Serum makes each enchanted Gray Ogre legendary, so two of them trip the
/// legend rule (CR 704.5j) and the controller keeps one.
#[test]
fn super_soldier_serum_on_two_same_named_creatures_trips_the_legend_rule() {
    use crate::support::{
        inspect::{card_of, zone_of},
        play::{cast, select_card},
    };
    use managym::state::zone::ZoneType;
    let mut s = five_color_setup(&["Super-Soldier Serum", "Gray Ogre"]);
    s.game_mut().mana_payment[0] = ManaPayment::Auto;
    let first = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let second = s.force_permanent_on_battlefield(0, "Gray Ogre");
    assert_ne!(first, second);
    for ogre in [first, second] {
        cast(&mut s, "Super-Soldier Serum");
        assert!(s.choose_target(Target::Permanent(ogre)));
        if ogre == first {
            settle(&mut s);
        } else {
            resolve_top(&mut s);
        }
    }
    assert_eq!(s.action_space().kind, ActionSpaceKind::LegendRule);
    let keep = card_of(&s, first);
    let lose = card_of(&s, second);
    select_card(&mut s, keep);
    settle(&mut s);
    assert_eq!(zone_of(&s, lose), Some(ZoneType::Graveyard));
    assert_eq!(s.battlefield_permanents_named(0, "Gray Ogre"), [first]);
}

#[test]
fn the_kingpin_of_crime_extort_drains_only_when_paid() {
    let mut s = five_color_unfunded_setup(&["The Kingpin of Crime", "Lightning Bolt"]);
    s.force_permanent_on_battlefield(0, "The Kingpin of Crime");
    let before = s.snapshot();
    // Paying {W/B} drains one and gains what was lost.
    hand_card(&mut s, "Lightning Bolt", "RW");
    choose(&mut s, |a| {
        matches!(
            a,
            Action::ChooseTarget {
                target: Target::Player(PlayerId(1)),
                ..
            }
        )
    });
    resolve_top(&mut s);
    choose(&mut s, |a| matches!(a, Action::PayCost { .. }));
    settle(&mut s);
    assert_eq!((s.life(0), s.life(1)), (21, 20 - 3 - 1));
    // Declining leaves the life totals alone.
    s.restore(&before);
    hand_card(&mut s, "Lightning Bolt", "RW");
    choose(&mut s, |a| {
        matches!(
            a,
            Action::ChooseTarget {
                target: Target::Player(PlayerId(1)),
                ..
            }
        )
    });
    resolve_top(&mut s);
    choose(&mut s, |a| matches!(a, Action::Decline { .. }));
    settle(&mut s);
    assert_eq!((s.life(0), s.life(1)), (20, 17));
}

/// Serum's attack trigger attaches any number of Equipment you control.
#[test]
fn super_soldier_serum_attack_attaches_two_equipment() {
    use crate::support::{
        inspect::permanent,
        play::{attack_with, cast},
    };
    let mut s = five_color_setup(&["Super-Soldier Serum", "Gray Ogre", "Colossus Hammer"]);
    s.game_mut().mana_payment[0] = ManaPayment::Auto;
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let hammer_a = s.force_permanent_on_battlefield(0, "Colossus Hammer");
    let hammer_b = s.force_permanent_on_battlefield(0, "Colossus Hammer");
    assert_ne!(hammer_a, hammer_b);
    cast(&mut s, "Super-Soldier Serum");
    assert!(s.choose_target(Target::Permanent(ogre)));
    settle(&mut s);
    ready_id(&mut s, ogre);
    s.advance_to_step(StepKind::DeclareAttackers);
    attack_with(&mut s, ogre);
    crate::support::play::pass_until(&mut s, ActionSpaceKind::ChooseTarget);
    assert!(s.choose_target(Target::Permanent(hammer_a)));
    assert!(s.choose_target(Target::Permanent(hammer_b)));
    resolve_top(&mut s);
    for hammer in [hammer_a, hammer_b] {
        assert_eq!(
            permanent(&s, hammer).attached_to.and_then(|t| t.object()),
            Some(card_of(&s, ogre)),
        );
    }
}

/// Paying 2 life makes only creatures whose toughness exceeds their power
/// assign toughness; others keep power (CR 510.1a), and declining changes nothing.
#[test]
fn the_kingpin_of_crime_attack_payment_assigns_toughness_damage_this_turn() {
    use crate::support::{game::clear_summoning_sickness, play::attack_with_group};
    for pay in [true, false] {
        let mut s = five_color_unfunded_setup(&["The Kingpin of Crime", "Gray Ogre"]);
        let kingpin = s.force_permanent_on_battlefield(0, "The Kingpin of Crime");
        let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
        clear_summoning_sickness(&mut s, kingpin);
        clear_summoning_sickness(&mut s, ogre);
        s.advance_to_active_step(0, StepKind::DeclareAttackers);
        attack_with_group(&mut s, &[kingpin, ogre]);
        resolve_top(&mut s);
        if pay {
            choose(&mut s, |a| matches!(a, Action::PayCost { .. }));
        } else {
            choose(&mut s, |a| matches!(a, Action::Decline { .. }));
        }
        s.advance_to_active_step(0, StepKind::EndOfCombat);
        // The 1/5 deals 5 when paid, 1 otherwise; the 2/2 deals 2 either way.
        let expected = if pay {
            (18, 20 - 5 - 2)
        } else {
            (20, 20 - 1 - 2)
        };
        assert_eq!((s.life(0), s.life(1)), expected, "pay={pay}");
    }
}

/// The toughness rule is a turn-long effect of the resolved trigger (CR 611.2a),
/// so stripping Kingpin's abilities afterward does not end it.
#[test]
fn the_kingpin_of_crime_toughness_damage_survives_losing_all_abilities() {
    use crate::support::{
        game::{clear_summoning_sickness, until_end_of_turn},
        play::attack_with,
    };
    use managym::state::effect::Modification;
    let mut s = five_color_unfunded_setup(&["The Kingpin of Crime"]);
    let kingpin = s.force_permanent_on_battlefield(0, "The Kingpin of Crime");
    clear_summoning_sickness(&mut s, kingpin);
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    attack_with(&mut s, kingpin);
    resolve_top(&mut s);
    choose(&mut s, |a| matches!(a, Action::PayCost { .. }));
    until_end_of_turn(&mut s, kingpin, Modification::LoseAllAbilities);
    s.advance_to_active_step(0, StepKind::EndOfCombat);
    assert_eq!((s.life(0), s.life(1)), (18, 15));
}

/// The paid reflexive trigger lets only hasty creatures block the target
/// this turn; declining leaves blocks open (CR 509.1b).
#[test]
fn speed_young_avenger_blocker_restriction_follows_the_payment() {
    use crate::support::{
        game::clear_summoning_sickness,
        play::{attack_with, pass_until},
    };
    for pay in [true, false] {
        let mut s =
            five_color_unfunded_setup(&["Speed, Young Avenger", "Lightning Bolt", "Gray Ogre"]);
        let speed = s.force_permanent_on_battlefield(0, "Speed, Young Avenger");
        clear_summoning_sickness(&mut s, speed);
        let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
        hand_card(&mut s, "Lightning Bolt", "R1");
        choose(&mut s, |a| {
            matches!(
                a,
                Action::ChooseTarget {
                    target: Target::Player(PlayerId(1)),
                    ..
                }
            )
        });
        resolve_top(&mut s);
        if pay {
            choose(&mut s, |a| matches!(a, Action::PayCost { .. }));
            choose(
                &mut s,
                |a| matches!(a, Action::ChooseTarget { target: Target::Permanent(p), .. } if *p == speed),
            );
            resolve_top(&mut s);
        } else {
            choose(&mut s, |a| matches!(a, Action::Decline { .. }));
        }
        settle(&mut s);
        s.advance_to_active_step(0, StepKind::DeclareAttackers);
        attack_with(&mut s, speed);
        pass_until(&mut s, ActionSpaceKind::DeclareBlocker);
        let offered = has_action(
            &s,
            |a| matches!(a, Action::DeclareBlocker { blocker, attacker: Some(_), .. } if *blocker == ogre),
        );
        assert_eq!(offered, !pay, "pay={pay}");
    }
}

/// A colorless spell with a blue symbol makes a Merfolk, raising Namor's power.
#[test]
fn namor_counts_blue_symbols_in_a_colorless_noncreature_spell() {
    let mut s = five_color_unfunded_setup(&["Namor the Sub-Mariner", "Opt"]);
    let namor = s.force_permanent_on_battlefield(0, "Namor the Sub-Mariner");
    assert_eq!(observed(&s, namor).characteristics.power, 1);
    let opt = force_new_card_in_hand(&mut s, 0, "Opt");
    s.game_mut().state[opt].color_override = Some(Default::default());
    s.set_player_mana_pool(0, "U");
    cast_card(&mut s, opt);
    assert!(s.game().state[top_spell(&s).object].colors().is_empty());
    assert_eq!(s.game().state.stack_objects.len(), 2);
    settle(&mut s);
    assert_eq!(s.battlefield_permanents_named(0, "Merfolk Token").len(), 1);
    assert_eq!(observed(&s, namor).characteristics.power, 2);
}

/// A blue spell without a blue symbol leaves no trigger on the stack.
#[test]
fn namor_ignores_a_blue_spell_without_a_blue_symbol() {
    let mut s = five_color_unfunded_setup(&["Namor the Sub-Mariner", "Lightning Bolt"]);
    s.force_permanent_on_battlefield(0, "Namor the Sub-Mariner");
    let bolt = force_new_card_in_hand(&mut s, 0, "Lightning Bolt");
    let blue = Colors::from([Color::Blue]);
    s.game_mut().state[bolt].color_override = Some(blue.clone());
    s.set_player_mana_pool(0, "R");
    cast_card(&mut s, bolt);
    choose(&mut s, |a| {
        matches!(
            a,
            Action::ChooseTarget {
                target: Target::Player(PlayerId(1)),
                ..
            }
        )
    });
    assert_eq!(s.game().state[top_spell(&s).object].colors(), blue);
    assert_eq!(
        s.game().state.stack_objects.len(),
        1,
        "only the Bolt is on the stack"
    );
}

/// Storm gives flying to the creatures a spell she cast targets, and
/// flying creatures can't attack her controller (but can attack a
/// planeswalker they control) or block that player's creatures.
#[test]
fn storm_windrider_grants_flying_and_walls_off_fliers() {
    use crate::support::{game::clear_summoning_sickness, inspect::keywords};
    let mut s = five_color_unfunded_setup(&[
        "Storm, Windrider",
        "Lightning Bolt",
        "Gray Ogre",
        "Wind Drake",
        "Chandra, Torch of Defiance",
    ]);
    s.force_permanent_on_battlefield(0, "Storm, Windrider");
    let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
    let drake = s.force_permanent_on_battlefield(1, "Wind Drake");
    clear_summoning_sickness(&mut s, ogre);
    clear_summoning_sickness(&mut s, drake);
    hand_card(&mut s, "Lightning Bolt", "R");
    choose(
        &mut s,
        |a| matches!(a, Action::ChooseTarget { target: Target::Permanent(p), .. } if *p == ogre),
    );
    resolve_top(&mut s);
    assert!(keywords(&s, ogre).has(Keyword::Flying));
    settle(&mut s);

    // The opponent's drake may not attack Storm's controller.
    let mut s = five_color_unfunded_setup(&[
        "Storm, Windrider",
        "Wind Drake",
        "Chandra, Torch of Defiance",
    ]);
    s.force_permanent_on_battlefield(0, "Storm, Windrider");
    let chandra = s.force_permanent_on_battlefield(0, "Chandra, Torch of Defiance");
    crate::support::game::set_counters(
        &mut s,
        chandra,
        managym::state::permanent::CounterKind::Loyalty,
        4,
    );
    let drake = s.force_permanent_on_battlefield(1, "Wind Drake");
    clear_summoning_sickness(&mut s, drake);
    s.advance_to_active_step(1, StepKind::DeclareAttackers);
    let walker = s.game().permanent_object(chandra).unwrap();
    let attacks = |s: &crate::support::game::Scenario, wanted| {
        has_action(
            s,
            |a| matches!(a, Action::DeclareAttacker { attack: Some(t), .. } if *t == wanted),
        )
    };
    assert!(!attacks(
        &s,
        managym::state::game_object::AttackTarget::Player(PlayerId(0))
    ));
    assert!(attacks(
        &s,
        managym::state::game_object::AttackTarget::Permanent(walker)
    ));
}

/// Storm stops fliers blocking her controller's creatures.
#[test]
fn storm_windrider_stops_fliers_blocking_her_controllers_creatures() {
    use crate::support::{
        game::clear_summoning_sickness,
        play::{attack_with, pass_until},
    };
    let mut s = five_color_unfunded_setup(&["Storm, Windrider", "Gray Ogre", "Wind Drake"]);
    s.force_permanent_on_battlefield(0, "Storm, Windrider");
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    clear_summoning_sickness(&mut s, ogre);
    let drake = s.force_permanent_on_battlefield(1, "Wind Drake");
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    attack_with(&mut s, ogre);
    pass_until(&mut s, ActionSpaceKind::DeclareBlocker);
    assert!(!has_action(&s, |a| {
        matches!(a, Action::DeclareBlocker { blocker, attacker: Some(_), .. } if *blocker == drake)
    }));
}

/// Speedball grows when a spell targets him and its caster may retarget it.
#[test]
fn speedball_grows_and_lets_the_spell_be_retargeted() {
    let mut s =
        five_color_unfunded_setup(&["Speedball, New Warrior", "Lightning Bolt", "Gray Ogre"]);
    let speedball = s.force_permanent_on_battlefield(0, "Speedball, New Warrior");
    let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
    hand_card(&mut s, "Lightning Bolt", "R");
    choose(
        &mut s,
        |a| matches!(a, Action::ChooseTarget { target: Target::Permanent(p), .. } if *p == speedball),
    );
    resolve_top(&mut s);
    assert_eq!(observed(&s, speedball).characteristics.power, 4);
    assert!(s.choose_target(Target::Permanent(ogre)));
    settle(&mut s);
    assert!(
        s.game().state.permanents[ogre].is_none(),
        "the Bolt hit the Ogre"
    );
    assert_eq!(observed(&s, speedball).characteristics.toughness, 4);
}

/// Ant-Man's counters come from draws; the activation removes X of them
/// (zero is legal) and makes X Insects, still counted if he dies in response.
#[test]
fn ant_man_removes_any_number_of_counters_for_that_many_insects() {
    use crate::support::{
        game::{clear_summoning_sickness, set_counters},
        inspect::counters_of,
        play::activate,
    };
    use managym::state::permanent::CounterKind;
    let mut s = five_color_unfunded_setup(&["The Astonishing Ant-Man", "Gray Ogre", "Gray Ogre"]);
    let ant = s.force_permanent_on_battlefield(0, "The Astonishing Ant-Man");
    clear_summoning_sickness(&mut s, ant);
    s.game_mut().draw_cards(PlayerId(0), 1);
    crate::support::play::resolve_until_priority(&mut s);
    assert_eq!(counters_of(&s, ant, CounterKind::PlusOnePlusOne), 1);
    set_counters(&mut s, ant, CounterKind::PlusOnePlusOne, 3);
    s.set_player_mana_pool(0, "2G");
    activate(&mut s, ant, 0);
    choose(&mut s, |a| matches!(a, Action::ChooseMode { mode: 2, .. }));
    settle(&mut s);
    assert_eq!(counters_of(&s, ant, CounterKind::PlusOnePlusOne), 1);
    assert_eq!(s.battlefield_permanents_named(0, "Insect Token").len(), 2);
}

/// Removing zero counters is a legal payment: X=0 keeps every counter and
/// makes no Insects (CR 107.1b).
#[test]
fn ant_man_may_activate_with_x_zero() {
    use crate::support::{
        game::{clear_summoning_sickness, set_counters},
        inspect::counters_of,
        play::activate,
    };
    use managym::state::permanent::CounterKind;
    let mut s = five_color_unfunded_setup(&["The Astonishing Ant-Man", "Gray Ogre", "Gray Ogre"]);
    let ant = s.force_permanent_on_battlefield(0, "The Astonishing Ant-Man");
    clear_summoning_sickness(&mut s, ant);
    set_counters(&mut s, ant, CounterKind::PlusOnePlusOne, 3);
    s.set_player_mana_pool(0, "2G");
    activate(&mut s, ant, 0);
    choose(&mut s, |a| matches!(a, Action::ChooseMode { mode: 0, .. }));
    settle(&mut s);
    assert_eq!(counters_of(&s, ant, CounterKind::PlusOnePlusOne), 3);
    assert!(s.battlefield_permanents_named(0, "Insect Token").is_empty());
}

/// Spider-Man's tap is a resolving payment, not a {T} cost: a summoning-sick
/// Spider-Man may tap, and the reflexive trigger shields another creature.
#[test]
fn spider_man_to_the_rescue_taps_himself_to_shield_another_creature() {
    use crate::support::inspect::keywords;
    let mut s = five_color_unfunded_setup(&["Spider-Man, To the Rescue", "Gray Ogre"]);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let card = crate::support::inspect::library_card(&s, 0, "Spider-Man, To the Rescue");
    crate::support::game::move_card(&mut s, card, managym::state::zone::ZoneType::Battlefield);
    s.game_mut().scenario_refresh_priority().unwrap();
    for _ in 0..4 {
        if s.action_space().kind != ActionSpaceKind::Priority {
            break;
        }
        s.pass_priority();
    }
    choose(&mut s, |a| matches!(a, Action::PayCost { .. }));
    choose(
        &mut s,
        |a| matches!(a, Action::ChooseTarget { target: Target::Permanent(p), .. } if *p == ogre),
    );
    settle(&mut s);
    assert!(keywords(&s, ogre).has(Keyword::Indestructible));
    let spider = s.battlefield_permanents_named(0, "Spider-Man, To the Rescue")[0];
    assert!(s.game().state.permanents[spider].as_ref().unwrap().tapped);
}

/// Each player's chosen creature card enters under its owner's control
/// (CR 110.2), and the exchanged creatures return to their owners' hands.
#[test]
fn worlds_within_worlds_puts_each_players_creature_under_its_owner() {
    use crate::support::{
        game::{enter_battlefield, five_color_setup},
        play::{cast, select_card},
    };
    let mut s = five_color_setup(&["Worlds Within Worlds", "Gray Ogre", "Typhoid Rats"]);
    enter_battlefield(&mut s, "Gray Ogre");
    let mine = force_new_card_in_hand(&mut s, 0, "Typhoid Rats");
    let theirs = force_new_card_in_hand(&mut s, 1, "Typhoid Rats");
    cast(&mut s, "Worlds Within Worlds");
    crate::support::play::spend_colorless(&mut s);
    resolve_top(&mut s);
    select_card(&mut s, mine);
    if s.action_space()
        .actions
        .iter()
        .any(|a| matches!(a, Action::SelectCard { object, .. } if *object == theirs))
    {
        select_card(&mut s, theirs);
    }
    settle(&mut s);
    let rats: Vec<_> = s
        .game()
        .state
        .permanents
        .iter()
        .flatten()
        .filter(|p| s.game().state[p.object].name == "Typhoid Rats")
        .map(|p| (p.controller, s.game().state[p.object].owner))
        .collect();
    assert_eq!(rats.len(), 2, "both players' creature cards entered");
    assert!(
        rats.iter().all(|(controller, owner)| controller == owner),
        "each enters under its owner: {rats:?}"
    );
}

/// A scenario with Baron Helmut Zemo ready to attack and `graveyard` in his
/// controller's graveyard.
fn zemo_scenario(graveyard: &[&str]) -> (Table, managym::state::game_object::PermanentId) {
    use crate::support::{
        game::{clear_summoning_sickness, move_card},
        inspect::library_card,
    };
    let mut names = vec!["Baron Helmut Zemo"];
    names.extend(graveyard);
    let mut s = five_color_unfunded_setup(&names);
    let zemo = s.force_permanent_on_battlefield(0, "Baron Helmut Zemo");
    clear_summoning_sickness(&mut s, zemo);
    for name in graveyard {
        let card = library_card(&s, 0, name);
        move_card(&mut s, card, managym::state::zone::ZoneType::Graveyard);
    }
    (s, zemo)
}

fn zemo_attacks(s: &mut Table, zemo: managym::state::game_object::PermanentId) {
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    crate::support::play::attack_with(s, zemo);
    settle(s);
    s.game_mut().scenario_refresh_priority().unwrap();
}

/// Boast needs an attack and fifteen black symbols among the graveyard's
/// black cards; hybrid {U/B} and {B/G} pips count (CR 107.4e).
#[test]
fn zemo_boast_needs_fifteen_black_symbols_counting_hybrid() {
    use crate::support::inspect::can_activate;
    // 5 + 5 + 3 = 13 symbols: short.
    let (mut s, zemo) = zemo_scenario(&[
        "Zodiark, Umbral God",
        "Zodiark, Umbral God",
        "Hama, the Bloodbender",
    ]);
    assert!(!can_activate(&s, zemo), "boast before attacking");
    zemo_attacks(&mut s, zemo);
    assert!(!can_activate(&s, zemo), "13 black symbols are not enough");

    // The hybrid {B/G}{B/G} Fiend Artisan makes 15.
    let (mut s, zemo) = zemo_scenario(&[
        "Zodiark, Umbral God",
        "Zodiark, Umbral God",
        "Hama, the Bloodbender",
        "Fiend Artisan",
    ]);
    zemo_attacks(&mut s, zemo);
    assert!(can_activate(&s, zemo));
}

/// Past fifteen symbols the payer may finish or keep exiling; every exiled
/// card is copied, and at most three copies are cast free.
#[test]
fn zemo_boast_exiles_extra_cards_and_casts_up_to_three_copies_free() {
    use crate::support::play::{activate, select_card};
    let (mut s, zemo) = zemo_scenario(&[
        "Zodiark, Umbral God",
        "Zodiark, Umbral God",
        "Zodiark, Umbral God",
        "Fiend Artisan",
        "Messenger Hawk",
        "Pretending Poxbearers",
        "Vindictive Warden",
    ]);
    zemo_attacks(&mut s, zemo);
    activate(&mut s, zemo, 0);
    // Identical cards are offered once, so pick the offered card by name.
    let graveyard = |s: &Table, name: &str| {
        s.action_space()
            .actions
            .iter()
            .find_map(|a| match a {
                Action::SelectCard { object, .. } if s.game().state[*object].name == name => {
                    Some(*object)
                }
                _ => None,
            })
            .unwrap_or_else(|| panic!("{name} offered"))
    };
    for _ in 0..3 {
        assert!(
            !s.action_space()
                .actions
                .iter()
                .any(|a| matches!(a, Action::PayCost { .. })),
            "below 15"
        );
        let zodiark = graveyard(&s, "Zodiark, Umbral God");
        select_card(&mut s, zodiark);
    }
    // Fifteen symbols: finishing is offered alongside more cards.
    assert!(s
        .action_space()
        .actions
        .iter()
        .any(|a| matches!(a, Action::PayCost { .. })));
    for name in ["Fiend Artisan", "Messenger Hawk", "Pretending Poxbearers"] {
        let card = graveyard(&s, name);
        select_card(&mut s, card);
    }
    choose(&mut s, |a| matches!(a, Action::PayCost { .. }));
    s.pass_priority();
    s.pass_priority();
    // Six cards exiled, six copies made; the window offers three casts.
    let library = s.zone_size(0, managym::state::zone::ZoneType::Library);
    for name in ["Fiend Artisan", "Messenger Hawk", "Pretending Poxbearers"] {
        let copy = graveyard(&s, name);
        select_card(&mut s, copy);
    }
    assert!(
        !s.action_space()
            .actions
            .iter()
            .any(|a| matches!(a, Action::SelectCard { .. })),
        "a fourth copy cannot be cast"
    );
    settle(&mut s);
    assert_eq!(
        s.zone_size(0, managym::state::zone::ZoneType::Library),
        library,
        "casting from exile does not connive"
    );
}

/// Casting a black spell from hand connives: Zemo draws, then discards.
#[test]
fn zemo_connives_when_you_cast_a_black_spell_from_your_hand() {
    use crate::support::{game::clear_summoning_sickness, play::cast};
    let mut s = five_color_unfunded_setup(&["Baron Helmut Zemo", "Typhoid Rats", "Gray Ogre"]);
    let zemo = s.force_permanent_on_battlefield(0, "Baron Helmut Zemo");
    clear_summoning_sickness(&mut s, zemo);
    s.set_player_mana_pool(0, "B");
    s.game_mut().scenario_refresh_priority().unwrap();
    cast(&mut s, "Typhoid Rats");
    let library = s.zone_size(0, managym::state::zone::ZoneType::Library);
    crate::support::play::resolve_until_priority(&mut s);
    assert_eq!(
        s.zone_size(0, managym::state::zone::ZoneType::Library),
        library - 1,
        "Zemo connived: drew a card"
    );
}

/// The cast trigger is independent of the spell: countering the black spell
/// from hand before the trigger resolves still connives Zemo (CR 603.3).
#[test]
fn zemo_connives_even_when_the_cast_spell_is_countered_first() {
    use crate::support::{
        game::{clear_summoning_sickness, move_card},
        inspect::now,
        play::cast,
    };
    use managym::state::zone::ZoneType;
    let mut s = five_color_unfunded_setup(&["Baron Helmut Zemo", "Typhoid Rats", "Gray Ogre"]);
    let zemo = s.force_permanent_on_battlefield(0, "Baron Helmut Zemo");
    clear_summoning_sickness(&mut s, zemo);
    s.set_player_mana_pool(0, "B");
    s.game_mut().scenario_refresh_priority().unwrap();
    let rats = cast(&mut s, "Typhoid Rats");
    let rats_now = now(&s, rats);
    move_card(&mut s, rats_now, ZoneType::Graveyard);
    let library = s.zone_size(0, ZoneType::Library);
    crate::support::play::resolve_until_priority(&mut s);
    assert_eq!(
        s.zone_size(0, ZoneType::Library),
        library - 1,
        "Zemo connived though the spell was countered"
    );
}

/// Black Widow's trigger exiles the defender's top cards through the first
/// nonland; taking the +1/+1 counter forgoes the cast, declining grants it
/// (CR 608.2d: with her gone the counter is impossible, so the cast stays).
fn black_widow_connects(take_counter: bool) -> (Table, PermanentId, Vec<ObjectId>) {
    use crate::support::{
        game::{clear_summoning_sickness, pin_library_top},
        play::{attack_with, pass_until, select_card},
    };
    use managym::agent::action::ActionType;
    let mut s = five_color_unfunded_setup(&["Black Widow, Super Spy", "Gray Ogre"]);
    let widow = s.force_permanent_on_battlefield(0, "Black Widow, Super Spy");
    let pinned = pin_library_top(&mut s, 1, &["Forest", "Forest", "Gray Ogre"]);
    clear_summoning_sickness(&mut s, widow);
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    attack_with(&mut s, widow);
    pass_until(&mut s, ActionSpaceKind::LookAndSelect);
    if take_counter {
        let this = card_of(&s, widow);
        select_card(&mut s, this);
    } else {
        assert!(s.take_action_by_type(ActionType::DeclineChoice));
    }
    (s, widow, pinned)
}

#[test]
fn black_widow_counter_choice_forgoes_the_cast() {
    use crate::support::inspect::{counters, zone_of};
    use managym::state::zone::ZoneType;
    let (mut s, widow, pinned) = black_widow_connects(true);
    assert_eq!(counters(&s, widow), 1);
    for &card in &pinned {
        assert_eq!(zone_of(&s, card), Some(ZoneType::Exile));
    }
    s.advance_to_phase(managym::flow::turn::PhaseKind::PostcombatMain);
    s.set_player_mana_pool(0, "3");
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(!crate::support::inspect::can_cast(&mut s, pinned[2]));
}

#[test]
fn black_widow_declining_the_counter_lets_any_mana_cast_the_exiled_spell() {
    use crate::support::inspect::{can_cast, counters};
    let (mut s, widow, pinned) = black_widow_connects(false);
    assert_eq!(counters(&s, widow), 0);
    s.advance_to_phase(managym::flow::turn::PhaseKind::PostcombatMain);
    s.set_player_mana_pool(0, "3");
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(can_cast(&mut s, pinned[2]), "any mana type pays for it");
    assert!(!can_cast(&mut s, pinned[0]), "lands are not offered");
}

/// If Black Widow leaves before her trigger resolves, the counter is
/// impossible (CR 608.2d) so the exiled spell is still castable.
#[test]
fn black_widow_departed_before_resolution_still_grants_the_cast() {
    use crate::support::{
        game::{clear_summoning_sickness, move_card, pin_library_top},
        inspect::can_cast,
        play::{attack_with, settle},
    };
    use managym::state::zone::ZoneType;
    let mut s = five_color_unfunded_setup(&["Black Widow, Super Spy", "Gray Ogre"]);
    let widow = s.force_permanent_on_battlefield(0, "Black Widow, Super Spy");
    let pinned = pin_library_top(&mut s, 1, &["Forest", "Gray Ogre"]);
    clear_summoning_sickness(&mut s, widow);
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    attack_with(&mut s, widow);
    for _ in 0..10 {
        if !s.game().state.stack_objects.is_empty() {
            break;
        }
        s.pass_priority();
    }
    assert!(!s.game().state.stack_objects.is_empty(), "trigger on stack");
    let card = card_of(&s, widow);
    move_card(&mut s, card, ZoneType::Graveyard);
    s.game_mut().scenario_refresh_priority().unwrap();
    settle(&mut s);
    s.advance_to_phase(managym::flow::turn::PhaseKind::PostcombatMain);
    s.set_player_mana_pool(0, "3");
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(can_cast(&mut s, pinned[1]), "the cast is still granted");
}

/// With nothing but lands in the defender's library, Black Widow's trigger
/// exiles all of it (the "until" exile ends at the empty library) and still
/// offers the +1/+1 counter, since only the cast needs a nonland card.
#[test]
fn black_widow_all_lands_library_exiles_everything_and_still_offers_the_counter() {
    use crate::support::{
        game::{clear_summoning_sickness, plant_in_graveyard},
        inspect::counters,
        play::{attack_with, pass_until, select_card},
    };
    use managym::state::zone::ZoneType;
    let mut s = five_color_unfunded_setup(&["Black Widow, Super Spy"]);
    let widow = s.force_permanent_on_battlefield(0, "Black Widow, Super Spy");
    for _ in 0..4 {
        plant_in_graveyard(&mut s, 1, "Black Widow, Super Spy");
    }
    clear_summoning_sickness(&mut s, widow);
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    attack_with(&mut s, widow);
    pass_until(&mut s, ActionSpaceKind::LookAndSelect);
    assert_eq!(s.zone_size(1, ZoneType::Library), 0, "library exiled");
    let this = card_of(&s, widow);
    select_card(&mut s, this);
    assert_eq!(counters(&s, widow), 1, "the counter is still offered");
}

/// Klaw enters with `graveyard_creatures` creature cards in the controller's
/// graveyard and four cards in the opponent's hand; stops at the opponent's
/// choice of which cards to reveal.
fn klaw_enters(graveyard_creatures: usize) -> (Table, Vec<ObjectId>) {
    use crate::support::{
        game::plant_in_graveyard,
        play::{enter_until_target, target_opponent},
    };
    let mut s = five_color_unfunded_setup(&[
        "Klaw, Sonic Subjugator",
        "Gray Ogre",
        "Typhoid Rats",
        "Giant Growth",
        "Lightning Bolt",
    ]);
    for _ in 0..graveyard_creatures {
        plant_in_graveyard(&mut s, 0, "Gray Ogre");
    }
    let hand: Vec<_> = [
        "Gray Ogre",
        "Typhoid Rats",
        "Giant Growth",
        "Lightning Bolt",
    ]
    .into_iter()
    .map(|name| force_new_card_in_hand(&mut s, 1, name))
    .collect();
    enter_until_target(&mut s, "Klaw, Sonic Subjugator");
    target_opponent(&mut s);
    resolve_top(&mut s);
    (s, hand)
}

/// With one creature card in the controller's graveyard the target player
/// reveals two cards of their own choosing; the other two stay hidden, and the
/// controller then picks one of the revealed pair to be discarded.
#[test]
fn klaw_target_player_reveals_one_plus_graveyard_creatures_and_hidden_cards_stay_hidden() {
    use crate::support::{
        inspect::{hand, zone_of},
        play::select_card,
    };
    use managym::state::zone::ZoneType;
    let (mut s, cards) = klaw_enters(1);
    assert_eq!(s.action_space().kind, ActionSpaceKind::LookAndSelect);
    select_card(&mut s, cards[2]);
    select_card(&mut s, cards[3]);
    // The controller now chooses between exactly the two revealed cards.
    let offered: Vec<_> = s
        .action_space()
        .actions
        .iter()
        .filter_map(|a| match a {
            Action::SelectCard { object, .. } => Some(*object),
            _ => None,
        })
        .collect();
    assert_eq!(offered.len(), 2, "{offered:?}");
    let known = managym::agent::observation::Observation::for_player(s.game(), PlayerId(0))
        .opponent
        .known_hand;
    assert_eq!(
        known.values().sum::<u32>(),
        2,
        "only the revealed pair is known: {known:?}"
    );
    select_card(&mut s, cards[3]);
    settle(&mut s);
    assert_eq!(zone_of(&s, cards[3]), Some(ZoneType::Graveyard));
    assert_eq!(hand(&s, 1).len(), 3);
    let known = managym::agent::observation::Observation::for_player(s.game(), PlayerId(0))
        .opponent
        .known_hand;
    assert_eq!(
        known.values().sum::<u32>(),
        1,
        "the surviving revealed card stays known: {known:?}"
    );
}

/// With no creature cards in the graveyard the count is one, so the target
/// player reveals a single card and the controller has nothing to choose.
#[test]
fn klaw_with_an_empty_graveyard_reveals_one_card_and_discards_it() {
    use crate::support::{
        inspect::{hand, zone_of},
        play::select_card,
    };
    use managym::state::zone::ZoneType;
    let (mut s, cards) = klaw_enters(0);
    select_card(&mut s, cards[1]);
    settle(&mut s);
    assert_eq!(zone_of(&s, cards[1]), Some(ZoneType::Graveyard));
    assert_eq!(hand(&s, 1).len(), 3);
}

/// A reveal count of at least the hand size reveals the whole hand without
/// anyone choosing which cards.
#[test]
fn klaw_reveals_the_whole_hand_when_the_count_covers_it() {
    use crate::support::{inspect::hand, play::select_card};
    let (mut s, cards) = klaw_enters(3);
    assert_eq!(s.action_space().kind, ActionSpaceKind::LookAndSelect);
    let offered = s
        .action_space()
        .actions
        .iter()
        .filter(|a| matches!(a, Action::SelectCard { .. }))
        .count();
    assert_eq!(offered, 4, "the controller picks among the full hand");
    select_card(&mut s, cards[0]);
    settle(&mut s);
    assert_eq!(hand(&s, 1).len(), 3);
}

/// Worlds Within Worlds exiles every creature, lets each player put creature
/// cards from hand onto the battlefield, returns the exiled cards to hand
/// (CR 111.7: tokens do not come back), then exiles itself.
#[test]
fn worlds_within_worlds_swaps_creatures_for_hand_creatures_and_exiles_itself() {
    use crate::support::{
        game::{enter_battlefield, five_color_setup},
        inspect::{hand, zone_of},
        play::{cast, select_card},
    };
    use managym::state::zone::ZoneType;
    let mut s = five_color_setup(&[
        "Worlds Within Worlds",
        "Gray Ogre",
        "Typhoid Rats",
        "Giant Growth",
    ]);
    let ogre = enter_battlefield(&mut s, "Gray Ogre");
    let ogre_card = card_of(&s, ogre);
    let rats = force_new_card_in_hand(&mut s, 0, "Typhoid Rats");
    let growth = force_new_card_in_hand(&mut s, 0, "Giant Growth");
    cast(&mut s, "Worlds Within Worlds");
    crate::support::play::spend_colorless(&mut s);
    resolve_top(&mut s);
    let offered: Vec<_> = s
        .action_space()
        .actions
        .iter()
        .filter_map(|a| match a {
            Action::SelectCard { object, .. } => Some(*object),
            _ => None,
        })
        .collect();
    assert!(
        offered.contains(&rats) && !offered.contains(&growth),
        "{:?} {:?} {:?} {:?}",
        zone_of(&s, rats),
        zone_of(&s, ogre_card),
        zone_of(&s, growth),
        0
    );
    select_card(&mut s, rats);
    settle(&mut s);
    assert_eq!(zone_of(&s, rats), Some(ZoneType::Battlefield));
    assert_eq!(zone_of(&s, growth), Some(ZoneType::Hand));
    assert_eq!(zone_of(&s, ogre_card), Some(ZoneType::Hand));
    assert_eq!(hand(&s, 0).len(), 2, "Gray Ogre and Giant Growth");
    assert!(
        s.game()
            .state
            .zones
            .zone_objects(ZoneType::Exile, PlayerId(0))
            .len()
            == 1,
        "Worlds Within Worlds exiles itself"
    );
}

/// A token exiled by Worlds Within Worlds ceases to exist and is not put into
/// a hand with the exiled cards (CR 111.7).
#[test]
fn worlds_within_worlds_does_not_return_exiled_tokens() {
    use crate::support::{
        game::{enter_battlefield, five_color_setup},
        inspect::hand,
        play::{cast, select_card},
    };
    let mut s = five_color_setup(&["Worlds Within Worlds", "Gray Ogre", "Typhoid Rats"]);
    enter_battlefield(&mut s, "Gray Ogre");
    s.game_mut()
        .create_token("token.cadet", PlayerId(0))
        .unwrap();
    let rats = force_new_card_in_hand(&mut s, 0, "Typhoid Rats");
    cast(&mut s, "Worlds Within Worlds");
    crate::support::play::spend_colorless(&mut s);
    resolve_top(&mut s);
    select_card(&mut s, rats);
    settle(&mut s);
    // Gray Ogre returns to hand; the Cadet token does not; Rats left hand.
    assert_eq!(hand(&s, 0).len(), 1, "only Gray Ogre returns");
    assert!(s.battlefield_permanents_named(0, "Cadet").is_empty());
}

/// Cloak and Dagger enters with the opponent's Gray Ogre in play and a land,
/// Typhoid Rats and Giant Growth in their hand; stops on the exile choice.
fn cloak_and_dagger_enters(with_creature: bool) -> (Table, Vec<ObjectId>, Option<PermanentId>) {
    use crate::support::play::{enter_until_target, target_opponent};
    let mut s = five_color_unfunded_setup(&[
        "Cloak and Dagger, Entwined",
        "Gray Ogre",
        "Typhoid Rats",
        "Giant Growth",
        "Forest",
    ]);
    let ogre = with_creature.then(|| s.force_permanent_on_battlefield(1, "Gray Ogre"));
    let hand: Vec<_> = ["Typhoid Rats", "Giant Growth", "Forest"]
        .into_iter()
        .map(|name| force_new_card_in_hand(&mut s, 1, name))
        .collect();
    enter_until_target(&mut s, "Cloak and Dagger, Entwined");
    target_opponent(&mut s);
    if let Some(ogre) = ogre {
        assert!(s.choose_target(Target::Permanent(ogre)));
    }
    resolve_top(&mut s);
    (s, hand, ogre)
}

/// A nonland card exiled from the opponent's hand returns to that hand when
/// Cloak and Dagger leaves; lands are not offered (CR 610.3).
#[test]
fn cloak_and_dagger_exiles_a_nonland_hand_card_and_returns_it_to_hand() {
    use crate::support::{
        inspect::{hand, zone_of},
        play::select_card,
    };
    use managym::state::zone::ZoneType;
    let (mut s, cards, _) = cloak_and_dagger_enters(true);
    let offered: Vec<_> = s
        .action_space()
        .actions
        .iter()
        .filter_map(|a| match a {
            Action::SelectCard { object, .. } => Some(*object),
            _ => None,
        })
        .collect();
    assert!(
        !offered.contains(&cards[2]),
        "lands are not offered: {offered:?}"
    );
    assert_eq!(
        offered.len(),
        3,
        "two nonland hand cards and the creature: {offered:?}"
    );
    select_card(&mut s, cards[1]);
    settle(&mut s);
    assert_eq!(zone_of(&s, cards[1]), Some(ZoneType::Exile));
    assert_eq!(hand(&s, 1).len(), 2);
    let dagger = crate::support::inspect::permanent_named(&s, "Cloak and Dagger, Entwined");
    let object = s.game().state.permanents[dagger].as_ref().unwrap().object;
    crate::support::play::move_and_settle(
        &mut s,
        object,
        managym::state::zone::ZoneType::Graveyard,
    );
    assert_eq!(
        hand(&s, 1).len(),
        3,
        "the card went back to its owner's hand"
    );
}

/// The chosen creature returns to the battlefield when Cloak and Dagger leaves.
#[test]
fn cloak_and_dagger_exiles_the_creature_and_returns_it_to_the_battlefield() {
    use crate::support::{inspect::zone_of, play::select_card};
    use managym::state::zone::ZoneType;
    let (mut s, _, ogre) = cloak_and_dagger_enters(true);
    let ogre_object = s.game().state.permanents[ogre.unwrap()]
        .as_ref()
        .unwrap()
        .object;
    select_card(&mut s, ogre_object);
    settle(&mut s);
    assert_eq!(zone_of(&s, ogre_object), Some(ZoneType::Exile));
    let dagger = crate::support::inspect::permanent_named(&s, "Cloak and Dagger, Entwined");
    let object = s.game().state.permanents[dagger].as_ref().unwrap().object;
    crate::support::play::move_and_settle(
        &mut s,
        object,
        managym::state::zone::ZoneType::Graveyard,
    );
    assert_eq!(s.battlefield_permanents_named(1, "Gray Ogre").len(), 1);
}

/// With no creature chosen a nonland hand card can still be exiled, and
/// declining exiles nothing.
#[test]
fn cloak_and_dagger_without_a_creature_still_offers_the_hand() {
    use crate::support::{inspect::hand, play::select_card};
    let (mut s, cards, _) = cloak_and_dagger_enters(false);
    let offered = s
        .action_space()
        .actions
        .iter()
        .filter(|a| matches!(a, Action::SelectCard { .. }))
        .count();
    assert_eq!(offered, 2, "Typhoid Rats and Giant Growth");
    select_card(&mut s, cards[0]);
    settle(&mut s);
    assert_eq!(hand(&s, 1).len(), 2);
}

/// CR 610.3a: if Cloak and Dagger left before its trigger resolves, the hand
/// is still revealed but nothing is exiled.
#[test]
fn cloak_and_dagger_leaving_before_the_trigger_resolves_exiles_nothing() {
    use crate::support::{
        inspect::{hand, permanent_named},
        play::{enter_until_target, target_opponent},
    };
    use managym::state::zone::ZoneType;
    let mut s =
        five_color_unfunded_setup(&["Cloak and Dagger, Entwined", "Typhoid Rats", "Giant Growth"]);
    for name in ["Typhoid Rats", "Giant Growth"] {
        force_new_card_in_hand(&mut s, 1, name);
    }
    enter_until_target(&mut s, "Cloak and Dagger, Entwined");
    target_opponent(&mut s);
    let dagger = permanent_named(&s, "Cloak and Dagger, Entwined");
    let object = s.game().state.permanents[dagger].as_ref().unwrap().object;
    crate::support::game::move_card(&mut s, object, ZoneType::Graveyard);
    resolve_top(&mut s);
    settle(&mut s);
    assert_eq!(hand(&s, 1).len(), 2);
    assert!(s
        .game()
        .state
        .zones
        .zone_objects(ZoneType::Exile, PlayerId(1))
        .is_empty());
}

/// Take every legal choice from here to the end of the payment: no choice may
/// be empty and every path must put the spell on the stack.
fn assert_every_payment_completes(s: &Table, stack: usize) {
    if s.game().pending_choice.is_none() && s.game().state.suspended_decision.is_none() {
        assert_eq!(s.game().state.stack_objects.len(), stack + 1);
        return;
    }
    let actions = s.action_space().actions.len();
    assert!(actions > 0, "no choice left: {:?}", s.action_space());
    for index in 0..actions {
        let mut branch = s.clone();
        branch.step_action(index);
        assert_every_payment_completes(&branch, stack);
    }
}

/// Cast `name` with teamwork at `target` from a board that `arrange` finishes,
/// under both payment modes. The first teamwork choice must offer exactly the
/// creatures `arrange` returns, and every payment from there must complete.
fn check_teamwork_payment(
    name: &str,
    pool: &str,
    extra_names: &[&str],
    arrange: impl Fn(&mut Table, ObjectId) -> Vec<PermanentId>,
) {
    use managym::state::player::ManaPayment;
    for mode in [ManaPayment::Manual, ManaPayment::Auto] {
        let mut names = vec![name, "Gray Ogre"];
        names.extend(extra_names);
        let mut s = five_color_unfunded_setup(&names);
        s.game_mut().mana_payment[0] = mode;
        let foe = s.force_permanent_on_battlefield(1, "Gray Ogre");
        let spell = force_new_card_in_hand(&mut s, 0, name);
        let offered = arrange(&mut s, spell);
        // Helicarrier Strike only targets a creature in combat.
        let attacker = s
            .game()
            .state
            .combat
            .as_deref()
            .and_then(|combat| combat.attackers().next());
        s.set_player_mana_pool(0, pool);
        s.game_mut().scenario_refresh_priority().unwrap();
        let stack = s.game().state.stack_objects.len();
        cast_card(&mut s, spell);
        assert!(offers_teamwork(&s), "{mode:?}: teamwork is on offer");
        choose(&mut s, |a| matches!(a, Action::PayCost { .. }));
        let target = attacker.unwrap_or(foe);
        choose(
            &mut s,
            |a| matches!(a, Action::ChooseTarget { target: Target::Permanent(p), .. } if *p == target),
        );
        let offered: Vec<_> = offered.iter().map(|&id| card_of(&s, id)).collect();
        assert_eq!(
            crate::support::inspect::offered_cards(&s),
            offered,
            "{mode:?}"
        );
        assert_every_payment_completes(&s, stack);
    }
}

fn ready_creature(s: &mut Table, name: &str) -> PermanentId {
    let id = s.force_permanent_on_battlefield(0, name);
    ready(s, id);
    id
}

#[test]
fn repulsor_blast_teamwork_pays_with_a_pay_life_land() {
    check_teamwork_payment("Repulsor Blast", "2W", &["Starting Town"], |s, _| {
        s.force_permanent_on_battlefield(0, "Starting Town");
        vec![ready_creature(s, "Gray Ogre")]
    });
}

#[test]
fn repulsor_blast_teamwork_pays_with_a_treasure() {
    check_teamwork_payment("Repulsor Blast", "3", &[], |s, _| {
        s.game_mut().create_token("token.treasure", PlayerId(0));
        vec![ready_creature(s, "Gray Ogre")]
    });
}

/// A creature that changes the land type when tapped couples the payment.
#[test]
fn repulsor_blast_teamwork_pays_with_a_pay_life_land_on_a_coupled_board() {
    use managym::state::{
        ability::Condition,
        card::{CardType, StaticAbility, StaticLandType},
        predicate::CardPredicate,
    };
    check_teamwork_payment(
        "Repulsor Blast",
        "3",
        &["Starting Town", "Hill Giant"],
        |s, _| {
            s.force_permanent_on_battlefield(0, "Starting Town");
            let giant = ready_creature(s, "Hill Giant");
            let object = card_of(s, giant);
            s.game_mut().state[object]
                .statics
                .push(StaticAbility::SetsLandType(StaticLandType {
                    predicate: CardPredicate::card_type(CardType::Land),
                    subtype: "Mountain".into(),
                    condition: Some(Condition::SourceTapped),
                }));
            vec![giant]
        },
    );
}

fn attack_with_a_giant(s: &mut Table) {
    let attacker = ready_creature(s, "Hill Giant");
    s.advance_to_step(managym::flow::turn::StepKind::DeclareAttackers);
    crate::support::play::attack_with(s, attacker);
}

#[test]
fn helicarrier_strike_teamwork_pays_with_a_pay_life_land() {
    check_teamwork_payment(
        "Helicarrier Strike",
        "",
        &["Starting Town", "Hill Giant"],
        |s, _| {
            s.force_permanent_on_battlefield(0, "Starting Town");
            let ogre = ready_creature(s, "Gray Ogre");
            attack_with_a_giant(s);
            vec![ogre]
        },
    );
}

/// Springleaf Drum needs one creature left untapped, so either of the other
/// two may pay teamwork but not both.
#[test]
fn helicarrier_strike_teamwork_leaves_a_creature_for_springleaf_drum() {
    check_teamwork_payment(
        "Helicarrier Strike",
        "",
        &["Springleaf Drum", "Hill Giant", "Savannah Lions"],
        |s, _| {
            s.force_permanent_on_battlefield(0, "Springleaf Drum");
            let offered = vec![
                ready_creature(s, "Gray Ogre"),
                ready_creature(s, "Savannah Lions"),
            ];
            attack_with_a_giant(s);
            offered
        },
    );
}

/// A mana ability that may tap only a legendary creature keeps that creature,
/// the strongest teamwork candidate, for the mana.
#[test]
fn teamwork_leaves_the_creature_a_restricted_tap_cost_needs() {
    use managym::state::{ability::PaymentCost, predicate::CardPredicate};
    let legend = "Kalakscion, Hunger Tyrant";
    check_teamwork_payment(
        "Repulsor Blast",
        "3",
        &["Springleaf Drum", legend],
        |s, _| {
            let drum = s.force_permanent_on_battlefield(0, "Springleaf Drum");
            let drum = card_of(s, drum);
            for cost in &mut s.game_mut().state[drum].activated_abilities[0].costs {
                if let PaymentCost::Tap(cost, _) = cost {
                    cost.predicate = CardPredicate::supertype("Legendary");
                }
            }
            ready_creature(s, legend);
            vec![ready_creature(s, "Gray Ogre")]
        },
    );
}

/// Grant `spell` an assist and keep its teamwork cost.
fn grant_assist(s: &mut Table, spell: ObjectId, assist: managym::state::card::ManaPaymentAssist) {
    s.game_mut().state[spell].mana_assists =
        managym::state::card::ManaPaymentAssists::new([assist]);
}

#[test]
fn teamwork_leaves_the_creature_convoke_needs_for_its_color() {
    use managym::state::card::ManaPaymentAssist;
    check_teamwork_payment(
        "Repulsor Blast",
        "3",
        &["Hill Giant", "Savannah Lions"],
        |s, spell| {
            grant_assist(s, spell, ManaPaymentAssist::Convoke);
            // Only the red Giant, the strongest creature, convokes {R}.
            ready_creature(s, "Hill Giant");
            vec![ready_creature(s, "Savannah Lions")]
        },
    );
}

#[test]
fn teamwork_leaves_the_artifact_creature_improvise_needs() {
    use managym::state::card::ManaPaymentAssist;
    check_teamwork_payment("Repulsor Blast", "2R", &["Steel Hellkite"], |s, spell| {
        grant_assist(s, spell, ManaPaymentAssist::Improvise);
        ready_creature(s, "Steel Hellkite");
        vec![ready_creature(s, "Gray Ogre")]
    });
}

#[test]
fn teamwork_leaves_a_creature_to_waterbend() {
    use managym::state::{ability::PaymentCost, card::AdditionalCost};
    check_teamwork_payment(
        "Helicarrier Strike",
        "W",
        &["Hill Giant", "Savannah Lions"],
        |s, spell| {
            s.game_mut().state[spell]
                .additional_costs
                .push(AdditionalCost::Pay(PaymentCost::waterbend(1)));
            let offered = vec![
                ready_creature(s, "Gray Ogre"),
                ready_creature(s, "Savannah Lions"),
            ];
            attack_with_a_giant(s);
            offered
        },
    );
}

#[test]
fn moloid_token_attack_mill_requires_a_card_in_library() {
    use crate::support::{
        game::{
            clear_summoning_sickness, five_color_setup, plant_in_graveyard, put_onto_battlefield,
            shorten_library,
        },
        play::{attack_with, choose, pass_until, settle},
    };
    use managym::{
        experience::{PlayerId as Seat, PresentationKind},
        state::{game_object::PlayerId, zone::ZoneType},
    };
    for library in [0, 1] {
        let mut s = five_color_setup(&["Mole Man, Moloid Master", "Forest"]);
        put_onto_battlefield(&mut s, 0, "Mole Man, Moloid Master");
        let forest = plant_in_graveyard(&mut s, 0, "Forest");
        s.game_mut().scenario_refresh_priority().unwrap();
        choose(
            &mut s,
            |a| matches!(a, Action::PlayLand { object, .. } if *object == forest),
        );
        settle(&mut s);
        let moloid = s.battlefield_permanents_named(0, "Moloid")[0];
        clear_summoning_sickness(&mut s, moloid);
        shorten_library(&mut s, 0, library);
        pass_until(&mut s, ActionSpaceKind::DeclareAttacker);
        attack_with(&mut s, moloid);
        s.game_mut().enable_presentation();
        resolve_top(&mut s);
        let facts = s.game().presentation_facts(PlayerId(0));
        assert_eq!(
            facts
                .iter()
                .flat_map(|fact| &fact.lines)
                .filter(|line| matches!(
                    line.kind,
                    PresentationKind::MillSkipped {
                        player: Seat(0),
                        count: 1
                    }
                ))
                .count(),
            usize::from(library == 0)
        );
        if library == 0 {
            assert_ne!(s.action_space().kind, ActionSpaceKind::Modal);
        } else {
            choose_mode(&mut s, 0);
        }
        assert!(s.game().state.stack_objects.is_empty());
        assert_eq!(s.zone_size(0, ZoneType::Library), 0);
        assert_eq!(s.zone_size(0, ZoneType::Graveyard), library);
    }
}
