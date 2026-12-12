//! Tests for cards filed in `src/chk.rs`, in card order.

use crate::support::{
    game::{
        clear_summoning_sickness, five_color_setup, five_color_unfunded_setup,
        force_new_card_in_hand, move_to_hand, plant_in_graveyard, Scenario,
    },
    inspect::{assert_choice_contract, card_of, permanent, permanent_named, tapped, zone_of},
    play::{
        activate, activate_card, attack_with, cast, cast_card, castable, choose, choose_mode,
        resolve_top, settle, spend_colorless, target_opponent,
    },
};
use managym::{
    agent::action::{Action, ActionSpaceKind},
    flow::turn::{AdditionalCombat, StepKind},
    state::{
        ability::{Effect, PaymentCost},
        card::{ActivatedAbilityDefinition, CardType},
        game_object::{ObjectId, PermanentId, PlayerId},
        mana::Mana,
        payment::How,
        zone::ZoneType,
    },
};

fn pool(s: &Scenario, player: usize) -> &Mana {
    &s.game().state.players[player].mana_pool
}

/// Heartbeat of Spring with only `lands` producing mana for player 0.
fn heartbeat_setup(heartbeat_controller: usize, lands: &[&str]) -> (Scenario, Vec<PermanentId>) {
    let mut names = vec![
        "Heartbeat of Spring",
        "Badgermole Cub",
        "Hermitic Herbalist",
    ];
    names.extend(lands.iter().filter(|name| !is_basic(name)));
    let mut s = five_color_unfunded_setup(&names);
    for permanent in s.game_mut().state.permanents.iter_mut().flatten() {
        permanent.tapped = true;
    }
    s.force_permanent_on_battlefield(heartbeat_controller, "Heartbeat of Spring");
    let lands = lands
        .iter()
        .map(|name| s.force_permanent_on_battlefield(0, name))
        .collect();
    (s, lands)
}

fn is_basic(name: &str) -> bool {
    ["Plains", "Island", "Swamp", "Mountain", "Forest"].contains(&name)
}

/// Give `land` an extra "{T}: Add [mana]" (sacrificing it when asked), a
/// shape no printed land has, to exercise several produced types.
fn add_tap_ability(s: &mut Scenario, land: PermanentId, mana: &str, sacrifice: bool) -> usize {
    let card = card_of(s, land);
    let abilities = &mut s.game_mut().state[card].activated_abilities;
    abilities.push(ActivatedAbilityDefinition {
        costs: if sacrifice {
            vec![
                PaymentCost::source(How::Tapped),
                PaymentCost::source(How::Sacrificed),
            ]
        } else {
            vec![PaymentCost::source(How::Tapped)]
        },
        effects: vec![Effect::add_mana(Mana::parse(mana))],
        ..Default::default()
    });
    abilities.len() - 1
}

/// A single output is chosen automatically when skipping is on.
fn take_single_output(s: &mut Scenario) {
    if s.action_space().kind == ActionSpaceKind::Modal && s.action_space().actions.len() == 1 {
        choose_mode(s, 0);
    }
}

/// One Forest pays {1}{G}: the Heartbeat's {G} joins the Forest's while the
/// spell's cost is paid, either player's Heartbeat adds to the tapping
/// player's pool, and the bonus is not itself a tap.
#[test]
fn cr_605_4a_heartbeat_adds_mana_during_payment() {
    for controller in [0, 1] {
        let (mut s, lands) = heartbeat_setup(controller, &["Forest"]);
        assert_eq!(
            s.game().producible_mana(PlayerId(0)),
            Mana::parse("GG"),
            "controller {controller}"
        );
        let cub = move_to_hand(&mut s, "Badgermole Cub");
        assert!(castable(&mut s, cub), "controller {controller}");
        cast_card(&mut s, cub);
        if s.action_space().kind == ActionSpaceKind::PayOrNot {
            choose(&mut s, |a| matches!(a, Action::PayCost { .. }));
        }
        assert_eq!(
            zone_of(&s, cub),
            Some(ZoneType::Stack),
            "controller {controller}"
        );
        assert!(tapped(&s, lands[0]));
        assert_eq!(pool(&s, 0).total(), 0);
        assert_eq!(
            pool(&s, 1).total(),
            0,
            "the bonus never goes to its controller"
        );
    }
}

/// The bonus copies the type the ability actually produced: the chosen half
/// of a dual land, and colorless.
#[test]
fn heartbeat_of_spring_copies_the_chosen_or_colorless_type() {
    let (mut s, lands) = heartbeat_setup(1, &["North Pole Gates"]);
    s.allow_priority_floats();
    activate(&mut s, lands[0], 1);
    choose_mode(&mut s, 1);
    assert_eq!(*pool(&s, 0), Mana::parse("UU"));

    let (mut s, _) = heartbeat_setup(0, &["Jasmine Dragon Tea Shop"]);
    s.allow_priority_floats();
    assert_eq!(s.game().producible_mana(PlayerId(0)), Mana::parse("CC"));
}

/// Each Heartbeat is its own triggered mana ability: after a land produces
/// two types, the tapping player chooses each one's type separately, and a
/// choice may differ from the other's.
#[test]
fn two_heartbeats_choose_their_types_separately_after_two_types_are_produced() {
    let (mut s, lands) = heartbeat_setup(0, &["Forest"]);
    s.allow_priority_floats();
    s.force_permanent_on_battlefield(1, "Heartbeat of Spring");
    let ability = add_tap_ability(&mut s, lands[0], "WU", false);
    activate(&mut s, lands[0], ability);
    take_single_output(&mut s);
    assert_eq!(*pool(&s, 0), Mana::parse("WU"));
    for (pick, expected) in [(0, "WUW"), (1, "WUWU")] {
        assert_eq!(s.action_space().kind, ActionSpaceKind::Modal);
        assert_eq!(s.action_space().actions.len(), 2, "W or U");
        choose_mode(&mut s, pick);
        assert_eq!(*pool(&s, 0), Mana::parse(expected));
    }
    assert_eq!(s.action_space().kind, ActionSpaceKind::Priority);
}

/// A land sacrificed to its own mana ability was still tapped for mana: the
/// Heartbeat reads it as it was when tapped.
#[test]
fn heartbeat_of_spring_triggers_for_a_land_sacrificed_in_its_mana_ability() {
    let (mut s, lands) = heartbeat_setup(0, &["Forest"]);
    s.allow_priority_floats();
    let ability = add_tap_ability(&mut s, lands[0], "G", true);
    activate(&mut s, lands[0], ability);
    take_single_output(&mut s);
    assert!(s.game().state.permanents[lands[0]].is_none());
    assert_eq!(*pool(&s, 0), Mana::parse("GG"));
}

/// Triggered mana abilities are read from the board when the mana is
/// produced (CR 106.12a), so a Heartbeat that the mana ability sacrifices
/// before its output is produced adds nothing.
#[test]
fn heartbeat_of_spring_sacrificed_by_the_mana_ability_adds_nothing() {
    let (mut s, _) = heartbeat_setup(0, &[]);
    s.allow_priority_floats();
    let source = permanent_named(&s, "Heartbeat of Spring");
    let heartbeat = card_of(&s, source);
    // The same permanent qualifies as the tapped land and supplies the trigger.
    s.game_mut().state[heartbeat]
        .types
        .types
        .insert(CardType::Land);
    let ability = add_tap_ability(&mut s, source, "G", true);
    activate(&mut s, source, ability);
    take_single_output(&mut s);
    assert_eq!(zone_of(&s, heartbeat), Some(ZoneType::Graveyard));
    assert_eq!(*pool(&s, 0), Mana::parse("G"));
}

/// The bonus type choice names the Heartbeat as its source and the tapped
/// land as context, so it reads apart from the land's own output choice.
#[test]
fn heartbeat_of_spring_type_choice_names_its_source_and_the_tapped_land() {
    let (mut s, lands) = heartbeat_setup(0, &["Forest"]);
    s.allow_priority_floats();
    let ability = add_tap_ability(&mut s, lands[0], "WU", false);
    activate(&mut s, lands[0], ability);
    take_single_output(&mut s);
    let heartbeat = card_of(&s, permanent_named(&s, "Heartbeat of Spring"));
    let definition = |object: ObjectId| Some(s.game().state[object].definition_id.0);
    let frames = s.game().continuation_frames(PlayerId(0));
    let frame = frames
        .iter()
        .find(|frame| frame.kind == 6 && frame.decision == 3)
        .expect("the type choice's obligation frame");
    assert_eq!(frame.source.definition, definition(heartbeat));
    let land = frame.context.as_ref().expect("the tapped land");
    assert_eq!(land.definition, definition(card_of(&s, lands[0])));
    let context = s.game().decision_context(PlayerId(0)).unwrap();
    assert!(context.instruction.contains("triggered mana ability"));
}

/// Tapping a nonland for mana triggers nothing; Badgermole Cub's bonus stays
/// with its own controller's creatures.
#[test]
fn heartbeat_of_spring_ignores_nonlands_and_badgermole_stays_with_its_controller() {
    let (mut s, _) = heartbeat_setup(0, &[]);
    s.allow_priority_floats();
    s.force_permanent_on_battlefield(1, "Badgermole Cub");
    let herbalist = s.force_permanent_on_battlefield(0, "Hermitic Herbalist");
    clear_summoning_sickness(&mut s, herbalist);
    activate(&mut s, herbalist, 0);
    choose_mode(&mut s, 1);
    assert_eq!(*pool(&s, 0), Mana::parse("U"));
}

/// Cast Time Stop from the defending seat over a spell and an activated
/// ability. Cleanup still demands the active player's discard.
#[test]
fn time_stop_exiles_the_stack_during_opposing_combat() {
    let mut s = five_color_unfunded_setup(&[
        "Time Stop",
        "Sundial of the Infinite",
        "Sphinx of the Final Word",
        "Lightning Bolt",
        "Gray Ogre",
    ]);
    let sundial = s.force_permanent_on_battlefield(0, "Sundial of the Infinite");
    s.force_permanent_on_battlefield(0, "Sphinx of the Final Word");
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    clear_summoning_sickness(&mut s, ogre);
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    attack_with(&mut s, ogre);
    assert!(permanent(&s, ogre).attacking);
    s.game_mut()
        .state
        .turn
        .additional_combats
        .push(AdditionalCombat {
            attackers: None,
            followed_by_main: false,
            after_main: false,
        });
    s.game_mut()
        .state
        .turn
        .extra_turns
        .push(managym::flow::turn::ExtraTurn::plain(PlayerId(0)));
    s.set_player_mana_pool(0, "1R");
    s.set_player_mana_pool(1, "4UU");
    let bolt = cast(&mut s, "Lightning Bolt");
    target_opponent(&mut s);
    activate(&mut s, sundial, 0);
    s.pass_priority();
    let stop = force_new_card_in_hand(&mut s, 1, "Time Stop");
    cast_card(&mut s, stop);
    assert_eq!(s.game().state.stack_objects.len(), 3);
    s.game_mut().draw_cards(PlayerId(0), 8);
    let turn = s.game().state.turn.turn_number;
    resolve_top(&mut s);
    assert_eq!(zone_of(&s, stop), Some(ZoneType::Exile));
    assert_eq!(zone_of(&s, bolt), Some(ZoneType::Exile));
    assert!(s.game().state.stack_objects.is_empty());
    assert!(s.game().state.combat.is_none());
    assert!(!permanent(&s, ogre).attacking);
    assert!(s.game().state.turn.additional_combats.is_empty());
    assert_eq!(s.current_step(), StepKind::Cleanup);
    assert_eq!(s.action_space().kind, ActionSpaceKind::Discard);
    assert_eq!(s.action_space().player, Some(PlayerId(0)));
    assert_choice_contract(&s);
    s.step_action(0);
    assert_eq!(s.game().state.turn.turn_number, turn + 1);
    assert_eq!(s.active_player(), 0, "the queued extra turn is preserved");
    s.assert_life(1, 20);
}

/// Unearth's delayed trigger waits for an end step that actually begins.
#[test]
fn time_stop_skips_the_end_step_but_preserves_its_delayed_trigger() {
    let mut s = five_color_setup(&["Time Stop", "Cityscape Leveler"]);
    let leveler = plant_in_graveyard(&mut s, 0, "Cityscape Leveler");
    activate_card(&mut s, leveler, 0);
    spend_colorless(&mut s);
    settle(&mut s);
    cast(&mut s, "Time Stop");
    spend_colorless(&mut s);
    resolve_top(&mut s);
    assert_eq!(s.active_player(), 1);
    assert_eq!(zone_of(&s, leveler), Some(ZoneType::Battlefield));
    s.advance_to_active_step(1, StepKind::End);
    resolve_top(&mut s);
    assert_eq!(zone_of(&s, leveler), Some(ZoneType::Exile));
}

#[test]
fn time_stop_puts_cleanup_discard_triggers_on_the_stack_then_cleans_up_again() {
    use crate::support::{
        inspect::offered_cards,
        play::{pass_until, select_card, spend_colorless},
    };
    use managym::state::player::ManaPayment;

    let mut s = five_color_setup(&["Time Stop", "Tinybones, Bauble Burglar", "Arcane Epiphany"]);
    s.game_mut().mana_payment[0] = ManaPayment::Auto;
    s.force_permanent_on_battlefield(1, "Tinybones, Bauble Burglar");
    let epiphany = force_new_card_in_hand(&mut s, 0, "Arcane Epiphany");
    s.game_mut().draw_cards(PlayerId(0), 7);
    let stop = cast(&mut s, "Time Stop");
    spend_colorless(&mut s);
    resolve_top(&mut s);
    assert_eq!(zone_of(&s, stop), Some(ZoneType::Exile));
    assert_eq!(s.current_step(), StepKind::Cleanup);
    assert!(s.game().state.stack_objects.is_empty());
    assert_eq!(s.action_space().kind, ActionSpaceKind::Discard);
    let discard = offered_cards(&s)
        .into_iter()
        .find(|id| *id != epiphany)
        .unwrap();
    select_card(&mut s, discard);
    assert_eq!(s.action_space().kind, ActionSpaceKind::Priority);
    assert_eq!(s.action_space().player, Some(PlayerId(0)));
    assert_eq!(
        s.game().state.stack_objects.len(),
        1,
        "Tinybones's discard trigger"
    );
    s.set_player_mana_pool(0, "3UU");
    cast_card(&mut s, epiphany);
    resolve_top(&mut s);
    s.assert_zone_size(0, ZoneType::Hand, 9);
    resolve_top(&mut s);
    pass_until(&mut s, ActionSpaceKind::Discard);
    assert_eq!(s.current_step(), StepKind::Cleanup);
    assert_eq!(s.active_player(), 0);
}

#[test]
fn myojin_discard_resumes_each_sampled_hand_and_removes_divinity_once() {
    use crate::support::{
        game::{clear_hand, move_from_library},
        inspect::{counters_of, keywords},
        play::{enter_and_settle, pass_until},
    };
    use managym::{
        possible_worlds::{MaterializeMode, PossibleWorldSpace},
        state::{card::Keyword, permanent::CounterKind},
    };
    let myojin = "Myojin of Night's Reach";
    let mut s = five_color_setup(&[
        myojin,
        "Dryad Militant",
        "Lightning Bolt",
        "Wilt-Leaf Liege",
        "Gray Ogre",
    ]);
    let mut uncast = s.clone();
    enter_and_settle(&mut uncast, myojin);
    let spirit = permanent_named(&uncast, myojin);
    assert_eq!(counters_of(&uncast, spirit, CounterKind::Divinity), 0);
    assert!(!keywords(&uncast, spirit).has(Keyword::Indestructible));

    cast(&mut s, myojin);
    settle(&mut s);
    let spirit = permanent_named(&s, myojin);
    assert_eq!(counters_of(&s, spirit, CounterKind::Divinity), 1);
    assert!(keywords(&s, spirit).has(Keyword::Indestructible));
    for player in 0..2 {
        s.force_permanent_on_battlefield(player, "Dryad Militant");
    }
    clear_hand(&mut s, 1);
    for name in ["Gray Ogre", "Lightning Bolt", "Wilt-Leaf Liege"] {
        move_from_library(&mut s, 1, name, ZoneType::Hand);
    }
    activate(&mut s, spirit, 0);
    assert!(!keywords(&s, spirit).has(Keyword::Indestructible));
    let viewer = PlayerId(0);
    let space = PossibleWorldSpace::for_viewer(s.game(), viewer);
    let materialized = space
        .materialize_index(s.game(), 0, 17, MaterializeMode::RefreshOpponentCommitment)
        .unwrap();
    let mut sampled = s.game().clone();
    sampled.determinize(viewer, 0).unwrap();
    for world in [sampled, materialized] {
        let mut branch = s.clone();
        *branch.game_mut() = world;
        assert_eq!(counters_of(&branch, spirit, CounterKind::Divinity), 0);
        let hand = branch
            .game()
            .state
            .zones
            .zone_objects(ZoneType::Hand, PlayerId(1))
            .to_vec();
        let expected: Vec<_> = hand
            .iter()
            .map(|&object| {
                let row = &branch.game().state[object];
                (
                    object,
                    if row.name == "Wilt-Leaf Liege" {
                        ZoneType::Battlefield
                    } else if row.types.is_instant_or_sorcery() {
                        ZoneType::Exile
                    } else {
                        ZoneType::Graveyard
                    },
                )
            })
            .collect();
        while !branch.game().state.stack_objects.is_empty()
            || branch.action_space().kind == ActionSpaceKind::Modal
        {
            if branch.action_space().kind == ActionSpaceKind::Modal {
                choose_mode(&mut branch, 0);
            } else {
                branch.pass_priority();
            }
        }
        branch.assert_zone_size(1, ZoneType::Hand, 0);
        for (object, zone) in expected {
            assert_eq!(zone_of(&branch, object), Some(zone));
        }
    }

    pass_until(&mut s, ActionSpaceKind::Modal);
    s.assert_zone_size(1, ZoneType::Hand, 3);
    let mut exact = s.clone();
    choose_mode(&mut exact, 1);
    settle(&mut exact);
    exact.assert_zone_size(1, ZoneType::Hand, 0);
    assert_eq!(
        exact
            .battlefield_permanents_named(1, "Wilt-Leaf Liege")
            .len(),
        1
    );
    let paused_space = PossibleWorldSpace::for_viewer(s.game(), viewer);
    assert!(matches!(
        paused_space.materialize_index(s.game(), 0, 17, MaterializeMode::RefreshOpponentCommitment),
        Err(managym::possible_worlds::MaterializeError::UnsupportedActingPrompt)
    ));
    let error = s.game().clone().determinize(viewer, 0).unwrap_err();
    assert!(
        error.to_string().contains("resolving replacements"),
        "unexpected error: {error}"
    );
    s.assert_zone_size(1, ZoneType::Hand, 3);
}

#[test]
fn myojin_discards_two_lieges_into_play_together() {
    use crate::support::{game::move_from_library, inspect::permanent_of};

    let mut s = five_color_setup(&["Myojin of Night's Reach", "Wilt-Leaf Liege", "Gray Ogre"]);
    cast(&mut s, "Myojin of Night's Reach");
    settle(&mut s);
    let myojin = permanent_named(&s, "Myojin of Night's Reach");
    let mine = move_to_hand(&mut s, "Wilt-Leaf Liege");
    let lieges = [(); 2].map(|_| move_from_library(&mut s, 1, "Wilt-Leaf Liege", ZoneType::Hand));
    let ogre = move_from_library(&mut s, 1, "Gray Ogre", ZoneType::Hand);

    activate(&mut s, myojin, 0);
    settle(&mut s);
    assert_eq!(zone_of(&s, mine), Some(ZoneType::Hand));
    s.assert_zone_size(1, ZoneType::Hand, 0);
    assert_eq!(zone_of(&s, ogre), Some(ZoneType::Graveyard));
    for card in lieges {
        let liege = permanent_of(&s, card).unwrap();
        assert_eq!(permanent(&s, liege).controller, PlayerId(1));
        assert_eq!(s.game().characteristics(liege).pt(), (6, 6));
    }
}

#[test]
fn cr_713_8c_otherworldly_journey_returns_both_meld_cards_with_counters() {
    use crate::support::{
        cards::meld_chittering_host,
        game::five_color_setup,
        inspect::{counters, permanent, permanent_of, zone_of},
        play::{cast_card, settle, spend_colorless},
    };
    use managym::{
        flow::turn::StepKind,
        state::{
            game_object::{PlayerId, Target},
            zone::ZoneType,
        },
    };

    let mut s = five_color_setup(&["Graf Rats", "Midnight Scavengers", "Otherworldly Journey"]);
    let (host, cards) = meld_chittering_host(&mut s, 0);
    let journey = crate::support::game::force_new_card_in_hand(&mut s, 1, "Otherworldly Journey");
    s.set_player_mana_pool(1, "1W");
    s.pass_priority();
    cast_card(&mut s, journey);
    assert!(s.choose_target(Target::Permanent(host)));
    spend_colorless(&mut s);
    settle(&mut s);
    for card in cards {
        assert_eq!(zone_of(&s, card), Some(ZoneType::Exile));
    }
    s.advance_to_active_step(0, StepKind::End);
    settle(&mut s);
    for card in cards {
        let returned = permanent_of(&s, card).unwrap();
        assert_eq!(permanent(&s, returned).controller, PlayerId(0));
        assert_eq!(counters(&s, returned), 1);
    }
}

// CR 400.7, 513.2, 704.5m and 704.5n.
#[test]
fn otherworldly_journey_cast_in_end_step_returns_a_new_creature_next_turn() {
    use crate::support::{
        game::set_counters,
        inspect::{counters, permanent_of},
        play::{enter_and_settle, equip_hammer},
    };
    use managym::state::{game_object::Target, permanent::CounterKind};

    let mut s = five_color_setup(&[
        "Otherworldly Journey",
        "Graft Surgeon",
        "Pacifism",
        "Colossus Hammer",
    ]);
    let card = enter_and_settle(&mut s, "Graft Surgeon");
    let surgeon = permanent_of(&s, card).unwrap();
    let old = card_of(&s, surgeon);
    assert_eq!(counters(&s, surgeon), 1);
    set_counters(&mut s, surgeon, CounterKind::PlusOnePlusOne, 4);
    let hammer = s.force_permanent_on_battlefield(0, "Colossus Hammer");
    equip_hammer(&mut s, hammer, surgeon);
    s.set_player_mana_pool(0, "1W");
    let aura = cast(&mut s, "Pacifism");
    assert!(s.choose_target(Target::Permanent(surgeon)));
    spend_colorless(&mut s);
    settle(&mut s);
    assert_eq!(zone_of(&s, aura), Some(ZoneType::Battlefield));
    assert_eq!(permanent(&s, hammer).attached_object(), Some(old));

    s.advance_to_active_step(0, StepKind::End);
    s.set_player_mana_pool(0, "1W");
    cast(&mut s, "Otherworldly Journey");
    assert!(s.choose_target(Target::Permanent(surgeon)));
    settle(&mut s);
    assert_eq!(zone_of(&s, card), Some(ZoneType::Exile));
    assert_eq!(zone_of(&s, aura), Some(ZoneType::Graveyard));
    assert_eq!(permanent(&s, hammer).attached_object(), None);

    s.advance_to_active_step(1, StepKind::Main);
    assert_eq!(zone_of(&s, card), Some(ZoneType::Exile));
    s.advance_to_active_step(1, StepKind::End);
    settle(&mut s);
    let returned = permanent_of(&s, card).unwrap();
    assert_ne!(card_of(&s, returned), old);
    assert_eq!(counters(&s, returned), 2);
    assert_eq!(permanent(&s, hammer).attached_object(), None);
}

#[test]
fn heartbeat_of_spring_does_not_copy_mana_spending_restrictions() {
    use managym::state::mana::ManaRestriction;
    let (mut s, lands) = heartbeat_setup(0, &["Forest"]);
    s.allow_priority_floats();
    let ability = add_tap_ability(&mut s, lands[0], "G", false);
    let object = card_of(&s, lands[0]);
    let restricted =
        Mana::restricted_to(ManaRestriction::ExceptNonartifactSpells, [0, 0, 0, 0, 1, 0]);
    s.game_mut().state[object].activated_abilities[ability].effects =
        vec![Effect::add_mana(restricted.clone())];
    activate(&mut s, lands[0], ability);
    take_single_output(&mut s);
    let mut expected = restricted;
    expected.add(&Mana::parse("G"));
    assert_eq!(pool(&s, 0), &expected);
}

#[test]
fn glimpse_of_nature_draws_for_each_creature_spell_cast_this_turn() {
    let mut s = five_color_setup(&["Glimpse of Nature", "Gray Ogre"]);
    crate::support::play::cast_owned(&mut s, "Glimpse of Nature");
    spend_colorless(&mut s);
    settle(&mut s);
    let hand = s.zone_size(0, managym::state::zone::ZoneType::Hand);
    cast(&mut s, "Gray Ogre");
    spend_colorless(&mut s);
    settle(&mut s);
    assert_eq!(
        s.zone_size(0, managym::state::zone::ZoneType::Hand),
        hand + 1
    );
}

fn land_play_offered(s: &Scenario) -> bool {
    s.action_space()
        .actions
        .iter()
        .any(|a| matches!(a, Action::PlayLand { .. }))
}

#[test]
fn azusa_allows_three_land_plays_and_no_fourth() {
    use crate::support::play::{enter_and_settle, play_land};
    let mut s = five_color_setup(&["Azusa, Lost but Seeking", "Forest", "Island"]);
    enter_and_settle(&mut s, "Azusa, Lost but Seeking");
    s.game_mut().scenario_refresh_priority().unwrap();
    play_land(&mut s, "Forest");
    play_land(&mut s, "Forest");
    let _third = move_to_hand(&mut s, "Island");
    assert!(land_play_offered(&s), "a third land play is allowed");
    play_land(&mut s, "Island");
    let _fourth = move_to_hand(&mut s, "Island");
    assert!(!land_play_offered(&s), "a fourth land play is not allowed");
}

/// Godo's first attack each turn untaps it and every Samurai, then adds a combat phase.
#[test]
fn godo_first_attack_untaps_samurai_and_adds_a_combat_phase() {
    let mut s = five_color_unfunded_setup(&["Godo, Bandit Warlord", "Gilgamesh, Master-at-Arms"]);
    let godo = s.force_permanent_on_battlefield(0, "Godo, Bandit Warlord");
    let isshin = s.force_permanent_on_battlefield(0, "Gilgamesh, Master-at-Arms");
    clear_summoning_sickness(&mut s, godo);
    clear_summoning_sickness(&mut s, isshin);
    s.game_mut().state.permanents[isshin]
        .as_mut()
        .unwrap()
        .tapped = true;
    crate::support::play::pass_until(
        &mut s,
        managym::agent::action::ActionSpaceKind::DeclareAttacker,
    );
    attack_with(&mut s, godo);
    resolve_top(&mut s);
    assert!(!tapped(&s, godo));
    assert!(!tapped(&s, isshin));
    assert_eq!(s.game().state.turn.additional_combats.len(), 1);
}
