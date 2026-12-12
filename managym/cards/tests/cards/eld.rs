//! Tests for cards filed in `src/eld.rs`, in card order.

use crate::support::inspect::permanent_of;
use crate::support::{
    game::{
        five_color_setup, five_color_unfunded_setup, force_new_card_in_hand, move_to_hand, Scenario,
    },
    inspect::{can_cast, counters_of, has_action, library_card, permanent_named, zone_of},
    play::{
        activate, activate_first, cast, cast_card, castable, choose, choose_mode, pass_until,
        play_and_settle, select_card, settle,
    },
};
use managym::{
    agent::action::{Action, ActionSpaceKind},
    flow::turn::StepKind,
    state::{
        ability::{Effect, ObjectSelector, PlayerSelector},
        effect::{EffectDuration, Modification},
        game_object::{ObjectId, PlayerId, Target},
        mana::Mana,
        permanent::CounterKind,
        predicate::CardPredicate,
        zone::ZoneType,
    },
};

#[test]
fn giant_killer_uses_its_creature_face_in_the_graveyard_and_as_a_creature_spell() {
    use crate::support::{
        game::{move_card, pin_top, response_priority_setup},
        inspect::{now, top_spell},
        play::cast_profile,
    };
    use managym::state::{card::SpellProfile, mana::Color};

    let bird = "Most Decrepit Old Bird";
    let mut s = response_priority_setup(&["Giant Killer", bird, "Think Twice"]);
    s.set_player_mana_pool(0, "1U");
    let milled = pin_top(
        &mut s,
        &["Giant Killer", "Think Twice", "Island", "Mountain"],
    );
    let bird = move_to_hand(&mut s, bird);
    cast_profile(&mut s, bird, SpellProfile::Adventure);
    settle(&mut s);
    assert_eq!(zone_of(&s, milled[1]), Some(ZoneType::Hand));
    let assert_creature = |s: &Scenario, zone| {
        assert_eq!(zone_of(s, milled[0]), Some(zone));
        let shown = &s.game().state[now(s, milled[0])];
        assert_eq!(shown.name, "Giant Killer");
        assert!(shown.types.is_creature());
        assert_eq!(shown.colors(), [Color::White].into_iter().collect());
        assert_eq!(shown.mana_value_with_x(0), 1);
    };
    assert_creature(&s, ZoneType::Graveyard);
    let in_hand = move_card(&mut s, milled[0], ZoneType::Hand);
    assert_creature(&s, ZoneType::Hand);
    s.set_player_mana_pool(0, "W");
    cast_profile(&mut s, in_hand, SpellProfile::Front);
    assert_eq!(top_spell(&s).profile, SpellProfile::Front);
    assert_creature(&s, ZoneType::Stack);
    settle(&mut s);
    assert_creature(&s, ZoneType::Battlefield);
}

#[test]
fn fetch_lands_have_distinct_entry_and_life_rules() {
    use managym::flow::event::GameEvent;

    for (name, forests, tapped, life) in [
        ("Fabled Passage", 2, true, 20),
        ("Fabled Passage", 3, false, 20),
        ("Prismatic Vista", 0, false, 19),
    ] {
        let mut s = five_color_setup(&[name]);
        for _ in 0..forests {
            s.force_permanent_on_battlefield(0, "Forest");
        }
        play_and_settle(&mut s, name);
        let source = permanent_named(&s, name);
        activate_first(&mut s, source);
        pass_until(&mut s, ActionSpaceKind::LookAndSelect);
        let found = library_card(&s, 0, "Forest");
        select_card(&mut s, found);
        settle(&mut s);
        let id = permanent_of(&s, found).unwrap();
        assert_eq!(
            s.game().state.permanents[id].as_ref().unwrap().tapped,
            tapped
        );
        let untapped_after_entry = s.game().state.events.iter().any(
            |event| matches!(event, GameEvent::PermanentUntapped { permanent } if *permanent == id),
        );
        assert_eq!(untapped_after_entry, name == "Fabled Passage" && !tapped);
        assert_eq!(s.game().state.players[0].life, life);
        assert!(s.battlefield_permanents_named(0, name).is_empty());
    }
}

#[test]
fn return_of_the_wildspeaker_reads_and_pumps_only_non_humans() {
    use crate::support::{
        game::until_end_of_turn,
        play::{cast, choose_mode},
    };
    use managym::state::{effect::Modification, zone::ZoneType};
    let setup = || {
        let mut s = five_color_setup(&[
            "Return of the Wildspeaker",
            "Gray Ogre",
            "Agent of Treachery",
        ]);
        let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
        let agent = s.force_permanent_on_battlefield(0, "Agent of Treachery");
        // The Human is the strongest creature, and must not count.
        until_end_of_turn(
            &mut s,
            agent,
            Modification::ModifyPt {
                power: 5,
                toughness: 0,
            },
        );
        (s, ogre, agent)
    };
    let (mut s, _, _) = setup();
    let hand = s.zone_size(0, ZoneType::Hand);
    cast(&mut s, "Return of the Wildspeaker");
    choose_mode(&mut s, 0);
    settle(&mut s);
    s.assert_zone_size(0, ZoneType::Hand, hand + 2);

    let (mut s, ogre, agent) = setup();
    cast(&mut s, "Return of the Wildspeaker");
    choose_mode(&mut s, 1);
    settle(&mut s);
    let ogre_view = s.game().characteristics(ogre);
    assert_eq!((ogre_view.power, ogre_view.toughness), (5, 5));
    let agent_view = s.game().characteristics(agent);
    assert_eq!((agent_view.power, agent_view.toughness), (7, 3));
}

/// Take the one offered output of a single-output mana ability when the
/// scenario shows it.
fn take_single_output(s: &mut Scenario) {
    if s.action_space().kind == ActionSpaceKind::Modal {
        assert_eq!(s.action_space().actions.len(), 1);
        choose_mode(s, 0);
    }
}

/// The greatest power among your creatures comes off the generic cost; tokens
/// and the Henge's own entry do not trigger it, a nontoken creature gets a
/// counter and draws.
#[test]
fn the_great_henge_costs_less_by_greatest_power_and_rewards_nontoken_creatures() {
    let mut s = five_color_unfunded_setup(&["The Great Henge", "Hill Giant", "Lotus Cobra"]);
    let henge = move_to_hand(&mut s, "The Great Henge");
    s.set_player_mana_pool(0, "3GG");
    assert!(!castable(&mut s, henge));
    s.force_permanent_on_battlefield(0, "Hill Giant");
    s.set_player_mana_pool(0, "6G");
    assert!(!castable(&mut s, henge), "both green pips are required");
    s.set_player_mana_pool(0, "4GG");
    assert!(
        castable(&mut s, henge),
        "power 3 takes {{3}} off {{7}}{{G}}{{G}}"
    );
    s.set_player_mana_pool(0, "3GG");
    assert!(!castable(&mut s, henge));
    s.set_player_mana_pool(0, "4GG");
    cast_card(&mut s, henge);
    settle(&mut s);
    assert_eq!(
        s.battlefield_permanents_named(0, "The Great Henge").len(),
        1
    );

    let hand = s.zone_size(0, ZoneType::Hand);
    s.set_player_mana_pool(0, "1G");
    cast(&mut s, "Lotus Cobra");
    settle(&mut s);
    let cobra = permanent_named(&s, "Lotus Cobra");
    assert_eq!(counters_of(&s, cobra, CounterKind::PlusOnePlusOne), 1);
    assert_eq!(s.zone_size(0, ZoneType::Hand), hand + 1);

    let hand = s.zone_size(0, ZoneType::Hand);
    let spirit = s
        .game_mut()
        .create_token("token.spirit", PlayerId(0))
        .unwrap();
    settle(&mut s);
    assert_eq!(counters_of(&s, spirit, CounterKind::PlusOnePlusOne), 0);
    assert_eq!(s.zone_size(0, ZoneType::Hand), hand);
}

#[test]
fn the_great_henge_draws_when_the_entering_creature_leaves_before_its_trigger_resolves() {
    use crate::support::{game::move_card, inspect::card_of, play::resolve_top};
    let mut s = five_color_setup(&["The Great Henge", "Lotus Cobra"]);
    s.force_permanent_on_battlefield(0, "The Great Henge");
    s.game_mut().mana_payment[0] = managym::state::player::ManaPayment::Auto;
    cast(&mut s, "Lotus Cobra");
    resolve_top(&mut s);
    let cobra = card_of(&s, permanent_named(&s, "Lotus Cobra"));
    assert_eq!(s.game().state.stack_objects.len(), 1);
    let hand = s.zone_size(0, ZoneType::Hand);
    move_card(&mut s, cobra, ZoneType::Graveyard);
    settle(&mut s);
    s.assert_zone_size(0, ZoneType::Hand, hand + 1);
}

/// "{T}: Add {G}{G}. You gain 2 life." is a mana ability: it never uses the
/// stack, and the life arrives once with the mana, at priority and while
/// paying a spell.
#[test]
fn the_great_henge_adds_gg_and_gains_two_life_once_per_activation() {
    let mut s = five_color_unfunded_setup(&["The Great Henge", "Heroic Intervention"]);
    s.allow_priority_floats();
    let henge = s.force_permanent_on_battlefield(0, "The Great Henge");
    activate(&mut s, henge, 0);
    take_single_output(&mut s);
    assert_eq!(s.game().state.players[0].mana_pool, Mana::parse("GG"));
    assert_eq!(s.life(0), 22);
    assert!(s.game().state.stack_objects.is_empty(), "no stack");
    assert_eq!(s.action_space().kind, ActionSpaceKind::Priority);

    s.game_mut().state.permanents[henge]
        .as_mut()
        .unwrap()
        .tapped = false;
    s.set_player_mana_pool(0, "");
    let intervention = move_to_hand(&mut s, "Heroic Intervention");
    assert!(castable(&mut s, intervention), "the Henge pays {{1}}{{G}}");
    cast_card(&mut s, intervention);
    assert_ne!(s.action_space().kind, ActionSpaceKind::Priority);
    assert_eq!(s.life(0), 22, "nothing is produced before the choice");
    activate(&mut s, henge, 0);
    take_single_output(&mut s);
    assert_eq!(s.life(0), 24);
    if has_action(&s, |a| matches!(a, Action::PayCost { .. })) {
        choose(&mut s, |a| matches!(a, Action::PayCost { .. }));
    }
    assert_eq!(zone_of(&s, intervention), Some(ZoneType::Stack));
    assert_eq!(s.life(0), 24, "one more activation, one more gain");
    settle(&mut s);
    assert_eq!(s.life(0), 24);
}

/// Wildborn Preserver's trigger chooses X only as it resolves (CR 107.3),
/// so its stacked text keeps X symbolic rather than reading an unbound 0.
#[test]
fn wildborn_preserver_trigger_keeps_x_unchosen_on_the_stack() {
    use managym::agent::observation::Observation;
    let mut s = five_color_setup(&["Wildborn Preserver", "Gray Ogre"]);
    s.force_permanent_on_battlefield(0, "Wildborn Preserver");
    crate::support::game::enters_battlefield_with_triggers(&mut s, 0, "Gray Ogre");
    s.game_mut().scenario_refresh_priority().unwrap();
    s.advance_until(
        |sc| !sc.game().state.stack_objects.is_empty(),
        "the Preserver's trigger is stacked".into(),
    );
    for viewer in [PlayerId(0), PlayerId(1)] {
        let obs = Observation::for_player(s.game(), viewer);
        let [entry] = obs.stack_objects.as_slice() else {
            panic!("one trigger: {:?}", obs.stack_objects);
        };
        let text = entry.description.clone().unwrap();
        assert!(
            text.contains("Choose X. You may pay {X}")
                && text.contains("the announced value of X")
                && !text.contains("(0)")
                && !text.contains("that many"),
            "{text}"
        );
    }
}

/// Wildborn Preserver's trigger asks for X as it resolves; paying puts X
/// counters on it through the reflexive trigger. A Human does not trigger it.
#[test]
fn wildborn_preserver_pays_x_for_x_counters_when_a_non_human_creature_enters() {
    use crate::support::{inspect::tapped, play::fork_choosing};
    use managym::state::player::ManaPayment;
    for auto in [false, true] {
        let mut s = five_color_unfunded_setup(&["Wildborn Preserver", "Gray Ogre", "Glory Seeker"]);
        let preserver = s.force_permanent_on_battlefield(0, "Wildborn Preserver");
        let forests = [0; 3].map(|_| s.force_permanent_on_battlefield(0, "Forest"));
        if auto {
            s.game_mut().mana_payment[0] = ManaPayment::Auto;
        }
        crate::support::game::enters_battlefield_with_triggers(&mut s, 0, "Glory Seeker");
        settle(&mut s);
        assert_eq!(counters_of(&s, preserver, CounterKind::PlusOnePlusOne), 0);

        crate::support::game::enters_battlefield_with_triggers(&mut s, 0, "Gray Ogre");
        s.game_mut().scenario_refresh_priority().unwrap();
        s.advance_until(
            |sc| sc.action_space().kind == ActionSpaceKind::Modal,
            "the Preserver asks for X".into(),
        );
        // "You may pay" is one confirmation under either setting; the lands
        // then pay without a further choice.
        let pay = |s: &mut Scenario| {
            assert_eq!(s.action_space().kind, ActionSpaceKind::PayOrNot);
            choose(s, |a| matches!(a, Action::PayCost { .. }));
            assert_eq!(counters_of(s, preserver, CounterKind::PlusOnePlusOne), 0);
            crate::support::play::stack_departures(s);
            assert_eq!(s.action_space().kind, ActionSpaceKind::Priority);
            use managym::state::{ability::TriggerCarrier, stack_object::StackObject};
            let [StackObject::TriggeredAbility(trigger)] = s.game().state.stack_objects.as_slice()
            else {
                panic!("expected the separate payment trigger for auto={auto}");
            };
            assert!(matches!(
                trigger.inline.as_ref().map(|rule| &rule.event),
                Some(TriggerCarrier::Reflexive)
            ));
            settle(s);
        };
        // A fork at the choice of X: the lands tapped and the counters follow it.
        for x in [1, 2] {
            let mut fork = fork_choosing(
                &s,
                |a| matches!(a, Action::ChooseMode { mode, .. } if *mode == x),
            );
            pay(&mut fork);
            assert_eq!(
                counters_of(&fork, preserver, CounterKind::PlusOnePlusOne),
                x as i32,
                "auto={auto}"
            );
            let spent = forests.iter().filter(|land| tapped(&fork, **land)).count();
            assert_eq!(spent, x, "auto={auto}");
        }
        choose_mode(&mut s, 3);
        pay(&mut s);
        assert_eq!(
            counters_of(&s, preserver, CounterKind::PlusOnePlusOne),
            3,
            "auto={auto}"
        );
        assert!(forests.iter().all(|land| tapped(&s, *land)), "auto={auto}");
    }
}

/// Thrill of Possibility's discard is paid as it is cast, from the other cards
/// in hand; the receipt names the discarded card, and it then draws two.
#[test]
fn thrill_of_possibility_discards_a_chosen_card_as_it_is_cast() {
    for auto in [false, true] {
        let s =
            crate::support::play::cast_discarding_a_chosen_card("Thrill of Possibility", 2, auto);
        // The Ogre and two drawn cards.
        assert_eq!(s.zone_size(0, ZoneType::Hand), 3);
    }
}

#[test]
fn printed_creature_raging_redcap() {
    use managym::state::card::Keyword;
    crate::printed_creature_combat("Raging Redcap", 1, 2, &[Keyword::DoubleStrike]);
}

// Release notes: fdn/food #3 (CR 608.2b)
#[test]
fn foundations_5e_bake_into_a_pie() {
    use crate::support::game::five_color_setup;
    use crate::support::inspect::{card_of, zone_of};
    use crate::support::play::{cast, settle};
    use managym::state::game_object::Target;
    use managym::state::zone::ZoneType;
    let mut s = five_color_setup(&["Bake into a Pie", "Gray Ogre"]);
    let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
    let card = card_of(&s, ogre);
    cast(&mut s, "Bake into a Pie");
    pass_until(&mut s, ActionSpaceKind::ChooseTarget);
    assert!(s.choose_target(Target::Permanent(ogre)));
    crate::support::play::spend_colorless(&mut s);
    let mut lost_target = s.clone();
    crate::support::game::move_card(&mut lost_target, card, ZoneType::Hand);
    settle(&mut lost_target);
    assert!(lost_target
        .battlefield_permanents_named(0, "Food Token")
        .is_empty());
    settle(&mut s);
    assert_eq!(zone_of(&s, card), Some(ZoneType::Graveyard));
    assert_eq!(s.battlefield_permanents_named(0, "Food Token").len(), 1);
    assert!(s.battlefield_permanents_named(1, "Food Token").is_empty());
}

#[test]
fn bake_into_a_pie_food_cannot_be_spent_for_two_costs() {
    use crate::support::play::{cast, settle};
    let mut s = five_color_setup(&[
        "Bake into a Pie",
        "Gray Ogre",
        "Feed the Cycle",
        "Solemn Simulacrum",
    ]);
    s.force_permanent_on_battlefield(1, "Gray Ogre");
    cast(&mut s, "Bake into a Pie");
    s.choose_target_named("Gray Ogre");
    settle(&mut s);
    crate::food_subtype_and_sacrifice(&mut s);
}

#[test]
fn foundations_5f_syr_alin_the_lions_claw() {
    crate::attack_pumps_the_team("Syr Alin, the Lion's Claw", (4, 4), false);
}

/// "Scorching Dragonfire deals 3 damage to target creature or planeswalker.
/// If that creature or planeswalker would die this turn, exile it instead."
#[test]
fn foundations_5g_scorching_dragonfire() {
    crate::assert_damage_exiles_creature_or_planeswalker("Scorching Dragonfire", 3);
}

#[test]
fn scorching_dragonfire_exiles_its_target_even_when_the_damage_is_prevented() {
    use crate::support::inspect::{card_of, permanent};
    let mut s = five_color_setup(&[
        "Scorching Dragonfire",
        "Gray Ogre",
        "Fumigate",
        "Crystal Barricade",
    ]);
    let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
    let card = card_of(&s, ogre);
    s.force_permanent_on_battlefield(1, "Crystal Barricade");
    cast(&mut s, "Scorching Dragonfire");
    s.choose_target_named("Gray Ogre");
    settle(&mut s);
    assert_eq!(permanent(&s, ogre).damage, 0);
    cast(&mut s, "Fumigate");
    settle(&mut s);
    assert_eq!(zone_of(&s, card), Some(ZoneType::Exile));
}

#[test]
fn entry_choice_heraldic_banner() {
    use crate::support::play::{choose_entry_value, resolve_top, spend_colorless};
    let mut s = five_color_setup(&["Heraldic Banner", "Gray Ogre", "Giant Koi"]);
    let red = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let blue = s.force_permanent_on_battlefield(0, "Giant Koi");
    cast(&mut s, "Heraldic Banner");
    spend_colorless(&mut s);
    resolve_top(&mut s);
    assert_eq!(s.action_space().actions.len(), 5);
    let mut available = crate::support::inspect::offer_labels(&s);
    available.sort();
    assert_eq!(
        available,
        [
            "Choose Black",
            "Choose Blue",
            "Choose Green",
            "Choose Red",
            "Choose White"
        ]
    );
    choose_entry_value(&mut s, "Red");
    assert_eq!(s.game().characteristics(red).power, 3);
    assert_eq!(s.game().characteristics(blue).power, 5);
    let banner = permanent_named(&s, "Heraldic Banner");
    assert_eq!(
        s.game().characteristics(banner).activated_abilities[0].mana_choices(),
        Some(vec![Mana::parse("R")])
    );
}

#[test]
fn heraldic_banner_without_a_chosen_color_adds_no_mana_and_buffs_nothing() {
    let mut s = five_color_unfunded_setup(&["Heraldic Banner", "Gray Ogre", "Solemn Simulacrum"]);
    let red = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let colorless = s.force_permanent_on_battlefield(0, "Solemn Simulacrum");
    // Skip the entry choice to exercise the no-color fallback.
    let banner = s.force_permanent_on_battlefield(0, "Heraldic Banner");
    assert_eq!(s.game().characteristics(red).power, 2);
    assert_eq!(s.game().characteristics(colorless).power, 2);
    s.allow_priority_floats();
    activate(&mut s, banner, 0);
    assert!(crate::support::inspect::tapped(&s, banner));
    settle(&mut s);
    assert_eq!(s.game().state.players[0].mana_pool.total(), 0);
}

#[test]
fn charming_prince_can_blink_its_owners_stolen_creature_until_the_next_end_step() {
    use crate::support::{
        game::enters_battlefield_with_triggers,
        inspect::{card_of, offered_targets, permanent},
        play::resolve_top,
    };
    use managym::state::game_object::AttachmentTarget;
    use managym::{flow::turn::StepKind, state::game_object::Target};
    let mut s = five_color_setup(&[
        "Charming Prince",
        "Agent of Treachery",
        "Gray Ogre",
        "Pacifism",
        "Trusty Boomerang",
    ]);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let card = card_of(&s, ogre);
    enters_battlefield_with_triggers(&mut s, 1, "Agent of Treachery");
    pass_until(&mut s, ActionSpaceKind::ChooseTarget);
    assert!(s.choose_target(Target::Permanent(ogre)));
    settle(&mut s);
    assert_eq!(permanent(&s, ogre).controller, PlayerId(1));
    let [aura, equipment] = ["Pacifism", "Trusty Boomerang"].map(|name| {
        let id = s.force_permanent_on_battlefield(1, name);
        s.game_mut().state.permanents[id]
            .as_mut()
            .unwrap()
            .attached_to = Some(AttachmentTarget::Permanent(card));
        id
    });
    let aura = card_of(&s, aura);
    crate::support::game::set_counters(&mut s, ogre, CounterKind::PlusOnePlusOne, 1);
    enters_battlefield_with_triggers(&mut s, 0, "Charming Prince");
    pass_until(&mut s, ActionSpaceKind::Modal);
    let root = s.snapshot();
    choose_mode(&mut s, 0);
    pass_until(&mut s, ActionSpaceKind::Scry);
    s.restore(&root);
    choose_mode(&mut s, 1);
    settle(&mut s);
    s.assert_life(0, 23);
    s.restore(&root);
    choose_mode(&mut s, 2);
    assert_eq!(offered_targets(&s), [Target::Permanent(ogre)]);
    assert!(s.choose_target(Target::Permanent(ogre)));
    resolve_top(&mut s);
    assert_eq!(zone_of(&s, card), Some(ZoneType::Exile));
    assert_eq!(zone_of(&s, aura), Some(ZoneType::Graveyard));
    assert_eq!(permanent(&s, equipment).attached_to, None);
    s.advance_to_active_step(0, StepKind::End);
    settle(&mut s);
    let returned = permanent_of(&s, card).unwrap();
    assert_ne!(returned, ogre);
    assert_eq!(counters_of(&s, returned, CounterKind::PlusOnePlusOne), 0);
    assert_eq!(permanent(&s, returned).controller, PlayerId(0));
}

/// Run Away Together needs two creatures with different controllers: with
/// only one player's creatures it cannot be cast, and the second target
/// is offered only among the other player's creatures. A control change in
/// response leaves both under one controller, so both targets are illegal
/// and neither returns. A target that leaves in response is compared by
/// its last known controller, so the other still returns.
#[test]
fn run_away_together_returns_two_creatures_controlled_by_different_players() {
    use crate::support::{
        game::{move_card, move_from_library},
        inspect::offered_targets,
        play::spend_colorless,
    };
    use managym::state::{game_object::Target, player::ManaPayment};
    #[derive(Clone, Copy, PartialEq)]
    enum Response {
        None,
        ControlChange,
        TheirsLeaves,
    }
    let mut s = five_color_setup(&["Run Away Together", "Gray Ogre"]);
    s.game_mut().mana_payment[0] = ManaPayment::Auto;
    let spell = move_from_library(&mut s, 0, "Run Away Together", ZoneType::Hand);
    let mine = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let other_mine = s.force_permanent_on_battlefield(0, "Gray Ogre");
    assert!(!castable(&mut s, spell));
    let theirs = s.force_permanent_on_battlefield(1, "Gray Ogre");
    let root = s.snapshot();
    for response in [
        Response::None,
        Response::ControlChange,
        Response::TheirsLeaves,
    ] {
        s.restore(&root);
        cast_card(&mut s, spell);
        let mut first = crate::support::inspect::offered_targets_with_aliases(&s);
        first.sort();
        let mut all = [mine, other_mine, theirs].map(Target::Permanent).to_vec();
        all.sort();
        assert_eq!(first, all);
        assert!(s.choose_target(Target::Permanent(mine)));
        assert_eq!(offered_targets(&s), [Target::Permanent(theirs)]);
        assert!(s.choose_target(Target::Permanent(theirs)));
        spend_colorless(&mut s);
        match response {
            Response::None => {}
            // The scenario seam models a completed control change in response.
            Response::ControlChange => {
                s.game_mut().state.permanents[theirs]
                    .as_mut()
                    .unwrap()
                    .controller = PlayerId(0);
            }
            Response::TheirsLeaves => {
                let object = s.game().permanent_object(theirs).unwrap();
                move_card(&mut s, object, ZoneType::Graveyard);
            }
        }
        let hands = [0, 1].map(|player| s.zone_size(player, ZoneType::Hand));
        settle(&mut s);
        let mine_returns = response != Response::ControlChange;
        let theirs_returns = response == Response::None;
        assert_eq!(
            s.zone_size(0, ZoneType::Hand),
            hands[0] + usize::from(mine_returns)
        );
        assert_eq!(
            s.zone_size(1, ZoneType::Hand),
            hands[1] + usize::from(theirs_returns)
        );
        assert_eq!(s.game().state.permanents[mine].is_none(), mine_returns);
        assert!(s.game().state.permanents[other_mine].is_some());
    }
}

#[test]
fn wishclaw_talisman_counters_and_opponent_turn_only() {
    use crate::support::game::{five_color_setup, move_to_hand};
    use crate::support::inspect::{counters_of, offered_cards, permanent, permanent_of, zone_of};
    use crate::support::play::{
        activate, cast_card, offers_ability, pass_until, select_card, settle, spend_colorless,
    };
    use managym::agent::action::ActionSpaceKind;
    use managym::flow::turn::StepKind;
    use managym::state::game_object::PlayerId;
    use managym::state::permanent::CounterKind;
    use managym::state::zone::ZoneType;

    let mut s = five_color_setup(&["Wishclaw Talisman", "Gray Ogre"]);
    let card = move_to_hand(&mut s, "Wishclaw Talisman");
    cast_card(&mut s, card);
    spend_colorless(&mut s);
    settle(&mut s);
    let talisman = permanent_of(&s, card).unwrap();
    assert_eq!(counters_of(&s, talisman, CounterKind::Wish), 3);

    activate(&mut s, talisman, 0);
    spend_colorless(&mut s);
    pass_until(&mut s, ActionSpaceKind::LookAndSelect);
    let found = offered_cards(&s)[0];
    assert_eq!(permanent(&s, talisman).controller, PlayerId(0));
    select_card(&mut s, found);
    settle(&mut s);
    assert_eq!(zone_of(&s, found), Some(ZoneType::Hand));
    assert_eq!(counters_of(&s, talisman, CounterKind::Wish), 2);
    assert_eq!(permanent(&s, talisman).controller, PlayerId(1));

    // Even if untapped during player 0's turn, opponent cannot activate it off-turn.
    s.game_mut().state.permanents[talisman]
        .as_mut()
        .unwrap()
        .tapped = false;
    s.set_player_mana_pool(1, "2");
    s.pass_priority();
    assert!(!offers_ability(&mut s, talisman, 0));

    // On opponent's own turn, they can activate it and pass control back.
    s.advance_to_active_step(1, StepKind::Main);
    s.set_player_mana_pool(1, "2");
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(offers_ability(&mut s, talisman, 0));
    activate(&mut s, talisman, 0);
    spend_colorless(&mut s);
    pass_until(&mut s, ActionSpaceKind::LookAndSelect);
    let foe_found = offered_cards(&s)[0];
    select_card(&mut s, foe_found);
    settle(&mut s);
    assert_eq!(counters_of(&s, talisman, CounterKind::Wish), 1);
    assert_eq!(permanent(&s, talisman).controller, PlayerId(0));

    s.advance_to_active_step(0, StepKind::Main);
    s.set_player_mana_pool(0, "2");
    activate(&mut s, talisman, 0);
    spend_colorless(&mut s);
    pass_until(&mut s, ActionSpaceKind::LookAndSelect);
    let last_found = offered_cards(&s)[0];
    select_card(&mut s, last_found);
    settle(&mut s);
    assert_eq!(counters_of(&s, talisman, CounterKind::Wish), 0);
    assert_eq!(zone_of(&s, card), Some(ZoneType::Battlefield));
    s.advance_to_active_step(1, StepKind::Main);
    s.set_player_mana_pool(1, "2");
    assert!(!permanent(&s, talisman).tapped);
    assert!(!offers_ability(&mut s, talisman, 0));
}

#[test]
fn embercleave_counts_attacking_creatures_and_keeps_its_printed_mana_value() {
    use crate::support::{
        game::clear_summoning_sickness,
        inspect::top_spell,
        play::{attack_with_group, cast_card, castable},
    };
    use managym::flow::turn::StepKind;

    let names = [
        "Gray Ogre",
        "Hill Giant",
        "Bear Cub",
        "Savannah Lions",
        "Giant Spider",
    ];
    let mut cards = names.to_vec();
    cards.push("Embercleave");
    let mut s = five_color_unfunded_setup(&cards);
    let embercleave = move_to_hand(&mut s, "Embercleave");
    let attackers = names.map(|name| {
        let id = s.force_permanent_on_battlefield(0, name);
        clear_summoning_sickness(&mut s, id);
        id
    });
    s.advance_to_step(StepKind::DeclareAttackers);

    for (count, generic) in [4, 3, 2, 1, 0, 0].into_iter().enumerate() {
        let mut combat = s.clone();
        attack_with_group(&mut combat, &attackers[..count]);
        let short = if generic == 0 {
            "5R".into()
        } else {
            format!("{}RR", generic - 1)
        };
        combat.set_player_mana_pool(0, &short);
        assert!(!castable(&mut combat, embercleave), "{count} attackers");
        combat.set_player_mana_pool(0, &format!("{generic}RR"));
        cast_card(&mut combat, embercleave);
        let spell = top_spell(&combat);
        assert_eq!(spell.spent.total(), generic + 2);
        assert_eq!(combat.game().state[spell.object].mana_value_with_x(0), 6);
    }
}

#[test]
fn embercleave_finishes_discounted_payment_before_opponent_can_remove_an_attacker() {
    use crate::support::{
        game::{clear_summoning_sickness, force_new_card_in_hand},
        inspect::{card_of, offered_targets, top_spell, zone_of},
        play::{attack_with_group, cast_card, spend_colorless},
    };
    use managym::{
        flow::turn::StepKind,
        state::{
            game_object::{PlayerId, Target},
            zone::ZoneType,
        },
    };

    let mut s =
        five_color_unfunded_setup(&["Embercleave", "Gray Ogre", "Hill Giant", "Lightning Bolt"]);
    let attackers = ["Gray Ogre", "Hill Giant"].map(|name| {
        let attacker = s.force_permanent_on_battlefield(0, name);
        clear_summoning_sickness(&mut s, attacker);
        attacker
    });
    let ogre = card_of(&s, attackers[0]);
    let cleave = move_to_hand(&mut s, "Embercleave");
    let bolt = force_new_card_in_hand(&mut s, 1, "Lightning Bolt");

    s.advance_to_step(StepKind::DeclareAttackers);
    attack_with_group(&mut s, &attackers);
    s.set_player_mana_pool(0, "2RRR");
    s.set_player_mana_pool(1, "R");
    cast_card(&mut s, cleave);
    assert_ne!(
        s.action_space().kind,
        managym::agent::action::ActionSpaceKind::Priority
    );
    assert_eq!(s.action_space().player, Some(PlayerId(0)));
    spend_colorless(&mut s);
    assert_eq!(top_spell(&s).spent.total(), 4);

    s.pass_priority();
    assert_eq!(s.action_space().player, Some(PlayerId(1)));
    cast_card(&mut s, bolt);
    assert!(s.choose_target(Target::Permanent(attackers[0])));
    crate::support::play::resolve_top(&mut s);
    assert_eq!(zone_of(&s, ogre), Some(ZoneType::Graveyard));
    assert_eq!(top_spell(&s).spent.total(), 4);
    crate::support::play::resolve_top(&mut s);
    if offered_targets(&s).contains(&Target::Permanent(attackers[1])) {
        assert!(s.choose_target(Target::Permanent(attackers[1])));
    }
    settle(&mut s);
    assert_eq!(zone_of(&s, cleave), Some(ZoneType::Battlefield));
}

#[test]
fn embercleave_flashes_in_after_blockers_and_tramples_in_both_damage_steps() {
    use crate::support::{
        game::clear_summoning_sickness,
        inspect::{keywords, permanent},
        play::{attack_with, offers_ability, resolve_top},
    };
    use managym::{
        flow::turn::StepKind,
        state::{card::Keyword, game_object::Target},
    };

    let mut s = five_color_unfunded_setup(&["Embercleave", "Hill Giant", "Bear Cub"]);
    let giant = s.force_permanent_on_battlefield(0, "Hill Giant");
    clear_summoning_sickness(&mut s, giant);
    let blocker = s.force_permanent_on_battlefield(1, "Bear Cub");
    s.advance_to_step(StepKind::DeclareAttackers);
    attack_with(&mut s, giant);
    pass_until(&mut s, ActionSpaceKind::DeclareBlocker);
    choose(&mut s, |a| {
        matches!(a, Action::DeclareBlocker {
        blocker: id, attacker: Some(target), ..
    } if *id == blocker && *target == giant)
    });
    assert_eq!(s.current_step(), StepKind::DeclareBlockers);

    s.set_player_mana_pool(0, "6RR");
    let equipment = cast(&mut s, "Embercleave");
    resolve_top(&mut s);
    assert!(s.choose_target(Target::Permanent(giant)));
    settle(&mut s);
    let equipment = permanent_of(&s, equipment).unwrap();
    assert_eq!(
        permanent(&s, equipment).attached_object(),
        Some(crate::support::inspect::card_of(&s, giant))
    );
    assert_eq!(s.game().characteristics(giant).pt(), (4, 4));
    assert!(keywords(&s, giant).has(Keyword::DoubleStrike));
    assert!(keywords(&s, giant).has(Keyword::Trample));
    assert!(!offers_ability(&mut s, equipment, 0));

    s.advance_to_step(StepKind::EndOfCombat);
    assert_eq!(s.life(1), 14);
    assert!(s.game().state.permanents[blocker].is_none());
    assert_eq!(permanent(&s, giant).damage, 0);

    s.advance_to_step(StepKind::PostcombatMain);
    s.set_player_mana_pool(0, "2");
    assert!(!offers_ability(&mut s, equipment, 0));
    s.set_player_mana_pool(0, "3");
    assert!(offers_ability(&mut s, equipment, 0));
}

#[test]
fn embercleave_has_a_legend_rule_choice() {
    use crate::support::inspect::card_of;
    use crate::support::play::resolve_top;

    let mut s = five_color_unfunded_setup(&["Embercleave"]);
    let original = s.force_permanent_on_battlefield(0, "Embercleave");
    let keep = card_of(&s, original);
    s.set_player_mana_pool(0, "4RR");
    let second = cast(&mut s, "Embercleave");
    resolve_top(&mut s);
    assert_eq!(s.action_space().kind, ActionSpaceKind::LegendRule);
    select_card(&mut s, keep);
    settle(&mut s);
    assert_eq!(zone_of(&s, second), Some(ZoneType::Graveyard));
    assert_eq!(s.battlefield_permanents_named(0, "Embercleave"), [original]);
}

/// Epic Downfall exiles a creature with mana value 3 or greater and cannot
/// target one with mana value 2 or less.
#[test]
fn epic_downfall_exiles_only_creatures_with_mana_value_three_or_more() {
    use managym::state::zone::ZoneType;
    crate::check_targeted_removal("Epic Downfall", "Gray Ogre", "Bear Cub", ZoneType::Exile);
}

#[test]
fn epic_downfall_uses_zero_for_x_on_the_battlefield() {
    use crate::support::{game::move_from_library, inspect::card_of, play::spend_colorless};
    use managym::state::game_object::Target;

    let mut s = five_color_unfunded_setup(&["Epic Downfall", "Wildwood Scourge", "Gray Ogre"]);
    let scourge = move_from_library(&mut s, 1, "Wildwood Scourge", ZoneType::Hand);
    let victim = s.force_permanent_on_battlefield(1, "Gray Ogre");
    let victim_card = card_of(&s, victim);
    s.advance_to_active_step(1, managym::flow::turn::StepKind::Main);
    s.set_player_mana_pool(1, "3G");
    cast_card(&mut s, scourge);
    choose_mode(&mut s, 3);
    spend_colorless(&mut s);
    assert_eq!(crate::support::inspect::top_spell(&s).x, 3);
    settle(&mut s);
    let hydra = permanent_of(&s, scourge).unwrap();
    assert_eq!(counters_of(&s, hydra, CounterKind::PlusOnePlusOne), 3);

    s.advance_to_active_step(0, managym::flow::turn::StepKind::Main);
    s.set_player_mana_pool(0, "1B");
    cast(&mut s, "Epic Downfall");
    assert!(
        !s.choose_target(Target::Permanent(hydra)),
        "its mana value is 1"
    );
    assert!(
        s.choose_target(Target::Permanent(victim)),
        "its mana value is 3"
    );
    settle(&mut s);
    assert_eq!(zone_of(&s, scourge), Some(ZoneType::Battlefield));
    assert_eq!(zone_of(&s, victim_card), Some(ZoneType::Exile));
}

/// Chop Down destroys a creature with power 4 or greater (not a smaller one)
/// and exiles Giant Killer on an adventure, from where it can be cast; Giant
/// Killer then taps a target creature for `{1}{W}`.
#[test]
fn giant_killer_chops_down_a_big_creature_then_is_cast_to_tap_another() {
    use crate::support::{
        game::{clear_summoning_sickness, five_color_setup, move_from_library},
        inspect::{card_of, now, permanent_named, tapped, zone_of},
        play::{activate, cast_card, cast_profile, settle},
    };
    use managym::state::{card::SpellProfile, game_object::Target, zone::ZoneType};
    let mut s = five_color_setup(&["Giant Killer", "Craw Wurm", "Gray Ogre"]);
    s.set_player_mana_pool(0, "20WWWWW");
    let wurm = s.force_permanent_on_battlefield(1, "Craw Wurm");
    let wurm_card = card_of(&s, wurm);
    let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
    let killer = move_from_library(&mut s, 0, "Giant Killer", ZoneType::Hand);
    cast_profile(&mut s, killer, SpellProfile::Adventure);
    assert!(!s.choose_target(Target::Permanent(ogre)));
    assert!(s.choose_target(Target::Permanent(wurm)));
    settle(&mut s);
    assert_eq!(zone_of(&s, wurm_card), Some(ZoneType::Graveyard));
    assert_eq!(zone_of(&s, now(&s, killer)), Some(ZoneType::Exile));

    let in_exile = now(&s, killer);
    cast_card(&mut s, in_exile);
    settle(&mut s);
    let killer = permanent_named(&s, "Giant Killer");
    clear_summoning_sickness(&mut s, killer);
    activate(&mut s, killer, 0);
    assert!(s.choose_target(Target::Permanent(ogre)));
    settle(&mut s);
    assert!(tapped(&s, ogre));
    assert!(tapped(&s, killer));
}

#[test]
fn the_great_henge_counts_maros_power_after_moving_to_the_stack() {
    use crate::support::{game::force_new_card_in_hand, inspect::permanent};
    let mut s = five_color_unfunded_setup(&["The Great Henge", "Maro"]);
    let maro = s.force_permanent_on_battlefield(0, "Maro");
    let henge = move_to_hand(&mut s, "The Great Henge");
    for _ in 0..2 {
        force_new_card_in_hand(&mut s, 0, "Maro");
    }
    let before = s.zone_size(0, ZoneType::Hand);
    assert_eq!(s.game().characteristics(maro).power as usize, before);
    assert!(before < 7);
    let short = format!("{}GG", 7 - before);
    s.set_player_mana_pool(0, &short);
    assert!(
        !castable(&mut s, henge),
        "Maro shrinks when the Henge leaves hand"
    );
    s.set_player_mana_pool(0, &format!("{}GG", 8 - before));
    cast_card(&mut s, henge);
    settle(&mut s);
    assert_eq!(s.game().characteristics(maro).power as usize, before - 1);
    let henge = s.battlefield_permanents_named(0, "The Great Henge")[0];
    assert_eq!(permanent(&s, henge).controller.0, 0);
}

#[test]
fn kenrith_has_five_activations_with_their_own_targets() {
    use crate::support::{
        game::{clear_summoning_sickness, move_from_library},
        inspect::{hand, keywords, now},
        play::activate,
    };
    use managym::state::{card::Keyword, game_object::Target};

    let mut s = five_color_setup(&["Kenrith, the Returned King", "Craw Wurm", "Gray Ogre"]);
    s.set_player_mana_pool(0, "20RGWUB");
    let kenrith = s.force_permanent_on_battlefield(0, "Kenrith, the Returned King");
    clear_summoning_sickness(&mut s, kenrith);
    let wurm = s.force_permanent_on_battlefield(1, "Craw Wurm");

    // {R}: every creature, ours and theirs, gains trample and haste.
    activate(&mut s, kenrith, 0);
    settle(&mut s);
    for id in [kenrith, wurm] {
        assert!(keywords(&s, id).has(Keyword::Trample) && keywords(&s, id).has(Keyword::Haste));
    }

    // {1}{G}: +1/+1 counter on an opponent's creature.
    s.set_player_mana_pool(0, "20RGWUB");
    activate(&mut s, kenrith, 1);
    assert!(s.choose_target(Target::Permanent(wurm)));
    settle(&mut s);
    assert_eq!(counters_of(&s, wurm, CounterKind::PlusOnePlusOne), 1);

    // {2}{W}: an opponent may gain 5.
    let opp_life = s.life(1);
    s.set_player_mana_pool(0, "20RGWUB");
    activate(&mut s, kenrith, 2);
    assert!(s.choose_target(Target::Player(PlayerId(1))));
    settle(&mut s);
    s.assert_life(1, opp_life + 5);

    // {3}{U}: an opponent draws.
    let opp_hand = hand(&s, 1).len();
    s.set_player_mana_pool(0, "20RGWUB");
    activate(&mut s, kenrith, 3);
    assert!(s.choose_target(Target::Player(PlayerId(1))));
    settle(&mut s);
    assert_eq!(hand(&s, 1).len(), opp_hand + 1);

    // {4}{B}: reanimate the opponent's creature card under its owner's control.
    let ogre = move_from_library(&mut s, 1, "Gray Ogre", ZoneType::Graveyard);
    s.set_player_mana_pool(0, "20RGWUB");
    activate(&mut s, kenrith, 4);
    assert!(s.choose_target(Target::GraveyardCard(ogre)));
    settle(&mut s);
    let back = s.battlefield_permanents_named(1, "Gray Ogre")[0];
    assert_eq!(zone_of(&s, now(&s, ogre)), Some(ZoneType::Battlefield));
    assert_eq!(
        s.game().state.permanents[back].as_ref().unwrap().controller,
        PlayerId(1)
    );
}

#[test]
fn syr_konrad_counts_deaths_graveyard_entries_and_departures_separately() {
    use crate::support::{
        game::{clear_summoning_sickness, move_card, pin_library_top},
        inspect::card_of,
    };
    use managym::experience::PresentationKind;

    let mut s = five_color_setup(&[
        "Syr Konrad, the Grim",
        "Lightning Bolt",
        "Gray Ogre",
        "Giant Killer",
    ]);
    s.set_player_mana_pool(0, "20BBBBR");
    let konrad = s.force_permanent_on_battlefield(0, "Syr Konrad, the Grim");
    clear_summoning_sickness(&mut s, konrad);
    let victim = s.force_permanent_on_battlefield(1, "Gray Ogre");
    let mut expect = s.life(1);
    let mut check = |s: &mut Scenario, drop: i32, why: &str| {
        settle(s);
        expect -= drop;
        assert_eq!(s.life(1), expect, "{why}");
    };

    // Another creature dying counts once; the creature card entering the
    // graveyard from the battlefield is not a second trigger.
    crate::support::play::bolt(&mut s, victim);
    check(&mut s, 1, "another creature dies");

    // Each player milling a creature card is two entries; lands add nothing.
    let mill = |s: &mut Scenario| {
        s.set_player_mana_pool(0, "20B");
        crate::support::play::activate(s, konrad, 0);
        settle(s);
    };
    let ogre = pin_library_top(&mut s, 0, &["Gray Ogre", "Island"])[0];
    let killer = pin_library_top(&mut s, 1, &["Giant Killer", "Island"])[0];
    s.game_mut().enable_presentation();
    mill(&mut s);
    check(&mut s, 2, "creature cards milled from both libraries");
    let facts = s.game().presentation_facts(PlayerId(0));
    let seats: Vec<_> = facts
        .iter()
        .flat_map(|fact| &fact.lines)
        .filter_map(|line| match line.kind {
            PresentationKind::Milled { player, .. } => Some(player.0),
            _ => None,
        })
        .collect();
    assert_eq!(seats, [0, 1]);
    mill(&mut s);
    check(&mut s, 0, "land cards milled");

    // A creature card leaving your graveyard counts; leaving theirs doesn't.
    crate::support::play::move_and_settle(&mut s, ogre, ZoneType::Exile);
    check(&mut s, 1, "creature card leaves your graveyard");
    crate::support::play::move_and_settle(&mut s, killer, ZoneType::Exile);
    check(&mut s, 0, "creature card leaves their graveyard");

    // Konrad dying himself triggers nothing.
    let konrad_obj = card_of(&s, konrad);
    move_card(&mut s, konrad_obj, ZoneType::Graveyard);
    check(&mut s, 0, "Konrad's own death");
}

/// Kenrith's first ability affects only creatures on the battlefield when it
/// resolves.
#[test]
fn kenrith_haste_and_trample_skip_creatures_that_enter_later() {
    use crate::support::{game::clear_summoning_sickness, inspect::keywords};
    use managym::state::card::Keyword;

    let mut s = five_color_setup(&["Kenrith, the Returned King", "Gray Ogre"]);
    s.set_player_mana_pool(0, "20RGWUB");
    let kenrith = s.force_permanent_on_battlefield(0, "Kenrith, the Returned King");
    clear_summoning_sickness(&mut s, kenrith);
    activate(&mut s, kenrith, 0);
    settle(&mut s);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    assert!(!keywords(&s, ogre).has(Keyword::Trample));
    assert!(!keywords(&s, ogre).has(Keyword::Haste));
    assert!(keywords(&s, kenrith).has(Keyword::Trample));
}

/// A creature that dies at the same time as Konrad still triggers it, once for
/// each such creature.
#[test]
fn syr_konrad_triggers_for_creatures_dying_with_it() {
    use crate::support::{game::clear_summoning_sickness, play::spend_colorless};

    let mut s = five_color_setup(&[
        "Syr Konrad, the Grim",
        "Gray Ogre",
        "Craw Wurm",
        "Day of Judgment",
    ]);
    let konrad = s.force_permanent_on_battlefield(0, "Syr Konrad, the Grim");
    clear_summoning_sickness(&mut s, konrad);
    s.force_permanent_on_battlefield(0, "Gray Ogre");
    s.force_permanent_on_battlefield(1, "Craw Wurm");
    let life = s.life(1);
    cast(&mut s, "Day of Judgment");
    spend_colorless(&mut s);
    settle(&mut s);
    assert!(s
        .battlefield_permanents_named(0, "Syr Konrad, the Grim")
        .is_empty());
    s.assert_life(1, life - 2);
}

fn silence_board() -> Scenario {
    let mut s = five_color_setup(&["Deafening Silence", "Lightning Bolt", "Gray Ogre"]);
    s.force_permanent_on_battlefield(0, "Deafening Silence");
    s
}

fn put_in_hand(s: &mut Scenario, player: usize, name: &str) -> ObjectId {
    let card = force_new_card_in_hand(s, player, name);
    s.game_mut().scenario_refresh_priority().unwrap();
    card
}

fn bolt_player(s: &mut Scenario, card: ObjectId, player: usize) {
    cast_card(s, card);
    assert!(s.choose_target(Target::Player(PlayerId(player))));
    settle(s);
}

/// CR 601.3: one noncreature spell each turn, counted per player.
/// Creature spells neither count nor stop.
#[test]
fn deafening_silence_limits_each_player_to_one_noncreature_spell() {
    let mut s = silence_board();
    let first = put_in_hand(&mut s, 0, "Lightning Bolt");
    let ogre = put_in_hand(&mut s, 0, "Gray Ogre");
    cast_card(&mut s, ogre);
    settle(&mut s);
    let ogre = put_in_hand(&mut s, 0, "Gray Ogre");
    bolt_player(&mut s, first, 1);
    let second = put_in_hand(&mut s, 0, "Lightning Bolt");
    assert!(!can_cast(&s, second));
    assert!(can_cast(&s, ogre), "creature spells are not limited");

    let theirs = put_in_hand(&mut s, 1, "Lightning Bolt");
    s.pass_priority();
    assert!(can_cast(&s, theirs), "the other player still has theirs");
    bolt_player(&mut s, theirs, 0);

    s.advance_to_active_step(1, StepKind::Main);
    s.set_player_mana_pool(1, "R");
    let theirs = put_in_hand(&mut s, 1, "Lightning Bolt");
    assert!(can_cast(&s, theirs), "the count resets each turn");
}

/// The same limit from a resolved effect rather than a static: it counts the
/// turn's earlier casts, applies per player and ends with the turn.
#[test]
fn a_resolved_cast_limit_lasts_until_end_of_turn() {
    let mut s = five_color_setup(&["Lightning Bolt", "Gray Ogre"]);
    let limit = Effect::ApplyContinuous {
        affected: ObjectSelector::Players(PlayerSelector::EachPlayer),
        modification: Modification::CantCastMoreThan {
            spells: Box::new(CardPredicate::default()),
            each_turn: 1,
        },
        duration: EffectDuration::EndOfTurn,
    };
    let rule = put_in_hand(&mut s, 0, "Lightning Bolt");
    s.game_mut().state[rule].spell_effects = vec![limit].into();
    cast_card(&mut s, rule);
    settle(&mut s);

    let second = put_in_hand(&mut s, 0, "Lightning Bolt");
    assert!(!can_cast(&s, second), "the limiting spell itself counts");

    let theirs = put_in_hand(&mut s, 1, "Lightning Bolt");
    s.pass_priority();
    bolt_player(&mut s, theirs, 0);
    let theirs = put_in_hand(&mut s, 1, "Lightning Bolt");
    assert!(!can_cast(&s, theirs), "one each");

    s.advance_to_active_step(1, StepKind::Main);
    s.set_player_mana_pool(1, "R");
    let theirs = put_in_hand(&mut s, 1, "Lightning Bolt");
    assert!(can_cast(&s, theirs), "the effect ended with the turn");
}

/// A spell cast before Silence entered still counts, and so does Silence.
#[test]
fn deafening_silence_counts_earlier_casts_and_itself() {
    let mut s = five_color_setup(&["Deafening Silence", "Lightning Bolt"]);
    let bolt = put_in_hand(&mut s, 0, "Lightning Bolt");
    bolt_player(&mut s, bolt, 1);
    s.force_permanent_on_battlefield(0, "Deafening Silence");
    let second = put_in_hand(&mut s, 0, "Lightning Bolt");
    assert!(!can_cast(&s, second));

    let mut s = five_color_setup(&["Deafening Silence", "Lightning Bolt"]);
    let silence = put_in_hand(&mut s, 0, "Deafening Silence");
    cast_card(&mut s, silence);
    settle(&mut s);
    permanent_named(&s, "Deafening Silence");
    let bolt = put_in_hand(&mut s, 0, "Lightning Bolt");
    assert!(!can_cast(&s, bolt));
}

/// Oracle ruling (2019-10-04): a countered noncreature spell was still cast.
#[test]
fn deafening_silence_counts_a_countered_spell() {
    let mut s = five_color_setup(&["Deafening Silence", "Lightning Bolt", "Cancel"]);
    s.force_permanent_on_battlefield(0, "Deafening Silence");
    let bolt = put_in_hand(&mut s, 0, "Lightning Bolt");
    let cancel = put_in_hand(&mut s, 1, "Cancel");
    cast_card(&mut s, bolt);
    assert!(s.choose_target(Target::Player(PlayerId(1))));
    s.pass_priority();
    cast_card(&mut s, cancel);
    settle(&mut s);
    s.assert_life(1, 20);
    let second = put_in_hand(&mut s, 0, "Lightning Bolt");
    assert!(!can_cast(&s, second));
}

/// Escape to the Wilds exiles the top five cards, lets you play them through
/// your next turn, and allows an extra land this turn.
#[test]
fn escape_to_the_wilds_exiles_five_and_allows_an_extra_land() {
    use crate::support::{
        game::five_color_setup,
        inspect::can_play_land,
        play::{cast, settle},
    };
    use managym::state::zone::ZoneType;

    let mut s = five_color_setup(&[
        "Escape to the Wilds",
        "Forest",
        "Forest",
        "Forest",
        "Forest",
        "Forest",
        "Forest",
    ]);
    let before = s.zone_size(0, ZoneType::Library);
    cast(&mut s, "Escape to the Wilds");
    settle(&mut s);
    assert_eq!(s.zone_size(0, ZoneType::Exile), 5);
    assert_eq!(s.zone_size(0, ZoneType::Library), before - 6);
    let first = crate::support::game::force_new_card_in_hand(&mut s, 0, "Forest");
    let second = crate::support::game::force_new_card_in_hand(&mut s, 0, "Forest");
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(can_play_land(&s, first));
    crate::support::play::play_land(&mut s, "Forest");
    assert!(can_play_land(&s, second), "an additional land this turn");
}

/// Escape to the Wilds grants permission to play the exiled cards, not a new
/// timing: a land still needs a land play, and an unplayed card stays exiled.
#[test]
fn escape_to_the_wilds_keeps_normal_timing_and_unplayed_cards_stay_exiled() {
    use crate::support::{
        game::{five_color_setup, force_new_card_in_hand},
        inspect::{can_play_land, zone_of},
        play::{cast, play_land, settle},
    };
    use managym::state::{game_object::PlayerId, zone::ZoneType};

    let mut s = five_color_setup(&["Escape to the Wilds", "Forest"]);
    cast(&mut s, "Escape to the Wilds");
    settle(&mut s);
    let exiled = s
        .game()
        .state
        .zones
        .zone_objects(ZoneType::Exile, PlayerId(0))
        .to_vec();
    assert_eq!(exiled.len(), 5);
    let land = exiled
        .iter()
        .copied()
        .find(|&c| can_play_land(&s, c))
        .expect("a land among the top five");
    // Escape grants one extra land play this turn; spend both.
    let hand_land = force_new_card_in_hand(&mut s, 0, "Forest");
    s.game_mut().scenario_refresh_priority().unwrap();
    play_land(&mut s, "Forest");
    let _ = hand_land;
    s.game_mut().scenario_refresh_priority().unwrap();
    play_land(&mut s, "Forest");
    // No land play remains, so the exiled land cannot be played.
    assert!(!can_play_land(&s, land));
    assert_eq!(zone_of(&s, land), Some(ZoneType::Exile));
}
