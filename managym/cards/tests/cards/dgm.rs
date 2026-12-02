//! Dragon's Maze card interactions.
use crate::support::{
    game::{five_color_setup, five_color_unfunded_setup, force_new_card_in_hand},
    inspect::{card_of, library_card, tapped, zone_of},
    play::{activate, cast_card, command, pay_rest, play_land, resolve_top, tap_for_mana},
};
use managym::{
    agent::action::Action,
    flow::turn::StepKind,
    state::{
        mana::Mana,
        player::{ManaFloats, ManaPayment},
        zone::ZoneType,
    },
};

#[test]
fn mazes_end_enters_tapped_and_produces_colorless_after_untapping() {
    let mut s = five_color_unfunded_setup(&["Maze's End"]);
    s.game_mut().mana_floats[0] = ManaFloats::All;
    let maze = play_land(&mut s, "Maze's End");
    assert!(tapped(&s, maze));
    s.advance_to_active_step(0, StepKind::Upkeep);
    tap_for_mana(&mut s, maze);
    assert!(tapped(&s, maze));
    assert_eq!(
        s.game().state.players[0].mana_pool.mana(),
        &Mana::parse("C")
    );
}

#[test]
fn mazes_end_counts_distinct_gate_names_after_the_search() {
    let gates = [
        "Azorius Guildgate",
        "Boros Guildgate",
        "Dimir Guildgate",
        "Golgari Guildgate",
        "Gruul Guildgate",
        "Izzet Guildgate",
        "Orzhov Guildgate",
        "Rakdos Guildgate",
        "Selesnya Guildgate",
        "Simic Guildgate",
    ];
    let mut cards = gates.to_vec();
    cards.extend(["Maze's End", "Herald of Eternal Dawn"]);
    for (distinct, find, protected, wins) in [
        (9, false, false, false),
        (9, true, false, true),
        (10, false, false, true),
        (10, false, true, false),
    ] {
        let mut s = five_color_setup(&cards);
        for name in gates[..distinct].iter().chain([&gates[0]]) {
            s.force_permanent_on_battlefield(0, name);
        }
        let herald = protected.then(|| force_new_card_in_hand(&mut s, 1, "Herald of Eternal Dawn"));
        let maze = s.force_permanent_on_battlefield(0, "Maze's End");
        let source = card_of(&s, maze);
        s.game_mut().mana_payment[0] = ManaPayment::Auto;
        s.set_player_mana_pool(0, "3");
        activate(&mut s, maze, 1);
        if s.game().state.stack_objects.is_empty() {
            pay_rest(&mut s);
        }
        assert_eq!(zone_of(&s, source), Some(ZoneType::Hand));
        if let Some(herald) = herald {
            s.pass_priority();
            cast_card(&mut s, herald);
            if s.game().state.stack_objects.len() == 1 {
                pay_rest(&mut s);
            }
            assert_eq!(s.game().state.stack_objects.len(), 2);
            resolve_top(&mut s);
            assert_eq!(zone_of(&s, herald), Some(ZoneType::Battlefield));
        }
        resolve_top(&mut s);
        if find {
            let selected = library_card(&s, 0, gates[9]);
            command(
                &mut s,
                |action| matches!(action, Action::SelectCard { object, .. } if *object == selected),
            );
            assert_eq!(zone_of(&s, selected), Some(ZoneType::Battlefield));
        } else {
            command(&mut s, |action| matches!(action, Action::Decline { .. }));
        }
        assert_eq!(s.game().is_game_over(), wins);
        assert_eq!(s.game().winner_index(), wins.then_some(0));
    }
}

#[test]
fn foundations_grant_unflinching_courage() {
    use managym::state::card::Keyword;
    crate::check_attachment_grant(
        "Unflinching Courage",
        None,
        (4, 4),
        &[Keyword::Trample, Keyword::Lifelink],
    );
}

#[test]
fn cr_601_3e_melek_and_garruks_horde_adventure_faces() {
    use crate::support::{
        game::pin_top,
        inspect::{has_action, library_top, top_spell},
        play::{choose, spend_colorless},
    };
    use managym::{
        agent::observation::Observation,
        state::{
            card::SpellProfile,
            game_object::{PlayerId, Target},
        },
    };

    for (source, allowed) in [
        ("Melek, Izzet Paragon", SpellProfile::Adventure),
        ("Garruk's Horde", SpellProfile::Front),
    ] {
        let mut s = five_color_setup(&[source, "Giant Killer", "Bear Cub", "Hill Giant"]);
        s.force_permanent_on_battlefield(0, source);
        let tops = pin_top(&mut s, &["Giant Killer", "Bear Cub"]);
        let big = s.force_permanent_on_battlefield(1, "Hill Giant");
        crate::support::game::until_end_of_turn(
            &mut s,
            big,
            managym::state::effect::Modification::pump(1, 0),
        );
        s.game_mut().scenario_refresh_priority().unwrap();
        for viewer in [PlayerId(0), PlayerId(1)] {
            let obs = Observation::for_player(s.game(), viewer);
            let visible: Vec<_> = obs
                .agent_cards
                .iter()
                .chain(&obs.opponent_cards)
                .filter(|card| card.zone == ZoneType::Library)
                .map(|card| card.characteristics.name.as_str())
                .collect();
            assert_eq!(visible, ["Giant Killer"]);
        }
        let mut hypothesis = s.game().clone();
        hypothesis.determinize(PlayerId(1), 987).unwrap();
        assert_eq!(
            hypothesis.state.zones.top(ZoneType::Library, PlayerId(0)),
            Some(tops[0])
        );
        assert!(has_action(
            &s,
            |action| matches!(action, Action::CastSpell { object, profile, .. } if *object == tops[0] && *profile == allowed)
        ));
        assert!(!has_action(
            &s,
            |action| matches!(action, Action::CastSpell { object, profile, .. } if *object == tops[0] && *profile != allowed)
        ));
        choose(
            &mut s,
            |action| matches!(action, Action::CastSpell { object, profile, .. } if *object == tops[0] && *profile == allowed),
        );
        if allowed == SpellProfile::Adventure {
            assert!(s.choose_target(Target::Permanent(big)));
            spend_colorless(&mut s);
            assert_eq!(s.game().state.stack_objects.len(), 2, "Melek also triggers");
        } else if s.game().state.stack_objects.is_empty() {
            pay_rest(&mut s);
        }
        let spell = top_spell(&s);
        assert_eq!(spell.cast_from, ZoneType::Library);
        assert_eq!(spell.profile, allowed);
        assert_eq!(spell.object.slot(), tops[0].slot());
        assert_eq!(
            s.game().state[spell.object].name,
            if allowed == SpellProfile::Adventure {
                "Chop Down"
            } else {
                "Giant Killer"
            },
        );
        assert_eq!(library_top(&s, 0), tops[1]);
        let obs = Observation::for_player(s.game(), PlayerId(1));
        assert_eq!(
            obs.opponent_cards
                .iter()
                .filter(|card| card.zone == ZoneType::Library)
                .map(|card| card.characteristics.name.as_str())
                .collect::<Vec<_>>(),
            ["Bear Cub"],
        );
    }
}

#[test]
fn cr_401_6_melek_renews_a_reexposed_library_top() {
    use crate::support::{
        game::{move_card, pin_top},
        inspect::{has_action, library_top},
    };
    use managym::{agent::observation::Observation, state::game_object::PlayerId};

    let mut s = five_color_setup(&["Melek, Izzet Paragon", "Garruk's Horde", "Lightning Bolt"]);
    let melek = s.force_permanent_on_battlefield(0, "Melek, Izzet Paragon");
    let melek = card_of(&s, melek);
    let horde = s.force_permanent_on_battlefield(0, "Garruk's Horde");
    let horde = card_of(&s, horde);
    let [top] = pin_top(&mut s, &["Lightning Bolt"]).try_into().unwrap();
    s.game_mut().scenario_refresh_priority().unwrap();
    let view = |s: &crate::support::game::Scenario| Observation::for_player(s.game(), PlayerId(1));
    let shown_id = |obs: Observation| {
        obs.opponent_cards
            .into_iter()
            .find(|card| card.zone == ZoneType::Library)
            .map(|card| card.id)
    };
    let public_id = shown_id(view(&s)).expect("continuously revealed top");
    let definition = s.game().state[top].definition_id.0;
    let physical = s.game().state.card_of(top).unwrap();

    move_card(&mut s, horde, ZoneType::Hand);
    assert_eq!(library_top(&s, 0), top);
    assert_eq!(shown_id(view(&s)), Some(public_id));

    let melek = move_card(&mut s, melek, ZoneType::Hand);
    let concealed = view(&s);
    assert_eq!(concealed.opponent.known_library.get(&0), Some(&definition));
    assert_eq!(shown_id(concealed), None);

    // Both the live game and an exact fork must renew the same appearance,
    // including when no decision was published during the concealed interval.
    let mut fork = s.clone();
    let reveal = |s: &mut crate::support::game::Scenario| {
        move_card(s, melek, ZoneType::Battlefield);
        s.game_mut().scenario_refresh_priority().unwrap();
        let renewed = library_top(s, 0);
        let id = shown_id(view(s)).expect("revealed again");
        assert_ne!(id, public_id);
        assert_eq!(s.game().state.object_of(physical), renewed);
        assert_eq!(renewed.slot(), top.slot());
        assert_eq!(renewed.generation(), top.generation() + 1);
        assert!(s.game().state.object(top).is_err());
        assert!(has_action(
            s,
            |action| matches!(action, Action::CastSpell { object, .. } if *object == renewed)
        ));
        assert!(!has_action(
            s,
            |action| matches!(action, Action::CastSpell { object, .. } if *object == top)
        ));
        let mut hypothesis = s.game().clone();
        hypothesis.determinize(PlayerId(1), 987).unwrap();
        assert_eq!(
            hypothesis.state.zones.top(ZoneType::Library, PlayerId(0)),
            Some(renewed)
        );
        (renewed, id)
    };
    assert_eq!(reveal(&mut s), reveal(&mut fork));
}

#[test]
fn cr_401_5_controller_only_look_keeps_the_library_top_private() {
    use crate::support::game::pin_top;
    use managym::{agent::observation::Observation, state::game_object::PlayerId};

    let mut s = five_color_setup(&["Vizier of the Menagerie", "Bear Cub"]);
    s.force_permanent_on_battlefield(0, "Vizier of the Menagerie");
    let [top] = pin_top(&mut s, &["Bear Cub"]).try_into().unwrap();
    s.game_mut().scenario_refresh_priority().unwrap();
    let own = Observation::for_player(s.game(), PlayerId(0));
    let other = Observation::for_player(s.game(), PlayerId(1));
    assert!(own.agent_cards.iter().any(|card| {
        card.zone == ZoneType::Library && card.id == s.game().state[top].id.0 as i32
    }));
    assert!(!other
        .opponent_cards
        .iter()
        .any(|card| card.zone == ZoneType::Library));
    assert!(other.opponent.known_library.is_empty());
}

fn sacrifice_colossus_for_mana(
    s: &mut crate::support::game::Scenario,
) -> managym::state::game_object::PermanentId {
    use managym::state::{
        ability::{Effect, EffectValue},
        card::ActivatedAbilityDefinition,
    };

    let colossus = s.force_permanent_on_battlefield(0, "Darksteel Colossus");
    let object = card_of(s, colossus);
    // The printed replacement shuffles the source into the library as the
    // sacrifice cost is paid, before the activating player names a color.
    s.game_mut().state[object].activated_abilities = vec![ActivatedAbilityDefinition {
        sacrifice_source: true,
        effects: vec![Effect::AddOneColorManaValue {
            amount: EffectValue::Fixed(1),
            chosen_color: false,
            creature_purposes: Vec::new(),
        }],
        ..Default::default()
    }];
    colossus
}

fn assert_library_top_visibility(s: &crate::support::game::Scenario, visible: bool) {
    use crate::support::inspect::library_top;
    use managym::{
        agent::observation::Observation, possible_worlds::PossibleWorldSpace,
        state::game_object::PlayerId,
    };

    let owner = PlayerId(0);
    let top = library_top(s, owner.0);
    let id = s.game().state[top].id.0 as i32;
    let definition = s.game().state[top].definition_id.0;
    for viewer in [PlayerId(0), PlayerId(1)] {
        let view = Observation::for_player(s.game(), viewer);
        let (cards, known) = if owner == viewer {
            (&view.agent_cards, &view.agent.known_library)
        } else {
            (&view.opponent_cards, &view.opponent.known_library)
        };
        assert_eq!(
            cards
                .iter()
                .filter(|card| card.zone == ZoneType::Library)
                .map(|card| card.id)
                .collect::<Vec<_>>(),
            visible.then_some(id).as_slice(),
        );
        assert_eq!(known.get(&0).copied(), visible.then_some(definition));
    }

    // The payer may sample at all these boundaries, including their own
    // in-flight spell. Both samplers use the same viewer evidence.
    let space = PossibleWorldSpace::for_viewer(s.game(), owner);
    let mut sampled_top = false;
    let mut materialized_top = false;
    for seed in [19, 41, 69] {
        let mut sampled = s.game().clone();
        sampled.determinize(owner, seed).unwrap();
        let exact = space
            .materialize(s.game(), &space.worlds()[0], seed)
            .unwrap();
        let keeps_top = |game: &managym::flow::game::Game| {
            game.state.zones.top(ZoneType::Library, owner) == Some(top)
        };
        if visible {
            assert!(keeps_top(&sampled));
            assert!(keeps_top(&exact));
        }
        sampled_top |= !keeps_top(&sampled);
        materialized_top |= !keeps_top(&exact);
    }
    if !visible {
        assert!(sampled_top);
        assert!(materialized_top);
    }
}

#[test]
fn cr_401_5_melek_reveals_a_new_top_when_mana_activation_costs_are_paid() {
    use crate::support::{
        game::pin_top,
        inspect::library_top,
        play::{choose, choose_mode},
    };
    use managym::search_state::witness;

    for nested in [false, true] {
        let mut s = five_color_unfunded_setup(&[
            "Melek, Izzet Paragon",
            "Darksteel Colossus",
            "Bear Cub",
            "Prophetic Prism",
        ]);
        s.force_permanent_on_battlefield(0, "Melek, Izzet Paragon");
        let colossus = sacrifice_colossus_for_mana(&mut s);
        let prism = nested.then(|| s.force_permanent_on_battlefield(0, "Prophetic Prism"));
        let [old_top] = pin_top(&mut s, &["Bear Cub"]).try_into().unwrap();
        s.allow_priority_floats();
        if let Some(prism) = prism {
            activate(&mut s, prism, 0);
        }
        choose(
            &mut s,
            |action| matches!(action, Action::ActivateAbility { permanent, ability_index: 0, .. } if *permanent == colossus),
        );
        let new_top = library_top(&s, 0);
        assert_ne!(new_top, old_top);
        assert_library_top_visibility(&s, !nested);
        let mut fork = s.clone();
        fork.restore(&s.snapshot());
        assert_eq!(witness(s.game()), witness(fork.game()));
        for s in [&mut s, &mut fork] {
            // Pick the Colossus's output. If the Prism was activated, this
            // pays its fee and the next prompt is the Prism's own output.
            choose_mode(s, 2);
            assert_library_top_visibility(s, true);
            if nested {
                choose_mode(s, 2);
                assert_library_top_visibility(s, true);
            }
        }
        assert_eq!(witness(s.game()), witness(fork.game()));
    }
}

#[test]
fn cr_401_5_mana_activation_during_cast_leaves_its_new_top_hidden() {
    use crate::support::{
        game::{move_to_hand, pin_top},
        inspect::{has_action, library_top},
        play::{choose, choose_mode, pay_rest},
    };
    use managym::state::game_object::{PlayerId, Target};

    let mut s = five_color_unfunded_setup(&[
        "Melek, Izzet Paragon",
        "Darksteel Colossus",
        "Bear Cub",
        "Sorin's Thirst",
    ]);
    s.force_permanent_on_battlefield(0, "Melek, Izzet Paragon");
    let colossus = sacrifice_colossus_for_mana(&mut s);
    assert!(s
        .game_mut()
        .create_token("token.treasure", PlayerId(0))
        .is_some());
    let target = s.force_permanent_on_battlefield(1, "Bear Cub");
    let spell = move_to_hand(&mut s, "Sorin's Thirst");
    let old_top = pin_top(&mut s, &["Bear Cub"])[0];

    cast_card(&mut s, spell);
    assert!(s.choose_target(Target::Permanent(target)));
    choose(
        &mut s,
        |action| matches!(action, Action::ActivateAbility { permanent, .. } if *permanent == colossus),
    );
    let new_top = library_top(&s, 0);
    assert_ne!(new_top, old_top);
    assert_library_top_visibility(&s, false);

    let snapshot = s.snapshot();
    let witness = managym::search_state::witness(s.game());
    let canonical: serde_json::Value = serde_json::from_slice(&witness.authority.bytes).unwrap();
    assert_eq!(canonical["match_state"]["library_top_announcement"], 1);
    let mut fork = s.clone();
    fork.restore(&snapshot);
    for s in [&mut s, &mut fork] {
        choose_mode(s, 2);
        assert_library_top_visibility(s, false);
        assert!(has_action(s, |action| matches!(
            action,
            Action::ActivateAbility { .. }
        )));
        pay_rest(s);
        assert_eq!(library_top(s, 0).slot(), new_top.slot());
        assert_library_top_visibility(s, true);
    }
    assert_eq!(
        managym::search_state::witness(s.game()),
        managym::search_state::witness(fork.game())
    );
}

#[test]
fn melek_reveals_each_card_drawn_between_decisions() {
    use crate::support::game::pin_top;
    use managym::{agent::observation::Observation, state::game_object::PlayerId};

    for revealed in [false, true] {
        let mut s = five_color_setup(&["Melek, Izzet Paragon", "Bear Cub"]);
        if revealed {
            s.force_permanent_on_battlefield(0, "Melek, Izzet Paragon");
        }
        let [first, second, third] = pin_top(&mut s, &["Bear Cub", "Bear Cub", "Bear Cub"])
            .try_into()
            .unwrap();
        assert_ne!(s.game().state[first].id, s.game().state[second].id);
        let definition = s.game().state[first].definition_id.0;
        let next_id = s.game().state[third].id.0 as i32;
        s.game_mut().scenario_refresh_priority().unwrap();
        s.game_mut().draw_cards(PlayerId(0), 2);

        let observation = Observation::for_player(s.game(), PlayerId(1));
        assert_eq!(
            observation.opponent.known_hand.get(&definition).copied(),
            revealed.then_some(2),
        );
        assert_eq!(
            observation
                .opponent_cards
                .iter()
                .find(|card| card.zone == ZoneType::Library)
                .map(|card| card.id),
            revealed.then_some(next_id),
        );
    }
}
