//! Dragon's Maze card interactions.
use crate::support::{
    game::{five_color_setup, five_color_unfunded_setup, force_new_card_in_hand},
    inspect::{card_of, library_card, tapped, zone_of},
    play::{activate, cast_card, command, pay_rest, play_land, resolve_top, tap_for_mana},
};
use managym::state::card::TextSwap;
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

// Release notes: fdn/gates #1 (CR 205.3i)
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
        (8, true, false, false),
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
        pay_rest(&mut s);
        assert_eq!(zone_of(&s, source), Some(ZoneType::Hand));
        if let Some(herald) = herald {
            s.pass_priority();
            cast_card(&mut s, herald);
            pay_rest(&mut s);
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
        if find && !wins {
            assert!(crate::support::inspect::can_play_land(
                &s,
                crate::support::inspect::now(&s, source)
            ));
            let replayed = play_land(&mut s, "Maze's End");
            assert!(tapped(&s, replayed));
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
        }
        pay_rest(&mut s);
        let spell = top_spell(&s);
        assert_eq!(spell.cast_from, Some(ZoneType::Library));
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

fn reveals_since(
    s: &crate::support::game::Scenario,
    cursor: usize,
    owner: managym::state::game_object::PlayerId,
) -> Vec<managym::state::card::CardDefId> {
    use managym::flow::event::GameEvent;

    s.game()
        .state
        .events
        .iter()
        .skip(cursor)
        .filter_map(|event| match *event {
            GameEvent::CardRevealed {
                owner: seat,
                definition,
            } if seat == owner => Some(definition),
            _ => None,
        })
        .collect()
}

#[test]
fn cr_701_20d_bribery_retires_the_revealed_top_even_when_it_returns() {
    use crate::support::{
        game::move_card,
        inspect::{has_action, library, library_top},
        play::{cast, spend_colorless, target_opponent},
    };
    use managym::{
        agent::observation::Observation, decision::SemanticError, search_state::witness,
        state::game_object::PlayerId,
    };

    let owner = PlayerId(1);
    let names = ["Bear Cub", "Opt", "Island", "Mountain", "Lightning Bolt"];
    let mut search = five_color_setup(&[
        "Bribery",
        "Melek, Izzet Paragon",
        "Bear Cub",
        "Lightning Bolt",
        "Opt",
    ]);
    let remaining = names.map(|name| library_card(&search, owner.0, name));
    for object in library(&search, owner.0) {
        if !remaining.contains(&object) {
            move_card(&mut search, object, ZoneType::Graveyard);
        }
    }
    for object in remaining {
        search
            .game_mut()
            .state
            .zones
            .reposition(ZoneType::Library, owner, object, usize::MAX);
    }
    search.force_permanent_on_battlefield(owner.0, "Melek, Izzet Paragon");
    cast(&mut search, "Bribery");
    target_opponent(&mut search);
    spend_colorless(&mut search);
    resolve_top(&mut search);

    let old = remaining[4];
    let physical = search.game().state.card_of(old).unwrap();
    let old_viewer_id = search.game().state[old].id;
    let cursor = search.game().state.events.len();
    let before = witness(search.game());
    let mut sampled = search.game().clone();
    sampled.shuffle_unseen_libraries(7);
    sampled.determinize(PlayerId(0), 7).unwrap();
    assert_eq!(
        sampled
            .state
            .zones
            .zone_objects(ZoneType::Library, owner)
            .to_vec(),
        remaining
    );
    assert_eq!(sampled.state[old].id, old_viewer_id);
    assert_eq!(sampled.state.events.len(), cursor);
    assert_eq!(witness(search.game()), before);

    for (seed, same_card) in [(2, true), (3, false)] {
        let mut s = search.clone();
        s.game_mut().reseed(seed);
        let snapshot = s.snapshot();
        let (fork, spent) = command(&mut s, |action| matches!(action, Action::Decline { .. }));
        let renewed = s.game().state.object_of(physical);
        let top = library_top(&s, owner.0);
        assert_eq!(top == renewed, same_card);
        assert_eq!(renewed.slot(), old.slot());
        assert_eq!(renewed.generation(), old.generation() + 1);
        assert_ne!(s.game().state[renewed].id, old_viewer_id);
        assert!(s.game().state.object(old).is_err());
        let definition = s.game().state[top].definition_id;
        assert_eq!(reveals_since(&s, cursor, owner), [definition]);
        assert_eq!(reveals_since(&fork, cursor, owner), [definition]);
        for viewer in [PlayerId(0), owner] {
            let view = Observation::for_player(s.game(), viewer);
            let (player, cards) = if viewer == owner {
                (view.agent, view.agent_cards)
            } else {
                (view.opponent, view.opponent_cards)
            };
            assert_eq!(player.known_library.get(&0), Some(&definition.0));
            assert_eq!(
                cards
                    .iter()
                    .filter(|card| card.zone == ZoneType::Library)
                    .map(|card| card.id)
                    .collect::<Vec<_>>(),
                [s.game().state[top].id.0 as i32]
            );
        }
        assert!(matches!(
            s.game_mut().execute_semantic_command(&spent),
            Err(SemanticError::StaleRevision { .. })
        ));
        if same_card {
            s.pass_priority();
            assert!(!has_action(
                &s,
                |action| matches!(action, Action::CastSpell { object, .. } if *object == old)
            ));
            command(
                &mut s,
                |action| matches!(action, Action::CastSpell { object, .. } if *object == renewed),
            );
        }
        s.restore(&snapshot);
        assert_eq!(s.game().state.object_of(physical), old);
        assert_eq!(s.game().state[old].id, old_viewer_id);
        assert_eq!(
            s.game().state.players[owner.0].known_library.public.get(&0),
            Some(&search.game().state[old].definition_id)
        );
        s.game_mut().execute_semantic_command(&spent).unwrap();
        assert_eq!(witness(s.game()), witness(fork.game()));
        assert_eq!(reveals_since(&s, cursor, owner), [definition]);
    }
}

#[test]
fn cr_701_20d_melek_scry_and_surveil_retire_the_reordered_top() {
    use crate::support::{
        game::pin_top,
        inspect::library,
        play::{cast, choose, spend_colorless},
    };
    use managym::{
        agent::action::ActionSpaceKind,
        experience::ObjectRenderId,
        flow::{decision::Decision, decision_group::DecisionChoice},
        search_state::witness,
        state::game_object::PlayerId,
    };

    let owner = PlayerId(0);
    for spell in ["Gather the White Lotus", "Esper Origins"] {
        let mut s = five_color_setup(&[spell, "Melek, Izzet Paragon", "Lightning Bolt", "Opt"]);
        s.force_permanent_on_battlefield(0, "Melek, Izzet Paragon");
        let [old, next] = pin_top(&mut s, &["Lightning Bolt", "Opt"])
            .try_into()
            .unwrap();
        let physical = s.game().state.card_of(old).unwrap();
        let old_id = s.game().state[old].id;
        cast(&mut s, spell);
        spend_colorless(&mut s);
        resolve_top(&mut s);
        s.game_mut().skip_trivial = false;
        let surveil = spell == "Esper Origins";
        if surveil {
            assert!(matches!(
                s.game().state.suspended_decision.as_ref().unwrap().decision,
                Decision::Surveil { .. }
            ));
            choose(&mut s, |action| matches!(action, Action::Decline { .. }));
        } else {
            assert_eq!(s.action_space().kind, ActionSpaceKind::Scry);
        }
        let lib = library(&s, 0);
        let card = |object: managym::state::game_object::ObjectId| ObjectRenderId {
            entity: s.game().state[object].id.0,
            incarnation: object.generation(),
        };
        let choice = if surveil {
            DecisionChoice::OrderLibrary {
                order: vec![card(next), card(old)],
            }
        } else {
            DecisionChoice::Scry {
                top: vec![card(next)],
                bottom: vec![card(old)],
            }
        };
        let cursor = s.game().state.events.len();
        let before = witness(s.game());
        let plan = s.game().preview(None, &choice).unwrap();
        assert!(plan.complete && plan.refused.is_none());
        assert_eq!(plan.steps.len(), 2);
        assert_eq!(witness(s.game()), before);
        let mut grouped = s.clone();
        grouped.game_mut().submit(None, &choice).unwrap();
        s.step_action(plan.steps[0].action_index);
        assert_eq!(library(&s, 0), lib);
        assert!(reveals_since(&s, cursor, owner).is_empty());
        s.step_action(plan.steps[1].action_index);
        assert_eq!(witness(s.game()), witness(grouped.game()));

        let renewed = s.game().state.object_of(physical);
        let lib = library(&s, 0);
        assert_eq!(lib.last(), Some(&next));
        assert_eq!(lib[if surveil { lib.len() - 2 } else { 0 }], renewed);
        assert_ne!(s.game().state[renewed].id, old_id);
        assert!(s.game().state.object(old).is_err());
        assert_eq!(
            reveals_since(&s, cursor, owner),
            [s.game().state[next].definition_id]
        );
    }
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
        ability::{Effect, EffectValue, PaymentCost},
        card::ActivatedAbilityDefinition,
        payment::How,
    };

    let colossus = s.force_permanent_on_battlefield(0, "Darksteel Colossus");
    let object = card_of(s, colossus);
    // The printed replacement shuffles the source into the library as the
    // sacrifice cost is paid, before the activating player names a color.
    s.game_mut().state[object].activated_abilities = vec![ActivatedAbilityDefinition {
        costs: vec![PaymentCost::source(How::Sacrificed)],
        effects: vec![Effect::AddOneColorManaValue {
            amount: EffectValue::Fixed(1),
            chosen_color: false,
            restriction: None,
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
    let cursor = s.game().state.events.len();
    let colossus_def = s.game().state[card_of(&s, colossus)].definition_id;
    choose(
        &mut s,
        |action| matches!(action, Action::ActivateAbility { permanent, .. } if *permanent == colossus),
    );
    let new_top = library_top(&s, 0);
    assert_ne!(new_top, old_top);
    assert!(s.game().state.object(old_top).is_err());
    assert_eq!(reveals_since(&s, cursor, PlayerId(0)), [colossus_def]);
    assert_library_top_visibility(&s, false);

    let snapshot = s.snapshot();
    let witness = managym::search_state::witness(s.game());
    let canonical: serde_json::Value = serde_json::from_slice(&witness.authority.bytes).unwrap();
    assert_eq!(canonical["match_state"]["library_top_announcement"], 1);
    let mut fork = s.clone();
    fork.restore(&snapshot);
    let cursor = s.game().state.events.len();
    for s in [&mut s, &mut fork] {
        choose_mode(s, 2);
        assert_library_top_visibility(s, false);
        assert!(has_action(s, |action| matches!(
            action,
            Action::ActivateAbility { .. }
        )));
        pay_rest(s);
        assert_eq!(library_top(s, 0).slot(), new_top.slot());
        assert_eq!(
            reveals_since(s, cursor, PlayerId(0)),
            [s.game().state[new_top].definition_id]
        );
        assert_library_top_visibility(s, true);
    }
    assert_eq!(
        managym::search_state::witness(s.game()),
        managym::search_state::witness(fork.game())
    );
}

#[test]
fn revealed_library_top_is_updated_after_each_individual_draw() {
    use crate::support::game::pin_top;
    use managym::{agent::observation::Observation, state::game_object::PlayerId};

    for source in [None, Some("Melek, Izzet Paragon"), Some("Garruk's Horde")] {
        let mut s = five_color_setup(&["Melek, Izzet Paragon", "Garruk's Horde"]);
        if let Some(name) = source {
            s.force_permanent_on_battlefield(0, name);
        }
        let [first, second, third] = pin_top(&mut s, &["Island", "Forest", "Plains"])
            .try_into()
            .unwrap();
        let definitions = [first, second, third].map(|id| s.game().state[id].definition_id);
        let next_id = s.game().state[third].id.0 as i32;
        s.game_mut().scenario_refresh_priority().unwrap();
        let cursor = s.game().state.events.len();
        s.game_mut().draw_cards(PlayerId(0), 2);

        let observation = Observation::for_player(s.game(), PlayerId(1));
        assert_eq!(
            reveals_since(&s, cursor, PlayerId(0)),
            if source.is_some() {
                &definitions[1..]
            } else {
                &[]
            },
        );
        for definition in &definitions[..2] {
            assert_eq!(
                observation.opponent.known_hand.get(&definition.0).copied(),
                source.map(|_| 1),
            );
        }
        assert_eq!(
            observation
                .opponent_cards
                .iter()
                .find(|card| card.zone == ZoneType::Library)
                .map(|card| card.id),
            source.map(|_| next_id),
        );
    }
}

#[test]
fn melek_copies_a_targetless_sorcery_at_normal_cast_timing() {
    use crate::support::{
        game::{move_to_hand, pin_top},
        inspect::{can_cast, top_spell},
        play::{cast, target_opponent},
    };
    use managym::state::game_object::{ObjectKind, PlayerId, Target};

    let mut s = five_color_setup(&[
        "Melek, Izzet Paragon",
        "Divination",
        "Lightning Bolt",
        "Cancel",
    ]);
    s.force_permanent_on_battlefield(0, "Melek, Izzet Paragon");
    let divination = pin_top(&mut s, &["Divination"])[0];
    s.game_mut().scenario_refresh_priority().unwrap();
    let mut combat = s.clone();
    combat.advance_to_step(StepKind::BeginningOfCombat);
    combat.set_player_mana_pool(0, "2U");
    combat.game_mut().scenario_refresh_priority().unwrap();
    assert!(!can_cast(&combat, divination));
    let mut response = s.clone();
    cast(&mut response, "Lightning Bolt");
    target_opponent(&mut response);
    assert!(!can_cast(&response, divination));

    let cancel = force_new_card_in_hand(&mut s, 1, "Cancel");
    s.set_player_mana_pool(0, "2U");
    cast_card(&mut s, divination);
    pay_rest(&mut s);
    assert_eq!(s.game().state.stack_objects.len(), 2);
    assert_eq!(s.game().state.players[0].mana_pool.total(), 0);
    resolve_top(&mut s);
    let copy = top_spell(&s);
    assert_eq!(copy.controller, PlayerId(0));
    assert_eq!(s.game().state[copy.object].kind(), ObjectKind::Copy);
    assert!(copy.answers.chosen.is_empty());
    assert_eq!(s.game().state.turn.casts.this_turn[0].len(), 1);
    s.assert_zone_size(0, ZoneType::Hand, 0);
    let target = Target::StackSpell(copy.object);
    let mut unopposed = s.clone();
    resolve_top(&mut unopposed);
    unopposed.assert_zone_size(0, ZoneType::Hand, 2);

    s.pass_priority();
    cast_card(&mut s, cancel);
    assert!(s.choose_target(target));
    pay_rest(&mut s);
    resolve_top(&mut s);
    s.assert_zone_size(0, ZoneType::Hand, 0);
    resolve_top(&mut s);
    s.assert_zone_size(0, ZoneType::Hand, 2);
    s.set_player_mana_pool(0, "2U");
    let from_hand = move_to_hand(&mut s, "Divination");
    cast_card(&mut s, from_hand);
    pay_rest(&mut s);
    assert_eq!(top_spell(&s).cast_from, Some(ZoneType::Hand));
    assert_eq!(s.game().state.stack_objects.len(), 1);
}

#[test]
fn melek_waits_for_fling_payment_then_copies_the_original_sacrifice() {
    use crate::support::{
        game::{pin_top, until_end_of_turn},
        inspect::zone_of,
        play::{choose, select_card, target_opponent},
    };
    use managym::{agent::action::ActionSpaceKind, state::effect::Modification};

    let mut s = five_color_unfunded_setup(&["Melek, Izzet Paragon", "Fling", "Hill Giant"]);
    s.force_permanent_on_battlefield(0, "Melek, Izzet Paragon");
    let giant = s.force_permanent_on_battlefield(0, "Hill Giant");
    let creature = card_of(&s, giant);
    until_end_of_turn(&mut s, giant, Modification::pump(3, 0));
    let [fling, _] = pin_top(&mut s, &["Fling", "Forest"]).try_into().unwrap();
    s.game_mut().scenario_refresh_priority().unwrap();
    assert_library_top_visibility(&s, true);
    s.set_player_mana_pool(0, "1R");
    cast_card(&mut s, fling);
    assert_library_top_visibility(&s, false);
    target_opponent(&mut s);
    assert_library_top_visibility(&s, false);
    select_card(&mut s, creature);
    pay_rest(&mut s);
    assert_eq!(zone_of(&s, creature), Some(ZoneType::Graveyard));
    assert_library_top_visibility(&s, true);
    assert_eq!(s.game().state.players[0].mana_pool.total(), 0);
    resolve_top(&mut s);
    choose(&mut s, |action| matches!(action, Action::Decline { .. }));
    assert_eq!(s.action_space().kind, ActionSpaceKind::Priority);
    resolve_top(&mut s);
    s.assert_life(1, 14);
    resolve_top(&mut s);
    s.assert_life(1, 8);
}

#[test]
fn melek_copies_the_paid_cleave_profile() {
    use crate::support::{
        game::pin_top,
        inspect::{can_cast, top_spell},
        play::{cast_profile, choose, choose_mode, settle},
    };
    use managym::state::{card::SpellProfile, game_object::Target};

    let mut s = five_color_unfunded_setup(&["Melek, Izzet Paragon", "Lantern Flare", "Hill Giant"]);
    s.force_permanent_on_battlefield(0, "Melek, Izzet Paragon");
    let giant = s.force_permanent_on_battlefield(1, "Hill Giant");
    let flare = pin_top(&mut s, &["Lantern Flare"])[0];
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(!can_cast(&s, flare));
    s.set_player_mana_pool(0, "4RW");
    cast_profile(&mut s, flare, SpellProfile::Swapped(TextSwap::Cleave));
    choose_mode(&mut s, 4);
    assert!(s.choose_target(Target::Permanent(giant)));
    pay_rest(&mut s);
    resolve_top(&mut s);
    choose(&mut s, |action| matches!(action, Action::Decline { .. }));
    assert_eq!(
        (top_spell(&s).profile, top_spell(&s).x),
        (SpellProfile::Swapped(TextSwap::Cleave), 4)
    );
    assert!(top_spell(&s).spent.is_empty());
    resolve_top(&mut s);
    assert!(s.game().permanent_object(giant).is_none());
    s.assert_life(0, 24);
    settle(&mut s);
}

/// CR 707.10: Melek's copy of a spell cast from the library top keeps the
/// value chosen for X. Mind Twist stands in for Red Sun's Zenith.
#[test]
fn melek_copies_an_x_spell_with_the_same_x() {
    use crate::support::{
        game::pin_top,
        play::{choose, choose_mode, settle, spend_colorless, target_opponent},
    };
    use managym::agent::action::ActionSpaceKind;

    let mut s = five_color_setup(&["Melek, Izzet Paragon", "Mind Twist", "Hill Giant"]);
    s.force_permanent_on_battlefield(0, "Melek, Izzet Paragon");
    for name in ["Hill Giant", "Forest"] {
        for _ in 0..4 {
            force_new_card_in_hand(&mut s, 1, name);
        }
    }
    let top = pin_top(&mut s, &["Mind Twist"])[0];
    s.game_mut().scenario_refresh_priority().unwrap();
    choose(
        &mut s,
        |action| matches!(action, Action::CastSpell { object, .. } if *object == top),
    );
    choose_mode(&mut s, 3);
    if s.action_space().kind == ActionSpaceKind::ChooseTarget {
        target_opponent(&mut s);
    }
    spend_colorless(&mut s);
    assert_eq!(s.game().state.stack_objects.len(), 2, "Melek triggers");
    settle(&mut s);
    assert_eq!(s.zone_size(1, ZoneType::Hand), 2);
}

#[test]
fn unflinching_courage_does_not_duplicate_lifelink() {
    let mut s = crate::support::game::five_color_setup(&["Unflinching Courage", "Healer's Hawk"]);
    let attacker = s.force_permanent_on_battlefield(0, "Healer's Hawk");
    crate::support::play::cast(&mut s, "Unflinching Courage");
    assert!(s.choose_target(managym::state::game_object::Target::Permanent(attacker)));
    crate::support::play::spend_colorless(&mut s);
    crate::support::play::settle(&mut s);
    crate::support::cards::assert_one_lifelink_gain(&mut s, attacker, 3);
}
