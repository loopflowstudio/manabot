//! Every entered source creates a separately castable copy of its own inset.
use crate::cast_prepared_insets;
use crate::support::{
    game::{
        enter_battlefield, five_color_setup, inject_ability, move_from_library,
        response_priority_setup, Scenario,
    },
    inspect::{card_of, permanent, permanent_named, permanent_of, zone_of},
    play::{activate, cast_card, castable, settle},
};
use managym::state::permanent::{CounterKind, Designation};
use managym::{
    agent::action::{Action, ActionSpaceKind, ActionType},
    flow::{event::GameEvent, turn::StepKind},
    state::{
        card::{Keyword, SpellProfile},
        effect::{EffectDuration, Modification},
        game_object::{ObjectId, ObjectKind, PermanentId, PlayerId, Target},
        zone::ZoneType,
    },
};

#[test]
fn prepared_insets_cast_from_exile() {
    cast_prepared_insets(&[
        ("Vastlands Scavenger", "Bind to Life"),
        ("Pigment Wrangler", "Striking Palette"),
        ("Jadzi, Steward of Fate", "Oracle's Gift"),
        ("Elite Interceptor", "Rejoinder"),
        ("Adventurous Eater", "Have a Bite"),
        ("Blazing Firesinger", "Seething Song"),
        ("Campus Composer", "Aqueous Aria"),
        ("Cheerful Osteomancer", "Raise Dead"),
        ("Goblin Glasswright", "Craft with Pride"),
        ("Honorbound Page", "Forum's Favor"),
        ("Infirmary Healer", "Stream of Life"),
        ("Landscape Painter", "Vibrant Idea"),
        ("Maelstrom Artisan", "Rocket Volley"),
        ("Quill-Blade Laureate", "Twofold Intent"),
        ("Skycoach Conductor", "All Aboard"),
        ("Spellbook Seeker", "Careful Study"),
        ("Strife Scholar", "Awaken the Ages"),
        ("Studious First-Year", "Rampant Growth"),
        ("Emeritus of Ideation", "Ancestral Recall"),
        ("Emeritus of Woe", "Demonic Tutor"),
        ("Lluwen, Exchange Student", "Pest Friend"),
    ]);
}

#[test]
fn harmonized_trio_pays_three_distinct_taps_and_orders_brainstorm() {
    use crate::support::{
        game::clear_summoning_sickness,
        inspect::{card_of, hand, library, now, offered_cards, tapped},
        play::{activate, resolve_top, select_card},
    };
    use managym::agent::action::Action;
    let mut s = five_color_setup(&["Harmonized Trio", "Gray Ogre"]);
    let trio = s.force_permanent_on_battlefield(0, "Harmonized Trio");
    clear_summoning_sickness(&mut s, trio);
    let first = s.force_permanent_on_battlefield(0, "Gray Ogre");
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(!s.action_space().actions.iter().any(
        |action| matches!(action, Action::ActivateAbility { permanent, .. } if *permanent == trio)
    ));
    let second = s.force_permanent_on_battlefield(0, "Gray Ogre");
    s.game_mut().scenario_refresh_priority().unwrap();
    // The Trio pays its own {T}; the two fresh Ogres pay the other taps.
    activate(&mut s, trio, 0);
    for payer in [first, second] {
        assert!(!offered_cards(&s).contains(&card_of(&s, trio)));
        let object = card_of(&s, payer);
        select_card(&mut s, object);
    }
    assert!([trio, first, second].into_iter().all(|id| tapped(&s, id)));
    settle(&mut s);
    let copy = s
        .game()
        .state
        .zones
        .zone_objects(ZoneType::Exile, PlayerId(0))[0];
    assert_eq!(s.game().state[copy].name, "Brainstorm");
    // Ensure the three drawn cards are distinct so both Brainstorm top orders stay separate.
    crate::support::game::pin_top(&mut s, &["Plains", "Island", "Mountain"]);
    cast_card(&mut s, copy);
    resolve_top(&mut s);
    let cards = hand(&s, 0);
    assert_eq!(cards.len(), 3);
    for (first, second) in [(cards[0], cards[1]), (cards[1], cards[0])] {
        let mut branch = s.clone();
        select_card(&mut branch, first);
        select_card(&mut branch, second);
        settle(&mut branch);
        let deck = library(&branch, 0);
        assert_eq!(
            &deck[deck.len() - 2..],
            &[now(&branch, first), now(&branch, second)]
        );
        assert_eq!(hand(&branch, 0), [cards[2]]);
    }
}

#[test]
fn joined_researchers_rechecks_hand_sizes_and_both_players_draw_three() {
    use crate::support::{
        game::{move_card, move_from_library},
        inspect::hand,
        play::choose,
    };
    use managym::{agent::action::Action, flow::turn::StepKind, state::target::Target};
    let mut s = five_color_setup(&["Joined Researchers"]);
    s.force_permanent_on_battlefield(0, "Joined Researchers");
    let mut equal = s.clone();
    equal.advance_to_active_step(0, StepKind::End);
    assert!(equal.game().state.stack_objects.is_empty());
    let opposing = move_from_library(&mut s, 1, "Island", ZoneType::Hand);
    s.advance_to_active_step(0, StepKind::End);
    assert_eq!(s.game().state.stack_objects.len(), 1);
    let mut no_longer_ahead = s.clone();
    move_card(&mut no_longer_ahead, opposing, ZoneType::Graveyard);
    settle(&mut no_longer_ahead);
    no_longer_ahead.assert_zone_size(0, ZoneType::Exile, 0);
    settle(&mut s);
    let copy = s
        .game()
        .state
        .zones
        .zone_objects(ZoneType::Exile, PlayerId(0))[0];
    assert_eq!(s.game().state[copy].name, "Secret Rendezvous");
    s.advance_to_active_step(0, StepKind::Main);
    s.set_player_mana_pool(0, "1WW");
    let sizes = [0, 1].map(|p| hand(&s, p).len());
    s.game_mut().scenario_refresh_priority().unwrap();
    cast_card(&mut s, copy);
    choose(&mut s, |action| {
        matches!(
            action,
            Action::ChooseTarget {
                target: Target::Player(PlayerId(1)),
                ..
            }
        )
    });
    settle(&mut s);
    for (p, before) in sizes.into_iter().enumerate() {
        assert_eq!(hand(&s, p).len(), before + 3);
    }
}

#[test]
fn joined_researchers_checks_the_opponents_end_step_after_the_draw() {
    use crate::support::{
        game::{combat_priority_setup, force_new_card_in_hand},
        inspect::hand,
    };
    use managym::flow::turn::StepKind;

    let setup = combat_priority_setup(&["Joined Researchers"]);
    for (starting_hand, expected_copies) in [(2, 1), (3, 0)] {
        let mut s = setup.clone();
        s.force_permanent_on_battlefield(0, "Joined Researchers");
        for _ in 0..starting_hand {
            force_new_card_in_hand(&mut s, 0, "Plains");
        }
        for _ in 0..2 {
            force_new_card_in_hand(&mut s, 1, "Island");
        }
        s.advance_to_active_step(0, StepKind::End);
        settle(&mut s);
        s.assert_zone_size(0, ZoneType::Exile, 0);

        s.advance_to_active_step(1, StepKind::End);
        assert_eq!(hand(&s, 1).len(), 3);
        settle(&mut s);
        s.assert_zone_size(0, ZoneType::Exile, expected_copies);
        for &object in s
            .game()
            .state
            .zones
            .zone_objects(ZoneType::Exile, PlayerId(0))
            .iter()
        {
            assert_eq!(s.game().state[object].name, "Secret Rendezvous");
        }
    }
}

/// Sanar's Treasure activation waits for an instant or sorcery cast this
/// turn, however that spell has since left the stack; a creature spell does
/// not count. Its prepared Wild Idea finds an instant or sorcery, reveals it
/// into its caster's hand and shuffles.
#[test]
fn sanar_makes_treasure_after_an_instant_and_wild_idea_finds_one() {
    use crate::support::{
        game::{clear_summoning_sickness, move_from_library},
        inspect::{find_owned_card_off_battlefield, hand, offered_cards},
        play::{activate, offers_ability, resolve_top, select_card, target_opponent},
    };
    let mut s = five_color_setup(&["Sanar, Unfinished Genius", "Lightning Bolt", "Gray Ogre"]);
    s.game_mut().mana_payment[0] = managym::state::player::ManaPayment::Auto;
    let sanar = enter_battlefield(&mut s, "Sanar, Unfinished Genius");
    settle(&mut s);
    clear_summoning_sickness(&mut s, sanar);
    assert!(!offers_ability(&mut s, sanar, 0), "no spell cast yet");

    let ogre = move_from_library(&mut s, 0, "Gray Ogre", ZoneType::Hand);
    cast_card(&mut s, ogre);
    settle(&mut s);
    assert!(
        !offers_ability(&mut s, sanar, 0),
        "a creature spell is not enough"
    );

    let bolt = move_from_library(&mut s, 0, "Lightning Bolt", ZoneType::Hand);
    cast_card(&mut s, bolt);
    target_opponent(&mut s);
    settle(&mut s);
    assert!(
        offers_ability(&mut s, sanar, 0),
        "the resolved instant still counts"
    );
    activate(&mut s, sanar, 0);
    settle(&mut s);
    assert_eq!(s.battlefield_permanents_named(0, "Treasure Token").len(), 1);

    let wild_idea = find_owned_card_off_battlefield(&s, 0, "Wild Idea");
    cast_card(&mut s, wild_idea);
    resolve_top(&mut s);
    let choices = offered_cards(&s);
    assert!(!choices.is_empty());
    assert!(
        choices
            .iter()
            .all(|&id| s.game().state[id].types.is_instant_or_sorcery()),
        "only instant and sorcery cards"
    );
    select_card(&mut s, choices[0]);
    settle(&mut s);
    let [found] = hand(&s, 0)[..] else {
        panic!("one card found")
    };
    assert_eq!(s.game().state[found].name, "Lightning Bolt");
    let definition = s.game().state[found].definition_id;
    assert_eq!(
        s.game().state.players[0].known_hand.get(&definition),
        Some(&1),
        "the found card is revealed"
    );
}

/// Sanar asks what was cast, not what the card shows now: an Adventure
/// sorcery that resolved into exile and an Omen sorcery shuffled back into
/// its library both still count, though each card is a creature again.
#[test]
fn sanar_counts_a_resolved_adventure_and_omen_as_the_sorceries_cast() {
    use crate::support::{
        game::{clear_summoning_sickness, move_from_library},
        inspect::zone_of,
        play::{cast_profile, offers_ability},
    };
    use managym::state::{card::SpellProfile, game_object::Target};
    for (card, profile, departed) in [
        (
            "Smaug, the Great Calamity",
            SpellProfile::Adventure,
            ZoneType::Exile,
        ),
        ("Twinmaw Stormbrood", SpellProfile::Omen, ZoneType::Library),
    ] {
        let mut s = five_color_setup(&["Sanar, Unfinished Genius", card, "Gray Ogre"]);
        s.game_mut().mana_payment[0] = managym::state::player::ManaPayment::Auto;
        let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
        let sanar = enter_battlefield(&mut s, "Sanar, Unfinished Genius");
        settle(&mut s);
        clear_summoning_sickness(&mut s, sanar);
        let spell = move_from_library(&mut s, 0, card, ZoneType::Hand);
        s.set_player_mana_pool(0, "4R");
        cast_profile(&mut s, spell, profile);
        assert!(s.choose_target(Target::Permanent(ogre)), "{card}");
        assert!(offers_ability(&mut s, sanar, 0), "{card}: on the stack");
        settle(&mut s);
        assert_eq!(zone_of(&s, spell), Some(departed), "{card}");
        assert!(
            offers_ability(&mut s, sanar, 0),
            "{card}: the {profile:?} still counts after it resolved"
        );
    }
}

fn only_exiled(s: &Scenario, name: &str) -> ObjectId {
    let zone = s
        .game()
        .state
        .zones
        .zone_objects(ZoneType::Exile, PlayerId(0));
    assert_eq!(zone.len(), 1, "one {name} in exile");
    let object = zone[0];
    assert_eq!(s.game().state[object].name, name);
    object
}

fn is_prepared(s: &Scenario, permanent: PermanentId) -> bool {
    s.game().state.permanents[permanent]
        .as_ref()
        .is_some_and(|p| p.has_designation(Designation::Prepared))
}

#[test]
fn glasswright_casts_only_its_creature_from_hand_and_its_sorcery_from_exile() {
    use crate::support::inspect::permanent_of;
    use managym::flow::turn::StepKind;

    let mut s = response_priority_setup(&["Goblin Glasswright"]);
    let glasswright = move_from_library(&mut s, 0, "Goblin Glasswright", ZoneType::Hand);
    assert!(castable(&mut s, glasswright));
    let profiles: Vec<_> = s
        .action_space()
        .actions
        .iter()
        .filter_map(|action| match action {
            Action::CastSpell {
                object, profile, ..
            } if *object == glasswright => Some(*profile),
            _ => None,
        })
        .collect();
    assert_eq!(profiles, [SpellProfile::Front]);
    cast_card(&mut s, glasswright);
    settle(&mut s);
    assert!(permanent_of(&s, glasswright).is_some());
    assert_eq!(
        s.battlefield_permanents_named(0, "Goblin Glasswright")
            .len(),
        1
    );
    let copy = only_exiled(&s, "Craft with Pride");
    let object = &s.game().state[copy];
    assert_eq!(object.kind(), ObjectKind::Copy);
    assert_eq!(object.mana_value_with_x(0), 1);
    assert!(object
        .types
        .types
        .contains(&managym::state::card::CardType::Sorcery));
    assert!(!object.types.is_creature());

    assert!(castable(&mut s, copy));
    assert_eq!(
        s.action_space()
            .actions
            .iter()
            .filter(|action| matches!(
                action,
                Action::CastSpell { object, .. } if *object == copy
            ))
            .count(),
        1
    );
    s.advance_to_active_step(1, StepKind::Main);
    s.pass_priority();
    assert_eq!(s.action_space().player, Some(PlayerId(0)));
    s.set_player_mana_pool(0, "R");
    assert!(!castable(&mut s, copy));

    s.advance_to_active_step(0, StepKind::Main);
    s.set_player_mana_pool(0, "R");
    assert_eq!(only_exiled(&s, "Craft with Pride"), copy);
    assert!(castable(&mut s, copy));
    cast_card(&mut s, copy);
    settle(&mut s);
    s.assert_zone_size(0, ZoneType::Exile, 0);
    assert_eq!(s.battlefield_permanents_named(0, "Treasure Token").len(), 1);
}

#[test]
fn tomekeeper_prepares_once_unprepares_and_cannot_prepare_without_an_inset() {
    use crate::support::play::{cast, choose, choose_mode, pass_until, spend_colorless};
    use managym::agent::action::ActionSpaceKind;

    let apply = |s: &mut Scenario, mode, target| {
        s.set_player_mana_pool(0, "CCCCRR");
        cast(s, "Biblioplex Tomekeeper");
        spend_colorless(s);
        pass_until(s, ActionSpaceKind::Modal);
        choose_mode(s, mode);
        if s.action_space().kind == ActionSpaceKind::Modal {
            choose(s, |action| matches!(action, Action::Decline { .. }));
        }
        assert!(
            s.choose_target(Target::Permanent(target)),
            "{:?}",
            s.action_space()
        );
        settle(s);
    };
    let mut s =
        response_priority_setup(&["Goblin Glasswright", "Biblioplex Tomekeeper", "Gray Ogre"]);
    let glasswright = enter_battlefield(&mut s, "Goblin Glasswright");
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let original = only_exiled(&s, "Craft with Pride");
    apply(&mut s, 0, glasswright);
    assert_eq!(only_exiled(&s, "Craft with Pride"), original);

    let mut no_inset = s.clone();
    apply(&mut no_inset, 0, ogre);
    assert_eq!(only_exiled(&no_inset, "Craft with Pride"), original);
    assert!(!is_prepared(&no_inset, ogre));

    let mut unprepared = s.clone();
    for _ in 0..2 {
        apply(&mut unprepared, 1, glasswright);
        assert!(!is_prepared(&unprepared, glasswright));
        assert_eq!(zone_of(&unprepared, original), None);
        unprepared.assert_zone_size(0, ZoneType::Exile, 0);
        assert!(!castable(&mut unprepared, original));
    }
    apply(&mut unprepared, 0, glasswright);
    let refreshed = only_exiled(&unprepared, "Craft with Pride");
    assert_ne!(refreshed, original);
    assert!(castable(&mut unprepared, refreshed));

    cast_card(&mut s, original);
    settle(&mut s);
    assert_eq!(s.battlefield_permanents_named(0, "Treasure Token").len(), 1);
    s.assert_zone_size(0, ZoneType::Exile, 0);
    apply(&mut s, 0, glasswright);
    let refreshed = only_exiled(&s, "Craft with Pride");
    assert_ne!(refreshed, original);
    assert!(castable(&mut s, refreshed));
}

#[test]
fn prepared_copy_follows_its_controllers_cast_permission() {
    use crate::support::{inspect::top_spell, play::spend_colorless};

    let mut s = response_priority_setup(&["Goblin Glasswright", "Confiscate"]);
    let glasswright = enter_battlefield(&mut s, "Goblin Glasswright");
    let copy = only_exiled(&s, "Craft with Pride");
    assert!(castable(&mut s, copy));
    s.advance_to_active_step(1, StepKind::Main);
    let aura = move_from_library(&mut s, 1, "Confiscate", ZoneType::Hand);
    s.set_player_mana_pool(1, "CCCCUU");
    cast_card(&mut s, aura);
    if s.action_space().kind == managym::agent::action::ActionSpaceKind::ChooseTarget {
        assert!(s.choose_target(Target::Permanent(glasswright)));
    }
    spend_colorless(&mut s);
    settle(&mut s);
    assert_eq!(only_exiled(&s, "Craft with Pride"), copy);

    let mut owner_turn = s.clone();
    owner_turn.advance_to_active_step(0, StepKind::Main);
    owner_turn.set_player_mana_pool(0, "R");
    assert_eq!(owner_turn.action_space().player, Some(PlayerId(0)));
    assert_eq!(only_exiled(&owner_turn, "Craft with Pride"), copy);
    assert!(!castable(&mut owner_turn, copy));

    s.set_player_mana_pool(1, "R");
    assert!(castable(&mut s, copy));
    cast_card(&mut s, copy);
    let spell = top_spell(&s);
    assert_eq!(spell.controller, PlayerId(1));
    assert_eq!(spell.cast_from, Some(ZoneType::Exile));
    assert!(s.game().state.turn.cast_of(spell.object).is_some());
    settle(&mut s);
    s.assert_zone_size(0, ZoneType::Exile, 0);
    assert_eq!(s.battlefield_permanents_named(1, "Treasure Token").len(), 1);
}

#[test]
fn prepared_copy_survives_only_if_cast_before_its_source_leaves() {
    let mut setup =
        response_priority_setup(&["Goblin Glasswright", "Lightning Bolt", "Counterspell"]);
    let glasswright = enter_battlefield(&mut setup, "Goblin Glasswright");
    let copy = only_exiled(&setup, "Craft with Pride");
    let source = card_of(&setup, glasswright);

    // Priority and cleanup check state-based actions without removing this copy.
    let mut persisted = setup.clone();
    persisted.advance_to_active_step(1, StepKind::Main);
    persisted.advance_to_active_step(0, StepKind::Main);
    assert_eq!(only_exiled(&persisted, "Craft with Pride"), copy);
    assert!(castable(&mut persisted, copy));

    for cast_first in [false, true] {
        let mut s = setup.clone();
        if cast_first {
            cast_card(&mut s, copy);
            s.assert_zone_size(0, ZoneType::Exile, 0);
            assert!(!is_prepared(&s, glasswright));
        }
        let bolt = move_from_library(&mut s, 1, "Lightning Bolt", ZoneType::Hand);
        s.set_player_mana_pool(1, "R");
        s.pass_priority();
        cast_card(&mut s, bolt);
        assert!(s.choose_target(Target::Permanent(glasswright)));
        settle(&mut s);
        assert_eq!(zone_of(&s, source), Some(ZoneType::Graveyard));
        s.assert_zone_size(0, ZoneType::Exile, 0);
        assert_eq!(
            s.battlefield_permanents_named(0, "Treasure Token").len(),
            usize::from(cast_first)
        );
    }

    let mut s = setup;
    cast_card(&mut s, copy);
    let spell = crate::support::inspect::top_spell(&s).object;
    let counterspell = move_from_library(&mut s, 1, "Counterspell", ZoneType::Hand);
    s.set_player_mana_pool(1, "UU");
    s.pass_priority();
    cast_card(&mut s, counterspell);
    if s.action_space().kind == managym::agent::action::ActionSpaceKind::ChooseTarget {
        assert!(s.choose_target(Target::StackSpell(spell)));
    }
    assert_eq!(
        crate::support::inspect::top_spell(&s).answers.chosen,
        [Target::StackSpell(spell)]
    );
    settle(&mut s);
    s.assert_zone_size(0, ZoneType::Exile, 0);
    assert!(!castable(&mut s, copy));
    assert!(s
        .battlefield_permanents_named(0, "Treasure Token")
        .is_empty());
    assert_eq!(
        s.battlefield_permanents_named(0, "Goblin Glasswright")
            .len(),
        1
    );
    phase_out(&mut s, glasswright);
    s.advance_to_active_step(1, StepKind::Main);
    s.advance_to_active_step(0, StepKind::Main);
    assert!(!s.game().is_phased_out(glasswright));
    s.assert_zone_size(0, ZoneType::Exile, 0);
}

#[test]
fn spell_cost_modifiers_read_the_prepared_spell() {
    use crate::support::{inspect::top_spell, play::spend_colorless};
    use managym::state::{
        cost_modification::{CostModification, CostSubject},
        mana::Color,
        predicate::CardPredicate,
    };

    let mut taxed = five_color_setup(&["Goblin Glasswright", "Thalia, Guardian of Thraben"]);
    taxed.force_permanent_on_battlefield(1, "Thalia, Guardian of Thraben");
    taxed.force_permanent_on_battlefield(1, "Island");
    taxed.game_mut().skip_trivial = true;
    taxed.allow_priority_floats();
    enter_battlefield(&mut taxed, "Goblin Glasswright");
    let craft = only_exiled(&taxed, "Craft with Pride");
    taxed.set_player_mana_pool(0, "R");
    assert!(!castable(&mut taxed, craft));
    taxed.set_player_mana_pool(0, "CR");
    assert!(castable(&mut taxed, craft));
    cast_card(&mut taxed, craft);
    spend_colorless(&mut taxed);
    assert_eq!(top_spell(&taxed).spent.mana().len(), 2);
    settle(&mut taxed);
    assert_eq!(
        taxed
            .battlefield_permanents_named(0, "Treasure Token")
            .len(),
        1
    );

    let mut reduced = five_color_setup(&["Quill-Blade Laureate"]);
    let laureate = enter_battlefield(&mut reduced, "Quill-Blade Laureate");
    let intent = only_exiled(&reduced, "Twofold Intent");
    reduced.set_player_mana_pool(0, "W");
    assert!(!castable(&mut reduced, intent));
    reduced.force_permanent_on_battlefield(1, "Island");
    reduced.game_mut().skip_trivial = true;
    reduced.allow_priority_floats();
    let source = card_of(&reduced, laureate);
    reduced.game_mut().state[source].statics.push(
        CostModification::reduce(
            CostSubject::spells(CardPredicate {
                colors_any: vec![Color::White],
                ..Default::default()
            }),
            1,
        )
        .into(),
    );
    assert!(castable(&mut reduced, intent));
    cast_card(&mut reduced, intent);
    if reduced.action_space().kind == managym::agent::action::ActionSpaceKind::ChooseTarget {
        assert!(reduced.choose_target(Target::Permanent(laureate)));
    }
    assert_eq!(top_spell(&reduced).spent.mana().len(), 1);
    settle(&mut reduced);
}

#[test]
fn glasswright_can_prepare_again_after_losing_abilities() {
    use crate::support::{
        game::until_end_of_turn,
        play::{activate, spend_colorless},
    };
    use managym::state::effect::Modification;

    let mut s = response_priority_setup(&["Goblin Glasswright", "Skycoach Waypoint"]);
    let glasswright = enter_battlefield(&mut s, "Goblin Glasswright");
    let land = s.force_permanent_on_battlefield(0, "Skycoach Waypoint");
    let copy = only_exiled(&s, "Craft with Pride");
    until_end_of_turn(&mut s, glasswright, Modification::LoseAllAbilities);
    assert!(s.game().characteristics(glasswright).abilities_lost);
    assert!(is_prepared(&s, glasswright));
    assert_eq!(only_exiled(&s, "Craft with Pride"), copy);
    assert!(castable(&mut s, copy));
    cast_card(&mut s, copy);
    settle(&mut s);
    s.assert_zone_size(0, ZoneType::Exile, 0);
    assert_eq!(s.battlefield_permanents_named(0, "Treasure Token").len(), 1);

    s.set_player_mana_pool(0, "CCC");
    activate(&mut s, land, 0);
    if s.action_space().kind == managym::agent::action::ActionSpaceKind::ChooseTarget {
        assert!(s.choose_target(Target::Permanent(glasswright)));
    }
    spend_colorless(&mut s);
    settle(&mut s);
    assert_ne!(only_exiled(&s, "Craft with Pride"), copy);
}

#[test]
fn skycoach_waypoint_does_nothing_to_a_creature_without_an_inset_or_already_prepared() {
    use crate::support::play::{activate, spend_colorless};

    let mut s = response_priority_setup(&["Goblin Glasswright", "Skycoach Waypoint", "Gray Ogre"]);
    let glasswright = enter_battlefield(&mut s, "Goblin Glasswright");
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let land = s.force_permanent_on_battlefield(0, "Skycoach Waypoint");
    let copy = only_exiled(&s, "Craft with Pride");

    s.set_player_mana_pool(0, "CCC");
    activate(&mut s, land, 0);
    if s.action_space().kind == managym::agent::action::ActionSpaceKind::ChooseTarget {
        assert!(s.choose_target(Target::Permanent(ogre)));
    }
    spend_colorless(&mut s);
    settle(&mut s);
    assert!(!is_prepared(&s, ogre));
    assert_eq!(only_exiled(&s, "Craft with Pride"), copy);

    let land2 = s.force_permanent_on_battlefield(0, "Skycoach Waypoint");
    s.set_player_mana_pool(0, "CCC");
    activate(&mut s, land2, 0);
    if s.action_space().kind == managym::agent::action::ActionSpaceKind::ChooseTarget {
        assert!(s.choose_target(Target::Permanent(glasswright)));
    }
    spend_colorless(&mut s);
    settle(&mut s);
    assert!(is_prepared(&s, glasswright));
    assert_eq!(only_exiled(&s, "Craft with Pride"), copy);
}

#[test]
fn blinking_glasswright_replaces_its_prepared_copy() {
    use crate::support::play::flicker_permanent;

    let mut s = response_priority_setup(&["Goblin Glasswright", "Unsummon"]);
    let glasswright = enter_battlefield(&mut s, "Goblin Glasswright");
    let old = only_exiled(&s, "Craft with Pride");
    flicker_permanent(&mut s, glasswright);
    settle(&mut s);
    let new = only_exiled(&s, "Craft with Pride");
    assert_ne!(new, old);
    assert!(!castable(&mut s, old));
    cast_card(&mut s, new);
    settle(&mut s);
    s.assert_zone_size(0, ZoneType::Exile, 0);
    assert_eq!(s.battlefield_permanents_named(0, "Treasure Token").len(), 1);
}

fn copy_permanent<const N: usize>(
    s: &mut Scenario,
    original: PermanentId,
    targets: [PermanentId; N],
    duration: EffectDuration,
) {
    use managym::cards::content_pack::default_content_pack;
    let original = &s.game().state[card_of(s, original)];
    let values = std::sync::Arc::new(managym::state::game_object::CopiableValues {
        definition_id: original.definition_id.catalog_id(),
        definition: default_content_pack().object_row(original),
        faces: None,
        copy_overrides_faces: false,
        copy: None,
    });
    let affected = targets.map(|target| s.game().affected_permanent(target).unwrap());
    s.game_mut().apply_continuous(
        None,
        PlayerId(0),
        affected,
        Modification::Copy(values),
        duration,
    );
}

fn glasswright_with_a_different_inset() -> (Scenario, PermanentId) {
    let mut s =
        response_priority_setup(&["Goblin Glasswright", "Quill-Blade Laureate", "Gray Ogre"]);
    let glasswright = enter_battlefield(&mut s, "Goblin Glasswright");
    let original = only_exiled(&s, "Craft with Pride");
    let laureate = s.force_permanent_on_battlefield(1, "Quill-Blade Laureate");
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    copy_permanent(
        &mut s,
        laureate,
        [glasswright, ogre],
        EffectDuration::Indefinite,
    );
    assert_eq!(
        s.game().characteristics(glasswright).name,
        "Quill-Blade Laureate"
    );
    assert_eq!(s.game().characteristics(ogre).name, "Quill-Blade Laureate");
    assert_eq!(only_exiled(&s, "Craft with Pride"), original);
    (s, glasswright)
}

#[test]
fn changing_copiable_values_leaves_preparation_as_it_was() {
    glasswright_with_a_different_inset();
}

#[test]
fn prepare_copy_is_made_from_the_prepare_spell_not_the_modified_creature() {
    let (s, glasswright) = glasswright_with_a_different_inset();
    // The creature now has Quill-Blade Laureate's copiable values, but the copy in exile is
    // still Craft with Pride: a sorcery that is not a creature.
    assert_ne!(
        s.game().characteristics(glasswright).name,
        "Goblin Glasswright"
    );
    let copy = only_exiled(&s, "Craft with Pride");
    let object = &s.game().state[copy];
    assert_eq!(object.kind(), ObjectKind::Copy);
    assert!(object
        .types
        .types
        .contains(&managym::state::card::CardType::Sorcery));
    assert!(!object.types.is_creature());
    assert_eq!(object.mana_value_with_x(0), 1);
}

#[test]
fn preparation_card_is_a_creature_card_in_every_zone() {
    use managym::state::card::CardType;

    let mut s = five_color_setup(&["Emeritus of Ideation"]);
    let card = move_from_library(&mut s, 0, "Emeritus of Ideation", ZoneType::Graveyard);
    let object = &s.game().state[card];
    assert_eq!(object.name, "Emeritus of Ideation");
    assert!(object.types.types.contains(&CardType::Creature));
    assert!(!object.types.types.contains(&CardType::Sorcery));
    assert_eq!(object.mana_value_with_x(0), 5);
}

#[test]
fn copying_a_prepared_creature_copies_its_inset_but_not_its_designation() {
    use crate::support::play::{activate, spend_colorless};

    let mut s = five_color_setup(&["Goblin Glasswright", "Hall of Echoes", "Skycoach Waypoint"]);
    let original = enter_battlefield(&mut s, "Goblin Glasswright");
    let hall = s.force_permanent_on_battlefield(0, "Hall of Echoes");
    let waypoint = s.force_permanent_on_battlefield(0, "Skycoach Waypoint");
    let prepared = only_exiled(&s, "Craft with Pride");

    s.set_player_mana_pool(0, "CCCCC");
    activate(&mut s, hall, 0);
    assert!(s.choose_target(Target::Permanent(original)));
    spend_colorless(&mut s);
    settle(&mut s);
    assert_eq!(s.game().characteristics(hall).name, "Goblin Glasswright");
    assert!(is_prepared(&s, original));
    assert!(!is_prepared(&s, hall));
    assert_eq!(only_exiled(&s, "Craft with Pride"), prepared);

    s.set_player_mana_pool(0, "CCC");
    activate(&mut s, waypoint, 0);
    assert!(s.choose_target(Target::Permanent(hall)));
    spend_colorless(&mut s);
    settle(&mut s);
    assert!(is_prepared(&s, hall));
    let exile = s
        .game()
        .state
        .zones
        .zone_objects(ZoneType::Exile, PlayerId(0));
    assert_eq!(exile.len(), 2);
    assert!(exile.contains(prepared));
    assert!(exile
        .iter()
        .all(|&id| s.game().state[id].name == "Craft with Pride"));
}

#[test]
fn prepared_inset_stays_castable_after_type_or_copy_change() {
    use crate::support::game::until_end_of_turn;
    use managym::state::card::CardType;

    let mut root = response_priority_setup(&["Goblin Glasswright", "Sol Ring"]);
    let glasswright = enter_battlefield(&mut root, "Goblin Glasswright");
    let original = only_exiled(&root, "Craft with Pride");
    let ring = root.force_permanent_on_battlefield(1, "Sol Ring");

    for copy in [false, true] {
        let mut s = root.clone();
        let name = if copy {
            copy_permanent(&mut s, ring, [glasswright], EffectDuration::EndOfTurn);
            "Sol Ring"
        } else {
            until_end_of_turn(
                &mut s,
                glasswright,
                Modification::SetTypes {
                    types: vec![CardType::Artifact],
                    subtypes: vec![],
                },
            );
            "Goblin Glasswright"
        };
        let characteristics = s.game().characteristics(glasswright);
        assert_eq!(characteristics.name, name);
        assert!(!characteristics.is_creature());
        assert!(is_prepared(&s, glasswright));
        assert_eq!(only_exiled(&s, "Craft with Pride"), original);
        s.set_player_mana_pool(0, "R");
        assert!(castable(&mut s, original));
        cast_card(&mut s, original);
        settle(&mut s);
        assert_eq!(s.battlefield_permanents_named(0, "Treasure Token").len(), 1);
        assert!(!is_prepared(&s, glasswright));
    }
}

fn phase_out(s: &mut Scenario, permanent: PermanentId) {
    s.game_mut().phase_out([permanent]);
    assert!(s.game().is_phased_out(permanent));
}

#[test]
fn prepared_designation_remakes_the_current_inset_when_phasing_in() {
    use crate::support::inspect::keywords;
    let (mut s, glasswright) = glasswright_with_a_different_inset();
    let original = only_exiled(&s, "Craft with Pride");
    phase_out(&mut s, glasswright);
    assert_eq!(s.game().state.zones.zone_of(original), None);
    s.advance_to_active_step(1, StepKind::Main);
    assert!(s.game().is_phased_out(glasswright));
    s.assert_zone_size(0, ZoneType::Exile, 0);

    s.advance_to_active_step(0, StepKind::Main);
    assert!(!s.game().is_phased_out(glasswright));
    let copy = only_exiled(&s, "Twofold Intent");
    assert_ne!(copy, original);
    s.set_player_mana_pool(0, "CW");
    cast_card(&mut s, copy);
    // The announced copy is on the stack while its target is chosen (CR 601.2a).
    s.assert_zone_size(0, ZoneType::Exile, 0);
    assert!(s.choose_target(Target::Permanent(glasswright)));
    assert!(crate::support::inspect::top_spell(&s).from_prepared);
    settle(&mut s);
    assert!(keywords(&s, glasswright).has(Keyword::DoubleStrike));

    phase_out(&mut s, glasswright);
    s.advance_to_active_step(1, StepKind::Main);
    s.advance_to_active_step(0, StepKind::Main);
    assert!(!s.game().is_phased_out(glasswright));
    s.assert_zone_size(0, ZoneType::Exile, 0);
}

#[test]
fn prepared_permanent_without_an_inset_keeps_its_designation_on_phase_in() {
    let mut root = response_priority_setup(&["Goblin Glasswright", "Gray Ogre"]);
    let glasswright = enter_battlefield(&mut root, "Goblin Glasswright");
    let original = only_exiled(&root, "Craft with Pride");
    let ogre = root.force_permanent_on_battlefield(1, "Gray Ogre");
    for duration in [EffectDuration::Indefinite, EffectDuration::EndOfTurn] {
        let mut s = root.clone();
        copy_permanent(&mut s, ogre, [glasswright], duration);
        assert_eq!(s.game().characteristics(glasswright).name, "Gray Ogre");
        phase_out(&mut s, glasswright);
        s.advance_to_active_step(1, StepKind::Main);
        s.advance_to_active_step(0, StepKind::Main);
        assert!(!s.game().is_phased_out(glasswright));
        assert!(is_prepared(&s, glasswright));
        if duration == EffectDuration::EndOfTurn {
            assert_ne!(only_exiled(&s, "Craft with Pride"), original);
        } else {
            s.assert_zone_size(0, ZoneType::Exile, 0);
        }
    }
}

#[test]
fn teferis_protection_remakes_each_prepared_copy_for_its_own_source() {
    use crate::support::play::cast;
    use managym::state::permission::PlayKeyword;

    let mut s = five_color_setup(&["Goblin Glasswright", "Teferi's Protection"]);
    let sources = [0, 1].map(|_| {
        let permanent = enter_battlefield(&mut s, "Goblin Glasswright");
        card_of(&s, permanent)
    });
    let copies = |s: &Scenario| {
        sources.map(|source| {
            s.game()
                .state
                .cast_permissions
                .grants
                .iter()
                .find(|grant| {
                    grant.keyword == Some(PlayKeyword::Prepared) && grant.source == Some(source)
                })
                .map(|grant| grant.object)
        })
    };
    let before = copies(&s).map(Option::unwrap);

    cast(&mut s, "Teferi's Protection");
    settle(&mut s);
    assert_eq!(copies(&s), [None; 2]);
    s.assert_zone_size(0, ZoneType::Exile, 1);
    s.advance_to_active_step(1, StepKind::Main);
    s.advance_to_active_step(0, StepKind::Main);
    let after = copies(&s).map(Option::unwrap);
    assert_ne!(after[0], after[1]);
    s.assert_zone_size(0, ZoneType::Exile, 3); // Teferi's Protection and both fresh copies.
    for (old, new) in before.into_iter().zip(after) {
        assert_eq!(s.game().state.zones.zone_of(old), None);
        assert_eq!(s.game().state.zones.zone_of(new), Some(ZoneType::Exile));
        assert_eq!(s.game().state[new].name, "Craft with Pride");
    }
}

#[test]
fn prepared_copy_is_recreated_under_the_controller_after_phasing_in() {
    let mut root = response_priority_setup(&["Goblin Glasswright"]);
    let glasswright = enter_battlefield(&mut root, "Goblin Glasswright");
    let original = only_exiled(&root, "Craft with Pride");
    let affected = root.game().affected_permanent(glasswright).unwrap();
    for (duration, caster) in [
        (EffectDuration::EndOfTurn, 0),
        (EffectDuration::Indefinite, 1),
    ] {
        let mut s = root.clone();
        s.game_mut().apply_continuous(
            None,
            PlayerId(1),
            [affected],
            Modification::Control,
            duration,
        );
        assert_eq!(permanent(&s, glasswright).controller, PlayerId(1));
        phase_out(&mut s, glasswright);
        // Both branches phase in on player 1's untap. Only the expired
        // control effect returns the permanent to player 0 on phase-in.
        s.advance_to_active_step(1, StepKind::Main);
        assert!(!s.game().is_phased_out(glasswright));
        assert_eq!(permanent(&s, glasswright).controller, PlayerId(caster));
        s.assert_zone_size(1 - caster, ZoneType::Exile, 0);
        let copies = s
            .game()
            .state
            .zones
            .zone_objects(ZoneType::Exile, PlayerId(caster));
        assert_eq!(copies.len(), 1);
        let copy = copies[0];
        assert_ne!(copy, original);
        assert_eq!(s.game().state[copy].name, "Craft with Pride");
        assert_eq!(s.game().state[copy].owner, PlayerId(caster));
    }
}

#[test]
fn copying_a_prepare_spell_preserves_its_rules_identity() {
    use crate::support::{
        inspect::top_spell,
        play::{cast, resolve_top},
    };
    use managym::state::{
        ability::{Ability, Actor, Effect, HistoryTurn, TriggerCondition},
        card::CardType,
        predicate::CardPredicate,
        stack_object::StackObject,
    };

    let mut s = response_priority_setup(&["Goblin Glasswright", "Fork"]);
    let source = s.force_permanent_on_battlefield(0, "Mountain");
    let source = card_of(&s, source);
    inject_ability(
        &mut s,
        source,
        Ability::Triggered {
            condition: TriggerCondition::casts(
                Actor::You,
                CardPredicate {
                    card_type: Some(CardType::Sorcery),
                    ..Default::default()
                },
            ),
            intervening_if: None,
            program: vec![Effect::CopyTriggeringObject].into(),
        },
    );
    enter_battlefield(&mut s, "Goblin Glasswright");
    assert!(s.game().state.stack_objects.is_empty());
    let copy = only_exiled(&s, "Craft with Pride");
    cast_card(&mut s, copy);
    resolve_top(&mut s);
    let [StackObject::Spell(original), StackObject::Spell(copy)] =
        s.game().state.stack_objects.as_slice()
    else {
        panic!("expected Craft with Pride and its copy");
    };
    for spell in [original, copy] {
        assert_eq!(s.game().state[spell.object].name, "Craft with Pride");
        assert!(spell.from_prepared);
    }
    assert_eq!(original.spent.total(), 1);
    assert_eq!(copy.spent.total(), 0);
    assert_eq!(
        s.game()
            .state
            .turn
            .casts_for(PlayerId(0), HistoryTurn::ThisTurn)
            .len(),
        1
    );

    let first_copy = copy.object;
    let mut unforked = s.clone();
    settle(&mut unforked);
    assert_eq!(
        unforked
            .battlefield_permanents_named(0, "Treasure Token")
            .len(),
        2
    );

    cast(&mut s, "Fork");
    assert!(s.choose_target(Target::StackSpell(first_copy)));
    resolve_top(&mut s);
    let forked = top_spell(&s);
    assert_ne!(forked.object, first_copy);
    assert!(forked.from_prepared);
    assert_eq!(forked.spent.total(), 0);
    settle(&mut s);
    assert_eq!(s.battlefield_permanents_named(0, "Treasure Token").len(), 3);
}

fn prepared_copy(s: &Scenario, name: &str) -> Option<ObjectId> {
    s.game()
        .state
        .zones
        .zone_objects(ZoneType::Exile, PlayerId(0))
        .iter()
        .copied()
        .find(|id| s.game().state[*id].name == name)
}

/// Cast `copy`, aim it at `target` when it takes one, and resolve it.
fn cast_copy(s: &mut Scenario, copy: ObjectId, target: Option<Target>) {
    assert!(castable(s, copy));
    cast_card(s, copy);
    // A lone legal target is chosen for the caster.
    if let Some(target) = target {
        if s.action_space().kind == managym::agent::action::ActionSpaceKind::ChooseTarget {
            assert!(s.choose_target(target), "{:?}", s.action_space());
        }
    }
    settle(s);
}

#[test]
fn prepare_spell_with_no_legal_targets_does_nothing_and_the_creature_stays_unprepared() {
    use crate::support::{
        game::move_card,
        play::{pay_rest, play_and_settle, resolve_top},
    };
    let mut s = response_priority_setup(&["Abigale, Poet Laureate", "Gray Ogre"]);
    let abigale = s.force_permanent_on_battlefield(0, "Abigale, Poet Laureate");
    let cast = play_and_settle(&mut s, "Gray Ogre");
    let ogre = crate::support::inspect::permanent_of(&s, cast).expect("the creature resolved");
    let stanza = prepared_copy(&s, "Heroic Stanza").expect("casting a creature prepares it");
    assert!(castable(&mut s, stanza));
    cast_card(&mut s, stanza);
    assert!(s.choose_target(Target::Permanent(ogre)));
    if s.action_space().kind != managym::agent::action::ActionSpaceKind::Priority {
        pay_rest(&mut s);
    }
    // Casting unprepared the creature; the target then leaves before resolution.
    assert!(!is_prepared(&s, abigale));
    let object = card_of(&s, ogre);
    move_card(&mut s, object, ZoneType::Graveyard);
    resolve_top(&mut s);
    assert!(s.game().state.stack_objects.is_empty());
    assert!(prepared_copy(&s, "Heroic Stanza").is_none());
    assert!(!is_prepared(&s, abigale));
    assert_eq!(s.battlefield_permanents_named(0, "Gray Ogre").len(), 0);
}

#[test]
fn encouraging_aviator_prepares_on_attack_and_jump_grants_flying() {
    use crate::support::{game::clear_summoning_sickness, inspect::keywords, play::attack_with};
    let mut s = response_priority_setup(&["Encouraging Aviator", "Gray Ogre"]);
    let aviator = s.force_permanent_on_battlefield(0, "Encouraging Aviator");
    clear_summoning_sickness(&mut s, aviator);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    assert!(keywords(&s, aviator).has(Keyword::Flying));
    assert!(!is_prepared(&s, aviator));
    assert!(prepared_copy(&s, "Jump").is_none());
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    attack_with(&mut s, aviator);
    settle(&mut s);
    assert!(is_prepared(&s, aviator));
    let jump = prepared_copy(&s, "Jump").expect("attacking prepares Jump");
    assert!(!keywords(&s, ogre).has(Keyword::Flying));
    s.set_player_mana_pool(0, "U");
    cast_copy(&mut s, jump, Some(Target::Permanent(ogre)));
    assert!(keywords(&s, ogre).has(Keyword::Flying));
    assert!(!is_prepared(&s, aviator));
    assert!(prepared_copy(&s, "Jump").is_none());
}

#[test]
fn scathing_shadelock_prepares_each_first_main_and_venomous_words_pumps_deathtouch() {
    use crate::support::{
        inspect::{keywords, pt_modifications},
        play::settle,
    };
    let mut s = response_priority_setup(&["Scathing Shadelock", "Gray Ogre"]);
    let shadelock = s.force_permanent_on_battlefield(0, "Scathing Shadelock");
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    assert!(!is_prepared(&s, shadelock));
    s.advance_to_active_step(1, StepKind::Main);
    assert!(
        !is_prepared(&s, shadelock),
        "the opponent's main phase is not ours"
    );
    s.advance_to_active_step(0, StepKind::Main);
    settle(&mut s);
    assert!(is_prepared(&s, shadelock));
    let words = prepared_copy(&s, "Venomous Words").expect("first main prepares it");
    s.set_player_mana_pool(0, "B");
    cast_copy(&mut s, words, Some(Target::Permanent(ogre)));
    assert_eq!(pt_modifications(&s, ogre), (2, 0));
    assert!(keywords(&s, ogre).has(Keyword::Deathtouch));
    assert!(!is_prepared(&s, shadelock));
}

#[test]
fn tam_prepares_on_landfall_only_and_deep_sight_draws_and_gains_life() {
    use crate::support::{inspect::hand, play::enter_and_settle};
    let mut s = response_priority_setup(&["Tam, Observant Sequencer", "Gray Ogre"]);
    let tam = s.force_permanent_on_battlefield(0, "Tam, Observant Sequencer");
    enter_and_settle(&mut s, "Gray Ogre");
    assert!(!is_prepared(&s, tam), "a nonland entering is not landfall");
    enter_and_settle(&mut s, "Forest");
    assert!(is_prepared(&s, tam));
    let sight = prepared_copy(&s, "Deep Sight").expect("landfall prepares Deep Sight");
    let (cards, life) = (hand(&s, 0).len(), s.life(0));
    cast_copy(&mut s, sight, None);
    assert_eq!(hand(&s, 0).len(), cards + 1);
    s.assert_life(0, life + 1);
    assert!(!is_prepared(&s, tam));
}

#[test]
fn abigale_prepares_on_a_creature_spell_and_heroic_stanza_adds_a_counter() {
    use crate::support::{inspect::counters_of, play::play_and_settle};
    use managym::state::permanent::CounterKind;
    let mut s = response_priority_setup(&["Abigale, Poet Laureate", "Gray Ogre"]);
    let abigale = s.force_permanent_on_battlefield(0, "Abigale, Poet Laureate");
    assert!(!is_prepared(&s, abigale));
    let cast = play_and_settle(&mut s, "Gray Ogre");
    let ogre = crate::support::inspect::permanent_of(&s, cast).expect("the creature resolved");
    assert!(is_prepared(&s, abigale));
    let stanza = prepared_copy(&s, "Heroic Stanza").expect("casting a creature prepares it");
    cast_copy(&mut s, stanza, Some(Target::Permanent(ogre)));
    assert_eq!(counters_of(&s, ogre, CounterKind::PlusOnePlusOne), 1);
    assert!(!is_prepared(&s, abigale));
}

#[test]
fn abigale_prepares_before_a_creature_spell_resolves_even_if_countered() {
    use crate::support::play::{cast, resolve_top};

    let mut s = response_priority_setup(&["Abigale, Poet Laureate", "Gray Ogre", "Counterspell"]);
    s.game_mut().skip_trivial = false;
    let abigale = s.force_permanent_on_battlefield(0, "Abigale, Poet Laureate");
    let ogre = cast(&mut s, "Gray Ogre");
    let mut not_countered = s.clone();
    resolve_top(&mut not_countered);
    assert!(is_prepared(&not_countered, abigale));
    assert_eq!(zone_of(&not_countered, ogre), Some(ZoneType::Stack));

    crate::counter_pending_spell(&mut s, ogre, 1);
    assert!(!is_prepared(&s, abigale));
    resolve_top(&mut s);
    assert!(is_prepared(&s, abigale));
}

#[test]
fn emeritus_of_abundance_enters_prepared_and_reprepares_only_with_eight_lands() {
    use crate::support::{
        game::{clear_summoning_sickness, force_lands, move_card, plant_in_graveyard},
        inspect::hand,
        play::attack_with,
    };
    let mut s = response_priority_setup(&["Emeritus of Abundance", "Gray Ogre"]);
    let emeritus = enter_battlefield(&mut s, "Emeritus of Abundance");
    settle(&mut s);
    clear_summoning_sickness(&mut s, emeritus);
    assert!(is_prepared(&s, emeritus));
    let ogre = plant_in_graveyard(&mut s, 0, "Gray Ogre");
    let regrowth = prepared_copy(&s, "Regrowth").expect("enters prepared");
    cast_copy(&mut s, regrowth, Some(Target::GraveyardCard(ogre)));
    assert_eq!(hand(&s, 0).len(), 1);
    assert_eq!(zone_of(&s, ogre), Some(ZoneType::Hand));
    assert!(!is_prepared(&s, emeritus));

    let mut many = s.clone();
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    attack_with(&mut s, emeritus);
    settle(&mut s);
    assert!(!is_prepared(&s, emeritus), "fewer than eight lands");

    force_lands(&mut many, 0, "Forest", 7);
    many.advance_to_active_step(0, StepKind::DeclareAttackers);
    attack_with(&mut many, emeritus);
    assert_eq!(many.game().state.stack_objects.len(), 1);
    let mut loses_land = many.clone();
    let forest = loses_land.battlefield_permanents_named(0, "Forest")[0];
    let forest = card_of(&loses_land, forest);
    move_card(&mut loses_land, forest, ZoneType::Graveyard);
    settle(&mut loses_land);
    assert!(!is_prepared(&loses_land, emeritus));
    settle(&mut many);
    assert!(is_prepared(&many, emeritus), "eight lands re-prepare it");
}

#[test]
fn emeritus_of_conflict_counts_casts_and_prepares_above_a_countered_third_spell() {
    use crate::support::play::{cast, resolve_top};

    let mut s = response_priority_setup(&["Emeritus of Conflict", "Gray Ogre", "Counterspell"]);
    s.game_mut().skip_trivial = false;
    let first = cast(&mut s, "Gray Ogre");
    crate::counter_pending_spell(&mut s, first, 1);

    let mut enters_third = s.clone();
    cast(&mut enters_third, "Gray Ogre");
    settle(&mut enters_third);
    cast(&mut enters_third, "Emeritus of Conflict");
    settle(&mut enters_third);
    let late = enters_third.battlefield_permanents_named(0, "Emeritus of Conflict")[0];
    cast(&mut enters_third, "Gray Ogre");
    settle(&mut enters_third);
    assert!(!is_prepared(&enters_third, late));

    cast(&mut s, "Emeritus of Conflict");
    settle(&mut s);
    let emeritus = s.battlefield_permanents_named(0, "Emeritus of Conflict")[0];
    let third = cast(&mut s, "Gray Ogre");
    let mut not_countered = s.clone();
    resolve_top(&mut not_countered);
    assert!(is_prepared(&not_countered, emeritus));
    assert_eq!(zone_of(&not_countered, third), Some(ZoneType::Stack));

    crate::counter_pending_spell(&mut s, third, 1);
    settle(&mut s);
    assert!(is_prepared(&s, emeritus));
}

#[test]
fn emeritus_of_conflict_reprepares_when_its_bolt_is_the_third_spell() {
    use crate::support::play::{cast, resolve_top};

    let mut s = response_priority_setup(&["Emeritus of Conflict", "Gray Ogre", "Hill Giant"]);
    s.game_mut().skip_trivial = false;
    let emeritus = s.force_permanent_on_battlefield(0, "Emeritus of Conflict");
    for _ in 0..3 {
        cast(&mut s, "Gray Ogre");
        settle(&mut s);
    }
    let bolt = only_exiled(&s, "Lightning Bolt");

    s.advance_to_active_step(1, StepKind::Main);
    s.advance_to_active_step(0, StepKind::Main);
    s.set_player_mana_pool(0, "6RRR");
    for _ in 0..2 {
        cast(&mut s, "Hill Giant");
        settle(&mut s);
    }
    assert_eq!(only_exiled(&s, "Lightning Bolt"), bolt);
    s.set_player_mana_pool(0, "R");
    cast_card(&mut s, bolt);
    assert!(s.choose_target(Target::Player(PlayerId(1))));
    assert!(!is_prepared(&s, emeritus));
    s.assert_zone_size(0, ZoneType::Exile, 0);
    resolve_top(&mut s);
    assert!(is_prepared(&s, emeritus));
    assert_ne!(only_exiled(&s, "Lightning Bolt"), bolt);
    s.assert_life(1, 20);
    settle(&mut s);
    s.assert_life(1, 17);
}

#[test]
fn striking_palette_copies_a_targetless_converge_spell_without_mana_spent() {
    use crate::support::{
        game::plant_in_graveyard,
        inspect::top_spell,
        play::{cast, resolve_top},
    };

    let mut s = five_color_setup(&["Pigment Wrangler", "Uncle's Musings", "Gray Ogre"]);
    s.game_mut().mana_payment[0] = managym::state::player::ManaPayment::Auto;
    enter_battlefield(&mut s, "Pigment Wrangler");
    let palette = only_exiled(&s, "Striking Palette");
    cast_card(&mut s, palette);
    settle(&mut s);
    let ogre = plant_in_graveyard(&mut s, 0, "Gray Ogre");
    s.set_player_mana_pool(0, "WUGG");
    let musings = cast(&mut s, "Uncle's Musings");
    assert_eq!(top_spell(&s).spent.colors(), 3);
    resolve_top(&mut s);
    let copy = top_spell(&s);
    assert_ne!(copy.object, musings);
    assert_eq!(s.game().state[copy.object].name, "Uncle's Musings");
    assert_eq!(copy.spent.colors(), 0);
    resolve_top(&mut s);
    assert_eq!(top_spell(&s).object, musings);
    assert_eq!(zone_of(&s, ogre), Some(ZoneType::Graveyard));
}

#[test]
fn skycoach_waypoint_leaves_already_prepared_and_insetless_creatures_unchanged() {
    use crate::support::play::activate;

    let mut s = response_priority_setup(&["Skycoach Waypoint", "Goblin Glasswright", "Gray Ogre"]);
    let waypoint = s.force_permanent_on_battlefield(0, "Skycoach Waypoint");
    let glasswright = enter_battlefield(&mut s, "Goblin Glasswright");
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let exiled = only_exiled(&s, "Craft with Pride");
    for target in [glasswright, ogre] {
        let mut branch = s.clone();
        activate(&mut branch, waypoint, 0);
        assert!(branch.choose_target(Target::Permanent(target)));
        settle(&mut branch);
        assert_eq!(only_exiled(&branch, "Craft with Pride"), exiled);
        assert!(is_prepared(&branch, glasswright));
        assert!(!is_prepared(&branch, ogre));
    }
}

#[test]
fn emeritus_of_conflict_prepares_on_the_third_spell_and_bolts() {
    use crate::support::play::cast;
    let mut s = response_priority_setup(&["Emeritus of Conflict", "Gray Ogre"]);
    let emeritus = s.force_permanent_on_battlefield(0, "Emeritus of Conflict");
    for spells in 1..=3 {
        cast(&mut s, "Gray Ogre");
        settle(&mut s);
        assert_eq!(is_prepared(&s, emeritus), spells == 3, "spell {spells}");
    }
    let bolt = prepared_copy(&s, "Lightning Bolt").expect("third spell prepares it");
    cast_copy(&mut s, bolt, Some(Target::Player(PlayerId(1))));
    s.assert_life(1, 17);
    assert!(!is_prepared(&s, emeritus));
}

/// Its own cast counts toward "your third spell each turn".
#[test]
fn emeritus_of_conflict_counts_its_own_cast_as_the_first_spell() {
    use crate::support::play::cast;
    let mut s = response_priority_setup(&["Emeritus of Conflict", "Gray Ogre"]);
    cast(&mut s, "Emeritus of Conflict");
    settle(&mut s);
    let emeritus = s.battlefield_permanents_named(0, "Emeritus of Conflict")[0];
    cast(&mut s, "Gray Ogre");
    settle(&mut s);
    assert!(!is_prepared(&s, emeritus), "second spell");
    cast(&mut s, "Gray Ogre");
    settle(&mut s);
    assert!(
        is_prepared(&s, emeritus),
        "Emeritus plus two spells is the third"
    );
}

#[test]
fn prepare_triggers_on_a_spell_resolve_before_it_even_when_it_is_countered() {
    use crate::support::{
        game::force_new_card_in_hand,
        play::{cast, cast_card, pass_until},
    };
    use managym::agent::action::ActionSpaceKind;

    // Abigale: the creature spell is countered after her trigger was put on the stack.
    let mut s = response_priority_setup(&["Abigale, Poet Laureate", "Gray Ogre", "Counterspell"]);
    let abigale = s.force_permanent_on_battlefield(0, "Abigale, Poet Laureate");
    let counter = force_new_card_in_hand(&mut s, 1, "Counterspell");
    s.set_player_mana_pool(1, "UU");
    cast(&mut s, "Gray Ogre");
    pass_until(&mut s, ActionSpaceKind::Priority);
    s.pass_priority();
    cast_card(&mut s, counter);
    assert_eq!(
        s.game().state.stack_objects.len(),
        3,
        "the lone spell is the target"
    );
    settle(&mut s);
    assert_eq!(s.battlefield_permanents_named(0, "Gray Ogre").len(), 0);
    assert!(is_prepared(&s, abigale));
    assert!(prepared_copy(&s, "Heroic Stanza").is_some());

    // Emeritus of Conflict counts a spell when it is cast, even if the third is countered.
    let mut s = response_priority_setup(&["Emeritus of Conflict", "Gray Ogre", "Counterspell"]);
    let emeritus = s.force_permanent_on_battlefield(0, "Emeritus of Conflict");
    let counter = force_new_card_in_hand(&mut s, 1, "Counterspell");
    s.set_player_mana_pool(1, "UU");
    for _ in 0..2 {
        cast(&mut s, "Gray Ogre");
        settle(&mut s);
    }
    assert!(!is_prepared(&s, emeritus));
    cast(&mut s, "Gray Ogre");
    pass_until(&mut s, ActionSpaceKind::Priority);
    s.pass_priority();
    cast_card(&mut s, counter);
    assert_eq!(
        s.game().state.stack_objects.len(),
        3,
        "the lone spell is the target"
    );
    settle(&mut s);
    assert_eq!(s.battlefield_permanents_named(0, "Gray Ogre").len(), 2);
    assert!(is_prepared(&s, emeritus));
    assert!(prepared_copy(&s, "Lightning Bolt").is_some());
}

#[test]
fn emeritus_of_abundance_rechecks_eight_lands_when_its_attack_trigger_resolves() {
    use crate::support::{
        game::{clear_summoning_sickness, force_lands, move_card, plant_in_graveyard},
        play::attack_with,
    };
    let mut s = response_priority_setup(&["Emeritus of Abundance", "Gray Ogre"]);
    let emeritus = enter_battlefield(&mut s, "Emeritus of Abundance");
    settle(&mut s);
    clear_summoning_sickness(&mut s, emeritus);
    let ogre = plant_in_graveyard(&mut s, 0, "Gray Ogre");
    let regrowth = prepared_copy(&s, "Regrowth").expect("enters prepared");
    cast_copy(&mut s, regrowth, Some(Target::GraveyardCard(ogre)));
    assert!(!is_prepared(&s, emeritus));
    force_lands(&mut s, 0, "Forest", 7);

    let mut kept = s.clone();
    kept.advance_to_active_step(0, StepKind::DeclareAttackers);
    attack_with(&mut kept, emeritus);
    settle(&mut kept);
    assert!(
        is_prepared(&kept, emeritus),
        "eight lands at trigger and resolution"
    );

    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    attack_with(&mut s, emeritus);
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(
        !s.game().state.stack_objects.is_empty(),
        "the attack trigger waits on the stack"
    );
    let forest = s.battlefield_permanents_named(0, "Forest")[0];
    let land = card_of(&s, forest);
    move_card(&mut s, land, ZoneType::Graveyard);
    settle(&mut s);
    assert!(!is_prepared(&s, emeritus), "seven lands when it resolves");
}

#[test]
fn emeritus_of_truce_prepares_only_when_outnumbered_and_swords_exiles() {
    use crate::support::play::enter_until_target;
    let mut s = response_priority_setup(&["Emeritus of Truce", "Gray Ogre"]);
    let mut even = s.clone();
    let foes: Vec<_> = (0..3)
        .map(|_| s.force_permanent_on_battlefield(1, "Gray Ogre"))
        .collect();
    let before = s.zone_size(0, ZoneType::Battlefield);
    enter_until_target(&mut s, "Emeritus of Truce");
    assert!(s.choose_target(Target::Player(PlayerId(0))));
    settle(&mut s);
    s.assert_zone_size(0, ZoneType::Battlefield, before + 2);
    let truce = s.battlefield_permanents_named(0, "Emeritus of Truce")[0];
    assert!(
        is_prepared(&s, truce),
        "three opposing creatures outnumber two"
    );
    let swords = prepared_copy(&s, "Swords to Plowshares").expect("prepared");
    let doomed = card_of(&s, foes[0]);
    cast_copy(&mut s, swords, Some(Target::Permanent(foes[0])));
    assert_eq!(zone_of(&s, doomed), Some(ZoneType::Exile));
    s.assert_life(1, 22);
    assert!(!is_prepared(&s, truce));

    enter_until_target(&mut even, "Emeritus of Truce");
    assert!(even.choose_target(Target::Player(PlayerId(0))));
    settle(&mut even);
    let truce = even.battlefield_permanents_named(0, "Emeritus of Truce")[0];
    assert!(!is_prepared(&even, truce), "no opposing creatures");
    assert!(prepared_copy(&even, "Swords to Plowshares").is_none());
}

fn only_pool(s: &mut Scenario, mana: &str) {
    for permanent in s.game_mut().state.permanents.iter_mut().flatten() {
        permanent.tapped = true;
    }
    s.set_player_mana_pool(0, mana);
}

#[test]
fn rancorous_archaic_converge_counts_distinct_colors_not_colorless_and_skips_noncast_entry() {
    use crate::support::{
        game::five_color_unfunded_setup,
        inspect::{counters, permanent_of},
        play::cast_owned,
    };
    use managym::state::permanent::CounterKind;

    for (pool, expected) in [("CCCCC", 0), ("WWUUB", 3), ("WUBRG", 5)] {
        let mut s = five_color_unfunded_setup(&["Rancorous Archaic"]);
        only_pool(&mut s, pool);
        let card = cast_owned(&mut s, "Rancorous Archaic");
        settle(&mut s);
        let perm = permanent_of(&s, card).expect("on battlefield");
        assert_eq!(counters(&s, perm), expected, "pool {pool}");
        assert_eq!(
            s.game().state.permanents[perm]
                .as_ref()
                .unwrap()
                .counter_count(CounterKind::PlusOnePlusOne),
            expected
        );
        let view = s.game().characteristics(perm);
        assert_eq!((view.power, view.toughness), (2 + expected, 2 + expected));
        assert!(view.keywords.has(Keyword::Reach));
        assert!(view.keywords.has(Keyword::Trample));
    }

    // Putting onto the battlefield without casting spends zero colors.
    let mut noncast = five_color_unfunded_setup(&["Rancorous Archaic"]);
    let perm = enter_battlefield(&mut noncast, "Rancorous Archaic");
    assert_eq!(counters(&noncast, perm), 0);
}

#[test]
fn arcane_omens_converge_discards_simultaneously_and_zero_when_copied_or_free() {
    use crate::support::{
        game::{five_color_unfunded_setup, move_from_library},
        inspect::hand,
        play::{cast_owned, resolve_top, select_card},
    };
    use managym::agent::action::ActionSpaceKind;

    // 3 distinct colors paid -> target opponent discards 3 cards simultaneously.
    let mut s = five_color_unfunded_setup(&["Arcane Omens"]);
    for name in ["Plains", "Island", "Swamp", "Mountain"] {
        move_from_library(&mut s, 1, name, ZoneType::Hand);
    }
    only_pool(&mut s, "WUBBB");
    cast_owned(&mut s, "Arcane Omens");
    assert!(s.choose_target(Target::Player(PlayerId(1))));
    resolve_top(&mut s);
    assert_eq!(s.action_space().kind, ActionSpaceKind::Discard);
    for card in hand(&s, 1).into_iter().take(3) {
        select_card(&mut s, card);
    }
    settle(&mut s);
    assert_eq!(hand(&s, 1).len(), 1);
    s.assert_zone_size(1, ZoneType::Graveyard, 3);

    // Colorless mana does not count: {4}{B} paid with CCCC + B = 1 color.
    let mut colorless = five_color_unfunded_setup(&["Arcane Omens"]);
    for name in ["Plains", "Island"] {
        move_from_library(&mut colorless, 1, name, ZoneType::Hand);
    }
    only_pool(&mut colorless, "CCCCB");
    cast_owned(&mut colorless, "Arcane Omens");
    assert!(colorless.choose_target(Target::Player(PlayerId(1))));
    resolve_top(&mut colorless);
    assert_eq!(colorless.action_space().kind, ActionSpaceKind::Discard);
    let card = hand(&colorless, 1)[0];
    select_card(&mut colorless, card);
    settle(&mut colorless);
    assert_eq!(hand(&colorless, 1).len(), 1);

    // A copy of Arcane Omens (via Fork) has 0 colors spent and forces 0 discards.
    let mut copied = five_color_unfunded_setup(&["Arcane Omens", "Fork"]);
    for name in ["Plains", "Island", "Swamp"] {
        move_from_library(&mut copied, 1, name, ZoneType::Hand);
    }
    only_pool(&mut copied, "WUBBB");
    let orig = cast_owned(&mut copied, "Arcane Omens");
    assert!(copied.choose_target(Target::Player(PlayerId(1))));
    only_pool(&mut copied, "RR");
    cast_owned(&mut copied, "Fork");
    assert!(copied.choose_target(Target::StackSpell(orig)));
    // Resolve Fork: keep targeting opponent for the copy.
    resolve_top(&mut copied);
    crate::support::play::choose(&mut copied, |a| matches!(a, Action::Decline { .. }));
    // Resolve the copy on top of the stack: 0 colors spent -> 0 discards.
    resolve_top(&mut copied);
    assert_eq!(hand(&copied, 1).len(), 3);
}

#[test]
fn converge_counts_colors_of_taxed_and_reduced_casts_and_is_zero_when_free() {
    use crate::support::{
        game::{five_color_unfunded_setup, force_new_card_in_hand, move_from_library},
        inspect::hand,
        play::{cast_owned, resolve_top, select_card},
    };
    use managym::agent::{action::ActionSpaceKind, observation::Observation};

    let opponent_hand = |s: &mut Scenario, names: &[&str]| {
        for name in names {
            move_from_library(s, 1, name, ZoneType::Hand);
        }
    };
    let discard = |s: &mut Scenario, count: usize| {
        resolve_top(s);
        if count > 0 {
            assert_eq!(s.action_space().kind, ActionSpaceKind::Discard);
            for card in hand(s, 1).into_iter().take(count) {
                select_card(s, card);
            }
        }
        settle(s);
    };

    // A tax's mana is part of the cost, so its color counts: {4}{B} + {1}
    // paid as BBBBB + R spends two colors.
    let mut taxed = five_color_unfunded_setup(&["Arcane Omens", "Thalia, Guardian of Thraben"]);
    taxed.force_permanent_on_battlefield(1, "Thalia, Guardian of Thraben");
    opponent_hand(&mut taxed, &["Plains", "Island", "Swamp"]);
    only_pool(&mut taxed, "BBBBBR");
    cast_owned(&mut taxed, "Arcane Omens");
    assert!(taxed.choose_target(Target::Player(PlayerId(1))));
    discard(&mut taxed, 2);
    assert_eq!(hand(&taxed, 1).len(), 1);

    // A reduction is not optional: {3}{B} takes four of the five colors offered,
    // and the fifth stays unspent.
    let mut reduced = five_color_unfunded_setup(&["Arcane Omens", "Archmage of Runes"]);
    reduced.force_permanent_on_battlefield(0, "Archmage of Runes");
    opponent_hand(
        &mut reduced,
        &["Plains", "Island", "Swamp", "Mountain", "Forest"],
    );
    only_pool(&mut reduced, "WUBRG");
    cast_owned(&mut reduced, "Arcane Omens");
    assert!(reduced.choose_target(Target::Player(PlayerId(1))));
    // Manual payment asks which color covers each generic; any three distinct do.
    while reduced.action_space().kind == ActionSpaceKind::Modal {
        reduced.step_action(0);
    }
    // Archmage's cast trigger resolves first.
    resolve_top(&mut reduced);
    discard(&mut reduced, 4);
    assert_eq!(hand(&reduced, 1).len(), 1);

    // Cast for free with a full pool unspent: zero colors, nothing discarded.
    let mut free = five_color_unfunded_setup(&["Arcane Omens", "Omniscience"]);
    free.force_permanent_on_battlefield(0, "Omniscience");
    opponent_hand(&mut free, &["Plains", "Island", "Swamp"]);
    only_pool(&mut free, "WUBRG");
    let omens = force_new_card_in_hand(&mut free, 0, "Arcane Omens");
    free.game_mut().scenario_refresh_priority().unwrap();
    let at = Observation::for_player(free.game(), PlayerId(0))
        .action_space
        .actions
        .iter()
        .position(|offer| offer.route_mana_value == Some(0))
        .expect("Omniscience offers a free cast");
    assert!(matches!(
        free.action_space().actions[at],
        Action::CastSpell { object, .. } if object == omens
    ));
    free.step_action(at);
    assert!(free.choose_target(Target::Player(PlayerId(1))));
    discard(&mut free, 0);
    assert_eq!(hand(&free, 1).len(), 3);
}

#[test]
fn archaic_s_agony_converge_exiles_excess_damage_with_marked_damage_and_deathtouch() {
    use crate::support::{
        game::{five_color_unfunded_setup, pin_top},
        play::{cast_owned, resolve_top},
    };

    // 5 colors -> 5 damage to 2/2 Gray Ogre -> 3 excess damage -> exile top 3, playable through next turn.
    let mut s = five_color_unfunded_setup(&["Archaic's Agony", "Gray Ogre"]);
    let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
    pin_top(&mut s, &["Plains", "Island", "Mountain"]);
    only_pool(&mut s, "WUBRG");
    cast_owned(&mut s, "Archaic's Agony");
    assert!(s.choose_target(Target::Permanent(ogre)));
    settle(&mut s);
    s.assert_zone_size(1, ZoneType::Graveyard, 1);
    s.assert_zone_size(0, ZoneType::Exile, 3);
    let exiled: Vec<ObjectId> = s
        .game()
        .state
        .zones
        .zone_objects(ZoneType::Exile, PlayerId(0))
        .to_vec();
    // Can play an exiled land this turn.
    assert!(s
        .action_space()
        .actions
        .iter()
        .any(|a| matches!(a, Action::PlayLand { object, .. } if exiled.contains(object))));
    // Still playable on our next turn, then expires after our next turn ends.
    s.advance_to_active_step(1, StepKind::Main);
    s.advance_to_active_step(0, StepKind::Main);
    assert!(s
        .action_space()
        .actions
        .iter()
        .any(|a| matches!(a, Action::PlayLand { object, .. } if exiled.contains(object))));
    s.advance_to_active_step(1, StepKind::Main);
    s.advance_to_active_step(0, StepKind::Main);
    assert!(!s
        .action_space()
        .actions
        .iter()
        .any(|a| matches!(a, Action::PlayLand { object, .. } if exiled.contains(object))));

    // Marked damage counts toward lethal damage (ruling): 6/4 Craw Wurm with 2 marked damage
    // taking 5 damage yields 3 excess damage.
    let mut marked = five_color_unfunded_setup(&["Archaic's Agony", "Craw Wurm"]);
    let wurm = marked.force_permanent_on_battlefield(1, "Craw Wurm");
    marked.game_mut().state.permanents[wurm]
        .as_mut()
        .unwrap()
        .damage = 2;
    only_pool(&mut marked, "WUBRG");
    cast_owned(&mut marked, "Archaic's Agony");
    assert!(marked.choose_target(Target::Permanent(wurm)));
    settle(&mut marked);
    marked.assert_zone_size(0, ZoneType::Exile, 3);

    // Deathtouch on Archaic's Agony makes 1 damage lethal (ruling): 3 damage to 6/4 Craw Wurm
    // yields 2 excess damage even though 3 < 4 toughness.
    let mut dt = five_color_unfunded_setup(&["Archaic's Agony", "Craw Wurm"]);
    let wurm = dt.force_permanent_on_battlefield(1, "Craw Wurm");
    only_pool(&mut dt, "WURRR");
    let spell_obj = cast_owned(&mut dt, "Archaic's Agony");
    assert!(dt.choose_target(Target::Permanent(wurm)));
    dt.game_mut().state[spell_obj]
        .keywords
        .insert(Keyword::Deathtouch);
    resolve_top(&mut dt);
    settle(&mut dt);
    dt.assert_zone_size(1, ZoneType::Graveyard, 1);
    dt.assert_zone_size(0, ZoneType::Exile, 2);
}

#[test]
fn snarl_song_converge_creates_two_fractals_with_counters_and_gains_life() {
    use crate::support::{game::five_color_unfunded_setup, inspect::counters, play::cast_owned};

    let mut s = five_color_unfunded_setup(&["Snarl Song"]);
    only_pool(&mut s, "WUBRGW");
    cast_owned(&mut s, "Snarl Song");
    settle(&mut s);
    let fractals = s.battlefield_permanents_named(0, "Fractal Token");
    assert_eq!(fractals.len(), 2);
    for fractal in fractals {
        assert_eq!(counters(&s, fractal), 5);
        let view = s.game().characteristics(fractal);
        assert_eq!((view.power, view.toughness), (5, 5));
    }
    s.assert_life(0, 25);

    // 1 color (CCCCCG): two 1/1 Fractals and 1 life.
    let mut mono = five_color_unfunded_setup(&["Snarl Song"]);
    only_pool(&mut mono, "CCCCCG");
    cast_owned(&mut mono, "Snarl Song");
    settle(&mut mono);
    let fractals = mono.battlefield_permanents_named(0, "Fractal Token");
    assert_eq!(fractals.len(), 2);
    for fractal in fractals {
        assert_eq!(counters(&mono, fractal), 1);
    }
    mono.assert_life(0, 21);
}

#[test]
fn sundering_archaic_converge_bounds_etb_target_mv_and_tucks_graveyard_card() {
    use crate::support::{
        game::{five_color_unfunded_setup, plant_in_graveyard},
        inspect::{library, offered_targets},
        play::{activate, cast_owned},
    };

    // XMage SunderingArchaicTest: 2 colors can exile MV 2 permanent, cannot target MV 3 permanent or land.
    let mut s = five_color_unfunded_setup(&["Sundering Archaic", "Badgermole Cub", "Gray Ogre"]);
    let bears = s.force_permanent_on_battlefield(1, "Badgermole Cub");
    let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
    let land = s.force_permanent_on_battlefield(1, "Plains");
    only_pool(&mut s, "WUGGGG");
    // WUGGGG is 3 colors -> both MV 2 and MV 3 are legal; test 2 colors first with WGGGGG.
    let mut two_colors = s.clone();
    let bears_obj = card_of(&two_colors, bears);
    let ogre_obj = card_of(&two_colors, ogre);
    let land_obj = card_of(&two_colors, land);
    only_pool(&mut two_colors, "WGGGGG");
    cast_owned(&mut two_colors, "Sundering Archaic");
    settle(&mut two_colors);
    assert_eq!(zone_of(&two_colors, bears_obj), Some(ZoneType::Exile));
    assert_eq!(zone_of(&two_colors, ogre_obj), Some(ZoneType::Battlefield));
    assert_eq!(zone_of(&two_colors, land_obj), Some(ZoneType::Battlefield));

    // With 3 colors (WUGGGG), both MV 2 and MV 3 are offered; land is never offered.
    let ogre_obj_s = card_of(&s, ogre);
    only_pool(&mut s, "WUGGGG");
    cast_owned(&mut s, "Sundering Archaic");
    crate::support::play::resolve_top(&mut s);
    let targets = offered_targets(&s);
    assert!(targets.contains(&Target::Permanent(bears)));
    assert!(targets.contains(&Target::Permanent(ogre)));
    assert!(!targets.contains(&Target::Permanent(land)));
    assert!(s.choose_target(Target::Permanent(ogre)));
    settle(&mut s);
    assert_eq!(zone_of(&s, ogre_obj_s), Some(ZoneType::Exile));

    // With 1 color (GGGGGG), MV 2 Badgermole Cub is too costly to target -> trigger removed with no target.
    let mut one_color = five_color_unfunded_setup(&["Sundering Archaic", "Badgermole Cub"]);
    let bears = one_color.force_permanent_on_battlefield(1, "Badgermole Cub");
    let bears_obj_one = card_of(&one_color, bears);
    only_pool(&mut one_color, "GGGGGG");
    cast_owned(&mut one_color, "Sundering Archaic");
    settle(&mut one_color);
    assert_eq!(
        zone_of(&one_color, bears_obj_one),
        Some(ZoneType::Battlefield)
    );

    // Activated ability {2}: Put target card from a graveyard on the bottom of its owner's library.
    let opp_gy = plant_in_graveyard(&mut s, 1, "Gray Ogre");
    let archaic = s.battlefield_permanents_named(0, "Sundering Archaic")[0];
    only_pool(&mut s, "CC");
    s.game_mut().scenario_refresh_priority().unwrap();
    activate(&mut s, archaic, 0);
    if !offered_targets(&s).is_empty() {
        assert!(s.choose_target(Target::GraveyardCard(opp_gy)));
    }
    settle(&mut s);
    assert_eq!(library(&s, 1)[0], crate::support::inspect::now(&s, opp_gy));
}

#[test]
fn together_as_one_converge_draws_damages_and_gains_life_with_partial_target_legality() {
    use crate::support::{
        game::{five_color_unfunded_setup, move_card},
        inspect::hand,
        play::cast_owned,
    };

    let mut s = five_color_unfunded_setup(&["Together as One", "Craw Wurm"]);
    let wurm = s.force_permanent_on_battlefield(1, "Craw Wurm");
    let wurm_obj_s = card_of(&s, wurm);
    only_pool(&mut s, "WUBRGC");
    cast_owned(&mut s, "Together as One");
    assert!(s.choose_target(Target::Player(PlayerId(0))));
    assert!(s.choose_target(Target::Permanent(wurm)));
    let mut partial = s.clone();
    settle(&mut s);
    assert_eq!(hand(&s, 0).len(), 5);
    assert_eq!(zone_of(&s, wurm_obj_s), Some(ZoneType::Graveyard));
    s.assert_life(0, 25);

    // If the second target leaves before resolution, the first target still draws and you still gain life.
    let wurm_obj = card_of(&partial, wurm);
    move_card(&mut partial, wurm_obj, ZoneType::Exile);
    settle(&mut partial);
    assert_eq!(hand(&partial, 0).len(), 5);
    partial.assert_life(0, 25);
}

#[test]
fn transcendent_archaic_converge_optional_draw_discards_only_when_card_drawn() {
    use crate::support::{
        game::five_color_unfunded_setup,
        inspect::hand,
        play::{cast_owned, choose_mode, select_card},
    };
    use managym::agent::action::ActionSpaceKind;

    // 3 colors: choose draw -> draws 3, then discards 2 (net 1 card).
    let mut s = five_color_unfunded_setup(&["Transcendent Archaic"]);
    only_pool(&mut s, "WUBCCCC");
    cast_owned(&mut s, "Transcendent Archaic");
    // Resolve creature onto battlefield, then resolve ETB trigger to modal choice.
    crate::support::play::resolve_top(&mut s);
    crate::support::play::resolve_top(&mut s);
    let mut decline = s.clone();
    choose_mode(&mut s, 0);
    assert_eq!(s.action_space().kind, ActionSpaceKind::Discard);
    assert_eq!(hand(&s, 0).len(), 3);
    for card in hand(&s, 0).into_iter().take(2) {
        select_card(&mut s, card);
    }
    settle(&mut s);
    assert_eq!(hand(&s, 0).len(), 1);
    s.assert_zone_size(0, ZoneType::Graveyard, 2);

    // Decline draw -> 0 cards drawn, 0 discarded.
    choose_mode(&mut decline, 1);
    settle(&mut decline);
    assert_eq!(hand(&decline, 0).len(), 0);
    decline.assert_zone_size(0, ZoneType::Graveyard, 0);

    // 0 colors paid (all colorless): even choosing the draw branch draws 0 -> no discard!
    let mut zero = five_color_unfunded_setup(&["Transcendent Archaic"]);
    move_from_library(&mut zero, 0, "Plains", ZoneType::Hand);
    move_from_library(&mut zero, 0, "Island", ZoneType::Hand);
    only_pool(&mut zero, "CCCCCCC");
    cast_owned(&mut zero, "Transcendent Archaic");
    crate::support::play::resolve_top(&mut zero);
    crate::support::play::resolve_top(&mut zero);
    choose_mode(&mut zero, 0);
    settle(&mut zero);
    assert_eq!(hand(&zero, 0).len(), 2, "0 drawn means no discard");
}

#[test]
fn magmablood_archaic_twobrid_converge_and_cast_trigger_survives_counter() {
    use crate::support::{
        game::{five_color_unfunded_setup, move_card},
        inspect::{counters, permanent_of},
        play::{cast_owned, choose_mode, resolve_top, spend_named},
    };
    use managym::agent::action::ActionSpaceKind;

    // Twobrid {2/R}{2/R}{2/R}: paying {R}{R}{R} gives 1 counter (3/3).
    let mut mono = five_color_unfunded_setup(&["Magmablood Archaic"]);
    only_pool(&mut mono, "RRR");
    let card = cast_owned(&mut mono, "Magmablood Archaic");
    settle(&mut mono);
    let perm = permanent_of(&mono, card).unwrap();
    assert_eq!(counters(&mono, perm), 1);
    assert_eq!(mono.game().characteristics(perm).power, 3);

    // Paying {2}{2}{2} with 5 distinct colors (WUBRGC) gives 5 counters (7/7).
    let mut five = five_color_unfunded_setup(&["Magmablood Archaic", "Divination", "Gray Ogre"]);
    only_pool(&mut five, "WUBRGC");
    let card = cast_owned(&mut five, "Magmablood Archaic");
    // Choose generic {2} for each {2/R} symbol if prompted.
    while five.action_space().kind == ActionSpaceKind::Modal {
        choose_mode(&mut five, 0);
    }
    settle(&mut five);
    let archaic = permanent_of(&five, card).unwrap();
    assert_eq!(counters(&five, archaic), 5);
    assert_eq!(five.game().characteristics(archaic).power, 7);

    // Cast Divination ({2}{U}) with 3 colors (WUB): trigger resolves before Divination
    // and pumps all creatures you control +3/+0, even if Divination is countered!
    let ogre = five.force_permanent_on_battlefield(0, "Gray Ogre");
    only_pool(&mut five, "WUB");
    let div = cast_owned(&mut five, "Divination");
    assert_eq!(five.game().state.stack_objects.len(), 2);
    let mut countered = five.clone();
    // Resolve trigger first (before Divination resolves).
    resolve_top(&mut five);
    assert_eq!(five.game().characteristics(archaic).power, 10);
    assert_eq!(five.game().characteristics(ogre).power, 5);
    settle(&mut five);

    // Counter Divination before trigger resolves: trigger still reads SpellLki.spent.colors() == 3.
    move_card(&mut countered, div, ZoneType::Graveyard);
    settle(&mut countered);
    assert_eq!(countered.game().characteristics(archaic).power, 10);
    assert_eq!(countered.game().characteristics(ogre).power, 5);

    // With Magmablood Archaic out and extra colors in pool (WUBU), casting Divination ({2}{U})
    // offers manual color-spending choices (payment_reads_spent_colors sees cast watcher).
    let mut choice = five_color_unfunded_setup(&["Magmablood Archaic", "Divination"]);
    choice.force_permanent_on_battlefield(0, "Magmablood Archaic");
    only_pool(&mut choice, "WUBU");
    cast_owned(&mut choice, "Divination");
    assert_eq!(choice.action_space().kind, ActionSpaceKind::Modal);
    spend_named(&mut choice, |label| label.contains("{W}"));
    spend_named(&mut choice, |label| label.contains("{B}"));
    settle(&mut choice);
    let archaic = choice.battlefield_permanents_named(0, "Magmablood Archaic")[0];
    assert_eq!(choice.game().characteristics(archaic).power, 5);
}

#[test]
fn wildgrowth_archaic_twobrid_converge_and_spell_bound_entry_counters() {
    use crate::support::{
        game::{five_color_unfunded_setup, move_card},
        inspect::{counters, permanent_of},
        play::{cast_owned, choose_mode, resolve_top},
    };
    use managym::agent::action::ActionSpaceKind;

    // Paying {G}{G} gives 1 counter (1/1).
    let mut mono = five_color_unfunded_setup(&["Wildgrowth Archaic"]);
    only_pool(&mut mono, "GG");
    let card = cast_owned(&mut mono, "Wildgrowth Archaic");
    settle(&mut mono);
    let perm = permanent_of(&mono, card).unwrap();
    assert_eq!(counters(&mono, perm), 1);

    // Paying {2}{2} with 4 colors (WUBG) gives 4 counters (4/4).
    let mut four = five_color_unfunded_setup(&["Wildgrowth Archaic", "Gray Ogre"]);
    only_pool(&mut four, "WUBG");
    let card = cast_owned(&mut four, "Wildgrowth Archaic");
    while four.action_space().kind == ActionSpaceKind::Modal {
        let frame = four.game().semantic_decision_frame().unwrap();
        let idx = frame
            .offers
            .iter()
            .position(|offer| offer.label.contains("{2}"))
            .unwrap_or(0);
        choose_mode(&mut four, idx);
    }
    settle(&mut four);
    let archaic = permanent_of(&four, card).unwrap();
    assert_eq!(counters(&four, archaic), 4);
    assert_eq!(
        (
            four.game().characteristics(archaic).power,
            four.game().characteristics(archaic).toughness
        ),
        (4, 4)
    );

    // Non-cast entry (0 colors) enters as 0/0 and dies to SBA.
    let mut noncast = five_color_unfunded_setup(&["Wildgrowth Archaic"]);
    let obj = move_from_library(&mut noncast, 0, "Wildgrowth Archaic", ZoneType::Battlefield);
    noncast.advance_to_step(StepKind::PostcombatMain);
    assert_eq!(zone_of(&noncast, obj), Some(ZoneType::Graveyard));

    // Casting a creature spell (Gray Ogre, {2}{R}) with 3 colors (WUR) triggers Wildgrowth Archaic;
    // the creature enters with 3 additional +1/+1 counters (5/5).
    // Copying the spell AFTER the trigger resolves does NOT copy the spell-bound entry counters (CR 707.10).
    only_pool(&mut four, "WUR");
    let ogre_spell = cast_owned(&mut four, "Gray Ogre");
    assert_eq!(four.game().state.stack_objects.len(), 2);
    // Resolve Wildgrowth Archaic's trigger onto the stack spell.
    resolve_top(&mut four);
    let mut with_copy = four.clone();
    let mut countered = four.clone();
    // Original resolves and enters with 3 +1/+1 counters.
    settle(&mut four);
    let ogre_perm = permanent_of(&four, ogre_spell).unwrap();
    assert_eq!(counters(&four, ogre_perm), 3);
    assert_eq!(four.game().characteristics(ogre_perm).power, 5);

    // Copying the spell after extra_entry_counters were granted: copy enters with 0 counters (2/2),
    // original enters with 3 counters (5/5).
    {
        use managym::state::{
            ability::{CopyTargets, Effect, ObjectSelector, TargetSpec},
            card::ActivatedAbilityDefinition,
            predicate::CardPredicate,
        };
        let copy_ability = ActivatedAbilityDefinition {
            effects: vec![Effect::CopySpell {
                what: ObjectSelector::target(TargetSpec::spell_matching(CardPredicate::creature())),
                exceptions: Vec::new(),
                targets: CopyTargets::MayChooseNew,
            }],
            ..Default::default()
        };
        let obj = card_of(&with_copy, archaic);
        with_copy.game_mut().state[obj]
            .activated_abilities
            .push(copy_ability);
        with_copy.game_mut().scenario_refresh_priority().unwrap();
        crate::support::play::activate(&mut with_copy, archaic, 0);
        if !crate::support::inspect::offered_targets(&with_copy).is_empty() {
            assert!(with_copy.choose_target(Target::StackSpell(ogre_spell)));
        }
        settle(&mut with_copy);
    }
    let mut ogre_counters: Vec<i32> = with_copy
        .battlefield_permanents_named(0, "Gray Ogre")
        .into_iter()
        .map(|p| counters(&with_copy, p))
        .collect();
    ogre_counters.sort();
    assert_eq!(ogre_counters, vec![0, 3]);

    // Countering the spell drops its bound entry counters (CR 400.7); re-entering later gets 0.
    move_card(&mut countered, ogre_spell, ZoneType::Graveyard);
    let reentered = move_card(&mut countered, ogre_spell, ZoneType::Battlefield);
    settle(&mut countered);
    let perm = permanent_of(&countered, reentered).unwrap();
    assert_eq!(counters(&countered, perm), 0);
}

#[test]
fn spiritcall_enthusiast_scrollboost_batch_etb_suppression_and_targets() {
    use crate::support::{
        inspect::offered_targets,
        play::{activate, cast, resolve_top},
    };
    use managym::state::{
        ability::{Effect, ObjectSelector, PlayerSelector, TargetSpec},
        card::{ActivatedAbilityDefinition, StaticAbility},
        predicate::CardPredicate,
    };

    let mut s = five_color_setup(&["Spiritcall Enthusiast", "Strife Scholar", "Gray Ogre"]);
    let enthusiast = s.force_permanent_on_battlefield(0, "Spiritcall Enthusiast");
    let helper = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let helper_obj = card_of(&s, helper);
    // Ability 0: create two 1/1 tokens simultaneously.
    s.game_mut().state[helper_obj]
        .activated_abilities
        .push(ActivatedAbilityDefinition {
            effects: vec![Effect::create_tokens("token.cat_1_1_w", 2)],
            ..Default::default()
        });
    // Ability 1: create one creature token and one noncreature token simultaneously.
    s.game_mut().state[helper_obj]
        .activated_abilities
        .push(ActivatedAbilityDefinition {
            effects: vec![
                Effect::create_tokens("token.cat_1_1_w", 1),
                Effect::create_tokens("token.food", 1),
            ],
            ..Default::default()
        });
    // Ability 2: create one creature token for the opponent.
    s.game_mut().state[helper_obj]
        .activated_abilities
        .push(ActivatedAbilityDefinition {
            effects: vec![Effect::ForPlayer {
                player: PlayerSelector::EachOpponent,
                effects: vec![Effect::create_tokens("token.cat_1_1_w", 1)],
            }],
            ..Default::default()
        });
    s.game_mut().scenario_refresh_priority().unwrap();

    // Non-token creature entering does not trigger.
    let mut nontoken = s.clone();
    cast(&mut nontoken, "Gray Ogre");
    crate::support::play::pay_rest(&mut nontoken);
    resolve_top(&mut nontoken);
    assert!(nontoken.game().state.stack_objects.is_empty());
    nontoken.assert_zone_size(0, ZoneType::Exile, 0);

    // Opponent's token entering does not trigger.
    let mut opp_token = s.clone();
    activate(&mut opp_token, helper, 2);
    resolve_top(&mut opp_token);
    assert!(opp_token.game().state.stack_objects.is_empty());
    opp_token.assert_zone_size(0, ZoneType::Exile, 0);

    // Creating two tokens simultaneously triggers Spiritcall Enthusiast ONCE (CR 603.2c).
    let mut batch = s.clone();
    activate(&mut batch, helper, 0);
    resolve_top(&mut batch);
    assert_eq!(batch.game().state.stack_objects.len(), 1);
    settle(&mut batch);
    batch.assert_zone_size(0, ZoneType::Exile, 1);

    // Scrollboost works with 1 target AND with 2 targets (+2/+2 until end of turn).
    let copy = batch
        .game()
        .state
        .zones
        .zone_objects(ZoneType::Exile, PlayerId(0))[0];
    assert_eq!(batch.game().state[copy].name, "Scrollboost");

    let mut one_target = batch.clone();
    cast_card(&mut one_target, copy);
    assert!(one_target.choose_target(Target::Permanent(enthusiast)));
    if !offered_targets(&one_target).is_empty() {
        crate::support::play::choose(&mut one_target, |a| matches!(a, Action::Decline { .. }));
    }
    settle(&mut one_target);
    assert_eq!(
        (
            one_target.game().characteristics(enthusiast).power,
            one_target.game().characteristics(enthusiast).toughness
        ),
        (5, 5)
    );
    assert_eq!(one_target.game().characteristics(helper).power, 2);

    let mut two_targets = batch.clone();
    cast_card(&mut two_targets, copy);
    assert!(two_targets.choose_target(Target::Permanent(enthusiast)));
    assert!(two_targets.choose_target(Target::Permanent(helper)));
    settle(&mut two_targets);
    assert_eq!(two_targets.game().characteristics(enthusiast).power, 5);
    assert_eq!(two_targets.game().characteristics(helper).power, 4);

    // Two separate token creations trigger twice (second re-prepares after Scrollboost unprepares).
    two_targets.assert_zone_size(0, ZoneType::Exile, 0);
    activate(&mut two_targets, helper, 0);
    settle(&mut two_targets);
    two_targets.assert_zone_size(0, ZoneType::Exile, 1);

    // SuppressEntersTriggers(creature) suppresses creature-only token batch...
    let mut suppressed = s.clone();
    suppressed.game_mut().state[helper_obj]
        .statics
        .push(StaticAbility::SuppressEntersTriggers(
            CardPredicate::creature(),
        ));
    suppressed.game_mut().scenario_refresh_priority().unwrap();
    activate(&mut suppressed, helper, 0);
    resolve_top(&mut suppressed);
    assert!(suppressed.game().state.stack_objects.is_empty());
    suppressed.assert_zone_size(0, ZoneType::Exile, 0);

    // ...but in a simultaneous creature + Food batch, the noncreature Food still fires the batch trigger!
    activate(&mut suppressed, helper, 1);
    resolve_top(&mut suppressed);
    assert_eq!(suppressed.game().state.stack_objects.len(), 1);
    settle(&mut suppressed);
    suppressed.assert_zone_size(0, ZoneType::Exile, 1);

    // A token copy of Spiritcall Enthusiast entering triggers itself.
    let mut self_token = five_color_setup(&["Spiritcall Enthusiast"]);
    let orig = self_token.force_permanent_on_battlefield(0, "Spiritcall Enthusiast");
    let orig_obj = card_of(&self_token, orig);
    self_token.game_mut().state[orig_obj]
        .activated_abilities
        .push(ActivatedAbilityDefinition {
            effects: vec![Effect::CreateTokenCopy {
                of: ObjectSelector::target(TargetSpec::creature()),
                count: 1.into(),
                tapped: false,
                tapped_and_attacking: false,
                exceptions: Vec::new(),
            }],
            ..Default::default()
        });
    self_token.game_mut().scenario_refresh_priority().unwrap();
    activate(&mut self_token, orig, 0);
    if !offered_targets(&self_token).is_empty() {
        assert!(self_token.choose_target(Target::Permanent(orig)));
    }
    resolve_top(&mut self_token);
    // Both original and the entering token copy trigger on the token entering.
    assert_eq!(
        self_token.action_space().kind,
        managym::agent::action::ActionSpaceKind::OrderTriggers
    );
    assert_eq!(self_token.action_space().actions.len(), 2);
    settle(&mut self_token);
    let enthusiasts = self_token.battlefield_permanents_named(0, "Spiritcall Enthusiast");
    assert_eq!(enthusiasts.len(), 2);
    // Both creatures are now prepared -> 2 copies of Scrollboost in exile.
    self_token.assert_zone_size(0, ZoneType::Exile, 2);
}

#[test]
fn scheming_silvertongue_sign_in_blood_second_main_intervening_if() {
    use crate::support::{
        inspect::{hand, keywords},
        play::activate,
    };
    use managym::state::{ability::Effect, card::ActivatedAbilityDefinition};

    let mut s = five_color_setup(&["Scheming Silvertongue", "Gray Ogre"]);
    let silvertongue = s.force_permanent_on_battlefield(0, "Scheming Silvertongue");
    let st_obj = card_of(&s, silvertongue);
    assert!(keywords(&s, silvertongue).has(Keyword::Flying));
    assert!(keywords(&s, silvertongue).has(Keyword::Lifelink));
    // Helper activation: gain 2 life.
    s.game_mut().state[st_obj]
        .activated_abilities
        .push(ActivatedAbilityDefinition {
            effects: vec![Effect::gain_life(2)],
            ..Default::default()
        });
    s.game_mut().scenario_refresh_priority().unwrap();

    // No life gained before second main: does NOT trigger at second main, and gaining life
    // *during* second main does not retroactively trigger (CR 603.4).
    let mut no_gain = s.clone();
    no_gain.advance_to_active_step(0, StepKind::PostcombatMain);
    assert!(no_gain.game().state.stack_objects.is_empty());
    activate(&mut no_gain, silvertongue, 0);
    settle(&mut no_gain);
    no_gain.assert_life(0, 22);
    no_gain.assert_zone_size(0, ZoneType::Exile, 0);

    // Gaining 2 life in first main does not trigger in first main, then triggers at second main.
    let mut gained = s.clone();
    activate(&mut gained, silvertongue, 0);
    settle(&mut gained);
    gained.assert_life(0, 22);
    gained.assert_zone_size(0, ZoneType::Exile, 0);
    gained.advance_to_active_step(0, StepKind::PostcombatMain);
    assert_eq!(gained.game().state.stack_objects.len(), 1);
    settle(&mut gained);
    gained.assert_zone_size(0, ZoneType::Exile, 1);

    // Cast Sign in Blood ({B}{B}) targeting opponent: opponent draws 2 and loses 2 life.
    gained.set_player_mana_pool(0, "BB");
    gained.game_mut().scenario_refresh_priority().unwrap();
    let copy = gained
        .game()
        .state
        .zones
        .zone_objects(ZoneType::Exile, PlayerId(0))[0];
    assert_eq!(gained.game().state[copy].name, "Sign in Blood");
    let opp_hand_before = hand(&gained, 1).len();
    cast_card(&mut gained, copy);
    assert!(gained.choose_target(Target::Player(PlayerId(1))));
    settle(&mut gained);
    assert_eq!(hand(&gained, 1).len(), opp_hand_before + 2);
    gained.assert_life(1, 18);
    gained.assert_zone_size(0, ZoneType::Exile, 0);

    // Does NOT trigger on opponent's second main phase even if you gained 2+ life on their turn.
    let mut opp_turn = s.clone();
    opp_turn.advance_to_active_step(1, StepKind::Main);
    opp_turn.pass_priority();
    activate(&mut opp_turn, silvertongue, 0);
    settle(&mut opp_turn);
    opp_turn.assert_life(0, 22);
    opp_turn.advance_to_active_step(1, StepKind::PostcombatMain);
    assert!(opp_turn.game().state.stack_objects.is_empty());
    opp_turn.assert_zone_size(0, ZoneType::Exile, 0);
}

#[test]
fn grave_researcher_reanimate_surveil_clone_x_and_lethal_etb_timing() {
    use crate::support::{
        game::{move_from_library, pin_top},
        inspect::{offered_cards, permanent_of},
        play::{resolve_top, select_card},
    };
    use managym::agent::action::ActionSpaceKind;

    // 1. Upkeep surveil 1 puts 3rd creature into graveyard -> becomes prepared; keeping on top stays unprepared.
    let mut s = five_color_setup(&[
        "Grave Researcher",
        "Gray Ogre",
        "Clone",
        "Wildwood Scourge",
        "Balamb T-Rexaur",
    ]);
    s.force_permanent_on_battlefield(0, "Grave Researcher");
    move_from_library(&mut s, 0, "Gray Ogre", ZoneType::Graveyard);
    move_from_library(&mut s, 0, "Wildwood Scourge", ZoneType::Graveyard);
    pin_top(&mut s, &["Clone"]);
    s.advance_to_active_step(0, StepKind::Upkeep);
    assert_eq!(s.game().state.stack_objects.len(), 1);
    resolve_top(&mut s);
    let surveiled = offered_cards(&s)[0];

    let mut kept_top = s.clone();
    crate::support::play::choose(&mut kept_top, |a| matches!(a, Action::Decline { .. }));
    settle(&mut kept_top);
    kept_top.assert_zone_size(0, ZoneType::Exile, 0);

    select_card(&mut s, surveiled);
    settle(&mut s);
    s.assert_zone_size(0, ZoneType::Graveyard, 3);
    s.assert_zone_size(0, ZoneType::Exile, 1);

    // 2. Reanimate Wildwood Scourge ({X}{G}) from graveyard: X=0 in graveyard -> lose 1 life (CR 202.3e).
    s.advance_to_active_step(0, StepKind::Main);
    s.set_player_mana_pool(0, "BBBB");
    s.game_mut().scenario_refresh_priority().unwrap();
    let reanimate_copy = s
        .game()
        .state
        .zones
        .zone_objects(ZoneType::Exile, PlayerId(0))[0];
    assert_eq!(s.game().state[reanimate_copy].name, "Reanimate");

    let mut reanimate_x = s.clone();
    let scourge = reanimate_x
        .game()
        .state
        .zones
        .zone_objects(ZoneType::Graveyard, PlayerId(0))
        .iter()
        .copied()
        .find(|&id| reanimate_x.game().state[id].name == "Wildwood Scourge")
        .unwrap();
    cast_card(&mut reanimate_x, reanimate_copy);
    assert!(reanimate_x.choose_target(Target::GraveyardCard(scourge)));
    settle(&mut reanimate_x);
    // Scourge enters with 0 counters (dies to 0 toughness SBA), and you lost 1 life (MV of {X}{G} with X=0).
    reanimate_x.assert_life(0, 19);

    // 3. Reanimate Clone (MV 4) copying Balamb T-Rexaur (MV 6): lose 4 life (Clone's graveyard MV, NOT 6!).
    let mut reanimate_clone = s.clone();
    let trex = reanimate_clone.force_permanent_on_battlefield(1, "Balamb T-Rexaur");
    let clone_gy = reanimate_clone
        .game()
        .state
        .zones
        .zone_objects(ZoneType::Graveyard, PlayerId(0))
        .iter()
        .copied()
        .find(|&id| reanimate_clone.game().state[id].name == "Clone")
        .unwrap();
    cast_card(&mut reanimate_clone, reanimate_copy);
    assert!(reanimate_clone.choose_target(Target::GraveyardCard(clone_gy)));
    resolve_top(&mut reanimate_clone);
    if reanimate_clone.action_space().kind == ActionSpaceKind::ChooseTarget {
        assert!(reanimate_clone.choose_target(Target::Permanent(trex)));
    }
    // Clone entered as a copy of Balamb T-Rexaur (which has ETB gain 3 life)!
    // Before the ETB trigger resolves, life loss from Reanimate has ALREADY happened: 20 - 4 = 16!
    assert_eq!(reanimate_clone.game().state.stack_objects.len(), 1);
    reanimate_clone.assert_life(0, 16);
    settle(&mut reanimate_clone);
    // Now Balamb T-Rexaur's copied ETB resolves -> 16 + 3 = 19!
    reanimate_clone.assert_life(0, 19);
    let copied_perm = permanent_of(&reanimate_clone, clone_gy).unwrap();
    assert_eq!(
        reanimate_clone.game().characteristics(copied_perm).name,
        "Balamb T-Rexaur"
    );

    // 4. Reanimate opponent's Balamb T-Rexaur (MV 6) when at 6 life: life loss happens before ETB resolves,
    //    so you drop to 0 and lose the game before gaining 3 life!
    let mut lethal = s.clone();
    let opp_trex = move_from_library(&mut lethal, 1, "Balamb T-Rexaur", ZoneType::Graveyard);
    lethal.game_mut().state.players[0].life = 6;
    cast_card(&mut lethal, reanimate_copy);
    assert!(lethal.choose_target(Target::GraveyardCard(opp_trex)));
    settle(&mut lethal);
    lethal.assert_game_over();
    lethal.assert_winner(1);
}

#[test]
fn emeritus_of_ideation_ancestral_recall_exile_eight_and_already_prepared() {
    use crate::support::{
        game::{clear_summoning_sickness, move_from_library},
        inspect::{hand, keywords, offered_cards},
        play::{attack_with, resolve_top, select_card},
    };

    let mut s = five_color_setup(&["Emeritus of Ideation", "Gray Ogre", "Plains", "Island"]);
    let card = move_from_library(&mut s, 0, "Emeritus of Ideation", ZoneType::Hand);
    cast_card(&mut s, card);
    settle(&mut s);
    let emeritus = s.battlefield_permanents_named(0, "Emeritus of Ideation")[0];
    clear_summoning_sickness(&mut s, emeritus);
    assert!(keywords(&s, emeritus).has(Keyword::Flying));
    s.assert_zone_size(0, ZoneType::Exile, 1);

    // Put 8 cards in P0's graveyard.
    for _ in 0..4 {
        move_from_library(&mut s, 0, "Plains", ZoneType::Graveyard);
        move_from_library(&mut s, 0, "Island", ZoneType::Graveyard);
    }
    s.assert_zone_size(0, ZoneType::Graveyard, 8);

    // Ruling: attacking while ALREADY prepared still lets you exile 8 cards from your graveyard,
    // but does NOT create a second copy of Ancestral Recall in exile.
    let mut already_prepared = s.clone();
    already_prepared.advance_to_active_step(0, StepKind::DeclareAttackers);
    attack_with(&mut already_prepared, emeritus);
    assert_eq!(already_prepared.game().state.stack_objects.len(), 1);
    resolve_top(&mut already_prepared);
    for _ in 0..8 {
        let pick = offered_cards(&already_prepared)[0];
        select_card(&mut already_prepared, pick);
    }
    settle(&mut already_prepared);
    already_prepared.assert_zone_size(0, ZoneType::Graveyard, 0);
    // Exile holds the 8 exiled cards plus only ONE Ancestral Recall copy.
    let spell_copies: Vec<_> = already_prepared
        .game()
        .state
        .zones
        .zone_objects(ZoneType::Exile, PlayerId(0))
        .iter()
        .copied()
        .filter(|&id| already_prepared.game().state[id].name == "Ancestral Recall")
        .collect();
    assert_eq!(spell_copies.len(), 1);

    // Cast Ancestral Recall targeting self -> draws 3 cards and unprepares Emeritus.
    let hand_before = hand(&s, 0).len();
    let copy = s
        .game()
        .state
        .zones
        .zone_objects(ZoneType::Exile, PlayerId(0))[0];
    assert_eq!(s.game().state[copy].name, "Ancestral Recall");
    cast_card(&mut s, copy);
    assert!(s.choose_target(Target::Player(PlayerId(0))));
    settle(&mut s);
    assert_eq!(hand(&s, 0).len(), hand_before + 3);
    s.assert_zone_size(0, ZoneType::Exile, 0);

    // Attack while unprepared: declining leaves graveyard intact; paying exiles 8 and re-prepares.
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    attack_with(&mut s, emeritus);
    resolve_top(&mut s);

    let mut declined = s.clone();
    crate::support::play::choose(&mut declined, |a| matches!(a, Action::Decline { .. }));
    settle(&mut declined);
    declined.assert_zone_size(0, ZoneType::Graveyard, 8);
    declined.assert_zone_size(0, ZoneType::Exile, 0);

    for _ in 0..8 {
        let pick = offered_cards(&s)[0];
        select_card(&mut s, pick);
    }
    settle(&mut s);
    s.assert_zone_size(0, ZoneType::Graveyard, 0);
    let spell_copies: Vec<_> = s
        .game()
        .state
        .zones
        .zone_objects(ZoneType::Exile, PlayerId(0))
        .iter()
        .copied()
        .filter(|&id| s.game().state[id].name == "Ancestral Recall")
        .collect();
    assert_eq!(spell_copies.len(), 1);
}

#[test]
fn emeritus_of_woe_demonic_tutor_two_deaths_intervening_if() {
    use crate::support::{
        game::move_from_library,
        inspect::{hand, offered_cards},
        play::{cast, resolve_top, select_card},
    };

    let mut s = five_color_setup(&["Emeritus of Woe", "Gray Ogre", "Lightning Bolt"]);
    let card = move_from_library(&mut s, 0, "Emeritus of Woe", ZoneType::Hand);
    cast_card(&mut s, card);
    settle(&mut s);
    s.assert_zone_size(0, ZoneType::Exile, 1);

    // Cast Demonic Tutor: search library for a card and put it into hand (unprepares Emeritus).
    let copy = s
        .game()
        .state
        .zones
        .zone_objects(ZoneType::Exile, PlayerId(0))[0];
    assert_eq!(s.game().state[copy].name, "Demonic Tutor");
    let hand_before = hand(&s, 0).len();
    cast_card(&mut s, copy);
    crate::support::play::pay_rest(&mut s);
    resolve_top(&mut s);
    let pick = offered_cards(&s)[0];
    select_card(&mut s, pick);
    settle(&mut s);
    assert_eq!(hand(&s, 0).len(), hand_before + 1);
    s.assert_zone_size(0, ZoneType::Exile, 0);

    // Only 1 creature dies before end step -> does NOT trigger (intervening-if).
    let own_ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let opp_ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
    cast(&mut s, "Lightning Bolt");
    assert!(s.choose_target(Target::Permanent(own_ogre)));
    settle(&mut s);

    let mut one_death = s.clone();
    one_death.advance_to_active_step(0, StepKind::End);
    assert!(one_death.game().state.stack_objects.is_empty());
    one_death.assert_zone_size(0, ZoneType::Exile, 0);

    // 2nd creature (opponent's!) dies before end step -> triggers and re-prepares!
    cast(&mut s, "Lightning Bolt");
    assert!(s.choose_target(Target::Permanent(opp_ogre)));
    settle(&mut s);
    s.advance_to_active_step(0, StepKind::End);
    assert_eq!(s.game().state.stack_objects.len(), 1);
    settle(&mut s);
    s.assert_zone_size(0, ZoneType::Exile, 1);
}

#[test]
fn kirol_history_buff_pack_a_punch_batch_graveyard_leave() {
    use crate::support::{
        game::move_from_library,
        inspect::{counters, keywords},
        play::{activate, resolve_top},
    };
    use managym::state::{
        ability::{Actor, Effect, ObjectSelector},
        card::ActivatedAbilityDefinition,
        predicate::CardPredicate,
    };

    let mut s = five_color_setup(&["Kirol, History Buff", "Gray Ogre", "Plains"]);
    let kirol = s.force_permanent_on_battlefield(0, "Kirol, History Buff");
    let kirol_obj = card_of(&s, kirol);
    // Ability 0: exile all cards from your graveyard simultaneously.
    s.game_mut().state[kirol_obj]
        .activated_abilities
        .push(ActivatedAbilityDefinition {
            effects: vec![Effect::exile(ObjectSelector::graveyard(
                Actor::You,
                CardPredicate::default(),
            ))],
            ..Default::default()
        });
    // Ability 1: exile all cards from opponent's graveyard.
    s.game_mut().state[kirol_obj]
        .activated_abilities
        .push(ActivatedAbilityDefinition {
            effects: vec![Effect::exile(ObjectSelector::graveyard(
                Actor::Opponent,
                CardPredicate::default(),
            ))],
            ..Default::default()
        });
    s.game_mut().scenario_refresh_priority().unwrap();

    // Opponent's graveyard departure does not trigger Kirol.
    move_from_library(&mut s, 1, "Plains", ZoneType::Graveyard);
    let mut opp_leave = s.clone();
    activate(&mut opp_leave, kirol, 1);
    resolve_top(&mut opp_leave);
    assert!(opp_leave.game().state.stack_objects.is_empty());
    opp_leave.assert_zone_size(0, ZoneType::Exile, 0);

    // Two cards leaving YOUR graveyard simultaneously triggers Kirol ONCE (batch).
    move_from_library(&mut s, 0, "Plains", ZoneType::Graveyard);
    move_from_library(&mut s, 0, "Gray Ogre", ZoneType::Graveyard);
    activate(&mut s, kirol, 0);
    resolve_top(&mut s);
    assert_eq!(s.game().state.stack_objects.len(), 1);
    settle(&mut s);
    let copy = s
        .game()
        .state
        .zones
        .zone_objects(ZoneType::Exile, PlayerId(0))
        .iter()
        .copied()
        .find(|&id| s.game().state[id].name == "Pack a Punch")
        .unwrap();

    // Cast Pack a Punch targeting Kirol: mills 1, puts two +1/+1 counters, grants trample until EOT.
    let gy_before = s.zone_size(0, ZoneType::Graveyard);
    cast_card(&mut s, copy);
    assert!(s.choose_target(Target::Permanent(kirol)));
    settle(&mut s);
    assert_eq!(s.zone_size(0, ZoneType::Graveyard), gy_before + 1);
    assert_eq!(counters(&s, kirol), 2);
    assert!(keywords(&s, kirol).has(Keyword::Trample));
}

#[test]
fn leech_collector_bloodletting_first_life_gain_each_turn() {
    use crate::support::play::{activate, resolve_top};
    use managym::state::{ability::Effect, card::ActivatedAbilityDefinition};

    let mut s = five_color_setup(&["Leech Collector"]);
    let leech = s.force_permanent_on_battlefield(0, "Leech Collector");
    let leech_obj = card_of(&s, leech);
    s.game_mut().state[leech_obj]
        .activated_abilities
        .push(ActivatedAbilityDefinition {
            effects: vec![Effect::gain_life(1)],
            ..Default::default()
        });
    s.game_mut().scenario_refresh_priority().unwrap();

    // First life gain this turn triggers Leech Collector and prepares it.
    activate(&mut s, leech, 0);
    settle(&mut s);
    s.assert_life(0, 21);
    s.assert_zone_size(0, ZoneType::Exile, 1);

    // Cast Bloodletting: opponent loses 2 life and Leech Collector becomes unprepared.
    let copy = s
        .game()
        .state
        .zones
        .zone_objects(ZoneType::Exile, PlayerId(0))[0];
    assert_eq!(s.game().state[copy].name, "Bloodletting");
    cast_card(&mut s, copy);
    settle(&mut s);
    s.assert_life(1, 18);
    s.assert_zone_size(0, ZoneType::Exile, 0);

    // Second life gain on the SAME turn does NOT trigger Leech Collector.
    activate(&mut s, leech, 0);
    resolve_top(&mut s);
    assert!(s.game().state.stack_objects.is_empty());
    s.assert_zone_size(0, ZoneType::Exile, 0);

    // Next turn, gaining life triggers it again!
    s.advance_to_active_step(1, StepKind::Main);
    s.advance_to_active_step(0, StepKind::Main);
    activate(&mut s, leech, 0);
    settle(&mut s);
    s.assert_zone_size(0, ZoneType::Exile, 1);
}

#[test]
fn lluwen_exchange_student_pest_friend_pest_token_and_sorcery_activation() {
    use crate::support::{
        game::{clear_summoning_sickness, move_from_library},
        inspect::offered_cards,
        play::{activate, attack_with, select_card},
    };

    let mut s = five_color_setup(&["Lluwen, Exchange Student", "Gray Ogre", "Plains"]);
    let card = move_from_library(&mut s, 0, "Lluwen, Exchange Student", ZoneType::Hand);
    cast_card(&mut s, card);
    settle(&mut s);
    let lluwen = s.battlefield_permanents_named(0, "Lluwen, Exchange Student")[0];
    s.assert_zone_size(0, ZoneType::Exile, 1);

    // Cast Pest Friend -> creates 1/1 B/G Pest token with attack life-gain trigger.
    let copy = s
        .game()
        .state
        .zones
        .zone_objects(ZoneType::Exile, PlayerId(0))[0];
    assert_eq!(s.game().state[copy].name, "Pest Friend");
    cast_card(&mut s, copy);
    settle(&mut s);
    s.assert_zone_size(0, ZoneType::Exile, 0);
    let pest = s.battlefield_permanents_named(0, "Pest Token")[0];
    assert_eq!(
        (
            s.game().characteristics(pest).power,
            s.game().characteristics(pest).toughness
        ),
        (1, 1)
    );
    clear_summoning_sickness(&mut s, pest);

    // Noncreature card in graveyard cannot pay Lluwen's activation.
    move_from_library(&mut s, 0, "Plains", ZoneType::Graveyard);
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(!s.action_space().actions.iter().any(
        |action| matches!(action, Action::ActivateAbility { permanent, .. } if *permanent == lluwen)
    ));

    // Creature card in graveyard lets Lluwen activate as a sorcery, NOT during combat.
    let gy_ogre = move_from_library(&mut s, 0, "Gray Ogre", ZoneType::Graveyard);
    let mut combat = s.clone();
    combat.advance_to_active_step(0, StepKind::DeclareAttackers);
    attack_with(&mut combat, pest);
    // Pest attack trigger is on stack and it's combat: Lluwen cannot activate.
    assert!(!combat.action_space().actions.iter().any(
        |action| matches!(action, Action::ActivateAbility { permanent, .. } if *permanent == lluwen)
    ));
    settle(&mut combat);
    // Pest attack trigger gained 1 life!
    combat.assert_life(0, 21);

    // In main phase with empty stack, Lluwen exiles Gray Ogre and becomes prepared again.
    s.game_mut().scenario_refresh_priority().unwrap();
    activate(&mut s, lluwen, 0);
    if !offered_cards(&s).is_empty() {
        select_card(&mut s, gy_ogre);
    }
    settle(&mut s);
    let copies: Vec<_> = s
        .game()
        .state
        .zones
        .zone_objects(ZoneType::Exile, PlayerId(0))
        .iter()
        .copied()
        .filter(|&id| s.game().state[id].name == "Pest Friend")
        .collect();
    assert_eq!(copies.len(), 1);
}

#[test]
fn increment_rules_thresholds_swap_buff_countered_and_noncreature() {
    use crate::support::{
        game::{move_to_hand, until_end_of_turn},
        inspect::{counters, offered_targets},
        play::{cast, resolve_top, spend_colorless},
    };
    use managym::state::card::CardType;

    let mut s = response_priority_setup(&[
        "Topiary Lecturer",
        "Berta, Wise Extrapolator",
        "Lightning Bolt",
        "Runeclaw Bear",
        "Giant Growth",
        "Counterspell",
    ]);
    let lecturer = s.force_permanent_on_battlefield(0, "Topiary Lecturer"); // 1/2
    let berta = s.force_permanent_on_battlefield(0, "Berta, Wise Extrapolator"); // 1/4
    s.game_mut().scenario_refresh_priority().unwrap();

    // 1) Mana spent <= min(power, toughness) (1 <= 1): Increment does NOT trigger.
    let mut no_trigger = s.clone();
    let bolt = move_to_hand(&mut no_trigger, "Lightning Bolt");
    cast_card(&mut no_trigger, bolt);
    assert!(no_trigger.choose_target(Target::Player(PlayerId(1))));
    // Only Lightning Bolt is on the stack (no Increment triggers).
    assert_eq!(no_trigger.game().state.stack_objects.len(), 1);
    settle(&mut no_trigger);
    assert_eq!(counters(&no_trigger, lecturer), 0);
    assert_eq!(counters(&no_trigger, berta), 0);

    // 2) Mana spent > power (2 > 1) triggers even though spent <= toughness (2 <= 2, 2 <= 4).
    //    Also resolves BEFORE the triggering spell, and STILL resolves if the spell is countered.
    let mut countered =
        response_priority_setup(&["Topiary Lecturer", "Runeclaw Bear", "Counterspell"]);
    let lec = countered.force_permanent_on_battlefield(0, "Topiary Lecturer");
    let bear = move_to_hand(&mut countered, "Runeclaw Bear");
    cast_card(&mut countered, bear);
    spend_colorless(&mut countered);
    // Stack has [Runeclaw Bear, Increment trigger] -> Increment is on top!
    assert_eq!(countered.game().state.stack_objects.len(), 2);
    // Pass to opponent and counter Runeclaw Bear before Increment resolves.
    countered.pass_priority();
    let cs = move_from_library(&mut countered, 1, "Counterspell", ZoneType::Hand);
    cast_card(&mut countered, cs);
    if !offered_targets(&countered).is_empty() {
        assert!(countered.choose_target(Target::StackSpell(bear)));
    }
    resolve_top(&mut countered); // Counterspell counters Runeclaw Bear
    assert_eq!(zone_of(&countered, bear), Some(ZoneType::Graveyard));
    // Increment trigger is STILL on the stack and resolves to put a +1/+1 counter!
    assert_eq!(countered.game().state.stack_objects.len(), 1);
    resolve_top(&mut countered);
    assert_eq!(counters(&countered, lec), 1);

    // 3) Stat-swap mid-stack (ruling): Berta is 1/4, cast 2-mana spell (2 > power 1).
    //    While trigger is on stack, apply +2/-3 (now 3/1: 2 <= power 3, 2 > toughness 1).
    //    Increment still passes intervening-if at resolution!
    let mut swapped = five_color_setup(&["Berta, Wise Extrapolator", "Runeclaw Bear"]);
    let b = swapped.force_permanent_on_battlefield(0, "Berta, Wise Extrapolator");
    let bear = move_to_hand(&mut swapped, "Runeclaw Bear");
    cast_card(&mut swapped, bear);
    spend_colorless(&mut swapped);
    assert_eq!(swapped.game().state.stack_objects.len(), 2);
    until_end_of_turn(&mut swapped, b, Modification::pump(2, -3));
    assert_eq!(
        (
            swapped.game().characteristics(b).power,
            swapped.game().characteristics(b).toughness
        ),
        (3, 1)
    );
    resolve_top(&mut swapped);
    assert_eq!(counters(&swapped, b), 1);

    // 4) Buffing both stats >= spent while on stack fails resolution intervening-if.
    let mut buffed = five_color_setup(&["Topiary Lecturer", "Runeclaw Bear", "Giant Growth"]);
    let l = buffed.force_permanent_on_battlefield(0, "Topiary Lecturer");
    let bear = move_to_hand(&mut buffed, "Runeclaw Bear");
    cast_card(&mut buffed, bear);
    spend_colorless(&mut buffed);
    assert_eq!(buffed.game().state.stack_objects.len(), 2);
    let gg = move_to_hand(&mut buffed, "Giant Growth");
    cast_card(&mut buffed, gg);
    if !offered_targets(&buffed).is_empty() {
        assert!(buffed.choose_target(Target::Permanent(l)));
    }
    resolve_top(&mut buffed); // Giant Growth makes Lecturer 4/5
    resolve_top(&mut buffed); // Increment rechecks: 2 <= 4 and 2 <= 5 -> does nothing!
    assert_eq!(counters(&buffed, l), 0);

    // 5) Noncreature permanent with Increment neither triggers nor resolves.
    let mut noncreature_trigger = five_color_setup(&["Topiary Lecturer", "Runeclaw Bear"]);
    let l = noncreature_trigger.force_permanent_on_battlefield(0, "Topiary Lecturer");
    until_end_of_turn(
        &mut noncreature_trigger,
        l,
        Modification::SetTypes {
            types: vec![CardType::Artifact],
            subtypes: vec![],
        },
    );
    noncreature_trigger
        .game_mut()
        .scenario_refresh_priority()
        .unwrap();
    cast(&mut noncreature_trigger, "Runeclaw Bear");
    spend_colorless(&mut noncreature_trigger);
    assert_eq!(noncreature_trigger.game().state.stack_objects.len(), 1);
    settle(&mut noncreature_trigger);
    assert_eq!(counters(&noncreature_trigger, l), 0);

    let mut noncreature_resolve = five_color_setup(&["Topiary Lecturer", "Runeclaw Bear"]);
    let l = noncreature_resolve.force_permanent_on_battlefield(0, "Topiary Lecturer");
    cast(&mut noncreature_resolve, "Runeclaw Bear");
    spend_colorless(&mut noncreature_resolve);
    assert_eq!(noncreature_resolve.game().state.stack_objects.len(), 2);
    until_end_of_turn(
        &mut noncreature_resolve,
        l,
        Modification::SetTypes {
            types: vec![CardType::Artifact],
            subtypes: vec![],
        },
    );
    resolve_top(&mut noncreature_resolve); // No longer a creature -> does nothing!
    assert_eq!(counters(&noncreature_resolve, l), 0);
}

#[test]
fn ambitious_augmenter_transfers_counters_including_minus_and_token_multiplier() {
    use crate::support::{
        inspect::{counters, offered_targets},
        play::{activate, cast_card, spend_colorless},
    };
    use managym::state::{
        ability::{Effect, ObjectSelector},
        card::{ActivatedAbilityDefinition, ReplacementEffect},
        permanent::CounterKind,
        predicate::CardPredicate,
    };

    let mut base =
        response_priority_setup(&["Ambitious Augmenter", "Hero's Downfall", "Gray Ogre"]);
    let aug = base.force_permanent_on_battlefield(0, "Ambitious Augmenter");
    let aug_obj = card_of(&base, aug);
    let kill = |s: &mut Scenario, target: PermanentId| {
        // Have opponent cast Hero's Downfall so Augmenter's own Increment does not trigger.
        s.pass_priority();
        let downfall = move_from_library(s, 1, "Hero's Downfall", ZoneType::Hand);
        cast_card(s, downfall);
        if !offered_targets(s).is_empty() {
            assert!(s.choose_target(Target::Permanent(target)));
        }
        spend_colorless(s);
        settle(s);
    };

    // 1) Dies with 0 counters: intervening-if prevents trigger (no Fractal token).
    let mut no_counters = base.clone();
    kill(&mut no_counters, aug);
    assert!(no_counters
        .battlefield_permanents_named(0, "Fractal Token")
        .is_empty());

    // 2) Dies with +1/+1 and non-+1/+1 (Trample + Quest) counters: all kinds placed on Fractal.
    let mut multi = base.clone();
    {
        let p = multi.game_mut().state.permanents[aug].as_mut().unwrap();
        p.change_counters(CounterKind::PlusOnePlusOne, 2);
        p.change_counters(CounterKind::Trample, 1);
        p.change_counters(CounterKind::Quest, 3);
    }
    multi.game_mut().scenario_refresh_priority().unwrap();
    kill(&mut multi, aug);
    let fractals = multi.battlefield_permanents_named(0, "Fractal Token");
    assert_eq!(fractals.len(), 1);
    let f = fractals[0];
    assert_eq!(counters(&multi, f), 2);
    assert_eq!(
        multi.game().state.permanents[f]
            .as_ref()
            .unwrap()
            .counter_count(CounterKind::Trample),
        1
    );
    assert_eq!(
        multi.game().state.permanents[f]
            .as_ref()
            .unwrap()
            .counter_count(CounterKind::Quest),
        3
    );
    assert!(crate::support::inspect::keywords(&multi, f).has(Keyword::Trample));

    // 3) Lethal -1/-1 counters alongside +1/+1 counters: SBA LKI sees both kinds before
    //    annihilation, putting 2 +1/+1 and 3 -1/-1 on the 0/0 Fractal (which dies to 0 toughness).
    let mut lethal_minus = base.clone();
    let giver = lethal_minus.force_permanent_on_battlefield(0, "Gray Ogre");
    let giver_obj = card_of(&lethal_minus, giver);
    lethal_minus.game_mut().state[giver_obj]
        .activated_abilities
        .push(ActivatedAbilityDefinition {
            effects: vec![Effect::put_counters(
                ObjectSelector::each_you_control(CardPredicate::subtype("Turtle")),
                CounterKind::MinusOneMinusOne,
                3,
            )],
            ..Default::default()
        });
    lethal_minus.game_mut().state.permanents[aug]
        .as_mut()
        .unwrap()
        .change_counters(CounterKind::PlusOnePlusOne, 2);
    lethal_minus.game_mut().scenario_refresh_priority().unwrap();
    activate(&mut lethal_minus, giver, 0);
    settle(&mut lethal_minus);
    assert_eq!(zone_of(&lethal_minus, aug_obj), Some(ZoneType::Graveyard));
    assert!(lethal_minus
        .battlefield_permanents_named(0, "Fractal Token")
        .is_empty());

    // 4) Token multiplier (Anointed Procession): puts Augmenter's counters on EACH token.
    let mut doubled = base.clone();
    let doubler = doubled.force_permanent_on_battlefield(0, "Gray Ogre");
    let doubler_obj = card_of(&doubled, doubler);
    doubled.game_mut().state[doubler_obj]
        .replacement_effects
        .push(ReplacementEffect::MultiplyTokens {
            controlled_by: managym::state::ability::Actor::You,
            multiplier: 2,
        });
    doubled.game_mut().state.permanents[aug]
        .as_mut()
        .unwrap()
        .change_counters(CounterKind::PlusOnePlusOne, 2);
    doubled.game_mut().scenario_refresh_priority().unwrap();
    kill(&mut doubled, aug);
    let fractals = doubled.battlefield_permanents_named(0, "Fractal Token");
    assert_eq!(fractals.len(), 2);
    for f in fractals {
        assert_eq!(counters(&doubled, f), 2);
    }
}

#[test]
fn berta_wise_extrapolator_stack_mana_trigger_and_x_fractal() {
    use crate::support::{
        game::{clear_summoning_sickness, move_to_hand},
        inspect::counters,
        play::{activate, cast_card, choose, resolve_top, spend_colorless},
    };
    use managym::state::mana::Mana;

    let mut s = response_priority_setup(&["Berta, Wise Extrapolator", "Runeclaw Bear"]);
    let berta = s.force_permanent_on_battlefield(0, "Berta, Wise Extrapolator");
    clear_summoning_sickness(&mut s, berta);
    s.game_mut().scenario_refresh_priority().unwrap();

    // Casting a 2-mana spell triggers Increment (2 > power 1).
    let bear = move_to_hand(&mut s, "Runeclaw Bear");
    cast_card(&mut s, bear);
    spend_colorless(&mut s);
    resolve_top(&mut s); // Increment puts a +1/+1 counter on Berta.
    assert_eq!(counters(&s, berta), 1);

    // Berta's mana-adding triggered ability uses the stack (not a mana ability)!
    assert_eq!(s.game().state.stack_objects.len(), 2); // [Runeclaw Bear, Berta trigger]
    s.set_player_mana_pool(0, "");
    // Opponent gets priority to respond before Berta's trigger adds mana.
    s.pass_priority();
    assert_eq!(s.action_space().player, Some(PlayerId(1)));
    assert_eq!(s.game().state.players[0].mana_pool.total(), 0);
    // Let Berta's trigger resolve -> controller chooses color (mode 1 = Blue).
    s.pass_priority();
    choose(&mut s, |a| matches!(a, Action::ChooseMode { mode: 1, .. }));
    assert_eq!(
        s.game().state.players[0].mana_pool.mana(),
        &Mana::parse("U")
    );
    settle(&mut s);

    // {X}, {T}: Create a 0/0 Fractal token and put X +1/+1 counters on it.
    let mut x3 = s.clone();
    x3.set_player_mana_pool(0, "CCC");
    activate(&mut x3, berta, 0);
    choose(&mut x3, |a| matches!(a, Action::ChooseMode { mode: 3, .. }));
    spend_colorless(&mut x3);
    settle(&mut x3);
    let fractals = x3.battlefield_permanents_named(0, "Fractal Token");
    assert_eq!(fractals.len(), 1);
    assert_eq!(counters(&x3, fractals[0]), 3);
    assert_eq!(x3.game().characteristics(fractals[0]).power, 3);
}

#[test]
fn fractal_tender_ward_and_each_end_step_counter_history() {
    use crate::support::{
        inspect::counters,
        play::{activate, cast_card, choose, resolve_top, spend_colorless},
    };
    use managym::state::{
        ability::{Effect, ObjectSelector},
        card::ActivatedAbilityDefinition,
        permanent::CounterKind,
        zone::ZoneType,
    };

    let mut s = response_priority_setup(&[
        "Fractal Tender",
        "Gray Ogre",
        "Hero's Downfall",
        "Runeclaw Bear",
    ]);
    let tender = s.force_permanent_on_battlefield(0, "Fractal Tender");
    let helper = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let opp_helper = s.force_permanent_on_battlefield(1, "Gray Ogre");
    let helper_obj = card_of(&s, helper);
    let opp_obj = card_of(&s, opp_helper);
    // Ability 0 on your helper: put a Quest counter on Fractal Tender (non-+1/+1 counter).
    s.game_mut().state[helper_obj]
        .activated_abilities
        .push(ActivatedAbilityDefinition {
            effects: vec![Effect::put_counters(
                ObjectSelector::each_you_control(
                    managym::state::predicate::CardPredicate::subtype("Elf"),
                ),
                CounterKind::Quest,
                1,
            )],
            ..Default::default()
        });
    // Ability 1 on your helper: flicker Fractal Tender (exile and return).
    s.game_mut().state[helper_obj]
        .activated_abilities
        .push(ActivatedAbilityDefinition {
            effects: vec![
                Effect::move_to(
                    ObjectSelector::each_you_control(
                        managym::state::predicate::CardPredicate::subtype("Elf"),
                    ),
                    ZoneType::Exile,
                ),
                Effect::move_to(ObjectSelector::Moved, ZoneType::Battlefield),
            ],
            ..Default::default()
        });
    // Ability 0 on opponent's helper: opponent puts a +1/+1 counter on your Fractal Tender.
    s.game_mut().state[opp_obj]
        .activated_abilities
        .push(ActivatedAbilityDefinition {
            effects: vec![Effect::put_counters(
                ObjectSelector::each(
                    managym::state::ability::ObjectClause::permanent_opponent_controls(
                        managym::state::predicate::CardPredicate::subtype("Elf"),
                    ),
                ),
                CounterKind::PlusOnePlusOne,
                1,
            )],
            ..Default::default()
        });
    s.game_mut().scenario_refresh_priority().unwrap();

    // 1) Ward {2} triggers when opponent targets Fractal Tender.
    let mut ward = s.clone();
    ward.pass_priority();
    let downfall = move_from_library(&mut ward, 1, "Hero's Downfall", ZoneType::Hand);
    cast_card(&mut ward, downfall);
    assert!(ward.choose_target(Target::Permanent(tender)));
    spend_colorless(&mut ward);
    assert_eq!(ward.game().state.stack_objects.len(), 2); // Hero's Downfall + Ward {2}
    resolve_top(&mut ward);
    // Decline ward payment -> Hero's Downfall is countered.
    choose(&mut ward, |a| matches!(a, Action::Decline { .. }));
    settle(&mut ward);
    assert_eq!(
        ward.battlefield_permanents_named(0, "Fractal Tender").len(),
        1
    );

    // 2) No counter put this turn -> end step does NOT trigger.
    let mut none = s.clone();
    none.advance_to_active_step(0, StepKind::End);
    settle(&mut none);
    assert!(none
        .battlefield_permanents_named(0, "Fractal Token")
        .is_empty());

    // 3) Opponent puts a counter on Fractal Tender -> does NOT trigger ("if you put").
    let mut by_opp = s.clone();
    by_opp.pass_priority();
    activate(&mut by_opp, opp_helper, 0);
    settle(&mut by_opp);
    assert_eq!(counters(&by_opp, tender), 1);
    by_opp.advance_to_active_step(0, StepKind::End);
    settle(&mut by_opp);
    assert!(by_opp
        .battlefield_permanents_named(0, "Fractal Token")
        .is_empty());

    // 4) Intervening-if: putting a counter DURING end step does not retroactively trigger.
    let mut during_end = s.clone();
    during_end.advance_to_active_step(0, StepKind::End);
    assert!(during_end.game().state.stack_objects.is_empty());
    activate(&mut during_end, helper, 0);
    settle(&mut during_end);
    assert!(during_end
        .battlefield_permanents_named(0, "Fractal Token")
        .is_empty());

    // 5) You put a counter before end step -> triggers at YOUR end step and makes a 3/3 Fractal,
    //    and does NOT trigger again on opponent's end step unless you put a counter on their turn.
    let mut yours = s.clone();
    activate(&mut yours, helper, 0);
    settle(&mut yours);
    yours.advance_to_active_step(0, StepKind::End);
    assert_eq!(yours.game().state.stack_objects.len(), 1);
    settle(&mut yours);
    let fractals = yours.battlefield_permanents_named(0, "Fractal Token");
    assert_eq!(fractals.len(), 1);
    assert_eq!(counters(&yours, fractals[0]), 3);

    // Advance to opponent's main phase and put a counter on Fractal Tender during opponent's turn ->
    // triggers at OPPONENT'S end step too ("each end step")!
    yours.advance_to_active_step(1, StepKind::Main);
    yours.pass_priority();
    activate(&mut yours, helper, 0);
    settle(&mut yours);
    yours.advance_to_active_step(1, StepKind::End);
    assert_eq!(yours.game().state.stack_objects.len(), 1);
    settle(&mut yours);
    assert_eq!(
        yours.battlefield_permanents_named(0, "Fractal Token").len(),
        2
    );

    // 6) Blinking Fractal Tender resets its identity (CR 400.7): old counter history does not carry.
    let mut blinked = s.clone();
    activate(&mut blinked, helper, 0);
    settle(&mut blinked);
    activate(&mut blinked, helper, 1);
    settle(&mut blinked);
    blinked.advance_to_active_step(0, StepKind::End);
    assert!(blinked.game().state.stack_objects.is_empty());
}

#[test]
fn tester_of_the_tangential_reflexive_move_counters() {
    use crate::support::{
        inspect::{counters, hand, offered_targets},
        play::{cast_card, choose, resolve_top, spend_colorless},
    };
    use managym::state::{
        card::ReplacementEffect, permanent::CounterKind, predicate::CardPredicate,
    };

    let mut base = response_priority_setup(&[
        "Tester of the Tangential",
        "Pensive Professor",
        "Gray Ogre",
        "Hero's Downfall",
    ]);
    let tester = base.force_permanent_on_battlefield(0, "Tester of the Tangential");
    let prof = base.force_permanent_on_battlefield(0, "Pensive Professor");
    let ogre = base.force_permanent_on_battlefield(0, "Gray Ogre");
    base.game_mut().state.permanents[tester]
        .as_mut()
        .unwrap()
        .change_counters(CounterKind::PlusOnePlusOne, 3);
    base.game_mut().scenario_refresh_priority().unwrap();

    // 1) Normal move X=2 onto Pensive Professor: target chosen AFTER paying X via reflexive trigger,
    //    opponent can respond to reflexive trigger, and Pensive Professor draws a card!
    let pay_x = |s: &mut Scenario, x: usize| {
        choose(
            s,
            |a| matches!(a, Action::ChooseMode { mode, .. } if *mode == x),
        );
        if s.action_space().kind == managym::agent::action::ActionSpaceKind::PayOrNot {
            choose(s, |a| matches!(a, Action::PayCost { .. }));
        }
        spend_colorless(s);
    };
    let mut moved = base.clone();
    let hand_before = hand(&moved, 0).len();
    moved.advance_to_active_step(0, StepKind::BeginningOfCombat);
    moved.set_player_mana_pool(0, "CCCCC");
    assert_eq!(moved.game().state.stack_objects.len(), 1);
    resolve_top(&mut moved); // Beginning-of-combat trigger resolves -> offers ChoosePaymentX
    pay_x(&mut moved, 2);
    // Reflexive trigger now prompts target ("another target creature" — Tester excluded!).
    let targets = offered_targets(&moved);
    assert!(!targets.contains(&Target::Permanent(tester)));
    assert!(targets.contains(&Target::Permanent(prof)));
    assert!(targets.contains(&Target::Permanent(ogre)));
    assert!(moved.choose_target(Target::Permanent(prof)));
    // Reflexive trigger is now on the stack and opponent can respond before it resolves.
    assert_eq!(moved.game().state.stack_objects.len(), 1);
    moved.pass_priority();
    assert_eq!(moved.action_space().player, Some(PlayerId(1)));
    settle(&mut moved);
    assert_eq!(counters(&moved, tester), 1);
    assert_eq!(counters(&moved, prof), 2);
    // Pensive Professor triggered from counters moved onto it and drew 1 card!
    assert_eq!(hand(&moved, 0).len(), hand_before + 1);

    // 2) Paying X=5 > available (3) moves all 3 available counters (CR 609.3), and Doubling Season
    //    doubles the placed counters to 6!
    let mut doubled = base.clone();
    let ogre_obj = card_of(&doubled, ogre);
    doubled.game_mut().state[ogre_obj].replacement_effects.push(
        ReplacementEffect::ModifyCounters {
            controlled_by: managym::state::ability::Actor::You,
            kind: Some(CounterKind::PlusOnePlusOne),
            predicate: CardPredicate::creature(),
            multiplier: 2,
            additional: 0,
            effects_only: true,
            who: managym::state::ability::Actor::AnyPlayer,
        },
    );
    doubled.advance_to_active_step(0, StepKind::BeginningOfCombat);
    doubled.set_player_mana_pool(0, "CCCCC");
    resolve_top(&mut doubled);
    pay_x(&mut doubled, 5);
    assert!(doubled.choose_target(Target::Permanent(prof)));
    settle(&mut doubled);
    assert_eq!(counters(&doubled, tester), 0);
    assert_eq!(counters(&doubled, prof), 6);

    // 3) Paying X=0 triggers reflexive trigger, resolves moving 0 counters (no Professor draw).
    let mut zero = base.clone();
    let hand_before = hand(&zero, 0).len();
    zero.advance_to_active_step(0, StepKind::BeginningOfCombat);
    zero.set_player_mana_pool(0, "CCCCC");
    resolve_top(&mut zero);
    pay_x(&mut zero, 0);
    assert!(zero.choose_target(Target::Permanent(prof)));
    settle(&mut zero);
    assert_eq!(counters(&zero, tester), 3);
    assert_eq!(counters(&zero, prof), 0);
    assert_eq!(hand(&zero, 0).len(), hand_before);

    // 4) Tester leaves battlefield while reflexive trigger is on stack -> moves 0 counters.
    let mut departed = base.clone();
    let hand_before = hand(&departed, 0).len();
    departed.advance_to_active_step(0, StepKind::BeginningOfCombat);
    departed.set_player_mana_pool(0, "CCCCC");
    departed.set_player_mana_pool(1, "CCCBB");
    resolve_top(&mut departed);
    pay_x(&mut departed, 2);
    assert!(departed.choose_target(Target::Permanent(prof)));
    departed.pass_priority();
    let downfall = move_from_library(&mut departed, 1, "Hero's Downfall", ZoneType::Hand);
    cast_card(&mut departed, downfall);
    assert!(departed.choose_target(Target::Permanent(tester)));
    spend_colorless(&mut departed);
    settle(&mut departed);
    assert_eq!(counters(&departed, prof), 0);
    assert_eq!(hand(&departed, 0).len(), hand_before);
}

#[test]
fn increment_supporting_cards_professor_tabulator_lecturer_colony_graffalon() {
    use crate::support::{
        game::{clear_summoning_sickness, move_to_hand},
        inspect::{counters, hand, keywords, library_top, offered_cards},
        play::{cast_card, choose, select_card, spend_colorless},
    };
    use managym::state::mana::Mana;

    // 1) Pensive Professor (0/2): 1-mana spell triggers Increment (1 > 0), putting a +1/+1 counter
    //    which triggers Pensive Professor to draw a card.
    let mut prof_s = five_color_setup(&["Pensive Professor", "Lightning Bolt"]);
    let prof = prof_s.force_permanent_on_battlefield(0, "Pensive Professor");
    let hand_before = hand(&prof_s, 0).len();
    let bolt = move_to_hand(&mut prof_s, "Lightning Bolt");
    cast_card(&mut prof_s, bolt);
    assert!(prof_s.choose_target(Target::Player(PlayerId(1))));
    settle(&mut prof_s);
    assert_eq!(counters(&prof_s, prof), 1);
    assert_eq!(hand(&prof_s, 0).len(), hand_before + 1);

    // 2) Textbook Tabulator (0/3): ETB surveil 2 puts chosen card into graveyard, keeps other on top.
    let mut tab_s = five_color_setup(&["Textbook Tabulator", "Gray Ogre"]);
    let tab_card = move_to_hand(&mut tab_s, "Textbook Tabulator");
    let top_before = library_top(&tab_s, 0);
    cast_card(&mut tab_s, tab_card);
    spend_colorless(&mut tab_s);
    crate::support::play::resolve_top(&mut tab_s); // Textbook Tabulator enters, ETB trigger goes on stack
    crate::support::play::resolve_top(&mut tab_s); // ETB Surveil 2 opens LookAndSelect
    let offered = offered_cards(&tab_s);
    assert_eq!(offered.len(), 2);
    assert!(offered.contains(&top_before));
    select_card(&mut tab_s, top_before);
    choose(&mut tab_s, |a| matches!(a, Action::Decline { .. }));
    settle(&mut tab_s);
    assert_eq!(zone_of(&tab_s, top_before), Some(ZoneType::Graveyard));

    // 3) Topiary Lecturer (1/2): {T} adds {G} equal to its power (1 -> 2 after Increment).
    let mut lec_s =
        crate::support::game::five_color_unfunded_setup(&["Topiary Lecturer", "Runeclaw Bear"]);
    let lec = lec_s.force_permanent_on_battlefield(0, "Topiary Lecturer");
    lec_s.allow_priority_floats();

    let mut before_inc = lec_s.clone();
    clear_summoning_sickness(&mut before_inc, lec);
    before_inc.game_mut().scenario_refresh_priority().unwrap();
    crate::support::play::tap_for_mana(&mut before_inc, lec);
    assert_eq!(
        before_inc.game().state.players[0].mana_pool.mana(),
        &Mana::parse("G")
    );

    lec_s.set_player_mana_pool(0, "CG");
    let bear = move_to_hand(&mut lec_s, "Runeclaw Bear");
    lec_s.game_mut().scenario_refresh_priority().unwrap();
    cast_card(&mut lec_s, bear);
    spend_colorless(&mut lec_s);
    settle(&mut lec_s);
    assert_eq!(counters(&lec_s, lec), 1);
    clear_summoning_sickness(&mut lec_s, lec);
    lec_s.game_mut().scenario_refresh_priority().unwrap();
    crate::support::play::tap_for_mana(&mut lec_s, lec);
    assert_eq!(
        lec_s.game().state.players[0].mana_pool.mana(),
        &Mana::parse("GG")
    );

    // 4) Cuboid Colony (Flash, Flying, Trample) can be cast on opponent's turn, and
    //    Hungry Graffalon (3/4 Reach) triggers on 4-mana spell but not 3-mana spell.
    let mut keywords_s = response_priority_setup(&[
        "Cuboid Colony",
        "Hungry Graffalon",
        "Gray Ogre",
        "Serra Angel",
    ]);
    let graf = keywords_s.force_permanent_on_battlefield(0, "Hungry Graffalon");
    let colony_card = move_from_library(&mut keywords_s, 1, "Cuboid Colony", ZoneType::Hand);
    // Cast Cuboid Colony with Flash during player 0's main phase.
    keywords_s.pass_priority();
    cast_card(&mut keywords_s, colony_card);
    settle(&mut keywords_s);
    let colony = keywords_s.battlefield_permanents_named(1, "Cuboid Colony")[0];
    let colony_kw = keywords(&keywords_s, colony);
    assert!(colony_kw.has(Keyword::Flash));
    assert!(colony_kw.has(Keyword::Flying));
    assert!(colony_kw.has(Keyword::Trample));
    assert!(keywords(&keywords_s, graf).has(Keyword::Reach));

    // 3-mana spell does not increment 3/4 Hungry Graffalon; 5-mana Serra Angel does.
    let ogre = move_to_hand(&mut keywords_s, "Gray Ogre");
    cast_card(&mut keywords_s, ogre);
    spend_colorless(&mut keywords_s);
    settle(&mut keywords_s);
    assert_eq!(counters(&keywords_s, graf), 0);
    let angel = move_to_hand(&mut keywords_s, "Serra Angel");
    cast_card(&mut keywords_s, angel);
    spend_colorless(&mut keywords_s);
    settle(&mut keywords_s);
    assert_eq!(counters(&keywords_s, graf), 1);
}

fn pt(s: &Scenario, id: PermanentId) -> (i32, i32) {
    let ch = s.game().characteristics(id);
    (ch.power, ch.toughness)
}

#[test]
fn opus_exhibition_tidecaller_big_small_countered_and_cost_reduction() {
    use crate::support::game::move_to_hand;

    // XMage ExhibitionTidecallerTest: testSmall (<5 mana -> mill 3) vs testBig (>=5 mana -> mill 10),
    // plus Opus resolving even if triggering spell is countered, creature spells not triggering,
    // and cost reduction dropping spent mana below 5.
    let mut s = response_priority_setup(&[
        "Exhibition Tidecaller",
        "Lightning Bolt",
        "Claws Out",
        "Counterspell",
        "Archmage of Runes",
        "Runeclaw Bear",
        "Island",
    ]);
    s.force_permanent_on_battlefield(0, "Exhibition Tidecaller");

    // 1) testSmall: 1-mana instant -> target opponent mills 3.
    let opp_gy_0 = s.zone_size(1, ZoneType::Graveyard);
    let bolt = move_to_hand(&mut s, "Lightning Bolt");
    cast_card(&mut s, bolt);
    assert!(s.choose_target(Target::Player(PlayerId(1)))); // Bolt targets opponent
    assert!(s.choose_target(Target::Player(PlayerId(1)))); // Opus trigger targets opponent
    settle(&mut s);
    assert_eq!(s.zone_size(1, ZoneType::Graveyard), opp_gy_0 + 3);

    // 2) testBig: 5-mana instant (Claws Out {3}{W}{W}) -> target opponent mills 10,
    //    AND countering Claws Out does NOT stop the Opus trigger from resolving and milling 10.
    let opp_gy_1 = s.zone_size(1, ZoneType::Graveyard);
    let claws = move_to_hand(&mut s, "Claws Out");
    let cs = move_from_library(&mut s, 1, "Counterspell", ZoneType::Hand);
    cast_card(&mut s, claws);
    assert!(s.choose_target(Target::Player(PlayerId(1)))); // Opus trigger targets opponent
                                                           // Player 0 passes priority with Claws Out + Opus trigger on stack; player 1 counters Claws Out
                                                           // (sole spell on stack -> auto-targeted under skip_trivial).
    s.pass_priority();
    cast_card(&mut s, cs);
    settle(&mut s);
    assert_eq!(s.zone_size(1, ZoneType::Graveyard), opp_gy_1 + 10 + 1); // 10 milled + Counterspell

    // 3) Creature spell does NOT trigger Opus.
    let opp_gy_2 = s.zone_size(1, ZoneType::Graveyard);
    let bear = move_to_hand(&mut s, "Runeclaw Bear");
    cast_card(&mut s, bear);
    settle(&mut s);
    assert_eq!(s.zone_size(1, ZoneType::Graveyard), opp_gy_2);

    // 4) Cost reduction drops 5-MV Claws Out ({3}{W}{W}) to 4 mana spent ({2}{W}{W}) -> mills 3, not 10.
    //    (Archmage of Runes also triggers on cast, so order triggers before targeting Tidecaller's.)
    s.set_player_mana_pool(0, "20WWWWUUUUBBBBRRRRGGGG");
    s.force_permanent_on_battlefield(0, "Archmage of Runes");
    let opp_gy_3 = s.zone_size(1, ZoneType::Graveyard);
    let claws2 = move_to_hand(&mut s, "Claws Out");
    cast_card(&mut s, claws2);
    while s.action_space().kind != managym::agent::action::ActionSpaceKind::ChooseTarget {
        s.step_action(0);
    }
    assert!(s.choose_target(Target::Player(PlayerId(1)))); // Opus trigger targets opponent
    settle(&mut s);
    assert_eq!(s.zone_size(1, ZoneType::Graveyard), opp_gy_3 + 3);
}

#[test]
fn opus_colorstorm_stallion_copy_pump_and_become_copy() {
    use crate::support::{
        game::move_to_hand,
        inspect::keywords,
        play::{activate, resolve_top, spend_colorless},
    };

    // Rulings #1-#3: Ward {1} + Haste; <5 mana only pumps +1/+1; >=5 mana pumps +1/+1 AND
    // creates a token copy that ignores the +1/+1 pump/counters/tapped state and keeps Opus.
    let mut s = five_color_setup(&["Colorstorm Stallion", "Lightning Bolt", "Claws Out"]);
    let stallion = s.force_permanent_on_battlefield(0, "Colorstorm Stallion");
    assert!(keywords(&s, stallion).has(Keyword::Haste));

    // <5 mana instant: gets +1/+1 (4/4), no token copy created.
    let bolt = move_to_hand(&mut s, "Lightning Bolt");
    cast_card(&mut s, bolt);
    assert!(s.choose_target(Target::Player(PlayerId(1))));
    spend_colorless(&mut s);
    settle(&mut s);
    assert_eq!(pt(&s, stallion), (4, 4));
    assert_eq!(
        s.battlefield_permanents_named(0, "Colorstorm Stallion")
            .len(),
        1
    );

    // >=5 mana instant (Claws Out {3}{W}{W}): Stallion becomes 5/5 (plus +2/+2 from Claws Out = 7/7),
    // token copy is created BEFORE Claws Out resolves at base 3/3 (ignoring Stallion's +2/+2 pump
    // from Opus triggers!), then gets +2/+2 from Claws Out -> 5/5.
    let claws = move_to_hand(&mut s, "Claws Out");
    cast_card(&mut s, claws);
    spend_colorless(&mut s);
    // Resolve only the Opus trigger first to inspect the token before Claws Out pumps creatures.
    resolve_top(&mut s);
    let stallions = s.battlefield_permanents_named(0, "Colorstorm Stallion");
    assert_eq!(stallions.len(), 2);
    let token = stallions.into_iter().find(|&id| id != stallion).unwrap();
    // Original Stallion has +2/+2 from two Opus triggers (5/5); token copy ignores non-copy pump (3/3).
    assert_eq!(pt(&s, stallion), (5, 5));
    assert_eq!(pt(&s, token), (3, 3));
    assert!(keywords(&s, token).has(Keyword::Haste));
    settle(&mut s);
    assert_eq!(pt(&s, stallion), (7, 7));
    assert_eq!(pt(&s, token), (5, 5));

    // Token copy keeps Opus: casting another 5-mana spell triggers BOTH stallions -> 4 total!
    let claws2 = move_to_hand(&mut s, "Claws Out");
    cast_card(&mut s, claws2);
    spend_colorless(&mut s);
    settle(&mut s);
    assert_eq!(
        s.battlefield_permanents_named(0, "Colorstorm Stallion")
            .len(),
        4
    );

    // Ruling #4: If Stallion becomes a copy of another creature while its Opus trigger is on the
    // stack, the token enters as a copy of what it is currently copying.
    let mut copy_s = five_color_setup(&[
        "The Ever-Changing 'Dane",
        "Colorstorm Stallion",
        "Serra Angel",
        "Claws Out",
    ]);
    let dane = copy_s.force_permanent_on_battlefield(0, "The Ever-Changing 'Dane");
    let orig = copy_s.force_permanent_on_battlefield(0, "Colorstorm Stallion");
    let angel = copy_s.force_permanent_on_battlefield(0, "Serra Angel");
    copy_s.game_mut().scenario_refresh_priority().unwrap();

    // 'Dane sacrifices Colorstorm Stallion -> becomes a copy of Colorstorm Stallion (with 'Dane's ability).
    let orig_obj = card_of(&copy_s, orig);
    activate(&mut copy_s, dane, 0);
    crate::support::play::select_card(&mut copy_s, orig_obj);
    spend_colorless(&mut copy_s);
    settle(&mut copy_s);
    assert_eq!(
        copy_s
            .battlefield_permanents_named(0, "Colorstorm Stallion")
            .len(),
        1
    );

    // Cast 5-mana Claws Out -> 'Dane's copied Opus triggers on stack.
    let claws = move_to_hand(&mut copy_s, "Claws Out");
    cast_card(&mut copy_s, claws);
    spend_colorless(&mut copy_s);
    // In response to Opus trigger, 'Dane sacrifices Serra Angel -> becomes a copy of Serra Angel!
    let angel_obj = card_of(&copy_s, angel);
    activate(&mut copy_s, dane, 0);
    crate::support::play::select_card(&mut copy_s, angel_obj);
    spend_colorless(&mut copy_s);
    resolve_top(&mut copy_s); // 'Dane becomes Serra Angel
    resolve_top(&mut copy_s); // Opus trigger creates token copy of Serra Angel!
    let angels = copy_s.battlefield_permanents_named(0, "Serra Angel");
    assert_eq!(angels.len(), 2);
    let token_angel = angels.into_iter().find(|&id| id != dane).unwrap();
    assert!(keywords(&copy_s, token_angel).has(Keyword::Flying));
    assert!(keywords(&copy_s, token_angel).has(Keyword::Vigilance));
    assert_eq!(pt(&copy_s, token_angel), (4, 4));
}

#[test]
fn opus_molten_core_maestro_stack_mana_and_updated_power() {
    use crate::support::{game::move_to_hand, inspect::keywords, play::resolve_top};

    // Rulings #1-#2: Menace; <5 mana adds +1/+1 counter and no mana; >=5 mana uses the stack
    // (NOT a mana ability), puts the +1/+1 counter FIRST, then adds {R} equal to updated power.
    let red = |s: &Scenario| {
        s.game().state.players[0].mana_pool.mana().mana[managym::state::mana::Color::Red as usize]
    };
    let mut s = response_priority_setup(&[
        "Molten-Core Maestro",
        "Lightning Bolt",
        "Claws Out",
        "Hero's Downfall",
    ]);
    let maestro = s.force_permanent_on_battlefield(0, "Molten-Core Maestro");
    assert!(keywords(&s, maestro).has(Keyword::Menace));

    // <5 mana: +1/+1 counter (3/3), no red mana added (1 {R} spent on Lightning Bolt).
    let red_initial = red(&s);
    let bolt = move_to_hand(&mut s, "Lightning Bolt");
    cast_card(&mut s, bolt);
    assert!(s.choose_target(Target::Player(PlayerId(1))));
    settle(&mut s);
    assert_eq!(pt(&s, maestro), (3, 3));
    assert_eq!(red(&s), red_initial - 1);

    // >=5 mana: Opus trigger uses stack (stack has Claws Out + trigger); resolving trigger adds
    // a +1/+1 counter (now 4/4) and then adds 4 {R}!
    let claws = move_to_hand(&mut s, "Claws Out");
    cast_card(&mut s, claws);
    assert_eq!(s.game().state.stack_objects.len(), 2);
    let red_before = red(&s);
    resolve_top(&mut s);
    assert_eq!(pt(&s, maestro), (4, 4));
    assert_eq!(red(&s), red_before + 4);
    settle(&mut s);

    // Opponent responds to Maestro's Opus trigger by destroying Maestro (4/4 + 2/2 from Claws Out = 6/6):
    // trigger resolves using LKI power (6) and adds 6 {R}!
    s.set_player_mana_pool(0, "20WWWWUUUUBBBBRRRRGGGG");
    let claws2 = move_to_hand(&mut s, "Claws Out");
    let downfall = move_from_library(&mut s, 1, "Hero's Downfall", ZoneType::Hand);
    cast_card(&mut s, claws2);
    s.pass_priority();
    cast_card(&mut s, downfall); // Maestro is sole creature -> auto-targeted under skip_trivial
    resolve_top(&mut s); // Hero's Downfall destroys Maestro (6/6 LKI)
    let red_before_lki = red(&s);
    resolve_top(&mut s); // Opus trigger resolves -> adds 6 {R} from LKI power
    assert_eq!(red(&s), red_before_lki + 6);
}

#[test]
fn opus_remaining_seven_cards() {
    use crate::support::{
        game::move_to_hand,
        inspect::{counters, counters_of, keywords},
        play::{resolve_top, select_card},
    };
    use managym::state::permanent::CounterKind;

    let mut s = response_priority_setup(&[
        "Elemental Mascot",
        "Deluge Virtuoso",
        "Expressive Firedancer",
        "Muse Seeker",
        "Spectacular Skywhale",
        "Tackle Artist",
        "Thunderdrum Soloist",
        "Runeclaw Bear",
        "Lightning Bolt",
        "Claws Out",
        "Mountain",
    ]);
    let opp_bear = s.force_permanent_on_battlefield(1, "Runeclaw Bear");
    let mascot = s.force_permanent_on_battlefield(0, "Elemental Mascot");
    let firedancer = s.force_permanent_on_battlefield(0, "Expressive Firedancer");
    s.force_permanent_on_battlefield(0, "Muse Seeker");
    let skywhale = s.force_permanent_on_battlefield(0, "Spectacular Skywhale");
    let artist = s.force_permanent_on_battlefield(0, "Tackle Artist");
    let soloist = s.force_permanent_on_battlefield(0, "Thunderdrum Soloist");

    // Deluge Virtuoso ETB: taps opponent's creature and puts a stun counter on it
    // (sole opponent creature -> auto-targeted under skip_trivial).
    let virtuoso_card = move_to_hand(&mut s, "Deluge Virtuoso");
    cast_card(&mut s, virtuoso_card);
    settle(&mut s);
    let virtuoso = s.battlefield_permanents_named(0, "Deluge Virtuoso")[0];
    assert!(permanent(&s, opp_bear).tapped);
    assert_eq!(counters_of(&s, opp_bear, CounterKind::Stun), 1);

    // Check keywords on all cards.
    assert!(keywords(&s, mascot).has(Keyword::Flying));
    assert!(keywords(&s, mascot).has(Keyword::Vigilance));
    assert!(keywords(&s, skywhale).has(Keyword::Flying));
    assert!(keywords(&s, artist).has(Keyword::Trample));
    assert!(keywords(&s, soloist).has(Keyword::Reach));

    // Cast <5 mana instant (Lightning Bolt targeting opponent):
    // - Elemental Mascot: +1/+0 (2/4), no exile
    // - Deluge Virtuoso: +1/+1 (3/3)
    // - Expressive Firedancer: +1/+1 (3/3), no DoubleStrike
    // - Muse Seeker: draw 1, then discard 1 (net 0)
    // - Spectacular Skywhale: +3/+0 until EOT (4/4, 0 counters)
    // - Tackle Artist: +1/+1 counter (5/4, 1 counter)
    // - Thunderdrum Soloist: 1 damage to opponent (+3 from Bolt = 4 total)
    let hand_before = s.zone_size(0, ZoneType::Hand);
    let bolt = move_to_hand(&mut s, "Lightning Bolt");
    cast_card(&mut s, bolt);
    assert!(s.choose_target(Target::Player(PlayerId(1))));
    // Resolve all 7 Opus triggers + Bolt; Muse Seeker forces a discard.
    for _ in 0..80 {
        if s.game().state.stack_objects.is_empty()
            && s.action_space().kind == managym::agent::action::ActionSpaceKind::Priority
        {
            break;
        }
        if s.action_space()
            .actions
            .iter()
            .any(|a| matches!(a, Action::SelectCard { .. }))
        {
            let hand_obj = s
                .game()
                .state
                .zones
                .zone_objects(ZoneType::Hand, PlayerId(0))[0];
            select_card(&mut s, hand_obj);
        } else if s.action_space().kind != managym::agent::action::ActionSpaceKind::Priority {
            s.step_action(0);
        } else {
            resolve_top(&mut s);
        }
    }
    assert_eq!(pt(&s, mascot), (2, 4));
    assert_eq!(s.zone_size(0, ZoneType::Exile), 0);
    assert_eq!(pt(&s, virtuoso), (3, 3));
    assert_eq!(pt(&s, firedancer), (3, 3));
    assert!(!keywords(&s, firedancer).has(Keyword::DoubleStrike));
    assert_eq!(s.zone_size(0, ZoneType::Hand), hand_before); // +1 draw -1 discard
    assert_eq!(pt(&s, skywhale), (4, 4));
    assert_eq!(counters(&s, skywhale), 0);
    assert_eq!(pt(&s, artist), (5, 4));
    assert_eq!(counters(&s, artist), 1);
    s.assert_life(1, 16); // 20 - 1 (Soloist) - 3 (Bolt)

    // Cast >=5 mana instant (Claws Out {3}{W}{W}):
    // Note Claws Out also gives creatures you control +2/+2 when it resolves!
    let hand_before_big = s.zone_size(0, ZoneType::Hand);
    s.set_player_mana_pool(0, "20WWWWUUUUBBBBRRRRGGGG");
    let claws = move_to_hand(&mut s, "Claws Out");
    cast_card(&mut s, claws);
    for _ in 0..80 {
        if s.game().state.stack_objects.is_empty()
            && s.action_space().kind == managym::agent::action::ActionSpaceKind::Priority
        {
            break;
        }
        if s.action_space().kind != managym::agent::action::ActionSpaceKind::Priority {
            s.step_action(0);
        } else {
            resolve_top(&mut s);
        }
    }
    assert_eq!(s.zone_size(0, ZoneType::Exile), 1);
    assert_eq!(pt(&s, mascot), (5, 6)); // 2/4 + 1/0 + 2/2
    assert_eq!(pt(&s, virtuoso), (7, 7)); // 3/3 + 2/2 + 2/2
    assert_eq!(pt(&s, firedancer), (6, 6)); // 3/3 + 1/1 + 2/2
    assert!(keywords(&s, firedancer).has(Keyword::DoubleStrike));
    assert_eq!(s.zone_size(0, ZoneType::Hand), hand_before_big + 1); // drew 1, did not discard
    assert_eq!(counters(&s, skywhale), 3);
    assert_eq!(pt(&s, skywhale), (9, 9)); // base 1/4 + 3/0(prev) + 3/3(counters) + 2/2(Claws)
    assert_eq!(counters(&s, artist), 3); // 1 + 2
    assert_eq!(pt(&s, artist), (9, 8)); // 4/3 + 3/3 + 2/2
    s.assert_life(1, 13);

    // Elemental Mascot ruling #2: exiled card can be played until end of your next turn, obeying
    // land timing (not on opponent's turn, playable on your next main phase, expires after that).
    let mut exile_s = response_priority_setup(&["Elemental Mascot", "Claws Out", "Mountain"]);
    exile_s.force_permanent_on_battlefield(0, "Elemental Mascot");
    let _top_mtn = crate::support::game::pin_top(&mut exile_s, &["Mountain"])[0];
    let claws_ex = move_to_hand(&mut exile_s, "Claws Out");
    cast_card(&mut exile_s, claws_ex);
    settle(&mut exile_s);
    let exiled_mtn = exile_s
        .game()
        .state
        .zones
        .zone_objects(ZoneType::Exile, PlayerId(0))[0];
    assert_eq!(exile_s.game().state[exiled_mtn].name, "Mountain");
    // Playable during current main phase:
    assert!(exile_s
        .action_space()
        .actions
        .iter()
        .any(|a| matches!(a, Action::PlayLand { object, .. } if *object == exiled_mtn)));
    // NOT playable on opponent's turn:
    exile_s.advance_to_active_step(1, StepKind::Main);
    assert!(!exile_s
        .action_space()
        .actions
        .iter()
        .any(|a| matches!(a, Action::PlayLand { object, .. } if *object == exiled_mtn)));
    // Still playable on your next turn:
    exile_s.advance_to_active_step(0, StepKind::Main);
    assert!(exile_s
        .action_space()
        .actions
        .iter()
        .any(|a| matches!(a, Action::PlayLand { object, .. } if *object == exiled_mtn)));
    // Expires after the end of your next turn:
    exile_s.advance_to_active_step(1, StepKind::Main);
    exile_s.advance_to_active_step(0, StepKind::Main);
    assert!(!exile_s
        .action_space()
        .actions
        .iter()
        .any(|a| matches!(a, Action::PlayLand { object, .. } if *object == exiled_mtn)));
}

#[test]
fn infusion_lumaret_s_favor_cast_trigger_retarget_and_countered_lki() {
    use crate::support::{
        game::move_to_hand,
        play::{activate, resolve_top},
    };
    use managym::state::{ability::Effect, card::ActivatedAbilityDefinition};

    // Rulings #1-#2:
    // - Non-intervening-if: triggers on cast even before gaining life; checks at resolution.
    // - Gaining life in response copies Lumaret's Favor; may choose new target for copy.
    // - Countering original spell before trigger resolves still copies via departed-spell LKI.
    let mut s = response_priority_setup(&[
        "Lumaret's Favor",
        "Runeclaw Bear",
        "Gray Ogre",
        "Counterspell",
    ]);
    let bear = s.force_permanent_on_battlefield(0, "Runeclaw Bear");
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let bear_obj = card_of(&s, bear);
    s.game_mut().state[bear_obj]
        .activated_abilities
        .push(ActivatedAbilityDefinition {
            effects: vec![Effect::gain_life(1)],
            ..Default::default()
        });
    s.game_mut().scenario_refresh_priority().unwrap();

    // 1) Cast without gaining life: trigger STILL goes on stack, resolves doing nothing.
    let favor1 = move_to_hand(&mut s, "Lumaret's Favor");
    cast_card(&mut s, favor1);
    assert!(s.choose_target(Target::Permanent(bear)));
    assert_eq!(s.game().state.stack_objects.len(), 2); // spell + cast trigger
    settle(&mut s);
    assert_eq!(pt(&s, bear), (4, 6)); // only original +2/+4
    assert_eq!(pt(&s, ogre), (2, 2));

    // 2) Cast without gaining life yet, respond to cast trigger by gaining life,
    //    then retarget the copy to Gray Ogre!
    let favor2 = move_to_hand(&mut s, "Lumaret's Favor");
    cast_card(&mut s, favor2);
    assert!(s.choose_target(Target::Permanent(bear)));
    assert_eq!(s.game().state.stack_objects.len(), 2);
    // Respond to the Infusion cast trigger by gaining 1 life!
    activate(&mut s, bear, 0);
    resolve_top(&mut s); // gain 1 life
    s.assert_life(0, 21);
    resolve_top(&mut s); // cast trigger sees life gained -> copies Lumaret's Favor and prompts retarget!
    assert!(s.choose_target(Target::Permanent(ogre)));
    settle(&mut s);
    assert_eq!(pt(&s, bear), (6, 10)); // +2/+4 from favor1 + +2/+4 from favor2
    assert_eq!(pt(&s, ogre), (4, 6)); // +2/+4 from copy!

    // 3) Counter original spell while trigger is on stack: copy STILL resolves via LKI!
    let favor3 = move_to_hand(&mut s, "Lumaret's Favor");
    let cs = move_from_library(&mut s, 1, "Counterspell", ZoneType::Hand);
    cast_card(&mut s, favor3);
    assert!(s.choose_target(Target::Permanent(ogre)));
    s.pass_priority();
    cast_card(&mut s, cs); // Counterspell auto-targets sole spell favor3 under skip_trivial
    resolve_top(&mut s); // Counterspell counters original favor3
    resolve_top(&mut s); // Cast trigger still copies favor3 from departed-spell LKI!
                         // Keep same target (ogre) by declining retarget.
    crate::support::play::choose(&mut s, |a| matches!(a, Action::Decline { .. }));
    settle(&mut s);
    assert_eq!(pt(&s, ogre), (6, 10)); // +2/+4 from copy despite original countered!

    // 4) Ruling #1: if target becomes illegal and no other legal target exists, copy keeps
    //    the illegal target and fizzles cleanly.
    let mut illegal_s =
        response_priority_setup(&["Lumaret's Favor", "Runeclaw Bear", "Hero's Downfall"]);
    let sole = illegal_s.force_permanent_on_battlefield(0, "Runeclaw Bear");
    let sole_obj = card_of(&illegal_s, sole);
    illegal_s.game_mut().state[sole_obj]
        .activated_abilities
        .push(ActivatedAbilityDefinition {
            effects: vec![Effect::gain_life(1)],
            ..Default::default()
        });
    illegal_s.game_mut().scenario_refresh_priority().unwrap();
    activate(&mut illegal_s, sole, 0);
    settle(&mut illegal_s);
    let favor4 = move_to_hand(&mut illegal_s, "Lumaret's Favor");
    let kill = move_from_library(&mut illegal_s, 1, "Hero's Downfall", ZoneType::Hand);
    cast_card(&mut illegal_s, favor4); // sole creature auto-targeted
    illegal_s.pass_priority();
    cast_card(&mut illegal_s, kill); // sole creature auto-targeted
    settle(&mut illegal_s); // kill destroys sole, then trigger creates copy with illegal target, both fizzle cleanly
    assert!(illegal_s.game().state.stack_objects.is_empty());
    assert!(illegal_s
        .battlefield_permanents_named(0, "Runeclaw Bear")
        .is_empty());
}

#[test]
fn infusion_moseo_vein_s_new_dean_scenarios() {
    use crate::support::{
        game::{move_card, move_to_hand},
        inspect::keywords,
        play::{activate, spend_colorless},
    };
    use managym::state::{ability::Effect, card::ActivatedAbilityDefinition};

    // XMage MoseoVeinsNewDeanTest:
    // 1) ETB creates 1/1 B/G Pest with attack-gain-1-life trigger.
    // 2) test_NoTrigger (ruling #2): intervening-if does NOT trigger at end step if no life gained.
    // 3) test_Gain5_NoValidTarget: triggers with up-to-1 target, resolves cleanly with 0 targets.
    // 4) test_Gain5_ValidTarget + ruling #1 ({X} card has MV=0 in graveyard): returns eligible creature
    //    (MV <= life gained) and excludes higher-MV creatures.
    let mut s = five_color_setup(&[
        "Moseo, Vein's New Dean",
        "Runeclaw Bear",
        "Serra Angel",
        "Wildwood Scourge",
    ]);

    // ETB creates SOS Pest token.
    let moseo_card = move_to_hand(&mut s, "Moseo, Vein's New Dean");
    cast_card(&mut s, moseo_card);
    spend_colorless(&mut s);
    settle(&mut s);
    let moseo = s.battlefield_permanents_named(0, "Moseo, Vein's New Dean")[0];
    assert!(keywords(&s, moseo).has(Keyword::Flying));
    let pests = s.battlefield_permanents_named(0, "Pest Token");
    assert_eq!(pests.len(), 1);
    assert_eq!(pt(&s, pests[0]), (1, 1));

    // Put Runeclaw Bear (MV 2), Serra Angel (MV 5), and Wildwood Scourge ({X}{G}, MV 1) in graveyard.
    let bear_card = move_from_library(&mut s, 0, "Runeclaw Bear", ZoneType::Graveyard);
    let angel_card = move_from_library(&mut s, 0, "Serra Angel", ZoneType::Graveyard);
    let hydra_card = move_from_library(&mut s, 0, "Wildwood Scourge", ZoneType::Graveyard);

    // Give Moseo a {0}: Gain 1 life helper for deterministic life gain amounts.
    let moseo_obj = card_of(&s, moseo);
    s.game_mut().state[moseo_obj]
        .activated_abilities
        .push(ActivatedAbilityDefinition {
            effects: vec![Effect::gain_life(1)],
            ..Default::default()
        });

    // test_NoTrigger: advance to end step without gaining life -> nothing triggers, graveyard unchanged.
    s.advance_to_active_step(0, StepKind::End);
    assert!(s.game().state.stack_objects.is_empty());
    assert_eq!(s.zone_size(0, ZoneType::Graveyard), 3);

    // Next turn of player 0: gain 1 life -> only Wildwood Scourge (MV 1, since X=0) is legal!
    s.advance_to_active_step(1, StepKind::Main);
    s.advance_to_active_step(0, StepKind::Main);
    activate(&mut s, moseo, 0);
    settle(&mut s);
    s.assert_life(0, 21);
    s.advance_to_active_step(0, StepKind::End);
    // Bear (MV 2) and Angel (MV 5) cannot be targeted; Wildwood Scourge (MV 1) IS a legal target!
    assert!(!s.choose_target(Target::GraveyardCard(bear_card)));
    assert!(!s.choose_target(Target::GraveyardCard(angel_card)));
    assert!(s.choose_target(Target::GraveyardCard(hydra_card)));
    settle(&mut s);
    // Wildwood Scourge entered (and died to 0/0 SBA).
    // Next turn: gain 2 life and return Runeclaw Bear (MV 2) to battlefield!
    s.advance_to_active_step(1, StepKind::Main);
    s.advance_to_active_step(0, StepKind::Main);
    activate(&mut s, moseo, 0);
    settle(&mut s);
    activate(&mut s, moseo, 0);
    settle(&mut s);
    s.assert_life(0, 23);
    s.advance_to_active_step(0, StepKind::End);
    // With 2 life gained: Bear (MV 2) is legal, Angel (MV 5) is NOT legal.
    assert!(!s.choose_target(Target::GraveyardCard(angel_card)));
    assert!(s.choose_target(Target::GraveyardCard(bear_card)));
    settle(&mut s);
    assert_eq!(s.battlefield_permanents_named(0, "Runeclaw Bear").len(), 1);

    // test_Gain_NoValidTarget: remove Wildwood Scourge from graveyard so ONLY Serra Angel (MV 5) remains.
    s.advance_to_active_step(1, StepKind::Main);
    s.advance_to_active_step(0, StepKind::Main);
    let gy_hydra = s
        .game()
        .state
        .zones
        .zone_objects(ZoneType::Graveyard, PlayerId(0))
        .iter()
        .copied()
        .find(|&obj| s.game().state[obj].name == "Wildwood Scourge")
        .unwrap();
    move_card(&mut s, gy_hydra, ZoneType::Exile);
    activate(&mut s, moseo, 0);
    settle(&mut s);
    s.advance_to_active_step(0, StepKind::End);
    // Trigger fires with 0 legal targets -> resolves cleanly (up to one) without returning Angel.
    settle(&mut s);
    assert_eq!(s.battlefield_permanents_named(0, "Serra Angel").len(), 0);
}

#[test]
fn infusion_statics_cache_invalidation_and_tenured_concocter_targeting() {
    use crate::support::{
        game::move_to_hand,
        inspect::keywords,
        play::{activate, resolve_top},
    };
    use managym::state::{ability::Effect, card::ActivatedAbilityDefinition};

    let mut s = response_priority_setup(&[
        "Tenured Concocter",
        "Thornfist Striker",
        "Ulna Alley Shopkeep",
        "Runeclaw Bear",
        "Lightning Bolt",
        "Counterspell",
    ]);
    let concocter = s.force_permanent_on_battlefield(0, "Tenured Concocter");
    let striker = s.force_permanent_on_battlefield(0, "Thornfist Striker");
    let shopkeep = s.force_permanent_on_battlefield(0, "Ulna Alley Shopkeep");
    let bear = s.force_permanent_on_battlefield(0, "Runeclaw Bear");

    let concocter_obj = card_of(&s, concocter);
    s.game_mut().state[concocter_obj]
        .activated_abilities
        .push(ActivatedAbilityDefinition {
            effects: vec![Effect::gain_life(1)],
            ..Default::default()
        });
    s.game_mut().scenario_refresh_priority().unwrap();

    // Before gaining life: base stats and keywords only.
    assert_eq!(pt(&s, concocter), (4, 5));
    assert!(keywords(&s, concocter).has(Keyword::Vigilance));
    assert!(!keywords(&s, concocter).has(Keyword::Trample));
    assert_eq!(pt(&s, striker), (3, 3));
    assert!(!keywords(&s, striker).has(Keyword::Trample));
    assert_eq!(pt(&s, shopkeep), (2, 3));
    assert!(keywords(&s, shopkeep).has(Keyword::Menace));
    assert_eq!(pt(&s, bear), (2, 2));
    assert!(!keywords(&s, bear).has(Keyword::Trample));

    // Gain 1 life -> layer cache invalidates immediately via TurnCount::LifeGained!
    activate(&mut s, concocter, 0);
    settle(&mut s);
    assert_eq!(pt(&s, concocter), (7, 5)); // 4/5 + 2/0 (own) + 1/0 (Thornfist)
    assert!(keywords(&s, concocter).has(Keyword::Trample));
    assert_eq!(pt(&s, striker), (4, 3)); // 3/3 + 1/0
    assert!(keywords(&s, striker).has(Keyword::Trample));
    assert_eq!(pt(&s, shopkeep), (5, 3)); // 2/3 + 2/0 (own) + 1/0 (Thornfist)
    assert!(keywords(&s, shopkeep).has(Keyword::Trample));
    assert_eq!(pt(&s, bear), (3, 2)); // 2/2 + 1/0
    assert!(keywords(&s, bear).has(Keyword::Trample));

    // Tenured Concocter ruling #1: opponent targets it -> draw trigger resolves BEFORE spell
    // and even if the spell is countered!
    let hand_before = s.zone_size(0, ZoneType::Hand);
    let bolt = move_from_library(&mut s, 1, "Lightning Bolt", ZoneType::Hand);
    let cs = move_to_hand(&mut s, "Counterspell");
    s.pass_priority();
    cast_card(&mut s, bolt);
    assert!(s.choose_target(Target::Permanent(concocter)));
    // Player 0 counters Bolt while draw trigger is on stack (sole spell -> auto-targeted).
    s.pass_priority();
    cast_card(&mut s, cs);
    resolve_top(&mut s); // Counterspell counters Bolt
    resolve_top(&mut s); // Tenured Concocter trigger resolves -> choose to draw!
    s.step_action(0); // Choose option 0: draw a card
    assert_eq!(s.zone_size(0, ZoneType::Hand), hand_before + 1);

    // Tenured Concocter ruling #2: a spell targeting it TWICE triggers only ONCE.
    let double_target_spell = move_from_library(&mut s, 1, "Lightning Bolt", ZoneType::Hand);
    {
        let card = &mut s.game_mut().state[double_target_spell];
        let declared = managym::state::ability::Effect::declare_target(
            managym::state::ability::TargetRequirement::one(
                managym::state::ability::TargetSpec::creature(),
            ),
        );
        card.spell_effects
            .effects_mut()
            .unwrap()
            .splice(0..0, [declared.clone(), declared]);
    }
    let hand_before_double = s.zone_size(0, ZoneType::Hand);
    s.pass_priority();
    cast_card(&mut s, double_target_spell);
    assert!(s.choose_target(Target::Permanent(concocter)));
    assert!(s.choose_target(Target::Permanent(concocter)));
    // Stack has 1 spell + ONLY 1 Tenured Concocter trigger (not 2!).
    assert_eq!(s.game().state.stack_objects.len(), 2);
    resolve_top(&mut s);
    s.step_action(0); // draw 1
    settle(&mut s);
    assert_eq!(s.zone_size(0, ZoneType::Hand), hand_before_double + 1);

    // Next turn: life gain resets, all Infusion statics turn off cleanly.
    s.advance_to_active_step(1, StepKind::Main);
    assert_eq!(pt(&s, concocter), (4, 5));
    assert!(!keywords(&s, concocter).has(Keyword::Trample));
    assert_eq!(pt(&s, striker), (3, 3));
    assert_eq!(pt(&s, shopkeep), (2, 3));
    assert_eq!(pt(&s, bear), (2, 2));
}

#[test]
fn infusion_non_intervening_if_triggers_and_ward_discard() {
    use crate::support::{
        game::move_to_hand,
        inspect::{counters, keywords},
        play::{activate, choose, resolve_top},
    };
    use managym::state::{ability::Effect, card::ActivatedAbilityDefinition};

    // Old-Growth Educator, Poisoner's Apprentice, and Tragedy Feaster all have non-intervening-if
    // Infusion triggers: they always trigger and check life gain on resolution!
    let mut s = response_priority_setup(&[
        "Old-Growth Educator",
        "Poisoner's Apprentice",
        "Tragedy Feaster",
        "Serra Angel",
        "Runeclaw Bear",
        "Hero's Downfall",
    ]);
    let _opp_angel = s.force_permanent_on_battlefield(1, "Serra Angel");
    let helper = s.force_permanent_on_battlefield(0, "Runeclaw Bear");
    let helper_obj = card_of(&s, helper);
    s.game_mut().state[helper_obj]
        .activated_abilities
        .push(ActivatedAbilityDefinition {
            effects: vec![Effect::gain_life(1)],
            ..Default::default()
        });
    s.game_mut().scenario_refresh_priority().unwrap();

    // 1) Old-Growth Educator enters with NO life gained -> trigger still fires;
    //    if no life gained by resolution -> stays 4/4 (0 counters).
    let edu1 = move_to_hand(&mut s, "Old-Growth Educator");
    cast_card(&mut s, edu1);
    resolve_top(&mut s); // Educator enters -> trigger goes on stack!
    assert_eq!(s.game().state.stack_objects.len(), 1);
    settle(&mut s);
    let edus = s.battlefield_permanents_named(0, "Old-Growth Educator");
    assert_eq!(edus.len(), 1);
    assert_eq!(counters(&s, edus[0]), 0);
    assert_eq!(pt(&s, edus[0]), (4, 4));
    assert!(keywords(&s, edus[0]).has(Keyword::Reach));
    assert!(keywords(&s, edus[0]).has(Keyword::Vigilance));

    // 2) Poisoner's Apprentice enters with NO life gained -> trigger still fires and targets opp_angel
    //    (sole opponent creature -> auto-targeted under skip_trivial);
    //    respond by gaining life -> opp_angel gets -4/-4 and dies!
    let app = move_to_hand(&mut s, "Poisoner's Apprentice");
    cast_card(&mut s, app);
    resolve_top(&mut s); // Apprentice enters -> trigger targets opp_angel
    assert_eq!(s.game().state.stack_objects.len(), 1);
    // Gain life in response!
    activate(&mut s, helper, 0);
    settle(&mut s);
    assert!(s.battlefield_permanents_named(1, "Serra Angel").is_empty());

    // 3) Old-Growth Educator enters AFTER life gained -> gets two +1/+1 counters (6/6).
    let edu2 = move_to_hand(&mut s, "Old-Growth Educator");
    cast_card(&mut s, edu2);
    settle(&mut s);
    let edus2 = s.battlefield_permanents_named(0, "Old-Growth Educator");
    let new_edu = edus2.into_iter().find(|&id| id != edus[0]).unwrap();
    assert_eq!(counters(&s, new_edu), 2);
    assert_eq!(pt(&s, new_edu), (6, 6));

    // 4) Tragedy Feaster: Trample + Ward—Discard a card + non-intervening-if end step sacrifice.
    let feaster = s.force_permanent_on_battlefield(0, "Tragedy Feaster");
    assert!(keywords(&s, feaster).has(Keyword::Trample));
    // Ward—Discard a card: opponent targets Feaster with Hero's Downfall and declines to discard -> countered!
    let downfall = move_from_library(&mut s, 1, "Hero's Downfall", ZoneType::Hand);
    let _opp_card = move_from_library(&mut s, 1, "Runeclaw Bear", ZoneType::Hand);
    s.pass_priority();
    cast_card(&mut s, downfall);
    assert!(s.choose_target(Target::Permanent(feaster)));
    // Resolve Ward trigger -> opponent declines to discard.
    resolve_top(&mut s);
    choose(&mut s, |a| matches!(a, Action::Decline { .. }));
    settle(&mut s);
    assert_eq!(
        s.battlefield_permanents_named(0, "Tragedy Feaster").len(),
        1
    );

    // End step (already gained life this turn): trigger fires, checks at resolution, no sacrifice!
    let perms_before = s.zone_size(0, ZoneType::Battlefield);
    s.advance_to_active_step(0, StepKind::End);
    assert_eq!(s.game().state.stack_objects.len(), 1);
    settle(&mut s);
    assert_eq!(s.zone_size(0, ZoneType::Battlefield), perms_before);

    // Next turn of player 0 (NO life gained yet): end step trigger fires;
    // respond by gaining life -> NO sacrifice!
    s.advance_to_active_step(1, StepKind::Main);
    s.advance_to_active_step(0, StepKind::End);
    assert_eq!(s.game().state.stack_objects.len(), 1);
    activate(&mut s, helper, 0);
    settle(&mut s);
    assert_eq!(s.zone_size(0, ZoneType::Battlefield), perms_before);

    // Following turn of player 0 (NO life gained at all): end step trigger forces sacrificing a permanent!
    s.advance_to_active_step(1, StepKind::Main);
    s.advance_to_active_step(0, StepKind::End);
    resolve_top(&mut s);
    let helper_id = card_of(&s, helper);
    crate::support::play::select_card(&mut s, helper_id);
    settle(&mut s);
    assert_eq!(s.zone_size(0, ZoneType::Battlefield), perms_before - 1);
}

#[test]
fn infusion_spells_efflorescence_follow_foolish_fate_withering_curse() {
    use crate::support::{
        game::{move_to_hand, pin_top},
        inspect::{counters, keywords},
        play::{activate, resolve_top, select_card},
    };
    use managym::state::{ability::Effect, card::ActivatedAbilityDefinition};

    // 1) Efflorescence: without life gain -> +2/+2 counters only; with life gain -> also trample & indestructible.
    let mut s = response_priority_setup(&[
        "Efflorescence",
        "Follow the Lumarets",
        "Foolish Fate",
        "Withering Curse",
        "Runeclaw Bear",
        "Hill Giant",
        "Hero's Downfall",
        "Forest",
        "Lightning Bolt",
    ]);
    let bear = s.force_permanent_on_battlefield(0, "Runeclaw Bear");
    let bear_obj = card_of(&s, bear);
    s.game_mut().state[bear_obj]
        .activated_abilities
        .push(ActivatedAbilityDefinition {
            effects: vec![Effect::gain_life(1)],
            ..Default::default()
        });
    s.game_mut().scenario_refresh_priority().unwrap();

    let eff1 = move_to_hand(&mut s, "Efflorescence");
    cast_card(&mut s, eff1); // sole creature bear auto-targeted under skip_trivial
    settle(&mut s);
    assert_eq!(counters(&s, bear), 2);
    assert!(!keywords(&s, bear).has(Keyword::Trample));
    assert!(!keywords(&s, bear).has(Keyword::Indestructible));

    // 2) Foolish Fate without life gain: destroys opponent's creature, no life loss.
    let opp_bear = s.force_permanent_on_battlefield(1, "Runeclaw Bear");
    let fate1 = move_to_hand(&mut s, "Foolish Fate");
    cast_card(&mut s, fate1);
    assert!(s.choose_target(Target::Permanent(opp_bear)));
    settle(&mut s);
    assert!(s
        .battlefield_permanents_named(1, "Runeclaw Bear")
        .is_empty());
    s.assert_life(1, 20);

    // 3) Follow the Lumarets without life gain: looks at top 4, takes at most 1 creature/land (revealed!).
    let top4 = pin_top(
        &mut s,
        &["Forest", "Runeclaw Bear", "Hill Giant", "Lightning Bolt"],
    );
    let lib_forest = top4[0];
    let forest_def = s.game().state[lib_forest].definition_id;
    let follow1 = move_to_hand(&mut s, "Follow the Lumarets");
    cast_card(&mut s, follow1);
    resolve_top(&mut s);
    // Max 1 without life gain: selecting lib_forest finishes immediately!
    select_card(&mut s, lib_forest);
    settle(&mut s);
    assert_eq!(zone_of(&s, lib_forest), Some(ZoneType::Hand));
    // Revealed card is recorded in player 0's known_hand (visible to opponent)!
    assert!(
        s.game().state.players[0]
            .known_hand
            .get(&forest_def)
            .copied()
            .unwrap_or(0)
            >= 1
    );

    // 4) Withering Curse without life gain: -2/-2 kills 2/2, leaves 3/3 Hill Giant at 1/1.
    let opp_giant = s.force_permanent_on_battlefield(1, "Hill Giant");
    let _opp_bear2 = s.force_permanent_on_battlefield(1, "Runeclaw Bear");
    let curse1 = move_to_hand(&mut s, "Withering Curse");
    cast_card(&mut s, curse1);
    settle(&mut s);
    assert!(s
        .battlefield_permanents_named(1, "Runeclaw Bear")
        .is_empty());
    assert_eq!(pt(&s, opp_giant), (1, 1));

    // --- Now gain life (activate Infusion!) ---
    s.set_player_mana_pool(0, "20WWWWUUUUBBBBRRRRGGGG");
    activate(&mut s, bear, 0);
    settle(&mut s);

    // 5) Efflorescence WITH life gain: +2/+2 counters AND trample + indestructible until EOT.
    let eff2 = move_to_hand(&mut s, "Efflorescence");
    cast_card(&mut s, eff2);
    assert!(s.choose_target(Target::Permanent(bear)));
    settle(&mut s);
    assert_eq!(counters(&s, bear), 4);
    assert!(keywords(&s, bear).has(Keyword::Trample));
    assert!(keywords(&s, bear).has(Keyword::Indestructible));

    // 6) Foolish Fate WITH life gain: destroys target AND target's controller loses 3 life (LKI!).
    let opp_bear3 = s.force_permanent_on_battlefield(1, "Runeclaw Bear");
    let fate2 = move_to_hand(&mut s, "Foolish Fate");
    cast_card(&mut s, fate2);
    assert!(s.choose_target(Target::Permanent(opp_bear3)));
    settle(&mut s);
    assert!(s
        .battlefield_permanents_named(1, "Runeclaw Bear")
        .is_empty());
    s.assert_life(1, 17);

    // 7) Foolish Fate ruling #1: illegal target at resolution -> fizzles, NO life loss!
    let opp_bear4 = s.force_permanent_on_battlefield(1, "Runeclaw Bear");
    let fate3 = move_to_hand(&mut s, "Foolish Fate");
    let downfall = move_from_library(&mut s, 1, "Hero's Downfall", ZoneType::Hand);
    cast_card(&mut s, fate3);
    assert!(s.choose_target(Target::Permanent(opp_bear4)));
    s.pass_priority();
    cast_card(&mut s, downfall);
    assert!(s.choose_target(Target::Permanent(opp_bear4)));
    settle(&mut s);
    s.assert_life(1, 17); // unchanged!

    // 8) Follow the Lumarets WITH life gain: may reveal and take TWO creature/land cards!
    let top4_b = pin_top(
        &mut s,
        &["Forest", "Runeclaw Bear", "Hill Giant", "Lightning Bolt"],
    );
    let f2_forest = top4_b[0];
    let f2_bear = top4_b[1];
    let bear_def = s.game().state[f2_bear].definition_id;
    let follow2 = move_to_hand(&mut s, "Follow the Lumarets");
    cast_card(&mut s, follow2);
    resolve_top(&mut s);
    select_card(&mut s, f2_forest);
    select_card(&mut s, f2_bear);
    settle(&mut s);
    assert_eq!(zone_of(&s, f2_forest), Some(ZoneType::Hand));
    assert_eq!(zone_of(&s, f2_bear), Some(ZoneType::Hand));
    assert!(
        s.game().state.players[0]
            .known_hand
            .get(&bear_def)
            .copied()
            .unwrap_or(0)
            >= 1
    );

    // 9) Withering Curse WITH life gain: destroys all creatures instead of -2/-2
    //    (kills 3/3 opp_giant, leaves indestructible bear alive at full toughness!).
    let curse2 = move_to_hand(&mut s, "Withering Curse");
    cast_card(&mut s, curse2);
    settle(&mut s);
    assert!(s.battlefield_permanents_named(1, "Hill Giant").is_empty());
    // bear has indestructible from Efflorescence -> survives destroy without getting -2/-2!
    assert_eq!(s.battlefield_permanents_named(0, "Runeclaw Bear").len(), 1);
    assert_eq!(pt(&s, bear), (4, 4)); // 2/2 + 4 counters - 2/2 from earlier curse1!
}

#[test]
fn repartee_triggers_only_when_spell_targets_a_creature() {
    use crate::support::{
        game::move_to_hand,
        inspect::{counters_of, keywords},
    };
    use managym::state::permanent::CounterKind;

    let mut s = response_priority_setup(&[
        "Stirring Hopesinger",
        "Lecturing Scornmage",
        "Melancholic Poet",
        "Inkshape Demonstrator",
        "Runeclaw Bear",
        "Lightning Bolt",
    ]);
    let hope = s.force_permanent_on_battlefield(0, "Stirring Hopesinger");
    let scorn = s.force_permanent_on_battlefield(0, "Lecturing Scornmage");
    let _poet = s.force_permanent_on_battlefield(0, "Melancholic Poet");
    let demo = s.force_permanent_on_battlefield(0, "Inkshape Demonstrator");
    let bear = s.force_permanent_on_battlefield(1, "Runeclaw Bear");

    // A spell aimed at a player is not Repartee.
    let bolt = move_to_hand(&mut s, "Lightning Bolt");
    cast_card(&mut s, bolt);
    assert!(s.choose_target(Target::Player(PlayerId(1))));
    assert_eq!(s.game().state.stack_objects.len(), 1);
    settle(&mut s);
    assert_eq!(counters_of(&s, scorn, CounterKind::PlusOnePlusOne), 0);

    // A spell aimed at any creature, even an opponent's, is.
    let bolt = move_to_hand(&mut s, "Lightning Bolt");
    cast_card(&mut s, bolt);
    assert!(s.choose_target(Target::Permanent(bear)));
    settle(&mut s);
    // Hopesinger and Scornmage each end with one counter, Hopesinger's hits both.
    assert_eq!(counters_of(&s, scorn, CounterKind::PlusOnePlusOne), 2);
    assert_eq!(counters_of(&s, hope, CounterKind::PlusOnePlusOne), 1);
    assert_eq!(pt(&s, demo), (5, 5)); // Hopesinger counter plus its own +1/+0
    s.assert_life(0, 21);
    s.assert_life(1, 20 - 3 - 1);
    assert!(keywords(&s, demo).has(Keyword::Lifelink));
}

/// 603.2 / 707.10: Repartee triggers on cast only, resolves above its spell and
/// does not look at the targets again.
#[test]
fn repartee_resolves_above_its_spell_and_ignores_later_target_changes() {
    use crate::support::{game::move_to_hand, inspect::counters_of, play::resolve_top};
    use managym::state::permanent::CounterKind;

    let mut s =
        response_priority_setup(&["Lecturing Scornmage", "Runeclaw Bear", "Lightning Bolt"]);
    let scorn = s.force_permanent_on_battlefield(0, "Lecturing Scornmage");
    let bear = s.force_permanent_on_battlefield(1, "Runeclaw Bear");
    s.set_player_mana_pool(0, "RR");

    // The trigger sits above Lightning Bolt and resolves first.
    let bolt = move_to_hand(&mut s, "Lightning Bolt");
    cast_card(&mut s, bolt);
    assert!(s.choose_target(Target::Permanent(bear)));
    assert_eq!(s.game().state.stack_objects.len(), 2);
    resolve_top(&mut s);
    assert_eq!(counters_of(&s, scorn, CounterKind::PlusOnePlusOne), 1);
    assert_eq!(s.game().state.stack_objects.len(), 1);

    // A second Bolt kills the first one's target before it resolves; the
    // second cast still triggers Repartee, and both triggers already resolved.
    let bolt2 = move_to_hand(&mut s, "Lightning Bolt");
    cast_card(&mut s, bolt2);
    assert!(s.choose_target(Target::Permanent(bear)));
    resolve_top(&mut s);
    assert_eq!(counters_of(&s, scorn, CounterKind::PlusOnePlusOne), 2);
    settle(&mut s);
    assert!(s
        .battlefield_permanents_named(1, "Runeclaw Bear")
        .is_empty());
    assert_eq!(counters_of(&s, scorn, CounterKind::PlusOnePlusOne), 2);
}

/// The trigger is independent of its spell: countering the spell and removing
/// its creature target before the trigger resolves does not stop it.
#[test]
fn repartee_resolves_after_its_spell_is_countered_and_its_target_dies() {
    use crate::support::{
        game::{force_new_card_in_hand, move_to_hand},
        inspect::counters_of,
        play::pass_until,
    };
    use managym::{agent::action::ActionSpaceKind, state::permanent::CounterKind};

    let mut s = response_priority_setup(&[
        "Lecturing Scornmage",
        "Runeclaw Bear",
        "Lightning Bolt",
        "Counterspell",
    ]);
    let scorn = s.force_permanent_on_battlefield(0, "Lecturing Scornmage");
    let bear = s.force_permanent_on_battlefield(1, "Runeclaw Bear");
    s.set_player_mana_pool(0, "R");
    let bolt = move_to_hand(&mut s, "Lightning Bolt");
    cast_card(&mut s, bolt);
    assert!(s.choose_target(Target::Permanent(bear)));
    assert_eq!(
        s.game().state.stack_objects.len(),
        2,
        "Bolt and the trigger"
    );

    let counter = force_new_card_in_hand(&mut s, 1, "Counterspell");
    let kill = force_new_card_in_hand(&mut s, 1, "Lightning Bolt");
    s.set_player_mana_pool(1, "UURR");
    pass_until(&mut s, ActionSpaceKind::Priority);
    s.pass_priority();
    cast_card(&mut s, counter);
    cast_card(&mut s, kill);
    assert!(s.choose_target(Target::Permanent(bear)));
    assert_eq!(s.game().state.stack_objects.len(), 4);
    settle(&mut s);
    assert!(s
        .battlefield_permanents_named(1, "Runeclaw Bear")
        .is_empty());
    assert_eq!(s.game().state.stack_objects.len(), 0);
    assert_eq!(counters_of(&s, scorn, CounterKind::PlusOnePlusOne), 1);
    s.assert_life(1, 20);
}

#[test]
fn repartee_triggers_once_for_two_creature_targets_and_not_for_a_stack_copy() {
    use crate::support::{game::move_to_hand, inspect::counters_of, play::resolve_top};
    use managym::state::permanent::CounterKind;

    let mut s = response_priority_setup(&[
        "Lecturing Scornmage",
        "Runeclaw Bear",
        "Gray Ogre",
        "Arc Trail",
        "Fork",
    ]);
    let scorn = s.force_permanent_on_battlefield(0, "Lecturing Scornmage");
    let bear = s.force_permanent_on_battlefield(1, "Runeclaw Bear");
    let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
    s.set_player_mana_pool(0, "RRR");

    let trail = move_to_hand(&mut s, "Arc Trail");
    cast_card(&mut s, trail);
    assert!(s.choose_target(Target::Permanent(ogre)));
    assert!(s.choose_target(Target::Permanent(bear)));
    resolve_top(&mut s);
    assert_eq!(counters_of(&s, scorn, CounterKind::PlusOnePlusOne), 1);

    // Fork copies Arc Trail; the copy is not cast and Fork targets no creature.
    let fork = move_to_hand(&mut s, "Fork");
    cast_card(&mut s, fork);
    // Arc Trail is Fork's only legal target, so it is chosen on cast.
    assert_eq!(s.game().state.stack_objects.len(), 2);
    while s.action_space().kind != managym::agent::action::ActionSpaceKind::ChooseTarget {
        s.pass_priority();
    }
    assert!(s.choose_target(Target::Permanent(bear)));
    assert!(s.choose_target(Target::Permanent(ogre)));
    assert_eq!(counters_of(&s, scorn, CounterKind::PlusOnePlusOne), 1);
    settle(&mut s);
    assert_eq!(counters_of(&s, scorn, CounterKind::PlusOnePlusOne), 1);
}

#[test]
fn scolding_administrator_death_puts_its_counters_on_a_chosen_creature() {
    use crate::support::{game::move_from_library, inspect::counters_of, play::spend_colorless};
    use managym::state::permanent::CounterKind;

    let mut s =
        response_priority_setup(&["Scolding Administrator", "Hero's Downfall", "Gray Ogre"]);
    let adm = s.force_permanent_on_battlefield(0, "Scolding Administrator");
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    s.game_mut().state.permanents[adm]
        .as_mut()
        .unwrap()
        .change_counters(CounterKind::PlusOnePlusOne, 2);
    s.game_mut().state.permanents[adm]
        .as_mut()
        .unwrap()
        .change_counters(CounterKind::Fire, 3);
    s.game_mut().scenario_refresh_priority().unwrap();
    s.pass_priority();
    let downfall = move_from_library(&mut s, 1, "Hero's Downfall", ZoneType::Hand);
    cast_card(&mut s, downfall);
    assert!(s.choose_target(Target::Permanent(adm)));
    spend_colorless(&mut s);
    // Resolve Downfall; the death trigger then asks for its up-to-one target.
    s.pass_priority();
    s.pass_priority();
    assert!(s.choose_target(Target::Permanent(ogre)));
    settle(&mut s);
    assert_eq!(counters_of(&s, ogre, CounterKind::PlusOnePlusOne), 2);
    assert_eq!(
        counters_of(&s, ogre, CounterKind::Fire),
        3,
        "every kind moves"
    );
}

/// Counters annihilate before the death trigger, but it uses last-known
/// information: every kind it had, in the amounts it had.
#[test]
fn scolding_administrator_killed_by_minus_counters_copies_both_kinds_from_lki() {
    use crate::support::{game::set_counters, inspect::counters_of};
    use managym::state::permanent::CounterKind;

    let mut s = response_priority_setup(&["Scolding Administrator", "Hill Giant"]);
    let adm = s.force_permanent_on_battlefield(0, "Scolding Administrator");
    let giant = s.force_permanent_on_battlefield(0, "Hill Giant");
    set_counters(&mut s, adm, CounterKind::PlusOnePlusOne, 1);
    set_counters(&mut s, adm, CounterKind::MinusOneMinusOne, 3);
    s.game_mut().scenario_refresh_priority().unwrap();
    s.pass_priority();
    // Toughness 2 + 1 - 3 is 0: it dies and asks for its up-to-one target.
    assert!(s.choose_target(Target::Permanent(giant)));
    settle(&mut s);
    assert!(s
        .battlefield_permanents_named(0, "Scolding Administrator")
        .is_empty());
    // Hill Giant received one +1/+1 and three -1/-1 counters, which cancel to net -2.
    assert_eq!(counters_of(&s, giant, CounterKind::PlusOnePlusOne), 0);
    assert_eq!(counters_of(&s, giant, CounterKind::MinusOneMinusOne), 2);
    assert_eq!(pt(&s, giant), (1, 1));
}

#[test]
fn inkling_mascot_gains_flying_when_its_controller_casts_a_creature_targeting_spell() {
    use crate::support::{game::move_to_hand, inspect::keywords};

    let mut s = response_priority_setup(&["Inkling Mascot", "Runeclaw Bear", "Lightning Bolt"]);
    let mascot = s.force_permanent_on_battlefield(0, "Inkling Mascot");
    let bear = s.force_permanent_on_battlefield(1, "Runeclaw Bear");
    assert!(!keywords(&s, mascot).has(Keyword::Flying));

    let bolt = move_to_hand(&mut s, "Lightning Bolt");
    cast_card(&mut s, bolt);
    assert!(s.choose_target(Target::Permanent(bear)));
    settle(&mut s);
    assert!(keywords(&s, mascot).has(Keyword::Flying));
}

#[test]
fn forum_necroscribe_repartee_returns_a_creature_card_from_the_graveyard() {
    use crate::support::{
        game::{move_to_hand, plant_in_graveyard},
        inspect::zone_of,
    };

    let mut s = response_priority_setup(&[
        "Forum Necroscribe",
        "Runeclaw Bear",
        "Lightning Bolt",
        "Gray Ogre",
    ]);
    s.force_permanent_on_battlefield(0, "Forum Necroscribe");
    let bear = s.force_permanent_on_battlefield(1, "Runeclaw Bear");
    let ogre = plant_in_graveyard(&mut s, 0, "Gray Ogre");

    let bolt = move_to_hand(&mut s, "Lightning Bolt");
    cast_card(&mut s, bolt);
    assert!(s.choose_target(Target::Permanent(bear)));
    settle(&mut s);
    assert_eq!(s.battlefield_permanents_named(0, "Gray Ogre").len(), 1);
    assert_ne!(zone_of(&s, ogre), Some(ZoneType::Graveyard));
}

#[test]
fn snooping_page_cannot_be_blocked_after_repartee() {
    use crate::support::game::move_to_hand;

    let mut s = response_priority_setup(&["Snooping Page", "Runeclaw Bear", "Lightning Bolt"]);
    let page = s.force_permanent_on_battlefield(0, "Snooping Page");
    let bear = s.force_permanent_on_battlefield(1, "Runeclaw Bear");
    assert!(!s.game().cant_be_blocked(page));

    let bolt = move_to_hand(&mut s, "Lightning Bolt");
    cast_card(&mut s, bolt);
    assert!(s.choose_target(Target::Permanent(bear)));
    settle(&mut s);
    assert!(s.game().cant_be_blocked(page));
}

#[test]
fn conciliators_duelist_repartee_exiles_a_creature_until_the_next_end_step() {
    use crate::support::game::move_to_hand;

    let mut s =
        response_priority_setup(&["Conciliator's Duelist", "Runeclaw Bear", "Lightning Bolt"]);
    s.force_permanent_on_battlefield(0, "Conciliator's Duelist");
    let bear = s.force_permanent_on_battlefield(1, "Runeclaw Bear");
    let bear_card = card_of(&s, bear);

    let bolt = move_to_hand(&mut s, "Lightning Bolt");
    cast_card(&mut s, bolt);
    assert!(s.choose_target(Target::Permanent(bear)));
    assert!(s.choose_target(Target::Permanent(bear)));
    settle(&mut s);
    assert_eq!(zone_of(&s, bear_card), Some(ZoneType::Exile));
    s.advance_to_active_step(0, StepKind::End);
    settle(&mut s);
    assert_eq!(s.battlefield_permanents_named(1, "Runeclaw Bear").len(), 1);
}

/// An exiled creature's Aura goes to the graveyard, its Equipment becomes
/// unattached, and the creature returns as a new object without counters.
#[test]
fn conciliators_duelist_exile_resets_attachments_counters_and_identity() {
    use crate::support::{
        game::{move_to_hand, set_counters},
        inspect::counters_of,
    };
    use managym::state::{game_object::AttachmentTarget, permanent::CounterKind};

    let mut s = response_priority_setup(&[
        "Conciliator's Duelist",
        "Runeclaw Bear",
        "Lightning Bolt",
        "Pacifism",
        "Trusty Boomerang",
    ]);
    s.force_permanent_on_battlefield(0, "Conciliator's Duelist");
    let bear = s.force_permanent_on_battlefield(1, "Runeclaw Bear");
    let bear_card = card_of(&s, bear);
    set_counters(&mut s, bear, CounterKind::PlusOnePlusOne, 2);
    let [aura, equipment] = ["Pacifism", "Trusty Boomerang"].map(|name| {
        let id = s.force_permanent_on_battlefield(1, name);
        s.game_mut().state.permanents[id]
            .as_mut()
            .unwrap()
            .attached_to = Some(AttachmentTarget::Permanent(bear_card));
        id
    });
    let aura_card = card_of(&s, aura);

    let bolt = move_to_hand(&mut s, "Lightning Bolt");
    cast_card(&mut s, bolt);
    assert!(s.choose_target(Target::Permanent(bear)));
    assert!(s.choose_target(Target::Permanent(bear)));
    settle(&mut s);
    assert_eq!(zone_of(&s, bear_card), Some(ZoneType::Exile));
    assert_eq!(zone_of(&s, aura_card), Some(ZoneType::Graveyard));
    assert_eq!(permanent(&s, equipment).attached_to, None);

    s.advance_to_active_step(0, StepKind::End);
    settle(&mut s);
    let returned = s.battlefield_permanents_named(1, "Runeclaw Bear");
    assert_eq!(returned.len(), 1);
    assert_eq!(counters_of(&s, returned[0], CounterKind::PlusOnePlusOne), 0);
    assert_ne!(
        card_of(&s, returned[0]),
        bear_card,
        "it returns as a new object"
    );
}

/// Striking Palette copies the next instant or sorcery even when it has no
/// targets to choose new ones for.
#[test]
fn striking_palette_copies_the_next_spell_without_targets() {
    use crate::support::game::force_new_card_in_hand;
    use managym::state::stack_object::StackObject;

    let mut s = five_color_setup(&["Pigment Wrangler", "Opt"]);
    enter_battlefield(&mut s, "Pigment Wrangler");
    let palette = only_exiled(&s, "Striking Palette");
    s.set_player_mana_pool(0, "RU");
    cast_card(&mut s, palette);
    settle(&mut s);
    assert_eq!(s.game().state.stack_objects.len(), 0);

    let opt = force_new_card_in_hand(&mut s, 0, "Opt");
    cast_card(&mut s, opt);
    let spells = s
        .game()
        .state
        .stack_objects
        .iter()
        .filter(|o| matches!(o, StackObject::Spell(_)))
        .count();
    assert_eq!(spells, 1, "the copy triggers before it joins the stack");
    while s
        .game()
        .state
        .stack_objects
        .iter()
        .any(|o| !matches!(o, StackObject::Spell(_)))
    {
        s.pass_priority();
    }
    let spells = s
        .game()
        .state
        .stack_objects
        .iter()
        .filter(|o| matches!(o, StackObject::Spell(_)))
        .count();
    assert_eq!(spells, 2, "the copy is added without any target choice");
}

#[test]
fn repartee_graduation_day_inkwright_and_debater_respond_to_a_creature_targeting_spell() {
    use crate::support::{game::move_to_hand, inspect::counters_of};
    use managym::{agent::action::ActionSpaceKind, state::permanent::CounterKind};

    let mut s = response_priority_setup(&[
        "Graduation Day",
        "Informed Inkwright",
        "Rehearsed Debater",
        "Runeclaw Bear",
        "Lightning Bolt",
    ]);
    s.force_permanent_on_battlefield(0, "Graduation Day");
    s.force_permanent_on_battlefield(0, "Informed Inkwright");
    let debater = s.force_permanent_on_battlefield(0, "Rehearsed Debater");
    let bear = s.force_permanent_on_battlefield(1, "Runeclaw Bear");

    let bolt = move_to_hand(&mut s, "Lightning Bolt");
    cast_card(&mut s, bolt);
    assert!(s.choose_target(Target::Permanent(bear)));
    // Graduation Day's counter target is chosen as its trigger goes on the stack.
    loop {
        match s.action_space().kind {
            ActionSpaceKind::ChooseTarget => assert!(s.choose_target(Target::Permanent(debater))),
            ActionSpaceKind::OrderTriggers => s.step_action(0),
            _ => break,
        }
    }
    settle(&mut s);
    assert_eq!(counters_of(&s, debater, CounterKind::PlusOnePlusOne), 1);
    assert_eq!(pt(&s, debater), (5, 5)); // counter plus Repartee's +1/+1
    assert_eq!(s.battlefield_permanents_named(0, "Inkling Token").len(), 1);
}

fn cast_moment_of_reckoning(s: &mut Scenario) {
    s.set_player_mana_pool(0, "3WWBB");
    let moment = move_from_library(s, 0, "Moment of Reckoning", ZoneType::Hand);
    cast_card(s, moment);
}

#[test]
fn moment_of_reckoning_can_choose_zero_modes_without_targets() {
    let mut s = five_color_setup(&["Moment of Reckoning"]);
    cast_moment_of_reckoning(&mut s);
    assert!(crate::support::inspect::top_spell(&s)
        .chosen_modes
        .is_empty());
    settle(&mut s);
    s.assert_zone_size(0, ZoneType::Graveyard, 1);
}

#[test]
fn moment_of_reckoning_repeated_modes_resolve_in_announced_order() {
    use crate::support::{
        inspect::{now, permanent_of, top_spell},
        play::{choose_mode, resolve_top},
    };
    use managym::{decision::Command, state::permanent::CounterKind};

    let mut s = five_color_setup(&[
        "Moment of Reckoning",
        "Scolding Administrator",
        "Gray Ogre",
        "Runeclaw Bear",
    ]);
    let admin = s.force_permanent_on_battlefield(0, "Scolding Administrator");
    let admin_card = card_of(&s, admin);
    crate::support::game::set_counters(&mut s, admin, CounterKind::PlusOnePlusOne, 1);
    let ogre = move_from_library(&mut s, 0, "Gray Ogre", ZoneType::Graveyard);
    let bear = move_from_library(&mut s, 0, "Runeclaw Bear", ZoneType::Graveyard);
    cast_moment_of_reckoning(&mut s);
    for mode in [0, 0, 1, 1] {
        choose_mode(&mut s, mode);
    }
    // CR 115.3 permits the same target in separate instances.
    assert!(s.choose_target(Target::Permanent(admin)));
    let frame = s.game().semantic_decision_frame().unwrap();
    assert_eq!(frame.offers.len(), 1);
    let command = Command {
        command_id: "destroy-again".into(),
        expected_revision: frame.revision,
        offer_id: frame.offers[0].id.0,
        object_preconditions: vec![],
    };
    s.assert_exact_restore(|s| {
        s.game_mut().execute_semantic_command(&command).unwrap();
    });
    for (first, second) in [(ogre, bear), (bear, ogre)] {
        let mut s = s.clone();
        assert!(s.choose_target(Target::GraveyardCard(first)));
        assert!(s.choose_target(Target::GraveyardCard(second)));
        assert_eq!(top_spell(&s).chosen_modes, [0, 0, 1, 1]);
        // Targeting the Administrator also triggers its repartee ability.
        assert_eq!(s.game().state.stack_objects.len(), 2);
        resolve_top(&mut s);
        assert_eq!(s.game().state.stack_objects.len(), 1);
        s.drain_events();
        resolve_top(&mut s);
        let moves: Vec<_> = s
            .drain_events()
            .into_iter()
            .filter_map(|event| match event {
                GameEvent::CardMoved {
                    object_id,
                    from: Some(ZoneType::Battlefield),
                    to: ZoneType::Graveyard,
                    ..
                }
                | GameEvent::CardMoved {
                    object_id,
                    from: Some(ZoneType::Graveyard),
                    to: ZoneType::Battlefield,
                    ..
                } => Some(object_id),
                _ => None,
            })
            .collect();
        assert_eq!(
            moves,
            [now(&s, admin_card), now(&s, first), now(&s, second)]
        );
        // The death trigger can target a creature returned by the later mode.
        let returned = permanent_of(&s, first).unwrap();
        assert!(s.choose_target(Target::Permanent(returned)));
        settle(&mut s);
    }
}

#[test]
fn moment_of_reckoning_checks_legality_per_instance() {
    use crate::support::{
        game::move_card,
        play::{choose, choose_mode},
    };
    use managym::flow::event::GameEvent;

    let mut s = five_color_setup(&["Moment of Reckoning", "Gray Ogre", "Runeclaw Bear"]);
    let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
    let bear = s.force_permanent_on_battlefield(1, "Runeclaw Bear");
    let first = card_of(&s, ogre);
    let second = card_of(&s, bear);
    cast_moment_of_reckoning(&mut s);
    choose_mode(&mut s, 0);
    choose_mode(&mut s, 0);
    choose(&mut s, |a| matches!(a, Action::Decline { .. }));
    assert!(s.choose_target(Target::Permanent(ogre)));
    assert!(s.choose_target(Target::Permanent(bear)));
    move_card(&mut s, first, ZoneType::Exile);
    let mut all_illegal = s.clone();
    move_card(&mut all_illegal, second, ZoneType::Exile);
    s.drain_events();
    all_illegal.drain_events();
    settle(&mut s);
    settle(&mut all_illegal);
    assert_eq!(zone_of(&s, first), Some(ZoneType::Exile));
    assert_eq!(zone_of(&s, second), Some(ZoneType::Graveyard));
    assert_eq!(zone_of(&all_illegal, second), Some(ZoneType::Exile));
    assert!(s
        .drain_events()
        .iter()
        .any(|e| matches!(e, GameEvent::SpellResolved { .. })));
    assert!(all_illegal
        .drain_events()
        .iter()
        .any(|e| matches!(e, GameEvent::SpellCountered { by: None, .. })));
}

#[test]
fn moment_of_reckoning_copy_keeps_repeated_modes_and_retargets_each() {
    use crate::support::{
        inspect::top_spell,
        play::{cast, choose, choose_mode, resolve_top},
    };

    let mut s = five_color_setup(&[
        "Moment of Reckoning",
        "Fork",
        "Gray Ogre",
        "Runeclaw Bear",
        "Serra Angel",
    ]);
    let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
    let bear = s.force_permanent_on_battlefield(1, "Runeclaw Bear");
    let angel = s.force_permanent_on_battlefield(1, "Serra Angel");
    cast_moment_of_reckoning(&mut s);
    choose_mode(&mut s, 0);
    choose_mode(&mut s, 0);
    choose(&mut s, |a| matches!(a, Action::Decline { .. }));
    for _ in 0..2 {
        assert!(s.choose_target(Target::Permanent(ogre)));
    }
    let original = s.game().state.stack_objects.last().unwrap().as_target();
    s.set_player_mana_pool(0, "RR");
    cast(&mut s, "Fork");
    assert!(s.choose_target(original));
    resolve_top(&mut s);
    for target in [bear, angel] {
        assert!(s.choose_target(Target::Permanent(target)));
    }
    assert_eq!(top_spell(&s).chosen_modes, [0, 0]);
    resolve_top(&mut s);
    assert!(s.game().permanent_object(bear).is_none());
    assert!(s.game().permanent_object(angel).is_none());
    assert!(s.game().permanent_object(ogre).is_some());
}

#[test]
fn geometers_arthropod_reads_stack_x_and_lki_when_countered() {
    use crate::support::{
        game::{move_to_hand, pin_library_top},
        inspect::{hand, library, offered_cards, stack_spell_card},
        play::{choose, resolve_top},
    };
    use managym::state::stack_object::StackObject;

    let mut s = response_priority_setup(&[
        "Geometer's Arthropod",
        "Fblthp, Knows the Way",
        "Counterspell",
        "Gray Ogre",
    ]);
    s.force_permanent_on_battlefield(0, "Geometer's Arthropod");
    let spell = move_to_hand(&mut s, "Fblthp, Knows the Way");
    let top = pin_library_top(&mut s, 0, &["Island", "Forest", "Plains", "Swamp"]);
    let private = s.game().state[top[1]].definition_id;
    cast_card(&mut s, spell);
    choose(&mut s, |action| {
        matches!(action, Action::ChooseMode { mode: 1, .. })
    });
    assert_eq!(s.game().state.stack_objects.len(), 2);

    // Model an effect changing X on the stack, not a different payment.
    let StackObject::Spell(spell) = &mut s.game_mut().state.stack_objects[0] else {
        panic!("expected the triggering spell")
    };
    assert_eq!(spell.x, 1);
    spell.x = 3;

    for countered in [false, true] {
        let mut branch = s.clone();
        if countered {
            let spell = stack_spell_card(&branch, "Fblthp, Knows the Way");
            branch.pass_priority();
            let counter = move_from_library(&mut branch, 1, "Counterspell", ZoneType::Hand);
            cast_card(&mut branch, counter);
            resolve_top(&mut branch);
            assert_eq!(branch.game().state.stack_objects.len(), 1);
            assert_eq!(branch.game().state.spell_lki[&spell].x, 3);
            let snapshot = branch.snapshot();
            branch.restore(&snapshot);
        }
        resolve_top(&mut branch);
        let mut offered = offered_cards(&branch);
        offered.sort();
        let mut expected = top[..3].to_vec();
        expected.sort();
        assert_eq!(offered, expected);
        choose(
            &mut branch,
            |action| matches!(action, Action::SelectCard { object, .. } if *object == top[1]),
        );
        assert!(hand(&branch, 0)
            .iter()
            .any(|id| branch.game().state[*id].name == "Forest"));
        assert!(!branch.game().state.players[0]
            .known_hand
            .contains_key(&private));
        let library = library(&branch, 0);
        assert_eq!(library.last(), Some(&top[3]));
        assert!(library[..2].contains(&top[0]) && library[..2].contains(&top[2]));
    }

    let mut non_x = response_priority_setup(&["Geometer's Arthropod", "Gray Ogre"]);
    non_x.force_permanent_on_battlefield(0, "Geometer's Arthropod");
    let ogre = move_to_hand(&mut non_x, "Gray Ogre");
    cast_card(&mut non_x, ogre);
    assert_eq!(non_x.game().state.stack_objects.len(), 1);
}

#[test]
fn geometers_arthropod_free_x_spell_looks_at_zero_cards() {
    use crate::support::{
        game::move_to_hand,
        inspect::{hand, library, offered_cards},
        play::resolve_top,
    };
    use managym::{agent::observation::Observation, state::stack_object::StackObject};

    let mut s = response_priority_setup(&[
        "Geometer's Arthropod",
        "Fblthp, Knows the Way",
        "Omniscience",
    ]);
    s.force_permanent_on_battlefield(0, "Geometer's Arthropod");
    s.force_permanent_on_battlefield(0, "Omniscience");
    let spell = move_to_hand(&mut s, "Fblthp, Knows the Way");
    s.game_mut().scenario_refresh_priority().unwrap();
    let free = Observation::for_player(s.game(), PlayerId(0))
        .action_space
        .actions
        .iter()
        .position(|offer| offer.route_mana_value == Some(0))
        .expect("Omniscience offers a free cast");
    assert!(
        matches!(s.action_space().actions[free], Action::CastSpell { object, .. } if object == spell)
    );
    s.step_action(free);
    let [StackObject::Spell(spell), StackObject::TriggeredAbility(_)] =
        s.game().state.stack_objects.as_slice()
    else {
        panic!("expected the free spell and the Arthropod trigger")
    };
    assert_eq!(spell.x, 0);
    let before = (hand(&s, 0), library(&s, 0));
    resolve_top(&mut s);
    assert_eq!(s.game().state.stack_objects.len(), 1);
    assert!(offered_cards(&s).is_empty());
    assert_eq!((hand(&s, 0), library(&s, 0)), before);
}

#[test]
fn paradox_surveyor_uses_the_library_face_mana_cost() {
    use crate::support::{
        game::{move_to_hand, pin_library_top},
        inspect::{hand, library, offered_cards},
        play::{choose, resolve_top},
    };
    let mut s = response_priority_setup(&[
        "Paradox Surveyor",
        "Fblthp, Knows the Way",
        "Jadzi, Steward of Fate",
        "Crashing Wave",
    ]);
    let surveyor = move_to_hand(&mut s, "Paradox Surveyor");
    let top = pin_library_top(
        &mut s,
        0,
        &[
            "Jadzi, Steward of Fate",
            "Fblthp, Knows the Way",
            "Crashing Wave",
            "Island",
            "Forest",
            "Swamp",
        ],
    );
    let revealed = s.game().state[top[1]].definition_id;
    cast_card(&mut s, surveyor);
    resolve_top(&mut s);
    resolve_top(&mut s);
    let mut offered = offered_cards(&s);
    offered.sort();
    let mut expected = vec![top[1], top[3], top[4]];
    expected.sort();
    assert_eq!(offered, expected);

    let mut declined = s.clone();
    let before = hand(&declined, 0);
    choose(&mut declined, |action| {
        matches!(action, Action::Decline { .. })
    });
    assert_eq!(hand(&declined, 0), before);
    let declined_library = library(&declined, 0);
    assert_eq!(declined_library.last(), Some(&top[5]));
    assert!(top[..5].iter().all(|id| declined_library[..5].contains(id)));

    choose(
        &mut s,
        |action| matches!(action, Action::SelectCard { object, .. } if *object == top[1]),
    );
    assert!(hand(&s, 0)
        .iter()
        .any(|id| s.game().state[*id].name == "Fblthp, Knows the Way"));
    assert_eq!(
        s.game().state.players[0].known_hand.get(&revealed),
        Some(&1)
    );
    let library = library(&s, 0);
    assert_eq!(library.last(), Some(&top[5]));
    assert!(top[..5]
        .iter()
        .enumerate()
        .all(|(i, id)| i == 1 || library[..4].contains(id)));
}

#[test]
fn matterbending_mage_etb_bounce_and_x_cast_unblockable_if_countered() {
    use crate::support::{
        game::move_to_hand,
        inspect::{hand, offered_targets, permanent_named},
        play::{choose, resolve_top},
    };
    let mut s = response_priority_setup(&[
        "Matterbending Mage",
        "Gray Ogre",
        "Fblthp, Knows the Way",
        "Counterspell",
    ]);
    let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
    let mage = move_to_hand(&mut s, "Matterbending Mage");
    cast_card(&mut s, mage);
    resolve_top(&mut s);
    let mage = permanent_named(&s, "Matterbending Mage");
    assert_eq!(offered_targets(&s), vec![Target::Permanent(ogre)]);
    assert!(s.choose_target(Target::Permanent(ogre)));
    resolve_top(&mut s);
    assert!(hand(&s, 1)
        .iter()
        .any(|id| s.game().state[*id].name == "Gray Ogre"));

    let spell = move_to_hand(&mut s, "Fblthp, Knows the Way");
    cast_card(&mut s, spell);
    choose(&mut s, |action| {
        matches!(action, Action::ChooseMode { mode: 0, .. })
    });
    assert_eq!(s.game().state.stack_objects.len(), 2);
    s.pass_priority();
    let counter = move_from_library(&mut s, 1, "Counterspell", ZoneType::Hand);
    cast_card(&mut s, counter);
    resolve_top(&mut s);
    assert_eq!(s.game().state.stack_objects.len(), 1);
    assert!(!s.game().cant_be_blocked(mage));
    resolve_top(&mut s);
    assert!(s.game().cant_be_blocked(mage));
}

#[test]
fn geometers_arthropod_reads_x_once_for_a_double_x_prepared_spell() {
    use crate::support::{
        game::pin_library_top,
        inspect::offered_cards,
        play::{choose_mode, play_and_settle, resolve_top, spend_colorless},
    };
    let mut s = response_priority_setup(&["Geometer's Arthropod", "Jadzi, Steward of Fate"]);
    s.force_permanent_on_battlefield(0, "Geometer's Arthropod");
    play_and_settle(&mut s, "Jadzi, Steward of Fate");
    let gift = s
        .game()
        .state
        .zones
        .zone_objects(ZoneType::Exile, PlayerId(0))
        .iter()
        .copied()
        .find(|id| s.game().state[*id].name == "Oracle's Gift")
        .expect("Jadzi prepared Oracle's Gift");
    let top = pin_library_top(&mut s, 0, &["Island", "Forest", "Plains"]);
    cast_card(&mut s, gift);
    choose_mode(&mut s, 2);
    spend_colorless(&mut s);
    assert_eq!(
        s.game().state.stack_objects.len(),
        2,
        "{:?} {:?}",
        s.action_space(),
        s.game().state.stack_objects
    );
    resolve_top(&mut s);
    let mut offered = offered_cards(&s);
    offered.sort();
    let mut expected = top[..2].to_vec();
    expected.sort();
    assert_eq!(offered, expected);
}

fn cast_mathemagics(s: &mut Scenario, x: usize, target: PlayerId) {
    use crate::support::{
        game::move_to_hand,
        play::{choose_mode, spend_colorless},
    };
    use managym::state::stack_object::StackObject;

    s.set_player_mana_pool(0, &format!("{}UU", 2 * x));
    let spell = move_to_hand(s, "Mathemagics");
    cast_card(s, spell);
    if x != 0 {
        choose_mode(s, x);
    }
    assert!(s.choose_target(Target::Player(target)));
    spend_colorless(s);
    let Some(StackObject::Spell(spell)) = s.game().state.stack_objects.last() else {
        panic!("Mathemagics should be on the stack after payment");
    };
    assert_eq!(usize::from(spell.x), x);
    assert_eq!(usize::from(spell.spent.total()), 2 * x + 2);
}

fn limit_library(s: &mut Scenario, player: usize, keep: usize) {
    let library = crate::support::inspect::library(s, player);
    for &object in &library[keep..] {
        s.game_mut().move_object(object, ZoneType::Graveyard);
    }
}

#[test]
fn mathemagics_draws_two_to_the_announced_x_for_its_target() {
    for (x, count) in [(0, 1), (2, 4), (3, 8)] {
        let mut s = response_priority_setup(&["Mathemagics"]);
        let before = s.zone_size(1, ZoneType::Hand);
        cast_mathemagics(&mut s, x, PlayerId(1));
        crate::support::play::resolve_top(&mut s);
        assert_eq!(s.zone_size(1, ZoneType::Hand) - before, count);
        assert_eq!(s.zone_size(0, ZoneType::Hand), 0);
    }
}

#[test]
fn mathemagics_large_x_draws_the_library_then_loses_to_state_based_actions() {
    use managym::flow::game::{GameOutcome, GameProcedure};

    let mut s = response_priority_setup(&["Mathemagics"]);
    limit_library(&mut s, 1, 5);
    let before = s.zone_size(1, ZoneType::Hand);
    cast_mathemagics(&mut s, 20, PlayerId(1));
    crate::support::play::resolve_top(&mut s);
    assert_eq!(s.zone_size(1, ZoneType::Library), 0);
    assert_eq!(s.zone_size(1, ZoneType::Hand) - before, 5);
    assert!(matches!(
        s.game().state.procedure,
        GameProcedure::Finished(GameOutcome::Losses { losses })
            if !losses[0].any() && losses[1].deck_empty
    ));
    assert_eq!(s.game().winner_index(), Some(0));
}

#[test]
fn mathemagics_offers_each_draw_to_replacements_even_when_the_library_is_empty() {
    use managym::state::{
        ability::{Actor, Effect},
        card::ReplacementEffect,
    };

    let mut s = response_priority_setup(&["Mathemagics", "Gray Ogre"]);
    let id = s.force_permanent_on_battlefield(1, "Gray Ogre");
    let object = s.game().state.permanents[id].as_ref().unwrap().object;
    s.game_mut().state[object].replacement_effects = vec![ReplacementEffect::DrawInstead {
        who: Actor::You,
        except_first_in_draw_step: false,
        effects: vec![Effect::gain_life(1)],
    }];
    // Isolate replacement on an empty library and count every invocation.
    limit_library(&mut s, 1, 0);
    cast_mathemagics(&mut s, 2, PlayerId(1));
    crate::support::play::resolve_top(&mut s);
    s.assert_life(1, 24);
    assert!(!s.game().state.players[1].drew_when_empty);
    assert!(!s.game().is_game_over());
}

#[test]
fn brush_off_reduces_colored_and_generic_for_instant_or_sorcery_target() {
    use crate::support::{game::move_to_hand, inspect::top_spell, play::resolve_top};
    let mut s = response_priority_setup(&["Brush Off", "Gray Ogre", "Lightning Bolt"]);
    s.game_mut().skip_trivial = false;
    let ogre = move_to_hand(&mut s, "Gray Ogre");
    let bolt = move_to_hand(&mut s, "Lightning Bolt");
    let brush = move_to_hand(&mut s, "Brush Off");
    cast_card(&mut s, ogre);
    let ogre_spell = top_spell(&s).object;
    only_pool(&mut s, "CU");
    assert!(!castable(&mut s, brush));
    s.set_player_mana_pool(0, "R");
    cast_card(&mut s, bolt);
    assert!(s.choose_target(Target::Player(PlayerId(1))));
    let bolt_spell = top_spell(&s).object;

    let mut full = s.clone();
    only_pool(&mut full, "CCUU");
    cast_card(&mut full, brush);
    let frame = full.game().semantic_decision_frame().unwrap();
    let index = full.action_space().actions.iter().position(|action| {
        matches!(action, Action::ChooseTarget { target: Target::StackSpell(object), .. } if *object == ogre_spell)
    }).expect("the full price unlocks the creature spell target");
    let offer_id = frame.offers[index].id.0;
    let command = managym::decision::Command {
        command_id: "brush-off-creature-spell".into(),
        expected_revision: frame.revision,
        offer_id,
        object_preconditions: vec![],
    };
    full.assert_exact_restore(|s| {
        s.game_mut().execute_semantic_command(&command).unwrap();
    });
    resolve_top(&mut full);
    assert_eq!(zone_of(&full, ogre), Some(ZoneType::Graveyard));
    assert_eq!(top_spell(&full).object, bolt_spell);

    only_pool(&mut s, "CU");
    cast_card(&mut s, brush);
    assert!(!s.choose_target(Target::StackSpell(ogre_spell)));
    assert!(s.choose_target(Target::StackSpell(bolt_spell)));
    let spell = top_spell(&s);
    assert_eq!(spell.answers.chosen, [Target::StackSpell(bolt_spell)]);
    assert_eq!(s.game().state[spell.object].mana_value_with_x(0), 4);
    resolve_top(&mut s);
    assert_eq!(zone_of(&s, bolt), Some(ZoneType::Graveyard));
    assert_eq!(top_spell(&s).object, ogre_spell);
}

#[test]
fn ajanis_response_reduces_for_tapped_target_and_keeps_mv_five() {
    use crate::support::{game::move_to_hand, inspect::top_spell, play::resolve_top};
    let mut s = response_priority_setup(&["Ajani's Response", "Gray Ogre", "Hill Giant"]);
    s.game_mut().skip_trivial = false;
    let threatened = s.force_permanent_on_battlefield(1, "Gray Ogre");
    let threatened_card = card_of(&s, threatened);
    only_pool(&mut s, "CCW");
    let untouched = s.force_permanent_on_battlefield(1, "Hill Giant");
    let untouched_card = card_of(&s, untouched);
    let response = move_to_hand(&mut s, "Ajani's Response");
    cast_card(&mut s, response);
    assert!(!s.choose_target(Target::Permanent(untouched)));
    assert!(s.choose_target(Target::Permanent(threatened)));
    let spell = top_spell(&s);
    assert_eq!(spell.answers.chosen, [Target::Permanent(threatened)]);
    assert_eq!(s.game().state[spell.object].mana_value_with_x(0), 5);
    resolve_top(&mut s);
    assert_eq!(zone_of(&s, threatened_card), Some(ZoneType::Graveyard));
    assert_eq!(zone_of(&s, untouched_card), Some(ZoneType::Battlefield));
}

#[test]
fn fix_whats_broken_pays_x_life_and_treats_graveyard_x_as_zero() {
    use crate::support::{
        game::move_to_hand,
        inspect::{library_card, top_spell},
        play::resolve_top,
    };

    let mut s = response_priority_setup(&[
        "Fix What's Broken",
        "Fblthp, Knows the Way",
        "Scarecrow Guide",
        "Gray Ogre",
        "Wishclaw Talisman",
    ]);
    s.game_mut().skip_trivial = false;
    let mut bury = |player, name| {
        let card = library_card(&s, player, name);
        s.game_mut().move_object(card, ZoneType::Graveyard)
    };
    let matching = [
        bury(0, "Fblthp, Knows the Way"),
        bury(0, "Scarecrow Guide"),
        bury(0, "Wishclaw Talisman"),
    ];
    let excluded = [bury(0, "Gray Ogre"), bury(1, "Scarecrow Guide")];
    only_pool(&mut s, "CCWB");
    let fix = move_to_hand(&mut s, "Fix What's Broken");
    cast_card(&mut s, fix);
    let frame = s.game().semantic_decision_frame().unwrap();
    let index = s
        .action_space()
        .actions
        .iter()
        .position(|action| matches!(action, Action::ChooseMode { mode: 2, .. }))
        .unwrap();
    let command = managym::decision::Command {
        command_id: "fix-whats-broken-x-two".into(),
        expected_revision: frame.revision,
        offer_id: frame.offers[index].id.0,
        object_preconditions: vec![],
    };
    // Restore the announced spell before choosing X, then replay the same offer.
    s.assert_exact_restore(|s| {
        s.game_mut().execute_semantic_command(&command).unwrap();
    });
    let spell = top_spell(&s);
    assert_eq!(
        (spell.x, spell.spent.life(), spell.spent.total()),
        (2, 2, 4)
    );
    assert_eq!(s.game().state[spell.object].mana_value_with_x(spell.x), 4);
    s.assert_life(0, 18);
    resolve_top(&mut s);
    for card in matching {
        assert_eq!(zone_of(&s, card), Some(ZoneType::Battlefield));
    }
    for card in excluded {
        assert_eq!(zone_of(&s, card), Some(ZoneType::Graveyard));
    }
    assert_eq!(
        s.battlefield_permanents_named(0, "Scarecrow Guide").len(),
        1
    );
}

#[test]
fn vicious_rivalry_pays_x_life_and_treats_battlefield_x_as_zero() {
    use crate::support::{
        game::move_to_hand,
        inspect::top_spell,
        play::{choose_mode, resolve_top},
    };
    let mut s = response_priority_setup(&[
        "Vicious Rivalry",
        "Wildwood Scourge",
        "Gray Ogre",
        "Hill Giant",
        "Wishclaw Talisman",
    ]);
    s.game_mut().skip_trivial = false;
    only_pool(&mut s, "CCCCG");
    let hydra = move_to_hand(&mut s, "Wildwood Scourge");
    cast_card(&mut s, hydra);
    choose_mode(&mut s, 4);
    let spell = top_spell(&s);
    assert_eq!(s.game().state[spell.object].mana_value_with_x(spell.x), 5);
    resolve_top(&mut s);

    let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
    let artifact = s.force_permanent_on_battlefield(1, "Wishclaw Talisman");
    let giant = s.force_permanent_on_battlefield(1, "Hill Giant");
    let destroyed = [hydra, card_of(&s, ogre), card_of(&s, artifact)];
    let survives = card_of(&s, giant);
    only_pool(&mut s, "CCBG");
    let rivalry = move_to_hand(&mut s, "Vicious Rivalry");
    cast_card(&mut s, rivalry);
    choose_mode(&mut s, 3);
    let spell = top_spell(&s);
    assert_eq!((spell.x, spell.spent.life()), (3, 3));
    s.assert_life(0, 17);
    resolve_top(&mut s);
    for card in destroyed {
        assert_eq!(zone_of(&s, card), Some(ZoneType::Graveyard));
    }
    assert_eq!(zone_of(&s, survives), Some(ZoneType::Battlefield));
}

#[test]
fn additional_life_x_respects_free_casts_life_locks_and_mana_source_costs() {
    use crate::support::{
        game::{move_to_hand, player_effect},
        inspect::top_spell,
        play::choose_mode,
    };
    use managym::state::effect::{EffectDuration, Modification};

    fn offered_x(s: &Scenario) -> Vec<usize> {
        s.action_space()
            .actions
            .iter()
            .map(|action| match action {
                Action::ChooseMode { mode, .. } => *mode,
                other => panic!("expected an X offer, got {other:?}"),
            })
            .collect()
    }

    let mut s = response_priority_setup(&[
        "Fix What's Broken",
        "Starting Town",
        "Omniscience",
        "Void Winnower",
    ]);
    s.game_mut().skip_trivial = false;
    s.game_mut().scenario_set_life(PlayerId(0), 5);
    only_pool(&mut s, "CCWB");
    let fix = move_to_hand(&mut s, "Fix What's Broken");
    // A mana X alongside the life X makes the prohibition depend on the announcement.
    let mut restricted = s.clone();
    restricted.force_permanent_on_battlefield(1, "Void Winnower");
    restricted.game_mut().state[fix].mana_cost =
        Some(managym::state::mana::ManaCost::parse("{X}{W}"));
    only_pool(&mut restricted, "CCCCW");
    cast_card(&mut restricted, fix);
    assert_eq!(offered_x(&restricted), [0, 2, 4]);

    let mut maximum = s.clone();
    maximum.game_mut().scenario_set_life(PlayerId(0), 256);
    cast_card(&mut maximum, fix);
    assert_eq!(offered_x(&maximum), (0..=255).collect::<Vec<_>>());

    let mut exact = s.clone();
    cast_card(&mut exact, fix);
    assert_eq!(offered_x(&exact), (0..=5).collect::<Vec<_>>());
    choose_mode(&mut exact, 5);
    exact.assert_life(0, 0);
    assert!(exact.game().is_game_over());

    let mut locked = s.clone();
    player_effect(
        &mut locked,
        0,
        Modification::LifeTotalCantChange,
        EffectDuration::Indefinite,
    );
    cast_card(&mut locked, fix);
    assert_eq!(offered_x(&locked), [0]);
    choose_mode(&mut locked, 0);
    locked.assert_life(0, 5);
    assert_eq!(top_spell(&locked).spent.life(), 0);

    let mut town = s.clone();
    only_pool(&mut town, "CCW");
    town.force_permanent_on_battlefield(0, "Starting Town");
    cast_card(&mut town, fix);
    assert_eq!(offered_x(&town), (0..=4).collect::<Vec<_>>());
    choose_mode(&mut town, 3);
    town.assert_life(0, 1);

    only_pool(&mut s, "");
    s.force_permanent_on_battlefield(0, "Omniscience");
    cast_card(&mut s, fix);
    assert_eq!(offered_x(&s), (0..=5).collect::<Vec<_>>());
    choose_mode(&mut s, 2);
    let spell = top_spell(&s);
    assert_eq!(
        (spell.x, spell.spent.life(), spell.spent.total()),
        (2, 2, 0)
    );
    s.assert_life(0, 3);
}

#[test]
fn orysa_cost_reduction_reads_post_move_toughness_and_locks_before_mana() {
    use crate::support::{
        game::{move_to_hand, set_counters},
        inspect::{hand, top_spell},
    };
    use managym::state::permanent::CounterKind;

    let mut s = response_priority_setup(&[
        "Orysa, Tide Choreographer",
        "Maro",
        "Bolg's Company",
        "Goblin Glasswright",
    ]);
    s.game_mut().skip_trivial = false;
    let maro = s.force_permanent_on_battlefield(0, "Maro");
    let goblin = s.force_permanent_on_battlefield(0, "Goblin Glasswright");
    let orysa = move_to_hand(&mut s, "Orysa, Tide Choreographer");
    move_to_hand(&mut s, "Forest");
    only_pool(&mut s, "U");
    s.force_permanent_on_battlefield(0, "Bolg's Company");
    assert_eq!(s.game().characteristics(maro).pt(), (2, 2));

    // 10 in hand, 9 on the stack. Even with two more mana from
    // Bolg's Company the undiscounted cost cannot be paid.
    set_counters(&mut s, goblin, CounterKind::PlusOnePlusOne, 4);
    assert!(!castable(&mut s, orysa));

    // 11 in hand, 10 on the stack. The mana ability sacrifices the
    // Glasswright after locking the price, dropping toughness to 3.
    set_counters(&mut s, goblin, CounterKind::PlusOnePlusOne, 5);
    let goblin_card = card_of(&s, goblin);
    assert!(castable(&mut s, orysa));
    cast_card(&mut s, orysa);
    let spell = top_spell(&s);
    assert_eq!(spell.spent.total(), 2);
    assert_eq!(s.game().state[spell.object].mana_value_with_x(0), 5);
    assert_eq!(zone_of(&s, goblin_card), Some(ZoneType::Graveyard));
    assert_eq!(hand(&s, 0).len(), 1);
    settle(&mut s);
    assert_eq!(zone_of(&s, orysa), Some(ZoneType::Battlefield));
    assert_eq!(hand(&s, 0).len(), 3);
}

#[test]
fn witherbloom_the_balancer_affinity_and_stacking_instances_keep_mv() {
    use crate::support::{
        game::move_to_hand,
        inspect::{permanent_of, top_spell},
        play::resolve_top,
    };
    let mut s = response_priority_setup(&[
        "Witherbloom, the Balancer",
        "Sakashima of a Thousand Faces",
        "Divination",
        "Thalia, Guardian of Thraben",
    ]);
    s.game_mut().skip_trivial = false;
    let dragon = move_to_hand(&mut s, "Witherbloom, the Balancer");
    let sakashima = s.force_permanent_on_battlefield(0, "Sakashima of a Thousand Faces");
    let copy = move_to_hand(&mut s, "Sakashima of a Thousand Faces");
    let divination = move_to_hand(&mut s, "Divination");
    s.force_permanent_on_battlefield(1, "Thalia, Guardian of Thraben");
    only_pool(&mut s, "CCCCBG");
    assert!(!castable(&mut s, dragon));
    only_pool(&mut s, "CCCCCBG");
    cast_card(&mut s, dragon);
    let spell = top_spell(&s);
    assert_eq!(spell.spent.total(), 7);
    assert_eq!(s.game().state[spell.object].mana_value_with_x(0), 8);
    resolve_top(&mut s);
    let dragon = permanent_of(&s, dragon).unwrap();

    // One source grants {2} off the taxed {3}{U}, so {U} is not enough.
    only_pool(&mut s, "U");
    assert!(!castable(&mut s, divination));

    // Copy the Dragon with Sakashima, then remove the original Sakashima
    // so the two Dragons are the only creatures under our control.
    only_pool(&mut s, "CCCCU");
    cast_card(&mut s, copy);
    resolve_top(&mut s);
    assert!(s.choose_target(Target::Permanent(dragon)));
    settle(&mut s);
    let original = card_of(&s, sakashima);
    s.game_mut().move_object(original, ZoneType::Graveyard);

    // Two separate {2} reductions absorb the tax but cannot pay {U}.
    only_pool(&mut s, "CCCC");
    assert!(!castable(&mut s, divination));
    only_pool(&mut s, "U");
    cast_card(&mut s, divination);
    let spell = top_spell(&s);
    assert_eq!(spell.spent.total(), 1);
    assert_eq!(s.game().state[spell.object].mana_value_with_x(0), 3);
}

#[test]
fn group_project_flashback_taps_summoning_sick_creatures_and_exiles() {
    use crate::support::{
        game::move_to_hand,
        inspect::{now, top_spell},
        play::{resolve_top, select_card},
    };

    let mut s = response_priority_setup(&["Group Project", "Runeclaw Bear"]);
    let project = move_to_hand(&mut s, "Group Project");
    let bears = [(); 2].map(|_| s.force_permanent_on_battlefield(0, "Runeclaw Bear"));
    s.force_permanent_on_battlefield(1, "Runeclaw Bear");
    s.set_player_mana_pool(0, "CW");
    cast_card(&mut s, project);
    resolve_top(&mut s);
    assert_eq!(zone_of(&s, project), Some(ZoneType::Graveyard));
    let spirits = s.battlefield_permanents_named(0, "Spirit Token");
    assert_eq!(spirits.len(), 1);
    let project_now = now(&s, project);

    s.set_player_mana_pool(0, "");
    s.game_mut().state.permanents[bears[0]]
        .as_mut()
        .unwrap()
        .tapped = true;
    assert!(
        !castable(&mut s, project_now),
        "the opponent's Bear cannot pay"
    );
    s.game_mut().state.permanents[bears[0]]
        .as_mut()
        .unwrap()
        .tapped = false;
    let helpers = [bears[0], bears[1], spirits[0]];
    assert!(helpers
        .iter()
        .all(|&p| permanent(&s, p).without_continuous_control));

    s.game_mut().skip_trivial = false;
    cast_card(&mut s, project_now);
    for helper in helpers {
        let object = s.game().permanent_object(helper).unwrap();
        select_card(&mut s, object);
    }
    let spell = top_spell(&s);
    assert_eq!(spell.spent.total(), 0);
    assert_eq!(s.game().state[spell.object].mana_value_with_x(spell.x), 2);
    assert!(helpers.iter().all(|&p| permanent(&s, p).tapped));
    resolve_top(&mut s);
    assert_eq!(zone_of(&s, project), Some(ZoneType::Exile));
    assert_eq!(s.battlefield_permanents_named(0, "Spirit Token").len(), 2);
}

#[test]
fn molten_note_uses_mana_spent_flashback_and_fizzle() {
    use crate::support::{
        game::{move_to_hand, set_counters},
        inspect::top_spell,
        play::{choose_mode, resolve_top},
    };
    use managym::state::permanent::CounterKind;

    for (flashback, fizzle) in [(false, false), (true, false), (true, true)] {
        let mut s = response_priority_setup(&[
            "Molten Note",
            "Runeclaw Bear",
            "Thalia, Guardian of Thraben",
            "Unsummon",
        ]);
        s.game_mut().skip_trivial = false;
        let own = [(); 2].map(|_| s.force_permanent_on_battlefield(0, "Runeclaw Bear"));
        let target = s.force_permanent_on_battlefield(1, "Runeclaw Bear");
        set_counters(&mut s, target, CounterKind::PlusOnePlusOne, 8);
        if !flashback {
            s.force_permanent_on_battlefield(1, "Thalia, Guardian of Thraben");
        }
        let note = if flashback {
            move_from_library(&mut s, 0, "Molten Note", ZoneType::Graveyard)
        } else {
            move_to_hand(&mut s, "Molten Note")
        };
        only_pool(&mut s, if flashback { "CCCCCCRW" } else { "CCCRW" });
        cast_card(&mut s, note);
        if !flashback {
            choose_mode(&mut s, 2);
        }
        assert!(s.choose_target(Target::Permanent(target)));
        let spell = top_spell(&s);
        let expected = if flashback { 8 } else { 5 };
        assert_eq!(spell.spent.total(), expected);
        assert_eq!(spell.x, if flashback { 0 } else { 2 });

        if fizzle {
            let bounce = move_from_library(&mut s, 1, "Unsummon", ZoneType::Hand);
            s.set_player_mana_pool(1, "U");
            s.pass_priority();
            cast_card(&mut s, bounce);
            assert!(s.choose_target(Target::Permanent(target)));
            resolve_top(&mut s);
        }
        resolve_top(&mut s);
        assert!(own.iter().all(|&p| permanent(&s, p).tapped == fizzle));
        assert_eq!(
            zone_of(&s, note),
            Some(if flashback {
                ZoneType::Exile
            } else {
                ZoneType::Graveyard
            })
        );
        if !fizzle {
            assert_eq!(permanent(&s, target).damage, i32::from(expected));
            assert!(permanent(&s, target).tapped, "only your creatures untap");
        }
    }
}

#[test]
fn pterafractyl_enters_with_cast_x_and_triggers_even_if_it_dies() {
    use crate::support::{
        game::move_to_hand,
        inspect::{counters_of, keywords, now},
        play::{choose_mode, move_and_settle, resolve_top},
    };
    use managym::state::permanent::CounterKind;

    let mut cast = response_priority_setup(&["Pterafractyl", "Zombify"]);
    cast.game_mut().skip_trivial = false;
    let card = move_to_hand(&mut cast, "Pterafractyl");
    only_pool(&mut cast, "CCGU");
    cast_card(&mut cast, card);
    choose_mode(&mut cast, 2);
    resolve_top(&mut cast);
    let id = cast.battlefield_permanents_named(0, "Pterafractyl")[0];
    assert_eq!(counters_of(&cast, id, CounterKind::PlusOnePlusOne), 2);
    assert!(keywords(&cast, id).has(Keyword::Flying));
    settle(&mut cast);
    cast.assert_life(0, 22);

    let on_board = now(&cast, card);
    let dead = move_and_settle(&mut cast, on_board, ZoneType::Graveyard);
    let zombify = move_to_hand(&mut cast, "Zombify");
    only_pool(&mut cast, "CCCB");
    cast_card(&mut cast, zombify);
    assert!(cast.choose_target(Target::GraveyardCard(dead)));
    settle(&mut cast);
    assert_eq!(zone_of(&cast, card), Some(ZoneType::Graveyard));
    assert_ne!(now(&cast, card), dead, "Zombify returned Pterafractyl");
    cast.assert_life(0, 24);
}

#[test]
fn soaring_stoneglider_offers_only_payable_additional_cost_routes() {
    use crate::support::{
        game::move_to_hand,
        inspect::{keywords, top_spell},
        play::{choose_mode, select_card},
    };

    for (two_cards, extra_mana, exile) in [
        (true, false, true),
        (false, true, false),
        (true, true, true),
        (true, true, false),
    ] {
        let mut s = response_priority_setup(&["Soaring Stoneglider", "Runeclaw Bear", "Unsummon"]);
        s.game_mut().skip_trivial = false;
        let glider = move_to_hand(&mut s, "Soaring Stoneglider");
        let own = move_from_library(&mut s, 0, "Runeclaw Bear", ZoneType::Graveyard);
        let other = move_from_library(&mut s, 1, "Unsummon", ZoneType::Graveyard);
        only_pool(&mut s, "CCW");
        assert!(!castable(&mut s, glider));
        let second =
            two_cards.then(|| move_from_library(&mut s, 0, "Unsummon", ZoneType::Graveyard));
        if extra_mana {
            only_pool(&mut s, "CCCWW");
        }
        cast_card(&mut s, glider);
        let modes: Vec<_> = s
            .action_space()
            .actions
            .iter()
            .filter_map(|a| match a {
                Action::ChooseMode { mode, .. } => Some(*mode),
                _ => None,
            })
            .collect();
        if two_cards && extra_mana {
            assert_eq!(modes, [0, 1]);
            choose_mode(&mut s, usize::from(!exile));
        } else {
            assert!(modes.is_empty(), "the sole payable route is committed");
        }
        if exile {
            let second = second.unwrap();
            select_card(&mut s, own);
            select_card(&mut s, second);
            assert_eq!(zone_of(&s, own), Some(ZoneType::Exile));
            assert_eq!(zone_of(&s, second), Some(ZoneType::Exile));
        } else {
            assert_eq!(zone_of(&s, own), Some(ZoneType::Graveyard));
            if let Some(second) = second {
                assert_eq!(zone_of(&s, second), Some(ZoneType::Graveyard));
            }
        }
        assert_eq!(zone_of(&s, other), Some(ZoneType::Graveyard));
        assert_eq!(top_spell(&s).spent.total(), if exile { 3 } else { 5 });
        settle(&mut s);
        assert_eq!(zone_of(&s, glider), Some(ZoneType::Battlefield));
        let id = s.battlefield_permanents_named(0, "Soaring Stoneglider")[0];
        assert!(keywords(&s, id).has(Keyword::Flying));
        assert!(keywords(&s, id).has(Keyword::Vigilance));
    }
}

#[test]
fn slumbering_trudge_x_values_and_noncast_entry_is_x_zero() {
    use crate::support::{
        game::move_to_hand,
        inspect::{counters_of, tapped},
        play::{choose_mode, resolve_top},
    };
    use managym::{agent::observation::Observation, state::permanent::CounterKind};

    for (x, expected, enters_tapped) in [
        (0, 3, true),
        (1, 2, true),
        (2, 1, true),
        (3, 0, false),
        (4, 0, false),
    ] {
        let mut s = response_priority_setup(&["Slumbering Trudge"]);
        s.game_mut().skip_trivial = false;
        let trudge = move_to_hand(&mut s, "Slumbering Trudge");
        only_pool(&mut s, "CCCCG");
        cast_card(&mut s, trudge);
        choose_mode(&mut s, x);
        resolve_top(&mut s);
        assert!(s.game().state.suspended_decision.is_none(), "X = {x}");
        let p = s.battlefield_permanents_named(0, "Slumbering Trudge")[0];
        assert_eq!(counters_of(&s, p, CounterKind::Stun), expected, "X = {x}");
        assert_eq!(tapped(&s, p), enters_tapped, "X = {x}");
    }

    for free in [false, true] {
        let mut s = response_priority_setup(&["Slumbering Trudge", "Omniscience", "Zombify"]);
        s.game_mut().skip_trivial = false;
        if free {
            s.force_permanent_on_battlefield(0, "Omniscience");
            let trudge = move_to_hand(&mut s, "Slumbering Trudge");
            s.game_mut().scenario_refresh_priority().unwrap();
            let offer = Observation::for_player(s.game(), PlayerId(0))
                .action_space
                .actions
                .iter()
                .position(|a| a.route_mana_value == Some(0))
                .expect("Omniscience offers a free cast");
            assert!(
                matches!(s.action_space().actions[offer], Action::CastSpell { object, .. } if object == trudge)
            );
            s.step_action(offer);
            resolve_top(&mut s);
        } else {
            let trudge = move_from_library(&mut s, 0, "Slumbering Trudge", ZoneType::Graveyard);
            let zombify = move_to_hand(&mut s, "Zombify");
            only_pool(&mut s, "CCCB");
            cast_card(&mut s, zombify);
            assert!(s.choose_target(Target::GraveyardCard(trudge)));
            resolve_top(&mut s);
        }
        let p = s.battlefield_permanents_named(0, "Slumbering Trudge")[0];
        assert_eq!(counters_of(&s, p, CounterKind::Stun), 3);
        assert!(tapped(&s, p));
    }
}

#[test]
fn slumbering_trudge_enters_tapped_when_its_stun_counter_is_removed_from_entry() {
    use crate::support::{
        game::move_to_hand,
        inspect::{counters_of, tapped},
        play::{choose_mode, resolve_top},
    };
    use managym::state::{
        ability::Actor, card::ReplacementEffect, permanent::CounterKind, predicate::CardPredicate,
    };

    let mut s = response_priority_setup(&[
        "Slumbering Trudge",
        "Captain America, Living Legend",
        "Doubling Season",
        "Gray Ogre",
    ]);
    s.game_mut().skip_trivial = false;
    s.force_permanent_on_battlefield(0, "Captain America, Living Legend");
    s.force_permanent_on_battlefield(1, "Doubling Season");
    let opponent = s.force_permanent_on_battlefield(1, "Gray Ogre");
    let object = s.game().permanent_object(opponent).unwrap();
    // Model quiz 16 at its exact input: Vorinclex rounds one stun counter down
    // to zero. Captain America observes the same tap event as Quest for Renewal.
    s.game_mut().state[object].replacement_effects = vec![ReplacementEffect::ModifyCounters {
        controlled_by: Actor::AnyPlayer,
        effects_only: false,
        kind: None,
        predicate: CardPredicate::default(),
        multiplier: 0,
        additional: 0,
        who: Actor::Opponent,
    }];
    let trudge = move_to_hand(&mut s, "Slumbering Trudge");
    only_pool(&mut s, "CCG");
    cast_card(&mut s, trudge);
    choose_mode(&mut s, 2);
    resolve_top(&mut s);
    assert!(s.game().state.suspended_decision.is_none());
    let p = s.battlefield_permanents_named(0, "Slumbering Trudge")[0];
    assert_eq!(counters_of(&s, p, CounterKind::Stun), 0);
    assert!(tapped(&s, p));
    assert!(
        s.game().state.stack_objects.is_empty(),
        "entering tapped is not becoming tapped"
    );
}

#[test]
fn slumbering_trudge_offers_order_against_an_independent_entry_replacement() {
    use crate::support::{
        game::move_to_hand,
        inspect::{counters_of, tapped},
        play::{choose_mode, resolve_top},
    };
    use managym::{flow::decision::Decision, state::permanent::CounterKind};

    for first in 0..2 {
        let mut s = response_priority_setup(&["Slumbering Trudge", "Authority of the Consuls"]);
        s.game_mut().skip_trivial = false;
        s.force_permanent_on_battlefield(1, "Authority of the Consuls");
        let trudge = move_to_hand(&mut s, "Slumbering Trudge");
        only_pool(&mut s, "CCG");
        cast_card(&mut s, trudge);
        choose_mode(&mut s, 2);
        resolve_top(&mut s);
        assert!(matches!(
            s.game()
                .state
                .suspended_decision
                .as_ref()
                .map(|s| &s.decision),
            Some(Decision::OrderReplacement { .. })
        ));
        assert_eq!(s.action_space().player, Some(PlayerId(0)));
        assert_eq!(s.action_space().actions.len(), 2);
        s.step_action(first);
        let p = s.battlefield_permanents_named(0, "Slumbering Trudge")[0];
        assert_eq!(counters_of(&s, p, CounterKind::Stun), 1);
        assert!(tapped(&s, p));
    }
}

#[test]
fn embrace_the_paradox_puts_a_drawn_land_after_the_land_play() {
    use crate::support::{
        game::{move_to_hand, pin_top},
        play::{choose, play_land, resolve_top, select_card},
    };
    let mut s = response_priority_setup(&["Embrace the Paradox", "Gray Ogre"]);
    play_land(&mut s, "Plains");
    let spell = move_to_hand(&mut s, "Embrace the Paradox");
    let top = pin_top(&mut s, &["Forest", "Island", "Gray Ogre"]);
    cast_card(&mut s, spell);
    resolve_top(&mut s);

    let mut declined = s.clone();
    choose(&mut declined, |a| matches!(a, Action::Decline { .. }));
    assert_eq!(declined.zone_size(0, ZoneType::Hand), 3);

    select_card(&mut s, top[0]);
    assert_eq!(s.zone_size(0, ZoneType::Hand), 2);
    assert_eq!(zone_of(&s, top[0]), Some(ZoneType::Battlefield));
    let forest = s.battlefield_permanents_named(0, "Forest")[0];
    assert!(permanent(&s, forest).tapped);
}

#[test]
fn stress_dream_looks_without_a_target_but_not_after_its_target_leaves() {
    use crate::support::{
        game::move_to_hand,
        inspect::library,
        play::{choose, resolve_top, select_card},
    };
    let mut s = response_priority_setup(&["Stress Dream", "Gray Ogre", "Unsummon"]);
    let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
    let dream = move_to_hand(&mut s, "Stress Dream");
    let bounce = move_from_library(&mut s, 1, "Unsummon", ZoneType::Hand);
    let before = library(&s, 0);
    let [other, selected] = before[before.len() - 2..] else {
        unreachable!()
    };
    cast_card(&mut s, dream);

    let mut no_target = s.clone();
    choose(&mut no_target, |a| matches!(a, Action::Decline { .. }));
    resolve_top(&mut no_target);
    select_card(&mut no_target, selected);
    assert_eq!(zone_of(&no_target, selected), Some(ZoneType::Hand));
    assert_eq!(library(&no_target, 0)[0], other);
    assert_eq!(
        no_target.battlefield_permanents_named(1, "Gray Ogre"),
        [ogre]
    );

    let mut hit = s.clone();
    assert!(hit.choose_target(Target::Permanent(ogre)));
    resolve_top(&mut hit);
    select_card(&mut hit, selected);
    assert!(hit.battlefield_permanents_named(1, "Gray Ogre").is_empty());
    assert_eq!(zone_of(&hit, selected), Some(ZoneType::Hand));

    assert!(s.choose_target(Target::Permanent(ogre)));
    s.pass_priority();
    cast_card(&mut s, bounce);
    resolve_top(&mut s);
    resolve_top(&mut s);
    assert_eq!(library(&s, 0), before);
    assert_eq!(s.zone_size(0, ZoneType::Hand), 0);
}

#[test]
fn stress_dream_and_visionarys_dance_take_the_only_library_card() {
    use crate::support::{
        game::move_to_hand,
        inspect::library,
        play::{activate_card, resolve_top},
    };
    for name in ["Stress Dream", "Visionary's Dance"] {
        let mut s = response_priority_setup(&[name]);
        let card = move_to_hand(&mut s, name);
        limit_library(&mut s, 0, 1);
        let last = library(&s, 0)[0];
        if name == "Stress Dream" {
            cast_card(&mut s, card);
        } else {
            activate_card(&mut s, card, 0);
            assert_eq!(zone_of(&s, card), Some(ZoneType::Graveyard));
        }
        resolve_top(&mut s);
        assert_eq!(zone_of(&s, last), Some(ZoneType::Hand), "{name}");
        assert!(library(&s, 0).is_empty());
    }
}

#[test]
fn visionarys_dance_casts_for_two_tokens_or_discards_for_a_private_pick() {
    use crate::support::{
        game::move_to_hand,
        inspect::{keywords, library},
        play::{activate_card, resolve_top, select_card},
    };
    let mut s = response_priority_setup(&["Visionary's Dance"]);
    let dance = move_to_hand(&mut s, "Visionary's Dance");
    let mut cast = s.clone();
    cast_card(&mut cast, dance);
    resolve_top(&mut cast);
    let elementals = cast.battlefield_permanents_named(0, "Elemental Token");
    assert_eq!(elementals.len(), 2);
    for elemental in elementals {
        let characteristics = cast.game().characteristics(elemental);
        assert_eq!((characteristics.power, characteristics.toughness), (3, 3));
        assert!(keywords(&cast, elemental).has(Keyword::Flying));
    }

    let top = library(&s, 0);
    let [other, selected] = top[top.len() - 2..] else {
        unreachable!()
    };
    let def = s.game().state[selected].definition_id;
    activate_card(&mut s, dance, 0);
    assert_eq!(zone_of(&s, dance), Some(ZoneType::Graveyard));
    resolve_top(&mut s);
    select_card(&mut s, selected);
    assert_eq!(zone_of(&s, selected), Some(ZoneType::Hand));
    assert_eq!(zone_of(&s, other), Some(ZoneType::Graveyard));
    assert!(!s.game().state.players[0].known_hand.contains_key(&def));
}

#[test]
fn borrowed_knowledge_mode_one_fizzles_and_mode_two_draws_discarded_count() {
    use crate::support::{
        game::{move_to_hand, pin_top},
        inspect::hand,
        play::{choose_mode, resolve_top},
    };

    let mut s =
        response_priority_setup(&["Borrowed Knowledge", "Crystal Barricade", "Necrodominance"]);
    s.game_mut().skip_trivial = false;
    let spell = move_to_hand(&mut s, "Borrowed Knowledge");
    let discarded = move_to_hand(&mut s, "Mountain");
    for name in ["Plains", "Island"] {
        move_from_library(&mut s, 1, name, ZoneType::Hand);
    }
    let draws = pin_top(&mut s, &["Forest", "Swamp"]);
    cast_card(&mut s, spell);

    let mut opponent_count = s.clone();
    choose_mode(&mut opponent_count, 0);
    assert!(opponent_count.choose_target(Target::Player(PlayerId(1))));
    let mut illegal = opponent_count.clone();
    illegal.force_permanent_on_battlefield(1, "Crystal Barricade");
    resolve_top(&mut illegal);
    assert_eq!(hand(&illegal, 0), [discarded]);
    assert_eq!(zone_of(&illegal, draws[0]), Some(ZoneType::Library));

    resolve_top(&mut opponent_count);
    assert_eq!(
        zone_of(&opponent_count, discarded),
        Some(ZoneType::Graveyard)
    );
    assert_eq!(hand(&opponent_count, 0).len(), 2);
    assert!(draws
        .iter()
        .all(|&id| zone_of(&opponent_count, id) == Some(ZoneType::Hand)));

    s.force_permanent_on_battlefield(0, "Necrodominance");
    choose_mode(&mut s, 1);
    resolve_top(&mut s);
    assert_eq!(zone_of(&s, discarded), Some(ZoneType::Exile));
    assert_eq!(zone_of(&s, draws[0]), Some(ZoneType::Hand));
    assert_eq!(hand(&s, 0).len(), 1);
}

#[test]
fn steal_the_show_target_selects_discards_and_draws_only_that_many() {
    use crate::support::{
        game::move_to_hand,
        inspect::{hand, library},
        play::{choose, resolve_top, selection_command},
    };

    let mut s = response_priority_setup(&["Steal the Show", "Necrodominance", "Gray Ogre"]);
    s.force_permanent_on_battlefield(1, "Necrodominance");
    let spell = move_to_hand(&mut s, "Steal the Show");
    let discarded = move_from_library(&mut s, 1, "Gray Ogre", ZoneType::Hand);
    let kept = move_from_library(&mut s, 1, "Forest", ZoneType::Hand);
    let before = library(&s, 1);
    cast_card(&mut s, spell);
    assert!(s.choose_target(Target::Player(PlayerId(1))));
    resolve_top(&mut s);
    assert_eq!(s.action_space().player, Some(PlayerId(1)));

    let mut zero = s.clone();
    choose(&mut zero, |a| matches!(a, Action::Decline { .. }));
    assert_eq!(library(&zero, 1), before);
    assert_eq!(hand(&zero, 1).len(), 2);

    let command = selection_command(&s, discarded);
    s.assert_exact_restore(|s| {
        s.game_mut().execute_semantic_command(&command).unwrap();
    });
    choose(&mut s, |a| matches!(a, Action::Decline { .. }));
    assert_eq!(zone_of(&s, discarded), Some(ZoneType::Exile));
    assert_eq!(zone_of(&s, kept), Some(ZoneType::Hand));
    assert_eq!(library(&s, 1), before[..before.len() - 1]);
    assert_eq!(hand(&s, 1).len(), 2);
    assert!(hand(&s, 0).is_empty());
}

#[test]
fn steal_the_show_both_modes_count_a_spell_discarded_to_your_graveyard() {
    use crate::support::{
        game::move_to_hand,
        play::{choose_mode, resolve_top, select_card},
    };

    let mut s =
        response_priority_setup(&["Steal the Show", "Lightning Bolt", "Unsummon", "Hill Giant"]);
    s.game_mut().skip_trivial = false;
    let target = s.force_permanent_on_battlefield(1, "Hill Giant");
    let spell = move_to_hand(&mut s, "Steal the Show");
    let discarded = move_to_hand(&mut s, "Lightning Bolt");
    let kept = move_to_hand(&mut s, "Forest");
    move_from_library(&mut s, 0, "Unsummon", ZoneType::Graveyard);
    move_from_library(&mut s, 0, "Island", ZoneType::Graveyard);
    cast_card(&mut s, spell);
    choose_mode(&mut s, 0);
    choose_mode(&mut s, 1);
    assert!(s.choose_target(Target::Player(PlayerId(0))));
    assert!(s.choose_target(Target::Permanent(target)));
    resolve_top(&mut s);
    select_card(&mut s, discarded);
    crate::support::play::choose(&mut s, |a| matches!(a, Action::Decline { .. }));
    assert_eq!(zone_of(&s, discarded), Some(ZoneType::Graveyard));
    assert_eq!(zone_of(&s, kept), Some(ZoneType::Hand));
    assert_eq!(permanent(&s, target).damage, 2);
}

#[test]
fn colossus_of_the_blood_age_etb_drain_and_dies_discard_zero_or_many() {
    use crate::support::{
        game::{move_to_hand, pin_top},
        inspect::hand,
        play::{choose, enter_and_settle, resolve_top, select_card},
    };

    let mut s = response_priority_setup(&["Colossus of the Blood Age", "Lightning Bolt", "Island"]);
    s.game_mut().skip_trivial = false;
    let source = enter_and_settle(&mut s, "Colossus of the Blood Age");
    assert_eq!((s.life(0), s.life(1)), (23, 17));
    let first = move_to_hand(&mut s, "Lightning Bolt");
    let second = move_to_hand(&mut s, "Island");
    let draws = pin_top(&mut s, &["Forest", "Swamp", "Mountain"]);

    crate::support::game::move_card(&mut s, source, ZoneType::Graveyard);
    s.game_mut().scenario_refresh_priority().unwrap();
    s.pass_priority();
    resolve_top(&mut s);
    assert_eq!(s.action_space().player, Some(PlayerId(0)));
    let mut zero = s.clone();
    choose(&mut zero, |a| matches!(a, Action::Decline { .. }));
    assert_eq!(
        hand(&zero, 0),
        [first, second, crate::support::inspect::now(&zero, draws[0])]
    );
    assert_eq!(zone_of(&zero, draws[1]), Some(ZoneType::Library));

    select_card(&mut s, first);
    select_card(&mut s, second);
    assert_eq!(zone_of(&s, first), Some(ZoneType::Graveyard));
    assert_eq!(zone_of(&s, second), Some(ZoneType::Graveyard));
    assert_eq!(
        hand(&s, 0),
        draws
            .iter()
            .map(|&id| crate::support::inspect::now(&s, id))
            .collect::<Vec<_>>()
    );
}

#[test]
fn mind_roots_uses_its_discarded_land_even_when_redirected_to_exile() {
    use crate::support::{
        game::move_to_hand,
        inspect::permanent_of,
        play::{choose, resolve_top, select_card},
    };

    for redirected in [false, true] {
        let mut s = response_priority_setup(&["Mind Roots", "Necrodominance", "Gray Ogre"]);
        s.game_mut().skip_trivial = false;
        let unrelated = move_from_library(&mut s, 1, "Island", ZoneType::Graveyard);
        if redirected {
            s.force_permanent_on_battlefield(1, "Necrodominance");
        }
        let spell = move_to_hand(&mut s, "Mind Roots");
        let land = move_from_library(&mut s, 1, "Forest", ZoneType::Hand);
        let creature = move_from_library(&mut s, 1, "Gray Ogre", ZoneType::Hand);
        cast_card(&mut s, spell);
        assert!(s.choose_target(Target::Player(PlayerId(1))));
        resolve_top(&mut s);
        assert_eq!(s.action_space().player, Some(PlayerId(1)));
        select_card(&mut s, land);
        select_card(&mut s, creature);

        assert_eq!(s.action_space().player, Some(PlayerId(0)));
        let discard_zone = if redirected {
            ZoneType::Exile
        } else {
            ZoneType::Graveyard
        };
        assert_eq!(zone_of(&s, land), Some(discard_zone));
        assert_eq!(zone_of(&s, creature), Some(discard_zone));

        let mut declined = s.clone();
        choose(&mut declined, |a| matches!(a, Action::Decline { .. }));
        assert_eq!(zone_of(&declined, land), Some(discard_zone));

        let land = crate::support::inspect::now(&s, land);
        select_card(&mut s, land);
        let entered = permanent(&s, permanent_of(&s, land).unwrap());
        assert_eq!(entered.controller, PlayerId(0));
        assert!(entered.tapped);
        assert_eq!(zone_of(&s, creature), Some(discard_zone));
        assert_eq!(zone_of(&s, unrelated), Some(ZoneType::Graveyard));
    }
}

#[test]
fn planar_engineering_searches_after_sacrificing_as_many_lands_as_possible() {
    use crate::support::{
        game::{move_to_hand, pin_top},
        inspect::{library, permanent_of},
        play::{choose, resolve_top, select_card, spend_colorless},
    };

    for land_count in [0, 1, 3] {
        let mut s = five_color_setup(&["Planar Engineering", "Gray Ogre"]);
        s.game_mut().skip_trivial = false;
        let lands: Vec<_> = ["Mountain", "Plains", "Swamp"]
            .into_iter()
            .take(land_count)
            .map(|name| {
                let id = s.force_permanent_on_battlefield(0, name);
                card_of(&s, id)
            })
            .collect();
        let creature = s.force_permanent_on_battlefield(0, "Gray Ogre");
        let spell = move_to_hand(&mut s, "Planar Engineering");
        let basics = pin_top(&mut s, &["Forest", "Island", "Mountain", "Plains"]);
        cast_card(&mut s, spell);
        spend_colorless(&mut s);
        resolve_top(&mut s);
        if land_count == 3 {
            select_card(&mut s, lands[0]);
            assert_eq!(zone_of(&s, lands[0]), Some(ZoneType::Battlefield));
            select_card(&mut s, lands[1]);
            assert_eq!(zone_of(&s, lands[2]), Some(ZoneType::Battlefield));
        }
        for &land in lands.iter().take(2) {
            assert_eq!(zone_of(&s, land), Some(ZoneType::Graveyard));
        }
        assert_eq!(
            zone_of(&s, card_of(&s, creature)),
            Some(ZoneType::Battlefield)
        );

        let before_shuffle = library(&s, 0);
        let mut fail_to_find = s.clone();
        choose(&mut fail_to_find, |a| matches!(a, Action::Decline { .. }));
        assert_eq!(zone_of(&fail_to_find, spell), Some(ZoneType::Graveyard));
        assert_ne!(library(&fail_to_find, 0), before_shuffle);
        for &land in &basics {
            assert_eq!(zone_of(&fail_to_find, land), Some(ZoneType::Library));
            select_card(&mut s, land);
        }
        assert_eq!(zone_of(&s, spell), Some(ZoneType::Graveyard));
        for &land in &basics {
            assert!(permanent(&s, permanent_of(&s, land).unwrap()).tapped);
        }
    }
}

#[test]
fn pox_plague_rounds_per_player_and_commits_each_batch_together() {
    use crate::support::{
        game::move_to_hand,
        inspect::hand,
        play::{resolve_top, select_card},
    };
    use managym::{agent::action::ActionSpaceKind, state::permanent::CounterKind};

    for (opponent_count, replace) in [(3, false), (1, false), (3, true)] {
        let mut s = five_color_setup(&["Pox Plague", "Darksteel Colossus"]);
        s.game_mut().skip_trivial = false;
        s.set_player_mana_pool(0, "BBBBB");
        s.game_mut().scenario_set_life(PlayerId(0), 5);
        s.game_mut()
            .scenario_set_life(PlayerId(1), if opponent_count == 1 { 1 } else { 5 });
        let spell = move_to_hand(&mut s, "Pox Plague");
        let mut discards = Vec::new();
        let mut boards = Vec::new();
        for (player, land_count, hand_count) in [(0, 5, 3), (1, opponent_count, opponent_count)] {
            boards.push(
                (0..land_count)
                    .map(|index| {
                        let permanent = if replace && player == 0 && index == 0 {
                            let colossus =
                                s.force_permanent_on_battlefield(player, "Darksteel Colossus");
                            s.game_mut().state.permanents[colossus]
                                .as_mut()
                                .unwrap()
                                .change_counters(CounterKind::Finality, 1);
                            colossus
                        } else {
                            s.force_permanent_on_battlefield(
                                player,
                                ["Swamp", "Plains", "Mountain", "Island", "Forest"][index],
                            )
                        };
                        card_of(&s, permanent)
                    })
                    .collect::<Vec<_>>(),
            );
            let forest = move_from_library(&mut s, player, "Forest", ZoneType::Hand);
            if hand_count == 3 {
                move_from_library(&mut s, player, "Mountain", ZoneType::Hand);
                move_from_library(&mut s, player, "Island", ZoneType::Hand);
            }
            discards.push(forest);
        }
        cast_card(&mut s, spell);
        resolve_top(&mut s);
        assert_eq!(
            (s.life(0), s.life(1)),
            (3, if opponent_count == 1 { 1 } else { 3 })
        );
        assert_eq!(
            s.action_space().player,
            Some(PlayerId(0)),
            "{opponent_count} {replace}: {:?}",
            s.action_space()
        );
        select_card(&mut s, discards[0]);
        if opponent_count == 3 {
            assert_eq!(s.action_space().player, Some(PlayerId(1)));
            assert_eq!(zone_of(&s, discards[0]), Some(ZoneType::Hand));
            select_card(&mut s, discards[1]);
        }
        assert_eq!(hand(&s, 0).len(), 2);
        assert_eq!(hand(&s, 1).len(), if opponent_count == 1 { 1 } else { 2 });
        assert_eq!(zone_of(&s, discards[0]), Some(ZoneType::Graveyard));
        assert_eq!(s.action_space().player, Some(PlayerId(0)));
        select_card(&mut s, boards[0][1]);
        select_card(&mut s, boards[0][0]);
        if opponent_count == 3 {
            assert_eq!(s.action_space().player, Some(PlayerId(1)));
            assert_eq!(zone_of(&s, discards[1]), Some(ZoneType::Graveyard));
            assert_eq!(zone_of(&s, boards[0][1]), Some(ZoneType::Battlefield));
            select_card(&mut s, boards[1][0]);
        }
        if replace {
            assert_eq!(s.action_space().kind, ActionSpaceKind::Modal);
            assert_eq!(s.action_space().player, Some(PlayerId(0)));
            for card in [boards[0][0], boards[0][1], boards[1][0]] {
                assert_eq!(zone_of(&s, card), Some(ZoneType::Battlefield));
            }
            s.assert_exact_restore(|s| s.step_action(0));
            assert!(matches!(
                zone_of(&s, boards[0][0]),
                Some(ZoneType::Exile | ZoneType::Library)
            ));
        } else {
            assert_eq!(zone_of(&s, boards[0][0]), Some(ZoneType::Graveyard));
        }
        assert_eq!(zone_of(&s, spell), Some(ZoneType::Graveyard));
        assert_eq!(zone_of(&s, boards[0][1]), Some(ZoneType::Graveyard));
        for &card in &boards[0][2..] {
            assert_eq!(zone_of(&s, card), Some(ZoneType::Battlefield));
        }
        assert_eq!(
            zone_of(&s, boards[1][0]),
            Some(if opponent_count == 1 {
                ZoneType::Battlefield
            } else {
                ZoneType::Graveyard
            })
        );
    }
}

#[test]
fn end_of_the_hunt_opponent_chooses_among_greatest_mv_ties() {
    use crate::support::{
        game::{move_to_hand, put_onto_battlefield},
        inspect::offered_cards,
        play::{resolve_top, select_card, spend_colorless},
    };

    let mut s = five_color_setup(&[
        "End of the Hunt",
        "Gray Ogre",
        "Hill Giant",
        "Chandra, Torch of Defiance",
        "Darksteel Colossus",
        "Omniscience",
    ]);
    let lower = s.force_permanent_on_battlefield(1, "Gray Ogre");
    let giant = s.force_permanent_on_battlefield(1, "Hill Giant");
    let chandra = put_onto_battlefield(&mut s, 1, "Chandra, Torch of Defiance");
    let own_higher = s.force_permanent_on_battlefield(0, "Darksteel Colossus");
    let wrong_type = s.force_permanent_on_battlefield(1, "Omniscience");
    let spell = move_to_hand(&mut s, "End of the Hunt");
    cast_card(&mut s, spell);
    assert!(s.choose_target(Target::Player(PlayerId(1))));
    spend_colorless(&mut s);
    resolve_top(&mut s);

    let giant = card_of(&s, giant);
    let chandra = card_of(&s, chandra);
    assert_eq!(s.action_space().player, Some(PlayerId(1)));
    let offers = offered_cards(&s);
    assert_eq!(offers.len(), 2);
    assert!(offers.contains(&giant) && offers.contains(&chandra));
    for (chosen, other) in [(giant, chandra), (chandra, giant)] {
        let mut branch = s.clone();
        select_card(&mut branch, chosen);
        assert_eq!(zone_of(&branch, chosen), Some(ZoneType::Exile));
        for card in [
            other,
            card_of(&s, lower),
            card_of(&s, own_higher),
            card_of(&s, wrong_type),
        ] {
            assert_eq!(zone_of(&branch, card), Some(ZoneType::Battlefield));
        }
    }
}

#[test]
fn erode_destroys_and_controller_searches_or_fizzles_without_search() {
    use crate::support::{
        game::{move_to_hand, put_onto_battlefield},
        inspect::{library, offered_cards, permanent_of},
        play::{choose, resolve_top, select_card},
    };
    use managym::agent::action::ActionSpaceKind;

    let mut s = five_color_setup(&[
        "Erode",
        "Chandra, Torch of Defiance",
        "Unsummon",
        "Hill Giant",
    ]);
    s.game_mut().skip_trivial = false;
    let target = put_onto_battlefield(&mut s, 1, "Chandra, Torch of Defiance");
    let target_card = card_of(&s, target);
    let spell = move_to_hand(&mut s, "Erode");
    let before = library(&s, 1);
    let caster_library = library(&s, 0);
    cast_card(&mut s, spell);
    assert!(s.choose_target(Target::Permanent(target)));
    resolve_top(&mut s);
    assert_eq!(zone_of(&s, target_card), Some(ZoneType::Graveyard));
    assert_eq!(s.action_space().kind, ActionSpaceKind::PayOrNot);
    assert_eq!(s.action_space().player, Some(PlayerId(1)));

    let mut declined = s.clone();
    choose(&mut declined, |a| matches!(a, Action::Decline { .. }));
    assert_eq!(library(&declined, 1), before);

    choose(&mut s, |a| matches!(a, Action::PayCost { .. }));
    assert_eq!(s.action_space().player, Some(PlayerId(1)));
    let basics = offered_cards(&s);
    assert!(!basics.is_empty());
    assert!(basics.iter().all(|card| before.contains(card)));
    let found = basics[0];
    select_card(&mut s, found);
    let land = permanent(&s, permanent_of(&s, found).unwrap());
    assert!(land.tapped);
    assert_eq!(land.controller, PlayerId(1));
    assert_eq!(library(&s, 0), caster_library);

    let mut s = five_color_setup(&["Erode", "Unsummon", "Hill Giant"]);
    s.game_mut().skip_trivial = false;
    let giant = s.force_permanent_on_battlefield(1, "Hill Giant");
    let giant_card = card_of(&s, giant);
    let spell = move_to_hand(&mut s, "Erode");
    let bounce = move_from_library(&mut s, 1, "Unsummon", ZoneType::Hand);
    let before = library(&s, 1);
    cast_card(&mut s, spell);
    assert!(s.choose_target(Target::Permanent(giant)));
    s.pass_priority();
    cast_card(&mut s, bounce);
    assert!(s.choose_target(Target::Permanent(giant)));
    resolve_top(&mut s);
    assert_eq!(zone_of(&s, giant_card), Some(ZoneType::Hand));
    resolve_top(&mut s);
    assert_eq!(zone_of(&s, spell), Some(ZoneType::Graveyard));
    assert_eq!(s.action_space().kind, ActionSpaceKind::Priority);
    assert_eq!(library(&s, 1), before);
}

#[test]
fn dinas_guidance_reveals_before_destination_and_shuffles_even_on_miss() {
    use crate::support::{
        game::move_to_hand,
        inspect::{library, offered_cards},
        play::{choose, choose_mode, resolve_top, select_card},
    };
    use managym::agent::action::ActionSpaceKind;

    let mut s = response_priority_setup(&["Dina's Guidance", "Gray Ogre", "Hill Giant"]);
    let spell = move_to_hand(&mut s, "Dina's Guidance");
    let before = library(&s, 0);
    cast_card(&mut s, spell);
    resolve_top(&mut s);
    let offers = offered_cards(&s);
    assert_eq!(
        offers
            .iter()
            .copied()
            .collect::<std::collections::BTreeSet<_>>(),
        before
            .iter()
            .copied()
            .filter(|&card| {
                matches!(
                    s.game().state[card].name.as_str(),
                    "Gray Ogre" | "Hill Giant"
                )
            })
            .collect::<std::collections::BTreeSet<_>>()
    );

    let mut miss = s.clone();
    choose(&mut miss, |a| matches!(a, Action::Decline { .. }));
    assert_ne!(library(&miss, 0), before);
    assert_eq!(library(&miss, 0).len(), before.len());
    assert_eq!(zone_of(&miss, spell), Some(ZoneType::Graveyard));

    let found = offers[0];
    let definition = s.game().state[found].definition_id;
    let cursor = s.game().state.events.len();
    select_card(&mut s, found);
    assert!(s
        .game()
        .state
        .events
        .iter()
        .skip(cursor)
        .any(|event| matches!(
            event,
            managym::flow::event::GameEvent::CardRevealed {
                owner: PlayerId(0), definition: shown
            } if *shown == definition
        )));
    assert_eq!(s.action_space().kind, ActionSpaceKind::Modal);
    assert_eq!(s.action_space().player, Some(PlayerId(0)));
    assert_eq!(library(&s, 0), before);
    let remaining: Vec<_> = before.into_iter().filter(|&card| card != found).collect();

    for (mode, destination) in [(0, ZoneType::Hand), (1, ZoneType::Graveyard)] {
        let mut branch = s.clone();
        branch.assert_exact_restore(|s| choose_mode(s, mode));
        assert_eq!(zone_of(&branch, found), Some(destination));
        assert_ne!(library(&branch, 0), remaining);
        assert_eq!(library(&branch, 0).len(), remaining.len());
        if destination == ZoneType::Hand {
            assert_eq!(
                branch.game().state.players[0].known_hand.get(&definition),
                Some(&1)
            );
        }
    }
}

#[test]
fn flow_state_takes_two_only_with_both_types_and_orders_the_private_remainder() {
    use crate::support::{
        game::{move_to_hand, pin_top},
        inspect::{hand, library, now, offered_cards},
        play::{resolve_top, select_card},
    };

    for (instant, sorcery, short) in [
        (false, false, false),
        (true, false, false),
        (false, true, false),
        (true, true, false),
        (true, true, true),
    ] {
        let mut s = response_priority_setup(&["Flow State", "Unsummon", "Divination"]);
        let spell = move_to_hand(&mut s, "Flow State");
        for (present, name) in [(instant, "Unsummon"), (sorcery, "Divination")] {
            if present {
                move_from_library(&mut s, 0, name, ZoneType::Graveyard);
                move_from_library(&mut s, 0, name, ZoneType::Graveyard);
            }
        }
        let top = pin_top(&mut s, &["Forest", "Plains", "Island", "Swamp"]);
        if short {
            limit_library(&mut s, 0, 1);
            let last = library(&s, 0)[0];
            cast_card(&mut s, spell);
            resolve_top(&mut s);
            assert_eq!(zone_of(&s, last), Some(ZoneType::Hand));
            assert!(library(&s, 0).is_empty());
            continue;
        }

        cast_card(&mut s, spell);
        resolve_top(&mut s);

        assert_eq!(offered_cards(&s), top[..3]);
        select_card(&mut s, top[0]);
        assert_eq!(offered_cards(&s), top[1..3]);
        if instant && sorcery {
            assert!(hand(&s, 0).is_empty(), "both picks precede the move");
            select_card(&mut s, top[2]);
            assert_eq!(zone_of(&s, top[2]), Some(ZoneType::Hand));
            assert_eq!(library(&s, 0)[0], now(&s, top[1]));
            assert_eq!(hand(&s, 0).len(), 2);
        } else {
            assert_eq!(zone_of(&s, top[0]), Some(ZoneType::Hand));
            for (first, second) in [(top[1], top[2]), (top[2], top[1])] {
                let mut branch = s.clone();
                select_card(&mut branch, first);
                assert_eq!(
                    &library(&branch, 0)[..2],
                    &[now(&branch, second), now(&branch, first)]
                );
            }
            select_card(&mut s, top[2]);
            assert_eq!(hand(&s, 0).len(), 1);
        }
        assert!(s.game().state.players[0].known_hand.is_empty());
        assert_eq!(library(&s, 0).last(), Some(&top[3]));
    }
}

#[test]
fn divergent_equation_pays_double_x_and_exiles_only_on_resolution() {
    use crate::support::{
        game::move_to_hand,
        inspect::{offered_targets, top_spell},
        play::{choose, choose_mode, resolve_top},
    };

    let mut s =
        response_priority_setup(&["Divergent Equation", "Unsummon", "Divination", "Gray Ogre"]);
    s.game_mut().skip_trivial = false;
    let spell = move_to_hand(&mut s, "Divergent Equation");
    let instant = move_from_library(&mut s, 0, "Unsummon", ZoneType::Graveyard);
    let sorcery = move_from_library(&mut s, 0, "Divination", ZoneType::Graveyard);
    let third = move_from_library(&mut s, 0, "Divergent Equation", ZoneType::Graveyard);
    let creature = move_from_library(&mut s, 0, "Gray Ogre", ZoneType::Graveyard);
    let other = move_from_library(&mut s, 1, "Unsummon", ZoneType::Graveyard);
    only_pool(&mut s, "CCCCU");
    cast_card(&mut s, spell);
    assert!(!s
        .action_space()
        .actions
        .iter()
        .any(|a| { matches!(a, Action::ChooseMode { mode: 3, .. }) }));

    let mut zero = s.clone();
    choose_mode(&mut zero, 0);
    assert!(top_spell(&zero).answers.chosen.is_empty());
    resolve_top(&mut zero);
    assert_eq!(zone_of(&zero, spell), Some(ZoneType::Exile));
    assert_eq!(zone_of(&zero, instant), Some(ZoneType::Graveyard));

    choose_mode(&mut s, 2);
    let offered = offered_targets(&s);
    assert_eq!(offered.len(), 3);
    for card in [instant, sorcery, third] {
        assert!(offered.contains(&Target::GraveyardCard(card)));
    }
    assert!(s.choose_target(Target::GraveyardCard(instant)));
    assert!(!offered_targets(&s).contains(&Target::GraveyardCard(instant)));

    let mut fewer = s.clone();
    choose(&mut fewer, |a| matches!(a, Action::Decline { .. }));
    fewer.game_mut().move_object(instant, ZoneType::Exile);
    resolve_top(&mut fewer);
    assert_eq!(zone_of(&fewer, spell), Some(ZoneType::Graveyard));

    assert!(s.choose_target(Target::GraveyardCard(sorcery)));
    let on_stack = top_spell(&s);
    assert_eq!(
        (
            on_stack.x,
            on_stack.spent.total(),
            on_stack.answers.chosen.len()
        ),
        (2, 5, 2)
    );
    let mut partial = s.clone();
    partial.game_mut().move_object(instant, ZoneType::Exile);
    resolve_top(&mut partial);
    assert_eq!(zone_of(&partial, spell), Some(ZoneType::Exile));
    assert_eq!(zone_of(&partial, sorcery), Some(ZoneType::Hand));
    assert_eq!(zone_of(&partial, instant), Some(ZoneType::Exile));

    resolve_top(&mut s);
    for card in [instant, sorcery] {
        assert_eq!(zone_of(&s, card), Some(ZoneType::Hand));
    }
    for card in [creature, third, other] {
        assert_eq!(zone_of(&s, card), Some(ZoneType::Graveyard));
    }
    assert_eq!(zone_of(&s, spell), Some(ZoneType::Exile));
}

#[test]
fn mind_into_matter_draws_x_and_puts_mv_at_most_x_including_x_card() {
    use crate::support::{
        game::{move_to_hand, pin_top},
        inspect::{hand, now, offered_cards},
        play::{choose, choose_mode, resolve_top, selection_command},
    };

    let mut s = response_priority_setup(&[
        "Mind into Matter",
        "Pterafractyl",
        "Hedron Archive",
        "Serra Angel",
        "Unsummon",
    ]);
    s.game_mut().skip_trivial = false;
    let spell = move_to_hand(&mut s, "Mind into Matter");
    let angel = move_to_hand(&mut s, "Serra Angel");
    let [x_card, forest, artifact, instant, next] = pin_top(
        &mut s,
        &[
            "Pterafractyl",
            "Forest",
            "Hedron Archive",
            "Unsummon",
            "Island",
        ],
    )[..] else {
        unreachable!()
    };
    only_pool(&mut s, "CCCCGU");
    cast_card(&mut s, spell);
    choose_mode(&mut s, 4);
    resolve_top(&mut s);
    assert_eq!(hand(&s, 0).len(), 5);
    assert_eq!(zone_of(&s, next), Some(ZoneType::Library));
    let offered = offered_cards(&s);
    assert_eq!(offered.len(), 3);
    for card in [x_card, forest, artifact] {
        assert!(offered.contains(&now(&s, card)));
    }

    let mut declined = s.clone();
    choose(&mut declined, |a| matches!(a, Action::Decline { .. }));
    assert_eq!(hand(&declined, 0).len(), 5);
    assert!(declined.game().state.players[0].known_hand.is_empty());

    let command = selection_command(&s, now(&s, artifact));
    s.assert_exact_restore(|s| {
        s.game_mut().execute_semantic_command(&command).unwrap();
    });
    let archive = s.battlefield_permanents_named(0, "Hedron Archive")[0];
    assert!(permanent(&s, archive).tapped);
    for card in [x_card, angel, instant, forest] {
        assert_eq!(zone_of(&s, card), Some(ZoneType::Hand));
    }
}

#[test]
fn page_loose_leaf_discards_a_namesake_and_reveals_to_the_first_spell() {
    use crate::support::{
        game::{clear_summoning_sickness, move_to_hand, pin_top},
        inspect::{hand, library, now, tapped},
        play::{activate, resolve_top, tap_for_mana},
    };
    use managym::state::mana::Mana;

    for first_spell in [Some("Unsummon"), Some("Divination"), None] {
        let mut names = vec!["Page, Loose Leaf", "Runeclaw Bear"];
        names.extend(first_spell);
        let mut s = response_priority_setup(&names);
        let page = s.force_permanent_on_battlefield(0, "Page, Loose Leaf");
        let other_name = move_to_hand(&mut s, "Runeclaw Bear");
        s.set_player_mana_pool(0, "");
        let can_activate = |s: &Scenario| {
            s.action_space().actions.iter().any(
                |a| matches!(a, Action::ActivateAbility { permanent, .. } if *permanent == page),
            )
        };
        s.game_mut().scenario_refresh_priority().unwrap();
        assert!(!can_activate(&s));
        let mut prefix = vec!["Island", "Mountain"];
        prefix.extend(first_spell);
        prefix.push("Forest");
        let pinned = pin_top(&mut s, &prefix);

        clear_summoning_sickness(&mut s, page);
        s.allow_priority_floats();
        s.game_mut().scenario_refresh_priority().unwrap();
        tap_for_mana(&mut s, page);
        assert!(tapped(&s, page));
        assert_eq!(
            s.game().state.players[0].mana_pool.mana(),
            &Mana::parse("C")
        );
        assert!(s.game().state.stack_objects.is_empty());
        let duplicate = move_to_hand(&mut s, "Page, Loose Leaf");
        let before = library(&s, 0);
        activate(&mut s, page, 0);
        assert_eq!(zone_of(&s, duplicate), Some(ZoneType::Graveyard));
        assert_eq!(hand(&s, 0), [other_name]);
        resolve_top(&mut s);

        let after = library(&s, 0);
        if first_spell.is_some() {
            let revealed = now(&s, pinned[2]);
            assert_eq!(zone_of(&s, revealed), Some(ZoneType::Hand));
            let definition = s.game().state[revealed].definition_id;
            assert_eq!(
                s.game().state.players[0].known_hand.get(&definition),
                Some(&1)
            );
            assert!(after[..2].contains(&now(&s, pinned[0])));
            assert!(after[..2].contains(&now(&s, pinned[1])));
            assert_eq!(&after[2..], &before[..before.len() - 3]);
        } else {
            assert_eq!(hand(&s, 0), [other_name]);
            let mut remaining = after;
            remaining.sort_unstable();
            let mut starting: Vec<_> = before.into_iter().map(|card| now(&s, card)).collect();
            starting.sort_unstable();
            assert_eq!(remaining, starting);
        }
    }
}

#[test]
fn practiced_offense_independent_targets_keyword_choice_and_flashback() {
    use crate::support::{
        game::move_to_hand,
        inspect::{counters, keywords, now, top_spell},
        play::{choose_mode, resolve_top},
    };
    use managym::agent::action::ActionSpaceKind;

    let mut s = response_priority_setup(&[
        "Practiced Offense",
        "Runeclaw Bear",
        "Gray Ogre",
        "Unsummon",
    ]);
    s.game_mut().skip_trivial = false;
    let offense = move_to_hand(&mut s, "Practiced Offense");
    let bounce = move_from_library(&mut s, 1, "Unsummon", ZoneType::Hand);
    let own = s.force_permanent_on_battlefield(0, "Runeclaw Bear");
    let theirs = s.force_permanent_on_battlefield(1, "Gray Ogre");
    let second = s.force_permanent_on_battlefield(1, "Runeclaw Bear");
    let announce = |s: &mut Scenario, offense| {
        cast_card(s, offense);
        assert!(s.choose_target(Target::Player(PlayerId(1))));
        assert!(s.choose_target(Target::Permanent(own)));
        assert_eq!(s.action_space().kind, ActionSpaceKind::Priority);
    };
    only_pool(&mut s, "CCW");
    announce(&mut s, offense);
    assert_eq!(top_spell(&s).spent.total(), 3);

    let mut partial = s.clone();
    partial.set_player_mana_pool(1, "U");
    partial.pass_priority();
    cast_card(&mut partial, bounce);
    assert!(partial.choose_target(Target::Permanent(own)));
    resolve_top(&mut partial);
    resolve_top(&mut partial);
    assert_eq!(partial.action_space().kind, ActionSpaceKind::Priority);
    assert_eq!([theirs, second].map(|p| counters(&partial, p)), [1, 1]);
    assert_eq!(zone_of(&partial, offense), Some(ZoneType::Graveyard));

    resolve_top(&mut s);
    assert_eq!([theirs, second, own].map(|p| counters(&s, p)), [1, 1, 0]);
    choose_mode(&mut s, 0);
    assert!(keywords(&s, own).has(Keyword::DoubleStrike));
    assert!(!keywords(&s, own).has(Keyword::Lifelink));
    assert_eq!(zone_of(&s, offense), Some(ZoneType::Graveyard));

    only_pool(&mut s, "CW");
    let in_graveyard = now(&s, offense);
    announce(&mut s, in_graveyard);
    let spell = top_spell(&s);
    assert_eq!(spell.cast_from, Some(ZoneType::Graveyard));
    assert_eq!(spell.spent.total(), 2);
    assert_eq!(s.game().state[spell.object].mana_value_with_x(spell.x), 3);
    resolve_top(&mut s);
    choose_mode(&mut s, 1);
    assert_eq!([theirs, second, own].map(|p| counters(&s, p)), [2, 2, 0]);
    assert!(keywords(&s, own).has(Keyword::Lifelink));
    assert_eq!(zone_of(&s, offense), Some(ZoneType::Exile));
    s.advance_to_active_step(1, StepKind::Main);
    assert!(!keywords(&s, own).has(Keyword::DoubleStrike));
    assert!(!keywords(&s, own).has(Keyword::Lifelink));
}

#[test]
fn run_behind_attacking_discount_and_owner_top_or_bottom() {
    use crate::support::{
        game::{clear_summoning_sickness, move_to_hand},
        inspect::{library, library_top, now, offered_targets, top_spell},
        play::{attack_with, choose_mode, resolve_top},
    };
    use managym::agent::action::ActionSpaceKind;

    let mut s = response_priority_setup(&[
        "Run Behind",
        "Gray Ogre",
        "Hill Giant",
        "Thalia, Guardian of Thraben",
    ]);
    s.game_mut().skip_trivial = false;
    let run = move_to_hand(&mut s, "Run Behind");
    let attacker = s.force_permanent_on_battlefield(1, "Gray Ogre");
    let idle = s.force_permanent_on_battlefield(1, "Hill Giant");
    s.force_permanent_on_battlefield(1, "Thalia, Guardian of Thraben");
    s.advance_to_active_step(1, StepKind::DeclareAttackers);
    clear_summoning_sickness(&mut s, attacker);
    attack_with(&mut s, attacker);
    s.pass_priority();
    assert_eq!(s.action_space().player, Some(PlayerId(0)));

    let mut full_price = s.clone();
    only_pool(&mut full_price, "CCCCU");
    cast_card(&mut full_price, run);
    assert!(full_price.choose_target(Target::Permanent(idle)));
    assert_eq!(top_spell(&full_price).spent.total(), 5);
    let spell = top_spell(&full_price);
    assert_eq!(
        full_price.game().state[spell.object].mana_value_with_x(spell.x),
        4
    );

    only_pool(&mut s, "CCCU");
    cast_card(&mut s, run);
    assert_eq!(offered_targets(&s), [Target::Permanent(attacker)]);
    assert!(s.choose_target(Target::Permanent(attacker)));
    let spell = top_spell(&s);
    assert_eq!(spell.spent.total(), 4);
    assert_eq!(s.game().state[spell.object].mana_value_with_x(spell.x), 4);
    let card = card_of(&s, attacker);
    resolve_top(&mut s);
    assert_eq!(s.action_space().kind, ActionSpaceKind::Modal);
    assert_eq!(s.action_space().player, Some(PlayerId(1)));
    let mut bottom = s.clone();
    choose_mode(&mut s, 0);
    choose_mode(&mut bottom, 1);
    assert_eq!(library_top(&s, 1), now(&s, card));
    assert_eq!(library(&bottom, 1)[0], now(&bottom, card));
}

#[test]
fn stirring_honormancer_reads_creature_count_on_resolution() {
    use crate::support::{
        game::{move_to_hand, pin_top},
        inspect::offered_cards,
        play::{resolve_top, select_card},
    };

    for other_creatures in [0, 2] {
        let mut s = response_priority_setup(&["Stirring Honormancer", "Runeclaw Bear", "Unsummon"]);
        s.game_mut().skip_trivial = false;
        let rhino = move_to_hand(&mut s, "Stirring Honormancer");
        let bounce = move_from_library(&mut s, 1, "Unsummon", ZoneType::Hand);
        for _ in 0..other_creatures {
            s.force_permanent_on_battlefield(0, "Runeclaw Bear");
        }
        s.force_permanent_on_battlefield(1, "Runeclaw Bear");
        let top = pin_top(&mut s, &["Plains", "Island", "Swamp"]);
        only_pool(&mut s, "CCWWB");
        cast_card(&mut s, rhino);
        resolve_top(&mut s);
        let rhino = s.battlefield_permanents_named(0, "Stirring Honormancer")[0];

        s.set_player_mana_pool(1, "U");
        s.pass_priority();
        cast_card(&mut s, bounce);
        assert!(s.choose_target(Target::Permanent(rhino)));
        resolve_top(&mut s);
        resolve_top(&mut s);

        if other_creatures == 0 {
            assert!(s.game().state.stack_objects.is_empty());
            assert!(offered_cards(&s).is_empty());
            for card in top {
                assert_eq!(zone_of(&s, card), Some(ZoneType::Library));
            }
        } else {
            assert_eq!(offered_cards(&s).len(), 2);
            assert!(offered_cards(&s).contains(&top[0]));
            assert!(offered_cards(&s).contains(&top[1]));
            select_card(&mut s, top[1]);
            assert_eq!(zone_of(&s, top[0]), Some(ZoneType::Graveyard));
            assert_eq!(zone_of(&s, top[1]), Some(ZoneType::Hand));
            assert_eq!(zone_of(&s, top[2]), Some(ZoneType::Library));
        }
    }
}

#[test]
fn zimones_experiment_reveals_up_to_two_and_puts_creature_land_in_play_once() {
    use crate::support::{
        game::{move_to_hand, pin_top},
        inspect::{library, now, offered_cards, tapped},
        play::{choose, resolve_top, select_card, selection_command},
    };

    let mut s = response_priority_setup(&[
        "Zimone's Experiment",
        "Dryad Arbor",
        "Runeclaw Bear",
        "Unsummon",
    ]);
    s.game_mut().skip_trivial = false;
    let spell = move_to_hand(&mut s, "Zimone's Experiment");
    let [arbor, bear, island, instant, mountain, next] = pin_top(
        &mut s,
        &[
            "Dryad Arbor",
            "Runeclaw Bear",
            "Island",
            "Unsummon",
            "Mountain",
            "Forest",
        ],
    )[..] else {
        unreachable!()
    };
    only_pool(&mut s, "CCCG");
    cast_card(&mut s, spell);
    resolve_top(&mut s);
    let offered = offered_cards(&s);
    assert_eq!(offered.len(), 4);
    for card in [arbor, bear, island, mountain] {
        assert!(offered.contains(&card));
    }

    let mut none = s.clone();
    choose(&mut none, |a| matches!(a, Action::Decline { .. }));
    for card in [arbor, bear, island, instant, mountain] {
        assert!(library(&none, 0)[..5].contains(&now(&none, card)));
    }

    select_card(&mut s, arbor);
    let mut one = s.clone();
    choose(&mut one, |a| matches!(a, Action::Decline { .. }));
    assert_eq!(zone_of(&one, arbor), Some(ZoneType::Battlefield));
    assert_eq!(zone_of(&one, bear), Some(ZoneType::Library));

    let command = selection_command(&s, bear);
    s.assert_exact_restore(|s| {
        s.game_mut().execute_semantic_command(&command).unwrap();
    });
    let dryad = s.battlefield_permanents_named(0, "Dryad Arbor")[0];
    assert!(tapped(&s, dryad));
    assert_ne!(now(&s, arbor), arbor);
    assert_eq!(zone_of(&s, arbor), Some(ZoneType::Battlefield));
    assert_eq!(zone_of(&s, bear), Some(ZoneType::Hand));
    let definition = s.game().state[now(&s, bear)].definition_id;
    assert_eq!(
        s.game().state.players[0].known_hand.get(&definition),
        Some(&1)
    );
    let remaining = library(&s, 0);
    for card in [island, instant, mountain] {
        assert!(remaining[..3].contains(&now(&s, card)));
    }
    assert_eq!(remaining.last(), Some(&next));
}

#[test]
fn glorious_decay_all_three_modes_and_mode_three_fizzle() {
    use crate::support::{
        game::{move_to_hand, pin_top},
        inspect::{library, offered_targets},
        play::{choose_mode, resolve_top},
    };

    let mut s =
        response_priority_setup(&["Glorious Decay", "Sol Ring", "Serra Angel", "Gray Ogre"]);
    s.game_mut().skip_trivial = false;
    let spell = move_to_hand(&mut s, "Glorious Decay");
    let ring = s.force_permanent_on_battlefield(1, "Sol Ring");
    let angel = s.force_permanent_on_battlefield(1, "Serra Angel");
    s.force_permanent_on_battlefield(1, "Gray Ogre");
    let ogre = move_from_library(&mut s, 1, "Gray Ogre", ZoneType::Graveyard);
    let draw = pin_top(&mut s, &["Island"])[0];
    only_pool(&mut s, "CG");
    cast_card(&mut s, spell);

    for (mode, target, card, destination) in [
        (
            0,
            Target::Permanent(ring),
            card_of(&s, ring),
            ZoneType::Graveyard,
        ),
        (
            1,
            Target::Permanent(angel),
            card_of(&s, angel),
            ZoneType::Graveyard,
        ),
        (2, Target::GraveyardCard(ogre), ogre, ZoneType::Exile),
    ] {
        let mut branch = s.clone();
        choose_mode(&mut branch, mode);
        assert_eq!(offered_targets(&branch), [target]);
        assert!(branch.choose_target(target));
        if mode == 2 {
            let mut illegal = branch.clone();
            let before = library(&illegal, 0);
            illegal.game_mut().move_object(ogre, ZoneType::Exile);
            resolve_top(&mut illegal);
            assert_eq!(zone_of(&illegal, spell), Some(ZoneType::Graveyard));
            assert_eq!(library(&illegal, 0), before);
        }
        resolve_top(&mut branch);
        assert_eq!(zone_of(&branch, card), Some(destination));
        assert_eq!(
            zone_of(&branch, draw),
            Some(if mode == 2 {
                ZoneType::Hand
            } else {
                ZoneType::Library
            })
        );
    }
}

#[test]
fn proctors_gaze_zero_targets_and_chosen_target_fizzle() {
    use crate::support::{
        game::{move_to_hand, pin_top},
        inspect::{library, offered_targets, permanent_of, tapped},
        play::{choose, resolve_top, select_card},
    };

    let mut s = response_priority_setup(&["Proctor's Gaze", "Gray Ogre", "Unsummon"]);
    s.game_mut().skip_trivial = false;
    let spell = move_to_hand(&mut s, "Proctor's Gaze");
    let bounce = move_from_library(&mut s, 1, "Unsummon", ZoneType::Hand);
    let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
    let ogre_card = card_of(&s, ogre);
    let basic = pin_top(&mut s, &["Island"])[0];
    let before = library(&s, 0);
    only_pool(&mut s, "CCGU");
    s.set_player_mana_pool(1, "U");
    cast_card(&mut s, spell);
    assert_eq!(offered_targets(&s), [Target::Permanent(ogre)]);

    for targeted in [false, true] {
        let mut branch = s.clone();
        if targeted {
            assert!(branch.choose_target(Target::Permanent(ogre)));
        } else {
            choose(&mut branch, |a| matches!(a, Action::Decline { .. }));
        }
        resolve_top(&mut branch);
        select_card(&mut branch, basic);
        assert!(tapped(&branch, permanent_of(&branch, basic).unwrap()));
        assert_eq!(library(&branch, 0).len(), before.len() - 1);
        assert_eq!(
            zone_of(&branch, ogre_card),
            Some(if targeted {
                ZoneType::Hand
            } else {
                ZoneType::Battlefield
            })
        );
    }

    assert!(s.choose_target(Target::Permanent(ogre)));
    s.pass_priority();
    cast_card(&mut s, bounce);
    assert!(s.choose_target(Target::Permanent(ogre)));
    resolve_top(&mut s);
    resolve_top(&mut s);
    assert_eq!(zone_of(&s, spell), Some(ZoneType::Graveyard));
    assert_eq!(library(&s, 0), before);
}

#[test]
fn traumatic_critique_x_damage_loot_and_fizzle() {
    use crate::support::{
        game::{move_to_hand, pin_top},
        inspect::{library, offered_cards, top_spell},
        play::{choose_mode, resolve_top, select_card},
    };

    let mut s = response_priority_setup(&["Traumatic Critique", "Gray Ogre", "Unsummon"]);
    s.game_mut().skip_trivial = false;
    let spell = move_to_hand(&mut s, "Traumatic Critique");
    let bounce = move_from_library(&mut s, 1, "Unsummon", ZoneType::Hand);
    let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
    let draws = pin_top(&mut s, &["Island", "Mountain"]);
    let held = [
        move_to_hand(&mut s, "Gray Ogre"),
        move_to_hand(&mut s, "Unsummon"),
    ];
    let life = s.life(1);
    only_pool(&mut s, "CCCUR");
    s.set_player_mana_pool(1, "U");
    cast_card(&mut s, spell);

    for x in [0, 2, 3] {
        let mut hit = s.clone();
        choose_mode(&mut hit, x);
        let target = if x == 2 {
            Target::Permanent(ogre)
        } else {
            Target::Player(PlayerId(1))
        };
        assert!(hit.choose_target(target));
        assert_eq!(top_spell(&hit).spent.total(), x as u16 + 2);
        resolve_top(&mut hit);
        assert_eq!(hit.life(1), if x == 2 { life } else { life - x as i32 });
        if x == 2 {
            assert_eq!(permanent(&hit, ogre).damage, 2);
        }
        let discards = offered_cards(&hit);
        assert_eq!(discards.len(), 4);
        assert_eq!(hit.action_space().player, Some(PlayerId(0)));
        for card in held {
            assert!(discards.contains(&card));
        }
        assert!(draws
            .iter()
            .all(|card| zone_of(&hit, *card) == Some(ZoneType::Hand)));
        select_card(&mut hit, held[1]);
        assert_eq!(zone_of(&hit, held[1]), Some(ZoneType::Graveyard));
        assert_eq!(hit.zone_size(0, ZoneType::Hand), 3);
    }

    choose_mode(&mut s, 3);
    assert!(s.choose_target(Target::Permanent(ogre)));
    let before = library(&s, 0);
    s.pass_priority();
    cast_card(&mut s, bounce);
    assert!(s.choose_target(Target::Permanent(ogre)));
    resolve_top(&mut s);
    resolve_top(&mut s);
    assert_eq!(zone_of(&s, spell), Some(ZoneType::Graveyard));
    assert_eq!(library(&s, 0), before);
}

#[test]
fn cost_of_brilliance_draws_and_drains_with_or_without_legal_creature() {
    use crate::support::{
        game::move_to_hand,
        inspect::{counters, library},
        play::{choose, resolve_top},
    };

    let mut s = response_priority_setup(&["Cost of Brilliance", "Gray Ogre", "Unsummon"]);
    s.game_mut().skip_trivial = false;
    let spell = move_to_hand(&mut s, "Cost of Brilliance");
    let bounce = move_from_library(&mut s, 1, "Unsummon", ZoneType::Hand);
    let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
    let before = [library(&s, 0).len(), library(&s, 1).len()];
    let life = [s.life(0), s.life(1)];
    only_pool(&mut s, "CCB");
    s.set_player_mana_pool(1, "U");
    cast_card(&mut s, spell);
    assert!(s.choose_target(Target::Player(PlayerId(1))));

    for (target, respond) in [(false, false), (true, false), (true, true)] {
        let mut branch = s.clone();
        if target {
            assert!(branch.choose_target(Target::Permanent(ogre)));
        } else {
            choose(&mut branch, |a| matches!(a, Action::Decline { .. }));
        }
        if respond {
            branch.pass_priority();
            cast_card(&mut branch, bounce);
            assert!(branch.choose_target(Target::Permanent(ogre)));
            resolve_top(&mut branch);
        }
        resolve_top(&mut branch);
        assert_eq!(library(&branch, 0).len(), before[0]);
        assert_eq!(library(&branch, 1).len(), before[1] - 2);
        assert_eq!([branch.life(0), branch.life(1)], [life[0], life[1] - 2]);
        if !respond {
            assert_eq!(counters(&branch, ogre), i32::from(target));
        }
    }
}

#[test]
fn dissection_practice_can_reuse_or_independently_skip_creature_targets() {
    use crate::support::{
        game::move_to_hand,
        inspect::offered_targets,
        play::{choose, resolve_top},
    };

    let mut s = response_priority_setup(&[
        "Dissection Practice",
        "Gray Ogre",
        "Runeclaw Bear",
        "Unsummon",
    ]);
    s.game_mut().skip_trivial = false;
    let spell = move_to_hand(&mut s, "Dissection Practice");
    let bounce = move_from_library(&mut s, 1, "Unsummon", ZoneType::Hand);
    let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
    let bear = s.force_permanent_on_battlefield(0, "Runeclaw Bear");
    let life = [s.life(0), s.life(1)];
    only_pool(&mut s, "B");
    s.set_player_mana_pool(1, "U");
    cast_card(&mut s, spell);
    assert_eq!(offered_targets(&s), [Target::Player(PlayerId(1))]);
    assert!(s.choose_target(Target::Player(PlayerId(1))));

    for (pump, shrink, respond, expected) in [
        (Some(ogre), ogre, false, (2, 2)),
        (Some(bear), ogre, false, (1, 1)),
        (None, ogre, false, (1, 1)),
        (Some(bear), ogre, true, (1, 1)),
    ] {
        let mut branch = s.clone();
        if let Some(pump) = pump {
            assert!(branch.choose_target(Target::Permanent(pump)));
        } else {
            choose(&mut branch, |a| matches!(a, Action::Decline { .. }));
        }
        assert!(branch.choose_target(Target::Permanent(shrink)));
        if respond {
            branch.pass_priority();
            cast_card(&mut branch, bounce);
            assert!(branch.choose_target(Target::Permanent(bear)));
            resolve_top(&mut branch);
        }
        resolve_top(&mut branch);
        assert_eq!([branch.life(0), branch.life(1)], [life[0] + 1, life[1] - 1]);
        assert_eq!(pt(&branch, ogre), expected);
        if !respond {
            assert_eq!(
                pt(&branch, bear),
                if pump == Some(bear) { (3, 3) } else { (2, 2) }
            );
        }
        branch.advance_to_active_step(1, StepKind::Main);
        assert_eq!(pt(&branch, ogre), (2, 2));
    }
}

#[test]
fn homesickness_draws_and_stuns_only_remaining_distinct_creatures() {
    use crate::support::{
        game::move_to_hand,
        inspect::{counters_of, library, offered_targets, tapped},
        play::{choose, resolve_top},
    };
    use managym::state::permanent::CounterKind;

    let mut s = response_priority_setup(&[
        "Homesickness",
        "Gray Ogre",
        "Runeclaw Bear",
        "Hill Giant",
        "Unsummon",
    ]);
    s.game_mut().skip_trivial = false;
    let spell = move_to_hand(&mut s, "Homesickness");
    let bounce = move_from_library(&mut s, 1, "Unsummon", ZoneType::Hand);
    let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
    let bear = s.force_permanent_on_battlefield(1, "Runeclaw Bear");
    let giant = s.force_permanent_on_battlefield(1, "Hill Giant");
    let before = [library(&s, 0).len(), library(&s, 1).len()];
    s.set_player_mana_pool(0, "CCCCUU");
    s.set_player_mana_pool(1, "U");
    cast_card(&mut s, spell);
    assert!(s.choose_target(Target::Player(PlayerId(1))));

    for (count, respond) in [(0, false), (1, false), (2, false), (2, true)] {
        let mut branch = s.clone();
        if count > 0 {
            assert!(branch.choose_target(Target::Permanent(ogre)));
            assert!(!offered_targets(&branch).contains(&Target::Permanent(ogre)));
        }
        if count == 2 {
            assert!(branch.choose_target(Target::Permanent(bear)));
        } else {
            choose(&mut branch, |a| matches!(a, Action::Decline { .. }));
        }
        if respond {
            branch.pass_priority();
            cast_card(&mut branch, bounce);
            assert!(branch.choose_target(Target::Permanent(ogre)));
            resolve_top(&mut branch);
        }
        resolve_top(&mut branch);
        assert_eq!(library(&branch, 0).len(), before[0]);
        assert_eq!(library(&branch, 1).len(), before[1] - 2);
        for (creature, affected) in [(ogre, count > 0), (bear, count == 2), (giant, false)] {
            if respond && creature == ogre {
                continue;
            }
            assert_eq!(tapped(&branch, creature), affected);
            assert_eq!(
                counters_of(&branch, creature, CounterKind::Stun),
                i32::from(affected)
            );
        }
    }
}

#[test]
fn render_speechless_discards_nonland_and_independently_places_counters() {
    use crate::support::{
        game::move_to_hand,
        inspect::{counters, offered_targets},
        play::{choose, resolve_top, select_card},
    };

    let mut s = response_priority_setup(&[
        "Render Speechless",
        "Gray Ogre",
        "Runeclaw Bear",
        "Unsummon",
    ]);
    s.game_mut().skip_trivial = false;
    let spell = move_to_hand(&mut s, "Render Speechless");
    let land = move_from_library(&mut s, 1, "Island", ZoneType::Hand);
    let bounce = move_from_library(&mut s, 1, "Unsummon", ZoneType::Hand);
    let discard = move_from_library(&mut s, 1, "Runeclaw Bear", ZoneType::Hand);
    let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
    only_pool(&mut s, "CCWB");
    s.set_player_mana_pool(1, "U");
    cast_card(&mut s, spell);
    assert_eq!(offered_targets(&s), [Target::Player(PlayerId(1))]);
    assert!(s.choose_target(Target::Player(PlayerId(1))));

    for (target, respond) in [(false, false), (true, false), (true, true)] {
        let mut branch = s.clone();
        if target {
            assert!(branch.choose_target(Target::Permanent(ogre)));
        } else {
            choose(&mut branch, |a| matches!(a, Action::Decline { .. }));
        }
        if respond {
            branch.pass_priority();
            cast_card(&mut branch, bounce);
            assert!(branch.choose_target(Target::Permanent(ogre)));
            resolve_top(&mut branch);
        }
        resolve_top(&mut branch);
        assert_eq!(branch.action_space().player, Some(PlayerId(0)));
        assert!(!branch.action_space().actions.iter().any(|action| matches!(
            action,
            Action::SelectCard { object, .. } if *object == land
        )));
        if !respond {
            assert_eq!(counters(&branch, ogre), 0);
        }
        select_card(&mut branch, discard);
        assert_eq!(zone_of(&branch, discard), Some(ZoneType::Graveyard));
        assert_eq!(zone_of(&branch, land), Some(ZoneType::Hand));
        if !respond {
            assert_eq!(counters(&branch, ogre), if target { 2 } else { 0 });
        }
    }
}

#[test]
fn vibrant_outburst_resolves_each_legal_target_independently() {
    use crate::support::{
        game::move_to_hand,
        inspect::tapped,
        play::{choose, resolve_top},
    };

    let mut s =
        response_priority_setup(&["Vibrant Outburst", "Gray Ogre", "Craw Wurm", "Unsummon"]);
    s.game_mut().skip_trivial = false;
    let spell = move_to_hand(&mut s, "Vibrant Outburst");
    let bounce = move_from_library(&mut s, 1, "Unsummon", ZoneType::Hand);
    let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
    let wurm = s.force_permanent_on_battlefield(1, "Craw Wurm");
    let life = s.life(1);
    s.set_player_mana_pool(0, "UR");
    s.set_player_mana_pool(1, "U");
    cast_card(&mut s, spell);

    let player = Target::Player(PlayerId(1));
    for (damage, tap, bounce_target) in [
        (player, None, None),
        (player, Some(ogre), None),
        (player, Some(ogre), Some(ogre)),
        (Target::Permanent(ogre), Some(wurm), Some(ogre)),
        (Target::Permanent(wurm), Some(wurm), None),
    ] {
        let mut branch = s.clone();
        assert!(branch.choose_target(damage));
        if let Some(tap) = tap {
            assert!(branch.choose_target(Target::Permanent(tap)));
        } else {
            choose(&mut branch, |a| matches!(a, Action::Decline { .. }));
        }
        if let Some(bounce_target) = bounce_target {
            branch.pass_priority();
            cast_card(&mut branch, bounce);
            assert!(branch.choose_target(Target::Permanent(bounce_target)));
            resolve_top(&mut branch);
        }
        resolve_top(&mut branch);
        assert_eq!(branch.life(1), life - if damage == player { 3 } else { 0 });
        if bounce_target != Some(ogre) {
            assert_eq!(tapped(&branch, ogre), tap == Some(ogre));
        }
        assert_eq!(tapped(&branch, wurm), tap == Some(wurm));
        assert_eq!(
            permanent(&branch, wurm).damage,
            if damage == Target::Permanent(wurm) {
                3
            } else {
                0
            }
        );
    }
}

#[test]
fn surveil_cohort_inkmage_reorders_both_kept_cards() {
    use crate::support::{
        game::{move_to_hand, pin_top},
        inspect::{keywords, library, offered_cards},
        play::{choose, resolve_top, select_card, spend_colorless},
    };
    let mut s = five_color_setup(&["Imperious Inkmage"]);
    let inkmage = move_to_hand(&mut s, "Imperious Inkmage");
    let pinned = pin_top(&mut s, &["Forest", "Mountain", "Island"]);
    cast_card(&mut s, inkmage);
    spend_colorless(&mut s);
    resolve_top(&mut s);
    let [permanent] = s.battlefield_permanents_named(0, "Imperious Inkmage")[..] else {
        panic!("expected one Inkmage");
    };
    assert!(keywords(&s, permanent).has(Keyword::Vigilance));
    assert_eq!(
        s.game().state.stack_objects.len(),
        1,
        "separate ETB trigger"
    );
    resolve_top(&mut s);
    let offered = offered_cards(&s);
    assert_eq!(offered.len(), 2);
    assert!(pinned[..2].iter().all(|card| offered.contains(card)));
    choose(&mut s, |a| matches!(a, Action::Decline { .. }));
    select_card(&mut s, pinned[1]);
    settle(&mut s);
    let lib = library(&s, 0);
    assert_eq!(&lib[lib.len() - 3..], &[pinned[2], pinned[0], pinned[1]]);
}

#[test]
fn surveil_cohort_muses_encouragement_creates_a_token_before_the_choice() {
    use crate::support::{
        game::{move_to_hand, pin_top},
        inspect::{keywords, library_top},
        play::{choose, resolve_top, select_card, spend_colorless},
    };
    let mut s = five_color_setup(&["Muse's Encouragement"]);
    let spell = move_to_hand(&mut s, "Muse's Encouragement");
    let pinned = pin_top(&mut s, &["Forest", "Mountain"]);
    cast_card(&mut s, spell);
    spend_colorless(&mut s);
    resolve_top(&mut s);
    let [elemental] = s.battlefield_permanents_named(0, "Elemental Token")[..] else {
        panic!("expected one Elemental");
    };
    let view = s.game().characteristics(elemental);
    assert_eq!((view.power, view.toughness), (3, 3));
    assert!(keywords(&s, elemental).has(Keyword::Flying));
    select_card(&mut s, pinned[0]);
    choose(&mut s, |a| matches!(a, Action::Decline { .. }));
    settle(&mut s);
    assert_eq!(zone_of(&s, pinned[0]), Some(ZoneType::Graveyard));
    assert_eq!(library_top(&s, 0), pinned[1]);
}

#[test]
fn surveil_cohort_wild_hypothesis_checks_zero_toughness_after_surveil() {
    use crate::support::{
        game::{move_to_hand, pin_top},
        inspect::counters,
        play::{choose_mode, resolve_top, select_card, spend_colorless},
    };
    for x in [0, 2] {
        let mut s = five_color_setup(&["Wild Hypothesis"]);
        let spell = move_to_hand(&mut s, "Wild Hypothesis");
        let pinned = pin_top(&mut s, &["Forest", "Mountain"]);
        cast_card(&mut s, spell);
        choose_mode(&mut s, x);
        spend_colorless(&mut s);
        resolve_top(&mut s);
        let [fractal] = s.battlefield_permanents_named(0, "Fractal Token")[..] else {
            panic!("expected one Fractal during resolution at X = {x}");
        };
        assert_eq!(counters(&s, fractal), x as i32);
        select_card(&mut s, pinned[0]);
        select_card(&mut s, pinned[1]);
        settle(&mut s);
        for card in pinned {
            assert_eq!(zone_of(&s, card), Some(ZoneType::Graveyard));
        }
        assert_eq!(
            s.battlefield_permanents_named(0, "Fractal Token"),
            if x == 0 { vec![] } else { vec![fractal] }
        );
    }
}

#[test]
fn lorehold_charm_three_modes_and_graveyard_x_mv_zero() {
    use crate::support::{
        game::move_to_hand,
        inspect::{keywords, now, offered_cards, offered_targets},
        play::{choose_mode, resolve_top, select_card},
    };
    let mut s = response_priority_setup(&[
        "Lorehold Charm",
        "Slumbering Trudge",
        "Gray Ogre",
        "Sol Ring",
        "Wishclaw Talisman",
    ]);
    s.game_mut().skip_trivial = false;
    let spell = move_to_hand(&mut s, "Lorehold Charm");
    let mine = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let theirs = s.force_permanent_on_battlefield(1, "Gray Ogre");
    let ring = s.force_permanent_on_battlefield(1, "Sol Ring");
    let talisman = s.force_permanent_on_battlefield(1, "Wishclaw Talisman");
    let token = s
        .game_mut()
        .create_token("token.treasure", PlayerId(1))
        .unwrap();
    let trudge = move_from_library(&mut s, 0, "Slumbering Trudge", ZoneType::Graveyard);
    move_from_library(&mut s, 0, "Gray Ogre", ZoneType::Graveyard);
    move_from_library(&mut s, 1, "Slumbering Trudge", ZoneType::Graveyard);
    s.set_player_mana_pool(0, "RW");
    cast_card(&mut s, spell);

    let mut sacrifice = s.clone();
    choose_mode(&mut sacrifice, 0);
    resolve_top(&mut sacrifice);
    assert_eq!(sacrifice.action_space().player, Some(PlayerId(1)));
    let ring = card_of(&sacrifice, ring);
    let talisman = card_of(&sacrifice, talisman);
    let choices = offered_cards(&sacrifice);
    assert_eq!(choices.len(), 2);
    assert!(choices.contains(&ring) && choices.contains(&talisman));
    select_card(&mut sacrifice, talisman);
    settle(&mut sacrifice);
    assert_eq!(zone_of(&sacrifice, talisman), Some(ZoneType::Graveyard));
    assert_eq!(zone_of(&sacrifice, ring), Some(ZoneType::Battlefield));
    assert_eq!(
        zone_of(&sacrifice, card_of(&sacrifice, token)),
        Some(ZoneType::Battlefield)
    );

    let mut reanimate = s.clone();
    choose_mode(&mut reanimate, 1);
    let target = Target::GraveyardCard(now(&reanimate, trudge));
    assert_eq!(offered_targets(&reanimate), [target]);
    assert!(reanimate.choose_target(target));
    resolve_top(&mut reanimate);
    assert_eq!(zone_of(&reanimate, trudge), Some(ZoneType::Battlefield));

    choose_mode(&mut s, 2);
    resolve_top(&mut s);
    assert_eq!(s.game().characteristics(mine).pt(), (3, 3));
    assert!(keywords(&s, mine).has(Keyword::Trample));
    assert_eq!(s.game().characteristics(theirs).pt(), (2, 2));
    assert!(!keywords(&s, theirs).has(Keyword::Trample));
}

#[test]
fn prismari_charm_surveils_before_draw_and_resolves_each_damage_target() {
    use crate::support::{
        game::{move_to_hand, pin_top},
        inspect::{library_top, offered_targets},
        play::{choose, choose_mode, resolve_top, select_card},
    };
    let mut s = response_priority_setup(&["Prismari Charm", "Gray Ogre"]);
    s.game_mut().skip_trivial = false;
    let spell = move_to_hand(&mut s, "Prismari Charm");
    let [top, second, third] = pin_top(&mut s, &["Forest", "Mountain", "Island"])[..] else {
        unreachable!()
    };
    let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
    let card = card_of(&s, ogre);
    s.set_player_mana_pool(0, "UR");
    cast_card(&mut s, spell);

    let mut surveil = s.clone();
    choose_mode(&mut surveil, 0);
    resolve_top(&mut surveil);
    assert_eq!(zone_of(&surveil, top), Some(ZoneType::Library));
    select_card(&mut surveil, top);
    choose(&mut surveil, |a| matches!(a, Action::Decline { .. }));
    settle(&mut surveil);
    assert_eq!(zone_of(&surveil, top), Some(ZoneType::Graveyard));
    assert_eq!(zone_of(&surveil, second), Some(ZoneType::Hand));
    assert_eq!(library_top(&surveil, 0), third);

    for two in [false, true] {
        let mut damage = s.clone();
        let life = damage.life(1);
        choose_mode(&mut damage, 1);
        let player = Target::Player(PlayerId(1));
        assert!(damage.choose_target(player));
        assert!(!offered_targets(&damage).contains(&player));
        if two {
            assert!(damage.choose_target(Target::Permanent(ogre)));
        } else {
            choose(&mut damage, |a| matches!(a, Action::Decline { .. }));
        }
        resolve_top(&mut damage);
        assert_eq!(damage.life(1), life - 1);
        assert_eq!(permanent(&damage, ogre).damage, i32::from(two));
    }

    choose_mode(&mut s, 2);
    assert_eq!(offered_targets(&s), [Target::Permanent(ogre)]);
    assert!(s.choose_target(Target::Permanent(ogre)));
    resolve_top(&mut s);
    assert_eq!(zone_of(&s, card), Some(ZoneType::Hand));
}

#[test]
fn quandrix_charm_modes_and_layer_7b_interaction() {
    use crate::support::{
        game::{five_color_unfunded_setup, move_to_hand, set_counters},
        inspect::now,
        play::{choose, choose_mode, resolve_top},
    };
    use managym::state::permanent::CounterKind;

    let mut s = five_color_unfunded_setup(&[
        "Quandrix Charm",
        "Gray Ogre",
        "Honor of the Pure",
        "Savannah Lions",
    ]);
    s.game_mut().skip_trivial = false;
    s.advance_to_active_step(1, StepKind::Main);
    let incoming = move_from_library(&mut s, 1, "Gray Ogre", ZoneType::Hand);
    let charm = move_to_hand(&mut s, "Quandrix Charm");
    let creature = s.force_permanent_on_battlefield(0, "Savannah Lions");
    let anthem = s.force_permanent_on_battlefield(0, "Honor of the Pure");
    let enchantment = card_of(&s, anthem);
    let affected = s.game().affected_permanent(creature).unwrap();
    s.game_mut().apply_continuous(
        None,
        PlayerId(0),
        [affected],
        Modification::SetBasePt {
            power: Some(2),
            toughness: Some(3),
        },
        EffectDuration::EndOfTurn,
    );
    set_counters(&mut s, creature, CounterKind::PlusOnePlusOne, 2);
    assert_eq!(s.game().characteristics(creature).pt(), (5, 6));

    s.set_player_mana_pool(1, "4R");
    s.set_player_mana_pool(0, "GU");
    cast_card(&mut s, incoming);
    s.pass_priority();
    cast_card(&mut s, charm);

    let mut tax = s.clone();
    choose_mode(&mut tax, 0);
    assert!(tax.choose_target(Target::StackSpell(now(&tax, incoming))));
    resolve_top(&mut tax);
    assert_eq!(tax.action_space().player, Some(PlayerId(1)));
    let mut decline = tax.clone();
    choose(&mut decline, |a| matches!(a, Action::Decline { .. }));
    settle(&mut decline);
    assert_eq!(zone_of(&decline, incoming), Some(ZoneType::Graveyard));
    choose(&mut tax, |a| matches!(a, Action::PayCost { .. }));
    settle(&mut tax);
    assert_eq!(zone_of(&tax, incoming), Some(ZoneType::Battlefield));

    let mut destroy = s.clone();
    choose_mode(&mut destroy, 1);
    assert!(destroy.choose_target(Target::Permanent(anthem)));
    resolve_top(&mut destroy);
    assert_eq!(zone_of(&destroy, enchantment), Some(ZoneType::Graveyard));

    choose_mode(&mut s, 2);
    assert!(s.choose_target(Target::Permanent(creature)));
    resolve_top(&mut s);
    assert_eq!(s.game().characteristics(creature).pt(), (8, 8));
    settle(&mut s);
    s.advance_to_active_step(0, StepKind::Main);
    assert_eq!(s.game().characteristics(creature).pt(), (5, 4));
}

#[test]
fn modal_cohort_artistic_process_damage_scope_and_temporary_haste() {
    use crate::support::{
        game::move_to_hand,
        inspect::{keywords, offered_targets},
        play::{choose_mode, resolve_top},
    };
    let mut s = response_priority_setup(&["Artistic Process", "Gray Ogre", "Slumbering Trudge"]);
    s.game_mut().skip_trivial = false;
    let spell = move_to_hand(&mut s, "Artistic Process");
    let ally = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let enemy = s.force_permanent_on_battlefield(1, "Gray Ogre");
    let big = s.force_permanent_on_battlefield(1, "Slumbering Trudge");
    let enemy_card = card_of(&s, enemy);
    let big_card = card_of(&s, big);
    let old_token = s
        .game_mut()
        .create_token("token.blue_red_elemental", PlayerId(0))
        .unwrap();
    only_pool(&mut s, "CCCRR");
    cast_card(&mut s, spell);

    let mut single = s.clone();
    choose_mode(&mut single, 0);
    assert!(offered_targets(&single).contains(&Target::Permanent(ally)));
    assert!(!offered_targets(&single).contains(&Target::Player(PlayerId(1))));
    assert!(single.choose_target(Target::Permanent(big)));
    resolve_top(&mut single);
    assert_eq!(zone_of(&single, big_card), Some(ZoneType::Graveyard));
    assert_eq!(permanent(&single, enemy).damage, 0);

    let mut sweep = s.clone();
    let life = sweep.life(1);
    choose_mode(&mut sweep, 1);
    resolve_top(&mut sweep);
    assert_eq!(zone_of(&sweep, enemy_card), Some(ZoneType::Graveyard));
    assert_eq!(permanent(&sweep, big).damage, 2);
    assert_eq!(permanent(&sweep, ally).damage, 0);
    assert_eq!(sweep.life(1), life);

    choose_mode(&mut s, 2);
    resolve_top(&mut s);
    let elemental = s
        .battlefield_permanents_named(0, "Elemental Token")
        .into_iter()
        .find(|id| *id != old_token)
        .unwrap();
    assert_eq!(s.game().characteristics(elemental).pt(), (3, 3));
    assert!(keywords(&s, elemental).has(Keyword::Flying));
    assert!(keywords(&s, elemental).has(Keyword::Haste));
    assert!(!keywords(&s, old_token).has(Keyword::Haste));
    s.advance_to_active_step(1, StepKind::Main);
    assert!(!keywords(&s, elemental).has(Keyword::Haste));
    assert!(keywords(&s, elemental).has(Keyword::Flying));
}

#[test]
fn modal_cohort_silverquill_charm_counters_power_recheck_and_drain() {
    use crate::support::{
        game::move_to_hand,
        inspect::{counters_of, offered_targets},
        play::{choose_mode, resolve_top},
    };
    use managym::state::permanent::CounterKind;
    let mut s = response_priority_setup(&[
        "Silverquill Charm",
        "Gray Ogre",
        "Slumbering Trudge",
        "Giant Growth",
    ]);
    s.game_mut().skip_trivial = false;
    let spell = move_to_hand(&mut s, "Silverquill Charm");
    let growth = move_from_library(&mut s, 1, "Giant Growth", ZoneType::Hand);
    let small = s.force_permanent_on_battlefield(1, "Gray Ogre");
    let big = s.force_permanent_on_battlefield(1, "Slumbering Trudge");
    let small_card = card_of(&s, small);
    only_pool(&mut s, "WB");
    s.set_player_mana_pool(1, "G");
    cast_card(&mut s, spell);

    let mut counters = s.clone();
    choose_mode(&mut counters, 0);
    assert!(counters.choose_target(Target::Permanent(big)));
    resolve_top(&mut counters);
    assert_eq!(counters_of(&counters, big, CounterKind::PlusOnePlusOne), 2);

    let mut exile = s.clone();
    choose_mode(&mut exile, 1);
    assert!(offered_targets(&exile).contains(&Target::Permanent(small)));
    assert!(!offered_targets(&exile).contains(&Target::Permanent(big)));
    assert!(exile.choose_target(Target::Permanent(small)));
    let mut illegal = exile.clone();
    illegal.pass_priority();
    cast_card(&mut illegal, growth);
    assert!(illegal.choose_target(Target::Permanent(small)));
    resolve_top(&mut illegal);
    assert_eq!(illegal.game().characteristics(small).pt(), (5, 5));
    settle(&mut illegal);
    assert_eq!(zone_of(&illegal, small_card), Some(ZoneType::Battlefield));
    resolve_top(&mut exile);
    assert_eq!(zone_of(&exile, small_card), Some(ZoneType::Exile));

    let (ours, theirs) = (s.life(0), s.life(1));
    choose_mode(&mut s, 2);
    resolve_top(&mut s);
    assert_eq!((s.life(0), s.life(1)), (ours + 3, theirs - 3));
}

#[test]
fn modal_cohort_witherbloom_charm_sacrifice_receipt_life_and_battlefield_x() {
    use crate::support::{
        game::{move_to_hand, pin_top},
        inspect::{offered_cards, offered_targets},
        play::{choose, choose_mode, resolve_top, select_card},
    };
    let mut s = response_priority_setup(&["Witherbloom Charm", "Slumbering Trudge", "Gray Ogre"]);
    s.game_mut().skip_trivial = false;
    let trudge = move_to_hand(&mut s, "Slumbering Trudge");
    only_pool(&mut s, "CCCCG");
    cast_card(&mut s, trudge);
    choose_mode(&mut s, 4);
    resolve_top(&mut s);
    let x_creature = s.battlefield_permanents_named(0, "Slumbering Trudge")[0];
    let land = s.force_permanent_on_battlefield(0, "Forest");
    let foe = s.force_permanent_on_battlefield(1, "Gray Ogre");
    let land_card = card_of(&s, land);
    let spell = move_to_hand(&mut s, "Witherbloom Charm");
    let tops = pin_top(&mut s, &["Island", "Swamp"]);
    only_pool(&mut s, "BG");
    cast_card(&mut s, spell);

    let mut sacrifice = s.clone();
    choose_mode(&mut sacrifice, 0);
    resolve_top(&mut sacrifice);
    assert!(offered_cards(&sacrifice).contains(&land_card));
    assert!(!offered_cards(&sacrifice).contains(&card_of(&sacrifice, foe)));
    let mut decline = sacrifice.clone();
    choose(&mut decline, |a| matches!(a, Action::Decline { .. }));
    settle(&mut decline);
    assert_eq!(zone_of(&decline, land_card), Some(ZoneType::Battlefield));
    assert!(tops
        .iter()
        .all(|&id| zone_of(&decline, id) == Some(ZoneType::Library)));
    select_card(&mut sacrifice, land_card);
    settle(&mut sacrifice);
    assert_eq!(zone_of(&sacrifice, land_card), Some(ZoneType::Graveyard));
    assert!(tops
        .iter()
        .all(|&id| zone_of(&sacrifice, id) == Some(ZoneType::Hand)));

    let mut gain = s.clone();
    let life = gain.life(0);
    choose_mode(&mut gain, 1);
    resolve_top(&mut gain);
    assert_eq!(gain.life(0), life + 5);

    choose_mode(&mut s, 2);
    assert_eq!(offered_targets(&s), [Target::Permanent(x_creature)]);
    assert!(s.choose_target(Target::Permanent(x_creature)));
    resolve_top(&mut s);
    assert_eq!(zone_of(&s, trudge), Some(ZoneType::Graveyard));
}

#[test]
fn heated_argument_optional_exile_damage_and_fizzle() {
    use crate::support::{
        game::move_to_hand,
        inspect::offered_cards,
        play::{choose, resolve_top, select_card},
    };
    use managym::agent::action::ActionSpaceKind;

    let mut s = response_priority_setup(&["Heated Argument", "Hill Giant", "Unsummon"]);
    s.game_mut().skip_trivial = false;
    let target = s.force_permanent_on_battlefield(1, "Hill Giant");
    let target_card = card_of(&s, target);
    let spell = move_to_hand(&mut s, "Heated Argument");
    let bounce = move_from_library(&mut s, 1, "Unsummon", ZoneType::Hand);
    let land = move_from_library(&mut s, 0, "Forest", ZoneType::Graveyard);
    let other = move_from_library(&mut s, 0, "Island", ZoneType::Graveyard);
    let enemy_card = move_from_library(&mut s, 1, "Forest", ZoneType::Graveyard);
    let (ours, theirs) = (s.life(0), s.life(1));
    only_pool(&mut s, "CCCCR");
    s.set_player_mana_pool(1, "U");
    cast_card(&mut s, spell);
    assert!(s.choose_target(Target::Permanent(target)));

    let mut fizzled = s.clone();
    fizzled.pass_priority();
    cast_card(&mut fizzled, bounce);
    assert!(fizzled.choose_target(Target::Permanent(target)));
    resolve_top(&mut fizzled);
    resolve_top(&mut fizzled);
    assert_eq!(fizzled.action_space().kind, ActionSpaceKind::Priority);
    assert_eq!(zone_of(&fizzled, spell), Some(ZoneType::Graveyard));
    assert_eq!(zone_of(&fizzled, target_card), Some(ZoneType::Hand));
    assert_eq!(zone_of(&fizzled, land), Some(ZoneType::Graveyard));
    assert_eq!(fizzled.life(1), theirs);

    resolve_top(&mut s);
    assert_eq!(permanent(&s, target).damage, 6);
    assert_eq!(s.action_space().kind, ActionSpaceKind::LookAndSelect);
    assert_eq!(s.action_space().player, Some(PlayerId(0)));
    assert_eq!(s.life(1), theirs);

    let mut decline = s.clone();
    choose(&mut decline, |a| matches!(a, Action::Decline { .. }));
    settle(&mut decline);
    assert_eq!(zone_of(&decline, target_card), Some(ZoneType::Graveyard));
    assert_eq!(zone_of(&decline, land), Some(ZoneType::Graveyard));
    assert_eq!(decline.life(1), theirs);

    let offered = offered_cards(&s);
    assert_eq!(offered.len(), 2);
    assert!(offered.contains(&land) && offered.contains(&other));
    select_card(&mut s, land);
    settle(&mut s);
    assert_eq!(zone_of(&s, target_card), Some(ZoneType::Graveyard));
    assert_eq!(zone_of(&s, land), Some(ZoneType::Exile));
    assert_eq!(zone_of(&s, other), Some(ZoneType::Graveyard));
    assert_eq!(zone_of(&s, enemy_card), Some(ZoneType::Graveyard));
    assert_eq!((s.life(0), s.life(1)), (ours, theirs - 2));
}

#[test]
fn splatter_technique_draw_or_damage_each_creature_and_planeswalker() {
    use crate::support::{
        game::{move_to_hand, pin_top, put_onto_battlefield},
        play::{choose_mode, resolve_top},
    };

    let mut s = response_priority_setup(&[
        "Splatter Technique",
        "Gray Ogre",
        "Slumbering Trudge",
        "Chandra, Torch of Defiance",
        "Sol Ring",
    ]);
    s.game_mut().skip_trivial = false;
    let spell = move_to_hand(&mut s, "Splatter Technique");
    let ally = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let enemy = s.force_permanent_on_battlefield(1, "Slumbering Trudge");
    let walker = put_onto_battlefield(&mut s, 1, "Chandra, Torch of Defiance");
    let rock = s.force_permanent_on_battlefield(0, "Sol Ring");
    let (ally_card, walker_card, rock_card) =
        (card_of(&s, ally), card_of(&s, walker), card_of(&s, rock));
    let tops = pin_top(&mut s, &["Island", "Swamp", "Forest", "Mountain"]);
    let life = (s.life(0), s.life(1));
    only_pool(&mut s, "CUURR");
    cast_card(&mut s, spell);

    let mut draw = s.clone();
    choose_mode(&mut draw, 0);
    resolve_top(&mut draw);
    assert!(tops
        .iter()
        .all(|&id| zone_of(&draw, id) == Some(ZoneType::Hand)));
    for card in [ally_card, walker_card, rock_card] {
        assert_eq!(zone_of(&draw, card), Some(ZoneType::Battlefield));
    }
    assert_eq!(permanent(&draw, enemy).damage, 0);

    choose_mode(&mut s, 1);
    resolve_top(&mut s);
    assert!(tops
        .iter()
        .all(|&id| zone_of(&s, id) == Some(ZoneType::Library)));
    assert_eq!(zone_of(&s, ally_card), Some(ZoneType::Graveyard));
    assert_eq!(zone_of(&s, walker_card), Some(ZoneType::Graveyard));
    assert_eq!(zone_of(&s, rock_card), Some(ZoneType::Battlefield));
    assert_eq!(permanent(&s, enemy).damage, 4);
    assert_eq!((s.life(0), s.life(1)), life);
}

#[test]
fn heated_argument_damages_controller_not_owner_after_exile() {
    use crate::support::{
        game::move_to_hand,
        play::{resolve_top, select_card},
    };

    let mut s =
        response_priority_setup(&["Heated Argument", "Act of Treason", "Ghalta, Primal Hunger"]);
    s.game_mut().skip_trivial = false;
    let target = s.force_permanent_on_battlefield(1, "Ghalta, Primal Hunger");
    let target_card = card_of(&s, target);
    let theft = move_to_hand(&mut s, "Act of Treason");
    only_pool(&mut s, "CCR");
    cast_card(&mut s, theft);
    assert!(s.choose_target(Target::Permanent(target)));
    resolve_top(&mut s);
    assert_eq!(permanent(&s, target).controller, PlayerId(0));

    let spell = move_to_hand(&mut s, "Heated Argument");
    let land = move_from_library(&mut s, 0, "Forest", ZoneType::Graveyard);
    let (ours, theirs) = (s.life(0), s.life(1));
    only_pool(&mut s, "CCCCR");
    cast_card(&mut s, spell);
    assert!(s.choose_target(Target::Permanent(target)));
    resolve_top(&mut s);
    select_card(&mut s, land);
    assert_eq!(zone_of(&s, land), Some(ZoneType::Exile));
    assert_eq!(zone_of(&s, target_card), Some(ZoneType::Battlefield));
    assert_eq!(permanent(&s, target).damage, 6);
    assert_eq!((s.life(0), s.life(1)), (ours - 2, theirs));
}

/// Pass through the opponent's turn to player 0's next first main phase, with
/// the beginning-of-phase triggers resolved up to their first decision.
fn next_first_main(s: &mut Scenario) {
    s.advance_to_active_step(1, StepKind::Main);
    s.advance_to_active_step(0, StepKind::Main);
}

fn assert_paradigm_observed(s: &Scenario, name: &str) {
    use managym::agent::{
        observation::Observation, observation_encoder::ObservationEncoderConfig,
        observation_rows::InputRows, record_vocabulary::missing_program_tokens,
    };

    for viewer in [PlayerId(0), PlayerId(1)] {
        let observation = Observation::for_player(s.game(), viewer);
        InputRows::read(&observation, &ObservationEncoderConfig::default()).unwrap();
        let frame = (observation.continuation.iter())
            .find(|frame| {
                (frame.program_description.as_deref())
                    .is_some_and(|text| text.contains("without paying its mana cost"))
            })
            .unwrap_or_else(|| panic!("no waiting paradigm: {:?}", observation.continuation));
        assert!(missing_program_tokens(&frame.program).is_empty());
        let printed = (s.game().state.latest_objects())
            .find(|(_, object)| object.name == name)
            .map(|(_, object)| object.definition_id.0);
        assert_eq!(frame.source.definition, printed);
    }
}

fn exiled_named(s: &Scenario, name: &str) -> Vec<ObjectId> {
    (s.game().state.latest_objects())
        .filter(|(id, object)| {
            object.name == name && s.game().state.zones.zone_of(*id) == Some(ZoneType::Exile)
        })
        .map(|(id, _)| id)
        .collect()
}

fn offers_a_cast(s: &Scenario) -> bool {
    !crate::support::inspect::offered_cards(s).is_empty()
}

/// Resolve the paradigm trigger on top of the stack and cast the offered copy.
fn cast_paradigm_copy(s: &mut Scenario) {
    use crate::support::play::{resolve_top, select_card};
    resolve_top(s);
    let copy = crate::support::inspect::offered_cards(s)[0];
    select_card(s, copy);
}

#[test]
fn paradigm_offers_a_free_copy_at_each_of_your_first_main_phases() {
    use crate::support::play::{cast_owned, resolve_top, settle};
    let mut s = five_color_setup(&["Decorum Dissertation"]);
    cast_owned(&mut s, "Decorum Dissertation");
    assert!(s.choose_target(Target::Player(PlayerId(1))));
    settle(&mut s);
    assert_eq!(s.life(1), 18);
    assert_eq!(exiled_named(&s, "Decorum Dissertation").len(), 1);

    s.advance_to_active_step(1, StepKind::Main);
    assert!(
        s.game().state.stack_objects.is_empty(),
        "not the opponent's"
    );

    // The waiting trigger is public: it names its spell and what it does.
    assert_paradigm_observed(&s, "Decorum Dissertation");

    // Declining leaves the card, ends the copy and keeps the trigger.
    s.advance_to_active_step(0, StepKind::Main);
    resolve_top(&mut s);
    assert!(offers_a_cast(&s));
    let offers = managym::agent::observation::Observation::for_player(s.game(), PlayerId(0));
    assert!(offers.action_space.actions.iter().any(|action| {
        action.description.as_deref()
            == Some("Cast Decorum Dissertation without paying its mana cost")
    }));
    s.assert_exact_restore(|s| settle(s));
    assert_eq!(s.life(1), 18);
    assert_eq!(exiled_named(&s, "Decorum Dissertation").len(), 1);

    s.advance_to_step(StepKind::PostcombatMain);
    assert!(s.game().state.stack_objects.is_empty(), "first main only");

    next_first_main(&mut s);
    cast_paradigm_copy(&mut s);
    assert!(s.choose_target(Target::Player(PlayerId(1))));
    settle(&mut s);
    assert_eq!(s.life(1), 16);
    assert_eq!(exiled_named(&s, "Decorum Dissertation").len(), 1);
    assert_eq!(
        s.game().state.delayed_triggers.len(),
        1,
        "the copy adds none"
    );
}

#[test]
fn paradigm_still_makes_its_copy_after_the_exiled_card_leaves() {
    use crate::support::{
        game::move_card,
        inspect::counters,
        play::{cast_owned, settle},
    };
    let mut s = five_color_setup(&["Germination Practicum", "Gray Ogre"]);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    cast_owned(&mut s, "Germination Practicum");
    settle(&mut s);
    assert_eq!(counters(&s, ogre), 2);
    let card = exiled_named(&s, "Germination Practicum")[0];
    move_card(&mut s, card, ZoneType::Graveyard);

    next_first_main(&mut s);
    cast_paradigm_copy(&mut s);
    settle(&mut s);
    assert_eq!(counters(&s, ogre), 4);
}

#[test]
fn paradigm_is_primed_once_per_name_by_the_first_spell_that_resolves() {
    use crate::support::play::{cast_card, cast_owned, resolve_top, settle, spend_colorless};
    let mut s = five_color_setup(&[
        "Decorum Dissertation",
        "Germination Practicum",
        "Counterspell",
    ]);
    let countered = cast_owned(&mut s, "Decorum Dissertation");
    assert!(s.choose_target(Target::Player(PlayerId(1))));
    spend_colorless(&mut s);
    let counter = crate::support::game::force_new_card_in_hand(&mut s, 0, "Counterspell");
    cast_card(&mut s, counter);
    assert!(s.choose_target(Target::StackSpell(countered)));
    settle(&mut s);
    assert!(s.game().state.delayed_triggers.is_empty());

    for (name, expected) in [
        ("Decorum Dissertation", 1),
        ("Decorum Dissertation", 1),
        ("Germination Practicum", 2),
    ] {
        let card = crate::support::game::force_new_card_in_hand(&mut s, 0, name);
        s.set_player_mana_pool(0, "BBGGG");
        cast_card(&mut s, card);
        if name == "Decorum Dissertation" {
            assert!(s.choose_target(Target::Player(PlayerId(1))));
        }
        resolve_top(&mut s);
        settle(&mut s);
        assert_eq!(s.game().state.delayed_triggers.len(), expected, "{name}");
    }
}

#[test]
fn echocasting_symposium_copies_only_copiable_values_for_the_target_player() {
    use crate::support::{
        inspect::{counters_of, hand},
        play::{cast_clone_as, cast_owned, resolve_everything, settle},
    };
    let mut s = five_color_setup(&["Echocasting Symposium", "Wall of Omens", "Clone"]);
    let wall = s.force_permanent_on_battlefield(0, "Wall of Omens");
    crate::support::game::set_counters(&mut s, wall, CounterKind::PlusOnePlusOne, 3);

    let cards = hand(&s, 1).len();
    cast_owned(&mut s, "Echocasting Symposium");
    assert!(s.choose_target(Target::Player(PlayerId(1))));
    assert!(s.choose_target(Target::Permanent(wall)));
    resolve_everything(&mut s);
    let token = tokens_named(&s, "Wall of Omens")[0];
    assert_eq!(
        s.game().state.permanents[token]
            .as_ref()
            .unwrap()
            .controller,
        PlayerId(1)
    );
    assert_eq!(counters_of(&s, token, CounterKind::PlusOnePlusOne), 0);
    assert_eq!(hand(&s, 1).len(), cards + 1, "its enters ability triggers");

    // A copy of a copy enters as what the original copies.
    let clone = cast_clone_as(&mut s, wall);
    settle(&mut s);
    let clone = crate::support::inspect::permanent_of(&s, clone).expect("clone");
    next_first_main(&mut s);
    cast_paradigm_copy(&mut s);
    assert!(s.choose_target(Target::Player(PlayerId(0))));
    assert!(s.choose_target(Target::Permanent(clone)));
    resolve_everything(&mut s);
    assert_eq!(tokens_named(&s, "Wall of Omens").len(), 2);

    // Copying a token copies what the effect that made it stated.
    let own = *tokens_named(&s, "Wall of Omens")
        .iter()
        .find(|id| s.game().state.permanents[**id].as_ref().unwrap().controller == PlayerId(0))
        .expect("player 0's token");
    next_first_main(&mut s);
    cast_paradigm_copy(&mut s);
    assert!(s.choose_target(Target::Player(PlayerId(0))));
    assert!(s.choose_target(Target::Permanent(own)));
    resolve_everything(&mut s);
    assert_eq!(tokens_named(&s, "Wall of Omens").len(), 3);
}

fn tokens_named(s: &Scenario, name: &str) -> Vec<PermanentId> {
    (s.game().state.permanents.iter().flatten())
        .filter(|permanent| {
            let object = &s.game().state[permanent.object];
            object.kind() == ObjectKind::Token && object.name == name
        })
        .filter_map(|permanent| crate::support::inspect::permanent_of(s, permanent.object))
        .collect()
}

#[test]
fn restoration_seminar_returns_a_nonland_permanent_card_now_and_again() {
    use crate::support::{
        game::plant_in_graveyard,
        inspect::zone_of,
        play::{cast_owned, settle},
    };
    let mut s = five_color_setup(&["Restoration Seminar", "Gray Ogre", "Counterspell"]);
    let ogre = plant_in_graveyard(&mut s, 0, "Gray Ogre");
    let second = plant_in_graveyard(&mut s, 0, "Gray Ogre");
    let instant = plant_in_graveyard(&mut s, 0, "Counterspell");
    cast_owned(&mut s, "Restoration Seminar");
    assert!(!s.choose_target(Target::GraveyardCard(instant)));
    assert!(s.choose_target(Target::GraveyardCard(ogre)));
    settle(&mut s);
    assert_eq!(zone_of(&s, ogre), Some(ZoneType::Battlefield));

    next_first_main(&mut s);
    cast_paradigm_copy(&mut s);
    settle(&mut s);
    assert_eq!(zone_of(&s, second), Some(ZoneType::Battlefield));
}

#[test]
fn improvisation_capstone_exiles_until_total_mana_value_four_and_casts_them_now() {
    use crate::support::{
        game::pin_library_top,
        play::{cast_owned, resolve_top, select_card, settle},
    };
    let mut s = five_color_setup(&["Improvisation Capstone", "Gray Ogre", "Mind Twist"]);
    // {X}{G} counts 1 in exile, then Gray Ogre's 3 reaches the total of four.
    pin_library_top(&mut s, 0, &["Mind Twist", "Gray Ogre", "Gray Ogre"]);
    cast_owned(&mut s, "Improvisation Capstone");
    crate::support::play::spend_colorless(&mut s);
    resolve_top(&mut s);
    assert_eq!(exiled_named(&s, "Mind Twist").len(), 1);
    assert_eq!(exiled_named(&s, "Gray Ogre").len(), 1, "stops at four");

    // A creature spell is cast while the sorcery is still resolving.
    let ogre = exiled_named(&s, "Gray Ogre")[0];
    select_card(&mut s, ogre);
    assert_eq!(s.game().state.stack_objects.len(), 2);
    let twist = exiled_named(&s, "Mind Twist")[0];
    select_card(&mut s, twist);
    assert!(s.choose_target(Target::Player(PlayerId(0))));
    let before = crate::support::inspect::hand(&s, 0).len();
    settle(&mut s);
    assert_eq!(crate::support::inspect::hand(&s, 0).len(), before, "X is 0");
    assert_eq!(tokens_named(&s, "Gray Ogre").len(), 0);
    assert_eq!(exiled_named(&s, "Improvisation Capstone").len(), 1);
    assert_eq!(s.game().state.delayed_triggers.len(), 1);
}

fn granted_spell_setup(names: &[&str]) -> Scenario {
    let mut s = five_color_setup(names);
    s.game_mut().mana_payment = [managym::state::player::ManaPayment::Auto; 2];
    for player in 0..2 {
        s.game_mut().state.players[player].life = 100;
    }
    s
}

/// `player` casts a fresh Lightning Bolt at the other player and holds it
/// with its triggers unresolved.
fn cast_bolt(s: &mut Scenario, player: usize) -> ObjectId {
    use crate::support::{game::force_new_card_in_hand, play::cast_card};
    use managym::agent::action::ActionSpaceKind;
    let bolt = force_new_card_in_hand(s, player, "Lightning Bolt");
    s.set_player_mana_pool(player, "R");
    s.game_mut().scenario_refresh_priority().unwrap();
    while s.action_space().player != Some(PlayerId(player))
        && s.action_space().kind == ActionSpaceKind::Priority
    {
        s.pass_priority();
    }
    cast_card(s, bolt);
    assert!(s.choose_target(Target::Player(PlayerId(1 - player))));
    crate::support::inspect::now(s, bolt)
}

fn triggers_on_stack(s: &Scenario) -> usize {
    use managym::state::stack_object::StackObject;
    (s.game().state.stack_objects.iter())
        .filter(|object| matches!(object, StackObject::TriggeredAbility(_)))
        .count()
}

fn assert_granted_trigger_observed(s: &Scenario, grantor: &str) {
    use managym::agent::{
        observation::Observation, observation_encoder::ObservationEncoderConfig,
        observation_rows::InputRows,
    };
    for viewer in [PlayerId(0), PlayerId(1)] {
        let observation = Observation::for_player(s.game(), viewer);
        InputRows::read(&observation, &ObservationEncoderConfig::default()).unwrap();
        let by = format!("(granted by {grantor})");
        assert!(
            (observation.stack_objects.iter()).any(|object| object
                .description
                .as_deref()
                .is_some_and(|text| text.contains(&by))),
            "{:?}",
            observation.stack_objects
        );
    }
}

#[test]
fn prismari_granted_spell_storm_counts_every_earlier_spell_but_no_copies() {
    use crate::support::play::{resolve_top, settle};
    let mut s = granted_spell_setup(&["Prismari, the Inspiration", "Lightning Bolt"]);
    s.force_permanent_on_battlefield(0, "Prismari, the Inspiration");

    // The first spell of the turn storms for zero.
    cast_bolt(&mut s, 0);
    assert_eq!(triggers_on_stack(&s), 1);
    assert_granted_trigger_observed(&s, "Prismari, the Inspiration");
    settle(&mut s);
    assert_eq!(s.life(1), 97);

    // The opponent's spell triggers nothing of yours, but it counts.
    cast_bolt(&mut s, 1);
    assert_eq!(triggers_on_stack(&s), 0);
    settle(&mut s);

    // Two earlier spells: two copies, whose Bolt response comes too late.
    cast_bolt(&mut s, 0);
    cast_bolt(&mut s, 0);
    // The response storms for three, itself plus three copies.
    resolve_top(&mut s);
    settle(&mut s);
    assert_eq!(s.life(1), 97 - 3 * 4 - 3 * 3);

    // Copies were never cast: four spells came before this one.
    cast_bolt(&mut s, 0);
    settle(&mut s);
    assert_eq!(s.life(1), 76 - 3 * 5);
}

#[test]
fn prismari_granted_spell_storm_survives_a_counter_and_retargets_each_copy() {
    use crate::support::{
        game::force_new_card_in_hand,
        play::{cast_card, choose, resolve_top, settle},
    };
    use managym::agent::action::ActionSpaceKind;
    let mut s = granted_spell_setup(&[
        "Prismari, the Inspiration",
        "Lightning Bolt",
        "Counterspell",
        "Gray Ogre",
    ]);
    s.force_permanent_on_battlefield(0, "Prismari, the Inspiration");
    let ogres = [0, 1].map(|_| s.force_permanent_on_battlefield(1, "Gray Ogre"));
    cast_bolt(&mut s, 1);
    settle(&mut s);
    cast_bolt(&mut s, 1);
    settle(&mut s);

    let bolt = cast_bolt(&mut s, 0);
    let counter = force_new_card_in_hand(&mut s, 0, "Counterspell");
    s.set_player_mana_pool(0, "UU");
    cast_card(&mut s, counter);
    assert!(s.choose_target(Target::StackSpell(bolt)));
    // Counterspell storms too: resolve its trigger, its copies, then it.
    while s.game().state.stack_objects.len() > 1 {
        if s.action_space().kind == ActionSpaceKind::ChooseTarget {
            // Every Counterspell copy keeps its target.
            choose(&mut s, |action| matches!(action, Action::Decline { .. }));
        } else {
            resolve_top(&mut s);
        }
    }
    resolve_top(&mut s);
    for ogre in ogres {
        assert_eq!(s.action_space().kind, ActionSpaceKind::ChooseTarget);
        assert!(s.choose_target(Target::Permanent(ogre)));
    }
    settle(&mut s);
    assert!(ogres
        .iter()
        .all(|&id| s.game().state.permanents[id].is_none()));
    assert_eq!(s.life(1), 100, "the countered original deals nothing");
}

#[test]
fn two_prismaris_each_grant_a_separate_storm() {
    use crate::support::play::settle;
    let mut s = granted_spell_setup(&[
        "Prismari, the Inspiration",
        "Lightning Bolt",
        "Sakashima of a Thousand Faces",
    ]);
    s.force_permanent_on_battlefield(0, "Sakashima of a Thousand Faces");
    for _ in 0..2 {
        s.force_permanent_on_battlefield(0, "Prismari, the Inspiration");
    }
    cast_bolt(&mut s, 1);
    settle(&mut s);
    cast_bolt(&mut s, 0);
    settle(&mut s);
    assert_eq!(s.life(1), 100 - 3 * 3);
}

#[test]
fn quandrix_granted_spell_cascade_offers_a_cheaper_card_to_spells_from_hand() {
    use crate::support::{
        game::{force_new_card_in_hand, pin_library_top},
        inspect::{offered_cards, zone_of},
        play::{cast_card, resolve_top, select_card, settle},
    };
    let mut s = granted_spell_setup(&[
        "Quandrix, the Proof",
        "Divination",
        "Lightning Bolt",
        "Gray Ogre",
        "Counterspell",
    ]);
    s.force_permanent_on_battlefield(0, "Quandrix, the Proof");
    // Gray Ogre costs three, no less than Divination; the Bolt costs one.
    pin_library_top(&mut s, 0, &["Mountain", "Gray Ogre", "Lightning Bolt"]);
    let divination = force_new_card_in_hand(&mut s, 0, "Divination");
    s.set_player_mana_pool(0, "UUU");
    cast_card(&mut s, divination);
    assert_eq!(triggers_on_stack(&s), 1);
    assert_granted_trigger_observed(&s, "Quandrix, the Proof");
    resolve_top(&mut s);
    let offered = offered_cards(&s);
    assert_eq!(offered.len(), 1);
    assert_eq!(s.game().state[offered[0]].name, "Lightning Bolt");
    select_card(&mut s, offered[0]);
    assert!(s.choose_target(Target::Player(PlayerId(1))));
    // Cast from exile, so the Bolt has no cascade of its own.
    assert_eq!(triggers_on_stack(&s), 0);
    assert_eq!(s.game().state.stack_objects.len(), 2);
    settle(&mut s);
    assert_eq!(s.life(1), 97);
    assert_eq!(zone_of(&s, divination), Some(ZoneType::Graveyard));
}

#[test]
fn quandrix_granted_spell_cascade_resolves_after_its_spell_is_countered() {
    use crate::support::{
        game::{force_new_card_in_hand, pin_library_top},
        inspect::{now, offered_cards},
        play::{cast_card, resolve_top, settle},
    };
    let mut s = granted_spell_setup(&[
        "Quandrix, the Proof",
        "Divination",
        "Lightning Bolt",
        "Counterspell",
    ]);
    s.force_permanent_on_battlefield(0, "Quandrix, the Proof");
    pin_library_top(&mut s, 0, &["Lightning Bolt"]);
    let divination = force_new_card_in_hand(&mut s, 0, "Divination");
    s.set_player_mana_pool(0, "UUU");
    cast_card(&mut s, divination);
    let target = now(&s, divination);
    let counter = force_new_card_in_hand(&mut s, 1, "Counterspell");
    s.set_player_mana_pool(1, "UU");
    s.pass_priority();
    cast_card(&mut s, counter);
    assert!(s.choose_target(Target::StackSpell(target)));
    resolve_top(&mut s);
    assert_eq!(triggers_on_stack(&s), 1);
    resolve_top(&mut s);
    assert_eq!(offered_cards(&s).len(), 1, "measured against Divination");
    settle(&mut s);
}

#[test]
fn quandrix_cast_has_only_its_printed_cascade() {
    use crate::support::{
        game::{force_new_card_in_hand, pin_library_top},
        play::{cast_card, resolve_top, settle},
    };
    let mut s = granted_spell_setup(&["Quandrix, the Proof", "Lightning Bolt"]);
    pin_library_top(&mut s, 0, &["Lightning Bolt"]);
    let quandrix = force_new_card_in_hand(&mut s, 0, "Quandrix, the Proof");
    s.set_player_mana_pool(0, "UGGGGG");
    cast_card(&mut s, quandrix);
    assert_eq!(triggers_on_stack(&s), 1);
    resolve_top(&mut s);
    assert!(offers_a_cast(&s));
    settle(&mut s);
    assert_eq!(
        s.battlefield_permanents_named(0, "Quandrix, the Proof")
            .len(),
        1
    );
}

const SILVERQUILL: &str = "Silverquill, the Disputant";

fn pay_cost(s: &mut Scenario, pay: bool) {
    use crate::support::play::choose;
    choose(s, |action| match action {
        Action::PayCost { .. } => pay,
        Action::Decline { .. } => !pay,
        _ => false,
    });
}

/// The creature `name` offers to sacrifice for casualty.
fn casualty_victim(s: &mut Scenario, name: &str) {
    use crate::support::{inspect::card_of, play::select_card};
    let victim = s.battlefield_permanents_named(0, name)[0];
    let object = card_of(s, victim);
    select_card(s, object);
}

#[test]
fn silverquill_granted_spell_casualty_copies_only_when_paid() {
    use crate::support::play::{cast_owned, resolve_top, settle};
    for pay in [true, false] {
        let mut s =
            granted_spell_setup(&["Silverquill, the Disputant", "Lightning Bolt", "Gray Ogre"]);
        s.force_permanent_on_battlefield(0, "Silverquill, the Disputant");
        let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
        s.set_player_mana_pool(0, "R");
        cast_owned(&mut s, "Lightning Bolt");
        pay_cost(&mut s, pay);
        assert!(s.choose_target(Target::Player(PlayerId(1))));
        if pay {
            casualty_victim(&mut s, "Gray Ogre");
            assert_eq!(triggers_on_stack(&s), 1);
            assert_granted_trigger_observed(&s, "Silverquill, the Disputant");
            // The copy is made above the original, with a new target
            // offered; it resolves first and was never cast.
            resolve_top(&mut s);
            assert!(s.choose_target(Target::Player(PlayerId(0))));
            resolve_top(&mut s);
            assert_eq!((s.life(0), s.life(1)), (97, 100));
            assert_eq!(s.game().state.turn.casts.this_turn[0].len(), 1);
        }
        settle(&mut s);
        assert_eq!(s.life(1), 97);
        assert_eq!(s.life(0), if pay { 97 } else { 100 });
        assert_eq!(s.game().state.permanents[ogre].is_none(), pay);
    }
}

#[test]
fn silverquill_sacrificed_to_its_own_casualty_makes_no_copy() {
    use crate::support::play::{cast_owned, settle};
    let mut s = granted_spell_setup(&[SILVERQUILL, "Lightning Bolt"]);
    s.force_permanent_on_battlefield(0, SILVERQUILL);
    s.set_player_mana_pool(0, "R");
    cast_owned(&mut s, "Lightning Bolt");
    pay_cost(&mut s, true);
    assert!(s.choose_target(Target::Player(PlayerId(1))));
    casualty_victim(&mut s, SILVERQUILL);
    assert_eq!(triggers_on_stack(&s), 0);
    settle(&mut s);
    assert_eq!(s.life(1), 97);
}

#[test]
fn silverquill_granted_spell_casualty_needs_a_creature_with_power_of_its_own() {
    use crate::support::{
        game::until_end_of_turn,
        play::{cast_owned, settle},
    };
    use managym::state::effect::Modification;
    for (caster_controls_silverquill, power) in [(false, 0), (true, -4)] {
        let mut s = granted_spell_setup(&[SILVERQUILL, "Lightning Bolt"]);
        let controller = usize::from(!caster_controls_silverquill);
        let silverquill = s.force_permanent_on_battlefield(controller, SILVERQUILL);
        let shrink = Modification::ModifyPt {
            power,
            toughness: 0,
        };
        until_end_of_turn(&mut s, silverquill, shrink);
        s.set_player_mana_pool(0, "R");
        cast_owned(&mut s, "Lightning Bolt");
        assert!(
            s.choose_target(Target::Player(PlayerId(1))),
            "no casualty ask"
        );
        settle(&mut s);
        assert_eq!(s.life(1), 97);
    }
}

#[test]
fn silverquill_casualty_does_not_kick_the_spell() {
    use crate::support::play::{cast_owned, settle};
    let mut s = granted_spell_setup(&[SILVERQUILL, "Burst Lightning", "Gray Ogre"]);
    s.force_permanent_on_battlefield(0, SILVERQUILL);
    s.force_permanent_on_battlefield(0, "Gray Ogre");
    s.set_player_mana_pool(0, "RRRRR");
    cast_owned(&mut s, "Burst Lightning");
    pay_cost(&mut s, false);
    pay_cost(&mut s, true);
    assert!(s.choose_target(Target::Player(PlayerId(1))));
    casualty_victim(&mut s, "Gray Ogre");
    settle(&mut s);
    assert_eq!(s.life(1), 100 - 2 * 2);
}

#[test]
fn silverquill_casualty_is_paid_beside_a_printed_sacrifice() {
    use crate::support::play::{cast_owned, settle};
    let mut s = granted_spell_setup(&[SILVERQUILL, "Fling", "Gray Ogre", "Hill Giant"]);
    s.force_permanent_on_battlefield(0, SILVERQUILL);
    s.force_permanent_on_battlefield(0, "Gray Ogre");
    s.force_permanent_on_battlefield(0, "Hill Giant");
    s.set_player_mana_pool(0, "RR");
    cast_owned(&mut s, "Fling");
    pay_cost(&mut s, true);
    assert!(s.choose_target(Target::Player(PlayerId(1))));
    casualty_victim(&mut s, "Gray Ogre");
    casualty_victim(&mut s, "Hill Giant");
    settle(&mut s);
    // The copy flings what the original flung, not the casualty creature.
    assert_eq!(s.life(1), 100 - 2 * 2);
}

#[test]
fn silverquill_casualty_is_withheld_when_one_creature_must_pay_two_costs() {
    use crate::support::play::{cast_owned, settle};
    let mut s = granted_spell_setup(&[SILVERQUILL, "Fling"]);
    s.force_permanent_on_battlefield(0, SILVERQUILL);
    s.set_player_mana_pool(0, "RR");
    cast_owned(&mut s, "Fling");
    assert!(
        s.choose_target(Target::Player(PlayerId(1))),
        "no casualty ask"
    );
    settle(&mut s);
    assert_eq!(s.life(1), 96);
}

#[test]
fn two_silverquill_granted_spell_casualties_are_paid_and_copy_separately() {
    use crate::support::play::{cast_owned, settle};
    let mut s = granted_spell_setup(&[
        SILVERQUILL,
        "Lightning Bolt",
        "Sakashima of a Thousand Faces",
        "Gray Ogre",
    ]);
    s.force_permanent_on_battlefield(0, "Sakashima of a Thousand Faces");
    for _ in 0..2 {
        s.force_permanent_on_battlefield(0, SILVERQUILL);
    }
    for _ in 0..2 {
        s.force_permanent_on_battlefield(0, "Gray Ogre");
    }
    s.set_player_mana_pool(0, "R");
    cast_owned(&mut s, "Lightning Bolt");
    pay_cost(&mut s, true);
    pay_cost(&mut s, true);
    assert!(s.choose_target(Target::Player(PlayerId(1))));
    // Sacrifices happen together once both are chosen.
    for ogre in s.battlefield_permanents_named(0, "Gray Ogre") {
        let object = crate::support::inspect::card_of(&s, ogre);
        crate::support::play::select_card(&mut s, object);
    }
    // Two triggers; their order is the caster's.
    settle(&mut s);
    assert_eq!(s.life(1), 100 - 3 * 3);
}

#[test]
fn silverquill_granted_spell_casualty_applies_to_a_free_cascade_cast() {
    use crate::support::{
        game::{force_new_card_in_hand, pin_library_top},
        inspect::offered_cards,
        play::{cast_card, resolve_top, select_card, settle},
    };
    let mut s = granted_spell_setup(&[
        SILVERQUILL,
        "Quandrix, the Proof",
        "Divination",
        "Lightning Bolt",
        "Gray Ogre",
    ]);
    s.force_permanent_on_battlefield(0, "Quandrix, the Proof");
    s.force_permanent_on_battlefield(0, SILVERQUILL);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    pin_library_top(&mut s, 0, &["Lightning Bolt"]);
    let divination = force_new_card_in_hand(&mut s, 0, "Divination");
    s.set_player_mana_pool(0, "UUU");
    cast_card(&mut s, divination);
    pay_cost(&mut s, false);
    resolve_top(&mut s);
    let bolt = offered_cards(&s)[0];
    select_card(&mut s, bolt);
    pay_cost(&mut s, true);
    assert!(s.choose_target(Target::Player(PlayerId(1))));
    casualty_victim(&mut s, "Gray Ogre");
    assert!(s.game().state.permanents[ogre].is_none());
    settle(&mut s);
    assert_eq!(s.life(1), 100 - 2 * 3);
}

#[test]
fn prismari_granted_spell_storm_copies_outlive_their_countered_original() {
    use crate::support::{
        game::force_new_card_in_hand,
        play::{cast_card, resolve_top, settle},
    };
    let mut s = granted_spell_setup(&[
        "Prismari, the Inspiration",
        "Lightning Bolt",
        "Counterspell",
    ]);
    s.force_permanent_on_battlefield(0, "Prismari, the Inspiration");
    cast_bolt(&mut s, 1);
    settle(&mut s);
    let bolt = cast_bolt(&mut s, 0);
    resolve_top(&mut s);
    settle_new_targets(&mut s);
    assert_eq!(s.game().state.stack_objects.len(), 2, "original and copy");
    let counter = force_new_card_in_hand(&mut s, 1, "Counterspell");
    s.set_player_mana_pool(1, "UU");
    s.pass_priority();
    cast_card(&mut s, counter);
    // The copy is not a card; the original is the lower spell.
    assert!(s.choose_target(Target::StackSpell(bolt)));
    settle(&mut s);
    assert_eq!(s.life(1), 97, "only the copy dealt damage");

    // The countered spell still counts: bolt, bolt and Counterspell precede.
    let before = s.life(1);
    cast_bolt(&mut s, 0);
    settle(&mut s);
    assert_eq!(before - s.life(1), 3 * 4);
}

/// Keep each new copy's target.
fn settle_new_targets(s: &mut Scenario) {
    use crate::support::play::choose;
    use managym::agent::action::ActionSpaceKind;
    while s.action_space().kind == ActionSpaceKind::ChooseTarget {
        choose(s, |action| matches!(action, Action::Decline { .. }));
    }
}

#[test]
fn quandrix_granted_spell_cascade_never_casts_a_face_that_costs_as_much() {
    use crate::support::{
        game::{force_new_card_in_hand, pin_library_top},
        inspect::offered_cards,
        play::{cast_card, resolve_top},
    };
    let mut s = granted_spell_setup(&["Quandrix, the Proof", "Divination", "Giant Killer"]);
    s.force_permanent_on_battlefield(0, "Quandrix, the Proof");
    pin_library_top(&mut s, 0, &["Giant Killer"]);
    let divination = force_new_card_in_hand(&mut s, 0, "Divination");
    s.set_player_mana_pool(0, "UUU");
    cast_card(&mut s, divination);
    resolve_top(&mut s);
    // Chop Down costs three, as much as Divination; only the creature is cast.
    let casts = (s.action_space().actions.iter())
        .filter(|action| !matches!(action, Action::Decline { .. }))
        .count();
    assert_eq!((offered_cards(&s).len(), casts), (1, 1));
}

const SPARKS: &str = "Choreographed Sparks";

/// Stop after the modes chosen so far, if "one or both" still asks.
fn finish_modes(s: &mut Scenario) {
    use crate::support::play::choose;
    if s.action_space().kind == managym::agent::action::ActionSpaceKind::Modal {
        choose(s, |action| matches!(action, Action::Decline { .. }));
    }
}

/// Answer the pending target choice with `spell`.
fn aim(s: &mut Scenario, spell: ObjectId) {
    if s.action_space().kind == managym::agent::action::ActionSpaceKind::ChooseTarget {
        assert!(s.choose_target(Target::StackSpell(spell)));
    }
}

/// Cast `name` from player 0's hand and return its spell as it stands.
fn cast_spell_now(s: &mut Scenario, name: &str) -> ObjectId {
    use crate::support::{inspect::now, play::cast_owned};
    let card = cast_owned(s, name);
    now(s, card)
}

fn spells_on_stack(s: &Scenario) -> usize {
    use managym::state::stack_object::StackObject;
    (s.game().state.stack_objects.iter())
        .filter(|object| matches!(object, StackObject::Spell(_)))
        .count()
}

#[test]
fn spell_copy_sparks_copies_an_instant_with_a_new_target() {
    use crate::support::play::{choose_mode, resolve_top, settle};
    let mut s = granted_spell_setup(&[SPARKS, "Lightning Bolt"]);
    s.set_player_mana_pool(0, "RRR");
    let bolt = cast_bolt(&mut s, 0);
    s.set_player_mana_pool(0, "RR");
    cast_spell_now(&mut s, SPARKS);
    choose_mode(&mut s, 0);
    finish_modes(&mut s);
    aim(&mut s, bolt);
    resolve_top(&mut s);
    assert!(s.choose_target(Target::Player(PlayerId(0))));
    settle(&mut s);
    assert_eq!((s.life(0), s.life(1)), (97, 97));
}

#[test]
fn spell_copy_sparks_cannot_be_copied() {
    use crate::support::play::{choose_mode, resolve_top};
    let mut s = granted_spell_setup(&["Choreographed Sparks", "Lightning Bolt"]);
    let bolt = cast_bolt(&mut s, 0);
    let mut sparks = Vec::new();
    for target in 0..2 {
        s.set_player_mana_pool(0, "RR");
        let spell = cast_spell_now(&mut s, SPARKS);
        choose_mode(&mut s, 0);
        finish_modes(&mut s);
        // The first Sparks aims at the Bolt, the second at the first.
        aim(&mut s, if target == 0 { bolt } else { sparks[0] });
        sparks.push(spell);
    }
    let before = spells_on_stack(&s);
    resolve_top(&mut s);
    assert_eq!(spells_on_stack(&s), before - 1, "no copy of Sparks");
}

#[test]
fn spell_copy_sparks_creature_token_has_haste_and_is_sacrificed_at_the_end_step() {
    use crate::support::play::{choose_mode, resolve_top, settle};
    let mut s = granted_spell_setup(&[SPARKS, "Gray Ogre"]);
    s.set_player_mana_pool(0, "RRRRR");
    let ogre = cast_spell_now(&mut s, "Gray Ogre");
    cast_spell_now(&mut s, SPARKS);
    choose_mode(&mut s, 1);
    finish_modes(&mut s);
    aim(&mut s, ogre);
    resolve_top(&mut s);
    assert_eq!(spells_on_stack(&s), 2, "the Ogre and its copy");
    settle(&mut s);

    let ogres = s.battlefield_permanents_named(0, "Gray Ogre");
    assert_eq!(ogres.len(), 2);
    let original = permanent_of(&s, ogre).unwrap();
    let token = ogres.into_iter().find(|&id| id != original).unwrap();
    let hasty = |s: &Scenario, id| s.game().characteristics(id).keywords.has(Keyword::Haste);
    assert!(hasty(&s, token));
    assert!(!hasty(&s, original));

    // The gained abilities are not copiable values (CR 707.2).
    let mut copied = s.clone();
    let others = [permanent_of(&copied, ogre).unwrap()];
    copy_permanent(&mut copied, token, others, EffectDuration::Indefinite);
    for id in copied.battlefield_permanents_named(0, "Gray Ogre") {
        assert_eq!(hasty(&copied, id), id == token);
    }

    s.advance_to_step(StepKind::End);
    settle(&mut s);
    assert_eq!(s.battlefield_permanents_named(0, "Gray Ogre"), [original]);
}

#[test]
fn spell_copy_sparks_copy_of_a_legend_is_subject_to_the_legend_rule() {
    use crate::support::play::{choose_mode, resolve_top, settle};
    let page = "Page, Loose Leaf";
    let mut s = granted_spell_setup(&[SPARKS, page]);
    s.set_player_mana_pool(0, "RRRRR");
    let legend = cast_spell_now(&mut s, page);
    cast_spell_now(&mut s, SPARKS);
    choose_mode(&mut s, 1);
    finish_modes(&mut s);
    aim(&mut s, legend);
    resolve_top(&mut s);
    // The copy resolves first, then the original joins it (CR 704.5j).
    resolve_top(&mut s);
    assert_eq!(s.battlefield_permanents_named(0, page).len(), 1);
    resolve_top(&mut s);
    settle(&mut s);
    assert_eq!(s.battlefield_permanents_named(0, page).len(), 1);
}

#[test]
fn spell_copy_sparks_token_is_sacrificed_by_whoever_controls_it() {
    use crate::support::play::{choose_mode, resolve_top, settle};
    let mut s = granted_spell_setup(&[SPARKS, "Gray Ogre"]);
    s.set_player_mana_pool(0, "RRRRR");
    let ogre = cast_spell_now(&mut s, "Gray Ogre");
    cast_spell_now(&mut s, SPARKS);
    choose_mode(&mut s, 1);
    finish_modes(&mut s);
    aim(&mut s, ogre);
    resolve_top(&mut s);
    settle(&mut s);
    let original = permanent_of(&s, ogre).unwrap();
    let token = (s.battlefield_permanents_named(0, "Gray Ogre").into_iter())
        .find(|&id| id != original)
        .unwrap();
    let affected = s.game().affected_permanent(token).unwrap();
    s.game_mut().apply_continuous(
        None,
        PlayerId(1),
        [affected],
        Modification::Control,
        EffectDuration::Indefinite,
    );
    settle(&mut s);
    assert_eq!(s.battlefield_permanents_named(1, "Gray Ogre"), [token]);

    s.advance_to_step(StepKind::End);
    settle(&mut s);
    assert!(s.battlefield_permanents_named(1, "Gray Ogre").is_empty());
    assert_eq!(s.battlefield_permanents_named(0, "Gray Ogre"), [original]);
}

#[test]
fn spell_copy_sparks_does_both_modes() {
    use crate::support::play::{choose_mode, settle};
    let mut s = granted_spell_setup(&[SPARKS, "Gray Ogre", "Lightning Bolt"]);
    s.set_player_mana_pool(0, "RRRRR");
    let ogre = cast_spell_now(&mut s, "Gray Ogre");
    let bolt = cast_bolt(&mut s, 0);
    s.set_player_mana_pool(0, "RR");
    cast_spell_now(&mut s, SPARKS);
    choose_mode(&mut s, 0);
    choose_mode(&mut s, 1);
    for target in [bolt, ogre] {
        aim(&mut s, target);
    }
    crate::support::play::resolve_top(&mut s);
    settle_new_targets(&mut s);
    settle(&mut s);
    assert_eq!(s.life(1), 100 - 2 * 3);
    assert_eq!(s.battlefield_permanents_named(0, "Gray Ogre").len(), 2);
}

#[test]
fn spell_copy_aziza_and_mica_copy_resolves_even_if_the_spell_is_countered() {
    use crate::support::{
        game::force_new_card_in_hand,
        inspect::{card_of, offered_cards},
        play::{cast_card, resolve_top, select_card, settle},
    };
    for copier in ["Aziza, Mage Tower Captain", "Mica, Reader of Ruins"] {
        for pay in [true, false] {
            let mut s = granted_spell_setup(&[
                copier,
                "Lightning Bolt",
                "Counterspell",
                "Gray Ogre",
                "Page, Loose Leaf",
            ]);
            s.force_permanent_on_battlefield(0, copier);
            for _ in 0..2 {
                s.force_permanent_on_battlefield(0, "Gray Ogre");
            }
            let artifact = s.force_permanent_on_battlefield(0, "Page, Loose Leaf");
            let bolt = cast_bolt(&mut s, 0);
            assert_eq!(triggers_on_stack(&s), 1);
            let counter = force_new_card_in_hand(&mut s, 1, "Counterspell");
            s.set_player_mana_pool(1, "UU");
            s.pass_priority();
            cast_card(&mut s, counter);
            assert!(s.choose_target(Target::StackSpell(bolt)));
            resolve_top(&mut s);
            resolve_top(&mut s);
            // The selection is the payment question; Decline refuses it.
            if !pay {
                crate::support::play::choose(&mut s, |a| matches!(a, Action::Decline { .. }));
            } else {
                // Aziza taps three creatures; Mica sacrifices the artifact.
                while s.action_space().kind != managym::agent::action::ActionSpaceKind::ChooseTarget
                {
                    let object = if copier.starts_with("Aziza") {
                        offered_cards(&s)[0]
                    } else {
                        card_of(&s, artifact)
                    };
                    select_card(&mut s, object);
                }
                settle_new_targets(&mut s);
            }
            settle(&mut s);
            assert_eq!(s.life(1), if pay { 97 } else { 100 }, "{copier}");
        }
    }
}

#[test]
fn spell_copy_social_snub_copies_only_while_you_control_a_creature() {
    use crate::support::{
        inspect::card_of,
        play::{select_card, settle},
    };
    use managym::agent::action::ActionSpaceKind;
    let mut s = granted_spell_setup(&["Social Snub", "Gray Ogre", "Hill Giant"]);
    s.set_player_mana_pool(0, "WBB");
    let mut bare = s.clone();
    cast_spell_now(&mut bare, "Social Snub");
    assert_eq!(triggers_on_stack(&bare), 0);

    let mine = [0, 1].map(|_| s.force_permanent_on_battlefield(0, "Gray Ogre"));
    for name in ["Gray Ogre", "Hill Giant", "Hill Giant"] {
        s.force_permanent_on_battlefield(1, name);
    }
    cast_spell_now(&mut s, "Social Snub");
    assert_eq!(triggers_on_stack(&s), 1);
    crate::support::play::resolve_top(&mut s);
    pay_cost(&mut s, true);
    crate::support::play::resolve_top(&mut s);
    // The turn's player chooses first, then each other player (CR 101.4);
    // nothing leaves until both have chosen.
    assert_eq!(s.action_space().player, Some(PlayerId(0)));
    let victim = card_of(&s, mine[0]);
    select_card(&mut s, victim);
    assert_eq!(s.action_space().player, Some(PlayerId(1)));
    assert!(s.game().state.permanents[mine[0]].is_some());
    while s.action_space().kind != ActionSpaceKind::Priority {
        let theirs = s.battlefield_permanents_named(1, "Hill Giant")[0];
        let object = card_of(&s, theirs);
        select_card(&mut s, object);
    }
    settle(&mut s);
    assert_eq!((s.life(0), s.life(1)), (102, 98));
}

// Turn event history.

/// Give `source` an ability that exiles every card in its controller's
/// graveyard at once, activate it and settle.
fn history_exile_own_graveyard(s: &mut Scenario, source: PermanentId) {
    use crate::support::play::{activate, resolve_top};
    use managym::state::{
        ability::{Actor, Effect, ObjectSelector},
        card::ActivatedAbilityDefinition,
        predicate::CardPredicate,
    };
    let object = card_of(s, source);
    let index = s.game().state[object].activated_abilities.len();
    s.game_mut().state[object]
        .activated_abilities
        .push(ActivatedAbilityDefinition {
            effects: vec![Effect::exile(ObjectSelector::graveyard(
                Actor::You,
                CardPredicate::default(),
            ))],
            ..Default::default()
        });
    s.game_mut().scenario_refresh_priority().unwrap();
    activate(s, source, index);
    resolve_top(s);
    settle(s);
}

fn history_to_end_step(s: &mut Scenario) {
    s.advance_to_active_step(0, StepKind::End);
    settle(s);
}

#[test]
fn history_graveyard_exits_trigger_each_watcher_once_per_batch() {
    use crate::support::{
        game::plant_in_graveyard,
        inspect::{counters, pt_modifications},
    };
    let watchers = [
        "Spirit Mascot",
        "Garrison Excavator",
        "Hardened Academic",
        "Owlin Historian",
        "Ark of Hunger",
    ];
    let mut s = five_color_setup(&[&watchers[..], &["Gray Ogre"]].concat());
    let ids = watchers.map(|name| s.force_permanent_on_battlefield(0, name));
    plant_in_graveyard(&mut s, 0, "Gray Ogre");
    plant_in_graveyard(&mut s, 0, "Gray Ogre");
    history_exile_own_graveyard(&mut s, ids[0]);

    // One Excavator token, one Mascot counter and one Academic counter.
    assert_eq!(s.battlefield_permanents_named(0, "Spirit Token").len(), 1);
    let total: i32 = ids.iter().map(|&id| counters(&s, id)).sum();
    assert_eq!(total, 2);
    assert_eq!(pt_modifications(&s, ids[3]), (1, 1));
    s.assert_life(0, 21);
    s.assert_life(1, 19);
}

#[test]
fn history_ark_mills_a_card_that_may_be_played_this_turn() {
    use crate::support::{
        game::pin_top,
        inspect::{can_play_land, now},
        play::{activate, choose},
    };
    let mut s = five_color_setup(&["Ark of Hunger"]);
    let ark = s.force_permanent_on_battlefield(0, "Ark of Hunger");
    let top = pin_top(&mut s, &["Mountain"])[0];
    s.game_mut().scenario_refresh_priority().unwrap();
    activate(&mut s, ark, 0);
    settle(&mut s);
    let milled = now(&s, top);
    assert_eq!(zone_of(&s, milled), Some(ZoneType::Graveyard));
    assert!(can_play_land(&s, milled));
    // Playing it takes it out of the graveyard, which the Ark sees.
    choose(
        &mut s,
        |a| matches!(a, Action::PlayLand { object, .. } if *object == milled),
    );
    settle(&mut s);
    s.assert_life(0, 21);
    s.assert_life(1, 19);
}

#[test]
fn history_antiquities_counts_every_spirit_only_when_cast_outside_hand() {
    use crate::support::{game::plant_in_graveyard, inspect::counters, play::cast};
    let mut s = five_color_setup(&["Antiquities on the Loose", "Spirit Mascot"]);
    let mascot = s.force_permanent_on_battlefield(0, "Spirit Mascot");
    cast(&mut s, "Antiquities on the Loose");
    settle(&mut s);
    assert_eq!(s.battlefield_permanents_named(0, "Spirit Token").len(), 2);
    assert_eq!(counters(&s, mascot), 0);

    let card = plant_in_graveyard(&mut s, 0, "Antiquities on the Loose");
    s.set_player_mana_pool(0, "WWWWWW");
    cast_card(&mut s, card);
    settle(&mut s);
    let tokens = s.battlefield_permanents_named(0, "Spirit Token");
    assert_eq!(tokens.len(), 4);
    assert!(tokens.iter().all(|&token| counters(&s, token) == 1));
    // One from its own graveyard trigger, one from Antiquities.
    assert_eq!(counters(&s, mascot), 2);
}

#[test]
fn history_burrog_barrage_needs_another_instant_or_sorcery() {
    use crate::support::play::cast;
    for another in [false, true] {
        let mut s = five_color_setup(&[
            "Burrog Barrage",
            "Lightning Bolt",
            "Gray Ogre",
            "Hill Giant",
        ]);
        let mine = s.force_permanent_on_battlefield(0, "Gray Ogre");
        let theirs = s.force_permanent_on_battlefield(1, "Hill Giant");
        let victim = card_of(&s, theirs);
        if another {
            cast(&mut s, "Lightning Bolt");
            assert!(s.choose_target(Target::Player(PlayerId(1))));
            settle(&mut s);
        }
        cast(&mut s, "Burrog Barrage");
        assert!(s.choose_target(Target::Permanent(mine)));
        assert!(s.choose_target(Target::Permanent(theirs)));
        settle(&mut s);
        let expected = if another {
            ZoneType::Graveyard
        } else {
            ZoneType::Battlefield
        };
        assert_eq!(zone_of(&s, victim), Some(expected), "another={another}");
    }
}

#[test]
fn history_ennis_counts_cards_put_into_exile_but_not_prepare_copies() {
    use crate::support::{
        game::{move_card, plant_in_graveyard},
        inspect::counters,
    };
    for exile_a_card in [false, true] {
        let mut s = five_color_setup(&["Ennis, Debate Moderator", "Adventurous Eater"]);
        let ennis = s.force_permanent_on_battlefield(0, "Ennis, Debate Moderator");
        // Preparing makes a copy of a spell in exile, which is not a card.
        enter_battlefield(&mut s, "Adventurous Eater");
        settle(&mut s);
        if exile_a_card {
            // The opponent's card counts too.
            let card = plant_in_graveyard(&mut s, 1, "Adventurous Eater");
            move_card(&mut s, card, ZoneType::Exile);
        }
        history_to_end_step(&mut s);
        assert_eq!(counters(&s, ennis), i32::from(exile_a_card));
    }
}

#[test]
fn history_ennis_returns_the_exiled_creature_as_a_new_object() {
    use crate::support::{game::set_counters, inspect::counters, play::enter_until_target};
    let mut s = five_color_setup(&["Ennis, Debate Moderator", "Gray Ogre"]);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    set_counters(&mut s, ogre, CounterKind::PlusOnePlusOne, 2);
    let ennis = enter_until_target(&mut s, "Ennis, Debate Moderator");
    assert!(s.choose_target(Target::Permanent(ogre)));
    settle(&mut s);
    assert!(s.battlefield_permanents_named(0, "Gray Ogre").is_empty());
    history_to_end_step(&mut s);
    let returned = s.battlefield_permanents_named(0, "Gray Ogre");
    assert_eq!(returned.len(), 1);
    assert_eq!(counters(&s, returned[0]), 0);
    let ennis = crate::support::inspect::now(&s, ennis);
    assert_eq!(counters(&s, permanent_of(&s, ennis).unwrap()), 1);
}

#[test]
fn history_primary_research_draws_only_after_a_card_left_your_graveyard() {
    use crate::support::{game::plant_in_graveyard, inspect::hand, play::enter_and_settle};
    for leaves in [false, true] {
        let mut s = five_color_setup(&["Primary Research", "Gray Ogre"]);
        if leaves {
            plant_in_graveyard(&mut s, 0, "Gray Ogre");
            enter_and_settle(&mut s, "Primary Research");
            assert_eq!(s.battlefield_permanents_named(0, "Gray Ogre").len(), 1);
        } else {
            s.force_permanent_on_battlefield(0, "Primary Research");
        }
        let before = hand(&s, 0).len();
        history_to_end_step(&mut s);
        assert_eq!(hand(&s, 0).len() - before, usize::from(leaves));
    }
}

#[test]
fn history_living_history_pumps_an_attacker_after_a_graveyard_exit() {
    use crate::support::{
        game::{clear_summoning_sickness, plant_in_graveyard},
        inspect::pt_modifications,
        play::attack_with,
    };
    for leaves in [false, true] {
        let mut s = five_color_setup(&["Living History", "Gray Ogre"]);
        let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
        clear_summoning_sickness(&mut s, ogre);
        s.force_permanent_on_battlefield(0, "Living History");
        if leaves {
            plant_in_graveyard(&mut s, 0, "Gray Ogre");
            history_exile_own_graveyard(&mut s, ogre);
        }
        s.advance_to_active_step(0, StepKind::DeclareAttackers);
        attack_with(&mut s, ogre);
        settle(&mut s);
        let expected = if leaves { (2, 0) } else { (0, 0) };
        assert_eq!(pt_modifications(&s, ogre), expected);
    }
}

#[test]
fn history_essenceknit_scholar_draws_after_your_creature_died() {
    use crate::support::{game::move_card, inspect::hand, play::enter_and_settle};
    for died in [false, true] {
        let mut s = five_color_setup(&["Essenceknit Scholar", "Gray Ogre"]);
        enter_and_settle(&mut s, "Essenceknit Scholar");
        assert_eq!(s.battlefield_permanents_named(0, "Pest Token").len(), 1);
        if died {
            let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
            let object = card_of(&s, ogre);
            move_card(&mut s, object, ZoneType::Graveyard);
        }
        let before = hand(&s, 0).len();
        history_to_end_step(&mut s);
        assert_eq!(hand(&s, 0).len() - before, usize::from(died));
    }
}

#[test]
fn history_arnyn_reads_the_dead_creatures_last_power_and_toughness() {
    use crate::support::{game::until_end_of_turn, play::target_opponent};
    for shrunk in [false, true] {
        let mut s = five_color_setup(&["Arnyn, Deathbloom Botanist", "Gray Ogre"]);
        s.force_permanent_on_battlefield(0, "Arnyn, Deathbloom Botanist");
        let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
        let object = card_of(&s, ogre);
        if shrunk {
            until_end_of_turn(
                &mut s,
                ogre,
                Modification::ModifyPt {
                    power: -1,
                    toughness: 0,
                },
            );
        }
        crate::support::game::move_card(&mut s, object, ZoneType::Graveyard);
        s.game_mut().scenario_refresh_priority().unwrap();
        if shrunk {
            s.pass_priority();
            if s.action_space().kind == managym::agent::action::ActionSpaceKind::ChooseTarget {
                target_opponent(&mut s);
            }
        }
        settle(&mut s);
        s.assert_life(1, if shrunk { 18 } else { 20 });
        s.assert_life(0, if shrunk { 22 } else { 20 });
    }
}

#[test]
fn history_mage_tower_referee_grows_before_the_multicolored_spell_resolves() {
    use crate::support::{
        inspect::counters,
        play::{cast, resolve_top},
    };
    let mut s = five_color_setup(&["Mage Tower Referee", "Spirit Mascot", "Gray Ogre"]);
    let referee = s.force_permanent_on_battlefield(0, "Mage Tower Referee");
    cast(&mut s, "Gray Ogre");
    settle(&mut s);
    assert_eq!(counters(&s, referee), 0);
    cast(&mut s, "Spirit Mascot");
    resolve_top(&mut s);
    assert_eq!(counters(&s, referee), 1);
    assert!(s
        .battlefield_permanents_named(0, "Spirit Mascot")
        .is_empty());
}

#[test]
fn history_wilt_costs_less_after_a_graveyard_exit_and_exiles_the_creature() {
    use crate::support::{
        game::{force_new_card_in_hand, plant_in_graveyard},
        inspect::can_cast,
    };
    let mut s = five_color_setup(&["Wilt in the Heat", "Gray Ogre"]);
    let helper = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let theirs = s.force_permanent_on_battlefield(1, "Gray Ogre");
    let victim = card_of(&s, theirs);
    let wilt = force_new_card_in_hand(&mut s, 0, "Wilt in the Heat");
    plant_in_graveyard(&mut s, 0, "Gray Ogre");
    s.set_player_mana_pool(0, "RW");
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(!can_cast(&s, wilt));
    history_exile_own_graveyard(&mut s, helper);
    s.set_player_mana_pool(0, "RW");
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(can_cast(&s, wilt));
    cast_card(&mut s, wilt);
    assert!(s.choose_target(Target::Permanent(theirs)));
    let on_stack = crate::support::inspect::now(&s, wilt);
    let cost = s.game().state[on_stack].mana_cost.as_ref().unwrap();
    assert_eq!(cost.mana_value, 4);
    settle(&mut s);
    assert_eq!(zone_of(&s, victim), Some(ZoneType::Exile));
}

#[test]
fn history_primary_research_counts_x_as_zero_in_the_graveyard() {
    use crate::support::{
        game::plant_in_graveyard, inspect::offered_targets, play::enter_until_target,
    };
    let mut s = five_color_setup(&["Primary Research", "Marketback Walker"]);
    let walker = plant_in_graveyard(&mut s, 0, "Marketback Walker");
    enter_until_target(&mut s, "Primary Research");
    assert!(offered_targets(&s).contains(&Target::GraveyardCard(walker)));
}

fn mana_total(s: &Scenario, player: usize) -> u32 {
    s.game().state.players[player].mana_pool.total() as u32
}

/// Unfunded five-color game with `lands` of one name already untapped.
fn mana_setup(names: &[&str], lands: &[(&str, usize)]) -> Scenario {
    let mut s = crate::support::game::five_color_unfunded_setup(names);
    for (land, count) in lands {
        crate::support::game::force_lands(&mut s, 0, land, *count);
    }
    s
}

fn mana_ready(s: &mut Scenario, name: &str) -> PermanentId {
    let id = s.force_permanent_on_battlefield(0, name);
    crate::support::game::clear_summoning_sickness(s, id);
    s.game_mut().scenario_refresh_priority().unwrap();
    id
}

#[test]
fn mana_rubble_rouser_reflexive_trigger_waits_for_the_spell_it_pays_for() {
    use crate::support::{
        game::{move_to_hand, plant_in_graveyard},
        inspect::{can_cast, now, tapped},
        play::{pay_rest, resolve_top},
    };
    let mut s = mana_setup(
        &["Rubble Rouser", "Gray Ogre", "Raging Goblin"],
        &[("Plains", 2)],
    );
    let rouser = mana_ready(&mut s, "Rubble Rouser");
    let ogre = move_to_hand(&mut s, "Gray Ogre");
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(!can_cast(&s, ogre), "no graveyard card, no red mana");
    let fodder = plant_in_graveyard(&mut s, 0, "Raging Goblin");
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(can_cast(&s, ogre));
    cast_card(&mut s, ogre);
    pay_rest(&mut s);
    assert!(tapped(&s, rouser));
    assert_eq!(zone_of(&s, fodder), Some(ZoneType::Exile));
    assert_eq!(s.game().state.stack_objects.len(), 2, "spell, then trigger");
    s.assert_life(1, 20);
    resolve_top(&mut s);
    s.assert_life(1, 19);
    s.assert_life(0, 20);
    let spell = now(&s, ogre);
    assert_eq!(zone_of(&s, spell), Some(ZoneType::Stack));
}

#[test]
fn mana_rubble_rouser_keeps_the_graveyard_when_lands_suffice() {
    use crate::support::{
        game::plant_in_graveyard,
        play::{cast, pay_rest},
    };
    let mut s = mana_setup(
        &["Rubble Rouser", "Gray Ogre", "Raging Goblin"],
        &[("Mountain", 3)],
    );
    mana_ready(&mut s, "Rubble Rouser");
    let card = plant_in_graveyard(&mut s, 0, "Raging Goblin");
    s.game_mut().mana_payment = [managym::state::player::ManaPayment::Auto; 2];
    cast(&mut s, "Gray Ogre");
    pay_rest(&mut s);
    assert_eq!(zone_of(&s, card), Some(ZoneType::Graveyard));
}

#[test]
fn mana_rubble_rouser_may_discard_then_draw_as_it_enters() {
    use crate::support::{
        game::{enter_battlefield, force_new_card_in_hand},
        play::{resolve_top, select_card},
    };
    let mut s = mana_setup(&["Rubble Rouser", "Gray Ogre"], &[]);
    let card = force_new_card_in_hand(&mut s, 0, "Plains");
    enter_battlefield(&mut s, "Rubble Rouser");
    s.pass_priority();
    resolve_top(&mut s);
    select_card(&mut s, card);
    settle(&mut s);
    assert_eq!(s.zone_size(0, ZoneType::Graveyard), 1);
    s.assert_zone_size(0, ZoneType::Hand, 1);
}

#[test]
fn mana_sculpt_returns_the_spent_mana_in_the_next_main_phase() {
    use crate::support::{
        game::move_to_hand,
        play::{cast, spend_colorless},
    };
    for wizard in [true, false] {
        let mut s = five_color_setup(&["Mana Sculpt", "Gray Ogre", "Hydro-Channeler"]);
        if wizard {
            s.force_permanent_on_battlefield(0, "Hydro-Channeler");
        }
        let ogre = cast(&mut s, "Gray Ogre");
        spend_colorless(&mut s);
        let sculpt = move_to_hand(&mut s, "Mana Sculpt");
        s.game_mut().scenario_refresh_priority().unwrap();
        cast_card(&mut s, sculpt);
        if s.action_space().kind == managym::agent::action::ActionSpaceKind::ChooseTarget {
            assert!(s.choose_target(Target::StackSpell(ogre)));
        }
        spend_colorless(&mut s);
        settle(&mut s);
        assert_eq!(s.zone_size(0, ZoneType::Graveyard), 2);
        // Cast in the first main phase: the mana waits for the next one.
        s.advance_to_phase(managym::flow::turn::PhaseKind::PostcombatMain);
        settle(&mut s);
        assert_eq!(mana_total(&s, 0), if wizard { 3 } else { 0 });
    }
}

#[test]
fn mana_paintmage_adds_mana_only_instants_and_sorceries_can_use() {
    use crate::support::{game::move_to_hand, inspect::can_cast};
    let mut s = mana_setup(
        &["Abstract Paintmage", "Lightning Bolt", "Raging Goblin"],
        &[],
    );
    s.force_permanent_on_battlefield(0, "Abstract Paintmage");
    s.advance_to_active_step(1, StepKind::Main);
    s.advance_to_active_step(0, StepKind::Main);
    settle(&mut s);
    assert_eq!(mana_total(&s, 0), 2);
    let bolt = move_to_hand(&mut s, "Lightning Bolt");
    let goblin = move_to_hand(&mut s, "Raging Goblin");
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(can_cast(&s, bolt));
    assert!(!can_cast(&s, goblin));
}

#[test]
fn mana_hydro_channeler_restricts_both_of_its_abilities() {
    use crate::support::{game::move_to_hand, inspect::can_cast};
    for (lands, spell, creature) in [
        (0, "Ancestral Recall", "Aegis Turtle"),
        (1, "Lightning Bolt", "Raging Goblin"),
    ] {
        let mut s = mana_setup(&["Hydro-Channeler", spell, creature], &[("Plains", lands)]);
        mana_ready(&mut s, "Hydro-Channeler");
        let spell = move_to_hand(&mut s, spell);
        let creature = move_to_hand(&mut s, creature);
        s.game_mut().scenario_refresh_priority().unwrap();
        assert!(can_cast(&s, spell));
        assert!(!can_cast(&s, creature));
    }
}

#[test]
fn mana_tablet_mills_a_playable_card_and_restricts_its_double_red() {
    use crate::support::{
        game::{move_to_hand, pin_library_top},
        inspect::{can_cast, can_play_land, now},
        play::enter_and_settle,
    };
    let mut s = mana_setup(
        &["Tablet of Discovery", "Lightning Strike", "Gray Ogre"],
        &[],
    );
    let top = pin_library_top(&mut s, 0, &["Mountain"])[0];
    enter_and_settle(&mut s, "Tablet of Discovery");
    let milled = now(&s, top);
    assert_eq!(zone_of(&s, milled), Some(ZoneType::Graveyard));
    assert!(can_play_land(&s, milled));
    // {R}{R} is for instants and sorceries; {R} alone cannot reach {2}{R}.
    let strike = move_to_hand(&mut s, "Lightning Strike");
    let ogre = move_to_hand(&mut s, "Gray Ogre");
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(can_cast(&s, strike));
    assert!(!can_cast(&s, ogre));
}

#[test]
fn mana_resonating_lute_doubles_lands_for_instants_and_sorceries_only() {
    use crate::support::{game::move_to_hand, inspect::can_cast};
    let mut s = mana_setup(
        &["Resonating Lute", "Lightning Strike", "Gray Ogre"],
        &[("Mountain", 1)],
    );
    s.force_permanent_on_battlefield(0, "Resonating Lute");
    let strike = move_to_hand(&mut s, "Lightning Strike");
    let ogre = move_to_hand(&mut s, "Gray Ogre");
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(can_cast(&s, strike));
    assert!(!can_cast(&s, ogre));
}

#[test]
fn mana_resonating_lute_draws_even_if_the_hand_shrinks_after_activation() {
    use crate::support::{
        game::{force_new_card_in_hand, move_card},
        inspect::hand,
        play::{activate, offers_ability},
    };
    let mut s = mana_setup(&["Resonating Lute"], &[]);
    let lute = mana_ready(&mut s, "Resonating Lute");
    for _ in 0..6 {
        force_new_card_in_hand(&mut s, 0, "Plains");
    }
    assert!(!offers_ability(&mut s, lute, 0));
    force_new_card_in_hand(&mut s, 0, "Plains");
    assert!(offers_ability(&mut s, lute, 0));
    activate(&mut s, lute, 0);
    for card in hand(&s, 0).into_iter().take(3) {
        move_card(&mut s, card, ZoneType::Graveyard);
    }
    s.game_mut().scenario_refresh_priority().unwrap();
    settle(&mut s);
    s.assert_zone_size(0, ZoneType::Hand, 5);
}

#[test]
fn mana_great_hall_becomes_a_wizard_once_and_grows_on_instants() {
    use crate::support::{
        inspect::{observed, pt_modifications},
        play::{activate, cast, resolve_top, target_opponent},
    };
    let mut s = five_color_setup(&["Great Hall of the Biblioplex", "Lightning Bolt"]);
    let hall = mana_ready(&mut s, "Great Hall of the Biblioplex");
    activate(&mut s, hall, 1);
    settle(&mut s);
    let card = observed(&s, hall);
    assert_eq!((card.power, card.toughness), (2, 4));
    // "If this land isn't a creature": a second activation changes nothing.
    activate(&mut s, hall, 1);
    settle(&mut s);
    cast(&mut s, "Lightning Bolt");
    target_opponent(&mut s);
    resolve_top(&mut s);
    assert_eq!(pt_modifications(&s, hall), (1, 0), "one granted trigger");
}

#[test]
fn mana_great_hall_pays_one_life_and_cannot_tap_while_newly_a_creature() {
    use crate::support::{
        game::move_to_hand,
        inspect::can_cast,
        play::{activate, offers_ability, pay_rest},
    };
    let mut s = mana_setup(
        &[
            "Great Hall of the Biblioplex",
            "Lightning Bolt",
            "Raging Goblin",
        ],
        &[("Plains", 5)],
    );
    let hall = s.force_permanent_on_battlefield(0, "Great Hall of the Biblioplex");
    let bolt = move_to_hand(&mut s, "Lightning Bolt");
    let goblin = move_to_hand(&mut s, "Raging Goblin");
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(can_cast(&s, bolt));
    assert!(!can_cast(&s, goblin));
    activate(&mut s, hall, 1);
    pay_rest(&mut s);
    settle(&mut s);
    assert!(!offers_ability(&mut s, hall, 0), "summoning sick");
}

#[test]
fn mana_manawurm_grows_by_mana_spent_before_the_spell_resolves() {
    use crate::support::{
        inspect::pt_modifications,
        play::{cast, resolve_top, spend_colorless, target_opponent},
    };
    let mut s = five_color_setup(&["Aberrant Manawurm", "Lightning Strike"]);
    let wurm = s.force_permanent_on_battlefield(0, "Aberrant Manawurm");
    cast(&mut s, "Lightning Strike");
    target_opponent(&mut s);
    spend_colorless(&mut s);
    resolve_top(&mut s);
    assert_eq!(pt_modifications(&s, wurm), (2, 0));
    s.assert_life(1, 20);
}

#[test]
fn mana_diary_pages_reduce_its_draw_down_to_free() {
    use crate::support::{
        game::set_counters,
        inspect::counters_of,
        play::{activate, cast, offers_ability, target_opponent},
    };
    let mut s = mana_setup(&["Diary of Dreams", "Lightning Bolt"], &[("Mountain", 1)]);
    let diary = s.force_permanent_on_battlefield(0, "Diary of Dreams");
    assert!(!offers_ability(&mut s, diary, 0));
    cast(&mut s, "Lightning Bolt");
    target_opponent(&mut s);
    settle(&mut s);
    assert_eq!(counters_of(&s, diary, CounterKind::Page), 1);
    set_counters(&mut s, diary, CounterKind::Page, 6);
    assert!(offers_ability(&mut s, diary, 0), "free with six pages");
    activate(&mut s, diary, 0);
    settle(&mut s);
    s.assert_zone_size(0, ZoneType::Hand, 1);
}

/// Wizards ruling on Mana Sculpt: an uncounterable target stays and still pays
/// out; an illegal target means nothing happens.
#[test]
fn mana_sculpt_ruling_distinguishes_uncounterable_from_illegal_targets() {
    use crate::support::{game::move_to_hand, play::cast};
    for (target, illegal, expected) in [
        ("Tokka & Rahzar, Terrible Twos", false, 2),
        ("Gray Ogre", true, 0),
    ] {
        let mut s = five_color_setup(&["Mana Sculpt", "Counterspell", "Hydro-Channeler", target]);
        s.force_permanent_on_battlefield(0, "Hydro-Channeler");
        s.game_mut().mana_payment = [managym::state::player::ManaPayment::Auto; 2];
        let spell = cast(&mut s, target);
        let respond = |s: &mut Scenario, name: &str| {
            let card = move_to_hand(s, name);
            s.game_mut().scenario_refresh_priority().unwrap();
            cast_card(s, card);
            if s.action_space().kind == managym::agent::action::ActionSpaceKind::ChooseTarget {
                assert!(s.choose_target(Target::StackSpell(spell)));
            }
        };
        respond(&mut s, "Mana Sculpt");
        if illegal {
            respond(&mut s, "Counterspell");
        }
        settle(&mut s);
        s.advance_to_phase(managym::flow::turn::PhaseKind::PostcombatMain);
        settle(&mut s);
        assert_eq!(mana_total(&s, 0), expected, "{target}");
    }
}

/// Choose one still-legal graveyard or permanent target and resolve.
fn grant_target_and_settle(s: &mut Scenario, target: Target) {
    assert!(s.choose_target(target), "{target:?} is not offered");
    settle(s);
}

/// How many distinct ways `card` may be cast right now.
fn grant_cast_offers(s: &mut Scenario, card: ObjectId) -> usize {
    s.game_mut().scenario_refresh_priority().unwrap();
    s.action_space()
        .actions
        .iter()
        .filter(|a| matches!(a, Action::CastSpell { object, .. } if *object == card))
        .count()
}

/// Cast Flashback on `card` in player 0's graveyard.
fn grant_flashback(s: &mut Scenario, card: ObjectId) {
    use crate::support::{game::move_to_hand, play::spend_colorless};
    let flashback = move_to_hand(s, "Flashback");
    s.game_mut().scenario_refresh_priority().unwrap();
    cast_card(s, flashback);
    assert!(s.choose_target(Target::GraveyardCard(card)));
    spend_colorless(s);
    settle(s);
}

#[test]
fn grant_flashback_costs_the_cards_own_mana_cost_and_ends_with_the_turn() {
    use crate::support::{game::plant_in_graveyard, play::target_opponent};

    let mut s = five_color_setup(&["Flashback", "Lightning Bolt"]);
    let bolt = plant_in_graveyard(&mut s, 0, "Lightning Bolt");
    grant_flashback(&mut s, bolt);

    let mut later = s.clone();
    later.advance_to_active_step(0, StepKind::Upkeep);
    later.advance_to_active_step(1, StepKind::Main);
    later.advance_to_active_step(0, StepKind::Main);
    later.set_player_mana_pool(0, "R");
    assert!(!castable(&mut later, bolt));

    only_pool(&mut s, "R");
    cast_card(&mut s, bolt);
    target_opponent(&mut s);
    settle(&mut s);
    s.assert_life(1, 17);
    assert_eq!(zone_of(&s, bolt), Some(ZoneType::Exile));
}

/// Wizards ruling on Flashback: with several instances of flashback, any of
/// the costs may be paid.
#[test]
fn grant_flashback_ruling_keeps_a_printed_flashback_cost_available() {
    use crate::support::game::plant_in_graveyard;

    let mut s = five_color_setup(&["Flashback", "Think Twice"]);
    let think = plant_in_graveyard(&mut s, 0, "Think Twice");
    only_pool(&mut s, "CCU");
    assert_eq!(grant_cast_offers(&mut s, think), 1, "printed {{2}}{{U}}");
    s.set_player_mana_pool(0, "20WWWWUUUURRRR");
    grant_flashback(&mut s, think);
    only_pool(&mut s, "CCU");
    assert_eq!(grant_cast_offers(&mut s, think), 2);
    only_pool(&mut s, "CU");
    assert_eq!(grant_cast_offers(&mut s, think), 1, "granted {{1}}{{U}}");
}

/// Wizards rulings on Flashback: X is still chosen and paid, additional costs
/// may still be paid, and no other alternative cost is on offer.
#[test]
fn grant_flashback_ruling_chooses_x_and_pays_kicker() {
    use crate::support::{
        game::plant_in_graveyard,
        inspect::top_spell,
        play::{choose, choose_mode, target_opponent},
    };

    let mut s = five_color_setup(&["Flashback", "Mind Twist"]);
    let twist = plant_in_graveyard(&mut s, 0, "Mind Twist");
    grant_flashback(&mut s, twist);
    only_pool(&mut s, "CCB");
    cast_card(&mut s, twist);
    choose_mode(&mut s, 2);
    target_opponent(&mut s);
    assert_eq!(top_spell(&s).x, 2);
    assert_eq!(top_spell(&s).spent.total(), 3);

    let mut s = five_color_setup(&["Flashback", "Burst Lightning"]);
    let burst = plant_in_graveyard(&mut s, 0, "Burst Lightning");
    grant_flashback(&mut s, burst);
    only_pool(&mut s, "CCCCR");
    assert_eq!(grant_cast_offers(&mut s, burst), 1);
    cast_card(&mut s, burst);
    choose(&mut s, |a| matches!(a, Action::PayCost { .. }));
    target_opponent(&mut s);
    assert!(top_spell(&s).kicked);
    settle(&mut s);
    s.assert_life(1, 16);
    assert_eq!(zone_of(&s, burst), Some(ZoneType::Exile));
}

/// Wizards rulings on Suspend Aggression: costs and timing apply, and each
/// owner's window runs to the end of that owner's next turn.
#[test]
fn grant_suspend_aggression_lets_each_owner_play_their_own_card() {
    use crate::support::{
        game::{move_to_hand, pin_top},
        inspect::{can_cast, card_of},
    };

    let mut s = five_color_setup(&["Suspend Aggression", "Gray Ogre", "Divination"]);
    let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
    let ogre = card_of(&s, ogre);
    let top = pin_top(&mut s, &["Divination"])[0];
    let spell = move_to_hand(&mut s, "Suspend Aggression");
    s.game_mut().scenario_refresh_priority().unwrap();
    cast_card(&mut s, spell);
    let permanent = permanent_of(&s, ogre).unwrap();
    grant_target_and_settle(&mut s, Target::Permanent(permanent));
    assert_eq!(zone_of(&s, ogre), Some(ZoneType::Exile));
    assert_eq!(zone_of(&s, top), Some(ZoneType::Exile));

    s.set_player_mana_pool(0, "5RRUU");
    assert!(castable(&mut s, top));
    assert!(!can_cast(&s, ogre), "only its owner may play it");

    s.advance_to_active_step(1, StepKind::Main);
    s.set_player_mana_pool(1, "5RR");
    assert!(castable(&mut s, ogre));

    s.advance_to_active_step(0, StepKind::Main);
    s.set_player_mana_pool(0, "5UU");
    assert!(castable(&mut s, top), "your next turn");

    s.advance_to_active_step(1, StepKind::Main);
    s.set_player_mana_pool(1, "5RR");
    assert!(!castable(&mut s, ogre), "their next turn has ended");
    s.advance_to_active_step(0, StepKind::Main);
    s.set_player_mana_pool(0, "5UU");
    assert!(!castable(&mut s, top));
}

#[test]
fn grant_suspend_aggression_on_the_owners_turn_runs_through_their_next_one() {
    use crate::support::{game::move_to_hand, inspect::card_of};

    let mut s = five_color_setup(&["Suspend Aggression", "Gray Ogre"]);
    let permanent = s.force_permanent_on_battlefield(1, "Gray Ogre");
    let ogre = card_of(&s, permanent);
    s.advance_to_active_step(1, StepKind::Main);
    s.pass_priority();
    let spell = move_to_hand(&mut s, "Suspend Aggression");
    s.set_player_mana_pool(0, "CRW");
    s.game_mut().scenario_refresh_priority().unwrap();
    cast_card(&mut s, spell);
    grant_target_and_settle(&mut s, Target::Permanent(permanent));

    for turn in 0..2 {
        s.set_player_mana_pool(1, "CCR");
        assert!(castable(&mut s, ogre), "owner turn {turn}");
        s.advance_to_active_step(0, StepKind::Main);
        s.advance_to_active_step(1, StepKind::Main);
    }
    s.set_player_mana_pool(1, "CCR");
    assert!(!castable(&mut s, ogre));
}

#[test]
fn grant_suspend_aggression_land_is_playable_and_an_illegal_target_exiles_nothing() {
    use crate::support::{
        game::{move_to_hand, pin_top},
        inspect::{can_play_land, card_of},
    };

    for bounce_target in [false, true] {
        let mut s = five_color_setup(&["Suspend Aggression", "Gray Ogre", "Unsummon"]);
        let permanent = s.force_permanent_on_battlefield(1, "Gray Ogre");
        let ogre = card_of(&s, permanent);
        let top = pin_top(&mut s, &["Forest"])[0];
        let spell = move_to_hand(&mut s, "Suspend Aggression");
        s.set_player_mana_pool(0, "CRW");
        s.game_mut().scenario_refresh_priority().unwrap();
        cast_card(&mut s, spell);
        assert!(s.choose_target(Target::Permanent(permanent)));
        if bounce_target {
            let unsummon = move_from_library(&mut s, 1, "Unsummon", ZoneType::Hand);
            s.set_player_mana_pool(1, "U");
            s.pass_priority();
            cast_card(&mut s, unsummon);
            assert!(s.choose_target(Target::Permanent(permanent)));
        }
        settle(&mut s);
        s.game_mut().scenario_refresh_priority().unwrap();
        if bounce_target {
            assert_eq!(zone_of(&s, ogre), Some(ZoneType::Hand));
            assert_eq!(zone_of(&s, top), Some(ZoneType::Library));
        } else {
            assert_eq!(zone_of(&s, top), Some(ZoneType::Exile));
            assert!(can_play_land(&s, top));
        }
    }
}

/// Wizards ruling on Practiced Scrollsmith: costs and timing still apply.
#[test]
fn grant_practiced_scrollsmith_keeps_the_card_through_your_next_turn() {
    use crate::support::{game::plant_in_graveyard, play::enter_until_target};

    let mut s = five_color_setup(&["Practiced Scrollsmith", "Divination"]);
    let card = plant_in_graveyard(&mut s, 0, "Divination");
    enter_until_target(&mut s, "Practiced Scrollsmith");
    grant_target_and_settle(&mut s, Target::GraveyardCard(card));
    assert_eq!(zone_of(&s, card), Some(ZoneType::Exile));
    assert!(castable(&mut s, card));
    s.advance_to_active_step(1, StepKind::Main);
    s.pass_priority();
    s.set_player_mana_pool(0, "5UU");
    assert!(!castable(&mut s, card), "a sorcery on their turn");
    s.advance_to_active_step(0, StepKind::Main);
    s.set_player_mana_pool(0, "5UU");
    assert!(castable(&mut s, card));
    s.advance_to_active_step(1, StepKind::Main);
    s.advance_to_active_step(0, StepKind::Main);
    s.set_player_mana_pool(0, "5UU");
    assert!(!castable(&mut s, card));
}

/// Wizards rulings on Nita: the trigger resolves before the spell and even if
/// it is countered, and costs and timing apply to the exiled card.
#[test]
fn grant_nita_forum_conciliator_borrows_an_opposing_instant_with_any_mana() {
    use crate::support::{
        game::{clear_summoning_sickness, move_to_hand, plant_in_graveyard},
        inspect::counters,
        play::{activate, resolve_top, select_card, target_opponent},
    };

    for countered in [false, true] {
        let mut s = five_color_setup(&[
            "Nita, Forum Conciliator",
            "Gray Ogre",
            "Lightning Bolt",
            "Counterspell",
        ]);
        let nita = s.force_permanent_on_battlefield(0, "Nita, Forum Conciliator");
        clear_summoning_sickness(&mut s, nita);
        let fodder = s.force_permanent_on_battlefield(0, "Gray Ogre");
        let fodder = card_of(&s, fodder);
        let bolt = plant_in_graveyard(&mut s, 1, "Lightning Bolt");
        only_pool(&mut s, "GG");
        activate(&mut s, nita, 0);
        if s.action_space().kind != managym::agent::action::ActionSpaceKind::ChooseTarget {
            select_card(&mut s, fodder);
        }
        assert!(s.choose_target(Target::GraveyardCard(bolt)));
        if zone_of(&s, fodder) == Some(ZoneType::Battlefield) {
            select_card(&mut s, fodder);
        }
        settle(&mut s);
        assert_eq!(zone_of(&s, fodder), Some(ZoneType::Graveyard));
        assert_eq!(zone_of(&s, bolt), Some(ZoneType::Exile));

        only_pool(&mut s, "G");
        cast_card(&mut s, bolt);
        target_opponent(&mut s);
        if countered {
            let counter = move_to_hand(&mut s, "Counterspell");
            s.set_player_mana_pool(0, "UU");
            s.game_mut().scenario_refresh_priority().unwrap();
            cast_card(&mut s, counter);
            let spell = crate::support::inspect::stack_spell_card(&s, "Lightning Bolt");
            if s.action_space().kind == managym::agent::action::ActionSpaceKind::ChooseTarget {
                assert!(s.choose_target(Target::StackSpell(spell)));
            }
        } else {
            resolve_top(&mut s);
            assert_eq!(counters(&s, nita), 1);
            s.assert_life(1, 20);
        }
        settle(&mut s);
        assert_eq!(counters(&s, nita), 1);
        s.assert_life(1, if countered { 20 } else { 17 });
        assert_eq!(zone_of(&s, bolt), Some(ZoneType::Exile));
    }
}

/// Wizards rulings on The Dawning Archaic: the cast happens as the ability
/// resolves, ignoring type timing, with X zero.
#[test]
fn grant_the_dawning_archaic_casts_from_the_graveyard_as_it_attacks() {
    use crate::support::{
        game::{clear_summoning_sickness, plant_in_graveyard},
        inspect::top_spell,
        play::{attack_with, resolve_top, target_opponent},
    };

    for name in ["Divination", "Mind Twist"] {
        let mut s = five_color_setup(&["The Dawning Archaic", name]);
        let archaic = s.force_permanent_on_battlefield(0, "The Dawning Archaic");
        clear_summoning_sickness(&mut s, archaic);
        let card = plant_in_graveyard(&mut s, 0, name);
        s.advance_to_active_step(0, StepKind::DeclareAttackers);
        attack_with(&mut s, archaic);
        if s.action_space().kind == managym::agent::action::ActionSpaceKind::ChooseTarget {
            assert!(s.choose_target(Target::GraveyardCard(card)));
        }
        resolve_top(&mut s);
        let offered = crate::support::inspect::now(&s, card);
        crate::support::play::select_card(&mut s, offered);
        if name == "Mind Twist" {
            target_opponent(&mut s);
            assert_eq!(top_spell(&s).x, 0);
        }
        assert_eq!(top_spell(&s).spent.total(), 0);
        assert!(s.current_step() == StepKind::DeclareAttackers);
        resolve_top(&mut s);
        assert_eq!(zone_of(&s, card), Some(ZoneType::Exile), "{name}");
    }
}

/// Wizards ruling on The Dawning Archaic: its reduction changes the total
/// cost, not the mana value.
#[test]
fn grant_the_dawning_archaic_ruling_reduces_the_cost_and_keeps_mana_value_ten() {
    use crate::support::{
        game::{move_to_hand, plant_in_graveyard},
        inspect::{observed, permanent_of, top_spell},
    };

    let mut s = five_color_setup(&["The Dawning Archaic", "Lightning Bolt", "Divination"]);
    for name in ["Lightning Bolt", "Lightning Bolt", "Divination"] {
        plant_in_graveyard(&mut s, 0, name);
    }
    let archaic = move_to_hand(&mut s, "The Dawning Archaic");
    only_pool(&mut s, "CCCCCC");
    assert!(!castable(&mut s, archaic));
    only_pool(&mut s, "CCCCCCC");
    cast_card(&mut s, archaic);
    assert_eq!(top_spell(&s).spent.total(), 7);
    settle(&mut s);
    let id = permanent_of(&s, crate::support::inspect::now(&s, archaic)).unwrap();
    assert_eq!(observed(&s, id).mana_value(), 10);
}

/// Wizards rulings on Zaffai: X must be zero and costs are otherwise normal.
#[test]
fn grant_zaffai_and_the_tempests_casts_one_instant_or_sorcery_free_each_own_turn() {
    use crate::support::{
        game::{force_new_card_in_hand, move_to_hand},
        inspect::{can_cast, top_spell},
        play::target_opponent,
    };

    let mut s = five_color_setup(&[
        "Zaffai and the Tempests",
        "Mind Twist",
        "Lightning Bolt",
        "Gray Ogre",
    ]);
    s.force_permanent_on_battlefield(0, "Zaffai and the Tempests");
    let twist = move_to_hand(&mut s, "Mind Twist");
    let bolt = move_to_hand(&mut s, "Lightning Bolt");
    let ogre = move_to_hand(&mut s, "Gray Ogre");

    only_pool(&mut s, "R");
    assert_eq!(grant_cast_offers(&mut s, bolt), 2);
    choose_cast(&mut s, bolt, false);
    target_opponent(&mut s);
    settle(&mut s);
    only_pool(&mut s, "");
    assert!(castable(&mut s, twist), "a paid cast spends nothing");
    assert!(!can_cast(&s, ogre));
    cast_card(&mut s, twist);
    target_opponent(&mut s);
    assert_eq!(top_spell(&s).x, 0);
    settle(&mut s);

    let again = force_new_card_in_hand(&mut s, 0, "Lightning Bolt");
    assert!(!castable(&mut s, again));
    s.advance_to_active_step(1, StepKind::Main);
    s.pass_priority();
    only_pool(&mut s, "");
    assert!(!castable(&mut s, again), "not on their turn");
    s.advance_to_active_step(0, StepKind::Main);
    only_pool(&mut s, "");
    assert!(castable(&mut s, again));
}

/// Cast `card` from hand by its ordinary route or by a granted one.
fn choose_cast(s: &mut Scenario, card: ObjectId, granted: bool) {
    crate::support::play::choose(s, |a| {
        matches!(a, Action::CastSpell { object, route, .. }
            if *object == card
                && matches!(route, Some(managym::flow::cast_permission::PlayRoute::Static { .. })) == granted)
    });
}

/// Move `name` to hand and cast it.
fn composition_cast(s: &mut Scenario, name: &str) -> ObjectId {
    let spell = crate::support::game::move_to_hand(s, name);
    s.game_mut().scenario_refresh_priority().unwrap();
    cast_card(s, spell);
    spell
}

/// Power and toughness as the characteristics are now.
fn composition_pt(s: &Scenario, id: PermanentId) -> (i32, i32) {
    let view = s.game().characteristics(id);
    (view.power, view.toughness)
}

/// Tokens on the battlefield with the Fractal subtype.
fn composition_fractals(s: &Scenario) -> Vec<PermanentId> {
    s.game()
        .state
        .permanents
        .iter()
        .flatten()
        .filter(|p| matches!(s.game().state[p.object].kind(), ObjectKind::Token))
        .filter_map(|p| permanent_of(s, p.object))
        .filter(|&id| {
            let view = s.game().characteristics(id);
            view.subtypes.iter().any(|t| t.as_str() == "Fractal")
        })
        .collect()
}

#[test]
fn composition_additive_evolution_makes_a_fractal_then_buffs_it_each_combat() {
    use crate::support::inspect::{counters_of, keywords};

    let mut s = five_color_setup(&["Additive Evolution"]);
    composition_cast(&mut s, "Additive Evolution");
    settle(&mut s);
    let fractal = composition_fractals(&s)[0];
    assert_eq!(composition_pt(&s, fractal), (3, 3));
    s.advance_to_active_step(0, StepKind::BeginningOfCombat);
    if s.action_space().kind != managym::agent::action::ActionSpaceKind::Priority {
        assert!(s.choose_target(Target::Permanent(fractal)));
    }
    settle(&mut s);
    assert_eq!(counters_of(&s, fractal, CounterKind::PlusOnePlusOne), 4);
    assert!(keywords(&s, fractal).has(Keyword::Vigilance));
    s.advance_to_active_step(1, StepKind::Main);
    assert!(!keywords(&s, fractal).has(Keyword::Vigilance));
}

/// Wizards rulings on Applied Geometry: only printed values are copied, a
/// copied token copies its original characteristics, and a permanent that is
/// copying something else is copied as that thing.
#[test]
fn composition_applied_geometry_ruling_copies_printed_token_and_copy_values() {
    use crate::support::{game::set_counters, inspect::counters_of, play::cast_clone_as};

    let geometry = |s: &mut Scenario, target: PermanentId| -> PermanentId {
        let before = composition_fractals(s);
        s.set_player_mana_pool(0, "20GGUU");
        composition_cast(s, "Applied Geometry");
        assert!(s.choose_target(Target::Permanent(target)));
        settle(s);
        *composition_fractals(s)
            .iter()
            .find(|id| !before.contains(id))
            .expect("a new Fractal")
    };

    let mut s = five_color_setup(&["Applied Geometry", "Gray Ogre", "Clone", "Forest"]);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    set_counters(&mut s, ogre, CounterKind::PlusOnePlusOne, 2);
    let first = geometry(&mut s, ogre);
    assert_eq!(counters_of(&s, first, CounterKind::PlusOnePlusOne), 6);
    assert_eq!(composition_pt(&s, first), (6, 6), "0/0 plus six counters");
    let subtypes = &s.game().characteristics(first).subtypes;
    assert!(subtypes.iter().any(|t| t.as_str() == "Ogre"));

    // A token: its printed values, without the counters on the original.
    let second = geometry(&mut s, first);
    assert_eq!(composition_pt(&s, second), (6, 6));

    // A copy: what it copied.
    s.set_player_mana_pool(0, "20UUUU");
    let clone = cast_clone_as(&mut s, ogre);
    let clone = permanent_of(&s, crate::support::inspect::now(&s, clone)).unwrap();
    let third = geometry(&mut s, clone);
    assert_eq!(composition_pt(&s, third), (6, 6));
    let name = s.game().characteristics(third).name.clone();
    assert_eq!(name.as_str(), "Gray Ogre");
}

/// Wizards ruling on Applied Geometry: enters abilities of the copied
/// permanent trigger. A land becomes a Fractal creature as well.
#[test]
fn composition_applied_geometry_ruling_triggers_copied_enters_abilities() {
    let mut s = five_color_setup(&["Applied Geometry", "Helpful Hunter", "Forest", "Pacifism"]);
    let hunter = s.force_permanent_on_battlefield(0, "Helpful Hunter");
    let hand = s.game().state.zones.size(ZoneType::Hand, PlayerId(0));
    s.set_player_mana_pool(0, "2GU");
    composition_cast(&mut s, "Applied Geometry");
    assert!(s.choose_target(Target::Permanent(hunter)));
    settle(&mut s);
    assert_eq!(
        s.game().state.zones.size(ZoneType::Hand, PlayerId(0)),
        hand + 1
    );

    s.set_player_mana_pool(0, "20WW");
    let aura = composition_cast(&mut s, "Pacifism");
    assert!(s.choose_target(Target::Permanent(hunter)));
    settle(&mut s);
    let aura = permanent_of(&s, crate::support::inspect::now(&s, aura)).unwrap();

    let forest = s.force_permanent_on_battlefield(0, "Forest");
    s.set_player_mana_pool(0, "20GGUU");
    composition_cast(&mut s, "Applied Geometry");
    assert!(!s.choose_target(Target::Permanent(aura)), "non-Aura only");
    assert!(s.choose_target(Target::Permanent(forest)));
    settle(&mut s);
    assert!(composition_fractals(&s).iter().any(|&id| {
        let view = s.game().characteristics(id);
        view.name.as_str() == "Forest" && (view.power, view.toughness) == (6, 6)
    }));

    // "Enters with" works for the token too: its own counter joins the six.
    let mut s = five_color_setup(&["Applied Geometry", "Dockworker Drone"]);
    let drone = s.force_permanent_on_battlefield(0, "Dockworker Drone");
    s.set_player_mana_pool(0, "2GU");
    composition_cast(&mut s, "Applied Geometry");
    assert!(s.choose_target(Target::Permanent(drone)));
    settle(&mut s);
    let token = composition_fractals(&s)
        .into_iter()
        .find(|&id| id != drone)
        .expect("Fractal Drone");
    assert_eq!(
        crate::support::inspect::counters_of(&s, token, CounterKind::PlusOnePlusOne),
        7
    );
}

/// Wizards ruling on Blech: a creature with several of the listed types still
/// gets one counter.
#[test]
fn composition_blech_ruling_counts_a_multi_typed_creature_once() {
    use crate::support::{inspect::counters_of, play::activate};

    let mut s = five_color_setup(&[
        "Blech, Loafing Pest",
        "Professor Dellian Fel",
        "Changeling Wayfinder",
        "Gray Ogre",
    ]);
    let blech = s.force_permanent_on_battlefield(0, "Blech, Loafing Pest");
    let changeling = s.force_permanent_on_battlefield(0, "Changeling Wayfinder");
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let dellian = s.force_permanent_on_battlefield(0, "Professor Dellian Fel");
    activate(&mut s, dellian, 0);
    settle(&mut s);
    for (id, expected) in [(blech, 1), (changeling, 1), (ogre, 0)] {
        assert_eq!(counters_of(&s, id, CounterKind::PlusOnePlusOne), expected);
    }
}

/// Wizards ruling on Cauldron of Essence: the target is chosen before costs
/// are paid, so it is never the sacrificed creature.
#[test]
fn composition_cauldron_ruling_cannot_target_the_creature_it_sacrifices() {
    use crate::support::{
        game::plant_in_graveyard,
        play::{activate, offers_ability},
    };

    let mut s = five_color_setup(&["Cauldron of Essence", "Gray Ogre", "Llanowar Elves"]);
    let cauldron = s.force_permanent_on_battlefield(0, "Cauldron of Essence");
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    assert!(
        !offers_ability(&mut s, cauldron, 0),
        "no creature card to target"
    );
    let elves = plant_in_graveyard(&mut s, 0, "Llanowar Elves");
    let ogre_card = card_of(&s, ogre);
    activate(&mut s, cauldron, 0);
    assert!(
        !s.choose_target(Target::GraveyardCard(ogre_card)),
        "still on the battlefield"
    );
    assert!(s.choose_target(Target::GraveyardCard(elves)));
    settle(&mut s);
    assert_eq!(zone_of(&s, elves), Some(ZoneType::Battlefield));
    assert_eq!(zone_of(&s, ogre_card), Some(ZoneType::Graveyard));
    s.assert_life(1, 19);
    s.assert_life(0, 21);

    s.advance_to_active_step(1, StepKind::Main);
    s.pass_priority();
    s.set_player_mana_pool(0, "CBG");
    assert!(!offers_ability(&mut s, cauldron, 0), "only as a sorcery");
}

/// Wizards ruling on Cauldron of Essence: creatures dying as it leaves each
/// trigger it.
#[test]
fn composition_cauldron_ruling_sees_creatures_that_die_as_it_leaves() {
    use crate::support::play::choose_mode;

    let mut s = five_color_setup(&["Cauldron of Essence", "Gray Ogre", "Vicious Rivalry"]);
    s.force_permanent_on_battlefield(0, "Cauldron of Essence");
    s.force_permanent_on_battlefield(0, "Gray Ogre");
    s.force_permanent_on_battlefield(0, "Gray Ogre");
    composition_cast(&mut s, "Vicious Rivalry");
    choose_mode(&mut s, 3);
    settle(&mut s);
    s.assert_life(1, 18);
    s.assert_life(0, 20 - 3 + 2);
}

#[test]
fn composition_comforting_counsel_pumps_only_at_five_growth_counters() {
    use crate::support::{game::set_counters, inspect::counters_of, play::activate};

    let mut s = five_color_setup(&["Comforting Counsel", "Gray Ogre", "Professor Dellian Fel"]);
    let counsel = s.force_permanent_on_battlefield(0, "Comforting Counsel");
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let theirs = s.force_permanent_on_battlefield(1, "Gray Ogre");
    let dellian = s.force_permanent_on_battlefield(0, "Professor Dellian Fel");
    set_counters(&mut s, counsel, CounterKind::Growth, 4);
    assert_eq!(composition_pt(&s, ogre), (2, 2));
    activate(&mut s, dellian, 0);
    settle(&mut s);
    assert_eq!(counters_of(&s, counsel, CounterKind::Growth), 5);
    assert_eq!(composition_pt(&s, ogre), (5, 5));
    assert_eq!(composition_pt(&s, theirs), (2, 2));
}

/// Wizards ruling on Emil: each differently named land counts once.
#[test]
fn composition_emil_ruling_counts_differently_named_lands() {
    use crate::support::{
        game::{force_lands, set_counters},
        inspect::keywords,
        play::activate,
    };

    let mut s = five_color_setup(&["Emil, Vastlands Roamer", "Gray Ogre", "Forest", "Island"]);
    let emil = s.force_permanent_on_battlefield(0, "Emil, Vastlands Roamer");
    crate::support::game::clear_summoning_sickness(&mut s, emil);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    force_lands(&mut s, 0, "Forest", 2);
    force_lands(&mut s, 0, "Island", 1);
    force_lands(&mut s, 1, "Mountain", 1);
    assert!(!keywords(&s, ogre).has(Keyword::Trample));
    set_counters(&mut s, ogre, CounterKind::PlusOnePlusOne, 1);
    assert!(keywords(&s, ogre).has(Keyword::Trample));
    assert!(!keywords(&s, emil).has(Keyword::Trample));
    activate(&mut s, emil, 0);
    settle(&mut s);
    let fractal = composition_fractals(&s)[0];
    assert_eq!(composition_pt(&s, fractal), (2, 2));
    assert!(keywords(&s, fractal).has(Keyword::Trample));
}

/// Wizards ruling on Fractal Anomaly: X is read once, as it resolves.
#[test]
fn composition_fractal_anomaly_ruling_fixes_cards_drawn_at_resolution() {
    let mut s = five_color_setup(&["Fractal Anomaly", "Divination"]);
    composition_cast(&mut s, "Divination");
    settle(&mut s);
    composition_cast(&mut s, "Fractal Anomaly");
    settle(&mut s);
    let fractal = composition_fractals(&s)[0];
    assert_eq!(composition_pt(&s, fractal), (2, 2));
    s.set_player_mana_pool(0, "20UU");
    composition_cast(&mut s, "Divination");
    settle(&mut s);
    assert_eq!(composition_pt(&s, fractal), (2, 2));
}

#[test]
fn composition_potioners_trove_gains_life_only_after_an_instant_or_sorcery() {
    use crate::support::play::{activate, offers_ability};

    let mut s = five_color_setup(&["Potioner's Trove", "Divination"]);
    let trove = s.force_permanent_on_battlefield(0, "Potioner's Trove");
    assert!(!offers_ability(&mut s, trove, 1));
    composition_cast(&mut s, "Divination");
    settle(&mut s);
    activate(&mut s, trove, 1);
    settle(&mut s);
    s.assert_life(0, 22);
}

#[test]
fn composition_killians_confidence_returns_after_one_batch_of_combat_damage() {
    use crate::support::play::{attack_with_group, choose};

    let mut s = five_color_setup(&["Killian's Confidence", "Gray Ogre"]);
    let first = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let second = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let spell = composition_cast(&mut s, "Killian's Confidence");
    assert!(s.choose_target(Target::Permanent(first)));
    settle(&mut s);
    assert_eq!(composition_pt(&s, first), (3, 3));
    assert_eq!(zone_of(&s, spell), Some(ZoneType::Graveyard));

    for id in [first, second] {
        crate::support::game::clear_summoning_sickness(&mut s, id);
    }
    s.set_player_mana_pool(0, "W");
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    attack_with_group(&mut s, &[first, second]);
    s.advance_to_active_step(0, StepKind::CombatDamage);
    s.game_mut().scenario_refresh_priority().unwrap();
    s.set_player_mana_pool(0, "W");
    assert_eq!(
        s.game().state.stack_objects.len(),
        1,
        "one trigger for both"
    );
    s.pass_priority();
    s.pass_priority();
    choose(&mut s, |a| matches!(a, Action::PayCost { .. }));
    settle(&mut s);
    assert_eq!(zone_of(&s, spell), Some(ZoneType::Hand));
}

/// Wizards ruling on Killian's Confidence: an illegal target means no card is
/// drawn either.
#[test]
fn composition_killians_confidence_ruling_draws_nothing_without_its_target() {
    let mut s = five_color_setup(&["Killian's Confidence", "Gray Ogre", "Unsummon"]);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    composition_cast(&mut s, "Killian's Confidence");
    assert!(s.choose_target(Target::Permanent(ogre)));
    composition_cast(&mut s, "Unsummon");
    assert!(s.choose_target(Target::Permanent(ogre)));
    let library = s.game().state.zones.size(ZoneType::Library, PlayerId(0));
    settle(&mut s);
    assert_eq!(
        s.game().state.zones.size(ZoneType::Library, PlayerId(0)),
        library
    );
}

#[test]
fn composition_postmortem_professor_drains_and_returns_for_an_instant_card() {
    use crate::support::{
        game::{clear_summoning_sickness, plant_in_graveyard},
        play::{activate_card, attack_with},
    };

    let mut s = five_color_setup(&["Postmortem Professor", "Lightning Bolt", "Gray Ogre"]);
    let professor = s.force_permanent_on_battlefield(0, "Postmortem Professor");
    assert!(s
        .game()
        .characteristics(professor)
        .static_abilities
        .iter()
        .any(|a| matches!(a, managym::state::card::StaticAbility::Restriction { .. })));
    let card = card_of(&s, professor);
    clear_summoning_sickness(&mut s, professor);
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    attack_with(&mut s, professor);
    settle(&mut s);
    s.assert_life(0, 21);

    s.advance_to_active_step(0, StepKind::Main);
    crate::support::game::move_card(&mut s, card, ZoneType::Graveyard);
    let bolt = plant_in_graveyard(&mut s, 0, "Lightning Bolt");
    let card = crate::support::inspect::now(&s, card);
    s.set_player_mana_pool(0, "CB");
    s.game_mut().scenario_refresh_priority().unwrap();
    activate_card(&mut s, card, 0);
    settle(&mut s);
    assert_eq!(zone_of(&s, card), Some(ZoneType::Battlefield));
    assert_eq!(zone_of(&s, bolt), Some(ZoneType::Exile));
}

#[test]
fn composition_teachers_pest_gains_on_attack_and_returns_tapped() {
    use crate::support::{
        game::{clear_summoning_sickness, plant_in_graveyard},
        inspect::tapped,
        play::{activate_card, attack_with},
    };

    let mut s = five_color_setup(&["Teacher's Pest", "Teacher's Pest"]);
    let pest = s.force_permanent_on_battlefield(0, "Teacher's Pest");
    clear_summoning_sickness(&mut s, pest);
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    attack_with(&mut s, pest);
    settle(&mut s);
    s.assert_life(0, 21);

    s.advance_to_active_step(0, StepKind::Main);
    let card = plant_in_graveyard(&mut s, 0, "Teacher's Pest");
    s.set_player_mana_pool(0, "BG");
    s.game_mut().scenario_refresh_priority().unwrap();
    activate_card(&mut s, card, 0);
    settle(&mut s);
    assert!(tapped(&s, permanent_of(&s, card).unwrap()));
}

#[test]
fn composition_fractalize_sets_color_type_and_base_size_until_end_of_turn() {
    use crate::support::{game::set_counters, play::choose_mode};
    use managym::state::mana::Color;

    let mut s = five_color_setup(&["Fractalize", "Gray Ogre"]);
    let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
    set_counters(&mut s, ogre, CounterKind::PlusOnePlusOne, 1);
    composition_cast(&mut s, "Fractalize");
    choose_mode(&mut s, 3);
    assert!(s.choose_target(Target::Permanent(ogre)));
    settle(&mut s);
    assert_eq!(composition_pt(&s, ogre), (5, 5), "base 4/4 plus a counter");
    let view = s.game().characteristics(ogre);
    assert_eq!(view.subtypes.len(), 1);
    assert_eq!(view.subtypes[0].as_str(), "Fractal");
    assert!(view.colors.contains(&Color::Green) && view.colors.contains(&Color::Blue));
    assert!(!view.colors.contains(&Color::Red));
    s.advance_to_active_step(1, StepKind::Main);
    assert_eq!(composition_pt(&s, ogre), (3, 3));
}

/// Wizards ruling on Growth Curve: doubling puts counters, so other effects on
/// putting counters apply to it.
#[test]
fn composition_growth_curve_ruling_doubles_by_putting_counters() {
    use crate::support::inspect::counters_of;

    for (doubler, expected) in [(false, 2), (true, 6)] {
        let mut s = five_color_setup(&["Growth Curve", "Gray Ogre", "Doubling Season"]);
        let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
        if doubler {
            s.force_permanent_on_battlefield(0, "Doubling Season");
        }
        composition_cast(&mut s, "Growth Curve");
        assert!(s.choose_target(Target::Permanent(ogre)));
        settle(&mut s);
        assert_eq!(counters_of(&s, ogre, CounterKind::PlusOnePlusOne), expected);
    }
}

/// Wizards rulings on Impractical Joke: the target is optional, an illegal one
/// stops the whole spell, and prevention effects do nothing that turn.
#[test]
fn composition_impractical_joke_ruling_stops_prevention_unless_the_target_is_illegal() {
    use crate::support::{
        game::{set_counters, until_end_of_turn},
        inspect::counters_of,
    };
    use managym::state::{
        card::{SourceQuality, StaticAbility},
        mana::Color,
    };

    for mode in ["target", "no_target", "illegal"] {
        let mut s = five_color_setup(&[
            "Impractical Joke",
            "Seismic Rupture",
            "Unsummon",
            "Gray Ogre",
            "Craw Wurm",
        ]);
        let shielded = s.force_permanent_on_battlefield(1, "Craw Wurm");
        set_counters(&mut s, shielded, CounterKind::Shield, 1);
        let protected = s.force_permanent_on_battlefield(1, "Gray Ogre");
        until_end_of_turn(
            &mut s,
            protected,
            Modification::GrantStatic(Box::new(StaticAbility::Protection(SourceQuality::Color(
                Color::Red,
            )))),
        );
        let victim = s.force_permanent_on_battlefield(1, "Gray Ogre");
        let victim_card = card_of(&s, victim);
        let protected_card = card_of(&s, protected);

        composition_cast(&mut s, "Impractical Joke");
        match mode {
            "no_target" => {
                use crate::support::play::choose;
                choose(&mut s, |a| matches!(a, Action::Decline { .. }));
            }
            _ => assert!(s.choose_target(Target::Permanent(victim))),
        }
        if mode == "illegal" {
            composition_cast(&mut s, "Unsummon");
            assert!(s.choose_target(Target::Permanent(victim)));
        }
        settle(&mut s);
        let victim_zone = match mode {
            "target" => ZoneType::Graveyard,
            "no_target" => ZoneType::Battlefield,
            _ => ZoneType::Hand,
        };
        assert_eq!(zone_of(&s, victim_card), Some(victim_zone), "{mode}");

        s.set_player_mana_pool(0, "20RR");
        composition_cast(&mut s, "Seismic Rupture");
        settle(&mut s);
        let prevented = mode == "illegal";
        let expected = if prevented {
            ZoneType::Battlefield
        } else {
            ZoneType::Graveyard
        };
        assert_eq!(zone_of(&s, protected_card), Some(expected), "{mode}");
        assert_eq!(counters_of(&s, shielded, CounterKind::Shield), 0, "{mode}");
        let marked = s.game().state.permanents[shielded].as_ref().unwrap().damage;
        assert_eq!(marked > 0, !prevented, "{mode}");
    }
}

#[test]
fn composition_rabid_attack_draws_for_each_chosen_creature_that_dies() {
    use crate::support::play::choose;

    let mut s = five_color_setup(&["Rabid Attack", "Gray Ogre", "Lightning Bolt", "Shock"]);
    let first = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let second = s.force_permanent_on_battlefield(0, "Gray Ogre");
    composition_cast(&mut s, "Rabid Attack");
    assert!(s.choose_target(Target::Permanent(first)));
    assert!(s.choose_target(Target::Permanent(second)));
    if s.action_space().kind == managym::agent::action::ActionSpaceKind::ChooseTarget {
        choose(&mut s, |a| matches!(a, Action::Decline { .. }));
    }
    settle(&mut s);
    assert_eq!(composition_pt(&s, first), (3, 2));
    for (spell, target) in [("Lightning Bolt", first), ("Shock", second)] {
        composition_cast(&mut s, spell);
        let hand = s.game().state.zones.size(ZoneType::Hand, PlayerId(0));
        assert!(s.choose_target(Target::Permanent(target)));
        settle(&mut s);
        assert_eq!(
            s.game().state.zones.size(ZoneType::Hand, PlayerId(0)),
            hand + 1
        );
    }
}

#[test]
fn composition_root_manipulation_affects_the_creatures_present_as_it_resolves() {
    use crate::support::{game::clear_summoning_sickness, inspect::keywords, play::attack_with};

    let mut s = five_color_setup(&["Root Manipulation", "Gray Ogre"]);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    composition_cast(&mut s, "Root Manipulation");
    settle(&mut s);
    let late = s.force_permanent_on_battlefield(0, "Gray Ogre");
    assert_eq!(composition_pt(&s, ogre), (4, 4));
    assert!(keywords(&s, ogre).has(Keyword::Menace));
    assert_eq!(composition_pt(&s, late), (2, 2));
    clear_summoning_sickness(&mut s, ogre);
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    attack_with(&mut s, ogre);
    settle(&mut s);
    s.assert_life(0, 21);
}

#[test]
fn composition_strixhaven_skycoach_searches_and_crews() {
    use crate::support::play::{activate, choose, spend_colorless};

    let mut s = five_color_setup(&["Strixhaven Skycoach", "Gray Ogre", "Forest"]);
    composition_cast(&mut s, "Strixhaven Skycoach");
    let hand = s.game().state.zones.size(ZoneType::Hand, PlayerId(0));
    spend_colorless(&mut s);
    while s.action_space().kind == managym::agent::action::ActionSpaceKind::Priority {
        s.pass_priority();
    }
    choose(&mut s, |a| matches!(a, Action::PayCost { .. }));
    choose(&mut s, |a| matches!(a, Action::SelectCard { .. }));
    settle(&mut s);
    assert_eq!(
        s.game().state.zones.size(ZoneType::Hand, PlayerId(0)),
        hand + 1
    );
    let coach = permanent_named(&s, "Strixhaven Skycoach");
    s.force_permanent_on_battlefield(0, "Gray Ogre");
    assert!(!s.game().characteristics(coach).types.is_creature());
    activate(&mut s, coach, 0);
    settle(&mut s);
    assert!(s.game().characteristics(coach).types.is_creature());
}

#[test]
fn composition_wisdom_of_ages_returns_spells_lifts_the_hand_limit_and_exiles_itself() {
    use crate::support::game::plant_in_graveyard;

    let mut s = five_color_setup(&[
        "Wisdom of Ages",
        "Divination",
        "Lightning Bolt",
        "Gray Ogre",
    ]);
    let divination = plant_in_graveyard(&mut s, 0, "Divination");
    let bolt = plant_in_graveyard(&mut s, 0, "Lightning Bolt");
    let ogre = plant_in_graveyard(&mut s, 0, "Gray Ogre");
    let spell = composition_cast(&mut s, "Wisdom of Ages");
    settle(&mut s);
    assert_eq!(zone_of(&s, divination), Some(ZoneType::Hand));
    assert_eq!(zone_of(&s, bolt), Some(ZoneType::Hand));
    assert_eq!(zone_of(&s, ogre), Some(ZoneType::Graveyard));
    assert_eq!(zone_of(&s, spell), Some(ZoneType::Exile));

    while s.game().state.zones.size(ZoneType::Hand, PlayerId(0)) < 10 {
        crate::support::game::force_new_card_in_hand(&mut s, 0, "Plains");
    }
    let hand = s.game().state.zones.size(ZoneType::Hand, PlayerId(0));
    s.advance_to_active_step(1, StepKind::Main);
    assert_eq!(s.game().state.zones.size(ZoneType::Hand, PlayerId(0)), hand);
}

#[test]
fn composition_dellian_fel_activates_each_ability_and_its_emblem_drains() {
    use crate::support::play::{activate, target_opponent};

    let loyalty =
        |s: &Scenario, id| crate::support::inspect::counters_of(s, id, CounterKind::Loyalty);
    let mut s = five_color_setup(&["Professor Dellian Fel", "Gray Ogre"]);
    let dellian = enter_battlefield(&mut s, "Professor Dellian Fel");
    assert_eq!(loyalty(&s, dellian), 5);
    activate(&mut s, dellian, 1);
    settle(&mut s);
    s.assert_life(0, 19);

    s.advance_to_active_step(1, StepKind::Main);
    s.advance_to_active_step(0, StepKind::Main);
    let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
    let ogre_card = card_of(&s, ogre);
    activate(&mut s, dellian, 2);
    assert!(s.choose_target(Target::Permanent(ogre)));
    settle(&mut s);
    assert_eq!(zone_of(&s, ogre_card), Some(ZoneType::Graveyard));
    assert_eq!(loyalty(&s, dellian), 2);

    crate::support::game::set_counters(&mut s, dellian, CounterKind::Loyalty, 9);
    s.advance_to_active_step(1, StepKind::Main);
    s.advance_to_active_step(0, StepKind::Main);
    activate(&mut s, dellian, 3);
    settle(&mut s);
    assert_eq!(loyalty(&s, dellian), 3);
    s.advance_to_active_step(1, StepKind::Main);
    s.advance_to_active_step(0, StepKind::Main);
    activate(&mut s, dellian, 0);
    s.pass_priority();
    s.pass_priority();
    if s.action_space().kind == managym::agent::action::ActionSpaceKind::ChooseTarget {
        target_opponent(&mut s);
    }
    settle(&mut s);
    s.assert_life(0, 22);
    s.assert_life(1, 17);
}

#[test]
fn paradigm_fork_copy_resolving_first_primes_and_the_original_adds_nothing() {
    use crate::support::play::{cast_owned, resolve_top, settle, spend_colorless};
    let mut s = five_color_setup(&["Decorum Dissertation", "Fork"]);
    let dissertation = cast_spell_now(&mut s, "Decorum Dissertation");
    assert!(s.choose_target(Target::Player(PlayerId(1))));
    spend_colorless(&mut s);
    cast_owned(&mut s, "Fork");
    aim(&mut s, dissertation);
    resolve_top(&mut s);
    settle_new_targets(&mut s);
    resolve_top(&mut s);
    assert_eq!(spells_on_stack(&s), 1, "the original still waits");
    assert_eq!(s.game().state.delayed_triggers.len(), 1);
    settle(&mut s);
    assert_eq!(s.life(1), 16);
    assert_eq!(s.game().state.delayed_triggers.len(), 1);
}

#[test]
fn paradigm_is_primed_separately_by_the_opponents_spell_of_the_same_name() {
    use crate::support::{
        game::force_new_card_in_hand,
        play::{cast_card, cast_owned, settle},
    };
    let mut s = five_color_setup(&["Decorum Dissertation"]);
    cast_owned(&mut s, "Decorum Dissertation");
    assert!(s.choose_target(Target::Player(PlayerId(1))));
    settle(&mut s);
    s.advance_to_active_step(1, StepKind::Main);
    let theirs = force_new_card_in_hand(&mut s, 1, "Decorum Dissertation");
    s.set_player_mana_pool(1, "BBGGG");
    s.game_mut().scenario_refresh_priority().unwrap();
    cast_card(&mut s, theirs);
    assert!(s.choose_target(Target::Player(PlayerId(0))));
    settle(&mut s);
    let primed: Vec<_> = (s.game().state.delayed_triggers.iter())
        .map(|trigger| trigger.controller)
        .collect();
    assert_eq!(primed, [PlayerId(0), PlayerId(1)]);
}

#[test]
fn silverquill_casualty_declined_beside_replicate_makes_only_the_replicate_copy() {
    use crate::support::play::{cast_owned, choose_mode, settle};
    let sundial = "Sundial of the Infinite";
    let mut s = granted_spell_setup(&[SILVERQUILL, "Shattering Spree", sundial, "Gray Ogre"]);
    s.force_permanent_on_battlefield(0, SILVERQUILL);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let sundials = [0, 1, 2].map(|_| s.force_permanent_on_battlefield(1, sundial));
    s.set_player_mana_pool(0, "RR");
    cast_owned(&mut s, "Shattering Spree");
    choose_mode(&mut s, 1);
    pay_cost(&mut s, false);
    assert!(s.choose_target(Target::Permanent(sundials[0])));
    assert_eq!(triggers_on_stack(&s), 1, "replicate alone");
    crate::support::play::resolve_top(&mut s);
    assert!(s.choose_target(Target::Permanent(sundials[1])));
    settle(&mut s);
    assert_eq!(s.battlefield_permanents_named(1, sundial), [sundials[2]]);
    assert!(s.game().state.permanents[ogre].is_some());
}

#[test]
fn quandrix_grants_no_cascade_to_a_flashback_cast() {
    use crate::support::{game::plant_in_graveyard, play::cast_card};
    let mut s = granted_spell_setup(&["Quandrix, the Proof", "Think Twice", "Lightning Bolt"]);
    s.force_permanent_on_battlefield(0, "Quandrix, the Proof");
    let think = plant_in_graveyard(&mut s, 0, "Think Twice");
    only_pool(&mut s, "CCU");
    cast_card(&mut s, think);
    assert_eq!(triggers_on_stack(&s), 0);
    assert_eq!(s.game().state.stack_objects.len(), 1);
}

#[test]
fn quandrix_cascade_that_finds_nothing_returns_the_whole_library() {
    use crate::support::{
        game::force_new_card_in_hand,
        play::{cast_card, resolve_top},
    };
    // Nothing here is a nonland card cheaper than Divination.
    let mut s = granted_spell_setup(&["Quandrix, the Proof", "Divination"]);
    s.force_permanent_on_battlefield(0, "Quandrix, the Proof");
    let divination = force_new_card_in_hand(&mut s, 0, "Divination");
    s.set_player_mana_pool(0, "UUU");
    cast_card(&mut s, divination);
    let library = s.zone_size(0, ZoneType::Library);
    let exile = s.zone_size(0, ZoneType::Exile);
    resolve_top(&mut s);
    assert!(!offers_a_cast(&s));
    assert_eq!(s.zone_size(0, ZoneType::Library), library);
    assert_eq!(s.zone_size(0, ZoneType::Exile), exile);
    assert_eq!(
        s.game().state.turn.history[0].cards_put_into_exile,
        library as u16
    );
}

#[test]
fn prismari_storm_counts_a_flashback_cast() {
    use crate::support::{
        game::plant_in_graveyard,
        play::{cast_card, settle},
    };
    let mut s =
        granted_spell_setup(&["Prismari, the Inspiration", "Think Twice", "Lightning Bolt"]);
    let think = plant_in_graveyard(&mut s, 0, "Think Twice");
    only_pool(&mut s, "CCU");
    cast_card(&mut s, think);
    settle(&mut s);
    s.force_permanent_on_battlefield(0, "Prismari, the Inspiration");
    cast_bolt(&mut s, 0);
    settle(&mut s);
    assert_eq!(s.life(1), 100 - 2 * 3);
}

#[test]
fn spell_copy_sparks_copy_of_an_x_creature_spell_keeps_x() {
    use crate::support::play::{choose_mode, resolve_top, settle};
    let name = "Pterafractyl";
    let mut s = granted_spell_setup(&[SPARKS, name]);
    s.set_player_mana_pool(0, "GURRRR");
    let spell = cast_spell_now(&mut s, name);
    choose_mode(&mut s, 2);
    cast_spell_now(&mut s, SPARKS);
    choose_mode(&mut s, 1);
    finish_modes(&mut s);
    aim(&mut s, spell);
    resolve_top(&mut s);
    settle(&mut s);
    let sizes: Vec<_> = (s.battlefield_permanents_named(0, name).into_iter())
        .map(|id| composition_pt(&s, id))
        .collect();
    assert_eq!(sizes, [(3, 2), (3, 2)]);
}

#[test]
fn spell_copy_sparks_copy_of_a_kicked_creature_spell_stays_kicked() {
    use crate::support::play::{choose, choose_mode, resolve_top, settle};
    let name = "Gnarlid Colony";
    let mut s = granted_spell_setup(&[SPARKS, name]);
    s.set_player_mana_pool(0, "GGGGG");
    let spell = cast_spell_now(&mut s, name);
    choose(&mut s, |action| matches!(action, Action::PayCost { .. }));
    s.set_player_mana_pool(0, "RR");
    cast_spell_now(&mut s, SPARKS);
    choose_mode(&mut s, 1);
    finish_modes(&mut s);
    aim(&mut s, spell);
    resolve_top(&mut s);
    settle(&mut s);
    let sizes: Vec<_> = (s.battlefield_permanents_named(0, name).into_iter())
        .map(|id| composition_pt(&s, id))
        .collect();
    assert_eq!(sizes, [(4, 4), (4, 4)]);
}

#[test]
fn mana_rubble_rouser_paying_during_a_resolution_triggers_afterwards() {
    use crate::support::{
        game::{move_to_hand, plant_in_graveyard},
        inspect::tapped,
        play::{cast_card, choose, pay_rest, resolve_top},
    };
    let mut s = mana_setup(
        &[
            "Rubble Rouser",
            "Lightning Bolt",
            "Spell Pierce",
            "Raging Goblin",
        ],
        &[("Mountain", 2), ("Island", 1)],
    );
    let rouser = mana_ready(&mut s, "Rubble Rouser");
    let fodder = plant_in_graveyard(&mut s, 0, "Raging Goblin");
    let bolt = move_to_hand(&mut s, "Lightning Bolt");
    s.game_mut().scenario_refresh_priority().unwrap();
    cast_card(&mut s, bolt);
    assert!(s.choose_target(Target::Player(PlayerId(1))));
    pay_rest(&mut s);
    assert!(!tapped(&s, rouser), "a Mountain paid for the Bolt");
    let pierce = move_to_hand(&mut s, "Spell Pierce");
    s.game_mut().scenario_refresh_priority().unwrap();
    cast_card(&mut s, pierce);
    pay_rest(&mut s);
    assert_eq!(s.game().state.stack_objects.len(), 2);
    resolve_top(&mut s);
    choose(&mut s, |action| {
        matches!(action, Action::ActivateAbility { .. })
    });
    if s.action_space().kind == managym::agent::action::ActionSpaceKind::LookAndSelect {
        choose(&mut s, |action| matches!(action, Action::SelectCard { .. }));
    }
    // Mid-payment: the ability has made its mana but nothing is stacked.
    assert_eq!(triggers_on_stack(&s), 0);
    // Tap the other Mountain and finish paying {2}.
    use managym::agent::action::ActionSpaceKind;
    while s.action_space().kind != ActionSpaceKind::Priority {
        let tap = (s.action_space().actions.iter())
            .any(|action| matches!(action, Action::TapForMana { .. }));
        choose(&mut s, |action| match action {
            Action::TapForMana { .. } | Action::ChooseMode { .. } => true,
            Action::PayCost { .. } => !tap,
            _ => false,
        });
    }
    assert!(tapped(&s, rouser));
    assert_eq!(zone_of(&s, fodder), Some(ZoneType::Exile));
    // Pierce finished resolving; the trigger now sits above the Bolt.
    assert_eq!(spells_on_stack(&s), 1);
    assert_eq!(triggers_on_stack(&s), 1);
    s.assert_life(1, 20);
    resolve_top(&mut s);
    s.assert_life(1, 19);
}

#[test]
fn mana_sculpt_on_a_spell_cast_for_free_adds_nothing() {
    use crate::support::{
        game::{force_new_card_in_hand, pin_library_top},
        inspect::offered_cards,
        play::{cast_card, resolve_top, select_card, settle},
    };
    let mut s = granted_spell_setup(&[
        "Mana Sculpt",
        "Quandrix, the Proof",
        "Hydro-Channeler",
        "Divination",
        "Lightning Bolt",
    ]);
    s.force_permanent_on_battlefield(0, "Quandrix, the Proof");
    s.force_permanent_on_battlefield(0, "Hydro-Channeler");
    pin_library_top(&mut s, 0, &["Lightning Bolt"]);
    let divination = force_new_card_in_hand(&mut s, 0, "Divination");
    s.set_player_mana_pool(0, "UUU");
    cast_card(&mut s, divination);
    resolve_top(&mut s);
    let bolt = offered_cards(&s)[0];
    select_card(&mut s, bolt);
    assert!(s.choose_target(Target::Player(PlayerId(1))));
    let spell = crate::support::inspect::now(&s, bolt);
    let sculpt = force_new_card_in_hand(&mut s, 0, "Mana Sculpt");
    s.set_player_mana_pool(0, "UUU");
    s.game_mut().scenario_refresh_priority().unwrap();
    cast_card(&mut s, sculpt);
    aim(&mut s, spell);
    settle(&mut s);
    assert_eq!(s.life(1), 100, "the Bolt was countered");
    s.advance_to_phase(managym::flow::turn::PhaseKind::PostcombatMain);
    settle(&mut s);
    assert_eq!(mana_total(&s, 0), 0);
}

/// Lorehold on the battlefield, `top` pinned on the library, and Divination
/// (draw two) resolving up to its first question.
fn miracle_draw(top: &[&str]) -> Scenario {
    use crate::support::{
        game::{five_color_unfunded_setup, pin_top},
        play::{cast_owned, resolve_top},
    };
    let mut s = five_color_unfunded_setup(&[
        "Lorehold, the Historian",
        "Divination",
        "Lightning Bolt",
        "Gray Ogre",
    ]);
    s.force_permanent_on_battlefield(0, "Lorehold, the Historian");
    only_pool(&mut s, "UCCCC");
    pin_top(&mut s, top);
    cast_owned(&mut s, "Divination");
    resolve_top(&mut s);
    s
}

#[test]
fn lorehold_miracle_reveals_before_the_second_draw_and_casts_for_two() {
    use crate::support::{inspect::hand, play::resolve_top};
    let mut s = miracle_draw(&["Lightning Bolt", "Lightning Bolt"]);
    // CR 702.94a: the reveal is asked as the first card is drawn.
    assert_eq!(s.action_space().kind, ActionSpaceKind::PayOrNot);
    assert_eq!(hand(&s, 0).len(), 1);
    assert!(s.take_action_by_type(ActionType::PayCost));
    // The second draw happens and is not the first of the turn.
    assert_eq!(hand(&s, 0).len(), 2);
    assert_eq!(s.action_space().kind, ActionSpaceKind::Priority);
    assert_eq!(s.game().state.stack_objects.len(), 1);
    resolve_top(&mut s);
    // Timing is ignored, and {2} replaces the mana cost (CR 118.9).
    let before = s.game().state.players[0].mana_pool.mana.iter().sum::<u8>();
    let bolt = crate::support::inspect::offered_cards(&s)[0];
    crate::support::play::select_card(&mut s, bolt);
    s.choose_target(Target::Player(PlayerId(1)));
    settle(&mut s);
    let after = s.game().state.players[0].mana_pool.mana.iter().sum::<u8>();
    assert_eq!(before - after, 2);
    s.assert_life(1, 17);
}

/// CR 702.94a: the prompt names the card being drawn, whether a spell or the
/// turn draws it, and the opponent learns no name unless it is revealed.
#[test]
fn lorehold_miracle_prompt_names_the_drawn_card_to_its_owner_only() {
    use crate::support::game::{five_color_unfunded_setup, pin_top};
    let from_spell = miracle_draw(&["Lightning Bolt", "Gray Ogre"]);
    let mut from_turn =
        five_color_unfunded_setup(&["Lorehold, the Historian", "Lightning Bolt", "Gray Ogre"]);
    from_turn.force_permanent_on_battlefield(0, "Lorehold, the Historian");
    pin_top(&mut from_turn, &["Lightning Bolt"]);
    from_turn.advance_until(
        |s| s.action_space().kind == ActionSpaceKind::PayOrNot,
        "no miracle prompt on a turn-based draw".into(),
    );
    for mut s in [from_spell, from_turn] {
        let chooser = s.game().decision_context(PlayerId(0)).unwrap();
        assert_eq!(chooser.stage, "miracle");
        assert_eq!(chooser.source.0.as_ref().unwrap().label, "Lightning Bolt");
        assert_eq!(
            chooser.instruction,
            "Reveal Lightning Bolt for miracle, or don't. If you reveal it, you may cast it \
             for {2} when the miracle ability resolves."
        );
        assert_eq!(chooser.mana_cost.0, None);
        assert!(chooser.mana_progress.is_none());
        assert!(!chooser.pending.iter().any(|line| line.contains("if paid")));
        let labels = crate::support::inspect::offer_labels(&s);
        assert_eq!(labels, ["Reveal for miracle", "Don't reveal"]);

        let hidden = |s: &Scenario| {
            let view = s.game().decision_context(PlayerId(1));
            assert!(!format!("{view:?}").contains("Lightning Bolt"), "{view:?}");
        };
        hidden(&s);
        assert!(s.take_action_by_type(ActionType::DeclineChoice));
        hidden(&s);
    }
}

#[test]
fn lorehold_miracle_asks_nothing_for_a_later_draw_or_an_unmatched_card() {
    use crate::support::inspect::hand;
    let s = miracle_draw(&["Gray Ogre", "Lightning Bolt"]);
    assert_eq!(s.action_space().kind, ActionSpaceKind::Priority);
    assert_eq!(hand(&s, 0).len(), 2);
    assert!(s.game().state.stack_objects.is_empty());
}

#[test]
fn lorehold_miracle_declined_or_discarded_casts_nothing() {
    use crate::support::{game::move_card, inspect::hand, play::resolve_top};
    let mut declined = miracle_draw(&["Lightning Bolt", "Gray Ogre"]);
    assert!(declined.take_action_by_type(ActionType::DeclineChoice));
    assert!(declined.game().state.stack_objects.is_empty());
    assert_eq!(hand(&declined, 0).len(), 2);
    // An unrevealed card stays unknown to the opponent.
    assert!(declined.game().state.players[0].known_hand.is_empty());
    // {2} is left, which is no longer a price for the Bolt.
    let bolt = hand(&declined, 0)
        .into_iter()
        .find(|&card| declined.game().state[card].name == "Lightning Bolt")
        .unwrap();
    assert!(!crate::support::play::castable(&mut declined, bolt));

    let mut discarded = miracle_draw(&["Lightning Bolt", "Gray Ogre"]);
    assert!(discarded.take_action_by_type(ActionType::PayCost));
    let bolt = hand(&discarded, 0)
        .into_iter()
        .find(|&card| discarded.game().state[card].name == "Lightning Bolt")
        .unwrap();
    assert_eq!(discarded.game().state.players[0].known_hand.len(), 1);
    move_card(&mut discarded, bolt, ZoneType::Graveyard);
    resolve_top(&mut discarded);
    assert_eq!(discarded.action_space().kind, ActionSpaceKind::Priority);
    assert!(discarded.game().state.stack_objects.is_empty());
    discarded.assert_life(1, 20);
}

#[test]
fn lorehold_miracle_follows_the_first_draw_of_each_turn() {
    use crate::support::{
        game::{five_color_unfunded_setup, pin_top},
        inspect::{hand, offered_cards},
        play::select_card,
    };
    let mut s =
        five_color_unfunded_setup(&["Lorehold, the Historian", "Lightning Bolt", "Gray Ogre"]);
    s.force_permanent_on_battlefield(0, "Lorehold, the Historian");
    move_from_library(&mut s, 0, "Gray Ogre", ZoneType::Hand);
    pin_top(&mut s, &["Lightning Bolt", "Lightning Bolt"]);
    // The opponent's upkeep: discard, then the replacing draw is the first.
    s.advance_until(
        |s| s.action_space().kind == ActionSpaceKind::LookAndSelect,
        "no upkeep discard".into(),
    );
    let ogre = offered_cards(&s)[0];
    select_card(&mut s, ogre);
    assert_eq!(s.action_space().kind, ActionSpaceKind::PayOrNot);
    assert!(s.take_action_by_type(ActionType::DeclineChoice));
    // The turn-based draw (CR 504.1) of the next turn asks too.
    s.advance_until(
        |s| s.action_space().kind == ActionSpaceKind::PayOrNot,
        "no miracle prompt on the next turn".into(),
    );
    assert_eq!(s.game().state.turn.active_player, PlayerId(0));
    assert_eq!(hand(&s, 0).len(), 2);
}

/// CR 603.3, 702.94a: once revealed the ability is triggered and survives
/// Lorehold; before the draw there is no ability to reveal for.
#[test]
fn lorehold_miracle_needs_lorehold_at_the_draw_only() {
    use crate::support::{
        game::{five_color_unfunded_setup, move_card, pin_top},
        inspect::{hand, offered_cards},
        play::{cast_owned, resolve_top},
    };
    let mut after = miracle_draw(&["Lightning Bolt", "Gray Ogre"]);
    assert!(after.take_action_by_type(ActionType::PayCost));
    let lorehold = after.battlefield_permanents_named(0, "Lorehold, the Historian")[0];
    let card = card_of(&after, lorehold);
    move_card(&mut after, card, ZoneType::Graveyard);
    resolve_top(&mut after);
    let offered = offered_cards(&after);
    assert_eq!(after.game().state[offered[0]].name, "Lightning Bolt");

    let mut before = five_color_unfunded_setup(&[
        "Lorehold, the Historian",
        "Divination",
        "Lightning Bolt",
        "Gray Ogre",
    ]);
    let lorehold = before.force_permanent_on_battlefield(0, "Lorehold, the Historian");
    let card = card_of(&before, lorehold);
    move_card(&mut before, card, ZoneType::Graveyard);
    only_pool(&mut before, "UCC");
    pin_top(&mut before, &["Lightning Bolt", "Gray Ogre"]);
    cast_owned(&mut before, "Divination");
    resolve_top(&mut before);
    assert_eq!(before.action_space().kind, ActionSpaceKind::Priority);
    assert_eq!(hand(&before, 0).len(), 2);
}

/// CR 702.94a: each miracle is revealed and triggers separately, so countering
/// one leaves the other's cast.
#[test]
fn lorehold_miracle_twice_survives_one_counter() {
    use crate::support::{
        game::{five_color_unfunded_setup, pin_top, until_end_of_turn},
        inspect::offered_cards,
        play::{cast_owned, resolve_top},
    };
    use managym::state::effect::Modification;
    let mut s = five_color_unfunded_setup(&[
        "Lorehold, the Historian",
        "Divination",
        "Lightning Bolt",
        "Gray Ogre",
        "Stifle",
    ]);
    for _ in 0..2 {
        let lorehold = s.force_permanent_on_battlefield(0, "Lorehold, the Historian");
        until_end_of_turn(&mut s, lorehold, Modification::Nonlegendary);
    }
    only_pool(&mut s, "UUUUUUU");
    pin_top(&mut s, &["Lightning Bolt", "Gray Ogre"]);
    cast_owned(&mut s, "Divination");
    resolve_top(&mut s);
    assert!(s.take_action_by_type(ActionType::PayCost));
    assert!(s.take_action_by_type(ActionType::PayCost));
    while s.action_space().kind != ActionSpaceKind::Priority {
        assert!(s.take_action_by_type(ActionType::ChooseTrigger));
    }
    assert_eq!(s.game().state.stack_objects.len(), 2);
    let top = s.game().state.stack_objects.last().unwrap().id();
    cast_owned(&mut s, "Stifle");
    assert!(s.choose_target(Target::StackAbility(top)));
    resolve_top(&mut s);
    assert_eq!(s.game().state.stack_objects.len(), 1);
    resolve_top(&mut s);
    let offered = offered_cards(&s);
    assert_eq!(s.game().state[offered[0]].name, "Lightning Bolt");
}

/// "Cards in your hand" follows Lorehold's controller (CR 109.5).
#[test]
fn lorehold_miracle_moves_with_control_of_lorehold() {
    use crate::support::{
        game::{five_color_unfunded_setup, pin_library_top, pin_top},
        inspect::hand,
        play::{cast_owned, resolve_top},
    };
    use managym::state::effect::{Affected, EffectDuration, Modification};
    let mut s = five_color_unfunded_setup(&[
        "Lorehold, the Historian",
        "Divination",
        "Lightning Bolt",
        "Gray Ogre",
    ]);
    let lorehold = s.force_permanent_on_battlefield(0, "Lorehold, the Historian");
    let affected = s.game().affected_permanent(lorehold).unwrap();
    s.game_mut().apply_continuous(
        None,
        PlayerId(1),
        [affected] as [Affected; 1],
        Modification::Control,
        EffectDuration::Indefinite,
    );
    only_pool(&mut s, "UCC");
    pin_top(&mut s, &["Lightning Bolt", "Gray Ogre"]);
    pin_library_top(&mut s, 1, &["Lightning Bolt"]);
    cast_owned(&mut s, "Divination");
    resolve_top(&mut s);
    assert_eq!(s.action_space().kind, ActionSpaceKind::Priority);
    assert_eq!(hand(&s, 0).len(), 2);
    s.advance_until(
        |s| s.action_space().kind == ActionSpaceKind::PayOrNot,
        "the new controller is not asked".into(),
    );
    assert_eq!(s.active_player(), 1);
    assert_eq!(s.action_space().player, Some(PlayerId(1)));
}

/// CR 121.6, 702.94a: a replaced draw is not a draw, and a card drawn before
/// Lorehold arrived was still the turn's first.
#[test]
fn lorehold_miracle_ignores_replaced_and_later_draws() {
    use crate::support::{
        game::{five_color_unfunded_setup, pin_top},
        inspect::hand,
        play::{cast_owned, resolve_top},
    };
    let mut replaced = five_color_unfunded_setup(&[
        "Lorehold, the Historian",
        "Eruth, Tormented Prophet",
        "Divination",
        "Lightning Bolt",
        "Gray Ogre",
    ]);
    replaced.force_permanent_on_battlefield(0, "Lorehold, the Historian");
    replaced.force_permanent_on_battlefield(0, "Eruth, Tormented Prophet");
    only_pool(&mut replaced, "UCC");
    pin_top(&mut replaced, &["Lightning Bolt", "Gray Ogre"]);
    cast_owned(&mut replaced, "Divination");
    resolve_top(&mut replaced);
    assert_eq!(replaced.action_space().kind, ActionSpaceKind::Priority);
    assert!(hand(&replaced, 0).is_empty());

    let mut late = five_color_unfunded_setup(&[
        "Lorehold, the Historian",
        "Divination",
        "Lightning Bolt",
        "Gray Ogre",
    ]);
    only_pool(&mut late, "UUUUUU");
    pin_top(
        &mut late,
        &["Gray Ogre", "Gray Ogre", "Lightning Bolt", "Gray Ogre"],
    );
    cast_owned(&mut late, "Divination");
    resolve_top(&mut late);
    late.force_permanent_on_battlefield(0, "Lorehold, the Historian");
    cast_owned(&mut late, "Divination");
    resolve_top(&mut late);
    assert_eq!(late.action_space().kind, ActionSpaceKind::Priority);
    assert_eq!(hand(&late, 0).len(), 4);
}

/// Ral Zarek with `loyalty` counters on seat 0's main phase.
fn ral_zarek(s: &mut Scenario, loyalty: i32) -> PermanentId {
    let ral = enter_battlefield(s, "Ral Zarek, Guest Lecturer");
    crate::support::game::set_counters(s, ral, CounterKind::Loyalty, loyalty);
    ral
}

/// The seats taking the next `count` turns, read in each one's main phase.
fn next_turn_owners(s: &mut Scenario, count: usize) -> Vec<usize> {
    (0..count)
        .map(|_| {
            let turn = s.game().state.turn.turn_number;
            s.advance_until(
                |s| {
                    s.game().state.turn.turn_number > turn
                        && s.game().state.turn.current_step_kind() == StepKind::Main
                },
                "no next turn".into(),
            );
            s.active_player()
        })
        .collect()
}

/// Ultimate the opponent from a fresh board on `seed`: the heads flipped, and
/// whether the following turns are one skipped turn for each of them.
fn ral_zarek_ultimate(seed: u64, extra: &[&str]) -> usize {
    let names = [&["Ral Zarek, Guest Lecturer"], extra].concat();
    let mut s = five_color_setup(&names);
    for name in extra {
        s.force_permanent_on_battlefield(0, name);
    }
    let ral = ral_zarek(&mut s, 7);
    s.game_mut().reseed(seed);
    activate(&mut s, ral, 3);
    assert!(s.choose_target(Target::Player(PlayerId(1))));
    settle(&mut s);
    let flips: Vec<bool> = s
        .game()
        .state
        .events
        .iter()
        .filter_map(|event| match event {
            GameEvent::CoinFlipped { won, .. } => Some(*won),
            _ => None,
        })
        .collect();
    assert_eq!(flips.len(), 5);
    let heads = flips.into_iter().filter(|&heads| heads).count();
    let mut expected = vec![0; heads];
    expected.extend([1, 0, 1]);
    assert_eq!(next_turn_owners(&mut s, heads + 3), expected, "seed {seed}");
    heads
}

#[test]
fn ral_zarek_ultimate_skips_one_opposing_turn_per_head() {
    let heads: std::collections::BTreeSet<_> =
        (0..24).map(|seed| ral_zarek_ultimate(seed, &[])).collect();
    assert!(heads.len() >= 4, "{heads:?}");
}

/// Edgar's "first time you flip one or more coins" covers all five.
#[test]
fn ral_zarek_ultimate_with_edgar_flips_five_heads() {
    for seed in 0..3 {
        assert_eq!(ral_zarek_ultimate(seed, &["Edgar, King of Figaro"]), 5);
    }
}

/// CR 614.10a, 500.11: skips from two resolutions add up, an "until your next
/// turn" effect outlasts a skipped turn, and the flips replay exactly.
#[test]
fn ral_zarek_skips_add_and_wait_for_a_turn_that_begins() {
    use crate::support::game::set_counters;
    use managym::state::effect::{EffectDuration, Modification};
    let mut s = five_color_setup(&["Ral Zarek, Guest Lecturer", "Gray Ogre"]);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let affected = s.game().affected_permanent(ogre).unwrap();
    // The opponent's "gets +1/+1 until your next turn".
    s.game_mut().apply_continuous(
        None,
        PlayerId(1),
        [affected],
        Modification::ModifyPt {
            power: 1,
            toughness: 1,
        },
        EffectDuration::UntilYourNextTurn,
    );
    let ral = ral_zarek(&mut s, 14);
    let ultimate = |s: &mut Scenario| {
        activate(s, ral, 3);
        assert!(s.choose_target(Target::Player(PlayerId(1))));
        s.assert_exact_restore(|s| settle(s));
        (s.game().state.events.iter())
            .filter(|event| matches!(event, GameEvent::CoinFlipped { won: true, .. }))
            .count()
    };
    s.game_mut().reseed(1);
    let first = ultimate(&mut s);
    assert!(first >= 1, "the seed skips at least one turn");
    assert_eq!(next_turn_owners(&mut s, 1), [0]);
    assert_eq!(s.game().characteristics(ogre).power, 3);
    set_counters(&mut s, ral, CounterKind::Loyalty, 7);
    let second = ultimate(&mut s) - first;
    let owed = first - 1 + second;
    assert_eq!(next_turn_owners(&mut s, owed), vec![0; owed]);
    assert_eq!(s.game().characteristics(ogre).power, 3);
    assert_eq!(next_turn_owners(&mut s, 1), [1]);
    assert_eq!(s.game().characteristics(ogre).power, 2);
}

#[test]
fn ral_zarek_discard_is_chosen_hidden_then_happens_at_once() {
    use crate::support::{
        inspect::{hand, offered_cards},
        play::select_card,
    };
    let mut s = five_color_setup(&["Ral Zarek, Guest Lecturer", "Gray Ogre", "Hill Giant"]);
    for seat in 0..2 {
        // Distinct cards keep each player's choice live.
        s.force_card_in_hand(seat, "Gray Ogre");
        s.force_card_in_hand(seat, "Hill Giant");
    }
    let ral = ral_zarek(&mut s, 3);
    let hands = |s: &Scenario| [hand(s, 0).len(), hand(s, 1).len()];
    let before = hands(&s);
    activate(&mut s, ral, 1);
    assert!(s.choose_target(Target::Player(PlayerId(0))));
    assert!(s.choose_target(Target::Player(PlayerId(1))));
    s.pass_priority();
    s.pass_priority();
    let first = offered_cards(&s)[0];
    select_card(&mut s, first);
    assert_eq!(hands(&s), before, "nothing leaves until both have chosen");
    let second = offered_cards(&s)[0];
    select_card(&mut s, second);
    settle(&mut s);
    assert_eq!(hands(&s), [before[0] - 1, before[1] - 1]);
}

#[test]
fn ral_zarek_discard_may_target_no_one_and_reanimation_reads_x_as_zero() {
    use crate::support::game::move_from_library as bury;
    let mut s = five_color_setup(&[
        "Ral Zarek, Guest Lecturer",
        "Slumbering Trudge",
        "Hill Giant",
    ]);
    let ral = ral_zarek(&mut s, 3);
    activate(&mut s, ral, 1);
    assert!(s.take_action_by_type(ActionType::DeclineChoice));
    settle(&mut s);
    assert_eq!(
        crate::support::inspect::counters_of(&s, ral, CounterKind::Loyalty),
        2
    );

    let mut s = five_color_setup(&[
        "Ral Zarek, Guest Lecturer",
        "Slumbering Trudge",
        "Hill Giant",
    ]);
    let ral = ral_zarek(&mut s, 3);
    // {X}{G} is mana value 1 in a graveyard; Hill Giant's 4 is too much.
    let fractyl = bury(&mut s, 0, "Slumbering Trudge", ZoneType::Graveyard);
    let giant = bury(&mut s, 0, "Hill Giant", ZoneType::Graveyard);
    activate(&mut s, ral, 2);
    assert!(!s.choose_target(Target::GraveyardCard(giant)));
    assert!(s.choose_target(Target::GraveyardCard(fractyl)));
    settle(&mut s);
    permanent_named(&s, "Slumbering Trudge");
    assert_eq!(zone_of(&s, giant), Some(ZoneType::Graveyard));
}

/// Whether `object` is offered an activation from its current zone.
fn offers_card_ability(s: &mut Scenario, object: ObjectId) -> bool {
    s.game_mut().scenario_refresh_priority().unwrap();
    crate::support::inspect::has_action(
        s,
        |action| matches!(action, Action::ActivateCardAbility { object: source, .. } if *source == object),
    )
}

#[test]
fn petrified_hamlet_names_a_land_which_taps_for_colorless_and_loses_other_abilities() {
    use crate::support::{
        inspect::hand,
        play::{castable, choose_entry_value, offers_ability, play_land, resolve_top},
    };
    use managym::flow::decision::Decision;
    for named in ["Evolving Wilds", "Night Market"] {
        let mut s = five_color_setup(&[
            "Petrified Hamlet",
            "Evolving Wilds",
            "Night Market",
            "Sorcerous Spyglass",
        ]);
        let wilds = s.force_permanent_on_battlefield(0, "Evolving Wilds");
        s.force_card_in_hand(0, "Night Market");
        s.force_card_in_hand(0, "Sorcerous Spyglass");
        let in_hand = |s: &Scenario, name: &str| {
            hand(s, 0)
                .into_iter()
                .find(|&card| s.game().state[card].name == name)
                .unwrap()
        };
        let (market, spyglass) = (
            in_hand(&s, "Night Market"),
            in_hand(&s, "Sorcerous Spyglass"),
        );
        let hamlet = play_land(&mut s, "Petrified Hamlet");
        // Nothing is locked while the naming trigger is on the stack.
        assert!(offers_ability(&mut s, wilds, 0));
        resolve_top(&mut s);
        let Decision::NameCard { scope, .. } =
            &s.game().state.suspended_decision.as_ref().unwrap().decision
        else {
            panic!("Hamlet asks for a name");
        };
        assert_eq!(scope.filter, managym::state::card::NameFilter::Land);
        choose_entry_value(&mut s, named);
        let wilds_named = named == "Evolving Wilds";
        // Cycling is an ability of the named card in its hand too.
        s.set_player_mana_pool(0, "3");
        assert_eq!(offers_card_ability(&mut s, market), wilds_named);
        s.set_player_mana_pool(0, "");
        // Hamlet's {C} and the named Wilds' granted {C} pay {2}.
        assert_eq!(castable(&mut s, spyglass), wilds_named);
        assert!(!s.game().state.permanents[hamlet].as_ref().unwrap().tapped);
        assert_eq!(offers_ability(&mut s, wilds, 0), !wilds_named);
    }
}

#[test]
fn petrified_hamlet_that_left_first_remembers_nothing() {
    use crate::support::{
        game::move_card,
        play::{choose_entry_value, offers_ability, play_land, resolve_top},
    };
    let mut s = five_color_setup(&["Petrified Hamlet", "Evolving Wilds"]);
    let wilds = s.force_permanent_on_battlefield(0, "Evolving Wilds");
    let hamlet = play_land(&mut s, "Petrified Hamlet");
    let card = card_of(&s, hamlet);
    move_card(&mut s, card, ZoneType::Graveyard);
    resolve_top(&mut s);
    choose_entry_value(&mut s, "Evolving Wilds");
    assert!(offers_ability(&mut s, wilds, 0));
}

/// A basic land is a land card name (CR 201.4) and keeps its mana ability; a
/// named land gains {C} whoever controls it.
#[test]
fn petrified_hamlet_names_basics_and_grants_mana_to_either_player() {
    use crate::support::{
        game::{five_color_unfunded_setup, force_new_card_in_hand, move_to_hand},
        play::{castable, choose_entry_value, play_land, resolve_top},
    };
    let names = [
        "Petrified Hamlet",
        "Evolving Wilds",
        "Lightning Bolt",
        "Sorcerous Spyglass",
    ];
    let mut basic = five_color_unfunded_setup(&names);
    let mountain = basic.force_permanent_on_battlefield(0, "Mountain");
    let bolt = move_to_hand(&mut basic, "Lightning Bolt");
    play_land(&mut basic, "Petrified Hamlet");
    resolve_top(&mut basic);
    choose_entry_value(&mut basic, "Mountain");
    assert!(castable(&mut basic, bolt));
    assert!(
        !basic.game().state.permanents[mountain]
            .as_ref()
            .unwrap()
            .tapped
    );

    let mut theirs = five_color_unfunded_setup(&names);
    for _ in 0..2 {
        theirs.force_permanent_on_battlefield(1, "Evolving Wilds");
    }
    let spyglass = force_new_card_in_hand(&mut theirs, 1, "Sorcerous Spyglass");
    play_land(&mut theirs, "Petrified Hamlet");
    resolve_top(&mut theirs);
    choose_entry_value(&mut theirs, "Evolving Wilds");
    theirs.advance_to_active_step(1, StepKind::Main);
    assert!(castable(&mut theirs, spyglass));
}

/// CR 400.7, 707.2: a returned Hamlet is a new object that asks again, and the
/// name is a choice, not a copiable value.
#[test]
fn petrified_hamlet_forgets_its_name_across_zones_and_copies() {
    use crate::support::{
        game::five_color_unfunded_setup,
        play::{cast_card, choose_entry_value, offers_ability, play_land, resolve_top},
    };
    use managym::state::{
        ability::{Effect, ObjectSelector, TargetSpec},
        card::ActivatedAbilityDefinition,
        predicate::CardPredicate,
    };
    let names = [
        "Petrified Hamlet",
        "Evolving Wilds",
        "Night Market",
        "Unsummon",
    ];
    let mut s = five_color_unfunded_setup(&names);
    let wilds = s.force_permanent_on_battlefield(0, "Evolving Wilds");
    let market = s.force_permanent_on_battlefield(0, "Night Market");
    let hamlet = play_land(&mut s, "Petrified Hamlet");
    resolve_top(&mut s);
    choose_entry_value(&mut s, "Evolving Wilds");
    assert!(!offers_ability(&mut s, wilds, 0));

    // A permanent that becomes a copy of the Hamlet names nothing.
    let market_card = card_of(&s, market);
    let abilities = &mut s.game_mut().state[market_card].activated_abilities;
    let become_copy = abilities.len();
    abilities.push(ActivatedAbilityDefinition {
        effects: vec![Effect::BecomeCopy {
            what: ObjectSelector::This,
            of: ObjectSelector::target(TargetSpec::permanent(CardPredicate {
                named: Some("Petrified Hamlet".into()),
                ..CardPredicate::default()
            })),
            exceptions: Vec::new(),
            retain_ability: false,
            duration: None,
        }],
        ..Default::default()
    });
    activate(&mut s, market, become_copy);
    if s.action_space().kind == ActionSpaceKind::ChooseTarget {
        assert!(s.choose_target(Target::Permanent(hamlet)));
    }
    resolve_top(&mut s);
    assert_eq!(s.game().characteristics(market).name, "Petrified Hamlet");
    assert!(s.game().state.permanents[market]
        .as_ref()
        .unwrap()
        .chosen
        .is_none());

    // Flickered, the Hamlet forgets and asks again.
    let spell = crate::support::game::force_new_card_in_hand(&mut s, 0, "Unsummon");
    s.game_mut().state[spell].spell_effects = vec![
        Effect::exile(ObjectSelector::target(TargetSpec::land_you_control())),
        Effect::return_to_owner(ObjectSelector::Moved, false, None),
    ]
    .into();
    s.set_player_mana_pool(0, "U");
    cast_card(&mut s, spell);
    assert!(s.choose_target(Target::Permanent(hamlet)));
    resolve_top(&mut s);
    assert!(offers_ability(&mut s, wilds, 0), "the name left with it");
    resolve_top(&mut s);
    choose_entry_value(&mut s, "Night Market");
    assert!(offers_ability(&mut s, wilds, 0));
}

/// An unfunded game with the named cards in library and player 0's hand empty.
fn composing(names: &[&str]) -> Scenario {
    let mut s = crate::support::game::five_color_unfunded_setup(names);
    crate::support::game::clear_hand(&mut s, 0);
    s
}

/// Cast `name` from `pool` and choose `targets` in clause order, declining any
/// target left over. The spell is left on the stack.
fn announce(s: &mut Scenario, name: &str, pool: &str, targets: &[Target]) -> ObjectId {
    use crate::support::play::cast_owned;
    s.set_player_mana_pool(0, pool);
    let spell = cast_owned(s, name);
    choose_targets(s, targets);
    spell
}

fn choose_targets(s: &mut Scenario, targets: &[Target]) {
    for &target in targets {
        if s.action_space().kind == ActionSpaceKind::ChooseTarget {
            assert!(s.choose_target(target), "{target:?} is offered");
        }
    }
    while s.action_space().kind == ActionSpaceKind::ChooseTarget {
        assert!(s.take_action_by_type(ActionType::DeclineChoice));
    }
}

fn composing_pt(s: &Scenario, permanent: PermanentId) -> (i32, i32) {
    let view = s.game().characteristics(permanent);
    (view.power, view.toughness)
}

fn counters_on(s: &Scenario, permanent: PermanentId, kind: CounterKind) -> i32 {
    s.game().state.permanents[permanent]
        .as_ref()
        .unwrap()
        .counter_count(kind)
}

fn token_count(s: &Scenario, player: usize, name: &str) -> usize {
    s.battlefield_permanents_named(player, name).len()
}

#[test]
fn composing_spells_with_an_illegal_target_do_nothing_at_all() {
    use crate::support::{
        game::move_card,
        inspect::{hand, library},
    };
    for (spell, pool) in [
        ("Banishing Betrayal", "UC"),
        ("Grapple with Death", "BGC"),
        ("Harsh Annotation", "WC"),
        ("Oracle's Restoration", "G"),
        ("Rapier Wit", "WC"),
        ("Unsubtle Mockery", "RCC"),
    ] {
        let mut s = composing(&[spell, "Gray Ogre"]);
        let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
        s.force_permanent_on_battlefield(0, "Gray Ogre");
        let object = card_of(&s, ogre);
        let card = announce(&mut s, spell, pool, &[Target::Permanent(ogre)]);
        let before = library(&s, 0);
        move_card(&mut s, object, ZoneType::Exile);
        crate::support::play::resolve_top(&mut s);
        assert_eq!(s.action_space().kind, ActionSpaceKind::Priority, "{spell}");
        assert_eq!(library(&s, 0), before, "{spell}");
        assert!(hand(&s, 0).is_empty(), "{spell}");
        s.assert_life(0, 20);
        assert_eq!(token_count(&s, 0, "Inkling Token"), 0, "{spell}");
        assert_eq!(zone_of(&s, card), Some(ZoneType::Graveyard), "{spell}");
    }
}

#[test]
fn banishing_betrayal_bounces_then_surveils() {
    use crate::support::inspect::hand;
    let mut s = composing(&["Banishing Betrayal", "Gray Ogre"]);
    let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
    s.force_permanent_on_battlefield(0, "Gray Ogre");
    announce(
        &mut s,
        "Banishing Betrayal",
        "UC",
        &[Target::Permanent(ogre)],
    );
    crate::support::play::resolve_top(&mut s);
    assert_ne!(s.action_space().kind, ActionSpaceKind::Priority);
    settle(&mut s);
    assert_eq!(
        hand(&s, 1)
            .iter()
            .filter(|&&c| s.game().state[c].name == "Gray Ogre")
            .count(),
        1
    );
}

#[test]
fn composing_combat_tricks_change_what_they_say() {
    for (spell, pool, size, keyword) in [
        ("Chase Inspiration", "U", (2, 5), Some(Keyword::Hexproof)),
        ("Interjection", "W", (4, 4), Some(Keyword::FirstStrike)),
        (
            "Masterful Flourish",
            "B",
            (3, 2),
            Some(Keyword::Indestructible),
        ),
        ("Dig Site Inventory", "W", (3, 3), Some(Keyword::Vigilance)),
        ("Oracle's Restoration", "G", (3, 3), None),
    ] {
        let mut s = composing(&[spell, "Gray Ogre"]);
        let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
        s.force_permanent_on_battlefield(0, "Gray Ogre");
        announce(&mut s, spell, pool, &[Target::Permanent(ogre)]);
        settle(&mut s);
        assert_eq!(composing_pt(&s, ogre), size, "{spell}");
        if let Some(keyword) = keyword {
            assert!(
                s.game().characteristics(ogre).keywords.has(keyword),
                "{spell}"
            );
        }
        if spell == "Oracle's Restoration" {
            assert_eq!(crate::support::inspect::hand(&s, 0).len(), 1);
            s.assert_life(0, 21);
        }
    }
}

#[test]
fn chelonian_tackle_fights_only_with_its_first_target() {
    use crate::support::game::move_card;
    for (with_second, remove_first) in [(true, false), (false, false), (true, true)] {
        let mut s = composing(&["Chelonian Tackle", "Gray Ogre", "Craw Wurm"]);
        let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
        s.force_permanent_on_battlefield(0, "Gray Ogre");
        let wurm = s.force_permanent_on_battlefield(1, "Craw Wurm");
        s.force_permanent_on_battlefield(1, "Craw Wurm");
        let mut targets = vec![Target::Permanent(ogre)];
        if with_second {
            targets.push(Target::Permanent(wurm));
        }
        let ogre_card = card_of(&s, ogre);
        announce(&mut s, "Chelonian Tackle", "GCC", &targets);
        if remove_first {
            move_card(&mut s, ogre_card, ZoneType::Exile);
        }
        settle(&mut s);
        let damage =
            |s: &Scenario, id: PermanentId| s.game().state.permanents[id].as_ref().unwrap().damage;
        assert_eq!(
            damage(&s, wurm),
            if with_second && !remove_first { 2 } else { 0 }
        );
        if !remove_first {
            assert_eq!(composing_pt(&s, ogre), (2, 12));
            assert_eq!(damage(&s, ogre), if with_second { 6 } else { 0 });
        }
    }
}

#[test]
fn daydream_returns_a_new_object_with_one_counter() {
    let mut s = composing(&["Daydream", "Gray Ogre"]);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    s.force_permanent_on_battlefield(0, "Gray Ogre");
    crate::support::game::set_counters(&mut s, ogre, CounterKind::PlusOnePlusOne, 3);
    let before = card_of(&s, ogre);
    announce(&mut s, "Daydream", "W", &[Target::Permanent(ogre)]);
    settle(&mut s);
    let returned = s
        .battlefield_permanents_named(0, "Gray Ogre")
        .into_iter()
        .find(|&id| counters_on(&s, id, CounterKind::PlusOnePlusOne) == 1)
        .expect("the Ogre returns with one counter");
    assert_ne!(card_of(&s, returned), before);
}

#[test]
fn composing_flashback_spells_cast_from_the_graveyard_and_exile() {
    use crate::support::{
        game::plant_in_graveyard,
        play::{cast_card, castable},
    };
    for (spell, short, pool) in [
        ("Daydream", "W", "WCC"),
        ("Dig Site Inventory", "", "W"),
        ("Duel Tactics", "R", "RC"),
        ("Pursue the Past", "RW", "RWCC"),
        ("Tome Blast", "RC", "RCCCC"),
    ] {
        let mut s = composing(&[spell, "Gray Ogre"]);
        let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
        let card = plant_in_graveyard(&mut s, 0, spell);
        s.set_player_mana_pool(0, short);
        assert!(!castable(&mut s, card), "{spell} needs its flashback cost");
        s.set_player_mana_pool(0, pool);
        assert!(castable(&mut s, card), "{spell} was never cast from hand");
        cast_card(&mut s, card);
        choose_targets(&mut s, &[Target::Permanent(ogre)]);
        settle(&mut s);
        assert_eq!(zone_of(&s, card), Some(ZoneType::Exile), "{spell}");

        // A sorcery's flashback keeps sorcery timing.
        let mut early = composing(&[spell, "Gray Ogre"]);
        early.force_permanent_on_battlefield(0, "Gray Ogre");
        let card = plant_in_graveyard(&mut early, 0, spell);
        early.advance_to_step(StepKind::Upkeep);
        early.advance_to_active_step(0, StepKind::BeginningOfCombat);
        early.set_player_mana_pool(0, pool);
        assert!(!castable(&mut early, card), "{spell} in combat");
    }
}

#[test]
fn duel_tactics_deals_one_and_stops_the_block() {
    use crate::support::play::attack_with;
    let mut s = composing(&["Duel Tactics", "Gray Ogre", "Craw Wurm"]);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    crate::support::game::clear_summoning_sickness(&mut s, ogre);
    let wurm = s.force_permanent_on_battlefield(1, "Craw Wurm");
    announce(&mut s, "Duel Tactics", "R", &[Target::Permanent(wurm)]);
    settle(&mut s);
    assert_eq!(s.game().state.permanents[wurm].as_ref().unwrap().damage, 1);
    s.advance_to_step(StepKind::DeclareAttackers);
    attack_with(&mut s, ogre);
    s.advance_to_step(StepKind::PostcombatMain);
    s.assert_life(1, 18);
}

#[test]
fn composing_removal_destroys_exiles_and_burns() {
    let mut s = composing(&["Grapple with Death", "Sol Ring"]);
    let ring = s.force_permanent_on_battlefield(1, "Sol Ring");
    let ring_card = card_of(&s, ring);
    announce(
        &mut s,
        "Grapple with Death",
        "BGC",
        &[Target::Permanent(ring)],
    );
    settle(&mut s);
    assert_eq!(zone_of(&s, ring_card), Some(ZoneType::Graveyard));
    s.assert_life(0, 21);

    for (spell, pool, zone) in [
        ("Wander Off", "BCCC", ZoneType::Exile),
        ("Unsubtle Mockery", "RCC", ZoneType::Graveyard),
        ("Stand Up for Yourself", "WCC", ZoneType::Graveyard),
    ] {
        let mut s = composing(&[spell, "Hill Giant"]);
        let giant = s.force_permanent_on_battlefield(1, "Hill Giant");
        s.force_permanent_on_battlefield(1, "Hill Giant");
        let card = card_of(&s, giant);
        announce(&mut s, spell, pool, &[Target::Permanent(giant)]);
        settle(&mut s);
        assert_eq!(zone_of(&s, card), Some(zone), "{spell}");
    }

    let mut face = composing(&["Tome Blast"]);
    announce(
        &mut face,
        "Tome Blast",
        "RC",
        &[Target::Player(PlayerId(1))],
    );
    settle(&mut face);
    face.assert_life(1, 18);
}

#[test]
fn stand_up_for_yourself_rechecks_power_as_it_resolves() {
    let mut s = composing(&[
        "Stand Up for Yourself",
        "Hill Giant",
        "Craw Wurm",
        "Gray Ogre",
    ]);
    let giant = s.force_permanent_on_battlefield(1, "Hill Giant");
    s.force_permanent_on_battlefield(1, "Craw Wurm");
    s.force_permanent_on_battlefield(1, "Gray Ogre");
    s.set_player_mana_pool(0, "WCC");
    crate::support::play::cast_owned(&mut s, "Stand Up for Yourself");
    assert_eq!(crate::support::inspect::offered_targets(&s).len(), 2);
    assert!(s.choose_target(Target::Permanent(giant)));
    crate::support::game::set_counters(&mut s, giant, CounterKind::MinusOneMinusOne, 1);
    let card = card_of(&s, giant);
    settle(&mut s);
    assert_eq!(zone_of(&s, card), Some(ZoneType::Battlefield));
}

#[test]
fn harsh_annotation_pays_the_creatures_controller_even_if_it_survives() {
    for name in ["Gray Ogre", "Predator Ooze"] {
        let mut s = composing(&["Harsh Annotation", name]);
        let target = s.force_permanent_on_battlefield(1, name);
        s.force_permanent_on_battlefield(1, name);
        announce(
            &mut s,
            "Harsh Annotation",
            "WC",
            &[Target::Permanent(target)],
        );
        settle(&mut s);
        assert_eq!(token_count(&s, 1, "Inkling Token"), 1, "{name}");
        assert_eq!(token_count(&s, 0, "Inkling Token"), 0, "{name}");
    }
}

#[test]
fn procrastinate_taps_and_adds_twice_x_stun_counters() {
    for (pool, x) in [("U", 0), ("UCC", 2)] {
        let mut s = composing(&["Procrastinate", "Gray Ogre"]);
        let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
        s.force_permanent_on_battlefield(1, "Gray Ogre");
        s.set_player_mana_pool(0, pool);
        crate::support::play::cast_owned(&mut s, "Procrastinate");
        if s.action_space().kind == ActionSpaceKind::Modal {
            crate::support::play::choose_mode(&mut s, x as usize);
        }
        choose_targets(&mut s, &[Target::Permanent(ogre)]);
        settle(&mut s);
        assert!(s.game().state.permanents[ogre].as_ref().unwrap().tapped);
        assert_eq!(counters_on(&s, ogre, CounterKind::Stun), 2 * x);
    }
}

#[test]
fn pull_from_the_grave_takes_up_to_two_and_fizzles_when_all_are_gone() {
    use crate::support::{
        game::{move_card, plant_in_graveyard},
        inspect::hand,
    };
    for (chosen, vanish) in [(0, false), (2, false), (1, true)] {
        let mut s = composing(&["Pull from the Grave", "Gray Ogre"]);
        let dead = [
            plant_in_graveyard(&mut s, 0, "Gray Ogre"),
            plant_in_graveyard(&mut s, 0, "Gray Ogre"),
        ];
        let targets: Vec<_> = dead
            .iter()
            .take(chosen)
            .map(|&c| Target::GraveyardCard(c))
            .collect();
        announce(&mut s, "Pull from the Grave", "BCC", &targets);
        if vanish {
            move_card(&mut s, dead[0], ZoneType::Exile);
        }
        settle(&mut s);
        assert_eq!(hand(&s, 0).len(), if vanish { 0 } else { chosen });
        s.assert_life(0, if vanish { 20 } else { 22 });
    }
}

#[test]
fn pursue_the_past_draws_only_for_a_discard() {
    use crate::support::inspect::hand;
    for held in [false, true] {
        let mut s = composing(&["Pursue the Past", "Gray Ogre", "Hill Giant"]);
        if held {
            crate::support::game::move_to_hand(&mut s, "Gray Ogre");
            crate::support::game::move_to_hand(&mut s, "Hill Giant");
        }
        announce(&mut s, "Pursue the Past", "RW", &[]);
        crate::support::play::resolve_top(&mut s);
        if held {
            let card = hand(&s, 0)[0];
            crate::support::play::select_card(&mut s, card);
        }
        settle(&mut s);
        assert_eq!(hand(&s, 0).len(), if held { 3 } else { 0 });
        s.assert_life(0, 22);
    }
}

#[test]
fn rapier_wit_stuns_only_on_your_turn_and_always_draws() {
    use crate::support::inspect::hand;
    for own_turn in [true, false] {
        let mut s = composing(&["Rapier Wit", "Gray Ogre"]);
        let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
        s.force_permanent_on_battlefield(1, "Gray Ogre");
        if !own_turn {
            s.advance_to_active_step(1, StepKind::Upkeep);
            s.pass_priority();
        }
        let held = hand(&s, 0).len();
        announce(&mut s, "Rapier Wit", "WC", &[Target::Permanent(ogre)]);
        crate::support::play::resolve_top(&mut s);
        assert!(s.game().state.permanents[ogre].as_ref().unwrap().tapped);
        assert_eq!(
            counters_on(&s, ogre, CounterKind::Stun),
            i32::from(own_turn)
        );
        assert_eq!(hand(&s, 0).len(), held + 1);
    }
}

#[test]
fn rapturous_moment_discards_then_adds_unrestricted_mana() {
    use crate::support::{
        inspect::{hand, offered_cards},
        play::select_card,
    };
    let mut s = composing(&["Rapturous Moment"]);
    announce(&mut s, "Rapturous Moment", "URCCCC", &[]);
    crate::support::play::resolve_top(&mut s);
    assert_eq!(s.game().state.players[0].mana_pool.total(), 0);
    while s.action_space().kind != ActionSpaceKind::Priority {
        let card = offered_cards(&s)[0];
        select_card(&mut s, card);
    }
    assert_eq!(hand(&s, 0).len(), 1);
    assert_eq!(s.game().state.players[0].mana_pool.total(), 5);
}

#[test]
fn send_in_the_pest_makes_the_opponent_discard() {
    use crate::support::inspect::hand;
    let mut s = composing(&["Send in the Pest"]);
    crate::support::game::move_from_library(&mut s, 1, "Plains", ZoneType::Hand);
    let held = hand(&s, 1).len();
    announce(&mut s, "Send in the Pest", "BC", &[]);
    settle(&mut s);
    assert_eq!(hand(&s, 1).len(), held - 1);
    assert_eq!(token_count(&s, 0, "Pest Token"), 1);
}

#[test]
fn ascendant_dustspeaker_counters_another_creature_and_may_exile_nothing() {
    use crate::support::game::plant_in_graveyard;
    let mut s = composing(&["Ascendant Dustspeaker", "Gray Ogre"]);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let dead = plant_in_graveyard(&mut s, 1, "Gray Ogre");
    announce(&mut s, "Ascendant Dustspeaker", "WCCCC", &[]);
    crate::support::play::resolve_top(&mut s);
    choose_targets_if_asked(&mut s, ogre);
    settle(&mut s);
    assert_eq!(counters_on(&s, ogre, CounterKind::PlusOnePlusOne), 1);
    s.advance_to_step(StepKind::BeginningOfCombat);
    assert_eq!(s.action_space().kind, ActionSpaceKind::ChooseTarget);
    assert!(s.take_action_by_type(ActionType::DeclineChoice));
    settle(&mut s);
    assert_eq!(zone_of(&s, dead), Some(ZoneType::Graveyard));
}

fn choose_targets_if_asked(s: &mut Scenario, permanent: PermanentId) {
    if s.action_space().kind == ActionSpaceKind::ChooseTarget {
        assert!(s.choose_target(Target::Permanent(permanent)));
    }
}

#[test]
fn startled_relic_sloth_exiles_a_graveyard_card_at_your_combat() {
    use crate::support::game::plant_in_graveyard;
    let mut s = composing(&["Startled Relic Sloth", "Gray Ogre"]);
    s.force_permanent_on_battlefield(0, "Startled Relic Sloth");
    let dead = plant_in_graveyard(&mut s, 1, "Gray Ogre");
    s.advance_to_step(StepKind::BeginningOfCombat);
    assert!(s.choose_target(Target::GraveyardCard(dead)));
    settle(&mut s);
    assert_eq!(zone_of(&s, dead), Some(ZoneType::Exile));
}

#[test]
fn bogwater_lumaret_and_pest_mascot_count_events_not_points() {
    use crate::support::play::cast_owned;
    let mut s = composing(&["Bogwater Lumaret", "Pest Mascot", "Dragon Fodder"]);
    let mascot = s.force_permanent_on_battlefield(0, "Pest Mascot");
    s.set_player_mana_pool(0, "BG");
    cast_owned(&mut s, "Bogwater Lumaret");
    settle(&mut s);
    s.assert_life(0, 21);
    s.set_player_mana_pool(0, "RC");
    cast_owned(&mut s, "Dragon Fodder");
    settle(&mut s);
    s.assert_life(0, 23);
    assert_eq!(counters_on(&s, mascot, CounterKind::PlusOnePlusOne), 3);

    // One gain of two life is one trigger.
    let mut one = composing(&["Pest Mascot", "Sneering Shadewriter"]);
    let mascot = one.force_permanent_on_battlefield(0, "Pest Mascot");
    announce(&mut one, "Sneering Shadewriter", "BCCCC", &[]);
    settle(&mut one);
    one.assert_life(0, 22);
    assert_eq!(counters_on(&one, mascot, CounterKind::PlusOnePlusOne), 1);
}

#[test]
fn composing_pumps_are_activated_and_biomancers_limit_is_per_object() {
    use crate::support::play::{activate, cast_owned, flicker_permanent, offers_ability};
    let mut s = composing(&["Burrog Banemaker", "Mindful Biomancer", "Unsummon"]);
    let banemaker = s.force_permanent_on_battlefield(0, "Burrog Banemaker");
    assert!(s
        .game()
        .characteristics(banemaker)
        .keywords
        .has(Keyword::Deathtouch));
    s.set_player_mana_pool(0, "BC");
    activate(&mut s, banemaker, 0);
    settle(&mut s);
    assert_eq!(composing_pt(&s, banemaker), (2, 2));

    s.set_player_mana_pool(0, "GC");
    let card = cast_owned(&mut s, "Mindful Biomancer");
    settle(&mut s);
    s.assert_life(0, 21);
    let biomancer = crate::support::inspect::permanent_of(&s, card).unwrap();
    s.set_player_mana_pool(0, "GGCCCC");
    activate(&mut s, biomancer, 0);
    settle(&mut s);
    assert_eq!(composing_pt(&s, biomancer), (4, 4));
    assert!(!offers_ability(&mut s, biomancer, 0));
    s.set_player_mana_pool(0, "U");
    flicker_permanent(&mut s, biomancer);
    settle(&mut s);
    let again = s.battlefield_permanents_named(0, "Mindful Biomancer")[0];
    s.set_player_mana_pool(0, "GCC");
    assert!(offers_ability(&mut s, again, 0));
}

#[test]
fn composing_entry_triggers_make_tokens_drain_and_tap() {
    use crate::support::play::cast_owned;
    let mut s = composing(&[
        "Eager Glyphmage",
        "Sneering Shadewriter",
        "Fractal Mascot",
        "Gray Ogre",
    ]);
    s.set_player_mana_pool(0, "WCCC");
    cast_owned(&mut s, "Eager Glyphmage");
    settle(&mut s);
    assert_eq!(token_count(&s, 0, "Inkling Token"), 1);
    s.set_player_mana_pool(0, "BCCCC");
    cast_owned(&mut s, "Sneering Shadewriter");
    settle(&mut s);
    s.assert_life(0, 22);
    s.assert_life(1, 18);
    let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
    s.set_player_mana_pool(0, "GUCCCC");
    cast_owned(&mut s, "Fractal Mascot");
    settle(&mut s);
    assert!(s.game().state.permanents[ogre].as_ref().unwrap().tapped);
    assert_eq!(counters_on(&s, ogre, CounterKind::Stun), 1);
}

#[test]
fn environmental_scientist_may_search_for_a_basic_land() {
    use crate::support::{
        inspect::hand,
        play::{choose_mode, select_card},
    };
    let mut s = composing(&["Environmental Scientist"]);
    announce(&mut s, "Environmental Scientist", "GC", &[]);
    for _ in 0..6 {
        if !hand(&s, 0).is_empty() {
            break;
        }
        if s.action_space().kind == ActionSpaceKind::LookAndSelect {
            let card = crate::support::inspect::offered_cards(&s)[0];
            select_card(&mut s, card);
        } else if s.action_space().kind == ActionSpaceKind::Modal {
            choose_mode(&mut s, 0);
        } else {
            s.pass_priority();
        }
    }
    assert_eq!(hand(&s, 0).len(), 1);
    assert!(s.game().state[hand(&s, 0)[0]].types.is_land());
}

#[test]
fn composing_graveyard_abilities_pay_and_keep_their_timing() {
    use crate::support::{game::plant_in_graveyard, inspect::hand, play::activate_card};
    let mut s = composing(&["Eternal Student", "Stone Docent", "Summoned Dromedary"]);
    let student = plant_in_graveyard(&mut s, 0, "Eternal Student");
    let docent = plant_in_graveyard(&mut s, 0, "Stone Docent");
    let camel = plant_in_graveyard(&mut s, 0, "Summoned Dromedary");

    s.set_player_mana_pool(0, "BC");
    activate_card(&mut s, student, 0);
    settle(&mut s);
    assert_eq!(token_count(&s, 0, "Inkling Token"), 2);
    assert_eq!(zone_of(&s, student), Some(ZoneType::Exile));

    s.set_player_mana_pool(0, "W");
    activate_card(&mut s, docent, 0);
    settle(&mut s);
    s.assert_life(0, 22);
    assert_eq!(zone_of(&s, docent), Some(ZoneType::Exile));

    s.set_player_mana_pool(0, "WC");
    activate_card(&mut s, camel, 0);
    settle(&mut s);
    assert_eq!(zone_of(&s, camel), Some(ZoneType::Hand));
    assert_eq!(hand(&s, 0).len(), 1);

    let mut late = composing(&["Stone Docent", "Summoned Dromedary"]);
    let docent = plant_in_graveyard(&mut late, 0, "Stone Docent");
    let camel = plant_in_graveyard(&mut late, 0, "Summoned Dromedary");
    late.advance_to_step(StepKind::BeginningOfCombat);
    late.set_player_mana_pool(0, "WWC");
    assert!(!offers_card_ability(&mut late, docent));
    assert!(!offers_card_ability(&mut late, camel));
}

#[test]
fn charging_strifeknight_loots_by_discarding_as_a_cost() {
    use crate::support::{
        game::{clear_summoning_sickness, move_to_hand},
        inspect::hand,
        play::{activate, select_card},
    };
    let mut s = composing(&["Charging Strifeknight", "Gray Ogre"]);
    let knight = s.force_permanent_on_battlefield(0, "Charging Strifeknight");
    clear_summoning_sickness(&mut s, knight);
    let ogre = move_to_hand(&mut s, "Gray Ogre");
    activate(&mut s, knight, 0);
    if s.action_space().kind != ActionSpaceKind::Priority {
        select_card(&mut s, ogre);
    }
    assert_eq!(zone_of(&s, ogre), Some(ZoneType::Graveyard));
    settle(&mut s);
    assert_eq!(hand(&s, 0).len(), 1);
}

#[test]
fn stadium_tidalmage_loots_on_entry_and_attack_or_declines() {
    use crate::support::{
        inspect::hand,
        play::{attack_with, choose_mode, select_card},
    };
    for take in [true, false] {
        let mut s = composing(&["Stadium Tidalmage"]);
        announce(&mut s, "Stadium Tidalmage", "URCC", &[]);
        crate::support::play::resolve_top(&mut s);
        crate::support::play::resolve_top(&mut s);
        choose_mode(&mut s, usize::from(!take));
        if take && s.action_space().kind != ActionSpaceKind::Priority {
            let card = hand(&s, 0)[0];
            select_card(&mut s, card);
        }
        s.assert_zone_size(0, ZoneType::Graveyard, usize::from(take));
        let mage = s.battlefield_permanents_named(0, "Stadium Tidalmage")[0];
        crate::support::game::clear_summoning_sickness(&mut s, mage);
        s.advance_to_step(StepKind::DeclareAttackers);
        attack_with(&mut s, mage);
        assert!(
            !s.game().state.stack_objects.is_empty() || !s.game().state.pending_triggers.is_empty()
        );
    }
}

#[test]
fn composing_death_attack_and_entry_value_creatures() {
    use crate::support::{
        game::{clear_summoning_sickness, move_card, plant_in_graveyard},
        play::{attack_with, cast_owned},
    };
    let mut s = composing(&[
        "Pestbrood Sloth",
        "Shopkeeper's Bane",
        "Zealous Lorecaster",
        "Lightning Bolt",
        "Elite Interceptor",
    ]);
    let sloth = s.force_permanent_on_battlefield(0, "Pestbrood Sloth");
    assert!(s.game().characteristics(sloth).keywords.has(Keyword::Reach));
    let sloth_card = card_of(&s, sloth);
    move_card(&mut s, sloth_card, ZoneType::Graveyard);
    s.game_mut().scenario_refresh_priority().unwrap();
    s.pass_priority();
    settle(&mut s);
    assert_eq!(token_count(&s, 0, "Pest Token"), 2);

    let bolt = plant_in_graveyard(&mut s, 0, "Lightning Bolt");
    let prepared = plant_in_graveyard(&mut s, 0, "Elite Interceptor");
    s.set_player_mana_pool(0, "RCCCCC");
    cast_owned(&mut s, "Zealous Lorecaster");
    settle(&mut s);
    assert_eq!(zone_of(&s, bolt), Some(ZoneType::Hand));
    assert_eq!(zone_of(&s, prepared), Some(ZoneType::Graveyard));

    let bane = s.force_permanent_on_battlefield(0, "Shopkeeper's Bane");
    clear_summoning_sickness(&mut s, bane);
    s.advance_to_step(StepKind::DeclareAttackers);
    attack_with(&mut s, bane);
    settle(&mut s);
    s.assert_life(0, 22);
}

#[test]
fn composing_keyword_creatures_and_mana() {
    use managym::state::player::ManaPayment;
    let mut s = composing(&["Rearing Embermare", "Noxious Newt", "Llanowar Elves"]);
    let mare = s.force_permanent_on_battlefield(0, "Rearing Embermare");
    let keywords = s.game().characteristics(mare).keywords;
    assert!(keywords.has(Keyword::Reach) && keywords.has(Keyword::Haste));
    let newt = s.force_permanent_on_battlefield(0, "Noxious Newt");
    crate::support::game::clear_summoning_sickness(&mut s, newt);
    assert!(s
        .game()
        .characteristics(newt)
        .keywords
        .has(Keyword::Deathtouch));
    let elves = crate::support::game::move_to_hand(&mut s, "Llanowar Elves");
    s.set_player_mana_pool(0, "");
    s.game_mut().mana_payment[0] = ManaPayment::Auto;
    assert!(crate::support::play::castable(&mut s, elves));
}

#[test]
fn shattered_acolyte_sacrifices_itself_to_destroy_an_artifact() {
    crate::support::play::sacrifices_itself_to_destroy_an_artifact("Shattered Acolyte", "Plains");
}

#[test]
fn composing_dual_lands_pay_either_color_and_surveil() {
    use crate::support::play::{activate, tapped_dual_land_pays_either_color};
    for (name, colors, pool) in [
        ("Fields of Strife", "RW", "WRCC"),
        ("Forum of Amity", "WB", "WBCC"),
        ("Paradox Gardens", "GU", "UGCC"),
        ("Spectacle Summit", "UR", "URCC"),
        ("Titan's Grave", "BG", "BGCC"),
    ] {
        tapped_dual_land_pays_either_color(name, colors, |_, _| {});
        let mut s = composing(&[name]);
        let land = s.force_permanent_on_battlefield(0, name);
        s.set_player_mana_pool(0, pool);
        activate(&mut s, land, 1);
        assert!(s.game().state.permanents[land].as_ref().unwrap().tapped);
        crate::support::play::resolve_top(&mut s);
        assert_ne!(
            s.action_space().kind,
            ActionSpaceKind::Priority,
            "{name} surveils"
        );
    }
}

#[test]
fn daydream_returns_to_the_owner_and_loses_a_token() {
    use crate::support::play::cast_owned;
    let mut stolen = composing(&["Daydream", "Act of Treason", "Gray Ogre"]);
    let ogre = stolen.force_permanent_on_battlefield(1, "Gray Ogre");
    announce(
        &mut stolen,
        "Act of Treason",
        "RCC",
        &[Target::Permanent(ogre)],
    );
    settle(&mut stolen);
    announce(&mut stolen, "Daydream", "W", &[Target::Permanent(ogre)]);
    settle(&mut stolen);
    assert_eq!(token_count(&stolen, 0, "Gray Ogre"), 0);
    assert_eq!(token_count(&stolen, 1, "Gray Ogre"), 1);

    let mut token = composing(&["Daydream", "Eager Glyphmage"]);
    token.set_player_mana_pool(0, "WCCC");
    cast_owned(&mut token, "Eager Glyphmage");
    settle(&mut token);
    let inkling = token.battlefield_permanents_named(0, "Inkling Token")[0];
    announce(&mut token, "Daydream", "W", &[Target::Permanent(inkling)]);
    settle(&mut token);
    assert_eq!(token_count(&token, 0, "Inkling Token"), 0);
}

/// Wizards ruling on Miracle: cost increases apply to the miracle cost, and
/// additional costs such as kicker may be paid with it.
#[test]
fn lorehold_miracle_ruling_takes_cost_increases_and_kicker() {
    use crate::support::{
        game::{five_color_unfunded_setup, pin_top},
        inspect::offered_cards,
        play::{cast_owned, resolve_top, select_card},
    };
    for (extra, spell, kicked, price, life) in [
        (
            Some("Thalia, Guardian of Thraben"),
            "Lightning Bolt",
            false,
            3,
            17,
        ),
        (None, "Burst Lightning", true, 6, 16),
    ] {
        let mut names = vec!["Lorehold, the Historian", "Divination", spell, "Gray Ogre"];
        names.extend(extra);
        let mut s = five_color_unfunded_setup(&names);
        for name in ["Lorehold, the Historian"].into_iter().chain(extra) {
            s.force_permanent_on_battlefield(0, name);
        }
        only_pool(&mut s, "UCCCCCCCCC");
        pin_top(&mut s, &[spell, "Gray Ogre"]);
        cast_owned(&mut s, "Divination");
        resolve_top(&mut s);
        assert!(s.take_action_by_type(ActionType::PayCost));
        resolve_top(&mut s);
        let total = |s: &Scenario| s.game().state.players[0].mana_pool.mana.iter().sum::<u8>();
        let before = total(&s);
        let card = offered_cards(&s)[0];
        select_card(&mut s, card);
        if kicked {
            assert!(s.take_action_by_type(ActionType::PayCost), "{spell} kicker");
        }
        assert!(s.choose_target(Target::Player(PlayerId(1))));
        settle(&mut s);
        assert_eq!(before - total(&s), price, "{spell}");
        s.assert_life(1, life);
    }
}

/// Wizards ruling on Miracle: the card is drawn whether or not it is cast, and
/// "whenever you draw" abilities see it.
#[test]
fn lorehold_miracle_ruling_still_draws_the_card() {
    use crate::support::game::{five_color_unfunded_setup, pin_top};
    for answer in [ActionType::PayCost, ActionType::DeclineChoice] {
        let mut s = five_color_unfunded_setup(&[
            "Lorehold, the Historian",
            "Clinquant Skymage",
            "Divination",
            "Lightning Bolt",
            "Gray Ogre",
        ]);
        s.force_permanent_on_battlefield(0, "Lorehold, the Historian");
        let skymage = s.force_permanent_on_battlefield(0, "Clinquant Skymage");
        only_pool(&mut s, "UCC");
        pin_top(&mut s, &["Lightning Bolt", "Gray Ogre"]);
        crate::support::play::cast_owned(&mut s, "Divination");
        crate::support::play::resolve_top(&mut s);
        assert!(s.take_action_by_type(answer));
        // Nothing is left for the miracle cost, so the Bolt stays in hand.
        settle(&mut s);
        assert_eq!(
            crate::support::inspect::counters_of(&s, skymage, CounterKind::PlusOnePlusOne),
            2
        );
        assert_eq!(crate::support::inspect::hand(&s, 0).len(), 2);
    }
}

/// Wizards rulings on Miracle: only a draw counts, and the cast ignores the
/// card type's timing.
#[test]
fn lorehold_miracle_ruling_needs_a_draw_and_casts_a_sorcery_mid_resolution() {
    use crate::support::{
        game::five_color_unfunded_setup,
        inspect::{hand, offered_cards},
        play::{cast_owned, resolve_top, select_card},
    };
    let mut looked =
        five_color_unfunded_setup(&["Lorehold, the Historian", "Stock Up", "Lightning Bolt"]);
    looked.force_permanent_on_battlefield(0, "Lorehold, the Historian");
    only_pool(&mut looked, "UCCCC");
    crate::support::game::pin_top(&mut looked, &["Lightning Bolt"]);
    cast_owned(&mut looked, "Stock Up");
    resolve_top(&mut looked);
    for _ in 0..2 {
        let offered = offered_cards(&looked);
        let card = offered
            .iter()
            .copied()
            .find(|&card| looked.game().state[card].name == "Lightning Bolt")
            .unwrap_or(offered[0]);
        select_card(&mut looked, card);
    }
    settle(&mut looked);
    assert_eq!(looked.action_space().kind, ActionSpaceKind::Priority);
    assert_eq!(hand(&looked, 0).len(), 2);
    assert!(looked.game().state.stack_objects.is_empty());

    let mut s = miracle_draw(&["Divination", "Gray Ogre"]);
    assert!(s.take_action_by_type(ActionType::PayCost));
    resolve_top(&mut s);
    let sorcery = offered_cards(&s)[0];
    select_card(&mut s, sorcery);
    assert_eq!(s.game().state.stack_objects.len(), 1);
}

/// Wizards ruling on Petrified Hamlet: a named card keeps its mana abilities
/// and loses its other activated abilities.
#[test]
fn petrified_hamlet_ruling_keeps_the_named_lands_mana_ability() {
    use crate::support::{
        game::{five_color_unfunded_setup, move_to_hand},
        play::{castable, choose_entry_value, offers_ability, play_land, resolve_top},
    };
    let mut s =
        five_color_unfunded_setup(&["Petrified Hamlet", "Fields of Strife", "Lightning Bolt"]);
    let fields = s.force_permanent_on_battlefield(0, "Fields of Strife");
    let bolt = move_to_hand(&mut s, "Lightning Bolt");
    play_land(&mut s, "Petrified Hamlet");
    s.set_player_mana_pool(0, "WRCC");
    assert!(offers_ability(&mut s, fields, 1));
    resolve_top(&mut s);
    choose_entry_value(&mut s, "Fields of Strife");
    assert!(!offers_ability(&mut s, fields, 1));
    // Only Fields can make {R}.
    s.set_player_mana_pool(0, "");
    assert!(castable(&mut s, bolt));
}

/// Wizards ruling on Daydream: Auras go to the graveyard, Equipment stays
/// behind unattached, and the creature returns as a new object.
#[test]
fn daydream_ruling_leaves_auras_and_equipment_behind() {
    use crate::support::inspect::permanent;
    use managym::state::game_object::AttachmentTarget;

    let mut s = composing(&["Daydream", "Gray Ogre", "Pacifism", "Swiftfoot Boots"]);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let ogre_card = card_of(&s, ogre);
    let [aura, boots] = ["Pacifism", "Swiftfoot Boots"].map(|name| {
        let id = s.force_permanent_on_battlefield(0, name);
        s.game_mut().state.permanents[id]
            .as_mut()
            .unwrap()
            .attached_to = Some(AttachmentTarget::Permanent(ogre_card));
        id
    });
    let aura_card = card_of(&s, aura);
    announce(&mut s, "Daydream", "W", &[Target::Permanent(ogre)]);
    settle(&mut s);
    assert_eq!(zone_of(&s, aura_card), Some(ZoneType::Graveyard));
    assert_eq!(permanent(&s, boots).attached_to, None);
    let returned = s.battlefield_permanents_named(0, "Gray Ogre");
    assert_eq!(returned.len(), 1);
    assert_ne!(card_of(&s, returned[0]), ogre_card);
}
