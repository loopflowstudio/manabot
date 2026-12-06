//! Every entered source creates a separately castable copy of its own inset.
use crate::cast_prepared_insets;
use crate::support::{
    game::{
        enter_battlefield, five_color_setup, inject_ability, move_from_library,
        response_priority_setup, Scenario,
    },
    inspect::{card_of, permanent, zone_of},
    play::{cast_card, castable, settle},
};
use managym::{
    agent::action::Action,
    flow::turn::StepKind,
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
    s.game()
        .effects_on(permanent)
        .any(|effect| effect.modification == Modification::Prepared)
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
    assert_eq!(object.kind(), ObjectKind::SpellCopy);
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
    assert_eq!(spell.cast_from, ZoneType::Exile);
    assert!(s
        .game()
        .state
        .turn
        .casts_before(PlayerId(1), spell.object)
        .is_some());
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
        crate::support::inspect::top_spell(&s).targets,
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
    let affected = s.game().affected_permanent(permanent).unwrap();
    s.game_mut().phase_out(None, PlayerId(0), [affected]);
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
fn emeritus_of_abundance_enters_prepared_and_reprepares_only_with_eight_lands() {
    use crate::support::{
        game::{clear_summoning_sickness, force_lands, plant_in_graveyard},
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
    settle(&mut many);
    assert!(is_prepared(&many, emeritus), "eight lands re-prepare it");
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
fn archaic_s_agony_converge_exiles_excess_damage_with_marked_damage_and_deathtouch() {
    use crate::support::{
        game::{five_color_unfunded_setup, pin_top},
        inspect::{can_cast, hand},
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
    let _ = (can_cast, hand);
}

#[test]
fn snarl_song_converge_creates_two_fractals_with_counters_and_gains_life() {
    use crate::support::{
        game::five_color_unfunded_setup,
        inspect::counters,
        play::cast_owned,
    };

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
    assert_eq!(zone_of(&one_color, bears_obj_one), Some(ZoneType::Battlefield));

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
                what: ObjectSelector::Target(TargetSpec::spell_matching(CardPredicate::creature())),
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
    let copy = batch.game().state.zones.zone_objects(ZoneType::Exile, PlayerId(0))[0];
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
                of: ObjectSelector::Target(TargetSpec::creature()),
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
    let copy = gained.game().state.zones.zone_objects(ZoneType::Exile, PlayerId(0))[0];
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
    let reanimate_copy = s.game().state.zones.zone_objects(ZoneType::Exile, PlayerId(0))[0];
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
    let copy = s.game().state.zones.zone_objects(ZoneType::Exile, PlayerId(0))[0];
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
    let copy = s.game().state.zones.zone_objects(ZoneType::Exile, PlayerId(0))[0];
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
    let copy = s.game().state.zones.zone_objects(ZoneType::Exile, PlayerId(0))[0];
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
    let copy = s.game().state.zones.zone_objects(ZoneType::Exile, PlayerId(0))[0];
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
