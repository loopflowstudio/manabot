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

    s.pass_priority();
    let counter = move_from_library(&mut s, 1, "Counterspell", ZoneType::Hand);
    cast_card(&mut s, counter);
    assert!(s.choose_target(Target::StackSpell(ogre)));
    resolve_top(&mut s);
    assert_eq!(zone_of(&s, ogre), Some(ZoneType::Graveyard));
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
    let counter = move_from_library(&mut s, 1, "Counterspell", ZoneType::Hand);
    let first = cast(&mut s, "Gray Ogre");
    s.pass_priority();
    cast_card(&mut s, counter);
    assert!(s.choose_target(Target::StackSpell(first)));
    settle(&mut s);
    assert_eq!(zone_of(&s, first), Some(ZoneType::Graveyard));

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

    s.pass_priority();
    let counter = move_from_library(&mut s, 1, "Counterspell", ZoneType::Hand);
    cast_card(&mut s, counter);
    assert!(s.choose_target(Target::StackSpell(third)));
    settle(&mut s);
    assert_eq!(zone_of(&s, third), Some(ZoneType::Graveyard));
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
