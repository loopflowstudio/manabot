//! Tests for cards filed in `src/znr.rs`, in card order.
use crate::support::game::{clear_summoning_sickness, five_color_setup, until_end_of_turn};
use crate::support::inspect::{hand, offered_targets};
use crate::support::play::{attack_with, cast, pass_until, resolve_top, settle};
use managym::agent::action::ActionSpaceKind;
use managym::agent::observation::Observation;
use managym::cards::content_pack::default_content_pack;
use managym::cards::tokens::{definition_tokens, name_value, TokenKind};
use managym::flow::turn::StepKind;
use managym::state::card::{Keyword, Keywords};
use managym::state::effect::Modification;
use managym::state::game_object::{PlayerId, Target};

/// Feed the Swarm targets only an opponent's creature or enchantment, and
/// its caster loses life equal to that permanent's mana value as it last
/// existed, or as it still is when it survives.
#[test]
fn feed_the_swarm_loses_life_equal_to_the_targets_mana_value() {
    use crate::support::{game::move_card, inspect::card_of, play::spend_colorless};
    use managym::state::zone::ZoneType;
    for (indestructible, removed) in [(false, false), (true, false), (false, true)] {
        let mut s = five_color_setup(&["Feed the Swarm", "Gray Ogre"]);
        let own = s.force_permanent_on_battlefield(0, "Gray Ogre");
        let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
        let land = s.force_permanent_on_battlefield(1, "Plains");
        if indestructible {
            until_end_of_turn(
                &mut s,
                ogre,
                Modification::AddKeywords(Keywords::of(&[Keyword::Indestructible])),
            );
        }
        cast(&mut s, "Feed the Swarm");
        let offered = offered_targets(&s);
        assert!(offered.contains(&Target::Permanent(ogre)));
        assert!(!offered.contains(&Target::Permanent(own)));
        assert!(!offered.contains(&Target::Permanent(land)));
        assert!(s.choose_target(Target::Permanent(ogre)));
        spend_colorless(&mut s);
        if removed {
            let card = card_of(&s, ogre);
            move_card(&mut s, card, ZoneType::Graveyard);
        }
        settle(&mut s);
        assert_eq!(s.game().state.permanents[ogre].is_some(), indestructible);
        s.assert_life(0, if removed { 20 } else { 17 });
    }
}

#[test]
fn feed_the_swarm_reads_the_battlefield_copied_cost_and_treats_x_as_zero() {
    use crate::support::{
        inspect::{permanent_named, permanent_of},
        play::{cast_clone_as, choose_mode, spend_colorless, target_opponent},
    };
    for copied in [false, true] {
        let mut s = five_color_setup(&[
            "Feed the Swarm",
            "Harmless Offering",
            "Clone",
            "Wildwood Scourge",
            "Gray Ogre",
        ]);
        let target = if copied {
            let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
            let clone = cast_clone_as(&mut s, ogre);
            permanent_of(&s, clone).unwrap()
        } else {
            cast(&mut s, "Wildwood Scourge");
            choose_mode(&mut s, 4);
            settle(&mut s);
            permanent_named(&s, "Wildwood Scourge")
        };
        cast(&mut s, "Harmless Offering");
        target_opponent(&mut s);
        assert!(s.choose_target(Target::Permanent(target)));
        spend_colorless(&mut s);
        settle(&mut s);
        cast(&mut s, "Feed the Swarm");
        assert!(s.choose_target(Target::Permanent(target)));
        spend_colorless(&mut s);
        settle(&mut s);
        assert!(s.game().state.permanents[target].is_none());
        s.assert_life(0, if copied { 17 } else { 19 });
    }
}

#[test]
fn blight_priest_drains_once_per_reaver_hit() {
    let priest = "Marauding Blight-Priest";
    let pack = default_content_pack();
    let definition = pack
        .definition(pack.definition_id(priest).unwrap())
        .unwrap();
    let tokens = definition_tokens(definition, pack).unwrap();
    assert!(tokens.contains(&(
        TokenKind::Variant,
        name_value("TriggerCondition::GainsLife")
    )));

    let mut s = five_color_setup(&[priest, "Drogskol Reaver"]);
    s.force_permanent_on_battlefield(0, priest);
    let reaver = s.force_permanent_on_battlefield(0, "Drogskol Reaver");
    clear_summoning_sickness(&mut s, reaver);
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    let opening = hand(&s, 0).len();
    attack_with(&mut s, reaver);
    for (hit, attacker, defender) in [(1, 23, 16), (2, 26, 12)] {
        pass_until(&mut s, ActionSpaceKind::OrderTriggers);
        assert_eq!(s.current_step(), StepKind::CombatDamage);
        pass_until(&mut s, ActionSpaceKind::Priority);
        let expected_step = if hit == 1 {
            StepKind::FirstStrikeCombatDamage
        } else {
            StepKind::CombatDamage
        };
        for seat in 0..2 {
            let obs = Observation::for_player(s.game(), PlayerId(seat));
            assert_eq!(obs.turn.step, expected_step);
            assert_eq!(obs.stack_objects.len(), 2);
            assert!(obs.stack_objects.iter().any(|object| object.description.as_deref() == Some("Marauding Blight-Priest — Whenever you gain life: each opponent loses 1 life")));
        }
        assert_eq!((s.life(0), s.life(1)), (attacker, defender + 1));
        resolve_top(&mut s);
        resolve_top(&mut s);
        assert!(s.game().state.stack_objects.is_empty());
        assert_eq!((s.life(0), s.life(1)), (attacker, defender));
        assert_eq!(hand(&s, 0).len(), opening + hit);
    }
}

#[test]
fn blight_priest_drains_once_for_an_amount_of_life_gained() {
    use crate::support::play::play_and_settle;
    let mut s = five_color_setup(&[
        "Marauding Blight-Priest",
        "Dazzling Angel",
        "Gray Ogre",
        "Fumigate",
    ]);
    let priest = s.force_permanent_on_battlefield(0, "Marauding Blight-Priest");
    until_end_of_turn(
        &mut s,
        priest,
        Modification::AddKeywords(Keywords::of(&[Keyword::Indestructible])),
    );
    s.force_permanent_on_battlefield(0, "Dazzling Angel");
    play_and_settle(&mut s, "Gray Ogre");
    s.assert_life(0, 21);
    s.assert_life(1, 19);
    for _ in 0..2 {
        s.force_permanent_on_battlefield(1, "Gray Ogre");
    }
    play_and_settle(&mut s, "Fumigate");
    s.assert_life(0, 25);
    s.assert_life(1, 18);
}

#[test]
fn blight_priest_counts_lifelink_sources_not_damage_recipients() {
    for split_damage in [false, true] {
        let s = crate::lifelink_combat(&["Marauding Blight-Priest"], split_damage);
        s.assert_life(0, 22);
        s.assert_life(1, if split_damage { 18 } else { 16 });
    }
}

#[test]
fn printed_creature_highborn_vampire() {
    crate::printed_creature_combat("Highborn Vampire", 4, 3, &[]);
}

#[test]
fn foundations_spell_broken_wings() {
    use managym::state::zone::ZoneType;
    crate::check_targeted_removal(
        "Broken Wings",
        "Serra Angel",
        "Gray Ogre",
        ZoneType::Graveyard,
    );
}

#[test]
fn foundations_5d_crawling_barrens() {
    use crate::support::game::five_color_setup;
    use crate::support::inspect::counters;
    use crate::support::play::{activate, choose_mode, pass_until, settle};
    use managym::agent::action::ActionSpaceKind;
    use managym::flow::turn::StepKind;

    let mut s = five_color_setup(&["Crawling Barrens"]);
    let id = s.force_permanent_on_battlefield(0, "Crawling Barrens");
    s.set_player_mana_pool(0, "4");
    activate(&mut s, id, 0);
    pass_until(&mut s, ActionSpaceKind::Modal);
    assert_eq!(counters(&s, id), 2);
    assert!(crate::support::inspect::mode_labels(&s)[0].contains("becomes a creature"));
    let mut decline = s.clone();
    choose_mode(&mut decline, 1);
    settle(&mut decline);
    assert!(!decline.game().characteristics(id).is_creature());
    choose_mode(&mut s, 0);
    settle(&mut s);
    let face = s.game().characteristics(id);
    assert!(face.is_creature() && face.has_subtype("Elemental"));
    assert_eq!(face.pt(), (2, 2));
    s.advance_to_active_step(1, StepKind::Main);
    assert!(!s.game().characteristics(id).is_creature());
    assert_eq!(counters(&s, id), 2);
}

#[test]
fn foundations_5f_spitfire_lagac() {
    use crate::support::inspect::library_card;
    use crate::support::play::{enter_and_settle, move_and_settle};
    use managym::state::zone::ZoneType;
    let mut s = five_color_setup(&["Spitfire Lagac"]);
    s.force_permanent_on_battlefield(0, "Spitfire Lagac");
    enter_and_settle(&mut s, "Forest");
    assert_eq!((s.life(0), s.life(1)), (20, 19));
    let theirs = library_card(&s, 1, "Forest");
    move_and_settle(&mut s, theirs, ZoneType::Battlefield);
    assert_eq!((s.life(0), s.life(1)), (20, 19));
}

#[test]
fn kicked_nullpriest_returns_only_creatures() {
    super::check_kicked_return("Nullpriest of Oblivion", "4BB", "Gray Ogre", "Sol Ring");
}

/// The counters stay; the animation is optional and lasts the turn, and a
/// Barrens that entered this turn can't attack (CR 302.6).
#[test]
fn crawling_barrens_keeps_its_counters_and_animates_only_when_chosen() {
    use crate::support::{
        game::response_priority_setup,
        inspect::{counters, permanent_of},
        play::{activate, choose_mode, enter_and_settle, pass_until, settle, spend_colorless},
    };
    use managym::{agent::action::ActionSpaceKind, flow::turn::StepKind};
    let mut s = response_priority_setup(&["Crawling Barrens"]);
    let object = enter_and_settle(&mut s, "Crawling Barrens");
    let barrens = permanent_of(&s, object).unwrap();
    assert!(crate::support::cards::offers_tap_for_mana(&mut s, barrens));
    activate(&mut s, barrens, 0);
    spend_colorless(&mut s);
    pass_until(&mut s, ActionSpaceKind::Modal);
    choose_mode(&mut s, 1);
    settle(&mut s);
    assert_eq!(counters(&s, barrens), 2);
    assert!(!s.game().characteristics(barrens).is_creature());

    activate(&mut s, barrens, 0);
    spend_colorless(&mut s);
    pass_until(&mut s, ActionSpaceKind::Modal);
    choose_mode(&mut s, 0);
    settle(&mut s);
    let view = s.game().characteristics(barrens);
    assert!(view.is_creature() && view.is_land() && view.has_subtype("Elemental"));
    assert_eq!(view.pt(), (4, 4));
    assert!(!crate::support::cards::offers_tap_for_mana(&mut s, barrens));
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    assert_ne!(s.action_space().kind, ActionSpaceKind::DeclareAttacker);

    s.advance_to_active_step(1, StepKind::Upkeep);
    assert!(!s.game().characteristics(barrens).is_creature());
    assert_eq!(counters(&s, barrens), 4);
    s.advance_to_active_step(0, StepKind::Main);
    s.set_player_mana_pool(0, "4");
    activate(&mut s, barrens, 0);
    pass_until(&mut s, ActionSpaceKind::Modal);
    choose_mode(&mut s, 0);
    settle(&mut s);
    assert_eq!(s.game().characteristics(barrens).pt(), (6, 6));
}

#[test]
fn crawling_barrens_places_counters_before_animation_and_can_activate_again() {
    use crate::support::{
        game::response_priority_setup,
        inspect::{counters, permanent_named},
        play::{activate, choose_mode},
    };
    let mut s = response_priority_setup(&["Crawling Barrens", "Wildwood Scourge"]);
    let barrens = s.force_permanent_on_battlefield(0, "Crawling Barrens");
    cast(&mut s, "Wildwood Scourge");
    choose_mode(&mut s, 1);
    settle(&mut s);
    let hydra = permanent_named(&s, "Wildwood Scourge");
    for (mode, barrens_counters, hydra_counters) in [(0, 2, 1), (1, 4, 2)] {
        activate(&mut s, barrens, 0);
        pass_until(&mut s, ActionSpaceKind::Modal);
        choose_mode(&mut s, mode);
        settle(&mut s);
        assert_eq!(counters(&s, barrens), barrens_counters);
        assert_eq!(counters(&s, hydra), hydra_counters);
        assert_eq!(
            s.game().characteristics(barrens).pt(),
            (barrens_counters, barrens_counters)
        );
    }
}

#[test]
fn gnarlid_colony_kicker_counters_and_trample() {
    use crate::support::game::{five_color_setup, set_counters};
    use crate::support::inspect::{counters, keywords, permanent_of};
    use crate::support::play::{cast_card, choose, settle, spend_colorless};
    use managym::agent::action::Action;
    use managym::state::card::Keyword;
    use managym::state::permanent::CounterKind;

    for kicked in [false, true] {
        let mut s = five_color_setup(&["Gnarlid Colony", "Gray Ogre", "Hill Giant"]);
        let bare = s.force_permanent_on_battlefield(0, "Gray Ogre");
        let countered = s.force_permanent_on_battlefield(0, "Hill Giant");
        set_counters(&mut s, countered, CounterKind::PlusOnePlusOne, 1);

        let card = crate::support::game::move_to_hand(&mut s, "Gnarlid Colony");
        cast_card(&mut s, card);
        if kicked {
            choose(&mut s, |action| matches!(action, Action::PayCost { .. }));
        } else {
            choose(&mut s, |action| matches!(action, Action::Decline { .. }));
        }
        spend_colorless(&mut s);
        settle(&mut s);

        let colony = permanent_of(&s, card).unwrap();
        assert_eq!(counters(&s, colony), if kicked { 2 } else { 0 });
        assert_eq!(keywords(&s, colony).has(Keyword::Trample), kicked);
        assert!(keywords(&s, countered).has(Keyword::Trample));
        assert!(!keywords(&s, bare).has(Keyword::Trample));
    }
}

#[test]
fn felidar_retreat_landfall_creates_cat_beast_or_counters_and_vigilance() {
    use crate::support::{
        inspect::{counters, keywords, library_card},
        play::{choose_mode, move_and_settle},
    };
    use managym::state::{mana::Color, zone::ZoneType};

    let mut s = five_color_setup(&["Felidar Retreat"]);
    s.force_permanent_on_battlefield(0, "Felidar Retreat");
    let first_land = library_card(&s, 0, "Plains");
    crate::support::game::move_card(&mut s, first_land, ZoneType::Battlefield);
    pass_until(&mut s, ActionSpaceKind::Modal);
    choose_mode(&mut s, 0);
    settle(&mut s);
    let tokens = s.battlefield_permanents_named(0, "Cat Beast Token");
    assert_eq!(tokens.len(), 1);
    let token = tokens[0];
    let view = s.game().characteristics(token);
    assert_eq!(view.pt(), (2, 2));
    assert!(view.has_subtype("Cat") && view.has_subtype("Beast"));
    assert!(view.colors.contains(&Color::White));
    let second_land = library_card(&s, 0, "Plains");
    crate::support::game::move_card(&mut s, second_land, ZoneType::Battlefield);
    pass_until(&mut s, ActionSpaceKind::Modal);
    choose_mode(&mut s, 1);
    settle(&mut s);
    assert_eq!(counters(&s, token), 1);
    assert!(keywords(&s, token).has(Keyword::Vigilance));

    // Opponent's land does not trigger.
    let their_land = library_card(&s, 1, "Plains");
    move_and_settle(&mut s, their_land, ZoneType::Battlefield);
    assert_eq!(counters(&s, token), 1);
}

#[test]
fn felidar_retreat_grants_vigilance_without_counters_but_not_to_a_late_creature() {
    use crate::support::{
        game::move_card,
        inspect::{card_of, counters, keywords, library_card},
        play::choose_mode,
    };
    use managym::state::{
        card::ReplacementEffect, permanent::CounterKind, predicate::CardPredicate, zone::ZoneType,
    };
    let mut s = five_color_setup(&["Felidar Retreat", "Sol Ring", "Gray Ogre", "Hill Giant"]);
    s.force_permanent_on_battlefield(0, "Felidar Retreat");
    let source = s.force_permanent_on_battlefield(0, "Sol Ring");
    let source = card_of(&s, source);
    s.game_mut().state[source]
        .replacement_effects
        .push(ReplacementEffect::ModifyCounters {
            effects_only: true,
            kind: Some(CounterKind::PlusOnePlusOne),
            predicate: CardPredicate {
                named: Some("Gray Ogre".into()),
                ..CardPredicate::creature()
            },
            multiplier: 0,
            additional: 0,
            who: managym::state::ability::Actor::AnyPlayer,
        });
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let land = library_card(&s, 0, "Plains");
    move_card(&mut s, land, ZoneType::Battlefield);
    pass_until(&mut s, ActionSpaceKind::Modal);
    choose_mode(&mut s, 1);
    settle(&mut s);
    let late = s.force_permanent_on_battlefield(0, "Hill Giant");
    assert_eq!(counters(&s, ogre), 0);
    assert!(keywords(&s, ogre).has(Keyword::Vigilance));
    assert_eq!(counters(&s, late), 0);
    assert!(!keywords(&s, late).has(Keyword::Vigilance));
}

#[test]
fn cr_707_9d_glasspool_mimic_keeps_changeling() {
    use crate::support::{
        game::five_color_setup,
        inspect::{offered_targets, permanent_of},
        play::{cast, resolve_top, settle, spend_colorless},
    };
    use managym::state::subtype::CreatureTypes;

    let mut s = five_color_setup(&["Chameleon Colossus", "Glasspool Mimic"]);
    let colossus = s.force_permanent_on_battlefield(0, "Chameleon Colossus");
    let opposing = s.force_permanent_on_battlefield(1, "Chameleon Colossus");
    let mimic = cast(&mut s, "Glasspool Mimic");
    spend_colorless(&mut s);
    resolve_top(&mut s);
    assert!(offered_targets(&s).contains(&Target::Permanent(colossus)));
    assert!(!offered_targets(&s).contains(&Target::Permanent(opposing)));
    assert!(s.choose_target(Target::Permanent(colossus)));
    settle(&mut s);
    let copy = permanent_of(&s, mimic).unwrap();
    let view = s.game().characteristics(copy);
    assert!(view.keywords.has(Keyword::Changeling));
    assert!(view.subtypes.iter().any(|name| name == "Rogue"));
    assert_eq!(view.creature_types, CreatureTypes::All);
}

/// Glasspool Mimic put onto the battlefield from hand, not cast, still
/// chooses its copy as it enters (CR 614.12). Howlpack Piper stands in for
/// Aether Vial.
#[test]
fn glasspool_mimic_put_onto_the_battlefield_enters_as_a_copy() {
    use crate::support::{
        game::{clear_summoning_sickness, five_color_setup, force_new_card_in_hand},
        inspect::permanent_of,
        play::{activate, pass_until, select_card, settle, spend_colorless},
    };
    use managym::agent::action::ActionSpaceKind;

    let mut s = five_color_setup(&["Howlpack Piper", "Glasspool Mimic", "Runeclaw Bear"]);
    let piper = s.force_permanent_on_battlefield(0, "Howlpack Piper");
    clear_summoning_sickness(&mut s, piper);
    let bear = s.force_permanent_on_battlefield(0, "Runeclaw Bear");
    let mimic = force_new_card_in_hand(&mut s, 0, "Glasspool Mimic");
    activate(&mut s, piper, 0);
    spend_colorless(&mut s);
    pass_until(&mut s, ActionSpaceKind::LookAndSelect);
    select_card(&mut s, mimic);
    pass_until(&mut s, ActionSpaceKind::ChooseTarget);
    assert!(s.choose_target(Target::Permanent(bear)));
    settle(&mut s);
    let copy = permanent_of(&s, mimic).expect("entered");
    assert_eq!(&*s.game().characteristics(copy).name, "Runeclaw Bear");
    assert_eq!(s.battlefield_permanents_named(0, "Runeclaw Bear").len(), 2);
}

// Release notes: fdn/kicker #3–5 (CR 702.33d, 707.10)
#[test]
fn gnarlid_colony_copies_its_kicker_on_the_stack_but_not_on_the_battlefield() {
    use crate::support::{
        game::{five_color_setup, move_to_hand},
        inspect::{counters, now, permanent_of, top_spell},
        play::{cast_card, cast_clone_as, choose, resolve_top, settle, spend_colorless},
    };
    use managym::{
        agent::action::Action,
        state::{
            ability::{CopyTargets, Effect, ObjectSelector, TargetSpec},
            game_object::Target,
            zone::ZoneType,
        },
    };
    let mut s = five_color_setup(&["Gnarlid Colony", "Clone", "Counterspell"]);
    let uncast = move_to_hand(&mut s, "Gnarlid Colony");
    let uncast = crate::support::game::move_card(&mut s, uncast, ZoneType::Battlefield);
    assert_eq!(counters(&s, permanent_of(&s, uncast).unwrap()), 0);

    let colony = move_to_hand(&mut s, "Gnarlid Colony");
    let copy = move_to_hand(&mut s, "Counterspell");
    s.game_mut().state[copy].spell_effects = vec![Effect::CopySpell {
        what: ObjectSelector::Target(TargetSpec::spell()),
        exceptions: vec![],
        targets: CopyTargets::MayChooseNew,
    }];
    cast_card(&mut s, colony);
    choose(&mut s, |a| matches!(a, Action::PayCost { .. }));
    spend_colorless(&mut s);
    cast_card(&mut s, copy);
    assert!(s.choose_target(Target::StackSpell(now(&s, colony))));
    resolve_top(&mut s);
    assert!(top_spell(&s).kicked);
    resolve_top(&mut s);
    let copy = s
        .battlefield_permanents_named(0, "Gnarlid Colony")
        .into_iter()
        .find(|&id| counters(&s, id) == 2)
        .expect("kicked spell copy resolved first");
    assert_eq!(
        s.game().state[crate::support::inspect::card_of(&s, copy)].kind(),
        managym::state::game_object::ObjectKind::Token
    );
    settle(&mut s);
    let original = permanent_of(&s, colony).unwrap();
    assert_eq!(counters(&s, original), 2);
    let clone = cast_clone_as(&mut s, original);
    assert_eq!(counters(&s, permanent_of(&s, clone).unwrap()), 0);
}

#[test]
fn glasspool_mana_value_tracks_the_face_in_use() {
    use crate::support::{
        game::{move_card, move_to_hand},
        inspect::{current_object, permanent_of},
        play::{cast_card, choose, spend_colorless},
    };
    use managym::{
        agent::action::Action,
        state::{card::SpellProfile, zone::ZoneType},
    };

    let mut s = five_color_setup(&["Glasspool Mimic"]);
    let card = move_to_hand(&mut s, "Glasspool Mimic");
    s.game_mut().scenario_refresh_priority().unwrap();
    let value = |s: &crate::support::game::Scenario| current_object(s, card).mana_value_with_x(0);
    assert_eq!(value(&s), 3);

    let mut front = s.clone();
    cast_card(&mut front, card);
    spend_colorless(&mut front);
    assert_eq!(value(&front), 3);
    settle(&mut front);
    assert_eq!(value(&front), 3);

    choose(
        &mut s,
        |a| matches!(a, Action::PlayLand { object, profile: SpellProfile::BackFace, .. } if *object == card),
    );
    assert!(permanent_of(&s, card).is_some());
    assert_eq!(current_object(&s, card).name, "Glasspool Shore");
    assert_eq!(value(&s), 0);

    for zone in [
        ZoneType::Hand,
        ZoneType::Graveyard,
        ZoneType::Exile,
        ZoneType::Library,
    ] {
        let mut returned = s.clone();
        move_card(&mut returned, card, zone);
        assert_eq!(
            current_object(&returned, card).name,
            "Glasspool Mimic",
            "{zone:?}"
        );
        assert_eq!(value(&returned), 3, "{zone:?}");
    }
}

#[test]
fn glasspool_chosen_name_matches_only_the_face_cast_or_played() {
    use crate::support::{
        game::{inject_ability, move_to_hand},
        inspect::card_of,
        play::{cast_card, choose, choose_entry_value, spend_colorless},
    };
    use managym::{
        agent::action::Action,
        state::{
            ability::{Ability, Actor, Effect, TriggerCondition},
            card::SpellProfile,
            predicate::{CardPredicate, SourceRelation},
        },
    };

    let mut s = five_color_setup(&["Sorcerous Spyglass", "Glasspool Mimic"]);
    cast(&mut s, "Sorcerous Spyglass");
    spend_colorless(&mut s);
    resolve_top(&mut s);
    for (name, choose_land) in [("Glasspool Mimic", false), ("Glasspool Shore", true)] {
        let mut s = s.clone();
        choose_entry_value(&mut s, name);
        let spyglass = s.battlefield_permanents_named(0, "Sorcerous Spyglass")[0];
        let source = card_of(&s, spyglass);
        let named = CardPredicate {
            source_relation: Some(SourceRelation::ChosenName),
            ..Default::default()
        };
        // Use the Spyglass's real name choice with both event predicates.
        // Their different life gains identify which face matched.
        for (condition, amount) in [
            (TriggerCondition::casts(Actor::You, named.clone()), 1),
            (
                TriggerCondition::PlaysLand {
                    who: Actor::You,
                    predicate: named,
                },
                2,
            ),
        ] {
            inject_ability(
                &mut s,
                source,
                Ability::Triggered {
                    condition,
                    intervening_if: None,
                    program: vec![Effect::gain_life(amount)].into(),
                },
            );
        }
        let spell = move_to_hand(&mut s, "Glasspool Mimic");
        let land = move_to_hand(&mut s, "Glasspool Mimic");
        cast_card(&mut s, spell);
        spend_colorless(&mut s);
        settle(&mut s);
        assert_eq!(s.life(0), if choose_land { 20 } else { 21 });
        s.game_mut().scenario_refresh_priority().unwrap();
        choose(
            &mut s,
            |a| matches!(a, Action::PlayLand { object, profile: SpellProfile::BackFace, .. } if *object == land),
        );
        settle(&mut s);
        assert_eq!(s.life(0), if choose_land { 22 } else { 21 });
    }
}

#[test]
fn glasspool_mimics_added_types_are_copiable() {
    use crate::support::{
        inspect::permanent_of,
        play::{cast_clone_as, spend_colorless},
    };

    let mut s = five_color_setup(&["Glasspool Mimic", "Hill Giant", "Clone"]);
    let giant = s.force_permanent_on_battlefield(0, "Hill Giant");
    let object = cast(&mut s, "Glasspool Mimic");
    spend_colorless(&mut s);
    resolve_top(&mut s);
    assert!(s.choose_target(Target::Permanent(giant)));
    settle(&mut s);
    let mimic = permanent_of(&s, object).unwrap();
    let clone = cast_clone_as(&mut s, mimic);
    let clone = permanent_of(&s, clone).unwrap();

    for id in [mimic, clone] {
        let view = s.game().characteristics(id);
        assert_eq!(view.name, "Hill Giant");
        assert!(view.has_subtype("Giant"));
        assert!(view.has_subtype("Rogue"));
        assert!(view.has_subtype("Shapeshifter"));
    }
}
