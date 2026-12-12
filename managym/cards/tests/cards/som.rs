//! Tests for cards first printed in Scars of Mirrodin.
use crate::support::{
    game::{five_color_setup, force_new_card_in_hand},
    play::{cast, cast_card, choose_mode, settle},
};
use managym::flow::turn::StepKind;

#[test]
fn exsanguinate_gains_the_life_actually_lost() {
    for (life, protected, x, lost) in [
        (20, false, 3, 3),
        (20, true, 3, 0),
        (20, false, 0, 0),
        (2, false, 3, 3),
    ] {
        let mut s = five_color_setup(&["Exsanguinate", "Teferi's Protection"]);
        s.game_mut().state.players[0].life = life;
        if protected {
            cast(&mut s, "Teferi's Protection");
            settle(&mut s);
        }
        s.advance_to_active_step(1, StepKind::Main);
        s.set_player_mana_pool(1, "3BB");
        let spell = force_new_card_in_hand(&mut s, 1, "Exsanguinate");
        cast_card(&mut s, spell);
        choose_mode(&mut s, x);
        settle(&mut s);
        s.assert_life(0, life - lost);
        s.assert_life(1, 20 + lost);
    }
}

#[test]
fn steel_hellkite_spends_its_own_activation_and_destroys_exact_mana_value() {
    use crate::support::{
        game::clear_summoning_sickness,
        play::{activate, attack_with, pass_until},
    };
    use managym::{
        agent::{action::ActionSpaceKind, observation::Observation},
        state::game_object::PlayerId,
    };
    let mut s = five_color_setup(&["Steel Hellkite", "Hill Giant"]);
    let hit = s.force_permanent_on_battlefield(0, "Steel Hellkite");
    let other = s.force_permanent_on_battlefield(0, "Steel Hellkite");
    assert_ne!(hit, other);
    clear_summoning_sickness(&mut s, hit);
    pass_until(&mut s, ActionSpaceKind::DeclareAttacker);
    attack_with(&mut s, hit);
    s.advance_to_active_step(0, StepKind::PostcombatMain);
    s.assert_life(1, 15);
    let land = s.force_permanent_on_battlefield(1, "Forest");
    let giant = s.force_permanent_on_battlefield(1, "Hill Giant");
    let own = s
        .game_mut()
        .create_token("token.food", PlayerId(0))
        .unwrap();
    let target = s
        .game_mut()
        .create_token("token.food", PlayerId(1))
        .unwrap();
    s.set_player_mana_pool(0, "2");
    let saved = s.game().clone();
    for source in [other, hit] {
        *s.game_mut() = saved.clone();
        activate(&mut s, source, 1);
        choose_mode(&mut s, 0);
        let view = Observation::for_player(s.game(), PlayerId(0));
        for (id, used) in [
            (source, true),
            (if source == hit { other } else { hit }, false),
        ] {
            let object = s.game().state.permanents[id].as_ref().unwrap();
            let row = view
                .agent_permanents
                .iter()
                .find(|row| row.id == object.id.0 as i32)
                .unwrap();
            assert_eq!(row.used_abilities.contains(&1), used);
        }
        settle(&mut s);
        assert_eq!(s.game().state.permanents[target].is_none(), source == hit);
        for kept in [own, land, giant] {
            assert!(s.game().state.permanents[kept].is_some());
        }
    }
    *s.game_mut() = saved.clone();
    s.set_player_mana_pool(0, "4");
    activate(&mut s, hit, 1);
    choose_mode(&mut s, 4);
    settle(&mut s);
    assert!(s.game().state.permanents[giant].is_none());
    assert!(s.game().state.permanents[target].is_some());

    *s.game_mut() = saved;
    activate(&mut s, hit, 1);
    choose_mode(&mut s, 0);
    settle(&mut s);
    s.advance_to_active_step(1, StepKind::Main);
    let view = Observation::for_player(s.game(), PlayerId(0));
    assert!(view
        .agent_permanents
        .iter()
        .all(|p| p.used_abilities.is_empty() && p.combat_damage_to_players.is_empty()));
    s.pass_priority();
    s.set_player_mana_pool(0, "1");
    activate(&mut s, hit, 1);
    choose_mode(&mut s, 0);
    let fresh = s
        .game_mut()
        .create_token("token.food", PlayerId(1))
        .unwrap();
    settle(&mut s);
    assert!(s.game().state.permanents[fresh].is_some());
}

#[test]
fn steel_hellkite_offers_only_payable_x_values() {
    use crate::support::{game::five_color_unfunded_setup, play::activate};
    use managym::agent::action::Action;

    for with_mountain in [false, true] {
        let mut s = five_color_unfunded_setup(&["Steel Hellkite"]);
        let source = s.force_permanent_on_battlefield(0, "Steel Hellkite");
        let mountain = with_mountain.then(|| s.force_permanent_on_battlefield(0, "Mountain"));
        activate(&mut s, source, 1);
        let offered: Vec<_> = s
            .action_space()
            .actions
            .iter()
            .map(|action| match action {
                Action::ChooseMode { mode, .. } => *mode,
                _ => panic!("expected an X announcement"),
            })
            .collect();
        assert_eq!(offered, if with_mountain { vec![0, 1] } else { vec![0] });
        let decision = s.game().clone();
        for x in offered {
            *s.game_mut() = decision.clone();
            choose_mode(&mut s, x);
            settle(&mut s);
            let hellkite = s.game().state.permanents[source].as_ref().unwrap();
            assert!(!hellkite.tapped);
            if let Some(land) = mountain {
                assert_eq!(
                    s.game().state.permanents[land].as_ref().unwrap().tapped,
                    x == 1
                );
            }
        }
    }
}

/// Painful Quandary's trigger is the casting opponent's choice: discard a
/// card or lose 5 life, restored from one pending choice. With an empty hand
/// only the life loss remains.
#[test]
fn painful_quandary_makes_the_caster_discard_or_lose_five_life() {
    use crate::support::{
        game::move_card,
        inspect::{hand, now, zone_of},
        play::select_card,
    };
    use managym::{
        agent::action::ActionSpaceKind,
        state::{
            game_object::{PlayerId, Target},
            player::ManaPayment,
            zone::ZoneType,
        },
    };
    let mut s = five_color_setup(&["Painful Quandary", "Lightning Bolt", "Gray Ogre"]);
    s.game_mut().mana_payment = [ManaPayment::Auto; 2];
    s.force_permanent_on_battlefield(0, "Painful Quandary");
    s.advance_to_active_step(1, StepKind::Main);
    s.set_player_mana_pool(1, "RRR");
    s.game_mut().scenario_clear_hand(PlayerId(1));
    let ogre = force_new_card_in_hand(&mut s, 1, "Gray Ogre");
    let bolt = force_new_card_in_hand(&mut s, 1, "Lightning Bolt");
    cast_card(&mut s, bolt);
    assert!(s.choose_target(Target::Player(PlayerId(0))));
    while s.action_space().kind == ActionSpaceKind::Priority {
        s.pass_priority();
    }
    assert_eq!(s.action_space().player, Some(PlayerId(1)));
    assert_eq!(s.life(0), 20, "Bolt has not resolved");
    assert_eq!(s.game().state.stack_objects.len(), 2);
    assert_eq!(
        s.game().state.stack_objects[0].as_target(),
        Target::StackSpell(now(&s, bolt))
    );
    let choice = s.game().clone();
    select_card(&mut s, ogre);
    settle(&mut s);
    s.assert_life(1, 20);
    assert!(hand(&s, 1).is_empty());
    assert_eq!(zone_of(&s, now(&s, ogre)), Some(ZoneType::Graveyard));
    *s.game_mut() = choice;
    settle(&mut s);
    s.assert_life(1, 15);
    assert_eq!(hand(&s, 1), vec![ogre]);
    // Empty-handed, the caster just loses 5 life.
    let bolt = force_new_card_in_hand(&mut s, 1, "Lightning Bolt");
    s.set_player_mana_pool(1, "R");
    move_card(&mut s, ogre, ZoneType::Graveyard);
    cast_card(&mut s, bolt);
    assert!(s.choose_target(Target::Player(PlayerId(0))));
    settle(&mut s);
    s.assert_life(1, 10);
}

/// A trigger reading "that spell's mana value" after its spell is countered
/// reads the spell as it last existed on the stack (CR 608.2h), its
/// announced X included: X = 3 Exsanguinate has mana value 5. Both seats see
/// the departed spell on the pending trigger.
#[test]
fn a_countered_x_spell_keeps_its_stack_mana_value_for_its_cast_trigger() {
    use crate::support::game::inject_ability;
    use crate::support::inspect::{card_of, stack_spell_card};
    use managym::{
        agent::observation::Observation,
        state::{
            ability::{
                Ability, Actor, Aggregate, CompareOp, Condition, Effect, EffectValue,
                ObjectProperty, ObjectSelector, PlayerSelector, TriggerCondition,
            },
            game_object::{PlayerId, Target},
            player::ManaPayment,
            predicate::CardPredicate,
        },
    };
    let mut s = five_color_setup(&["Exsanguinate", "Counterspell", "Gray Ogre"]);
    s.game_mut().mana_payment = [ManaPayment::Auto; 2];
    let watcher = s.force_permanent_on_battlefield(1, "Gray Ogre");
    let watcher = card_of(&s, watcher);
    let mana_value = EffectValue::Property {
        of: Box::new(ObjectSelector::Triggering),
        property: ObjectProperty::ManaValue,
        aggregate: Aggregate::Sum,
    };
    inject_ability(
        &mut s,
        watcher,
        Ability::Triggered {
            condition: TriggerCondition::casts(Actor::Opponent, CardPredicate::default()),
            intervening_if: Some(Condition::compare(mana_value.clone(), CompareOp::Eq, 5)),
            program: vec![Effect::LoseLife {
                player: PlayerSelector::TriggeringPlayer,
                amount: mana_value,
            }]
            .into(),
        },
    );
    let spell = force_new_card_in_hand(&mut s, 0, "Exsanguinate");
    cast_card(&mut s, spell);
    choose_mode(&mut s, 3);
    let spell = stack_spell_card(&s, "Exsanguinate");
    assert_eq!(s.game().state.stack_objects.len(), 2);
    s.pass_priority();
    let counter = force_new_card_in_hand(&mut s, 1, "Counterspell");
    cast_card(&mut s, counter);
    assert!(s.choose_target(Target::StackSpell(spell)));
    s.pass_priority();
    s.pass_priority();
    assert_eq!(s.game().state.stack_objects.len(), 1, "the trigger waits");
    let projected = [PlayerId(0), PlayerId(1)].map(|viewer| {
        Observation::for_player(s.game(), viewer)
            .continuation
            .into_iter()
            .find(|frame| frame.kind == 3)
            .expect("the cast trigger")
            .effect_execution
    });
    assert!(!projected[0].is_empty());
    assert_eq!(projected[0], projected[1], "public last known spell");
    let text = s
        .game()
        .decision_context(PlayerId(0))
        .unwrap()
        .pending
        .join(" ");
    assert!(
        text.contains("Last known spell Exsanguinate: mana value 5"),
        "{text}"
    );
    settle(&mut s);
    s.assert_life(0, 15);
    s.assert_life(1, 20);
}

#[test]
fn genesis_wave_simultaneous_entry_and_graveyard_rest() {
    use crate::support::game::{five_color_setup, move_to_hand, pin_top};
    use crate::support::inspect::{offered_cards, zone_of};
    use crate::support::play::{
        cast_card, choose, choose_mode, pass_until, select_card, settle, spend_colorless,
    };
    use managym::agent::action::{Action, ActionSpaceKind};
    use managym::state::zone::ZoneType;

    // Top 5 for X = 5:
    // - Impact Tremors (MV 2 enchantment; triggers whenever a creature you control enters!)
    // - Gray Ogre (MV 3 creature; enters simultaneously so Impact Tremors sees it!)
    // - Hill Giant (MV 4 creature; eligible, left unselected -> graveyard)
    // - Lightning Bolt (Instant -> ineligible -> graveyard)
    // - Steel Hellkite (MV 6 permanent -> MV > X -> ineligible -> graveyard)
    let mut s = five_color_setup(&[
        "Genesis Wave",
        "Impact Tremors",
        "Gray Ogre",
        "Hill Giant",
        "Lightning Bolt",
        "Steel Hellkite",
    ]);
    s.set_player_mana_pool(0, "5GGG");
    let top = pin_top(
        &mut s,
        &[
            "Impact Tremors",
            "Gray Ogre",
            "Hill Giant",
            "Lightning Bolt",
            "Steel Hellkite",
        ],
    );
    let wave = move_to_hand(&mut s, "Genesis Wave");
    cast_card(&mut s, wave);
    // Choose X = 5.
    choose_mode(&mut s, 5);
    spend_colorless(&mut s);
    pass_until(&mut s, ActionSpaceKind::LookAndSelect);

    let names: Vec<_> = offered_cards(&s)
        .into_iter()
        .map(|id| s.game().state[id].name.clone())
        .collect();
    assert_eq!(names.len(), 3);
    assert!(names.iter().any(|n| n == "Impact Tremors"));
    assert!(names.iter().any(|n| n == "Gray Ogre"));
    assert!(names.iter().any(|n| n == "Hill Giant"));
    assert!(!names.iter().any(|n| n == "Lightning Bolt"));
    assert!(!names.iter().any(|n| n == "Steel Hellkite"));

    // Select Impact Tremors and Gray Ogre; decline further picks (leaving Hill Giant unselected).
    select_card(&mut s, top[0]);
    select_card(&mut s, top[1]);
    choose(&mut s, |a| matches!(a, Action::Decline { .. }));
    settle(&mut s);

    assert_eq!(s.battlefield_permanents_named(0, "Impact Tremors").len(), 1);
    assert_eq!(s.battlefield_permanents_named(0, "Gray Ogre").len(), 1);
    // Simultaneous entry: Impact Tremors saw Gray Ogre enter (1 damage -> opponent at 19).
    s.assert_life(1, 19);
    // Unselected eligible + ineligible cards all went to graveyard.
    assert_eq!(zone_of(&s, top[2]), Some(ZoneType::Graveyard));
    assert_eq!(zone_of(&s, top[3]), Some(ZoneType::Graveyard));
    assert_eq!(zone_of(&s, top[4]), Some(ZoneType::Graveyard));
}

#[test]
fn cr_111_12_mimic_vat_needs_an_imprint_to_create_a_token() {
    use crate::support::{
        game::move_card,
        inspect::{card_of, zone_of},
        play::{activate, resolve_top, select_card, spend_colorless},
    };
    use managym::state::{card::Keyword, zone::ZoneType};

    let mut s = five_color_setup(&["Mimic Vat", "Bear Cub", "Gray Ogre"]);
    let vat = s.force_permanent_on_battlefield(0, "Mimic Vat");
    let mut empty = s.clone();
    activate(&mut empty, vat, 0);
    spend_colorless(&mut empty);
    settle(&mut empty);
    assert_eq!(empty.zone_size(0, ZoneType::Battlefield), 1);
    assert!(empty.game().state.delayed_triggers.is_empty());

    let cub = s.force_permanent_on_battlefield(1, "Bear Cub");
    let cub_card = card_of(&s, cub);
    move_card(&mut s, cub_card, ZoneType::Graveyard);
    s.pass_priority();
    s.advance_until(
        |s| s.action_space().kind == managym::agent::action::ActionSpaceKind::Modal,
        "expected Mimic Vat's imprint choice".into(),
    );
    choose_mode(&mut s, 0);
    assert_eq!(zone_of(&s, cub_card), Some(ZoneType::Exile));
    let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
    let ogre_card = card_of(&s, ogre);
    move_card(&mut s, ogre_card, ZoneType::Graveyard);
    s.pass_priority();
    s.advance_until(
        |s| s.action_space().kind == managym::agent::action::ActionSpaceKind::Modal,
        "expected Mimic Vat's imprint choice".into(),
    );
    let mut decline = s.clone();
    choose_mode(&mut decline, 1);
    assert_eq!(zone_of(&decline, cub_card), Some(ZoneType::Exile));
    assert_eq!(zone_of(&decline, ogre_card), Some(ZoneType::Graveyard));
    choose_mode(&mut s, 0);
    assert_eq!(zone_of(&s, cub_card), Some(ZoneType::Graveyard));
    assert_eq!(zone_of(&s, ogre_card), Some(ZoneType::Exile));
    activate(&mut s, vat, 0);
    spend_colorless(&mut s);
    resolve_top(&mut s);
    select_card(&mut s, ogre_card);
    settle(&mut s);
    let copy = s.battlefield_permanents_named(0, "Gray Ogre")[0];
    assert!(s.game().characteristics(copy).keywords.has(Keyword::Haste));
    s.advance_to_step(StepKind::End);
    resolve_top(&mut s);
    assert!(s.battlefield_permanents_named(0, "Gray Ogre").is_empty());
}

#[test]
fn cr_707_9d_quicksilver_gargantuan_does_not_copy_the_goyf_cda() {
    use crate::support::{
        game::{five_color_setup, plant_in_graveyard},
        inspect::permanent_of,
        play::{cast, resolve_top, settle, spend_colorless},
    };
    use managym::state::{card::StaticAbility, game_object::Target};

    let mut s = five_color_setup(&[
        "Tarmogoyf",
        "Quicksilver Gargantuan",
        "Gray Ogre",
        "Lightning Bolt",
    ]);
    plant_in_graveyard(&mut s, 0, "Gray Ogre");
    let goyf = s.force_permanent_on_battlefield(0, "Tarmogoyf");
    let gargantuan = cast(&mut s, "Quicksilver Gargantuan");
    spend_colorless(&mut s);
    resolve_top(&mut s);
    assert!(s.choose_target(Target::Permanent(goyf)));
    settle(&mut s);
    let copy = permanent_of(&s, gargantuan).unwrap();
    let copied = s.game().characteristics(copy);
    assert_eq!(copied.name, "Tarmogoyf");
    assert!(copied.static_abilities.iter().all(|ability| {
        !matches!(ability, StaticAbility::Continuous(effect) if effect.characteristic_defining)
    }));
    assert_eq!(copied.pt(), (7, 7));
    plant_in_graveyard(&mut s, 0, "Lightning Bolt");
    assert_eq!(s.game().characteristics(goyf).pt(), (2, 3));
    assert_eq!(s.game().characteristics(copy).pt(), (7, 7));
}

#[test]
fn cr_713_8c_mimic_vat_makes_one_choice_for_both_meld_cards() {
    use crate::support::{
        cards::meld_chittering_host,
        game::five_color_setup,
        inspect::zone_of,
        play::{activate, cast, choose_mode, pass_until, select_card, spend_colorless},
    };
    use managym::{
        agent::action::ActionSpaceKind,
        flow::{decision::Decision, turn::StepKind},
        state::zone::ZoneType,
    };

    let mut s = five_color_setup(&[
        "Graf Rats",
        "Midnight Scavengers",
        "Mimic Vat",
        "Day of Judgment",
    ]);
    let (_, cards) = meld_chittering_host(&mut s, 0);
    s.force_permanent_on_battlefield(0, "Mimic Vat");
    s.advance_to_active_step(0, StepKind::PostcombatMain);
    s.set_player_mana_pool(0, "2WW");
    cast(&mut s, "Day of Judgment");
    spend_colorless(&mut s);
    pass_until(&mut s, ActionSpaceKind::Modal);
    // Order the two physical cards in the graveyard before resolving the one imprint trigger.
    assert!(matches!(
        &s.game().state.suspended_decision.as_ref().unwrap().decision,
        Decision::OrderMeldedCards { .. }
    ));
    choose_mode(&mut s, 0);
    pass_until(&mut s, ActionSpaceKind::Modal);
    assert!(matches!(
        &s.game().state.suspended_decision.as_ref().unwrap().decision,
        Decision::ChooseOption { .. }
    ));
    for (mode, zone) in [(0, ZoneType::Exile), (1, ZoneType::Graveyard)] {
        let mut branch = s.clone();
        choose_mode(&mut branch, mode);
        assert_eq!(branch.action_space().kind, ActionSpaceKind::Priority);
        for card in cards {
            assert_eq!(zone_of(&branch, card), Some(zone));
        }
        if mode == 0 {
            let vat = branch.battlefield_permanents_named(0, "Mimic Vat")[0];
            branch.set_player_mana_pool(0, "3");
            activate(&mut branch, vat, 0);
            spend_colorless(&mut branch);
            pass_until(&mut branch, ActionSpaceKind::LookAndSelect);
            for (card, name, other) in [
                (cards[0], "Graf Rats", "Midnight Scavengers"),
                (cards[1], "Midnight Scavengers", "Graf Rats"),
            ] {
                let mut line = branch.clone();
                select_card(&mut line, card);
                settle(&mut line);
                assert_eq!(line.battlefield_permanents_named(0, name).len(), 1);
                assert!(line.battlefield_permanents_named(0, other).is_empty());
                assert!(cards
                    .iter()
                    .all(|&card| zone_of(&line, card) == Some(ZoneType::Exile)));
            }
        }
    }
}

#[test]
fn mimic_vat_checks_the_imprint_on_resolution_and_exiles_the_next_end_step() {
    use crate::support::{
        game::{move_card, until_end_of_turn},
        inspect::{card_of, keywords, zone_of},
        play::{
            activate, counter_stacked_ability, pass_until, resolve_top, select_card,
            spend_colorless,
        },
    };
    use managym::{
        agent::action::ActionSpaceKind,
        state::{
            card::{CardType, Keyword},
            effect::{EffectDuration, Modification},
            game_object::PlayerId,
            zone::ZoneType,
        },
    };

    let mut s = five_color_setup(&["Mimic Vat", "Gray Ogre", "Prophetic Prism"]);
    let vat = s.force_permanent_on_battlefield(0, "Mimic Vat");
    let vat_card = card_of(&s, vat);
    let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
    let ogre = card_of(&s, ogre);
    move_card(&mut s, ogre, ZoneType::Graveyard);
    pass_until(&mut s, ActionSpaceKind::Modal);
    choose_mode(&mut s, 0);
    s.advance_to_active_step(0, StepKind::End);
    s.set_player_mana_pool(0, "3");
    activate(&mut s, vat, 0);
    spend_colorless(&mut s);

    let prism = s.force_permanent_on_battlefield(1, "Prophetic Prism");
    let prism_card = card_of(&s, prism);
    until_end_of_turn(
        &mut s,
        prism,
        Modification::AddTypes(vec![CardType::Creature]),
    );
    until_end_of_turn(&mut s, prism, Modification::pump(2, 2));
    assert!(s.game().characteristics(prism).types.is_creature());
    move_card(&mut s, prism_card, ZoneType::Graveyard);
    pass_until(&mut s, ActionSpaceKind::Modal);
    choose_mode(&mut s, 0);
    assert_eq!(zone_of(&s, ogre), Some(ZoneType::Graveyard));
    assert_eq!(zone_of(&s, prism_card), Some(ZoneType::Exile));

    let hand = s.zone_size(0, ZoneType::Hand);
    resolve_top(&mut s);
    select_card(&mut s, prism_card);
    settle(&mut s);
    let [token] = s.battlefield_permanents_named(0, "Prophetic Prism")[..] else {
        panic!("expected one Prism token");
    };
    assert_eq!(s.zone_size(0, ZoneType::Hand), hand + 1);
    assert!(!s.game().characteristics(token).types.is_creature());
    assert!(keywords(&s, token).has(Keyword::Haste));
    move_card(&mut s, vat_card, ZoneType::Graveyard);
    move_card(&mut s, prism_card, ZoneType::Graveyard);
    let affected = s.game().affected_permanent(token).unwrap();
    s.game_mut().apply_continuous(
        None,
        PlayerId(1),
        [affected],
        Modification::Control,
        EffectDuration::Indefinite,
    );
    s.advance_to_active_step(1, StepKind::Upkeep);
    assert_eq!(
        s.battlefield_permanents_named(1, "Prophetic Prism"),
        [token]
    );
    s.advance_to_active_step(1, StepKind::End);
    let mut countered = s.clone();
    counter_stacked_ability(&mut countered);
    countered.advance_to_active_step(0, StepKind::End);
    settle(&mut countered);
    assert_eq!(
        countered.battlefield_permanents_named(1, "Prophetic Prism"),
        [token]
    );
    assert!(keywords(&countered, token).has(Keyword::Haste));
    settle(&mut s);
    assert!(s
        .battlefield_permanents_named(1, "Prophetic Prism")
        .is_empty());
}

#[test]
fn mimic_vat_imprints_a_manifested_instant_but_cannot_create_its_token() {
    use crate::support::{
        game::{move_card, move_to_hand},
        inspect::zone_of,
        play::{activate, pass_until, resolve_top, select_card, spend_colorless},
    };
    use managym::{
        agent::action::ActionSpaceKind,
        state::{game_object::PlayerId, zone::ZoneType},
    };

    let mut s = five_color_setup(&["Mimic Vat", "Lightning Bolt"]);
    let vat = s.force_permanent_on_battlefield(0, "Mimic Vat");
    let bolt = move_to_hand(&mut s, "Lightning Bolt");
    let manifest = s.game_mut().manifest(bolt, PlayerId(0));
    move_card(&mut s, manifest, ZoneType::Graveyard);
    pass_until(&mut s, ActionSpaceKind::Modal);
    choose_mode(&mut s, 0);
    assert_eq!(zone_of(&s, bolt), Some(ZoneType::Exile));
    let permanents = s.zone_size(0, ZoneType::Battlefield);
    activate(&mut s, vat, 0);
    spend_colorless(&mut s);
    resolve_top(&mut s);
    select_card(&mut s, bolt);
    settle(&mut s);
    assert_eq!(s.zone_size(0, ZoneType::Battlefield), permanents);
    assert!(s.game().state.delayed_triggers.is_empty());
}

#[test]
fn mimic_vat_orders_simultaneous_deaths_and_can_keep_its_imprint() {
    use crate::support::{
        game::move_card,
        inspect::{card_of, zone_of},
        play::{pass_until, resolve_top, spend_colorless},
    };
    use managym::{agent::action::ActionSpaceKind, state::zone::ZoneType};

    let mut s = five_color_setup(&[
        "Mimic Vat",
        "Gray Ogre",
        "Hill Giant",
        "Bear Cub",
        "Day of Judgment",
    ]);
    s.force_permanent_on_battlefield(0, "Mimic Vat");
    let cub = s.force_permanent_on_battlefield(0, "Bear Cub");
    let cub = card_of(&s, cub);
    move_card(&mut s, cub, ZoneType::Graveyard);
    pass_until(&mut s, ActionSpaceKind::Modal);
    choose_mode(&mut s, 0);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let giant = s.force_permanent_on_battlefield(1, "Hill Giant");
    let cards = [card_of(&s, ogre), card_of(&s, giant)];
    cast(&mut s, "Day of Judgment");
    spend_colorless(&mut s);
    resolve_top(&mut s);
    assert_eq!(s.action_space().kind, ActionSpaceKind::OrderTriggers);
    assert_eq!(s.action_space().actions.len(), 2);
    let mut first_imprinted = Vec::new();
    for order in [0, 1] {
        let mut line = s.clone();
        line.step_action(order);
        pass_until(&mut line, ActionSpaceKind::Modal);
        let mut decline = line.clone();
        choose_mode(&mut decline, 1);
        assert_eq!(zone_of(&decline, cub), Some(ZoneType::Exile));
        choose_mode(&mut line, 0);
        assert_eq!(zone_of(&line, cub), Some(ZoneType::Graveyard));
        let (first, last) = if zone_of(&line, cards[0]) == Some(ZoneType::Exile) {
            (cards[0], cards[1])
        } else {
            (cards[1], cards[0])
        };
        first_imprinted.push(first);

        let mut moved = line.clone();
        move_card(&mut moved, last, ZoneType::Exile);
        resolve_top(&mut moved);
        assert_eq!(moved.action_space().kind, ActionSpaceKind::Priority);
        assert_eq!(zone_of(&moved, first), Some(ZoneType::Exile));

        pass_until(&mut line, ActionSpaceKind::Modal);
        choose_mode(&mut line, 0);
        assert_eq!(zone_of(&line, first), Some(ZoneType::Graveyard));
        assert_eq!(zone_of(&line, last), Some(ZoneType::Exile));
    }
    assert_ne!(first_imprinted[0], first_imprinted[1]);
}

#[test]
fn mimic_vat_token_reruns_entry_and_does_not_copy_x() {
    use crate::support::{
        game::move_card,
        inspect::{card_of, counters, observed, permanent_of, top_spell},
        play::{
            activate, choose_entry_value, pass_until, resolve_top, select_card, spend_colorless,
        },
    };
    use managym::{agent::action::ActionSpaceKind, state::zone::ZoneType};

    for (donor, original_counters, token_counters) in [
        ("Wildwood Scourge", 4, 0),
        ("Adaptive Automaton", 0, 0),
        ("Mossborn Hydra", 1, 1),
        ("Wall of Omens", 0, 0),
    ] {
        let mut s = five_color_setup(&["Mimic Vat", "Anthem of Champions", donor]);
        let vat = s.force_permanent_on_battlefield(0, "Mimic Vat");
        s.force_permanent_on_battlefield(0, "Anthem of Champions");
        let donor_card = cast(&mut s, donor);
        if donor == "Wildwood Scourge" {
            choose_mode(&mut s, 4);
            assert_eq!(top_spell(&s).x, 4);
        }
        spend_colorless(&mut s);
        resolve_top(&mut s);
        if donor == "Adaptive Automaton" {
            choose_entry_value(&mut s, "Elf");
        }
        settle(&mut s);
        let original = permanent_of(&s, donor_card).unwrap();
        assert_eq!(counters(&s, original), original_counters);
        move_card(&mut s, donor_card, ZoneType::Graveyard);
        pass_until(&mut s, ActionSpaceKind::Modal);
        choose_mode(&mut s, 0);
        let hand = s.zone_size(0, ZoneType::Hand);
        activate(&mut s, vat, 0);
        spend_colorless(&mut s);
        resolve_top(&mut s);
        select_card(&mut s, donor_card);
        if donor == "Adaptive Automaton" {
            choose_entry_value(&mut s, "Goblin");
        }
        settle(&mut s);
        let [copy] = s.battlefield_permanents_named(0, donor)[..] else {
            panic!("expected one imprinted token");
        };
        assert_ne!(card_of(&s, copy).slot(), donor_card.slot());
        assert_eq!(counters(&s, copy), token_counters);
        assert_eq!(
            s.zone_size(0, ZoneType::Hand),
            hand + usize::from(donor == "Wall of Omens")
        );
        if donor == "Wildwood Scourge" {
            assert_eq!(observed(&s, copy).mana_value(), 1);
        } else if donor == "Adaptive Automaton" {
            assert!(s.game().characteristics(copy).has_subtype("Goblin"));
            assert!(!s.game().characteristics(copy).has_subtype("Elf"));
        }
    }
}

/// A Clone imprinted on Mimic Vat makes a token that chooses what to copy as
/// it enters; a card that left the graveyard before the trigger resolves
/// cannot be imprinted.
#[test]
fn mimic_vat_clone_token_copies_anew_and_a_moved_card_is_not_imprinted() {
    use crate::support::{
        game::move_card,
        inspect::{card_of, permanent_of, zone_of},
        play::{activate, bolt, cast_clone_as, resolve_top, select_card, spend_colorless},
    };
    use managym::state::{game_object::Target, zone::ZoneType};

    let mut s = five_color_setup(&[
        "Mimic Vat",
        "Clone",
        "Hill Giant",
        "Gray Ogre",
        "Lightning Bolt",
    ]);
    let vat = s.force_permanent_on_battlefield(0, "Mimic Vat");
    let giant = s.force_permanent_on_battlefield(1, "Hill Giant");
    let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");

    let mut moved = s.clone();
    let ogre_card = card_of(&moved, ogre);
    bolt(&mut moved, ogre);
    assert_eq!(zone_of(&moved, ogre_card), Some(ZoneType::Graveyard));
    assert!(
        !moved.game().state.stack_objects.is_empty()
            || !moved.game().state.pending_triggers.is_empty()
    );
    move_card(&mut moved, ogre_card, ZoneType::Exile);
    settle(&mut moved);
    let permanents = moved.zone_size(0, ZoneType::Battlefield);
    activate(&mut moved, vat, 0);
    spend_colorless(&mut moved);
    settle(&mut moved);
    assert_eq!(moved.zone_size(0, ZoneType::Battlefield), permanents);

    let clone_card = cast_clone_as(&mut s, giant);
    let clone = permanent_of(&s, clone_card).unwrap();
    bolt(&mut s, clone);
    s.pass_priority();
    s.advance_until(
        |s| s.action_space().kind == managym::agent::action::ActionSpaceKind::Modal,
        "expected Mimic Vat's imprint choice".into(),
    );
    choose_mode(&mut s, 0);
    assert_eq!(zone_of(&s, clone_card), Some(ZoneType::Exile));
    activate(&mut s, vat, 0);
    spend_colorless(&mut s);
    resolve_top(&mut s);
    select_card(&mut s, clone_card);
    assert!(s.choose_target(Target::Permanent(ogre)));
    settle(&mut s);
    let token = s.battlefield_permanents_named(0, "Gray Ogre");
    assert_eq!(token.len(), 1);
    assert_eq!(zone_of(&s, clone_card), Some(ZoneType::Exile));
}

/// Arc Trail deals 2 damage to one target and 1 to a different one; the same
/// target cannot be chosen twice.
#[test]
fn arc_trail_splits_two_and_one_damage_between_different_targets() {
    use managym::state::game_object::{PlayerId, Target};
    let mut s = five_color_setup(&["Arc Trail", "Hill Giant", "Gray Ogre"]);
    let giant = s.force_permanent_on_battlefield(1, "Hill Giant");
    cast(&mut s, "Arc Trail");
    assert!(s.choose_target(Target::Player(PlayerId(1))));
    assert!(!s.choose_target(Target::Player(PlayerId(1))));
    assert!(s.choose_target(Target::Permanent(giant)));
    settle(&mut s);
    assert_eq!(s.life(1), 18);
    assert_eq!(s.game().state.permanents[giant].as_ref().unwrap().damage, 1);
}

#[test]
fn genesis_wave_counts_only_the_fixed_symbols_in_a_library_cards_x_cost() {
    use crate::support::{
        game::{move_to_hand, pin_top},
        inspect::{offered_cards, zone_of},
        play::{pass_until, select_card, spend_colorless},
    };
    use managym::{agent::action::ActionSpaceKind, state::zone::ZoneType};

    let mut s = five_color_setup(&["Genesis Wave", "Gray Ogre", "Altered Ego"]);
    s.set_player_mana_pool(0, "4GGG");
    let ego = pin_top(&mut s, &["Altered Ego", "Gray Ogre", "Forest", "Forest"])[0];
    let wave = move_to_hand(&mut s, "Genesis Wave");
    cast_card(&mut s, wave);
    choose_mode(&mut s, 4);
    spend_colorless(&mut s);
    pass_until(&mut s, ActionSpaceKind::LookAndSelect);
    assert!(
        offered_cards(&s).contains(&ego),
        "library mana value is four, not four plus Wave's X"
    );
    select_card(&mut s, ego);
    settle(&mut s);
    assert_eq!(
        zone_of(&s, ego),
        Some(ZoneType::Graveyard),
        "put onto the battlefield as a 0/0, not cast for X"
    );
}

#[test]
fn steel_hellkite_uses_copiable_mana_cost_not_x_or_the_price_paid() {
    use crate::support::{
        game::{clear_summoning_sickness, force_new_card_in_hand, response_priority_setup},
        inspect::{permanent_of, zone_of},
        play::{activate, attack_with, choose, pass_until},
    };
    use managym::{
        agent::action::{Action, ActionSpaceKind},
        state::zone::ZoneType,
    };

    let mut s = response_priority_setup(&[
        "Steel Hellkite",
        "Gnarlid Colony",
        "Wildwood Scourge",
        "Clone",
    ]);
    s.advance_to_active_step(1, StepKind::Main);
    s.set_player_mana_pool(1, "8GGU");
    let colony = force_new_card_in_hand(&mut s, 1, "Gnarlid Colony");
    cast_card(&mut s, colony);
    choose(&mut s, |a| matches!(a, Action::PayCost { .. }));
    settle(&mut s);
    s.set_player_mana_pool(1, "3G");
    let hydra = force_new_card_in_hand(&mut s, 1, "Wildwood Scourge");
    cast_card(&mut s, hydra);
    choose_mode(&mut s, 3);
    settle(&mut s);
    let colony_permanent = permanent_of(&s, colony).unwrap();
    s.set_player_mana_pool(1, "3U");
    let clone = force_new_card_in_hand(&mut s, 1, "Clone");
    cast_card(&mut s, clone);
    pass_until(&mut s, ActionSpaceKind::ChooseTarget);
    assert!(
        s.choose_target(managym::state::game_object::Target::Permanent(
            colony_permanent
        ))
    );
    settle(&mut s);

    let hit = s.force_permanent_on_battlefield(0, "Steel Hellkite");
    clear_summoning_sickness(&mut s, hit);
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    attack_with(&mut s, hit);
    s.advance_to_active_step(0, StepKind::PostcombatMain);
    s.assert_life(1, 15);

    for (x, destroyed) in [
        (1, [false, true, false]),
        (2, [true, false, true]),
        (4, [false, false, false]),
    ] {
        let mut branch = s.clone();
        branch.set_player_mana_pool(0, "4");
        activate(&mut branch, hit, 1);
        choose_mode(&mut branch, x);
        settle(&mut branch);
        for (object, died) in [colony, hydra, clone].into_iter().zip(destroyed) {
            assert_eq!(
                zone_of(&branch, object),
                Some(if died {
                    ZoneType::Graveyard
                } else {
                    ZoneType::Battlefield
                })
            );
        }
    }
}

#[test]
fn genesis_wave_reveals_its_short_library_and_can_put_a_land_onto_the_battlefield() {
    use crate::support::{
        game::{move_card, pin_top},
        inspect::{library, offered_cards, zone_of},
        play::{pass_until, select_card, spend_colorless},
    };
    use managym::{agent::action::ActionSpaceKind, flow::event::GameEvent, state::zone::ZoneType};

    let names = [
        "Genesis Wave",
        "Sol Ring",
        "Ajani, Caller of the Pride",
        "Forest",
        "Gray Ogre",
        "Impact Tremors",
        "Lightning Bolt",
    ];
    let mut s = five_color_setup(&names);
    let top = pin_top(&mut s, &names[1..]);
    let wave = force_new_card_in_hand(&mut s, 0, "Genesis Wave");
    for card in library(&s, 0)
        .into_iter()
        .filter(|card| !top.contains(card))
    {
        move_card(&mut s, card, ZoneType::Exile);
    }
    let expected_reveals: Vec<_> = top
        .iter()
        .map(|card| s.game().state[*card].definition_id)
        .collect();
    let event_cursor = s.game().state.events.len();
    s.set_player_mana_pool(0, "7GGG");
    cast_card(&mut s, wave);
    choose_mode(&mut s, 7);
    spend_colorless(&mut s);
    pass_until(&mut s, ActionSpaceKind::LookAndSelect);
    let revealed: Vec<_> = s
        .game()
        .state
        .events
        .iter()
        .skip(event_cursor)
        .filter_map(|event| match event {
            GameEvent::CardRevealed { definition, .. } => Some(*definition),
            _ => None,
        })
        .collect();
    assert_eq!(revealed, expected_reveals);
    let (&instant, permanents) = top.split_last().unwrap();
    assert_eq!(offered_cards(&s).len(), permanents.len());
    for &card in permanents {
        assert!(offered_cards(&s).contains(&card));
        select_card(&mut s, card);
    }
    settle(&mut s);
    for &card in permanents {
        assert_eq!(zone_of(&s, card), Some(ZoneType::Battlefield));
    }
    assert_eq!(zone_of(&s, instant), Some(ZoneType::Graveyard));
    assert!(!s.game().is_game_over());
}

/// Galvanic Blast reads metalcraft on resolution: 2 damage below three
/// artifacts, 4 at three, to any target.
#[test]
fn galvanic_blast_deals_four_only_with_three_artifacts() {
    use crate::support::play::target_opponent;
    for (artifacts, damage) in [(0, 2), (2, 2), (3, 4)] {
        let mut s = five_color_setup(&["Galvanic Blast", "Sol Ring"]);
        for _ in 0..artifacts {
            s.force_permanent_on_battlefield(0, "Sol Ring");
        }
        s.set_player_mana_pool(0, "R");
        let spell = force_new_card_in_hand(&mut s, 0, "Galvanic Blast");
        cast_card(&mut s, spell);
        target_opponent(&mut s);
        settle(&mut s);
        s.assert_life(1, 20 - damage);
    }
}
